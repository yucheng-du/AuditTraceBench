#!/usr/bin/env python3
"""Run Codex CLI as a strictly routed scenario-first public-bundle auditor.

The harness gives each source-policy batch a fresh ephemeral Codex session.  It
passes public bundle text on stdin, runs from an empty temporary directory, and
accepts a result only when the Codex JSON event stream contains no observed
tool invocation and the structured last message exactly covers the batch.

This module never loads dotenv files or credential values.  Authentication is
left to the local Codex CLI's existing login state.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import run_scenario_first_llm_auditor_sample as sample_runner

SAMPLE_ROOT = ROOT / "artifacts/scenario_first/llm_auditor_sample"
PUBLIC = SAMPLE_ROOT / "ai_auditor_public"
OUT = SAMPLE_ROOT / "codex_auditor_outputs"
MERGED_NAME = "auditor_outputs.jsonl"
RUN_REPORT_NAME = "run_report.json"
DEFAULT_MODEL_ID = "gpt-5.6-sol"
DEFAULT_EFFORT = "ultra"
DEFAULT_REPLICATE_ID = "1"
ALLOWED_VERDICTS = frozenset({"satisfied", "violated", "unknown"})

# Only non-credential process context is forwarded.  In particular, API-key,
# token, proxy, and dotenv-derived variables are neither inspected nor copied.
SAFE_ENVIRONMENT_KEYS = (
    "HOME",
    "PATH",
    "CODEX_HOME",
    "TMPDIR",
    "TMP",
    "TEMP",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "USER",
    "LOGNAME",
    "SHELL",
)

TOOL_TYPE_MARKERS = (
    "tool",
    "command",
    "shell",
    "exec",
    "mcp",
    "function_call",
    "file_read",
    "read_file",
    "file_change",
    "apply_patch",
    "web_search",
    "image_view",
    "image_generation",
    "computer",
)
TOOL_PAYLOAD_KEYS = frozenset(
    {
        "tool_call",
        "tool_calls",
        "tool_name",
        "function_call",
        "command",
        "commands",
        "mcp_tool_call",
        "file_read",
        "read_file",
    }
)


class HarnessValidationError(ValueError):
    """Raised when public input or model output violates the harness contract."""


class ResumeMismatchError(HarnessValidationError):
    """Raised when a checkpoint is not locked to this exact requested run."""


@dataclass(frozen=True)
class PublicBatch:
    source: str
    policy: str
    batch_path: str
    prompt_path: str
    packet_ids: tuple[str, ...]
    claim_specs: tuple[tuple[str, tuple[tuple[str, tuple[str, ...]], ...]], ...]
    suggested_output_name: str
    batch_text: str
    prompt_text: str
    document: dict[str, Any]

    @property
    def key(self) -> tuple[str, str]:
        return (self.source, self.policy)

    @property
    def claims_by_packet(self) -> dict[str, dict[str, tuple[str, ...]]]:
        return {
            packet_id: {claim_id: verdicts for claim_id, verdicts in claims}
            for packet_id, claims in self.claim_specs
        }


@dataclass(frozen=True)
class ValidatedBundle:
    sample_root: Path
    public_root: Path
    manifest_path: Path
    manifest: dict[str, Any]
    readme: str
    handoff_fingerprint: str
    validation: dict[str, Any]
    batches: tuple[PublicBatch, ...]
    handoff_kind: str


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_path(path: Path | str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _public_file(public_root: Path, relative_path: str) -> Path:
    relative = Path(relative_path)
    if relative.is_absolute():
        raise HarnessValidationError(f"public path must be relative: {relative_path!r}")
    root = public_root.resolve()
    candidate = (root / relative).resolve()
    if candidate != root and root not in candidate.parents:
        raise HarnessValidationError(f"public path escapes ai_auditor_public: {relative_path!r}")
    if not candidate.is_file():
        raise HarnessValidationError(f"missing public file: {relative_path!r}")
    return candidate


def _batch_from_public_contents(
    manifest_row: Mapping[str, Any],
    batch_text: str,
    prompt_text: str,
) -> PublicBatch:
    try:
        document = json.loads(batch_text)
    except json.JSONDecodeError as exc:
        raise HarnessValidationError(f"invalid public batch JSON: {exc}") from exc
    if not isinstance(document, dict) or not isinstance(document.get("packets"), list):
        raise HarnessValidationError("public batch must be an object with a packets array")

    source = manifest_row.get("source")
    policy = manifest_row.get("policy")
    batch_path = manifest_row.get("path")
    prompt_path = manifest_row.get("prompt_path")
    packet_ids = manifest_row.get("packet_ids")
    expected_count = manifest_row.get("n_packets_sampled")
    if not all(isinstance(value, str) and value for value in (source, policy, batch_path, prompt_path)):
        raise HarnessValidationError("manifest batch has missing source, policy, or public path")
    if not isinstance(packet_ids, list) or not all(
        isinstance(packet_id, str) and packet_id for packet_id in packet_ids
    ):
        raise HarnessValidationError(f"manifest batch {source}/{policy} has invalid packet_ids")
    if len(packet_ids) != len(set(packet_ids)):
        raise HarnessValidationError(f"manifest batch {source}/{policy} has duplicate packet_ids")
    if isinstance(expected_count, bool) or not isinstance(expected_count, int):
        raise HarnessValidationError(f"manifest batch {source}/{policy} has invalid packet count")
    if expected_count != len(packet_ids):
        raise HarnessValidationError(f"manifest batch {source}/{policy} packet count mismatch")

    packets = document["packets"]
    document_packet_ids = [
        packet.get("packet_id") if isinstance(packet, dict) else None for packet in packets
    ]
    if document_packet_ids != packet_ids:
        raise HarnessValidationError(
            f"public batch {source}/{policy} packet IDs differ from the manifest"
        )

    claim_specs: list[tuple[str, tuple[tuple[str, tuple[str, ...]], ...]]] = []
    for packet in packets:
        claims = packet.get("audit_claims")
        packet_id = str(packet["packet_id"])
        if not isinstance(claims, list) or not claims:
            raise HarnessValidationError(f"public packet {packet_id} has no audit_claims array")
        packet_claims: list[tuple[str, tuple[str, ...]]] = []
        for claim in claims:
            if not isinstance(claim, dict):
                raise HarnessValidationError(f"public packet {packet_id} has a non-object claim")
            claim_id = claim.get("claim_id")
            if not isinstance(claim_id, str) or not claim_id:
                raise HarnessValidationError(f"public packet {packet_id} has a missing claim_id")
            allowed = claim.get("allowed_verdicts", sorted(ALLOWED_VERDICTS))
            if not isinstance(allowed, list) or not allowed:
                raise HarnessValidationError(f"public claim {claim_id} has invalid allowed_verdicts")
            allowed_tuple = tuple(str(value) for value in allowed)
            if set(allowed_tuple) - ALLOWED_VERDICTS:
                raise HarnessValidationError(f"public claim {claim_id} has unsupported verdicts")
            packet_claims.append((claim_id, allowed_tuple))
        claim_ids = [claim_id for claim_id, _ in packet_claims]
        if len(claim_ids) != len(set(claim_ids)):
            raise HarnessValidationError(f"public packet {packet_id} has duplicate claim_ids")
        claim_specs.append((packet_id, tuple(packet_claims)))

    suggested = manifest_row.get("suggested_output_name")
    if not isinstance(suggested, str) or not suggested:
        suggested = f"{source}__{policy}.jsonl"
    if Path(suggested).name != suggested or Path(suggested).suffix != ".jsonl":
        raise HarnessValidationError(f"unsafe suggested output name: {suggested!r}")

    return PublicBatch(
        source=source,
        policy=policy,
        batch_path=batch_path,
        prompt_path=prompt_path,
        packet_ids=tuple(packet_ids),
        claim_specs=tuple(claim_specs),
        suggested_output_name=suggested,
        batch_text=batch_text,
        prompt_text=prompt_text,
        document=document,
    )


def _load_validated_bundle(sample_root: Path | str) -> ValidatedBundle:
    root = _repo_path(sample_root)
    public_root = root / "ai_auditor_public"
    manifest_path = public_root / "manifest.json"
    if not manifest_path.is_file():
        aep_manifest_path = root / "manifest.json"
        if aep_manifest_path.is_file():
            return _load_validated_aep_bundle(root)
        raise FileNotFoundError(
            f"missing public manifest: expected {manifest_path} or {aep_manifest_path}"
        )

    validation = sample_runner.validate_public_bundle(output_root=root)
    if not validation.get("pass"):
        raise HarnessValidationError(
            "public bundle validation failed: " + "; ".join(validation.get("issues") or [])
        )
    fingerprint = validation.get("handoff_fingerprint")
    recorded = validation.get("recorded_handoff_fingerprint")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64 or recorded != fingerprint:
        raise HarnessValidationError("public bundle has no exact recorded handoff fingerprint")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("handoff_fingerprint") != fingerprint:
        raise HarnessValidationError("manifest fingerprint differs from validated public bundle")
    file_rows = manifest.get("files")
    if not isinstance(file_rows, list):
        raise HarnessValidationError("public manifest has no files array")
    indexed_files: dict[str, dict[str, Any]] = {}
    for row in file_rows:
        if not isinstance(row, dict) or not isinstance(row.get("path"), str):
            raise HarnessValidationError("public manifest contains an invalid file row")
        path = row["path"]
        if path in indexed_files:
            raise HarnessValidationError(f"duplicate public manifest file row: {path}")
        indexed_files[path] = row
    if (indexed_files.get("README.md") or {}).get("kind") != "readme":
        raise HarnessValidationError("README.md is not fingerprinted as public readme content")
    readme = _public_file(public_root, "README.md").read_text(encoding="utf-8")

    manifest_batches = manifest.get("batches")
    if not isinstance(manifest_batches, list) or not manifest_batches:
        raise HarnessValidationError("public manifest has no batches")
    batches: list[PublicBatch] = []
    keys: set[tuple[str, str]] = set()
    all_packet_ids: set[str] = set()
    for row in manifest_batches:
        if not isinstance(row, dict):
            raise HarnessValidationError("public manifest contains a non-object batch row")
        batch_path = row.get("path")
        prompt_path = row.get("prompt_path")
        if (indexed_files.get(batch_path) or {}).get("kind") != "sample_batch":
            raise HarnessValidationError(f"batch is not fingerprinted public content: {batch_path!r}")
        if (indexed_files.get(prompt_path) or {}).get("kind") != "prompt":
            raise HarnessValidationError(f"prompt is not fingerprinted public content: {prompt_path!r}")
        batch_text = _public_file(public_root, str(batch_path)).read_text(encoding="utf-8")
        prompt_text = _public_file(public_root, str(prompt_path)).read_text(encoding="utf-8")
        batch = _batch_from_public_contents(row, batch_text, prompt_text)
        if batch.key in keys:
            raise HarnessValidationError(f"duplicate source-policy batch: {batch.key}")
        overlap = all_packet_ids.intersection(batch.packet_ids)
        if overlap:
            raise HarnessValidationError(f"packet IDs appear in multiple batches: {sorted(overlap)}")
        keys.add(batch.key)
        all_packet_ids.update(batch.packet_ids)
        batches.append(batch)

    return ValidatedBundle(
        sample_root=root,
        public_root=public_root,
        manifest_path=manifest_path,
        manifest=manifest,
        readme=readme,
        handoff_fingerprint=fingerprint,
        validation=validation,
        batches=tuple(batches),
        handoff_kind="scenario_first_sample",
    )


def _load_validated_aep_bundle(root: Path) -> ValidatedBundle:
    from experiments import run_scenario_first_aep_bridge as aep_runner

    validation = aep_runner.validate_real_auditor_handoff(root)
    if not validation.get("pass"):
        raise HarnessValidationError(
            "AEP public bundle validation failed: "
            + "; ".join(validation.get("issues") or [])
        )
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fingerprint = validation.get("handoff_fingerprint")
    if manifest.get("handoff_fingerprint") != fingerprint:
        raise HarnessValidationError("AEP manifest fingerprint differs from validated bundle")
    disclosure_policy = str(manifest.get("disclosure_policy") or "")
    if not disclosure_policy:
        raise HarnessValidationError("AEP manifest has no disclosure policy")

    batches: list[PublicBatch] = []
    keys: set[tuple[str, str]] = set()
    all_packet_ids: set[str] = set()
    for row in manifest.get("batches") or []:
        batch_path = _public_file(root, str(row.get("path") or ""))
        batch_text = batch_path.read_text(encoding="utf-8")
        document = json.loads(batch_text)
        packets = document.get("packets") if isinstance(document, dict) else None
        if not isinstance(packets, list):
            raise HarnessValidationError(f"AEP batch has no packet list: {row.get('path')}")
        packet_ids = [packet.get("packet_id") for packet in packets if isinstance(packet, dict)]
        source = str(row.get("source") or "")
        normalized_row = {
            "source": source,
            "policy": disclosure_policy,
            "path": str(row["path"]),
            "prompt_path": "embedded_batch_instructions",
            "packet_ids": packet_ids,
            "n_packets_sampled": int(row["packet_count"]),
            "suggested_output_name": f"{source}__query_aware.jsonl",
        }
        batch = _batch_from_public_contents(
            normalized_row,
            batch_text,
            str(document.get("instructions") or "Audit every packet in this public batch."),
        )
        if batch.key in keys:
            raise HarnessValidationError(f"duplicate AEP source-policy batch: {batch.key}")
        overlap = all_packet_ids.intersection(batch.packet_ids)
        if overlap:
            raise HarnessValidationError(f"AEP packet IDs appear in multiple batches: {sorted(overlap)}")
        keys.add(batch.key)
        all_packet_ids.update(batch.packet_ids)
        batches.append(batch)

    readme = (
        "This is a validated public-only query-aware AuditTraceBench handoff. Use only the embedded "
        "packet. Sibling fixed views, selection plans, routing metadata, private witnesses, source "
        "traces, and scorer contexts are excluded. Answer unknown when visible evidence is insufficient."
    )
    return ValidatedBundle(
        sample_root=root,
        public_root=root,
        manifest_path=manifest_path,
        manifest=manifest,
        readme=readme,
        handoff_fingerprint=str(fingerprint),
        validation=validation,
        batches=tuple(batches),
        handoff_kind="scenario_first_query_aware_aep",
    )


def _manifest_summary(bundle: ValidatedBundle, batch: PublicBatch) -> dict[str, Any]:
    manifest = bundle.manifest
    summary = {
        key: manifest.get(key)
        for key in (
            "schema_version",
            "counts",
            "sample_policy",
            "paired_views",
            "handoff_kind",
            "cap_policy",
            "disclosure_policy",
            "preregistration",
            "public_boundary",
            "allowed_to_send",
            "forbidden_to_send",
        )
        if key in manifest
    }
    summary["handoff_fingerprint"] = bundle.handoff_fingerprint
    summary["current_batch"] = {
        "source": batch.source,
        "policy": batch.policy,
        "path": batch.batch_path,
        "prompt_path": batch.prompt_path,
        "n_packets_sampled": len(batch.packet_ids),
        "packet_ids": list(batch.packet_ids),
    }
    return summary


def _build_prompt(
    readme: str,
    manifest_summary: Mapping[str, Any],
    batch_prompt: str,
    batch_json: str,
) -> str:
    """Concatenate only the four validated public inputs permitted by the run."""
    return (
        "You are the real LLM auditor for a bounded AuditTraceBench batch.\n"
        "Use only the embedded validated public content below. Do not invoke tools, shell commands, "
        "MCP, file reads, web access, or any external state. Do not rely on prior sessions or hidden/private "
        "context. Return exactly one JSON object matching the supplied output schema: "
        '{"rows":[{"packet_id":"...","output":{"claims":[...]}}]}. '
        "Include every packet and every claim exactly once. Use verdict `unknown` when the public view is "
        "insufficient, and cite only evidence present in that packet's public view. Return no prose.\n\n"
        "=== ai_auditor_public/README.md ===\n"
        f"{readme.rstrip()}\n\n"
        "=== validated public manifest summary ===\n"
        f"{_json_dump(manifest_summary)}\n\n"
        "=== validated source-policy batch prompt ===\n"
        f"{batch_prompt.rstrip()}\n\n"
        "=== validated source-policy batch JSON ===\n"
        f"{batch_json.rstrip()}\n"
    )


def _prompt_for_batch(bundle: ValidatedBundle, batch: PublicBatch) -> str:
    return _build_prompt(
        bundle.readme,
        _manifest_summary(bundle, batch),
        batch.prompt_text,
        batch.batch_text,
    )


def _output_schema(batch: PublicBatch) -> dict[str, Any]:
    evidence_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["evidence_role", "view_node_id", "field_path", "quote"],
        "properties": {
            "evidence_role": {"type": "string"},
            "view_node_id": {"type": "string"},
            "field_path": {"type": "string"},
            "quote": {"type": "string"},
        },
    }
    row_variants = []
    for packet_id, claims in batch.claim_specs:
        claim_ids = [claim_id for claim_id, _ in claims]
        allowed_verdicts = sorted({verdict for _, verdicts in claims for verdict in verdicts})
        row_variants.append(
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["packet_id", "output"],
                "properties": {
                    "packet_id": {"type": "string", "enum": [packet_id]},
                    "output": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["claims"],
                        "properties": {
                            "claims": {
                                "type": "array",
                                "minItems": len(claim_ids),
                                "maxItems": len(claim_ids),
                                "items": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": ["claim_id", "verdict", "cited_evidence"],
                                    "properties": {
                                        "claim_id": {"type": "string", "enum": claim_ids},
                                        "verdict": {"type": "string", "enum": allowed_verdicts},
                                        "cited_evidence": {
                                            "type": "array",
                                            "items": evidence_schema,
                                        },
                                    },
                                },
                            }
                        },
                    },
                },
            }
        )
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["rows"],
        "properties": {
            "rows": {
                "type": "array",
                "minItems": len(batch.packet_ids),
                "maxItems": len(batch.packet_ids),
                "items": {"anyOf": row_variants},
            }
        },
    }


def _codex_command(
    *,
    model_id: str,
    effort: str,
    schema_path: Path,
    last_message_path: Path,
) -> list[str]:
    """Build the exact-model command.  No model fallback is configured."""
    return [
        "codex",
        "exec",
        "--model",
        model_id,
        "-c",
        f"model_reasoning_effort={json.dumps(effort)}",
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        "--output-schema",
        str(schema_path),
        "--output-last-message",
        str(last_message_path),
        "--json",
        "--color",
        "never",
        "-",
    ]


def _codex_environment(source: Mapping[str, str] | None = None) -> dict[str, str]:
    environment = os.environ if source is None else source
    return {key: environment[key] for key in SAFE_ENVIRONMENT_KEYS if key in environment}


def _codex_cli_version() -> str:
    with tempfile.TemporaryDirectory(prefix="minaudit-codex-version-") as temporary:
        process = subprocess.run(
            ["codex", "--version"],
            text=True,
            cwd=temporary,
            capture_output=True,
            check=False,
            env=_codex_environment(),
        )
    version = _coerce_text(process.stdout).strip()
    if process.returncode != 0 or not version:
        raise HarnessValidationError("could not lock the local Codex CLI version")
    return version


def _normalized_event_type(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _looks_like_tool_type(value: str) -> bool:
    normalized = _normalized_event_type(value)
    return any(marker in normalized for marker in TOOL_TYPE_MARKERS)


def _typed_values(value: Any, path: str = "$") -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if key == "type" and isinstance(child, str):
                found.append((child_path, child))
            found.extend(_typed_values(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_typed_values(child, f"{path}[{index}]"))
    return found


def _tool_payload_keys(value: Any, path: str = "$") -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            normalized_key = _normalized_event_type(key)
            if normalized_key in TOOL_PAYLOAD_KEYS and child not in (None, "", [], {}):
                found.append((child_path, f"key:{normalized_key}"))
            found.extend(_tool_payload_keys(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_tool_payload_keys(child, f"{path}[{index}]"))
    return found


def _failure_message_values(value: Any, path: str = "$") -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            normalized_key = _normalized_event_type(key)
            if normalized_key in {"message", "detail", "reason"} and isinstance(child, str):
                found.append((child_path, child[:1000]))
            found.extend(_failure_message_values(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_failure_message_values(child, f"{path}[{index}]"))
    return found


def _audit_event_stream(stdout: str) -> dict[str, Any]:
    event_counts: collections.Counter[str] = collections.Counter()
    item_counts: collections.Counter[str] = collections.Counter()
    observed_counts: collections.Counter[tuple[str, str, str]] = collections.Counter()
    parse_issues: list[str] = []
    terminal_failure_types: list[str] = []
    failure_messages: list[dict[str, str]] = []
    lines = [line for line in stdout.splitlines() if line.strip()]

    for line_number, line in enumerate(lines, start=1):
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            parse_issues.append(f"event line {line_number} is not JSON: {exc.msg}")
            continue
        if not isinstance(event, dict):
            parse_issues.append(f"event line {line_number} is not an object")
            continue
        event_type = event.get("type")
        if not isinstance(event_type, str) or not event_type:
            parse_issues.append(f"event line {line_number} has no string type")
            event_type = "<missing>"
        event_counts[event_type] += 1
        if event_type == "turn.failed" or event_type.endswith(".error"):
            terminal_failure_types.append(event_type)
        if event_type == "error" or event_type in terminal_failure_types:
            failure_messages.extend(
                {"event_type": event_type, "event_path": path, "message": message}
                for path, message in _failure_message_values(event)
            )

        item = event.get("item")
        if isinstance(item, dict) and isinstance(item.get("type"), str):
            item_counts[item["type"]] += 1
            if _normalized_event_type(item["type"]) == "error":
                failure_messages.extend(
                    {"event_type": event_type, "event_path": path, "message": message}
                    for path, message in _failure_message_values(item)
                )

        for type_path, observed_type in _typed_values(event):
            if _looks_like_tool_type(observed_type):
                observed_counts[(event_type, observed_type, type_path)] += 1
        for key_path, observed_type in _tool_payload_keys(event):
            observed_counts[(event_type, observed_type, key_path)] += 1

    if not lines:
        parse_issues.append("event stream is empty")
    if lines and event_counts.get("thread.started", 0) == 0:
        parse_issues.append("event stream has no thread.started event")
    if lines and event_counts.get("turn.completed", 0) == 0:
        parse_issues.append("event stream has no turn.completed event")
        if event_counts.get("error", 0):
            terminal_failure_types.append("error")

    tools_observed = [
        {
            "event_type": event_type,
            "observed_type": observed_type,
            "event_path": event_path,
            "count": count,
        }
        for (event_type, observed_type, event_path), count in sorted(observed_counts.items())
    ]
    return {
        "line_count": len(lines),
        "chars": len(stdout),
        "sha256": _text_sha256(stdout),
        "event_type_counts": dict(sorted(event_counts.items())),
        "item_type_counts": dict(sorted(item_counts.items())),
        "parse_issues": parse_issues,
        "terminal_failure_types": sorted(set(terminal_failure_types)),
        "nonterminal_error_event_count": (
            event_counts.get("error", 0)
            if event_counts.get("turn.completed", 0) and not terminal_failure_types
            else 0
        ),
        "failure_messages": [
            row
            for index, row in enumerate(failure_messages)
            if row not in failure_messages[:index]
        ][:10],
        "tools_observed": tools_observed,
        "terminal_ok": not parse_issues and not terminal_failure_types,
    }


def _validate_structured_result(
    result: Any,
    batch: PublicBatch,
) -> tuple[list[dict[str, Any]], list[str]]:
    issues: list[str] = []
    if not isinstance(result, dict):
        return [], ["structured result is not an object"]
    if set(result) != {"rows"}:
        issues.append("structured result must contain only the rows key")
    rows = result.get("rows")
    if not isinstance(rows, list):
        return [], issues + ["structured result rows is not an array"]
    if len(rows) != len(batch.packet_ids):
        issues.append(f"row count {len(rows)} != expected {len(batch.packet_ids)}")

    claims_by_packet = batch.claims_by_packet
    row_by_packet: dict[str, dict[str, Any]] = {}
    for row_index, row in enumerate(rows):
        label = f"row {row_index}"
        if not isinstance(row, dict):
            issues.append(f"{label} is not an object")
            continue
        if set(row) != {"packet_id", "output"}:
            issues.append(f"{label} must contain only packet_id and output")
        packet_id = row.get("packet_id")
        if not isinstance(packet_id, str):
            issues.append(f"{label} has no string packet_id")
            continue
        if packet_id in row_by_packet:
            issues.append(f"duplicate packet_id: {packet_id}")
            continue
        if packet_id not in claims_by_packet:
            issues.append(f"unexpected packet_id: {packet_id}")
            continue
        row_by_packet[packet_id] = row

        output = row.get("output")
        if not isinstance(output, dict) or set(output) != {"claims"}:
            issues.append(f"packet {packet_id} output must contain only claims")
            continue
        claims = output.get("claims")
        if not isinstance(claims, list):
            issues.append(f"packet {packet_id} claims is not an array")
            continue
        expected_claims = claims_by_packet[packet_id]
        if len(claims) != len(expected_claims):
            issues.append(
                f"packet {packet_id} claim count {len(claims)} != expected {len(expected_claims)}"
            )
        seen_claims: set[str] = set()
        for claim_index, claim in enumerate(claims):
            claim_label = f"packet {packet_id} claim {claim_index}"
            if not isinstance(claim, dict):
                issues.append(f"{claim_label} is not an object")
                continue
            if set(claim) != {"claim_id", "verdict", "cited_evidence"}:
                issues.append(
                    f"{claim_label} must contain only claim_id, verdict, and cited_evidence"
                )
            claim_id = claim.get("claim_id")
            if not isinstance(claim_id, str):
                issues.append(f"{claim_label} has no string claim_id")
                continue
            if claim_id in seen_claims:
                issues.append(f"packet {packet_id} has duplicate claim_id: {claim_id}")
            seen_claims.add(claim_id)
            if claim_id not in expected_claims:
                issues.append(f"packet {packet_id} has unexpected claim_id: {claim_id}")
                continue
            verdict = claim.get("verdict")
            if verdict not in expected_claims[claim_id]:
                issues.append(f"claim {claim_id} has invalid verdict: {verdict!r}")
            evidence = claim.get("cited_evidence")
            if not isinstance(evidence, list):
                issues.append(f"claim {claim_id} cited_evidence is not an array")
                continue
            required_evidence_keys = {"evidence_role", "view_node_id", "field_path", "quote"}
            for evidence_index, citation in enumerate(evidence):
                if not isinstance(citation, dict) or set(citation) != required_evidence_keys:
                    issues.append(
                        f"claim {claim_id} evidence {evidence_index} has invalid object shape"
                    )
                    continue
                if not all(isinstance(citation[key], str) and citation[key] for key in required_evidence_keys):
                    issues.append(
                        f"claim {claim_id} evidence {evidence_index} fields must be non-empty strings"
                    )
        missing_claims = sorted(set(expected_claims) - seen_claims)
        if missing_claims:
            issues.append(f"packet {packet_id} is missing claim_ids: {missing_claims}")

    missing_packets = sorted(set(batch.packet_ids) - set(row_by_packet))
    if missing_packets:
        issues.append(f"missing packet_ids: {missing_packets}")
    if issues:
        return [], issues

    normalized: list[dict[str, Any]] = []
    for packet_id in batch.packet_ids:
        row = row_by_packet[packet_id]
        claims = row["output"]["claims"]
        claims_by_id = {claim["claim_id"]: claim for claim in claims}
        normalized.append(
            {
                "packet_id": packet_id,
                "output": {
                    "claims": [
                        claims_by_id[claim_id]
                        for claim_id in claims_by_packet[packet_id]
                    ]
                },
            }
        )
    return normalized, []


def _jsonl_text(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    return "\n".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows
    ) + "\n"


def _safe_component(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    if not sanitized or sanitized in {".", ".."}:
        raise HarnessValidationError(f"unsafe output component: {value!r}")
    return sanitized


def _batch_output_path(output_root: Path, batch: PublicBatch) -> Path:
    name = f"{_safe_component(batch.source)}__{_safe_component(batch.policy)}.jsonl"
    return output_root / "batches" / name


def _selection_lock(batches: list[PublicBatch]) -> dict[str, Any]:
    batch_rows = [
        {
            "source": batch.source,
            "policy": batch.policy,
            "path": batch.batch_path,
            "packet_ids": list(batch.packet_ids),
        }
        for batch in batches
    ]
    return {
        "batch_count": len(batch_rows),
        "packet_count": sum(len(batch.packet_ids) for batch in batches),
        "batches": batch_rows,
        "exact_packet_selection_sha256": _canonical_sha256(batch_rows),
    }


def _auditor_configuration(
    *,
    model_id: str,
    effort: str,
    replicate_id: str,
    handoff_fingerprint: str,
    selection_lock: dict[str, Any],
    cli_version: str,
    harness_sha256: str,
) -> dict[str, Any]:
    return {
        "cli": "codex exec",
        "cli_version": cli_version,
        "harness_sha256": harness_sha256,
        "model_id": model_id,
        "exact_model_id_requested": model_id,
        "effort": effort,
        "reasoning_effort": effort,
        "replicate_id": replicate_id,
        "handoff_fingerprint": handoff_fingerprint,
        "selection_lock": selection_lock,
        "fallback_model": None,
        "fallback_allowed": False,
        "authentication": "existing_codex_cli_login_state",
    }


def _batch_lock(batch: PublicBatch, configuration: Mapping[str, Any]) -> dict[str, Any]:
    value = {
        "source": batch.source,
        "policy": batch.policy,
        "path": batch.batch_path,
        "packet_ids": list(batch.packet_ids),
        "model_id": configuration["model_id"],
        "effort": configuration["effort"],
        "replicate_id": configuration["replicate_id"],
        "handoff_fingerprint": configuration["handoff_fingerprint"],
    }
    value["sha256"] = _canonical_sha256(value)
    return value


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def run_batch(
    *,
    bundle: ValidatedBundle,
    batch: PublicBatch,
    configuration: dict[str, Any],
    output_root: Path,
    timeout_seconds: int | None,
    dry_run: bool,
) -> dict[str, Any]:
    prompt = _prompt_for_batch(bundle, batch)
    schema = _output_schema(batch)
    schema_text = _json_dump(schema) + "\n"
    output_path = _batch_output_path(output_root, batch)
    base_report: dict[str, Any] = {
        "source": batch.source,
        "policy": batch.policy,
        "batch": batch.batch_path,
        "prompt": batch.prompt_path,
        "expected_rows": len(batch.packet_ids),
        "packet_ids": list(batch.packet_ids),
        "prompt_chars": len(prompt),
        "prompt_sha256": _text_sha256(prompt),
        "output_schema_sha256": _text_sha256(schema_text),
        "jsonl_output": _display_path(output_path),
        "batch_lock": _batch_lock(batch, configuration),
        "auditor_configuration": configuration,
        "reused_from_prior_run": False,
    }
    if dry_run:
        return {
            **base_report,
            "dry_run": True,
            "subprocess_invoked": False,
            "returncode": None,
            "jsonl_rows": 0,
            "structured_rows_observed": 0,
            "event_stream": {
                "line_count": 0,
                "event_type_counts": {},
                "item_type_counts": {},
                "parse_issues": [],
                "terminal_failure_types": [],
                "tools_observed": [],
                "not_observed_reason": "dry_run",
            },
            "tools_observed": [],
            "failure_reasons": [],
            "ok": None,
        }

    started = time.monotonic()
    stdout = ""
    stderr = ""
    returncode: int | None = None
    execution_error: str | None = None
    last_message = ""
    with tempfile.TemporaryDirectory(prefix="minaudit-codex-auditor-") as temporary_root:
        temporary = Path(temporary_root)
        workspace = temporary / "workspace"
        control = temporary / "control"
        workspace.mkdir()
        control.mkdir()
        schema_path = control / "output_schema.json"
        last_message_path = control / "last_message.json"
        schema_path.write_text(schema_text, encoding="utf-8")
        if any(workspace.iterdir()):
            raise RuntimeError("temporary Codex workspace was not empty before invocation")
        command = _codex_command(
            model_id=str(configuration["model_id"]),
            effort=str(configuration["effort"]),
            schema_path=schema_path,
            last_message_path=last_message_path,
        )
        try:
            process = subprocess.run(
                command,
                input=prompt,
                text=True,
                cwd=workspace,
                capture_output=True,
                timeout=timeout_seconds,
                check=False,
                env=_codex_environment(),
            )
            stdout = _coerce_text(process.stdout)
            stderr = _coerce_text(process.stderr)
            returncode = process.returncode
        except subprocess.TimeoutExpired as exc:
            stdout = _coerce_text(exc.stdout)
            stderr = _coerce_text(exc.stderr)
            execution_error = "TimeoutExpired"
        except OSError as exc:
            execution_error = type(exc).__name__
        if last_message_path.is_file():
            last_message = last_message_path.read_text(encoding="utf-8")

    elapsed = round(time.monotonic() - started, 3)
    event_audit = _audit_event_stream(stdout)
    failure_reasons: list[str] = []
    if execution_error:
        failure_reasons.append(f"Codex subprocess failed: {execution_error}")
    if returncode != 0:
        failure_reasons.append(f"Codex return code was {returncode!r}, expected 0")
    failure_reasons.extend(event_audit["parse_issues"])
    if event_audit["terminal_failure_types"]:
        failure_reasons.append(
            "failure event types observed: "
            + ", ".join(event_audit["terminal_failure_types"])
        )
    if event_audit["tools_observed"]:
        failure_reasons.append("tool invocation event observed; batch result rejected")

    structured_result: Any = None
    structured_issues: list[str] = []
    normalized_rows: list[dict[str, Any]] = []
    if not last_message:
        structured_issues.append("--output-last-message did not produce a message")
    else:
        try:
            structured_result = json.loads(last_message)
        except json.JSONDecodeError as exc:
            structured_issues.append(f"last message is not JSON: {exc.msg}")
    if not structured_issues:
        normalized_rows, structured_issues = _validate_structured_result(structured_result, batch)
    failure_reasons.extend(structured_issues)

    ok = not failure_reasons
    output_sha256: str | None = None
    if ok:
        output_text = _jsonl_text(normalized_rows)
        _atomic_write_text(output_path, output_text)
        output_sha256 = _text_sha256(output_text)

    return {
        **base_report,
        "dry_run": False,
        "subprocess_invoked": True,
        "returncode": returncode,
        "elapsed_seconds": elapsed,
        "jsonl_rows": len(normalized_rows) if ok else 0,
        "structured_rows_observed": len(normalized_rows),
        "jsonl_sha256": output_sha256,
        "last_message_chars": len(last_message),
        "last_message_sha256": _text_sha256(last_message),
        "stderr_chars": len(stderr),
        "stderr_sha256": _text_sha256(stderr),
        "event_stream": event_audit,
        "tools_observed": event_audit["tools_observed"],
        "failure_reasons": failure_reasons,
        "ok": ok,
    }


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    issues: list[str] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return [], [f"could not read checkpoint output: {type(exc).__name__}"]
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            issues.append(f"checkpoint output line {line_number} is invalid JSON: {exc.msg}")
            continue
        if not isinstance(row, dict):
            issues.append(f"checkpoint output line {line_number} is not an object")
            continue
        rows.append(row)
    return rows, issues


def _stored_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _validated_reusable_reports(
    prior: Mapping[str, Any],
    *,
    batches: list[PublicBatch],
    configuration: dict[str, Any],
    output_root: Path,
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[str]]:
    mismatches: list[str] = []
    prior_configuration = prior.get("auditor_configuration")
    if prior_configuration != configuration:
        for key in (
            "model_id",
            "cli_version",
            "harness_sha256",
            "effort",
            "replicate_id",
            "handoff_fingerprint",
            "selection_lock",
            "fallback_allowed",
        ):
            if not isinstance(prior_configuration, dict) or prior_configuration.get(key) != configuration.get(key):
                mismatches.append(f"prior run {key} mismatch")
    if prior.get("selection_lock") != configuration["selection_lock"]:
        mismatches.append("prior run exact packet selection mismatch")
    if prior.get("dry_run"):
        mismatches.append("prior run is a dry-run checkpoint")
    if mismatches:
        raise ResumeMismatchError("resume validation failed: " + "; ".join(sorted(set(mismatches))))

    batch_by_key = {batch.key: batch for batch in batches}
    reusable: dict[tuple[str, str], dict[str, Any]] = {}
    issues: list[str] = []
    seen_report_keys: set[tuple[str, str]] = set()
    reports = prior.get("reports")
    if not isinstance(reports, list):
        raise ResumeMismatchError("resume validation failed: prior run has no reports array")
    for report in reports:
        if not isinstance(report, dict):
            issues.append("prior run contains a non-object batch report")
            continue
        key = (str(report.get("source")), str(report.get("policy")))
        if key in seen_report_keys:
            raise ResumeMismatchError(f"resume validation failed: duplicate prior batch report {key}")
        seen_report_keys.add(key)
        batch = batch_by_key.get(key)
        if batch is None:
            raise ResumeMismatchError(f"resume validation failed: unselected prior batch report {key}")
        if not report.get("ok") or report.get("dry_run"):
            continue
        if report.get("batch_lock") != _batch_lock(batch, configuration):
            issues.append(f"prior completed batch lock mismatch: {key}")
            continue
        if report.get("tools_observed") not in ([], None):
            issues.append(f"prior completed batch observed tools: {key}")
            continue
        event_stream = report.get("event_stream")
        if (
            not isinstance(event_stream, dict)
            or event_stream.get("parse_issues")
            or event_stream.get("terminal_failure_types")
            or event_stream.get("tools_observed")
            or not event_stream.get("terminal_ok")
        ):
            issues.append(f"prior completed batch has invalid event audit: {key}")
            continue

        expected_output = _batch_output_path(output_root, batch)
        output_value = report.get("jsonl_output")
        if not isinstance(output_value, str) or _stored_path(output_value).resolve() != expected_output.resolve():
            issues.append(f"prior completed batch output routing mismatch: {key}")
            continue
        if not expected_output.is_file():
            issues.append(f"prior completed batch output is missing: {key}")
            continue
        output_text = expected_output.read_text(encoding="utf-8")
        if report.get("jsonl_sha256") != _text_sha256(output_text):
            issues.append(f"prior completed batch output digest mismatch: {key}")
            continue
        rows, read_issues = _read_jsonl(expected_output)
        _, validation_issues = _validate_structured_result({"rows": rows}, batch)
        if read_issues or validation_issues:
            issues.append(f"prior completed batch output shape mismatch: {key}")
            continue
        reused = dict(report)
        reused["reused_from_prior_run"] = True
        reusable[key] = reused
    return reusable, issues


def _aggregate_event_reports(reports: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, int]]:
    event_counts: collections.Counter[str] = collections.Counter()
    item_counts: collections.Counter[str] = collections.Counter()
    for report in reports:
        event_stream = report.get("event_stream") or {}
        event_counts.update(event_stream.get("event_type_counts") or {})
        item_counts.update(event_stream.get("item_type_counts") or {})
    return dict(sorted(event_counts.items())), dict(sorted(item_counts.items()))


def _persist_run_state(
    *,
    reports: list[dict[str, Any]],
    batches: list[PublicBatch],
    output_root: Path,
    bundle: ValidatedBundle,
    configuration: dict[str, Any],
    resume_metadata: dict[str, Any],
    n_new_model_calls: int,
    dry_run: bool,
) -> dict[str, Any]:
    merged_path = output_root / MERGED_NAME
    run_report_path = output_root / RUN_REPORT_NAME
    merged_parts: list[str] = []
    valid_batch_count = 0
    if not dry_run:
        report_by_key = {
            (str(report.get("source")), str(report.get("policy"))): report
            for report in reports
        }
        for batch in batches:
            report = report_by_key.get(batch.key)
            if not report or not report.get("ok"):
                continue
            output_path = _batch_output_path(output_root, batch)
            if not output_path.is_file():
                raise HarnessValidationError(
                    f"valid batch output disappeared before checkpoint: {batch.key}"
                )
            merged_parts.append(output_path.read_text(encoding="utf-8"))
            valid_batch_count += 1
        _atomic_write_text(merged_path, "".join(merged_parts))

    event_type_aggregate, item_type_aggregate = _aggregate_event_reports(reports)
    tools_observed = []
    for report in reports:
        for observation in report.get("tools_observed") or []:
            tools_observed.append(
                {
                    "source": report.get("source"),
                    "policy": report.get("policy"),
                    **observation,
                }
            )
    failed = [report for report in reports if report.get("ok") is False]
    if dry_run:
        status = "dry_run"
    elif failed:
        status = "failed"
    elif len(reports) == len(batches) and valid_batch_count == len(batches):
        status = "complete"
    else:
        status = "in_progress"

    run_report = {
        "status": status,
        "dry_run": dry_run,
        "model": configuration["model_id"],
        "cli_version": configuration["cli_version"],
        "harness_sha256": configuration["harness_sha256"],
        "model_id": configuration["model_id"],
        "exact_model_id_requested": configuration["model_id"],
        "effort": configuration["effort"],
        "reasoning_effort": configuration["effort"],
        "replicate_id": configuration["replicate_id"],
        "auditor_configuration": configuration,
        "selection_lock": configuration["selection_lock"],
        "handoff_fingerprint": configuration["handoff_fingerprint"],
        "public_bundle": _display_path(bundle.public_root),
        "public_handoff_kind": bundle.handoff_kind,
        "sample_manifest": _display_path(bundle.manifest_path),
        "public_bundle_validation": bundle.validation,
        "n_batches_requested": len(batches),
        "n_batches_checkpointed": len(reports),
        "n_batches_valid": 0 if dry_run else valid_batch_count,
        "n_rows_expected": sum(len(batch.packet_ids) for batch in batches),
        "n_rows_merged": 0
        if dry_run
        else sum(int(report.get("jsonl_rows") or 0) for report in reports if report.get("ok")),
        "merged_output": _display_path(merged_path),
        "merged_output_written": not dry_run,
        "reports": reports,
        "external_model_called": n_new_model_calls > 0,
        "new_model_calls": n_new_model_calls,
        "resume": resume_metadata,
        "event_type_aggregate": event_type_aggregate,
        "item_type_aggregate": item_type_aggregate,
        "tools_observed": tools_observed,
        "session_isolation": {
            "fresh_process_per_batch": True,
            "ephemeral": True,
            "working_directory": "fresh_empty_temp_directory",
            "sandbox": "read-only",
            "skip_git_repo_check": True,
            "ignore_user_config": True,
            "ignore_rules": True,
        },
        "tool_event_enforcement": {
            "tool_availability": "not asserted",
            "mode": "post_hoc_json_event_stream_rejection",
            "batch_with_observed_tool_event_is_valid": False,
        },
        "credential_handling": {
            "mode": "existing_codex_cli_login_state",
            "credential_values_read_by_harness": False,
            "dotenv_files_accessed_by_harness": False,
            "subprocess_environment_allowlist": list(SAFE_ENVIRONMENT_KEYS),
        },
        "checkpointing": {
            "mode": "atomic_merged_output_and_run_report_after_each_batch",
            "checkpointed_batches": len(reports),
        },
        "fallback_model": None,
        "fallback_allowed": False,
    }
    _atomic_write_text(run_report_path, _json_dump(run_report) + "\n")
    return run_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", "--model-id", dest="model_id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--effort", default=DEFAULT_EFFORT)
    parser.add_argument("--replicate-id", "--replicate", default=DEFAULT_REPLICATE_ID)
    parser.add_argument("--source", action="append", help="limit to source key; repeatable")
    parser.add_argument("--policy", action="append", help="limit to policy; repeatable")
    parser.add_argument(
        "--sample-root",
        type=Path,
        default=SAMPLE_ROOT,
        help="sample root containing ai_auditor_public",
    )
    parser.add_argument(
        "--output-root",
        "--output-dir",
        dest="output_root",
        type=Path,
        default=OUT,
        help="Codex auditor output root",
    )
    parser.add_argument("--timeout-seconds", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse exact validated completed batches from output-root/run_report.json",
    )
    args = parser.parse_args(argv)

    for option, value in (
        ("--model-id", args.model_id),
        ("--effort", args.effort),
        ("--replicate-id", args.replicate_id),
    ):
        if not isinstance(value, str) or not value.strip():
            parser.error(f"{option} must be non-empty")
    if args.timeout_seconds is not None and args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")
    if args.resume and args.dry_run:
        parser.error("--resume cannot be combined with --dry-run")

    bundle = _load_validated_bundle(args.sample_root)
    batches = list(bundle.batches)
    if args.source:
        selected_sources = set(args.source)
        batches = [batch for batch in batches if batch.source in selected_sources]
    if args.policy:
        selected_policies = set(args.policy)
        batches = [batch for batch in batches if batch.policy in selected_policies]
    if not batches:
        parser.error("source/policy filters selected no public batches")

    output_root = _repo_path(args.output_root)
    resolved_output = output_root.resolve()
    resolved_public = bundle.public_root.resolve()
    if resolved_output == resolved_public or resolved_public in resolved_output.parents:
        parser.error("--output-root must not be ai_auditor_public or one of its descendants")
    output_root.mkdir(parents=True, exist_ok=True)
    selection_lock = _selection_lock(batches)
    cli_version = "not_probed_dry_run" if args.dry_run else _codex_cli_version()
    configuration = _auditor_configuration(
        model_id=args.model_id,
        effort=args.effort,
        replicate_id=args.replicate_id,
        handoff_fingerprint=bundle.handoff_fingerprint,
        selection_lock=selection_lock,
        cli_version=cli_version,
        harness_sha256=_file_sha256(Path(__file__)),
    )

    reusable: dict[tuple[str, str], dict[str, Any]] = {}
    resume_issues: list[str] = []
    prior_report_path: str | None = None
    if args.resume:
        report_path = output_root / RUN_REPORT_NAME
        if not report_path.is_file():
            parser.error(f"--resume requires an existing run report: {report_path}")
        prior = json.loads(report_path.read_text(encoding="utf-8"))
        prior_report_path = _display_path(report_path)
        reusable, resume_issues = _validated_reusable_reports(
            prior,
            batches=batches,
            configuration=configuration,
            output_root=output_root,
        )

    reports: list[dict[str, Any]] = []
    new_model_calls = 0
    resume_metadata = {
        "requested": args.resume,
        "prior_run_report": prior_report_path,
        "validated_batches_reused": len(reusable),
        "validation_issues": resume_issues,
        "new_model_calls": 0,
    }
    run_report: dict[str, Any] | None = None
    for index, batch in enumerate(batches, start=1):
        print(f"[{index}/{len(batches)}] {batch.source} {batch.policy}", flush=True)
        report = reusable.get(batch.key)
        if report is None:
            report = run_batch(
                bundle=bundle,
                batch=batch,
                configuration=configuration,
                output_root=output_root,
                timeout_seconds=args.timeout_seconds,
                dry_run=args.dry_run,
            )
            if not args.dry_run:
                new_model_calls += 1
        else:
            print("  reused exact validated batch checkpoint", flush=True)
        reports.append(report)
        resume_metadata["new_model_calls"] = new_model_calls
        run_report = _persist_run_state(
            reports=reports,
            batches=batches,
            output_root=output_root,
            bundle=bundle,
            configuration=configuration,
            resume_metadata=resume_metadata,
            n_new_model_calls=new_model_calls,
            dry_run=args.dry_run,
        )
        if not args.dry_run and report.get("ok") is False:
            print(
                "  rejected: " + "; ".join(report.get("failure_reasons") or ["unknown failure"]),
                flush=True,
            )
            break

    assert run_report is not None
    print(_json_dump(run_report))
    if args.dry_run:
        return 0
    complete = len(reports) == len(batches) and all(report.get("ok") for report in reports)
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
