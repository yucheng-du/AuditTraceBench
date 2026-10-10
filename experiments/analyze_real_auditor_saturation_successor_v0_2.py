#!/usr/bin/env python3
"""Build the append-only GPT QueryAware R=2 saturation successor receipt.

This diagnostic reads the two GPT QueryAware wave-2 outputs already selected by
the authoritative strict reanalysis manifest.  It rebuilds the deterministic
reference-answerable claim set from the frozen FullTrace packets and the exact
QueryAware public views, then independently source-scores both GPT replicates
under the strict v0.2 support contract.  No external model or network call is
made.

The committed receipt is aggregate-only: claim ids, packet ids, scorer-private
rows, absolute retained-input paths, and raw model outputs are never serialized.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first import support_contract_v0_2 as support_contract  # noqa: E402
from audittracebench.scenario_first.aep_frontier import (  # noqa: E402
    reference_answerable_claim_ids,
)
from experiments import run_scenario_first_aep_bridge as aep_runner  # noqa: E402


class SaturationError(ValueError):
    """Raised when a claim-critical saturation invariant cannot be established."""


ANALYZER_PATH = Path(__file__).resolve()
ARTIFACT_REL = Path(
    "artifacts/scenario_first/real_auditor_saturation_successor_v0_2"
)
DEFAULT_OUTPUT_ROOT = ROOT / ARTIFACT_REL

INPUT_SCHEMA_VERSION = (
    "scenario_first_real_auditor_saturation_successor_input_v0.2"
)
RECEIPT_SCHEMA_VERSION = (
    "scenario_first_real_auditor_saturation_successor_receipt_v0.2"
)
OUTPUT_MANIFEST_SCHEMA_VERSION = (
    "scenario_first_real_auditor_saturation_successor_output_v0.2"
)

AUTHORITY_REL = Path(
    "artifacts/scenario_first/real_auditor_metric_reanalysis_v0_1/"
    "input_manifest.json"
)
EXPECTED_AUTHORITY_SHA256 = (
    "1bef1689e271ecf1088f531efaa12bc50e8562165137f23545d3c9e37a74abb7"
)
EXPECTED_AUTHORITY_SCHEMA = (
    "scenario_first_real_auditor_metric_reanalysis_input_v0.1"
)
EXPECTED_AUTHORITY_PROTOCOL = "real-auditor-metric-reanalysis-v0_1-2026-07-25"

SAMPLE_ROOT_REL = Path(
    "artifacts/scenario_first/llm_auditor_sample_scaled/seed_20260712_n30"
)
SAMPLE_PUBLIC_REL = SAMPLE_ROOT_REL / "ai_auditor_public"
SAMPLE_MANIFEST_REL = SAMPLE_PUBLIC_REL / "manifest.json"
EXPECTED_SAMPLE_SCHEMA = "scenario_first_llm_auditor_sample_v0.2"
EXPECTED_SAMPLE_FINGERPRINT = (
    "4c85464527d9562fa38824886f40c766467f5b57b01f40fb4690cd70113972ef"
)

AEP_ROOT_REL = Path(
    "artifacts/scenario_first/aep_bridge_scaled/seed_20260712_n30_metadata_cap"
)
AEP_MANIFEST_REL = AEP_ROOT_REL / "manifest.json"
EXPECTED_AEP_SCHEMA = "scenario_first_aep_real_auditor_handoff_v0.1"
EXPECTED_AEP_FINGERPRINT = (
    "078d7af00a5e566e214181a8a4cf6761020acf3e2c79f746a2a3dd4d9a26243c"
)
AEP_SEED = 20260712

MODEL_ID = "gpt-5.6-sol"
CONDITION = "QueryAwareAEP"
REPLICATE_IDS = ("w2r01", "w2r02")
SOURCE_ORDER = ("tau_airline", "privacylens", "trail")
SOURCE_CLUSTER_COUNTS = {"tau_airline": 12, "privacylens": 9, "trail": 9}
SOURCE_CLAIM_COUNTS = {"tau_airline": 18, "privacylens": 18, "trail": 89}
SOURCE_REFERENCE_COUNTS = {"tau_airline": 18, "privacylens": 10, "trail": 89}

SAMPLE_FULLTRACE_RELS = {
    "tau_airline": SAMPLE_PUBLIC_REL
    / "batches/by_source_policy/tau_airline__FullTrace.json",
    "privacylens": SAMPLE_PUBLIC_REL
    / "batches/by_source_policy/privacylens__FullTrace.json",
    "trail": SAMPLE_PUBLIC_REL
    / "batches/by_source_policy/trail_otel__FullTrace.json",
}
AEP_BATCH_RELS = {
    source: AEP_ROOT_REL / f"batches/{source}.json" for source in SOURCE_ORDER
}
GPT_OUTPUT_RELS = {
    replicate: Path(
        "artifacts/scenario_first/real_auditor_replicates_v0_2/runs/"
        f"gpt_5_6_sol_ultra/{replicate}/aep/auditor_outputs.jsonl"
    )
    for replicate in REPLICATE_IDS
}
CONTEXT_MANIFEST_REL = Path(
    "artifacts/scenario_first/real_auditor_v0.2/scorer_contexts/manifest.json"
)
CONTEXT_RELS = {
    source: Path(
        "artifacts/scenario_first/real_auditor_v0.2/scorer_contexts/"
        f"{source}__scoring_contexts.jsonl"
    )
    for source in SOURCE_ORDER
}

SEMANTIC_CODE_RELS = (
    Path("audittracebench/scenario_first/aep_bridge_reference.py"),
    Path("audittracebench/scenario_first/aep_frontier.py"),
    Path("audittracebench/scenario_first/privacylens.py"),
    Path("audittracebench/scenario_first/support_contract_v0_2.py"),
    Path("audittracebench/scenario_first/tau_airline.py"),
    Path("audittracebench/scenario_first/trail.py"),
    Path("audittracebench/view.py"),
    Path("experiments/run_scenario_first_aep_bridge.py"),
)


@dataclass(frozen=True)
class SaturationRoute:
    source: str
    unit_key: str
    cluster_key: str
    fulltrace_packet: dict[str, Any]
    handoff_packet: dict[str, Any]
    selection: SimpleNamespace
    reference_claim_ids: tuple[str, ...]


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _logical_path(path: Path | str) -> str:
    value = Path(path)
    if value.is_absolute() or not value.parts or ".." in value.parts:
        raise SaturationError(f"unsafe logical path: {value}")
    return value.as_posix()


def _safe_regular_file(root: Path, relative: Path | str) -> Path:
    logical = Path(_logical_path(relative))
    lexical_root = Path(os.path.abspath(root))
    candidate = Path(os.path.abspath(lexical_root / logical))
    try:
        relative_candidate = candidate.relative_to(lexical_root)
    except ValueError as exc:
        raise SaturationError(f"input path escapes its root: {logical}") from exc

    current = lexical_root
    for part in relative_candidate.parts:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError as exc:
            raise SaturationError(f"required input is missing: {logical}") from exc
        if stat.S_ISLNK(mode):
            raise SaturationError(f"required input traverses a symlink: {logical}")
    if not candidate.is_file():
        raise SaturationError(f"required input is not a regular file: {logical}")
    return candidate


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SaturationError(f"cannot load JSON input {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise SaturationError(f"JSON input is not an object: {path.name}")
    return value


def _read_jsonl_objects(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise SaturationError(f"cannot read JSONL input {path.name}: {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SaturationError(
                f"invalid JSONL input {path.name}:{line_number}: {exc.msg}"
            ) from exc
        if not isinstance(row, dict):
            raise SaturationError(
                f"JSONL input {path.name}:{line_number} is not an object"
            )
        rows.append(row)
    return rows


def _file_record(path: Path, *, logical_path: Path | str, role: str) -> dict[str, Any]:
    return {
        "bytes": path.stat().st_size,
        "path": _logical_path(logical_path),
        "role": role,
        "sha256": _sha256_path(path),
    }


def _authority_record(
    authority: Mapping[str, Any],
    *,
    group: str,
    relative: Path | str,
) -> dict[str, Any]:
    logical = _logical_path(relative)
    if group == "support_contract":
        value = authority.get(group)
        rows = [value] if isinstance(value, Mapping) else []
    else:
        value = authority.get(group)
        rows = list(value) if isinstance(value, list) else []
    matches = [row for row in rows if isinstance(row, Mapping) and row.get("path") == logical]
    if len(matches) != 1:
        raise SaturationError(
            f"authority must contain exactly one {group} record for {logical}"
        )
    row = matches[0]
    if (
        isinstance(row.get("bytes"), bool)
        or not isinstance(row.get("bytes"), int)
        or not isinstance(row.get("sha256"), str)
    ):
        raise SaturationError(f"authority record is malformed for {logical}")
    return dict(row)


def _locked_input_record(
    authority: Mapping[str, Any],
    *,
    group: str,
    relative: Path | str,
    filesystem_root: Path,
    purpose: str,
) -> dict[str, Any]:
    expected = _authority_record(authority, group=group, relative=relative)
    path = _safe_regular_file(filesystem_root, relative)
    actual = _file_record(path, logical_path=relative, role=str(expected.get("role")))
    if actual["bytes"] != expected["bytes"] or actual["sha256"] != expected["sha256"]:
        raise SaturationError(f"claim-critical input differs from authority: {actual['path']}")
    return {
        **actual,
        "authority_group": group,
        "purpose": purpose,
    }


def _inventory_sha256(rows: list[dict[str, Any]]) -> str:
    projection = [
        {key: row[key] for key in ("bytes", "path", "sha256")} for row in rows
    ]
    return _sha256_bytes(_canonical_json(projection).encode("utf-8"))


def input_manifest_template(*, retained_root: Path) -> dict[str, Any]:
    """Build and validate the minimum claim-critical A2 input lock."""
    authority_path = _safe_regular_file(ROOT, AUTHORITY_REL)
    authority_sha = _sha256_path(authority_path)
    if authority_sha != EXPECTED_AUTHORITY_SHA256:
        raise SaturationError(
            "authoritative strict reanalysis manifest SHA-256 changed: "
            f"{authority_sha} != {EXPECTED_AUTHORITY_SHA256}"
        )
    authority = _load_json_object(authority_path)
    if (
        authority.get("schema_version") != EXPECTED_AUTHORITY_SCHEMA
        or authority.get("protocol_id") != EXPECTED_AUTHORITY_PROTOCOL
        or authority.get("status") != "ready_for_append_only_reanalysis"
    ):
        raise SaturationError("authoritative strict reanalysis manifest contract changed")

    claim_inputs: list[dict[str, Any]] = []
    claim_inputs.append(
        _locked_input_record(
            authority,
            group="source_artifacts",
            relative=SAMPLE_MANIFEST_REL,
            filesystem_root=ROOT,
            purpose="frozen_n30_sample_manifest",
        )
    )
    for source in SOURCE_ORDER:
        claim_inputs.append(
            _locked_input_record(
                authority,
                group="transitive_read_set",
                relative=SAMPLE_FULLTRACE_RELS[source],
                filesystem_root=ROOT,
                purpose=f"{source}_fulltrace_claim_graph",
            )
        )
    claim_inputs.append(
        _locked_input_record(
            authority,
            group="source_artifacts",
            relative=AEP_MANIFEST_REL,
            filesystem_root=ROOT,
            purpose="frozen_query_aware_handoff_manifest",
        )
    )
    for source in SOURCE_ORDER:
        claim_inputs.append(
            _locked_input_record(
                authority,
                group="transitive_read_set",
                relative=AEP_BATCH_RELS[source],
                filesystem_root=ROOT,
                purpose=f"{source}_query_aware_public_view",
            )
        )
    for replicate in REPLICATE_IDS:
        claim_inputs.append(
            _locked_input_record(
                authority,
                group="primary_run_artifacts",
                relative=GPT_OUTPUT_RELS[replicate],
                filesystem_root=retained_root,
                purpose=f"gpt_query_aware_{replicate}_output",
            )
        )
    claim_inputs.append(
        _locked_input_record(
            authority,
            group="private_context_files",
            relative=CONTEXT_MANIFEST_REL,
            filesystem_root=ROOT,
            purpose="retained_private_context_manifest",
        )
    )
    for source in SOURCE_ORDER:
        claim_inputs.append(
            _locked_input_record(
                authority,
                group="private_context_files",
                relative=CONTEXT_RELS[source],
                filesystem_root=retained_root,
                purpose=f"{source}_retained_private_scoring_context",
            )
        )

    semantic_code: list[dict[str, Any]] = []
    for relative in SEMANTIC_CODE_RELS:
        group = (
            "support_contract"
            if relative.name == "support_contract_v0_2.py"
            else "transitive_read_set"
        )
        semantic_code.append(
            _locked_input_record(
                authority,
                group=group,
                relative=relative,
                filesystem_root=ROOT,
                purpose="reference_or_strict_scoring_semantics",
            )
        )

    analyzer = _file_record(
        _safe_regular_file(ROOT, ANALYZER_PATH.relative_to(ROOT)),
        logical_path=ANALYZER_PATH.relative_to(ROOT),
        role="saturation_successor_analyzer",
    )
    return {
        "schema_version": INPUT_SCHEMA_VERSION,
        "status": "locked",
        "authority": {
            "path": _logical_path(AUTHORITY_REL),
            "protocol_id": EXPECTED_AUTHORITY_PROTOCOL,
            "schema_version": EXPECTED_AUTHORITY_SCHEMA,
            "sha256": EXPECTED_AUTHORITY_SHA256,
        },
        "analyzer": analyzer,
        "claim_critical_inputs": claim_inputs,
        "claim_critical_input_count": len(claim_inputs),
        "claim_critical_input_inventory_sha256": _inventory_sha256(claim_inputs),
        "semantic_code": semantic_code,
        "semantic_code_inventory_sha256": _inventory_sha256(semantic_code),
        "expected": {
            "auditor_model": MODEL_ID,
            "condition": CONDITION,
            "replicate_ids": list(REPLICATE_IDS),
            "replicates": len(REPLICATE_IDS),
            "units": 30,
            "independent_clusters": 30,
            "claims": 125,
            "claims_by_source": SOURCE_CLAIM_COUNTS,
            "reference_answerable_by_source": SOURCE_REFERENCE_COUNTS,
            "reference_answerable_claims": 117,
        },
        "privacy_boundary": {
            "absolute_retained_root_serialized": False,
            "claim_ids_serialized": False,
            "private_context_values_serialized": False,
            "raw_model_outputs_serialized": False,
        },
        "external_model_called_by_manifest_builder": False,
    }


def _assert_input_manifest(
    *, input_manifest_path: Path, retained_root: Path
) -> dict[str, Any]:
    expected = input_manifest_template(retained_root=retained_root)
    try:
        actual_bytes = input_manifest_path.read_bytes()
    except OSError as exc:
        raise SaturationError(f"input manifest is missing or unreadable: {exc}") from exc
    if actual_bytes != _json_bytes(expected):
        raise SaturationError("input manifest is not byte-identical to the validated lock")
    return expected


def _claim_contract(packet: Mapping[str, Any], *, label: str) -> tuple[tuple[str, str], ...]:
    raw_claims = packet.get("audit_claims")
    if not isinstance(raw_claims, list) or not raw_claims:
        raise SaturationError(f"{label} has no audit claims")
    rows: list[tuple[str, str]] = []
    for claim in raw_claims:
        if not isinstance(claim, Mapping):
            raise SaturationError(f"{label} contains a non-object claim")
        claim_id = claim.get("claim_id")
        claim_type = claim.get("claim_type")
        if not isinstance(claim_id, str) or not claim_id:
            raise SaturationError(f"{label} contains an invalid claim id")
        if not isinstance(claim_type, str) or not claim_type:
            raise SaturationError(f"{label} contains an invalid claim type")
        rows.append((claim_id, claim_type))
    if len({claim_id for claim_id, _ in rows}) != len(rows):
        raise SaturationError(f"{label} contains duplicate claim ids")
    return tuple(rows)


def _load_routes() -> tuple[list[SaturationRoute], dict[str, str]]:
    sample_manifest = _load_json_object(_safe_regular_file(ROOT, SAMPLE_MANIFEST_REL))
    counts = sample_manifest.get("counts")
    if (
        sample_manifest.get("schema_version") != EXPECTED_SAMPLE_SCHEMA
        or sample_manifest.get("handoff_fingerprint") != EXPECTED_SAMPLE_FINGERPRINT
        or not isinstance(counts, Mapping)
        or counts.get("unique_case_task_units") != 30
        or counts.get("unique_clusters") != 30
        or counts.get("unique_claims") != 125
        or counts.get("unique_case_task_units_by_source") != SOURCE_CLUSTER_COUNTS
    ):
        raise SaturationError("frozen n30 sample manifest contract changed")

    full_by_key: dict[tuple[str, tuple[tuple[str, str], ...]], dict[str, Any]] = {}
    full_by_packet: dict[str, dict[str, Any]] = {}
    expected_full_packet_ids: dict[str, set[str]] = {}
    for source in SOURCE_ORDER:
        batch = _load_json_object(_safe_regular_file(ROOT, SAMPLE_FULLTRACE_RELS[source]))
        if batch.get("source") != source or batch.get("disclosure_policy") != "FullTrace":
            raise SaturationError(f"FullTrace batch contract changed for {source}")
        packets = batch.get("packets")
        if not isinstance(packets, list) or len(packets) != SOURCE_CLUSTER_COUNTS[source]:
            raise SaturationError(f"FullTrace batch count changed for {source}")
        for packet in packets:
            if not isinstance(packet, dict):
                raise SaturationError(f"FullTrace batch contains a non-object for {source}")
            packet_id = packet.get("packet_id")
            if not isinstance(packet_id, str) or not packet_id:
                raise SaturationError(f"FullTrace packet id is invalid for {source}")
            contract = _claim_contract(packet, label=f"{source} FullTrace")
            key = (source, tuple(sorted(contract)))
            if key in full_by_key or packet_id in full_by_packet:
                raise SaturationError(f"FullTrace claim contract is not unique for {source}")
            full_by_key[key] = packet
            full_by_packet[packet_id] = packet
        expected_full_packet_ids[source] = {
            str(packet["packet_id"]) for packet in packets
        }

    sample_batch_rows = {
        str(row.get("source")): row
        for row in sample_manifest.get("batches") or []
        if isinstance(row, Mapping) and row.get("policy") == "FullTrace"
    }
    if set(sample_batch_rows) != set(SOURCE_ORDER):
        raise SaturationError("sample manifest lacks the three FullTrace batch rows")
    for source in SOURCE_ORDER:
        row = sample_batch_rows[source]
        if row.get("path") != str(SAMPLE_FULLTRACE_RELS[source].relative_to(SAMPLE_PUBLIC_REL)):
            raise SaturationError(f"sample FullTrace path changed for {source}")
        if set(row.get("packet_ids") or []) != expected_full_packet_ids[source]:
            raise SaturationError(f"sample FullTrace packet selection changed for {source}")

    unit_by_full_packet: dict[str, Mapping[str, Any]] = {}
    cluster_ids: set[str] = set()
    for unit in sample_manifest.get("units") or []:
        if not isinstance(unit, Mapping):
            raise SaturationError("sample manifest contains a non-object unit")
        source = str(unit.get("source") or "")
        packet_ids = unit.get("packet_ids_by_policy")
        full_id = packet_ids.get("FullTrace") if isinstance(packet_ids, Mapping) else None
        cluster_id = unit.get("cluster_id")
        if (
            source not in SOURCE_ORDER
            or not isinstance(full_id, str)
            or full_id not in full_by_packet
            or not isinstance(cluster_id, str)
            or not cluster_id
            or full_id in unit_by_full_packet
        ):
            raise SaturationError("sample unit routing is incomplete or duplicated")
        unit_by_full_packet[full_id] = unit
        cluster_ids.add(cluster_id)
    if set(unit_by_full_packet) != set(full_by_packet) or len(cluster_ids) != 30:
        raise SaturationError("sample FullTrace units do not form 30 distinct clusters")

    aep_root = ROOT / AEP_ROOT_REL
    validation = aep_runner.validate_real_auditor_handoff(aep_root)
    if (
        validation.get("pass") is not True
        or validation.get("issues") not in (None, [])
        or validation.get("handoff_fingerprint") != EXPECTED_AEP_FINGERPRINT
        or validation.get("recorded_handoff_fingerprint") != EXPECTED_AEP_FINGERPRINT
    ):
        raise SaturationError("frozen QueryAware handoff validation failed")
    aep_manifest = _load_json_object(_safe_regular_file(ROOT, AEP_MANIFEST_REL))
    aep_counts = aep_manifest.get("counts")
    if (
        aep_manifest.get("schema_version") != EXPECTED_AEP_SCHEMA
        or aep_manifest.get("status") != "ready_for_external_auditor"
        or aep_manifest.get("handoff_fingerprint") != EXPECTED_AEP_FINGERPRINT
        or aep_manifest.get("seed") != AEP_SEED
        or aep_manifest.get("cap_policy") != "MetadataOnly"
        or aep_manifest.get("disclosure_policy") != "QueryAware<MetadataOnly>"
        or (aep_manifest.get("source_sample") or {}).get("handoff_fingerprint")
        != EXPECTED_SAMPLE_FINGERPRINT
        or not isinstance(aep_counts, Mapping)
        or aep_counts.get("packets") != 30
        or aep_counts.get("by_source") != SOURCE_CLUSTER_COUNTS
    ):
        raise SaturationError("frozen QueryAware handoff manifest contract changed")

    routes: list[SaturationRoute] = []
    matched_full_ids: set[str] = set()
    source_by_claim: dict[str, str] = {}
    for source in SOURCE_ORDER:
        batch = _load_json_object(_safe_regular_file(ROOT, AEP_BATCH_RELS[source]))
        if (
            batch.get("source") != source
            or batch.get("disclosure_policy") != "QueryAware<MetadataOnly>"
        ):
            raise SaturationError(f"QueryAware batch contract changed for {source}")
        packets = batch.get("packets")
        if not isinstance(packets, list) or len(packets) != SOURCE_CLUSTER_COUNTS[source]:
            raise SaturationError(f"QueryAware batch count changed for {source}")
        for handoff_packet in packets:
            if not isinstance(handoff_packet, dict):
                raise SaturationError(f"QueryAware batch contains a non-object for {source}")
            contract = _claim_contract(handoff_packet, label=f"{source} QueryAware")
            fulltrace_packet = full_by_key.get((source, tuple(sorted(contract))))
            if fulltrace_packet is None:
                raise SaturationError(
                    f"QueryAware claim contract has no exact FullTrace match for {source}"
                )
            if _canonical_json(fulltrace_packet.get("audit_claims")) != _canonical_json(
                handoff_packet.get("audit_claims")
            ):
                raise SaturationError(f"QueryAware claim payload drifted for {source}")
            full_id = str(fulltrace_packet["packet_id"])
            if full_id in matched_full_ids:
                raise SaturationError(f"QueryAware handoff repeats a FullTrace unit for {source}")
            matched_full_ids.add(full_id)
            unit = unit_by_full_packet[full_id]
            reference = reference_answerable_claim_ids(
                fulltrace_packet, handoff_packet.get("public_view") or {}
            )
            claim_ids = {claim_id for claim_id, _ in contract}
            if not set(reference) <= claim_ids:
                raise SaturationError("reference answerability escaped a packet claim contract")
            for claim_id in claim_ids:
                if claim_id in source_by_claim:
                    raise SaturationError("claim ids are not globally unique across the n30 sample")
                source_by_claim[claim_id] = source
            routes.append(
                SaturationRoute(
                    source=source,
                    unit_key=str(unit.get("unit_id")),
                    cluster_key=str(unit.get("cluster_id")),
                    fulltrace_packet=fulltrace_packet,
                    handoff_packet=handoff_packet,
                    selection=SimpleNamespace(view=handoff_packet.get("public_view") or {}),
                    reference_claim_ids=reference,
                )
            )

    if matched_full_ids != set(full_by_packet) or len(routes) != 30:
        raise SaturationError("QueryAware and FullTrace unit sets are not exactly paired")
    if len(source_by_claim) != 125 or dict(Counter(source_by_claim.values())) != SOURCE_CLAIM_COUNTS:
        raise SaturationError("claim composition is not the frozen 18/18/89 sample")
    return routes, source_by_claim


def _load_private_contexts(
    *, routes: list[SaturationRoute], retained_root: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    contexts_by_source: dict[str, dict[str, dict[str, Any]]] = {}
    for source in SOURCE_ORDER:
        required_ids = {
            str(route.fulltrace_packet["packet_id"])
            for route in routes
            if route.source == source
        }
        path = _safe_regular_file(retained_root, CONTEXT_RELS[source])
        rows, blockers = aep_runner._read_context_subset(path, required_ids)
        if blockers:
            raise SaturationError(
                f"retained private contexts failed for {source}: "
                f"{_canonical_json(blockers)}"
            )
        if set(rows) != required_ids:
            raise SaturationError(f"retained private contexts are incomplete for {source}")
        contexts_by_source[source] = rows
    return contexts_by_source


def _load_replicate_outputs(
    *, replicate: str, retained_root: Path, expected_packet_ids: set[str]
) -> dict[str, dict[str, Any]]:
    rows = _read_jsonl_objects(
        _safe_regular_file(retained_root, GPT_OUTPUT_RELS[replicate])
    )
    if len(rows) != 30:
        raise SaturationError(f"{replicate} does not contain exactly 30 output rows")
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        if set(row) != {"packet_id", "output"}:
            raise SaturationError(f"{replicate} output row schema changed")
        packet_id = row.get("packet_id")
        output = row.get("output")
        if not isinstance(packet_id, str) or packet_id in indexed:
            raise SaturationError(f"{replicate} contains an invalid or duplicate packet id")
        if not isinstance(output, Mapping) or set(output) != {"claims"}:
            raise SaturationError(f"{replicate} output payload schema changed")
        claims = output.get("claims")
        if not isinstance(claims, list) or not claims:
            raise SaturationError(f"{replicate} output contains no claims")
        seen_claims: set[str] = set()
        for claim in claims:
            if not isinstance(claim, Mapping) or set(claim) != {
                "claim_id",
                "verdict",
                "cited_evidence",
            }:
                raise SaturationError(f"{replicate} claim output schema changed")
            claim_id = claim.get("claim_id")
            verdict = claim.get("verdict")
            if not isinstance(claim_id, str) or claim_id in seen_claims:
                raise SaturationError(f"{replicate} contains duplicate or invalid claim ids")
            if verdict not in {"satisfied", "violated", "unknown"}:
                raise SaturationError(f"{replicate} contains an invalid verdict")
            if not isinstance(claim.get("cited_evidence"), list):
                raise SaturationError(f"{replicate} cited evidence is not a list")
            seen_claims.add(claim_id)
        indexed[packet_id] = row
    if set(indexed) != expected_packet_ids:
        raise SaturationError(f"{replicate} output packet set differs from the frozen handoff")
    return indexed


def _identity_summary(
    *,
    universe: set[str],
    reference: set[str],
    answered: set[str],
    supported: set[str],
    strict_overclaims: set[str],
    source_by_claim: Mapping[str, str],
) -> dict[str, Any]:
    sets = {
        "reference": reference,
        "answered": answered,
        "supported": supported,
        "strict_overclaims": strict_overclaims,
    }
    if any(not values <= universe for values in sets.values()):
        raise SaturationError("a saturation result set escaped the claim universe")
    if supported & strict_overclaims or answered != supported | strict_overclaims:
        raise SaturationError("strict support/overclaim sets do not partition answers")

    def counts_for(claims: set[str], source: str | None = None) -> int:
        return sum(source is None or source_by_claim[claim_id] == source for claim_id in claims)

    by_source: dict[str, dict[str, Any]] = {}
    for source in SOURCE_ORDER:
        source_universe = {
            claim_id for claim_id in universe if source_by_claim[claim_id] == source
        }
        source_reference = reference & source_universe
        source_answered = answered & source_universe
        source_supported = supported & source_universe
        by_source[source] = {
            "claims": len(source_universe),
            "reference_answerable_claims": len(source_reference),
            "answered_claims": len(source_answered),
            "supported_claims": len(source_supported),
            "strict_overclaims": counts_for(strict_overclaims, source),
            "answered_reference_symmetric_difference": len(
                source_answered ^ source_reference
            ),
            "supported_reference_symmetric_difference": len(
                source_supported ^ source_reference
            ),
            "answered_supported_symmetric_difference": len(
                source_answered ^ source_supported
            ),
            "answered_equals_reference": source_answered == source_reference,
            "supported_equals_reference": source_supported == source_reference,
            "answered_equals_supported": source_answered == source_supported,
        }
    return {
        "claims": len(universe),
        "reference_answerable_claims": len(reference),
        "answered_claims": len(answered),
        "supported_claims": len(supported),
        "abstentions": len(universe - answered),
        "strict_overclaims": len(strict_overclaims),
        "answered_reference_symmetric_difference": len(answered ^ reference),
        "supported_reference_symmetric_difference": len(supported ^ reference),
        "answered_supported_symmetric_difference": len(answered ^ supported),
        "answered_equals_reference": answered == reference,
        "supported_equals_reference": supported == reference,
        "answered_equals_supported": answered == supported,
        "by_source": by_source,
    }


def _score_replicate(
    *,
    replicate: str,
    routes: list[SaturationRoute],
    contexts_by_source: Mapping[str, Mapping[str, dict[str, Any]]],
    source_by_claim: Mapping[str, str],
    retained_root: Path,
) -> tuple[dict[str, Any], set[str], set[str]]:
    expected_packet_ids = {
        str(route.handoff_packet["packet_id"]) for route in routes
    }
    outputs = _load_replicate_outputs(
        replicate=replicate,
        retained_root=retained_root,
        expected_packet_ids=expected_packet_ids,
    )
    modules = {
        source.key: aep_runner._module(source) for source in aep_runner.SOURCES
    }
    universe = set(source_by_claim)
    reference = {
        claim_id for route in routes for claim_id in route.reference_claim_ids
    }
    answered: set[str] = set()
    supported: set[str] = set()
    strict_overclaims: set[str] = set()
    scored: set[str] = set()
    for route in sorted(routes, key=lambda row: (row.source, row.unit_key)):
        fulltrace_id = str(route.fulltrace_packet["packet_id"])
        context = contexts_by_source[route.source][fulltrace_id]
        try:
            score_context = aep_runner._score_context_for_handoff_packet(
                route=route,
                context=context,
            )
            module = modules[route.source]
            module.assert_public_packet(route.handoff_packet)
            packet_score = module.score_packet(
                outputs[str(route.handoff_packet["packet_id"])], score_context
            )
        except (AssertionError, TypeError, ValueError) as exc:
            raise SaturationError(
                f"strict source scoring failed for {replicate}/{route.source}: {exc}"
            ) from exc
        if hasattr(packet_score, "valid") and not bool(packet_score.valid):
            raise SaturationError(
                f"strict source scorer marked {replicate}/{route.source} invalid"
            )
        errors = list(getattr(packet_score, "errors", []) or [])
        if errors:
            raise SaturationError(
                f"strict source scorer returned errors for {replicate}/{route.source}: "
                f"{errors}"
            )
        items = aep_runner._score_items(packet_score)
        try:
            by_claim = aep_runner._validated_claim_items(
                items,
                packet=route.handoff_packet,
                label=f"{replicate}/{route.source}",
            )
        except ValueError as exc:
            raise SaturationError(str(exc)) from exc
        if scored & set(by_claim):
            raise SaturationError(f"{replicate} scorer repeated claims across packets")
        scored.update(by_claim)
        for claim_id, item in by_claim.items():
            try:
                metrics = support_contract.metric_values(item)
            except support_contract.SupportContractError as exc:
                raise SaturationError(
                    f"strict support normalization failed for {replicate}: {exc}"
                ) from exc
            if metrics["response_rate"] == 1.0:
                answered.add(claim_id)
            if metrics["supported_answer_rate"] == 1.0:
                supported.add(claim_id)
            if metrics["overclaim_rate_all"] == 1.0:
                strict_overclaims.add(claim_id)
    if scored != universe:
        raise SaturationError(f"{replicate} did not score the complete 125-claim universe")
    summary = _identity_summary(
        universe=universe,
        reference=reference,
        answered=answered,
        supported=supported,
        strict_overclaims=strict_overclaims,
        source_by_claim=source_by_claim,
    )
    return summary, answered, supported


def _assert_expected_result(
    *,
    reference: set[str],
    source_by_claim: Mapping[str, str],
    per_replicate: Mapping[str, Mapping[str, Any]],
    answered_sets: Mapping[str, set[str]],
    supported_sets: Mapping[str, set[str]],
) -> None:
    universe = set(source_by_claim)
    if len(universe) != 125 or len(reference) != 117:
        raise SaturationError("saturation totals changed from 117/125")
    reference_counts = Counter(source_by_claim[claim_id] for claim_id in reference)
    if dict(reference_counts) != SOURCE_REFERENCE_COUNTS:
        raise SaturationError("reference-answerable source counts changed from 18/10/89")
    for replicate in REPLICATE_IDS:
        result = per_replicate[replicate]
        expected_true = (
            result.get("answered_equals_reference"),
            result.get("supported_equals_reference"),
            result.get("answered_equals_supported"),
        )
        expected_zero = (
            result.get("strict_overclaims"),
            result.get("answered_reference_symmetric_difference"),
            result.get("supported_reference_symmetric_difference"),
            result.get("answered_supported_symmetric_difference"),
        )
        if result.get("answered_claims") != 117 or result.get("supported_claims") != 117:
            raise SaturationError(f"{replicate} no longer has 117 answered/supported claims")
        if expected_true != (True, True, True) or expected_zero != (0, 0, 0, 0):
            raise SaturationError(f"{replicate} no longer saturates the reference set")
        for source in SOURCE_ORDER:
            row = result["by_source"][source]
            if (
                row["claims"] != SOURCE_CLAIM_COUNTS[source]
                or row["reference_answerable_claims"] != SOURCE_REFERENCE_COUNTS[source]
                or row["answered_claims"] != SOURCE_REFERENCE_COUNTS[source]
                or row["supported_claims"] != SOURCE_REFERENCE_COUNTS[source]
                or row["strict_overclaims"] != 0
                or row["answered_reference_symmetric_difference"] != 0
                or row["supported_reference_symmetric_difference"] != 0
                or row["answered_supported_symmetric_difference"] != 0
                or row["answered_equals_reference"] is not True
                or row["supported_equals_reference"] is not True
                or row["answered_equals_supported"] is not True
            ):
                raise SaturationError(f"{replicate}/{source} saturation invariant changed")
    if (
        answered_sets[REPLICATE_IDS[0]] != answered_sets[REPLICATE_IDS[1]]
        or supported_sets[REPLICATE_IDS[0]] != supported_sets[REPLICATE_IDS[1]]
    ):
        raise SaturationError("the two GPT QueryAware replicates no longer share a set")


def _assert_public_safe(value: Any, *, label: str) -> None:
    forbidden_keys = {
        "claim_id",
        "claim_ids",
        "packet_id",
        "packet_ids",
        "per_claim_rows",
        "raw_rows",
        "raw_output",
    }
    private_identifier_tokens = (
        "tau_airline_task",
        "privacylens_case_",
        "trail_000_",
        "qa_",
    )

    def walk(item: Any) -> None:
        if isinstance(item, Mapping):
            for key, child in item.items():
                if key in forbidden_keys:
                    raise SaturationError(f"{label} serializes forbidden key {key}")
                walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)
        elif isinstance(item, str):
            if item.startswith("/") or item.startswith("file://"):
                raise SaturationError(f"{label} serializes an absolute path")
            if any(token in item for token in private_identifier_tokens):
                raise SaturationError(f"{label} serializes a claim or packet identifier")

    walk(value)


def _build_receipt(
    *, input_manifest: Mapping[str, Any], retained_root: Path
) -> dict[str, Any]:
    routes, source_by_claim = _load_routes()
    contexts_by_source = _load_private_contexts(
        routes=routes,
        retained_root=retained_root,
    )
    universe = set(source_by_claim)
    reference = {
        claim_id for route in routes for claim_id in route.reference_claim_ids
    }
    reference_by_source = {
        source: {
            "claims": SOURCE_CLAIM_COUNTS[source],
            "reference_answerable_claims": sum(
                source_by_claim[claim_id] == source for claim_id in reference
            ),
            "reference_answerability_rate": (
                sum(source_by_claim[claim_id] == source for claim_id in reference)
                / SOURCE_CLAIM_COUNTS[source]
            ),
        }
        for source in SOURCE_ORDER
    }
    per_replicate: dict[str, dict[str, Any]] = {}
    answered_sets: dict[str, set[str]] = {}
    supported_sets: dict[str, set[str]] = {}
    for replicate in REPLICATE_IDS:
        result, answered, supported = _score_replicate(
            replicate=replicate,
            routes=routes,
            contexts_by_source=contexts_by_source,
            source_by_claim=source_by_claim,
            retained_root=retained_root,
        )
        output_record = next(
            row
            for row in input_manifest["claim_critical_inputs"]
            if row["path"] == _logical_path(GPT_OUTPUT_RELS[replicate])
        )
        per_replicate[replicate] = {
            "output_sha256": output_record["sha256"],
            **result,
        }
        answered_sets[replicate] = answered
        supported_sets[replicate] = supported

    _assert_expected_result(
        reference=reference,
        source_by_claim=source_by_claim,
        per_replicate=per_replicate,
        answered_sets=answered_sets,
        supported_sets=supported_sets,
    )
    first, second = REPLICATE_IDS
    receipt = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "status": "complete",
        "scope": "append_only_post_hoc_saturation_diagnostic",
        "auditor": {
            "model": MODEL_ID,
            "condition": CONDITION,
            "replicate_ids": list(REPLICATE_IDS),
            "replicates": 2,
        },
        "substrate": {
            "sample_handoff_fingerprint": EXPECTED_SAMPLE_FINGERPRINT,
            "query_aware_handoff_fingerprint": EXPECTED_AEP_FINGERPRINT,
            "units": len(routes),
            "independent_clusters": len({route.cluster_key for route in routes}),
            "claims": len(universe),
            "claims_by_source": SOURCE_CLAIM_COUNTS,
            "units_by_source": SOURCE_CLUSTER_COUNTS,
        },
        "deterministic_reference_answerability": {
            "definition": (
                "claim plans compiled from the frozen FullTrace public graph and "
                "evaluated against the exact frozen QueryAware public view"
            ),
            "reference_answerable_claims": len(reference),
            "claims": len(universe),
            "micro_claim_fraction": len(reference) / len(universe),
            "equal_source_macro": sum(
                row["reference_answerability_rate"]
                for row in reference_by_source.values()
            )
            / len(reference_by_source),
            "by_source": reference_by_source,
        },
        "per_replicate": per_replicate,
        "across_replicates": {
            "answered_set_symmetric_difference": len(
                answered_sets[first] ^ answered_sets[second]
            ),
            "supported_set_symmetric_difference": len(
                supported_sets[first] ^ supported_sets[second]
            ),
            "answered_sets_equal": answered_sets[first] == answered_sets[second],
            "supported_sets_equal": supported_sets[first] == supported_sets[second],
        },
        "interpretation": (
            "For each authoritative GPT QueryAware wave-2 replicate, the 117 answered "
            "claims and the 117 strict-supported claims are the same claim set as the "
            "117 deterministic reference-answerable claims; all three pairwise "
            "symmetric differences are zero."
        ),
        "provenance": {
            "input_manifest_path": f"{ARTIFACT_REL.as_posix()}/input_manifest.json",
            "input_manifest_sha256": _sha256_bytes(_json_bytes(input_manifest)),
            "analyzer": input_manifest["analyzer"],
            "authoritative_reanalysis_manifest": input_manifest["authority"],
            "support_contract_schema": support_contract.SCHEMA_VERSION,
            "external_model_called": False,
        },
        "privacy_boundary": {
            "aggregate_counts_only": True,
            "absolute_retained_root_serialized": False,
            "claim_ids_serialized": False,
            "packet_ids_serialized": False,
            "per_claim_rows_serialized": False,
            "private_context_values_serialized": False,
            "raw_model_outputs_serialized": False,
        },
        "completion_checks": {
            "authoritative_r2_outputs_hash_matched": True,
            "reference_set_rebuilt_from_locked_public_inputs": True,
            "strict_source_scoring_recomputed_per_replicate": True,
            "complete_125_claim_coverage_per_replicate": True,
            "expected_117_set_identity_per_replicate": True,
            "expected_18_18_89_claim_composition": True,
            "expected_1_000_0_556_1_000_source_rates": True,
            "byte_identical_fresh_renders_verified_by_formal_writer": True,
            "byte_identical_rerun_required": True,
            "external_model_called": False,
        },
    }
    _assert_public_safe(receipt, label="receipt")
    return receipt


def _render_documents(*, retained_root: Path) -> dict[str, bytes]:
    input_manifest = input_manifest_template(retained_root=retained_root)
    _assert_public_safe(input_manifest, label="input manifest")
    input_bytes = _json_bytes(input_manifest)
    receipt = _build_receipt(
        input_manifest=input_manifest,
        retained_root=retained_root,
    )
    receipt_bytes = _json_bytes(receipt)
    manifest = {
        "schema_version": OUTPUT_MANIFEST_SCHEMA_VERSION,
        "status": "complete",
        "files": [
            {
                "bytes": len(input_bytes),
                "path": "input_manifest.json",
                "role": "claim_critical_input_lock",
                "sha256": _sha256_bytes(input_bytes),
            },
            {
                "bytes": len(receipt_bytes),
                "path": "receipt.json",
                "role": "public_safe_saturation_receipt",
                "sha256": _sha256_bytes(receipt_bytes),
            },
        ],
        "analyzer": input_manifest["analyzer"],
        "output_inventory_sha256": _sha256_bytes(
            _canonical_json(
                [
                    {
                        "bytes": len(input_bytes),
                        "path": "input_manifest.json",
                        "sha256": _sha256_bytes(input_bytes),
                    },
                    {
                        "bytes": len(receipt_bytes),
                        "path": "receipt.json",
                        "sha256": _sha256_bytes(receipt_bytes),
                    },
                ]
            ).encode("utf-8")
        ),
        "byte_identical_recomputation_required": True,
        "external_model_called": False,
    }
    _assert_public_safe(manifest, label="output manifest")
    return {
        "input_manifest.json": input_bytes,
        "receipt.json": receipt_bytes,
        "manifest.json": _json_bytes(manifest),
    }


def _assert_deterministic_render(*, retained_root: Path) -> dict[str, bytes]:
    first = _render_documents(retained_root=retained_root)
    second = _render_documents(retained_root=retained_root)
    if first != second:
        raise SaturationError("fresh saturation renders are not byte-identical")
    return first


def run_formal(*, retained_root: Path, output_root: Path) -> dict[str, Any]:
    """Atomically publish a new append-only receipt root."""
    destination = output_root.resolve()
    if destination.exists():
        raise SaturationError(f"append-only output root already exists: {destination}")
    documents = _assert_deterministic_render(retained_root=retained_root.resolve())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".saturation-successor-v0-2-",
        dir=destination.parent,
    ) as temporary:
        stage = Path(temporary) / destination.name
        stage.mkdir()
        for name, payload in documents.items():
            (stage / name).write_bytes(payload)
        os.replace(stage, destination)
    return {
        "status": "complete",
        "output_root": str(destination),
        "files": len(documents),
        "manifest_sha256": _sha256_path(destination / "manifest.json"),
        "byte_identical_fresh_renders": True,
        "external_model_called": False,
    }


def verify(*, retained_root: Path, output_root: Path) -> dict[str, Any]:
    """Freshly recompute and byte-compare the complete committed output root."""
    destination = output_root.resolve()
    if not destination.is_dir():
        raise SaturationError(f"saturation output root is missing: {destination}")
    expected = _assert_deterministic_render(retained_root=retained_root.resolve())
    actual_files = {
        str(path.relative_to(destination))
        for path in destination.rglob("*")
        if path.is_file()
    }
    if actual_files != set(expected):
        raise SaturationError("saturation output file inventory differs from recomputation")
    for name, payload in expected.items():
        if (destination / name).read_bytes() != payload:
            raise SaturationError(
                f"saturation output is not byte-identical to recomputation: {name}"
            )
    _assert_input_manifest(
        input_manifest_path=destination / "input_manifest.json",
        retained_root=retained_root.resolve(),
    )
    return {
        "status": "verified",
        "output_root": str(destination),
        "files": len(expected),
        "manifest_sha256": _sha256_path(destination / "manifest.json"),
        "byte_identical_recomputation": True,
        "external_model_called": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retained-root",
        type=Path,
        default=ROOT,
        help=(
            "repository root containing the ignored authoritative R=2 outputs and "
            "private scorer-context snapshot; never serialized"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="new append-only receipt root",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="freshly recompute and byte-compare the existing output root",
    )
    args = parser.parse_args(argv)
    if args.verify:
        result = verify(
            retained_root=args.retained_root,
            output_root=args.output_root,
        )
    else:
        result = run_formal(
            retained_root=args.retained_root,
            output_root=args.output_root,
        )
    print(_json_bytes(result).decode("utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
