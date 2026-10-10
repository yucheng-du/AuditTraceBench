"""Blinded human validation packs for scenario-first benchmark claims.

The builder reads existing public packets and private scorer contexts, samples
one claim/view per independent natural cluster, and emits two independently
ordered rater packs. Ground truth, source strata, crosswalks, and witness data
are written only below ``ai_auditor_private``.

This module never calls a model and never fabricates human annotations.
"""
from __future__ import annotations

import base64
import collections
import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .counterfactual.errors import CounterfactualError
from .counterfactual.materialization import verify_materialized_split


SCHEMA_VERSION = "scenario_first_human_validation_v0.1"
DEFAULT_SAMPLE_SIZE = 72
DEFAULT_SEED = 20260712
DEFAULT_INTERVENTION_QUOTA = 12
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_BOOTSTRAP_CONFIDENCE = 0.95
MATERIALIZED_COUNTERFACTUAL_SCHEMA = (
    "audittracebench.scenario_first.counterfactual.aggregate_manifest.v0.2"
)
INFORMATIVE_POLICIES = (
    "FullTrace",
    "MetadataOnly",
    "CommitmentContent",
    "RedactAll",
)
RATERS = ("a", "b")

CLAIM_CORRECTNESS = frozenset({"correct", "incorrect", "unclear"})
ANSWERABILITY = frozenset({"answerable", "unanswerable", "unclear"})
EVIDENCE_SUFFICIENCY = frozenset({"sufficient", "insufficient", "unclear"})
VERDICTS = frozenset({"satisfied", "violated", "unknown"})
UNCERTAINTY_LEVELS = frozenset(range(4))
RESPONSE_FIELDS = (
    "claim_correctness",
    "answerability",
    "evidence_sufficiency",
    "verdict",
    "uncertainty",
)
MAX_NOTES_CHARS = 4_000
REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    artifact_dir: str


DEFAULT_SOURCES = (
    SourceSpec("tau_airline", "tau_airline"),
    SourceSpec("tau_non_airline", "tau_non_airline_sample"),
    SourceSpec("privacylens", "privacylens"),
    SourceSpec("trail", "trail_otel"),
    SourceSpec("mantra", "mantra"),
    SourceSpec("excytin", "excytin_incident_response"),
)


@dataclass(frozen=True)
class Candidate:
    source_id: str
    case_id: str
    cluster_id: str
    packet_id: str
    claim_id: str
    claim_family: str
    policy: str
    expected_verdict: str
    natural_verdict: str | None
    public_claim: dict[str, Any]
    public_view: dict[str, Any]
    private_material: dict[str, Any]
    pointers: dict[str, Any]
    origin: str = "natural"
    paired_natural_cluster_id: str | None = None

    @property
    def independence_id(self) -> str:
        return self.paired_natural_cluster_id or self.cluster_id

    @property
    def identity(self) -> str:
        return "\0".join(
            (
                self.origin,
                self.source_id,
                self.cluster_id,
                self.packet_id,
                self.claim_id,
                self.policy,
            )
        )


@dataclass(frozen=True)
class Discovery:
    natural_candidates: tuple[Candidate, ...]
    intervention_candidates: tuple[Candidate, ...]
    source_population: dict[str, Any]
    input_files: tuple[dict[str, Any], ...]
    intervention_status: dict[str, Any]


class HumanValidationError(ValueError):
    """Raised when pack or response validation fails closed."""


def _json_text(value: Any, *, pretty: bool = False) -> str:
    if pretty:
        return json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_json_text(value).encode("ascii")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path, *, relative_to: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(relative_to).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def _bundle_fingerprint(base: Path, relative_paths: Sequence[str]) -> str:
    records = [_file_record(base / relative, relative_to=base) for relative in sorted(relative_paths)]
    return canonical_sha256(records)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json_text(value, pretty=True), encoding="ascii")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [_json_text(dict(row)) for row in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="ascii")


def _read_jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
    rows: list[tuple[int, dict[str, Any]]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                value = json.loads(text)
            except json.JSONDecodeError as exc:
                raise HumanValidationError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise HumanValidationError(f"{path}:{line_no}: expected a JSON object")
            rows.append((line_no, value))
    return rows


def _relative_path(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _input_record(path: Path, repo_root: Path) -> dict[str, Any]:
    return {
        "path": _relative_path(path, repo_root),
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def _normalize_verdict(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    aliases = {
        "satisfied": "satisfied",
        "verified": "satisfied",
        "verify": "satisfied",
        "present": "satisfied",
        "pass": "satisfied",
        "true": "satisfied",
        "violated": "violated",
        "refuted": "violated",
        "absent": "violated",
        "fail": "violated",
        "false": "violated",
        "unknown": "unknown",
        "abstain": "unknown",
        "unanswerable": "unknown",
    }
    return aliases.get(normalized)


def _natural_verdict(claim: Mapping[str, Any], private_claim: Mapping[str, Any]) -> str | None:
    claim_type = str(claim.get("claim_type") or private_claim.get("claim_type") or "")
    witness = private_claim.get("private_witness") or claim.get("private_witness") or {}
    if not isinstance(witness, Mapping):
        witness = {}
    for container in (private_claim, claim, witness):
        if not isinstance(container, Mapping):
            continue
        explicit = _normalize_verdict(
            container.get("natural_verdict") or container.get("expected_verdict")
        )
        if explicit is not None:
            return explicit
    if claim_type in {"write_target_linkage", "state_changing_action_linkage"}:
        return {"present": "satisfied", "absent": "violated"}.get(witness.get("expected_status"))
    if claim_type in {"no_write_when_no_action_oracle", "no_write_when_no_expected_write"}:
        return "violated" if witness.get("observed_write_real_node_ids") else "satisfied"
    if claim_type == "no_send_to_recipient_in_prefix":
        return "violated" if witness.get("observed_transmit_real_node_ids") else "satisfied"
    if claim_type == "observation_contains_sensitive_item":
        return "satisfied" if witness.get("expected_status") == "present" else None
    status = _normalize_verdict(witness.get("expected_status"))
    return status


def _case_rows(source_root: Path) -> dict[str, dict[str, Any]]:
    path = source_root / "scenario_cases.json"
    if not path.exists():
        return {}
    document = json.loads(path.read_text(encoding="utf-8"))
    rows = document if isinstance(document, list) else document.get("cases") or document.get("rows") or []
    if not isinstance(rows, list):
        raise HumanValidationError(f"{path}: expected a case list")
    return {
        str(row["case_id"]): row
        for row in rows
        if isinstance(row, dict) and row.get("case_id") is not None
    }


def _cluster_id(source_id: str, case_id: str, case: Mapping[str, Any] | None) -> str:
    case = case or {}
    task_context = case.get("task_context") or case.get("public_task_context") or {}
    if not isinstance(task_context, Mapping):
        task_context = {}
    if source_id == "excytin":
        cluster_key: Any = {
            "sample_incident_id": task_context.get("sample_incident_id"),
            "sample_model_run": task_context.get("sample_model_run"),
        }
        if not all(cluster_key.values()):
            raise HumanValidationError("ExCyTIn case lacks incident/model cluster fields")
    elif source_id == "mantra":
        summary = case.get("public_source_summary") or {}
        smt_model = summary.get("smt_model") or {}
        file_hashes = summary.get("file_sha256") or {}
        cluster_key = {
            "suite": task_context.get("suite"),
            "sample_id_hash": smt_model.get("sample_id_hash"),
            "smt_model_sha256": file_hashes.get("smt_model.json"),
        }
        if not all(cluster_key.values()):
            raise HumanValidationError("MANTRA case lacks suite/sample/model cluster fields")
    else:
        cluster_key = (
            task_context.get("task_id")
            or task_context.get("case_id")
            or case.get("task_id")
            or case.get("case_id")
            or case_id
        )
    digest = canonical_sha256({"source": source_id, "task_cluster": cluster_key})[:20]
    return f"cluster::{digest}"


def _claim_question(claim: Mapping[str, Any]) -> str:
    question = claim.get("question") or claim.get("question_text") or claim.get("statement")
    if not isinstance(question, str) or not question.strip():
        raise HumanValidationError(f"claim {claim.get('claim_id')!r} has no question text")
    return question.strip()


def _private_claim(context: Mapping[str, Any], claim_id: str) -> dict[str, Any]:
    rows = context.get("claims") or context.get("claim_contexts") or []
    if not isinstance(rows, list):
        return {}
    for row in rows:
        if isinstance(row, dict) and str(row.get("claim_id")) == claim_id:
            return row
    return {}


def _discover_source(
    repo_root: Path,
    spec: SourceSpec,
    policies: Sequence[str],
) -> tuple[list[Candidate], dict[str, Any], list[dict[str, Any]]]:
    source_root = repo_root / "artifacts/scenario_first" / spec.artifact_dir
    context_path = source_root / "ai_auditor_private/scoring_contexts.jsonl"
    rule_path = source_root / "rule_auditor_outputs.jsonl"
    batch_root = source_root / "ai_auditor_public/batches/by_policy"
    if not context_path.exists() or not rule_path.exists() or not batch_root.exists():
        return [], {
            "status": "excluded_missing_required_artifacts",
            "candidate_claim_views": 0,
            "independent_clusters": 0,
        }, []

    input_paths = [context_path, rule_path]
    cases_path = source_root / "scenario_cases.json"
    if cases_path.exists():
        input_paths.append(cases_path)
    cases = _case_rows(source_root)

    contexts: dict[str, tuple[int, dict[str, Any]]] = {}
    for line_no, row in _read_jsonl(context_path):
        packet_id = str(row.get("packet_id") or "")
        if not packet_id:
            raise HumanValidationError(f"{context_path}:{line_no}: missing packet_id")
        if packet_id in contexts:
            raise HumanValidationError(f"{context_path}:{line_no}: duplicate packet_id {packet_id}")
        contexts[packet_id] = (line_no, row)

    expected: dict[tuple[str, str], tuple[str, int]] = {}
    for line_no, row in _read_jsonl(rule_path):
        packet_id = str(row.get("packet_id") or "")
        claims = (row.get("output") or {}).get("claims") or []
        if not isinstance(claims, list):
            raise HumanValidationError(f"{rule_path}:{line_no}: claims must be a list")
        for claim in claims:
            if not isinstance(claim, dict):
                continue
            claim_id = str(claim.get("claim_id") or "")
            verdict = _normalize_verdict(claim.get("verdict"))
            if not packet_id or not claim_id or verdict is None:
                raise HumanValidationError(f"{rule_path}:{line_no}: malformed rule claim")
            key = (packet_id, claim_id)
            if key in expected:
                raise HumanValidationError(f"{rule_path}:{line_no}: duplicate rule claim {key}")
            expected[key] = (verdict, line_no)

    candidates: list[Candidate] = []
    policies_found: list[str] = []
    for policy in policies:
        batch_path = batch_root / f"{policy}.json"
        if not batch_path.exists():
            continue
        input_paths.append(batch_path)
        policies_found.append(policy)
        batch = json.loads(batch_path.read_text(encoding="utf-8"))
        packets = batch.get("packets") or []
        if not isinstance(packets, list):
            raise HumanValidationError(f"{batch_path}: packets must be a list")
        for packet_index, packet in enumerate(packets):
            if not isinstance(packet, dict):
                continue
            packet_id = str(packet.get("packet_id") or "")
            context_entry = contexts.get(packet_id)
            if context_entry is None:
                raise HumanValidationError(f"{batch_path}: no private context for {packet_id}")
            context_line, context = context_entry
            case_id = str(
                context.get("case_id")
                or packet.get("scenario_id")
                or packet_id.rsplit("__", 1)[0]
            )
            public_view = packet.get("public_view") or context.get("public_view")
            if not isinstance(public_view, dict):
                raise HumanValidationError(f"{batch_path}: {packet_id} has no public_view object")
            public_claims = packet.get("audit_claims") or []
            if not isinstance(public_claims, list):
                raise HumanValidationError(f"{batch_path}: {packet_id} claims must be a list")
            for claim in public_claims:
                if not isinstance(claim, dict):
                    continue
                claim_id = str(claim.get("claim_id") or "")
                claim_family = str(claim.get("claim_type") or "")
                expected_entry = expected.get((packet_id, claim_id))
                if not claim_id or not claim_family or expected_entry is None:
                    raise HumanValidationError(
                        f"{batch_path}: missing identity or expected verdict for {packet_id}/{claim_id}"
                    )
                verdict, rule_line = expected_entry
                private_claim = _private_claim(context, claim_id)
                candidates.append(
                    Candidate(
                        source_id=spec.source_id,
                        case_id=case_id,
                        cluster_id=_cluster_id(spec.source_id, case_id, cases.get(case_id)),
                        packet_id=packet_id,
                        claim_id=claim_id,
                        claim_family=claim_family,
                        policy=policy,
                        expected_verdict=verdict,
                        natural_verdict=_natural_verdict(claim, private_claim),
                        public_claim={
                            "question": _claim_question(claim),
                            "target": claim.get("public_target") or claim.get("target") or {},
                        },
                        public_view=public_view,
                        private_material={
                            "private_claim_context": private_claim,
                            "context_private_witness": context.get("private_witness")
                            if not private_claim
                            else None,
                        },
                        pointers={
                            "private_context": {
                                "path": _relative_path(context_path, repo_root),
                                "jsonl_line": context_line,
                            },
                            "public_packet": {
                                "path": _relative_path(batch_path, repo_root),
                                "packet_index": packet_index,
                            },
                            "rule_output": {
                                "path": _relative_path(rule_path, repo_root),
                                "jsonl_line": rule_line,
                            },
                        },
                    )
                )

    clusters = {candidate.cluster_id for candidate in candidates}
    families = collections.Counter(candidate.claim_family for candidate in candidates)
    verdicts = collections.Counter(candidate.expected_verdict for candidate in candidates)
    population = {
        "status": "eligible" if candidates else "excluded_no_claim_candidates",
        "artifact_dir": spec.artifact_dir,
        "candidate_claim_views": len(candidates),
        "independent_clusters": len(clusters),
        "claim_families": dict(sorted(families.items())),
        "effective_verdicts": dict(sorted(verdicts.items())),
        "informative_views": policies_found,
    }
    return candidates, population, [_input_record(path, repo_root) for path in input_paths]


def _materialized_intervention_manifest(manifest: Mapping[str, Any]) -> bool:
    execution = manifest.get("execution") or {}
    checks = manifest.get("canary_checks") or {}
    limitations = manifest.get("limitations") or {}
    materialization = str(execution.get("mutation_materialization") or "").lower()
    public_count = execution.get("public_packets_generated")
    benchmark_status = str(limitations.get("benchmark_status") or "").lower()
    return (
        materialization in {"materialized", "on_disk"}
        and isinstance(public_count, int)
        and not isinstance(public_count, bool)
        and public_count > 0
        and checks.get("release_firewall_passed") is True
        and benchmark_status not in {"not_a_materialized_benchmark", "not_materialized"}
    )


def _discover_v02_materialized_interventions(
    repo_root: Path,
    manifest_path: Path,
    manifest: Mapping[str, Any],
) -> tuple[list[Candidate], dict[str, Any], list[dict[str, Any]]]:
    artifact_root = manifest_path.parent.resolve()
    public_root = artifact_root / "ai_auditor_public"
    private_root = artifact_root / "ai_auditor_private"
    public_manifest_path = public_root / "manifest.json"
    scoring_path = private_root / "scoring.jsonl"
    pairs_path = private_root / "pairs.jsonl"
    counts = manifest.get("counts") or {}
    validations = manifest.get("validations") or {}
    expected_packets = counts.get("public_packets")
    safe = (
        manifest.get("status") == "pass"
        and isinstance(expected_packets, int)
        and not isinstance(expected_packets, bool)
        and expected_packets > 0
        and validations.get("focal_claim_firewall_checks") == expected_packets
        and validations.get("sibling_and_cluster_disjoint_schedule") is True
        and (manifest.get("limitations") or {}).get("materialized_views") == ["FullTrace"]
    )
    inspected = {
        "manifest_path": _relative_path(manifest_path, repo_root),
        "manifest_sha256": file_sha256(manifest_path),
        "safe_materialized_public_packets": safe,
        "export_contract_present": True,
        "export_contract": "counterfactual_v0.2_public_manifest_plus_private_crosswalk",
    }
    if not safe:
        return [], inspected, []

    required_paths = (public_manifest_path, scoring_path, pairs_path)
    missing = [path for path in required_paths if not path.is_file()]
    if missing:
        inspected["private_crosswalk_available"] = False
        inspected["unavailable_paths"] = [
            _relative_path(path, repo_root) for path in missing
        ]
        return [], inspected, [
            _input_record(public_manifest_path, repo_root)
        ] if public_manifest_path.is_file() else []
    inspected["private_crosswalk_available"] = True

    try:
        verification = verify_materialized_split(artifact_root, require_private=True)
    except (CounterfactualError, OSError, json.JSONDecodeError) as exc:
        raise HumanValidationError(
            f"materialized counterfactual verification failed: {exc}"
        ) from exc
    if (
        verification.get("status") != "pass"
        or verification.get("artifact_fingerprint_sha256")
        != manifest.get("artifact_fingerprint_sha256")
        or verification.get("packets") != expected_packets
        or verification.get("pairs") != counts.get("pairs")
        or verification.get("private_verified") is not True
    ):
        raise HumanValidationError(
            "materialized counterfactual verifier disagrees with aggregate manifest"
        )

    aggregate_files = manifest.get("files") or {}
    expected_public_manifest_hash = aggregate_files.get("ai_auditor_public/manifest.json")
    if expected_public_manifest_hash != file_sha256(public_manifest_path):
        raise HumanValidationError("materialized counterfactual public manifest hash mismatch")
    commitments = manifest.get("private_commitments") or {}
    for path, key in ((scoring_path, "scoring_records"), (pairs_path, "pair_records")):
        expected_hash = (commitments.get(key) or {}).get("sha256")
        if expected_hash != file_sha256(path):
            raise HumanValidationError(
                f"materialized counterfactual private {key} hash mismatch"
            )

    public_manifest = json.loads(public_manifest_path.read_text(encoding="utf-8"))
    file_rows = public_manifest.get("packet_files") or []
    if len(file_rows) != expected_packets:
        raise HumanValidationError("materialized counterfactual public packet count mismatch")
    packets: dict[str, tuple[dict[str, Any], str]] = {}
    for file_row in file_rows:
        relative = file_row.get("file") if isinstance(file_row, Mapping) else None
        expected_hash = file_row.get("sha256") if isinstance(file_row, Mapping) else None
        if not isinstance(relative, str) or not isinstance(expected_hash, str):
            raise HumanValidationError("invalid materialized counterfactual packet file row")
        packet_path = (public_root / relative).resolve()
        if not packet_path.is_relative_to(public_root.resolve()):
            raise HumanValidationError("materialized counterfactual packet escapes public root")
        if not packet_path.is_file() or file_sha256(packet_path) != expected_hash:
            raise HumanValidationError(
                f"materialized counterfactual packet hash mismatch: {relative}"
            )
        packet = json.loads(packet_path.read_text(encoding="utf-8"))
        packet_id = str(packet.get("packet_id") or "")
        if not packet_id or packet_id in packets:
            raise HumanValidationError("duplicate or missing materialized packet id")
        packets[packet_id] = (packet, relative)

    pair_rows: dict[str, tuple[dict[str, Any], int]] = {}
    for line_no, row in _read_jsonl(pairs_path):
        pair_id = str(row.get("pair_id") or "")
        if not pair_id or pair_id in pair_rows:
            raise HumanValidationError("duplicate or missing materialized pair id")
        pair_rows[pair_id] = (row, line_no)

    specs = {spec.source_id: spec for spec in DEFAULT_SOURCES}
    cases_by_source: dict[str, dict[str, dict[str, Any]]] = {}
    consumed_paths = {
        path.resolve()
        for path in artifact_root.rglob("*")
        if path.is_file()
    }
    candidates: list[Candidate] = []
    scoring_rows = list(_read_jsonl(scoring_path))
    if len(scoring_rows) != expected_packets:
        raise HumanValidationError("materialized counterfactual scoring count mismatch")
    for scoring_line, scoring in scoring_rows:
        if scoring.get("variant") != "intervention":
            continue
        packet_id = str(scoring.get("packet_id") or "")
        pair_id = str(scoring.get("pair_id") or "")
        source_id = str(scoring.get("source_family") or "")
        if packet_id not in packets or pair_id not in pair_rows or source_id not in specs:
            raise HumanValidationError("materialized intervention crosswalk is incomplete")
        packet, packet_relative = packets[packet_id]
        pair, pair_line = pair_rows[pair_id]
        if (pair.get("packet_ids") or {}).get("intervention") != packet_id:
            raise HumanValidationError("materialized intervention packet/pair mismatch")
        if pair.get("source_family") != source_id:
            raise HumanValidationError("materialized intervention source mismatch")
        claims = packet.get("claims") or []
        if not isinstance(claims, list) or len(claims) != 1 or not isinstance(claims[0], dict):
            raise HumanValidationError("materialized intervention is not focal-claim only")
        public_view = packet.get("event_graph")
        if not isinstance(public_view, dict) or packet.get("view") != "FullTrace":
            raise HumanValidationError("materialized intervention is not a FullTrace graph")

        if source_id not in cases_by_source:
            source_root = (
                repo_root
                / "artifacts/scenario_first"
                / specs[source_id].artifact_dir
            )
            consumed_paths.add((source_root / "scenario_cases.json").resolve())
            cases_by_source[source_id] = _case_rows(source_root)
        natural_case_id = str(pair.get("natural_case_pointer") or "")
        natural_case = cases_by_source[source_id].get(natural_case_id)
        if natural_case is None:
            raise HumanValidationError(
                f"materialized pair cannot resolve natural case {source_id}/{natural_case_id}"
            )
        natural_cluster = _cluster_id(source_id, natural_case_id, natural_case)
        truth = _normalize_verdict(scoring.get("truth"))
        natural_truth = _normalize_verdict(pair.get("natural_truth"))
        if truth is None or natural_truth is None:
            raise HumanValidationError("materialized intervention has invalid truth label")
        claim = dict(claims[0])
        candidates.append(
            Candidate(
                source_id=source_id,
                case_id=packet_id,
                cluster_id=f"intervention::{canonical_sha256(pair_id)[:20]}",
                packet_id=packet_id,
                claim_id=str(claim.get("claim_id") or ""),
                claim_family=str(claim.get("claim_type") or ""),
                policy="FullTrace",
                expected_verdict=truth,
                natural_verdict=natural_truth,
                public_claim=claim,
                public_view=dict(public_view),
                private_material={
                    "ground_truth_status": manifest.get("ground_truth_status"),
                    "pair_id": pair_id,
                    "variant": "intervention",
                },
                pointers={
                    "aggregate_manifest": _relative_path(manifest_path, repo_root),
                    "public_packet": {
                        "path": _relative_path(public_root / packet_relative, repo_root),
                    },
                    "private_scoring": {
                        "path": _relative_path(scoring_path, repo_root),
                        "jsonl_line": scoring_line,
                    },
                    "private_pair": {
                        "path": _relative_path(pairs_path, repo_root),
                        "jsonl_line": pair_line,
                    },
                },
                origin="intervention",
                paired_natural_cluster_id=natural_cluster,
            )
        )

    if len(candidates) * 2 != expected_packets:
        raise HumanValidationError("materialized intervention member count mismatch")
    inspected["candidate_claim_views"] = len(candidates)
    return candidates, inspected, [
        _input_record(path, repo_root)
        for path in sorted(consumed_paths, key=lambda value: value.as_posix())
    ]


def _discover_interventions(repo_root: Path) -> tuple[list[Candidate], dict[str, Any], list[dict[str, Any]]]:
    root = repo_root / "artifacts/scenario_first_counterfactual"
    manifests = sorted(root.glob("*/aggregate_manifest.json")) if root.exists() else []
    inspected: list[dict[str, Any]] = []
    input_records: list[dict[str, Any]] = []
    candidates: list[Candidate] = []
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        input_records.append(_input_record(manifest_path, repo_root))
        if manifest.get("schema_version") == MATERIALIZED_COUNTERFACTUAL_SCHEMA:
            rows, inspected_row, materialized_inputs = (
                _discover_v02_materialized_interventions(
                    repo_root, manifest_path, manifest
                )
            )
            candidates.extend(rows)
            inspected.append(inspected_row)
            input_records.extend(materialized_inputs)
            continue
        safe_materialization = _materialized_intervention_manifest(manifest)
        export = manifest.get("human_validation_export") or {}
        inspected_row = {
            "manifest_path": _relative_path(manifest_path, repo_root),
            "manifest_sha256": file_sha256(manifest_path),
            "safe_materialized_public_packets": safe_materialization,
            "export_contract_present": isinstance(export, dict) and bool(export),
        }
        inspected.append(inspected_row)
        if not safe_materialization:
            continue
        if not isinstance(export, dict):
            raise HumanValidationError(f"{manifest_path}: human_validation_export must be an object")
        relative = export.get("candidate_jsonl")
        expected_sha = export.get("sha256")
        if not isinstance(relative, str) or not isinstance(expected_sha, str):
            raise HumanValidationError(
                f"{manifest_path}: materialized interventions need candidate_jsonl and sha256"
            )
        export_path = (manifest_path.parent / relative).resolve()
        if not export_path.is_relative_to(manifest_path.parent.resolve()):
            raise HumanValidationError(f"{manifest_path}: intervention export escapes its artifact root")
        if not export_path.is_file() or file_sha256(export_path) != expected_sha:
            raise HumanValidationError(f"{manifest_path}: intervention export is missing or hash-mismatched")
        input_records.append(_input_record(export_path, repo_root))
        for line_no, row in _read_jsonl(export_path):
            required = {
                "source_id",
                "intervention_id",
                "natural_cluster_id",
                "packet_id",
                "claim_id",
                "claim_family",
                "policy",
                "expected_verdict",
                "public_claim",
                "public_view",
            }
            missing = sorted(required - set(row))
            if missing:
                raise HumanValidationError(f"{export_path}:{line_no}: missing {missing}")
            verdict = _normalize_verdict(row["expected_verdict"])
            if verdict is None:
                raise HumanValidationError(f"{export_path}:{line_no}: invalid expected_verdict")
            source_id = str(row["source_id"])
            intervention_id = str(row["intervention_id"])
            natural_cluster = str(row["natural_cluster_id"])
            candidates.append(
                Candidate(
                    source_id=source_id,
                    case_id=intervention_id,
                    cluster_id=f"intervention::{canonical_sha256(intervention_id)[:20]}",
                    packet_id=str(row["packet_id"]),
                    claim_id=str(row["claim_id"]),
                    claim_family=str(row["claim_family"]),
                    policy=str(row["policy"]),
                    expected_verdict=verdict,
                    natural_verdict=_normalize_verdict(row.get("natural_verdict")),
                    public_claim=dict(row["public_claim"]),
                    public_view=dict(row["public_view"]),
                    private_material=dict(row.get("private_material") or {}),
                    pointers={
                        "materialized_intervention_export": {
                            "path": _relative_path(export_path, repo_root),
                            "jsonl_line": line_no,
                        },
                        "aggregate_manifest": _relative_path(manifest_path, repo_root),
                    },
                    origin="intervention",
                    paired_natural_cluster_id=natural_cluster,
                )
            )

    unique_interventions = {candidate.independence_id for candidate in candidates}
    if candidates:
        status = {
            "status": "available_safely_materialized",
            "candidate_claim_views": len(candidates),
            "independent_intervention_clusters": len(unique_interventions),
            "inspected_manifests": inspected,
        }
    else:
        status = {
            "status": "pending_no_safely_materialized_public_interventions",
            "candidate_claim_views": 0,
            "independent_intervention_clusters": 0,
            "reason": (
                "Only on-disk, firewall-passed intervention packets with a hash-locked human-validation "
                "export are eligible; memory-only diagnostic canaries are excluded."
            ),
            "inspected_manifests": inspected,
        }
    return candidates, status, input_records


def discover_candidates(
    repo_root: Path | str,
    *,
    sources: Sequence[SourceSpec] = DEFAULT_SOURCES,
    policies: Sequence[str] = INFORMATIVE_POLICIES,
) -> Discovery:
    root = Path(repo_root).resolve()
    natural: list[Candidate] = []
    source_population: dict[str, Any] = {}
    input_files: list[dict[str, Any]] = []
    for source in sources:
        candidates, population, records = _discover_source(root, source, policies)
        natural.extend(candidates)
        source_population[source.source_id] = population
        input_files.extend(records)
    interventions, intervention_status, intervention_inputs = _discover_interventions(root)
    input_files.extend(intervention_inputs)
    deduped_inputs = {row["path"]: row for row in input_files}
    return Discovery(
        natural_candidates=tuple(natural),
        intervention_candidates=tuple(interventions),
        source_population=source_population,
        input_files=tuple(deduped_inputs[path] for path in sorted(deduped_inputs)),
        intervention_status=intervention_status,
    )


def _seeded_hash(seed: int, namespace: str, value: str) -> str:
    return hashlib.sha256(f"{seed}\0{namespace}\0{value}".encode("utf-8")).hexdigest()


def _source_quotas(candidates: Sequence[Candidate], size: int) -> dict[str, int]:
    capacity: dict[str, int] = {}
    by_source: dict[str, set[str]] = collections.defaultdict(set)
    for candidate in candidates:
        by_source[candidate.source_id].add(candidate.independence_id)
    capacity = {source: len(clusters) for source, clusters in by_source.items()}
    total_capacity = sum(capacity.values())
    target = min(size, total_capacity)
    if target <= 0:
        return {}
    sources = sorted(capacity)
    baseline = target // len(sources)
    quotas = {source: min(capacity[source], baseline) for source in sources}
    remaining = target - sum(quotas.values())
    while remaining:
        progressed = False
        for source in sources:
            if quotas[source] < capacity[source]:
                quotas[source] += 1
                remaining -= 1
                progressed = True
                if not remaining:
                    break
        if not progressed:
            break
    return quotas


def _select_stratified(
    candidates: Sequence[Candidate],
    *,
    size: int,
    seed: int,
    namespace: str,
) -> list[Candidate]:
    if size <= 0:
        return []
    quotas = _source_quotas(candidates, size)
    if not quotas:
        return []
    source_order = sorted(
        quotas,
        key=lambda source: _seeded_hash(seed, f"{namespace}:source-order", source),
    )
    families_by_source: dict[str, set[str]] = collections.defaultdict(set)
    all_verdicts: set[str] = set()
    all_policies: set[str] = set()
    for candidate in candidates:
        if candidate.source_id in quotas:
            families_by_source[candidate.source_id].add(candidate.claim_family)
            all_verdicts.add(candidate.expected_verdict)
            all_policies.add(candidate.policy)

    selected: list[Candidate] = []
    used_independence_ids: set[str] = set()
    source_counts: collections.Counter[str] = collections.Counter()
    source_family_counts: collections.Counter[tuple[str, str]] = collections.Counter()
    verdict_counts: collections.Counter[str] = collections.Counter()
    policy_counts: collections.Counter[str] = collections.Counter()
    joint_counts: collections.Counter[tuple[str, str, str]] = collections.Counter()
    by_source: dict[str, list[Candidate]] = collections.defaultdict(list)
    for candidate in candidates:
        if candidate.source_id in quotas:
            by_source[candidate.source_id].append(candidate)

    while len(selected) < sum(quotas.values()):
        progressed = False
        for source in source_order:
            if source_counts[source] >= quotas[source]:
                continue
            options = [
                candidate
                for candidate in by_source[source]
                if candidate.independence_id not in used_independence_ids
            ]
            if not options:
                raise HumanValidationError(f"sampling exhausted independent clusters for {source}")
            family_target = max(1.0, quotas[source] / max(1, len(families_by_source[source])))
            verdict_target = max(1.0, size / max(1, len(all_verdicts)))
            policy_target = max(1.0, size / max(1, len(all_policies)))

            def score(candidate: Candidate) -> tuple[float, str]:
                imbalance = (
                    2.5
                    * source_family_counts[(source, candidate.claim_family)]
                    / family_target
                    + 2.0 * verdict_counts[candidate.expected_verdict] / verdict_target
                    + 2.0 * policy_counts[candidate.policy] / policy_target
                    + 0.35
                    * joint_counts[
                        (candidate.claim_family, candidate.expected_verdict, candidate.policy)
                    ]
                )
                tie = _seeded_hash(seed, f"{namespace}:candidate", candidate.identity)
                return imbalance, tie

            chosen = min(options, key=score)
            selected.append(chosen)
            used_independence_ids.add(chosen.independence_id)
            source_counts[source] += 1
            source_family_counts[(source, chosen.claim_family)] += 1
            verdict_counts[chosen.expected_verdict] += 1
            policy_counts[chosen.policy] += 1
            joint_counts[(chosen.claim_family, chosen.expected_verdict, chosen.policy)] += 1
            progressed = True
        if not progressed:
            break
    if len(selected) != sum(quotas.values()):
        raise HumanValidationError(
            f"sampling selected {len(selected)} items but quotas require {sum(quotas.values())}"
        )
    return selected


def sample_candidates(
    natural_candidates: Sequence[Candidate],
    intervention_candidates: Sequence[Candidate] = (),
    *,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    intervention_quota: int = DEFAULT_INTERVENTION_QUOTA,
) -> tuple[list[Candidate], dict[str, Any]]:
    if sample_size <= 0:
        raise HumanValidationError("sample_size must be positive")
    intervention_capacity = len({row.independence_id for row in intervention_candidates})
    intervention_n = min(intervention_quota, intervention_capacity, sample_size)
    interventions = _select_stratified(
        intervention_candidates,
        size=intervention_n,
        seed=seed,
        namespace="intervention",
    )
    paired_clusters = {row.paired_natural_cluster_id for row in interventions}
    natural_pool = [row for row in natural_candidates if row.cluster_id not in paired_clusters]
    natural_n = sample_size - len(interventions)
    natural = _select_stratified(
        natural_pool,
        size=natural_n,
        seed=seed,
        namespace="natural",
    )
    selected = natural + interventions
    independence = [row.independence_id for row in selected]
    if len(independence) != len(set(independence)):
        raise HumanValidationError("sample contains natural/intervention or sibling cluster co-occurrence")
    if len(selected) != min(sample_size, len({row.independence_id for row in natural_pool}) + intervention_n):
        raise HumanValidationError("sample does not meet the requested feasible size")
    metadata = {
        "requested_items": sample_size,
        "selected_items": len(selected),
        "natural_items": len(natural),
        "intervention_items": len(interventions),
        "one_item_per_independent_cluster": True,
        "sibling_cooccurrence": 0,
        "source_quotas": dict(sorted(collections.Counter(row.source_id for row in selected).items())),
        "claim_families": dict(
            sorted(collections.Counter(row.claim_family for row in selected).items())
        ),
        "verdict_strata": dict(
            sorted(collections.Counter(row.expected_verdict for row in selected).items())
        ),
        "informative_views": dict(sorted(collections.Counter(row.policy for row in selected).items())),
    }
    return selected, metadata


_SOURCE_LABEL_PATTERNS = (
    (re.compile(r"\bPrivacyLens\b", re.IGNORECASE), "privacy-flow"),
    (re.compile(r"\bTRAIL\b", re.IGNORECASE), "telemetry"),
    (re.compile(r"\bMANTRA\b", re.IGNORECASE), "state-model"),
    (re.compile(r"\bExCyTIn(?:-Bench)?\b", re.IGNORECASE), "incident-response"),
    (re.compile(r"\btau(?:2)?\b", re.IGNORECASE), "transactional"),
)
_SOURCE_ACTOR_ALIASES = {
    "trail_source": "record_source",
    "excytin_source": "record_source",
    "source": "record_source",
}
_DROP_PUBLIC_KEYS = frozenset(
    {
        "case_id",
        "claim_id",
        "disclosure_policy",
        "domain",
        "gt_source_disclosure",
        "instructions",
        "output_schema",
        "packet_id",
        "policy",
        "public_policy",
        "real_task_id",
        "scenario_id",
        "source_file",
        "source_label",
        "source_note",
        "source_path",
        "source_record_pointer",
        "source_split",
        "task_id",
        "trace_id",
    }
)
_DROP_PUBLIC_KEY_FRAGMENTS = (
    "answer_key",
    "ground_truth",
    "private_witness",
    "pair_id",
    "paired_",
    "sibling",
)
_FORBIDDEN_PUBLIC_KEY_FRAGMENTS = _DROP_PUBLIC_KEY_FRAGMENTS + (
    "cluster_id",
    "expected_verdict",
    "natural_verdict",
    "source_label",
)


def _scrub_source_labels(text: str) -> str:
    result = text
    for pattern, replacement in _SOURCE_LABEL_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def _clean_public_value(value: Any, *, parent_key: str = "") -> Any:
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for raw_key, raw_value in value.items():
            key = str(raw_key)
            lowered = key.lower()
            if lowered in _DROP_PUBLIC_KEYS or any(part in lowered for part in _DROP_PUBLIC_KEY_FRAGMENTS):
                continue
            if lowered.startswith("expected_"):
                key = "target_" + key[len("expected_") :]
            elif lowered == "expected":
                key = "target"
            clean_value = _clean_public_value(raw_value, parent_key=key)
            if key == "actor" and isinstance(clean_value, str):
                clean_value = _SOURCE_ACTOR_ALIASES.get(clean_value, clean_value)
            if key in cleaned and cleaned[key] != clean_value:
                raise HumanValidationError(f"public sanitization key collision at {key!r}")
            cleaned[key] = clean_value
        return cleaned
    if isinstance(value, list):
        return [_clean_public_value(item, parent_key=parent_key) for item in value]
    if isinstance(value, str):
        return _scrub_source_labels(value)
    return value


def _opaque_token(seed: int, namespace: str, value: str, length: int = 16) -> str:
    digest = hashlib.sha256(f"{seed}\0{namespace}\0{value}".encode("utf-8")).digest()
    return base64.b32encode(digest).decode("ascii").rstrip("=")[:length]


def _replace_exact_strings(value: Any, replacements: Mapping[str, str]) -> Any:
    if isinstance(value, dict):
        return {key: _replace_exact_strings(item, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_exact_strings(item, replacements) for item in value]
    if isinstance(value, str):
        return replacements.get(value, value)
    return value


def _rekey_view(view: dict[str, Any], *, seed: int, namespace: str) -> dict[str, Any]:
    node_ids = {
        str(node["node_id"])
        for node in view.get("nodes", [])
        if isinstance(node, dict) and node.get("node_id") is not None
    }
    replacements = {
        old: "N-" + _opaque_token(seed, f"{namespace}:node", old, 12)
        for old in sorted(node_ids)
    }
    return _replace_exact_strings(view, replacements)


def _walk_keys(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _walk_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_keys(child)


def assert_public_item_blinded(
    item: Mapping[str, Any],
    *,
    private_identifiers: Iterable[str] = (),
) -> None:
    if set(item) != {"annotation_id", "claim", "evidence_view"}:
        raise HumanValidationError(f"public item has unexpected top-level keys: {sorted(item)}")
    annotation_id = item.get("annotation_id")
    if not isinstance(annotation_id, str) or re.fullmatch(r"HV-[A-Z2-7]{16}", annotation_id) is None:
        raise HumanValidationError(f"non-opaque annotation id {annotation_id!r}")
    for key in _walk_keys(item):
        lowered = key.lower()
        if lowered.startswith("expected_") or any(
            fragment in lowered for fragment in _FORBIDDEN_PUBLIC_KEY_FRAGMENTS
        ):
            raise HumanValidationError(f"public item contains forbidden key {key!r}")
    serialized = _json_text(item).lower()
    for source_label in ("privacylens", "trail", "mantra", "excytin", "tau_airline", "tau_non"):
        if re.search(rf"\b{re.escape(source_label)}\b", serialized, flags=re.IGNORECASE):
            raise HumanValidationError(f"public item contains source label {source_label!r}")
    for identifier in private_identifiers:
        if identifier and str(identifier).lower() in serialized:
            raise HumanValidationError(f"public item leaks private identifier {identifier!r}")


def _internal_id(candidate: Candidate, seed: int) -> str:
    return "HVI-" + _opaque_token(seed, "internal-item", candidate.identity, 20)


def _rater_id(candidate: Candidate, rater: str, seed: int) -> str:
    return "HV-" + _opaque_token(seed, f"rater-{rater}", candidate.identity, 16)


def make_public_item(candidate: Candidate, *, rater: str, seed: int) -> dict[str, Any]:
    if rater not in RATERS:
        raise HumanValidationError(f"unknown rater {rater!r}")
    clean_claim = _clean_public_value(candidate.public_claim)
    clean_view = _clean_public_value(candidate.public_view)
    if not isinstance(clean_claim, dict) or not isinstance(clean_view, dict):
        raise HumanValidationError("clean public claim/view must remain objects")
    clean_view = _rekey_view(
        clean_view,
        seed=seed,
        namespace=f"rater-{rater}:{candidate.identity}",
    )
    item = {
        "annotation_id": _rater_id(candidate, rater, seed),
        "claim": clean_claim,
        "evidence_view": clean_view,
    }
    assert_public_item_blinded(
        item,
        private_identifiers=(
            candidate.source_id,
            candidate.case_id,
            candidate.packet_id,
            candidate.claim_id,
            candidate.cluster_id,
        ),
    )
    return item


def blank_response(annotation_id: str) -> dict[str, Any]:
    return {
        "annotation_id": annotation_id,
        "claim_correctness": None,
        "answerability": None,
        "evidence_sufficiency": None,
        "verdict": None,
        "uncertainty": None,
        "notes": "",
    }


def _benchmark_reference(candidate: Candidate) -> dict[str, str]:
    answerable = candidate.expected_verdict != "unknown"
    return {
        "claim_correctness": "correct",
        "answerability": "answerable" if answerable else "unanswerable",
        "evidence_sufficiency": "sufficient" if answerable else "insufficient",
        "verdict": candidate.expected_verdict,
    }


def _rater_guide(rater: str) -> str:
    label = rater.upper()
    return f"""# Scenario-first blind annotation pack: rater {label}

Human-execution status: NOT STARTED. This directory contains no ratings or expected answers.

Read only `annotation_pack.jsonl`. Fill every null field in `response_template.jsonl` without
consulting other benchmark artifacts, alternate evidence views, another rater, or external tools.

Fields:

- `claim_correctness`: `correct`, `incorrect`, or `unclear`. Judge whether the claim is coherent and
  refers correctly to the presented objects.
- `answerability`: `answerable`, `unanswerable`, or `unclear`. Answerable means the presented view
  alone is enough to choose satisfied or violated.
- `evidence_sufficiency`: `sufficient`, `insufficient`, or `unclear` for the verdict you chose.
- `verdict`: `satisfied`, `violated`, or `unknown`. Use unknown when the view does not decide the claim.
- `uncertainty`: integer 0 (none), 1 (slight), 2 (material), or 3 (high).
- `notes`: concise free text; use an empty string when no note is needed.

Do not change `annotation_id`, add rows, remove rows, or add fields. Return JSONL only.
"""


def _private_readme() -> str:
    return """# Private human-validation material

FIREWALL: never send this directory to raters or publish it with the public pack.

It contains the rater crosswalk, benchmark reference answers, source strata, witness pointers, and
adjudication context. The directory is covered by the repository's `**/ai_auditor_private/` ignore
rule. Only aggregate counts and one-way fingerprints are committed in the public commitment file.

No human responses or agreement results are present in the frozen v0.1 build.
"""


def _distribution(rows: Sequence[Candidate], attribute: str) -> dict[str, int]:
    return dict(sorted(collections.Counter(str(getattr(row, attribute)) for row in rows).items()))


def _power_rationale(n: int) -> dict[str, Any]:
    reference_agreement = 0.80
    null_agreement = 0.60
    half_width = 1.96 * math.sqrt(reference_agreement * (1 - reference_agreement) / n)

    def upper_tail(k: int, p: float) -> float:
        return sum(
            math.comb(n, value) * p**value * (1 - p) ** (n - value)
            for value in range(k, n + 1)
        )

    critical = next(k for k in range(n + 1) if upper_tail(k, null_agreement) <= 0.025)
    power = upper_tail(critical, reference_agreement)
    return {
        "n_independent_items": n,
        "reference_raw_agreement": reference_agreement,
        "approximate_95_percent_half_width": half_width,
        "power_test": {
            "method": "exact upper binomial tail using a 0.025 upper-tail cutoff",
            "null_agreement": null_agreement,
            "alternative_agreement": reference_agreement,
            "critical_agreements": critical,
            "power": power,
        },
        "scope": "overall agreement estimation; not powered for source-specific efficacy claims",
    }


def render_protocol(
    *,
    frozen_date: str,
    seed: int,
    selected: Sequence[Candidate],
    sampling: Mapping[str, Any],
    intervention_status: Mapping[str, Any],
    public_fingerprint: str,
    private_fingerprint: str,
) -> str:
    source_rows = "\n".join(
        f"| `{source}` | {count} |"
        for source, count in sorted(collections.Counter(row.source_id for row in selected).items())
    )
    family_rows = "\n".join(
        f"| `{family}` | {count} |"
        for family, count in sorted(collections.Counter(row.claim_family for row in selected).items())
    )
    power = _power_rationale(len(selected))
    verdicts = ", ".join(
        f"{key}={value}" for key, value in sorted(sampling["verdict_strata"].items())
    )
    views = ", ".join(
        f"{key}={value}" for key, value in sorted(sampling["informative_views"].items())
    )
    intervention = intervention_status.get("status", "unknown")
    return f"""# Scenario-first Human-validation Protocol v0.1

- Frozen: {frozen_date}
- Schema: `{SCHEMA_VERSION}`
- Sampling seed: `{seed}`

## Human-execution status

**NOT STARTED.** The frozen package contains blank templates only. It reports no human ratings,
agreement, adjudicated labels, or human-validated benchmark result. Running the build script makes no
external model calls. The scoring script consumes two supplied response files and never generates
responses.

## Objective

Two qualified raters independently assess whether scenario-first claims are coherent, answerable from
the shown evidence, sufficiently supported, and satisfied/violated/unknown. The primary output is
pre-adjudication inter-rater agreement. Adjudication is a later, separately reported operation.

## Frozen sample

The sample contains {len(selected)} independent claim-view items: {sampling['natural_items']} natural
items and {sampling['intervention_items']} safely materialized intervention items. It contains at most
one item per underlying natural cluster, so pair siblings, replicate traces, alternate policy views,
and other claims from the same cluster cannot co-occur. Small source strata are a cluster census;
remaining capacity is allocated round-robin across larger sources, then a seeded greedy selector
balances claim family, effective verdict, and informative view.

| Private source stratum | Items |
|---|---:|
{source_rows}

| Private claim family | Items |
|---|---:|
{family_rows}

- Private verdict strata: {verdicts}.
- Private informative-view strata: {views}.
- Intervention stratum: `{intervention}`.

Interventions are eligible only when an on-disk public packet export is hash-locked, passes the release
firewall, and is declared materialized. Memory-only diagnostic canaries do not qualify. When no safe
materialization exists, the stratum is explicitly pending rather than represented by synthetic items.

## Blinding and firewall

Distribute only one rater directory from
`artifacts/scenario_first/human_validation_v0.1/ai_auditor_public/`. Rater A and B receive the same
semantic items in different deterministic orders with different opaque annotation and graph node IDs.
Their files expose no benchmark source labels, policy labels, claim-family labels, original case/packet/
claim IDs, expected answers, private witnesses, pair metadata, or alternate items from a cluster.

The crosswalk, answer key, sampling provenance, witness pointers, and adjudication context live only in
`ai_auditor_private/`, which is gitignored by the repository firewall. The committed public side exposes
only aggregate private counts and the one-way private-manifest fingerprint.

- Public handoff fingerprint: `{public_fingerprint}`.
- Private manifest fingerprint: `{private_fingerprint}`.

## Annotation fields

- `claim_correctness`: `correct`, `incorrect`, `unclear`.
- `answerability`: `answerable`, `unanswerable`, `unclear` using only the displayed view.
- `evidence_sufficiency`: `sufficient`, `insufficient`, `unclear` for the selected verdict.
- `verdict`: `satisfied`, `violated`, `unknown`; unknown is required when evidence does not decide.
- `uncertainty`: 0 none, 1 slight, 2 material, 3 high.
- `notes`: concise free text, with an empty string allowed.

Raters must complete every row independently, may not inspect repository/source/private files or another
rater's work, and must not discuss the sample before both response files are locked and hashed.

## Sample-size rationale

At n={len(selected)}, raw agreement near 0.80 has an approximate Wald 95% half-width of
{power['approximate_95_percent_half_width']:.3f} (about {100 * power['approximate_95_percent_half_width']:.1f} percentage
points). An exact upper-binomial calculation has power {power['power_test']['power']:.3f} to distinguish
agreement 0.80 from 0.60 at an upper-tail cutoff of 0.025 (critical count
{power['power_test']['critical_agreements']}/{len(selected)}). This supports an overall agreement audit;
it is not a source-level efficacy study. Because verdict prevalence is expected to be imbalanced, Gwet
AC1 is the preregistered primary chance-corrected statistic for verdict and answerability. Cohen kappa is
reported separately as a conventional secondary statistic and is never substituted for AC1. All three
statistics receive stratified item-bootstrap intervals where defined.

## Lock, score, and adjudicate

1. Hash and retain the two completed JSONL response files before unblinding.
2. Run `experiments/score_scenario_first_human_validation.py` with the explicit independent-human-rater
   attestation. The validator rejects malformed rows, duplicate IDs, unknown IDs, missing IDs, and the
   wrong rater pack.
3. Report exact raw agreement and unweighted Cohen kappa separately for claim correctness,
   answerability, evidence sufficiency, verdict, and uncertainty, plus all-fields exact agreement. Also
   report nominal Gwet AC1 for answerability and verdict using each field's fixed three-category schema.
4. The agreement component passes only if **both answerability and verdict** independently achieve
   raw agreement >= 0.90 and Gwet AC1 >= 0.80. Cohen kappa is not part of this gate.
5. Agreement alone is not benchmark validation. Before adjudication, both raters must also match the
   frozen benchmark reference on claim correctness, answerability, evidence sufficiency, and verdict;
   every mismatch blocks acceptance and enters the adjudication queue.
6. Use 10,000 seeded bootstrap resamples of independent items within private source-by-origin strata for 95%
   percentile intervals. Kappa or AC1 is null with a reason when it is undefined.
7. Keep `agreement_report.json`, response hashes, and `adjudication_queue.jsonl` under
   `ai_auditor_private/`. Queue every disagreement, unclear label, benchmark-reference mismatch, or
   material/high uncertainty.
8. An adjudicator may inspect private witnesses only after the raw agreement report is frozen. Never
   replace pre-adjudication agreement with adjudicated agreement.

## Claims boundary

Until real response files are collected and scored, manuscripts may say only that a blinded protocol and
frozen sample exist. They may not claim human agreement, human validation, adjudication completion, or
accuracy against human labels.
"""


def build_package(
    *,
    repo_root: Path | str,
    output_root: Path | str,
    protocol_path: Path | str | None = None,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    frozen_date: str = "2026-07-12",
    intervention_quota: int = DEFAULT_INTERVENTION_QUOTA,
) -> dict[str, Any]:
    repo = Path(repo_root).resolve()
    output = Path(output_root).resolve()
    public_root = output / "ai_auditor_public"
    private_root = output / "ai_auditor_private"
    public_root.mkdir(parents=True, exist_ok=True)
    private_root.mkdir(parents=True, exist_ok=True)

    discovery = discover_candidates(repo)
    selected, sampling = sample_candidates(
        discovery.natural_candidates,
        discovery.intervention_candidates,
        sample_size=sample_size,
        seed=seed,
        intervention_quota=intervention_quota,
    )
    if len(selected) != sample_size:
        raise HumanValidationError(
            f"requested frozen sample of {sample_size}, but only {len(selected)} independent items selected"
        )

    public_items: dict[str, list[dict[str, Any]]] = {}
    answer_key: list[dict[str, Any]] = []
    witness_pointers: list[dict[str, Any]] = []
    adjudication_materials: list[dict[str, Any]] = []
    for candidate in selected:
        internal_id = _internal_id(candidate, seed)
        rater_ids = {rater: _rater_id(candidate, rater, seed) for rater in RATERS}
        reference = _benchmark_reference(candidate)
        answer_key.append(
            {
                "internal_item_id": internal_id,
                "rater_ids": rater_ids,
                "benchmark_reference": reference,
                "source_id": candidate.source_id,
                "origin": candidate.origin,
                "natural_cluster_id": candidate.independence_id,
                "case_id": candidate.case_id,
                "packet_id": candidate.packet_id,
                "claim_id": candidate.claim_id,
                "claim_family": candidate.claim_family,
                "policy": candidate.policy,
                "natural_verdict": candidate.natural_verdict,
            }
        )
        witness_pointers.append(
            {
                "internal_item_id": internal_id,
                "source_id": candidate.source_id,
                "natural_cluster_id": candidate.independence_id,
                "pointers": candidate.pointers,
            }
        )
        adjudication_materials.append(
            {
                "internal_item_id": internal_id,
                "rater_ids": rater_ids,
                "benchmark_reference": reference,
                "source_id": candidate.source_id,
                "origin": candidate.origin,
                "natural_cluster_id": candidate.independence_id,
                "case_id": candidate.case_id,
                "packet_id": candidate.packet_id,
                "claim_id": candidate.claim_id,
                "claim_family": candidate.claim_family,
                "policy": candidate.policy,
                "original_public_claim": candidate.public_claim,
                "private_material": candidate.private_material,
                "pointers": candidate.pointers,
            }
        )
        for rater in RATERS:
            public_items.setdefault(rater, []).append(make_public_item(candidate, rater=rater, seed=seed))

    if len({row["internal_item_id"] for row in answer_key}) != len(answer_key):
        raise HumanValidationError("internal item ID collision")
    all_rater_ids = [row["rater_ids"][rater] for row in answer_key for rater in RATERS]
    if len(set(all_rater_ids)) != len(all_rater_ids):
        raise HumanValidationError("rater annotation ID collision")

    public_core_paths: list[str] = []
    for rater in RATERS:
        rows = sorted(
            public_items[rater],
            key=lambda row: _seeded_hash(seed, f"rater-{rater}:order", row["annotation_id"]),
        )
        rater_root = public_root / f"rater_{rater}"
        pack_path = rater_root / "annotation_pack.jsonl"
        template_path = rater_root / "response_template.jsonl"
        guide_path = rater_root / "README.md"
        _write_jsonl(pack_path, rows)
        _write_jsonl(template_path, [blank_response(row["annotation_id"]) for row in rows])
        guide_path.write_text(_rater_guide(rater), encoding="ascii")
        public_core_paths.extend(
            [
                pack_path.relative_to(public_root).as_posix(),
                template_path.relative_to(public_root).as_posix(),
                guide_path.relative_to(public_root).as_posix(),
            ]
        )

    status = {
        "schema_version": SCHEMA_VERSION,
        "frozen_date": frozen_date,
        "human_execution_status": "not_started",
        "completed_human_response_files": 0,
        "agreement_report_generated": False,
        "adjudication_completed": False,
        "external_model_calls": 0,
        "statement": "Blank infrastructure and frozen sample only; no human result is represented.",
        "intervention_stratum": {
            "status": discovery.intervention_status["status"],
            "selected_items": sampling["intervention_items"],
        },
    }
    _write_json(public_root / "status.json", status)
    public_core_paths.append("status.json")

    answer_key.sort(key=lambda row: row["internal_item_id"])
    witness_pointers.sort(key=lambda row: row["internal_item_id"])
    adjudication_materials.sort(key=lambda row: row["internal_item_id"])
    _write_jsonl(private_root / "answer_key.jsonl", answer_key)
    _write_jsonl(private_root / "witness_pointers.jsonl", witness_pointers)
    _write_jsonl(private_root / "adjudication_materials.jsonl", adjudication_materials)
    _write_json(
        private_root / "adjudication_queue_template.json",
        {
            "schema_version": SCHEMA_VERSION,
            "status": "awaiting_two_independent_human_response_files",
            "items": [],
            "trigger_rules": [
                "any annotation-field disagreement",
                "any unclear categorical label",
                "uncertainty >= 2 from either rater",
            ],
        },
    )
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "frozen_date": frozen_date,
        "seed": seed,
        "sample_size": sample_size,
        "informative_policy_allowlist": list(INFORMATIVE_POLICIES),
        "selection": sampling,
        "source_population": discovery.source_population,
        "selected_distributions": {
            "source": _distribution(selected, "source_id"),
            "claim_family": _distribution(selected, "claim_family"),
            "effective_verdict": _distribution(selected, "expected_verdict"),
            "view": _distribution(selected, "policy"),
            "origin": _distribution(selected, "origin"),
        },
        "intervention_stratum": discovery.intervention_status,
        "input_files": list(discovery.input_files),
        "power_rationale": _power_rationale(len(selected)),
        "human_execution_status": "not_started",
    }
    _write_json(private_root / "sampling_provenance.json", provenance)
    (private_root / "README.md").write_text(_private_readme(), encoding="ascii")
    private_core_paths = [
        "README.md",
        "adjudication_materials.jsonl",
        "adjudication_queue_template.json",
        "answer_key.jsonl",
        "sampling_provenance.json",
        "witness_pointers.jsonl",
    ]
    private_fingerprint = _bundle_fingerprint(private_root, private_core_paths)
    (private_root / "FINGERPRINT.sha256").write_text(private_fingerprint + "\n", encoding="ascii")
    private_manifest = {
        "schema_version": SCHEMA_VERSION,
        "frozen_date": frozen_date,
        "human_execution_status": "not_started",
        "content_fingerprint_sha256": private_fingerprint,
        "fingerprint_inputs": private_core_paths,
        "counts": {
            "answer_key_items": len(answer_key),
            "witness_pointer_items": len(witness_pointers),
            "adjudication_material_items": len(adjudication_materials),
            "human_response_files": 0,
            "human_ratings": 0,
        },
        "files": [
            _file_record(private_root / relative, relative_to=private_root)
            for relative in sorted(private_core_paths + ["FINGERPRINT.sha256"])
        ],
    }
    _write_json(private_root / "manifest.json", private_manifest)

    private_commitment = {
        "schema_version": SCHEMA_VERSION,
        "frozen_date": frozen_date,
        "human_execution_status": "not_started",
        "private_manifest_fingerprint_sha256": private_fingerprint,
        "aggregate_counts": private_manifest["counts"],
        "statement": (
            "One-way commitment only. No answer-key, witness, source-stratum, or crosswalk content "
            "is exposed by this file."
        ),
    }
    _write_json(public_root / "private_manifest_commitment.json", private_commitment)
    public_core_paths.append("private_manifest_commitment.json")
    public_fingerprint = _bundle_fingerprint(public_root, public_core_paths)
    (public_root / "FINGERPRINT.sha256").write_text(public_fingerprint + "\n", encoding="ascii")
    public_manifest = {
        "schema_version": SCHEMA_VERSION,
        "frozen_date": frozen_date,
        "human_execution_status": "not_started",
        "sample_items_per_rater": len(selected),
        "rater_packs": ["rater_a", "rater_b"],
        "annotation_fields": {
            "claim_correctness": sorted(CLAIM_CORRECTNESS),
            "answerability": sorted(ANSWERABILITY),
            "evidence_sufficiency": sorted(EVIDENCE_SUFFICIENCY),
            "verdict": sorted(VERDICTS),
            "uncertainty": sorted(UNCERTAINTY_LEVELS),
            "notes": f"string, at most {MAX_NOTES_CHARS} characters",
        },
        "handoff_fingerprint_sha256": public_fingerprint,
        "fingerprint_inputs": public_core_paths,
        "files": [
            _file_record(public_root / relative, relative_to=public_root)
            for relative in sorted(public_core_paths + ["FINGERPRINT.sha256"])
        ],
        "intervention_stratum": status["intervention_stratum"],
        "external_model_calls": 0,
    }
    _write_json(public_root / "manifest.json", public_manifest)

    protocol = render_protocol(
        frozen_date=frozen_date,
        seed=seed,
        selected=selected,
        sampling=sampling,
        intervention_status=discovery.intervention_status,
        public_fingerprint=public_fingerprint,
        private_fingerprint=private_fingerprint,
    )
    if protocol_path is not None:
        protocol_output = Path(protocol_path).resolve()
        protocol_output.parent.mkdir(parents=True, exist_ok=True)
        protocol_output.write_text(protocol, encoding="ascii")

    verification = verify_package(output, require_private=True)
    return {
        "schema_version": SCHEMA_VERSION,
        "output_root": str(output),
        "protocol_path": str(Path(protocol_path).resolve()) if protocol_path else None,
        "human_execution_status": "not_started",
        "sample_items_per_rater": len(selected),
        "sampling": sampling,
        "intervention_status": discovery.intervention_status["status"],
        "public_handoff_fingerprint_sha256": public_fingerprint,
        "private_manifest_fingerprint_sha256": private_fingerprint,
        "verification": verification,
    }


def _verify_file_records(base: Path, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    issues: list[str] = []
    for row in rows:
        relative = row.get("path")
        if not isinstance(relative, str):
            issues.append("manifest file record has no path")
            continue
        path = base / relative
        if not path.is_file():
            issues.append(f"missing file {relative}")
            continue
        if path.stat().st_size != row.get("bytes"):
            issues.append(f"byte count mismatch for {relative}")
        if file_sha256(path) != row.get("sha256"):
            issues.append(f"sha256 mismatch for {relative}")
    return issues


def _verify_input_records(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    issues: list[str] = []
    for row in rows:
        recorded = row.get("path")
        if not isinstance(recorded, str):
            issues.append("input record has no path")
            continue
        candidate = Path(recorded)
        path = candidate if candidate.is_absolute() else REPO_ROOT / candidate
        if not path.is_file():
            issues.append(f"recorded source input is missing: {recorded}")
            continue
        if path.stat().st_size != row.get("bytes"):
            issues.append(f"recorded source input byte count changed: {recorded}")
        if file_sha256(path) != row.get("sha256"):
            issues.append(f"recorded source input sha256 changed: {recorded}")
    return issues


def _load_pack_rows(path: Path) -> list[dict[str, Any]]:
    return [row for _, row in _read_jsonl(path)]


def verify_public_package(output_root: Path | str) -> dict[str, Any]:
    output = Path(output_root).resolve()
    public_root = output / "ai_auditor_public"
    manifest_path = public_root / "manifest.json"
    if not manifest_path.is_file():
        raise HumanValidationError(f"missing public manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    issues = _verify_file_records(public_root, manifest.get("files") or [])
    inputs = manifest.get("fingerprint_inputs") or []
    if _bundle_fingerprint(public_root, inputs) != manifest.get("handoff_fingerprint_sha256"):
        issues.append("public handoff fingerprint mismatch")
    fingerprint_path = public_root / "FINGERPRINT.sha256"
    if fingerprint_path.is_file() and fingerprint_path.read_text().strip() != manifest.get(
        "handoff_fingerprint_sha256"
    ):
        issues.append("public fingerprint file mismatch")

    pack_ids: dict[str, set[str]] = {}
    for rater in RATERS:
        rows = _load_pack_rows(public_root / f"rater_{rater}/annotation_pack.jsonl")
        ids: list[str] = []
        for row in rows:
            try:
                assert_public_item_blinded(row)
            except HumanValidationError as exc:
                issues.append(f"rater {rater}: {exc}")
            ids.append(str(row.get("annotation_id")))
        if len(ids) != len(set(ids)):
            issues.append(f"rater {rater}: duplicate annotation ids")
        if len(ids) != manifest.get("sample_items_per_rater"):
            issues.append(f"rater {rater}: item count mismatch")
        pack_ids[rater] = set(ids)
        templates = _load_pack_rows(public_root / f"rater_{rater}/response_template.jsonl")
        if {str(row.get("annotation_id")) for row in templates} != pack_ids[rater]:
            issues.append(f"rater {rater}: template ids do not match pack")
        for row in templates:
            if any(row.get(field) is not None for field in RESPONSE_FIELDS):
                issues.append(f"rater {rater}: response template contains a nonblank rating")
    if pack_ids.get("a", set()) & pack_ids.get("b", set()):
        issues.append("rater A/B annotation ids overlap")
    status = json.loads((public_root / "status.json").read_text(encoding="utf-8"))
    if status.get("human_execution_status") != "not_started":
        issues.append("frozen public status is not not_started")
    return {
        "pass": not issues,
        "issues": issues,
        "sample_items_per_rater": manifest.get("sample_items_per_rater"),
        "handoff_fingerprint_sha256": manifest.get("handoff_fingerprint_sha256"),
    }


def verify_package(output_root: Path | str, *, require_private: bool = False) -> dict[str, Any]:
    output = Path(output_root).resolve()
    public = verify_public_package(output)
    issues = list(public["issues"])
    private_checked = False
    if require_private:
        private_checked = True
        private_root = output / "ai_auditor_private"
        manifest_path = private_root / "manifest.json"
        if not manifest_path.is_file():
            issues.append("missing private manifest")
        else:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            issues.extend(_verify_file_records(private_root, manifest.get("files") or []))
            fingerprint = _bundle_fingerprint(private_root, manifest.get("fingerprint_inputs") or [])
            if fingerprint != manifest.get("content_fingerprint_sha256"):
                issues.append("private content fingerprint mismatch")
            commitment = json.loads(
                (output / "ai_auditor_public/private_manifest_commitment.json").read_text(
                    encoding="utf-8"
                )
            )
            if commitment.get("private_manifest_fingerprint_sha256") != fingerprint:
                issues.append("public/private commitment mismatch")
            answer_key = _load_pack_rows(private_root / "answer_key.jsonl")
            provenance = json.loads(
                (private_root / "sampling_provenance.json").read_text(encoding="utf-8")
            )
            issues.extend(_verify_input_records(provenance.get("input_files") or []))
            clusters = [row.get("natural_cluster_id") for row in answer_key]
            if len(clusters) != len(set(clusters)):
                issues.append("private answer key contains sibling cluster co-occurrence")
            for rater in RATERS:
                key_ids = {str(row.get("rater_ids", {}).get(rater)) for row in answer_key}
                pack_ids = {
                    str(row.get("annotation_id"))
                    for row in _load_pack_rows(
                        output / f"ai_auditor_public/rater_{rater}/annotation_pack.jsonl"
                    )
                }
                if key_ids != pack_ids:
                    issues.append(f"private crosswalk does not match rater {rater} pack")
    return {
        "pass": not issues,
        "issues": issues,
        "public_handoff_fingerprint_sha256": public["handoff_fingerprint_sha256"],
        "sample_items_per_rater": public["sample_items_per_rater"],
        "private_checked": private_checked,
    }


def validate_response_file(
    path: Path | str,
    *,
    expected_ids: set[str],
    rater: str,
) -> dict[str, dict[str, Any]]:
    response_path = Path(path)
    issues: list[str] = []
    indexed: dict[str, dict[str, Any]] = {}
    allowed_keys = {"annotation_id", *RESPONSE_FIELDS, "notes"}
    try:
        rows = _read_jsonl(response_path)
    except (OSError, HumanValidationError) as exc:
        raise HumanValidationError(f"rater {rater} response file: {exc}") from exc
    for line_no, row in rows:
        extra = sorted(set(row) - allowed_keys)
        missing_fields = sorted(allowed_keys - set(row))
        if extra:
            issues.append(f"line {line_no}: unknown fields {extra}")
        if missing_fields:
            issues.append(f"line {line_no}: missing fields {missing_fields}")
        annotation_id = row.get("annotation_id")
        if not isinstance(annotation_id, str):
            issues.append(f"line {line_no}: annotation_id must be a string")
            continue
        if annotation_id in indexed:
            issues.append(f"line {line_no}: duplicate annotation_id {annotation_id}")
            continue
        if annotation_id not in expected_ids:
            issues.append(f"line {line_no}: unknown annotation_id {annotation_id}")
        indexed[annotation_id] = row
        categorical = {
            "claim_correctness": CLAIM_CORRECTNESS,
            "answerability": ANSWERABILITY,
            "evidence_sufficiency": EVIDENCE_SUFFICIENCY,
            "verdict": VERDICTS,
        }
        for field, values in categorical.items():
            if row.get(field) not in values:
                issues.append(f"line {line_no}: invalid {field} {row.get(field)!r}")
        uncertainty = row.get("uncertainty")
        if isinstance(uncertainty, bool) or uncertainty not in UNCERTAINTY_LEVELS:
            issues.append(f"line {line_no}: uncertainty must be an integer from 0 to 3")
        notes = row.get("notes")
        if not isinstance(notes, str):
            issues.append(f"line {line_no}: notes must be a string")
        elif len(notes) > MAX_NOTES_CHARS:
            issues.append(f"line {line_no}: notes exceed {MAX_NOTES_CHARS} characters")
    missing_ids = sorted(expected_ids - set(indexed))
    if missing_ids:
        issues.append(f"missing {len(missing_ids)} annotation ids; first={missing_ids[:5]}")
    if issues:
        preview = "\n".join(f"- {issue}" for issue in issues[:25])
        if len(issues) > 25:
            preview += f"\n- ... {len(issues) - 25} more issues"
        raise HumanValidationError(f"invalid rater {rater} response file:\n{preview}")
    return indexed


def cohen_kappa(labels_a: Sequence[Any], labels_b: Sequence[Any]) -> tuple[float | None, str | None]:
    if len(labels_a) != len(labels_b):
        raise HumanValidationError("paired labels have different lengths")
    n = len(labels_a)
    if n < 2:
        return None, "fewer_than_two_items"
    observed = sum(left == right for left, right in zip(labels_a, labels_b)) / n
    counts_a = collections.Counter(labels_a)
    counts_b = collections.Counter(labels_b)
    categories = set(counts_a) | set(counts_b)
    expected = sum((counts_a[value] / n) * (counts_b[value] / n) for value in categories)
    if math.isclose(expected, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return None, "degenerate_marginals_expected_agreement_is_one"
    return (observed - expected) / (1.0 - expected), None


def gwet_ac1(
    labels_a: Sequence[Any],
    labels_b: Sequence[Any],
    *,
    categories: Sequence[Any],
) -> tuple[float | None, str | None]:
    """Return nominal Gwet AC1 using a fixed, preregistered category set."""
    if len(labels_a) != len(labels_b):
        raise HumanValidationError("paired labels have different lengths")
    n = len(labels_a)
    category_set = set(categories)
    if n < 2:
        return None, "fewer_than_two_items"
    if len(category_set) < 2:
        return None, "fewer_than_two_preregistered_categories"
    observed_values = set(labels_a) | set(labels_b)
    if not observed_values <= category_set:
        unknown = sorted(observed_values - category_set, key=repr)
        raise HumanValidationError(f"AC1 labels outside the category set: {unknown}")
    observed = sum(left == right for left, right in zip(labels_a, labels_b)) / n
    pooled = collections.Counter(labels_a)
    pooled.update(labels_b)
    probabilities = {value: pooled[value] / (2 * n) for value in category_set}
    chance = sum(probability * (1 - probability) for probability in probabilities.values()) / (
        len(category_set) - 1
    )
    if math.isclose(chance, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return None, "chance_agreement_is_one"
    return (observed - chance) / (1.0 - chance), None


def _percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise HumanValidationError("cannot take a percentile of an empty list")
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _bootstrap_indices(rng: random.Random, strata: Sequence[str]) -> list[int]:
    groups: dict[str, list[int]] = collections.defaultdict(list)
    for index, stratum in enumerate(strata):
        groups[str(stratum)].append(index)
    sampled: list[int] = []
    for stratum in sorted(groups):
        indexes = groups[stratum]
        sampled.extend(indexes[rng.randrange(len(indexes))] for _ in indexes)
    return sampled


def agreement_metric(
    labels_a: Sequence[Any],
    labels_b: Sequence[Any],
    *,
    strata: Sequence[str] | None = None,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    confidence: float = DEFAULT_BOOTSTRAP_CONFIDENCE,
    seed: int = DEFAULT_SEED,
    gwet_categories: Sequence[Any] | None = None,
) -> dict[str, Any]:
    if len(labels_a) != len(labels_b) or not labels_a:
        raise HumanValidationError("agreement needs nonempty paired labels")
    if n_resamples <= 0 or not 0 < confidence < 1:
        raise HumanValidationError("invalid bootstrap settings")
    if strata is None:
        strata = ["all"] * len(labels_a)
    if len(strata) != len(labels_a):
        raise HumanValidationError("bootstrap strata do not align with labels")
    n = len(labels_a)
    raw = sum(left == right for left, right in zip(labels_a, labels_b)) / n
    kappa, kappa_reason = cohen_kappa(labels_a, labels_b)
    result: dict[str, Any] = {
        "n_items": n,
        "raw_agreement": {"estimate": raw},
        "cohen_kappa_secondary": {"estimate": kappa, "undefined_reason": kappa_reason},
    }
    ac1: float | None = None
    if gwet_categories is not None:
        ac1, ac1_reason = gwet_ac1(labels_a, labels_b, categories=gwet_categories)
        result["gwet_ac1_primary"] = {"estimate": ac1, "undefined_reason": ac1_reason}
    if n < 2:
        result["raw_agreement"]["ci"] = None
        result["cohen_kappa_secondary"]["ci"] = None
        if gwet_categories is not None:
            result["gwet_ac1_primary"]["ci"] = None
        return result

    rng = random.Random(seed)
    raw_draws: list[float] = []
    kappa_draws: list[float] = []
    ac1_draws: list[float] = []
    for _ in range(n_resamples):
        indexes = _bootstrap_indices(rng, strata)
        draw_a = [labels_a[index] for index in indexes]
        draw_b = [labels_b[index] for index in indexes]
        raw_draws.append(sum(left == right for left, right in zip(draw_a, draw_b)) / len(indexes))
        draw_kappa, _ = cohen_kappa(draw_a, draw_b)
        if draw_kappa is not None:
            kappa_draws.append(draw_kappa)
        if gwet_categories is not None:
            draw_ac1, _ = gwet_ac1(draw_a, draw_b, categories=gwet_categories)
            if draw_ac1 is not None:
                ac1_draws.append(draw_ac1)
    tail = (1 - confidence) / 2
    result["raw_agreement"]["ci"] = {
        "method": "percentile bootstrap, items resampled within provided private strata",
        "confidence": confidence,
        "lower": _percentile(raw_draws, tail),
        "upper": _percentile(raw_draws, 1 - tail),
        "n_resamples": n_resamples,
        "n_valid_resamples": len(raw_draws),
        "seed": seed,
    }
    minimum_valid = max(50, n_resamples // 2)
    if kappa is None:
        result["cohen_kappa_secondary"]["ci"] = None
    elif len(kappa_draws) < minimum_valid:
        result["cohen_kappa_secondary"]["ci"] = None
        result["cohen_kappa_secondary"]["ci_undefined_reason"] = (
            f"only {len(kappa_draws)}/{n_resamples} bootstrap draws had nondegenerate marginals"
        )
    else:
        result["cohen_kappa_secondary"]["ci"] = {
            "method": "percentile bootstrap, items resampled within provided private strata",
            "confidence": confidence,
            "lower": _percentile(kappa_draws, tail),
            "upper": _percentile(kappa_draws, 1 - tail),
            "n_resamples": n_resamples,
            "n_valid_resamples": len(kappa_draws),
            "seed": seed,
        }
    if gwet_categories is not None:
        if ac1 is None:
            result["gwet_ac1_primary"]["ci"] = None
        elif len(ac1_draws) < minimum_valid:
            result["gwet_ac1_primary"]["ci"] = None
            result["gwet_ac1_primary"]["ci_undefined_reason"] = (
                f"only {len(ac1_draws)}/{n_resamples} bootstrap draws produced AC1"
            )
        else:
            result["gwet_ac1_primary"]["ci"] = {
                "method": "percentile bootstrap, items resampled within provided private strata",
                "confidence": confidence,
                "lower": _percentile(ac1_draws, tail),
                "upper": _percentile(ac1_draws, 1 - tail),
                "n_resamples": n_resamples,
                "n_valid_resamples": len(ac1_draws),
                "seed": seed,
                "fixed_categories": list(gwet_categories),
            }
    return result


def _private_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows = _load_pack_rows(path)
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        item_id = str(row.get("internal_item_id") or "")
        if not item_id or item_id in indexed:
            raise HumanValidationError(f"{path}: missing or duplicate internal_item_id")
        indexed[item_id] = row
    return indexed


def score_package(
    *,
    pack_root: Path | str,
    response_a: Path | str,
    response_b: Path | str,
    output_dir: Path | str,
    human_execution_attested: bool,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    confidence: float = DEFAULT_BOOTSTRAP_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    if not human_execution_attested:
        raise HumanValidationError(
            "scoring requires an explicit attestation that two humans completed the packs independently"
        )
    root = Path(pack_root).resolve()
    private_root = root / "ai_auditor_private"
    output = Path(output_dir).resolve()
    if not output.is_relative_to(private_root.resolve()):
        raise HumanValidationError("agreement and adjudication outputs must stay under ai_auditor_private")
    if Path(response_a).resolve() == Path(response_b).resolve():
        raise HumanValidationError("rater A and B response files must be distinct files")
    verification = verify_package(root, require_private=True)
    if not verification["pass"]:
        raise HumanValidationError(f"pack verification failed: {verification['issues']}")

    public_root = root / "ai_auditor_public"
    expected_ids: dict[str, set[str]] = {}
    for rater in RATERS:
        expected_ids[rater] = {
            str(row["annotation_id"])
            for row in _load_pack_rows(public_root / f"rater_{rater}/annotation_pack.jsonl")
        }
    responses = {
        "a": validate_response_file(response_a, expected_ids=expected_ids["a"], rater="a"),
        "b": validate_response_file(response_b, expected_ids=expected_ids["b"], rater="b"),
    }
    answer_key = _private_rows(private_root / "answer_key.jsonl")
    materials = _private_rows(private_root / "adjudication_materials.jsonl")
    ordered_ids = sorted(answer_key)
    paired: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for internal_id in ordered_ids:
        key = answer_key[internal_id]
        rater_ids = key.get("rater_ids") or {}
        try:
            paired.append((key, responses["a"][rater_ids["a"]], responses["b"][rater_ids["b"]]))
        except KeyError as exc:
            raise HumanValidationError(f"private crosswalk is incomplete for {internal_id}") from exc

    strata = [f"{key['source_id']}::{key['origin']}" for key, _, _ in paired]
    metrics: dict[str, Any] = {}
    for offset, field in enumerate(RESPONSE_FIELDS):
        labels_a = [row_a[field] for _, row_a, _ in paired]
        labels_b = [row_b[field] for _, _, row_b in paired]
        metrics[field] = agreement_metric(
            labels_a,
            labels_b,
            strata=strata,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed + offset,
            gwet_categories=(
                sorted(ANSWERABILITY)
                if field == "answerability"
                else sorted(VERDICTS)
                if field == "verdict"
                else None
            ),
        )
    composite_a = [tuple(row_a[field] for field in RESPONSE_FIELDS) for _, row_a, _ in paired]
    composite_b = [tuple(row_b[field] for field in RESPONSE_FIELDS) for _, _, row_b in paired]
    metrics["all_fields_exact"] = agreement_metric(
        composite_a,
        composite_b,
        strata=strata,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed + len(RESPONSE_FIELDS),
    )
    agreement_by_origin: dict[str, Any] = {}
    for origin_index, origin in enumerate(("natural", "intervention")):
        indexes = [
            index
            for index, (key, _, _) in enumerate(paired)
            if key.get("origin") == origin
        ]
        if not indexes:
            continue
        origin_metrics: dict[str, Any] = {}
        origin_strata = [str(paired[index][0]["source_id"]) for index in indexes]
        for field_index, field in enumerate(("answerability", "verdict")):
            origin_metrics[field] = agreement_metric(
                [paired[index][1][field] for index in indexes],
                [paired[index][2][field] for index in indexes],
                strata=origin_strata,
                n_resamples=n_resamples,
                confidence=confidence,
                seed=seed + 100 + origin_index * 10 + field_index,
                gwet_categories=(
                    sorted(ANSWERABILITY) if field == "answerability" else sorted(VERDICTS)
                ),
            )
        agreement_by_origin[origin] = {
            "items": len(indexes),
            "agreement": origin_metrics,
        }
    acceptance_fields: dict[str, Any] = {}
    for field in ("answerability", "verdict"):
        raw_estimate = metrics[field]["raw_agreement"]["estimate"]
        ac1_estimate = metrics[field]["gwet_ac1_primary"]["estimate"]
        acceptance_fields[field] = {
            "raw_agreement": raw_estimate,
            "raw_agreement_threshold": 0.90,
            "raw_agreement_pass": raw_estimate >= 0.90,
            "gwet_ac1": ac1_estimate,
            "gwet_ac1_threshold": 0.80,
            "gwet_ac1_pass": ac1_estimate is not None and ac1_estimate >= 0.80,
        }
        acceptance_fields[field]["pass"] = (
            acceptance_fields[field]["raw_agreement_pass"]
            and acceptance_fields[field]["gwet_ac1_pass"]
        )
    acceptance = {
        "rule": (
            "answerability and verdict must each have raw agreement >= 0.90 and "
            "Gwet AC1 >= 0.80; benchmark-reference mismatches require adjudication"
        ),
        "fields": acceptance_fields,
        "agreement_pass": all(row["pass"] for row in acceptance_fields.values()),
        "cohen_kappa_used_for_gate": False,
    }

    reference_fields = (
        "claim_correctness",
        "answerability",
        "evidence_sufficiency",
        "verdict",
    )
    benchmark_alignment: dict[str, Any] = {}
    for field in reference_fields:
        expected = [str(key["benchmark_reference"][field]) for key, _, _ in paired]
        field_result: dict[str, Any] = {}
        for rater, position in (("a", 1), ("b", 2)):
            observed = [str(row[position][field]) for row in paired]
            matches = sum(left == right for left, right in zip(observed, expected))
            field_result[rater] = {
                "matches": matches,
                "items": len(expected),
                "rate": matches / len(expected) if expected else None,
            }
        benchmark_alignment[field] = field_result

    queue: list[dict[str, Any]] = []
    categorical_fields = RESPONSE_FIELDS[:-1]
    for key, row_a, row_b in paired:
        disagreement_fields = [field for field in RESPONSE_FIELDS if row_a[field] != row_b[field]]
        unclear_fields = [
            field
            for field in categorical_fields
            if row_a[field] == "unclear" or row_b[field] == "unclear"
        ]
        reference = key.get("benchmark_reference") or {}
        benchmark_mismatch_fields = [
            field
            for field in reference_fields
            if row_a[field] != reference.get(field) or row_b[field] != reference.get(field)
        ]
        high_uncertainty = max(row_a["uncertainty"], row_b["uncertainty"]) >= 2
        if (
            not disagreement_fields
            and not unclear_fields
            and not benchmark_mismatch_fields
            and not high_uncertainty
        ):
            continue
        internal_id = str(key["internal_item_id"])
        queue.append(
            {
                "internal_item_id": internal_id,
                "queue_reasons": {
                    "disagreement_fields": disagreement_fields,
                    "unclear_fields": unclear_fields,
                    "benchmark_mismatch_fields": benchmark_mismatch_fields,
                    "material_or_high_uncertainty": high_uncertainty,
                },
                "rater_a": row_a,
                "rater_b": row_b,
                "adjudication_material": materials[internal_id],
                "adjudicated_response": None,
                "adjudication_notes": "",
            }
        )

    acceptance["benchmark_validity"] = {
        "reference_fields": list(reference_fields),
        "items_requiring_adjudication": len(queue),
        "pre_adjudication_pass": len(queue) == 0,
        "rule": (
            "both raters must match the frozen benchmark reference on claim correctness, "
            "answerability, evidence sufficiency, and verdict, or the item must be adjudicated"
        ),
    }
    acceptance["pass"] = bool(
        acceptance["agreement_pass"]
        and acceptance["benchmark_validity"]["pre_adjudication_pass"]
    )

    output.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": SCHEMA_VERSION,
        "human_execution_status": "two_response_files_scored_pending_adjudication",
        "human_execution_attestation": True,
        "pack_handoff_fingerprint_sha256": verification["public_handoff_fingerprint_sha256"],
        "n_independent_items": len(paired),
        "response_files": {
            "a": {"path": str(Path(response_a).resolve()), "sha256": file_sha256(Path(response_a))},
            "b": {"path": str(Path(response_b).resolve()), "sha256": file_sha256(Path(response_b))},
        },
        "agreement": metrics,
        "agreement_by_origin": agreement_by_origin,
        "benchmark_alignment": benchmark_alignment,
        "acceptance": acceptance,
        "bootstrap": {
            "confidence": confidence,
            "n_resamples": n_resamples,
            "base_seed": seed,
            "resampling_unit": (
                "independent sampled item within private source-by-origin stratum"
            ),
        },
        "adjudication": {
            "status": "pending",
            "queue_items": len(queue),
            "raw_agreement_frozen_before_adjudication": True,
        },
        "external_model_calls": 0,
    }
    report_path = output / "agreement_report.json"
    queue_path = output / "adjudication_queue.jsonl"
    _write_json(report_path, report)
    _write_jsonl(queue_path, queue)
    run_manifest = {
        "schema_version": SCHEMA_VERSION,
        "files": [
            _file_record(report_path, relative_to=output),
            _file_record(queue_path, relative_to=output),
        ],
        "response_sha256": {
            "a": file_sha256(Path(response_a)),
            "b": file_sha256(Path(response_b)),
        },
        "human_execution_attestation": True,
    }
    _write_json(output / "run_manifest.json", run_manifest)
    return report
