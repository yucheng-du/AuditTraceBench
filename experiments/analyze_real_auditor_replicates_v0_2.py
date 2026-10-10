#!/usr/bin/env python3
"""Fail-closed analysis for the preregistered n=30 real-auditor replicates.

The auditor harnesses write public-output run reports.  This analyzer validates
those reports against the frozen public handoffs, opens scorer-private contexts
only after all public/provenance checks pass, and emits aggregate-only tables.
It never invokes an external model.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first.statistics import (  # noqa: E402
    stratified_clustered_mean_interval,
)
from experiments import run_claude_scenario_first_llm_auditor_sample as claude_runner  # noqa: E402
from experiments import run_codex_scenario_first_llm_auditor_sample as codex_runner  # noqa: E402
from experiments import run_scenario_first_aep_bridge as aep_runner  # noqa: E402
from experiments import run_scenario_first_llm_auditor_sample as sample_runner  # noqa: E402


# B1 / Track-4 fork of ``analyze_real_auditor_replicates.py`` for the versioned,
# reproducible v0.2 rerun. Only the preregistration id, the two replicate ids
# (w2r01/w2r02), the artifact root, the analysis entrypoint, and the private
# scorer-context substrate change; every frozen lock (fingerprints, manifest and
# packet-selection SHAs, prompt contracts, harness SHAs, EXPECTED_UNITS=30) is
# carried over byte-for-byte. Private scorer contexts resolve against the
# byte-locked v0.2 snapshot (``--private-context-root`` / V0_2_SCORER_CONTEXT_ROOT).
INPUT_SCHEMA_VERSION = "scenario_first_real_auditor_replicates_input_v0.2"
OUTPUT_SCHEMA_VERSION = "scenario_first_real_auditor_replicates_analysis_v0.2"
PREREGISTRATION_ID = "real-auditor-replicates-v0_2-2026-07-20"
PROVENANCE_LOCK_SCHEMA_VERSION = "scenario_first_real_auditor_provenance_lock_v0.1"
CLAUDE_ATTESTATION_SCHEMA_VERSION = "scenario_first_claude_batch_contract_attestation_v0.2"
CLAUDE_ATTESTATION_DERIVATION = (
    "deterministically reconstructed from the provenance-locked Claude harness, "
    "public handoff bytes, and output schemas; not emitted by the Claude process"
)

FIXED_SAMPLE_ROOT = (
    ROOT / "artifacts/scenario_first/llm_auditor_sample_scaled/seed_20260712_n30"
)
AEP_HANDOFF_ROOT = (
    ROOT
    / "artifacts/scenario_first/aep_bridge_scaled/seed_20260712_n30_metadata_cap"
)
FIXED_SAMPLE_SCHEMA = "scenario_first_llm_auditor_sample_v0.2"
AEP_HANDOFF_SCHEMA = "scenario_first_aep_real_auditor_handoff_v0.1"
FIXED_HANDOFF_FINGERPRINT = (
    "4c85464527d9562fa38824886f40c766467f5b57b01f40fb4690cd70113972ef"
)
AEP_HANDOFF_FINGERPRINT = (
    "078d7af00a5e566e214181a8a4cf6761020acf3e2c79f746a2a3dd4d9a26243c"
)
FIXED_MANIFEST_SHA256 = "2c46408f37dc0f67868015abbe7331dc3a315c355846ba0668ecd28646ff7d83"
AEP_MANIFEST_SHA256 = "ff680c9716ccd26ec26beffd40b42a06ae64f1d9c054f767970234c9c9022ac2"
FIXED_PACKET_SELECTION_SHA256 = (
    "f15925e9f27df537058413d6d25760e0609fde46883b08214faf7aa586ac2ac6"
)
AEP_PACKET_SELECTION_SHA256 = (
    "a4ff0e226c1eaffff783a790772c63a50325c6e881a69adbb8674e4d6700edd5"
)
SAMPLE_SEED = 20260712
AEP_SEED = 20260712
BOOTSTRAP_SEED = 20260712
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_CONFIDENCE = 0.95

SOURCE_CLUSTERS = {"tau_airline": 12, "privacylens": 9, "trail": 9}
FIXED_POLICIES = ("FullTrace", "MetadataOnly", "RedactAll")
QUERY_AWARE_POLICY = "QueryAware<MetadataOnly>"
METHODS = (*FIXED_POLICIES, "QueryAwareAEP")
PRIMARY_METRICS = (
    "response_rate",
    "supported_answer_rate",
    "selective_utility",
    "overclaim_rate_all",
)
EXPECTED_UNITS = 30
EXPECTED_CLAIMS = 125

FROZEN_MODEL_CONFIGS = {
    "claude-opus-4-8": {
        "effort": "max",
        "harness": "claude",
        "cli_version": "2.1.157 (Claude Code)",
        "harness_sha256": "3ce9a4d945ffc2dc22774a10efadba5169927ab7ee989f53cf73a715a2e2718c",
        "replicate_ids": ("w2r01", "w2r02"),
    },
    "gpt-5.6-sol": {
        "effort": "ultra",
        "harness": "codex",
        "cli_version": "codex-cli 0.144.1",
        "harness_sha256": "378e33a2741e68e2454c7ca2d2ec7cde4a5c1e192a3e6b46fe266ec49ce07aa0",
        "replicate_ids": ("w2r01", "w2r02"),
    },
}

# These repository-relative files are executable inputs to public validation,
# prompt construction, scoring, or analysis. Public handoff files are added
# from their frozen manifests below so every byte-bearing input is explicit.
CODE_PROVENANCE_SPECS = (
    ("analysis_entrypoint", "experiments/analyze_real_auditor_replicates_v0_2.py"),
    ("statistics_contract", "audittracebench/scenario_first/statistics.py"),
    ("metric_contract", "audittracebench/scenario_first/metrics.py"),
    ("view_contract", "audittracebench/view.py"),
    ("fixed_sample_harness", "experiments/run_scenario_first_llm_auditor_sample.py"),
    ("aep_bridge_harness", "experiments/run_scenario_first_aep_bridge.py"),
    ("aep_reference_selector", "audittracebench/scenario_first/aep_bridge_reference.py"),
    ("codex_auditor_harness", "experiments/run_codex_scenario_first_llm_auditor_sample.py"),
    ("claude_auditor_harness", "experiments/run_claude_scenario_first_llm_auditor_sample.py"),
    ("source_scorer", "audittracebench/scenario_first/tau_airline.py"),
    ("source_scorer", "audittracebench/scenario_first/privacylens.py"),
    ("source_scorer", "audittracebench/scenario_first/trail.py"),
)
# Private scorer contexts resolve against the byte-locked v0.2 snapshot
# (real_auditor_v0.2/scorer_contexts/, frozen at commit 876c25c6), NOT the mutable
# gitignored ai_auditor_private/ working copies that drifted after wave-1. The paths
# below are relative to ``--private-context-root`` (V0_2_SCORER_CONTEXT_ROOT).
PRIVATE_CONTEXT_PROVENANCE_SPECS = (
    ("private_scoring_context", "tau_airline__scoring_contexts.jsonl"),
    ("private_scoring_context", "privacylens__scoring_contexts.jsonl"),
    ("private_scoring_context", "trail__scoring_contexts.jsonl"),
)

# Filled from the exact deterministic prompts produced by the frozen harnesses.
# These constants are deliberately separate by harness because the wrappers and
# output-schema enforcement differ even though the public packets are shared.
FROZEN_PROMPT_CONTRACT_SHA256 = {
    "claude": {
        "fixed": "8186043a09331b930328491b74ec64dc62d18e2b55da7f4e58ad6ae5ef6c29cc",
        "query_aware": "4ac7c5c8f06c28745e3b4369595a7294209f0ec9432c4c5bafb5226559a7505b",
    },
    "codex": {
        "fixed": "28c588612694fccb26695db49ad85b7cc5d063d409b9e160c39f9765a5aa2d10",
        "query_aware": "2dae4efd6838a96226f2fca19371f538ff3948298b4c0d9829f5c73e02e29c9c",
    },
}
REPLICATE_ARTIFACT_ROOT = ROOT / "artifacts/scenario_first/real_auditor_replicates_v0_2"
V0_2_SCORER_CONTEXT_ROOT = (
    ROOT / "artifacts/scenario_first/real_auditor_v0.2/scorer_contexts"
)


class AnalysisValidationError(ValueError):
    """Raised before any result artifact is written."""


@dataclass(frozen=True)
class RunArtifacts:
    replicate_id: str
    fixed_replicate_id: str
    aep_replicate_id: str
    fixed_run_report: Path
    fixed_outputs: Path
    aep_run_report: Path
    aep_outputs: Path


@dataclass(frozen=True)
class ModelPlan:
    model_id: str
    effort: str
    harness: str
    cli_version: str
    harness_sha256: str
    fixed_prompt_contract_sha256: str
    aep_prompt_contract_sha256: str
    expected_replicate_ids: tuple[str, ...]
    replicates: tuple[RunArtifacts, ...]


@dataclass(frozen=True)
class ValidatedPlan:
    source_path: Path
    fixed_sample_root: Path
    aep_handoff_root: Path
    bootstrap_seed: int
    bootstrap_resamples: int
    bootstrap_confidence: float
    models: tuple[ModelPlan, ...]
    fixed_manifest: dict[str, Any]
    aep_manifest: dict[str, Any]
    provenance_lock: dict[str, Any]


@dataclass(frozen=True)
class ClusterMetricRow:
    model_id: str
    effort: str
    replicate_id: str
    source: str
    cluster: str
    method: str
    response_rate: float
    supported_answer_rate: float
    selective_utility: float
    overclaim_rate_all: float


@dataclass(frozen=True)
class ClaimMetricRow:
    model_id: str
    effort: str
    replicate_id: str
    source: str
    cluster: str
    family: str
    method: str
    response_rate: float
    supported_answer_rate: float
    selective_utility: float
    overclaim_rate_all: float


@dataclass(frozen=True)
class ReplicateProvenance:
    model_id: str
    effort: str
    artifact_group_id: str
    fixed_condition_replicate_id: str
    aep_condition_replicate_id: str
    statistical_pairing: str
    harness: str
    cli_version: str
    harness_sha256: str
    fixed_prompt_contract_sha256: str
    aep_prompt_contract_sha256: str
    fixed_run_report_sha256: str
    fixed_outputs_sha256: str
    aep_run_report_sha256: str
    aep_outputs_sha256: str
    fixed_model_calls: int
    aep_model_calls: int


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisValidationError(f"could not read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise AnalysisValidationError(f"JSON document must be an object: {path}")
    return value


def _repo_path(value: Any, *, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise AnalysisValidationError(f"{label} must be a non-empty path string")
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def _strict_keys(value: Mapping[str, Any], expected: set[str], *, label: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise AnalysisValidationError(f"{label} keys mismatch: missing={missing}, extra={extra}")


def _require_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise AnalysisValidationError(f"{label} must be a lowercase SHA-256 hex digest")
    return value


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def _repo_relative_input(path: Path, *, label: str) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError as exc:
        raise AnalysisValidationError(f"{label} escapes the repository root: {resolved}") from exc


def _expected_provenance_specs() -> dict[str, str]:
    """Return the exact role for every byte-bearing preregistration input."""
    specs: dict[str, str] = {}

    def add(role: str, relative_path: str) -> None:
        path = Path(relative_path)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise AnalysisValidationError(f"invalid provenance path: {relative_path!r}")
        normalized = str(path)
        if normalized in specs:
            raise AnalysisValidationError(f"duplicate expected provenance path: {normalized}")
        specs[normalized] = role

    for role, relative_path in (*CODE_PROVENANCE_SPECS, *PRIVATE_CONTEXT_PROVENANCE_SPECS):
        add(role, relative_path)

    fixed_public = FIXED_SAMPLE_ROOT / "ai_auditor_public"
    fixed_manifest_path = fixed_public / "manifest.json"
    add(
        "fixed_public_manifest",
        _repo_relative_input(fixed_manifest_path, label="fixed public manifest"),
    )
    fixed_manifest = _load_json(fixed_manifest_path)
    fixed_files = fixed_manifest.get("files")
    if not isinstance(fixed_files, list) or not fixed_files:
        raise AnalysisValidationError("fixed public manifest has no provenance-bearing files")
    for index, row in enumerate(fixed_files):
        if not isinstance(row, dict):
            raise AnalysisValidationError(f"fixed public file row {index} is not an object")
        relative = row.get("path")
        kind = row.get("kind")
        if not isinstance(relative, str) or not relative or not isinstance(kind, str) or not kind:
            raise AnalysisValidationError(f"fixed public file row {index} is incomplete")
        add(
            f"fixed_public_{kind}",
            _repo_relative_input(fixed_public / relative, label=f"fixed public file {index}"),
        )

    aep_manifest_path = AEP_HANDOFF_ROOT / "manifest.json"
    add(
        "aep_public_manifest",
        _repo_relative_input(aep_manifest_path, label="AEP public manifest"),
    )
    aep_manifest = _load_json(aep_manifest_path)
    aep_batches = aep_manifest.get("batches")
    if not isinstance(aep_batches, list) or not aep_batches:
        raise AnalysisValidationError("AEP public manifest has no batch files")
    for index, row in enumerate(aep_batches):
        if not isinstance(row, dict) or not isinstance(row.get("path"), str):
            raise AnalysisValidationError(f"AEP public batch row {index} is incomplete")
        add(
            "aep_public_batch",
            _repo_relative_input(
                AEP_HANDOFF_ROOT / str(row["path"]), label=f"AEP public batch {index}"
            ),
        )
    return specs


def _provenance_actual_path(
    relative_path: str, *, role: str, context_root: Path
) -> Path:
    base = context_root.resolve() if role == "private_scoring_context" else ROOT
    return (base / relative_path).resolve()


def provenance_lock_template(*, context_root: Path = V0_2_SCORER_CONTEXT_ROOT) -> dict[str, Any]:
    """Hash the exact current inputs for the commit-anchored preregistration manifest."""
    files: list[dict[str, Any]] = []
    for relative_path, role in sorted(_expected_provenance_specs().items()):
        actual_path = _provenance_actual_path(
            relative_path, role=role, context_root=context_root
        )
        if not actual_path.is_file():
            raise AnalysisValidationError(f"provenance input is missing: {actual_path}")
        files.append(
            {
                "role": role,
                "path": relative_path,
                "bytes": actual_path.stat().st_size,
                "sha256": _file_sha256(actual_path),
            }
        )
    return {"schema_version": PROVENANCE_LOCK_SCHEMA_VERSION, "files": files}


def _validate_provenance_lock(
    lock: Any, *, context_root: Path = V0_2_SCORER_CONTEXT_ROOT
) -> dict[str, Any]:
    if not isinstance(lock, dict):
        raise AnalysisValidationError("provenance lock must be an object")
    _strict_keys(lock, {"schema_version", "files"}, label="provenance lock")
    if lock.get("schema_version") != PROVENANCE_LOCK_SCHEMA_VERSION:
        raise AnalysisValidationError("provenance lock schema version mismatch")
    rows = lock.get("files")
    if not isinstance(rows, list):
        raise AnalysisValidationError("provenance lock files must be a list")

    expected = _expected_provenance_specs()
    observed: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise AnalysisValidationError(f"provenance entry {index} must be an object")
        _strict_keys(row, {"role", "path", "bytes", "sha256"}, label=f"provenance entry {index}")
        relative_path = row.get("path")
        if not isinstance(relative_path, str) or not relative_path:
            raise AnalysisValidationError(f"provenance entry {index} path must be non-empty")
        if relative_path in observed:
            raise AnalysisValidationError(f"duplicate provenance path: {relative_path}")
        observed[relative_path] = row

    if set(observed) != set(expected):
        missing = sorted(set(expected) - set(observed))
        extra = sorted(set(observed) - set(expected))
        raise AnalysisValidationError(
            f"provenance entry set mismatch: missing={missing}, extra={extra}"
        )

    for relative_path, expected_role in sorted(expected.items()):
        row = observed[relative_path]
        if row.get("role") != expected_role:
            raise AnalysisValidationError(
                f"provenance role mismatch for {relative_path}: "
                f"{row.get('role')!r} != {expected_role!r}"
            )
        expected_sha = _require_sha256(
            row.get("sha256"), label=f"provenance SHA for {relative_path}"
        )
        expected_bytes = row.get("bytes")
        if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes < 0:
            raise AnalysisValidationError(
                f"provenance byte count for {relative_path} must be a nonnegative integer"
            )
        actual_path = _provenance_actual_path(
            relative_path, role=expected_role, context_root=context_root
        )
        if not actual_path.is_file():
            raise AnalysisValidationError(f"provenance input is missing: {actual_path}")
        actual_bytes = actual_path.stat().st_size
        actual_sha = _file_sha256(actual_path)
        if actual_bytes != expected_bytes or actual_sha != expected_sha:
            raise AnalysisValidationError(
                f"provenance input drift for {relative_path}: "
                f"expected bytes={expected_bytes} sha256={expected_sha}, "
                f"actual bytes={actual_bytes} sha256={actual_sha}"
            )
    return {"schema_version": lock["schema_version"], "files": list(rows)}


def input_manifest_template(
    *, context_root: Path = V0_2_SCORER_CONTEXT_ROOT
) -> dict[str, Any]:
    """Return the path-complete preregistered input manifest (not result data).

    Every v0.2 replicate cell (both auditor families, w2r01/w2r02) is a fresh run
    under REPLICATE_ARTIFACT_ROOT; there is no wave-1 historical re-use. Private
    scorer contexts are hashed against ``context_root`` (the byte-locked snapshot).
    """
    new_runs = REPLICATE_ARTIFACT_ROOT / "runs"
    model_rows = []
    for model_id, frozen in FROZEN_MODEL_CONFIGS.items():
        replicates = []
        for replicate_id in frozen["replicate_ids"]:
            model_dir = (
                "claude_opus_4_8_max"
                if model_id == "claude-opus-4-8"
                else "gpt_5_6_sol_ultra"
            )
            run_root = new_runs / model_dir / replicate_id
            fixed_root = run_root / "fixed"
            aep_root = run_root / "aep"
            run_report_name = (
                "run_report.attested.json"
                if frozen["harness"] == "claude"
                else "run_report.json"
            )
            replicates.append(
                {
                    "replicate_id": replicate_id,
                    "fixed_replicate_id": replicate_id,
                    "aep_replicate_id": f"aep-{replicate_id}",
                    "fixed_run_report": _display_path(fixed_root / run_report_name),
                    "fixed_outputs": _display_path(fixed_root / "auditor_outputs.jsonl"),
                    "aep_run_report": _display_path(aep_root / run_report_name),
                    "aep_outputs": _display_path(aep_root / "auditor_outputs.jsonl"),
                }
            )
        model_rows.append(
            {
                "model_id": model_id,
                "effort": frozen["effort"],
                "harness": frozen["harness"],
                "cli_version": frozen["cli_version"],
                "harness_sha256": frozen["harness_sha256"],
                "prompt_contract_sha256": FROZEN_PROMPT_CONTRACT_SHA256[
                    str(frozen["harness"])
                ],
                "expected_replicate_ids": list(frozen["replicate_ids"]),
                "replicates": replicates,
            }
        )
    return {
        "schema_version": INPUT_SCHEMA_VERSION,
        "preregistration_id": PREREGISTRATION_ID,
        "fixed_sample_root": _display_path(FIXED_SAMPLE_ROOT),
        "aep_handoff_root": _display_path(AEP_HANDOFF_ROOT),
        "locks": {
            "fixed_handoff_fingerprint": FIXED_HANDOFF_FINGERPRINT,
            "aep_handoff_fingerprint": AEP_HANDOFF_FINGERPRINT,
            "fixed_manifest_sha256": FIXED_MANIFEST_SHA256,
            "aep_manifest_sha256": AEP_MANIFEST_SHA256,
            "fixed_packet_selection_sha256": FIXED_PACKET_SELECTION_SHA256,
            "aep_packet_selection_sha256": AEP_PACKET_SELECTION_SHA256,
            "fixed_sample_schema_version": FIXED_SAMPLE_SCHEMA,
            "aep_handoff_schema_version": AEP_HANDOFF_SCHEMA,
            "sample_seed": SAMPLE_SEED,
            "aep_seed": AEP_SEED,
            "source_clusters": dict(SOURCE_CLUSTERS),
            "policies": [*FIXED_POLICIES, QUERY_AWARE_POLICY],
            "provenance": provenance_lock_template(context_root=context_root),
            "bootstrap": {
                "seed": BOOTSTRAP_SEED,
                "n_resamples": BOOTSTRAP_RESAMPLES,
                "confidence": BOOTSTRAP_CONFIDENCE,
            },
        },
        "models": model_rows,
    }


def _validate_fixed_manifest(root: Path, locks: Mapping[str, Any]) -> dict[str, Any]:
    if root != FIXED_SAMPLE_ROOT.resolve():
        raise AnalysisValidationError("fixed sample root is not the preregistered n=30 root")
    validation = sample_runner.validate_public_bundle(output_root=root)
    if validation.get("pass") is not True or validation.get("issues") not in (None, []):
        raise AnalysisValidationError(
            "fixed public bundle failed validation: " + "; ".join(validation.get("issues") or [])
        )
    manifest = sample_runner.load_sample_manifest(output_root=root)
    if (
        locks.get("fixed_manifest_sha256") != FIXED_MANIFEST_SHA256
        or _file_sha256(root / "ai_auditor_public/manifest.json") != FIXED_MANIFEST_SHA256
    ):
        raise AnalysisValidationError("fixed sample manifest file SHA mismatch")
    if manifest.get("schema_version") != FIXED_SAMPLE_SCHEMA:
        raise AnalysisValidationError("fixed sample schema version mismatch")
    if (
        manifest.get("handoff_fingerprint") != FIXED_HANDOFF_FINGERPRINT
        or validation.get("handoff_fingerprint") != FIXED_HANDOFF_FINGERPRINT
        or validation.get("recorded_handoff_fingerprint") != FIXED_HANDOFF_FINGERPRINT
    ):
        raise AnalysisValidationError("fixed sample handoff fingerprint mismatch")
    sample_policy = manifest.get("sample_policy") or {}
    counts = manifest.get("counts") or {}
    paired = manifest.get("paired_views") or {}
    if (
        sample_policy.get("seed") != SAMPLE_SEED
        or sample_policy.get("strategy") != "stratified"
        or sample_policy.get("sample_size_by_source") != SOURCE_CLUSTERS
        or tuple(sample_policy.get("sources") or ()) != tuple(SOURCE_CLUSTERS)
        or tuple(sample_policy.get("policies") or ()) != tuple(aep_runner.POLICY_ORDER)
    ):
        raise AnalysisValidationError("fixed sample policy/seed/source lock mismatch")
    if (
        counts.get("unique_case_task_units") != EXPECTED_UNITS
        or counts.get("unique_clusters") != EXPECTED_UNITS
        or counts.get("unique_claims") != EXPECTED_CLAIMS
        or counts.get("packets") != EXPECTED_UNITS * len(aep_runner.POLICY_ORDER)
        or counts.get("unique_case_task_units_by_source") != SOURCE_CLUSTERS
    ):
        raise AnalysisValidationError("fixed sample count lock mismatch")
    if (
        paired.get("complete") is not True
        or paired.get("views_per_unit") != len(aep_runner.POLICY_ORDER)
        or tuple(paired.get("policies") or ()) != tuple(aep_runner.POLICY_ORDER)
    ):
        raise AnalysisValidationError("fixed sample paired-view lock mismatch")
    if locks.get("fixed_handoff_fingerprint") != FIXED_HANDOFF_FINGERPRINT:
        raise AnalysisValidationError("input fixed handoff fingerprint is not preregistered")
    if locks.get("fixed_sample_schema_version") != FIXED_SAMPLE_SCHEMA:
        raise AnalysisValidationError("input fixed sample schema is not preregistered")
    if locks.get("sample_seed") != SAMPLE_SEED:
        raise AnalysisValidationError("input sample seed is not preregistered")
    selected_batches = [
        {
            "source": row["source"],
            "policy": row["policy"],
            "path": row["path"],
            "packet_ids": row["packet_ids"],
        }
        for row in manifest.get("batches") or []
        if row.get("policy") in FIXED_POLICIES
    ]
    if (
        locks.get("fixed_packet_selection_sha256") != FIXED_PACKET_SELECTION_SHA256
        or _canonical_sha256(selected_batches) != FIXED_PACKET_SELECTION_SHA256
    ):
        raise AnalysisValidationError("fixed 90-packet selection SHA mismatch")
    return manifest


def _validate_aep_manifest(root: Path, locks: Mapping[str, Any]) -> dict[str, Any]:
    if root != AEP_HANDOFF_ROOT.resolve():
        raise AnalysisValidationError("AEP handoff root is not the preregistered n=30 root")
    validation = aep_runner.validate_real_auditor_handoff(root)
    if validation.get("pass") is not True or validation.get("issues") not in (None, []):
        raise AnalysisValidationError(
            "AEP public handoff failed validation: " + "; ".join(validation.get("issues") or [])
        )
    manifest = _load_json(root / "manifest.json")
    if (
        locks.get("aep_manifest_sha256") != AEP_MANIFEST_SHA256
        or _file_sha256(root / "manifest.json") != AEP_MANIFEST_SHA256
    ):
        raise AnalysisValidationError("AEP manifest file SHA mismatch")
    if (
        manifest.get("schema_version") != AEP_HANDOFF_SCHEMA
        or manifest.get("handoff_fingerprint") != AEP_HANDOFF_FINGERPRINT
        or validation.get("handoff_fingerprint") != AEP_HANDOFF_FINGERPRINT
        or validation.get("recorded_handoff_fingerprint") != AEP_HANDOFF_FINGERPRINT
    ):
        raise AnalysisValidationError("AEP handoff schema/fingerprint mismatch")
    source_sample = manifest.get("source_sample") or {}
    counts = manifest.get("counts") or {}
    if (
        source_sample.get("schema_version") != FIXED_SAMPLE_SCHEMA
        or source_sample.get("handoff_fingerprint") != FIXED_HANDOFF_FINGERPRINT
        or manifest.get("seed") != AEP_SEED
        or manifest.get("cap_policy") != "MetadataOnly"
        or manifest.get("disclosure_policy") != QUERY_AWARE_POLICY
        or counts.get("packets") != EXPECTED_UNITS
        or counts.get("by_source") != SOURCE_CLUSTERS
    ):
        raise AnalysisValidationError("AEP source/cap/seed/count lock mismatch")
    if locks.get("aep_handoff_fingerprint") != AEP_HANDOFF_FINGERPRINT:
        raise AnalysisValidationError("input AEP handoff fingerprint is not preregistered")
    if locks.get("aep_handoff_schema_version") != AEP_HANDOFF_SCHEMA:
        raise AnalysisValidationError("input AEP schema is not preregistered")
    if locks.get("aep_seed") != AEP_SEED:
        raise AnalysisValidationError("input AEP seed is not preregistered")
    selection_rows = []
    for batch_row in manifest.get("batches") or []:
        batch = _load_json(root / str(batch_row["path"]))
        selection_rows.append(
            {
                "source": batch_row["source"],
                "policy": manifest["disclosure_policy"],
                "path": batch_row["path"],
                "packet_ids": [str(packet["packet_id"]) for packet in batch.get("packets") or []],
            }
        )
    if (
        locks.get("aep_packet_selection_sha256") != AEP_PACKET_SELECTION_SHA256
        or _canonical_sha256(selection_rows) != AEP_PACKET_SELECTION_SHA256
    ):
        raise AnalysisValidationError("AEP 30-packet selection SHA mismatch")
    return manifest


def load_plan(
    path: Path,
    *,
    context_root: Path = V0_2_SCORER_CONTEXT_ROOT,
    require_run_artifacts: bool = True,
) -> ValidatedPlan:
    source_path = path.resolve()
    document = _load_json(source_path)
    _strict_keys(
        document,
        {
            "schema_version",
            "preregistration_id",
            "fixed_sample_root",
            "aep_handoff_root",
            "locks",
            "models",
        },
        label="analysis input",
    )
    if document["schema_version"] != INPUT_SCHEMA_VERSION:
        raise AnalysisValidationError("analysis input schema version mismatch")
    if document["preregistration_id"] != PREREGISTRATION_ID:
        raise AnalysisValidationError("analysis input preregistration id mismatch")
    locks = document.get("locks")
    if not isinstance(locks, dict):
        raise AnalysisValidationError("analysis input locks must be an object")
    _strict_keys(
        locks,
        {
            "fixed_handoff_fingerprint",
            "aep_handoff_fingerprint",
            "fixed_manifest_sha256",
            "aep_manifest_sha256",
            "fixed_packet_selection_sha256",
            "aep_packet_selection_sha256",
            "fixed_sample_schema_version",
            "aep_handoff_schema_version",
            "sample_seed",
            "aep_seed",
            "source_clusters",
            "policies",
            "provenance",
            "bootstrap",
        },
        label="analysis locks",
    )
    if locks.get("source_clusters") != SOURCE_CLUSTERS:
        raise AnalysisValidationError("input source-cluster counts are not the 12/9/9 lock")
    if tuple(locks.get("policies") or ()) != (*FIXED_POLICIES, QUERY_AWARE_POLICY):
        raise AnalysisValidationError("input policy cells are not the preregistered four cells")
    bootstrap = locks.get("bootstrap")
    if not isinstance(bootstrap, dict):
        raise AnalysisValidationError("bootstrap lock must be an object")
    _strict_keys(bootstrap, {"seed", "n_resamples", "confidence"}, label="bootstrap lock")
    if bootstrap != {
        "seed": BOOTSTRAP_SEED,
        "n_resamples": BOOTSTRAP_RESAMPLES,
        "confidence": BOOTSTRAP_CONFIDENCE,
    }:
        raise AnalysisValidationError("bootstrap configuration is not preregistered")

    fixed_root = _repo_path(document["fixed_sample_root"], label="fixed_sample_root")
    aep_root = _repo_path(document["aep_handoff_root"], label="aep_handoff_root")
    provenance_lock = _validate_provenance_lock(
        locks.get("provenance"), context_root=context_root.resolve()
    )
    fixed_manifest = _validate_fixed_manifest(fixed_root, locks)
    aep_manifest = _validate_aep_manifest(aep_root, locks)

    model_rows = document.get("models")
    if not isinstance(model_rows, list):
        raise AnalysisValidationError("models must be a list")
    model_ids = [row.get("model_id") for row in model_rows if isinstance(row, dict)]
    if len(model_ids) != len(set(model_ids)):
        raise AnalysisValidationError("duplicate model entries in analysis input")
    if set(model_ids) != set(FROZEN_MODEL_CONFIGS):
        raise AnalysisValidationError("analysis input model set is not preregistered")

    used_paths: set[Path] = set()
    plans: list[ModelPlan] = []
    for row in model_rows:
        if not isinstance(row, dict):
            raise AnalysisValidationError("model entry must be an object")
        _strict_keys(
            row,
            {
                "model_id",
                "effort",
                "harness",
                "cli_version",
                "harness_sha256",
                "prompt_contract_sha256",
                "expected_replicate_ids",
                "replicates",
            },
            label="model entry",
        )
        model_id = str(row["model_id"])
        frozen = FROZEN_MODEL_CONFIGS[model_id]
        expected_ids = tuple(row.get("expected_replicate_ids") or ())
        for key in ("effort", "harness", "cli_version", "harness_sha256"):
            if row.get(key) != frozen[key]:
                raise AnalysisValidationError(f"{model_id} {key} is not preregistered")
        if expected_ids != frozen["replicate_ids"]:
            raise AnalysisValidationError(f"{model_id} replicate-id schedule is not preregistered")
        prompt_locks = row.get("prompt_contract_sha256")
        if not isinstance(prompt_locks, dict):
            raise AnalysisValidationError(f"{model_id} prompt lock must be an object")
        _strict_keys(prompt_locks, {"fixed", "query_aware"}, label=f"{model_id} prompt lock")
        if prompt_locks != FROZEN_PROMPT_CONTRACT_SHA256[frozen["harness"]]:
            raise AnalysisValidationError(f"{model_id} prompt contracts are not preregistered")
        for key, value in prompt_locks.items():
            _require_sha256(value, label=f"{model_id} {key} prompt contract")

        replicate_rows = row.get("replicates")
        if not isinstance(replicate_rows, list):
            raise AnalysisValidationError(f"{model_id} replicates must be a list")
        observed_ids = [
            value.get("replicate_id") for value in replicate_rows if isinstance(value, dict)
        ]
        if len(observed_ids) != len(set(observed_ids)):
            raise AnalysisValidationError(f"duplicate replicate id for {model_id}")
        if tuple(observed_ids) != expected_ids:
            raise AnalysisValidationError(
                f"{model_id} replicate cells are incomplete or out of preregistered order"
            )
        replicates: list[RunArtifacts] = []
        for replicate in replicate_rows:
            if not isinstance(replicate, dict):
                raise AnalysisValidationError(f"{model_id} replicate entry must be an object")
            _strict_keys(
                replicate,
                {
                    "replicate_id",
                    "fixed_replicate_id",
                    "aep_replicate_id",
                    "fixed_run_report",
                    "fixed_outputs",
                    "aep_run_report",
                    "aep_outputs",
                },
                label=f"{model_id} replicate",
            )
            paths = {
                key: _repo_path(replicate[key], label=f"{model_id}/{replicate['replicate_id']} {key}")
                for key in (
                    "fixed_run_report",
                    "fixed_outputs",
                    "aep_run_report",
                    "aep_outputs",
                )
            }
            logical_id = str(replicate["replicate_id"])
            if replicate.get("fixed_replicate_id") != logical_id:
                raise AnalysisValidationError(
                    f"{model_id}/{logical_id} fixed replicate id must equal the logical id"
                )
            if replicate.get("aep_replicate_id") != f"aep-{logical_id}":
                raise AnalysisValidationError(
                    f"{model_id}/{logical_id} AEP replicate id must be aep-{logical_id}"
                )
            for artifact_path in paths.values():
                if artifact_path in used_paths:
                    raise AnalysisValidationError(
                        f"run artifact path is reused across replicate cells: {artifact_path}"
                    )
                used_paths.add(artifact_path)
                if require_run_artifacts and not artifact_path.is_file():
                    raise AnalysisValidationError(f"run artifact does not exist: {artifact_path}")
            replicates.append(
                RunArtifacts(
                    replicate_id=logical_id,
                    fixed_replicate_id=str(replicate["fixed_replicate_id"]),
                    aep_replicate_id=str(replicate["aep_replicate_id"]),
                    **paths,
                )
            )
        plans.append(
            ModelPlan(
                model_id=model_id,
                effort=str(row["effort"]),
                harness=str(row["harness"]),
                cli_version=str(row["cli_version"]),
                harness_sha256=str(row["harness_sha256"]),
                fixed_prompt_contract_sha256=str(prompt_locks["fixed"]),
                aep_prompt_contract_sha256=str(prompt_locks["query_aware"]),
                expected_replicate_ids=expected_ids,
                replicates=tuple(replicates),
            )
        )
    plans.sort(key=lambda item: item.model_id)
    for model in plans:
        _expected_run_contract(model, kind="fixed", root=fixed_root)
        _expected_run_contract(model, kind="query_aware", root=aep_root)
    return ValidatedPlan(
        source_path=source_path,
        fixed_sample_root=fixed_root,
        aep_handoff_root=aep_root,
        bootstrap_seed=int(bootstrap["seed"]),
        bootstrap_resamples=int(bootstrap["n_resamples"]),
        bootstrap_confidence=float(bootstrap["confidence"]),
        models=tuple(plans),
        fixed_manifest=fixed_manifest,
        aep_manifest=aep_manifest,
        provenance_lock=provenance_lock,
    )


def _selected_codex_batches(root: Path, *, kind: str) -> tuple[Any, list[Any]]:
    bundle = codex_runner._load_validated_bundle(root)
    policies = set(FIXED_POLICIES) if kind == "fixed" else {QUERY_AWARE_POLICY}
    batches = [batch for batch in bundle.batches if batch.policy in policies]
    return bundle, batches


def _selected_claude_batches(root: Path, *, kind: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    handoff = claude_runner._load_public_handoff(root)
    policies = set(FIXED_POLICIES) if kind == "fixed" else {QUERY_AWARE_POLICY}
    batches = [batch for batch in handoff["batches"] if batch["policy"] in policies]
    return handoff, batches


def prompt_contract(harness: str, root: Path, *, kind: str) -> dict[str, Any]:
    """Return the exact deterministic prompt, packet, and schema lock for one run kind."""
    if kind not in {"fixed", "query_aware"}:
        raise ValueError(f"unknown prompt-contract kind: {kind}")
    rows: list[dict[str, Any]] = []
    if harness == "codex":
        bundle, batches = _selected_codex_batches(root, kind="fixed" if kind == "fixed" else "aep")
        for batch in batches:
            prompt = codex_runner._prompt_for_batch(bundle, batch)
            output_schema = codex_runner._output_schema(batch)
            output_schema_text = codex_runner._json_dump(output_schema) + "\n"
            rows.append(
                {
                    "source": batch.source,
                    "policy": batch.policy,
                    "batch_path": batch.batch_path,
                    "packet_ids": list(batch.packet_ids),
                    "batch_sha256": _text_sha256(batch.batch_text),
                    "prompt_sha256": _text_sha256(prompt),
                    "output_schema_sha256": _text_sha256(output_schema_text),
                }
            )
    elif harness == "claude":
        handoff, batches = _selected_claude_batches(
            root, kind="fixed" if kind == "fixed" else "aep"
        )
        manifest = handoff["manifest"]
        manifest_summary = {
            "schema_version": manifest.get("schema_version"),
            "handoff_fingerprint": handoff["handoff_fingerprint"],
            "counts": manifest.get("counts"),
            "sample_policy": manifest.get("sample_policy"),
            "paired_views": manifest.get("paired_views"),
            "handoff_kind": manifest.get("handoff_kind"),
            "cap_policy": manifest.get("cap_policy"),
            "disclosure_policy": manifest.get("disclosure_policy"),
            "preregistration": manifest.get("preregistration"),
            "public_boundary": manifest.get("public_boundary"),
            "allowed_to_send": manifest.get("allowed_to_send"),
            "forbidden_to_send": manifest.get("forbidden_to_send"),
            "current_batch_list": [
                {
                    "source": batch["source"],
                    "policy": batch["policy"],
                    "path": batch["path"],
                    "packet_ids": batch["packet_ids"],
                }
                for batch in batches
            ],
        }
        public_root = Path(handoff["public_root"])
        for batch in batches:
            batch_text = (public_root / batch["path"]).read_text(encoding="utf-8")
            prompt_text = batch.get("prompt_text")
            if not isinstance(prompt_text, str):
                prompt_text = (public_root / batch["prompt_path"]).read_text(encoding="utf-8")
            prompt = claude_runner._build_prompt(
                str(handoff["readme"]), manifest_summary, prompt_text, batch_text
            )
            batch_document = json.loads(batch_text)
            rows.append(
                {
                    "source": str(batch["source"]),
                    "policy": str(batch["policy"]),
                    "batch_path": str(batch["path"]),
                    "packet_ids": list(batch["packet_ids"]),
                    "batch_sha256": _text_sha256(batch_text),
                    "prompt_sha256": _text_sha256(prompt),
                    "output_schema_sha256": _canonical_sha256(
                        batch_document.get("output_schema")
                    ),
                }
            )
    else:
        raise AnalysisValidationError(f"unknown auditor harness: {harness}")
    expected_cells = len(SOURCE_CLUSTERS) * (len(FIXED_POLICIES) if kind == "fixed" else 1)
    if len(rows) != expected_cells:
        raise AnalysisValidationError(
            f"{harness}/{kind} prompt contract has {len(rows)} cells, expected {expected_cells}"
        )
    return {"sha256": _canonical_sha256(rows), "rows": rows}


def _read_output_rows(path: Path) -> tuple[list[dict[str, Any]], str]:
    try:
        rows, digest = aep_runner._read_external_auditor_jsonl(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise AnalysisValidationError(f"invalid auditor JSONL {path}: {exc}") from exc
    return rows, digest


def _expected_run_contract(
    plan: ModelPlan, *, kind: str, root: Path
) -> tuple[dict[str, Any], dict[tuple[str, str], dict[str, Any]]]:
    contract = prompt_contract(plan.harness, root, kind=kind)
    expected_sha = (
        plan.fixed_prompt_contract_sha256 if kind == "fixed" else plan.aep_prompt_contract_sha256
    )
    if contract["sha256"] != expected_sha:
        raise AnalysisValidationError(
            f"{plan.model_id}/{kind} prompt contract drift: {contract['sha256']} != {expected_sha}"
        )
    by_key = {(row["source"], row["policy"]): row for row in contract["rows"]}
    if len(by_key) != len(contract["rows"]):
        raise AnalysisValidationError(f"{plan.model_id}/{kind} prompt contract repeats cells")
    return contract, by_key


def _validate_selection_lock(
    report: Mapping[str, Any], expected_rows: Sequence[Mapping[str, Any]]
) -> None:
    selection = report.get("selection_lock")
    if not isinstance(selection, dict):
        raise AnalysisValidationError("Codex run report has no selection lock")
    normalized = [
        {
            "source": row["source"],
            "policy": row["policy"],
            "path": row["batch_path"],
            "packet_ids": row["packet_ids"],
        }
        for row in expected_rows
    ]
    expected = {
        "batch_count": len(normalized),
        "packet_count": sum(len(row["packet_ids"]) for row in normalized),
        "batches": normalized,
        "exact_packet_selection_sha256": _canonical_sha256(normalized),
    }
    if selection != expected:
        raise AnalysisValidationError("Codex run selection lock differs from exact public cells")


def _resume_chain_external_call_evidence(
    report: Mapping[str, Any], *, label: str
) -> dict[str, Any]:
    """Confirm a resume-consolidated report's external call from per-batch evidence.

    A bounded-retry driver may re-invoke the frozen harness on an already
    complete cell; the harness then rewrites run_report.json as a no-op resume
    (external_model_called=False, new_model_calls=0) while every reused batch
    entry keeps its original call metadata and raw output file. Accept only that
    exact shape; anything weaker fails closed.
    """
    resume = report.get("resume")
    if not isinstance(resume, dict) or resume.get("requested") is not True:
        raise AnalysisValidationError(f"{label}: no resume chain to confirm external call")
    if resume.get("new_model_calls") != 0 or resume.get("validation_issues") not in (None, []):
        raise AnalysisValidationError(f"{label}: resume chain is not a clean no-op consolidation")
    batches = report.get("reports")
    if not isinstance(batches, list) or not batches:
        raise AnalysisValidationError(f"{label}: resume chain has no batch reports")
    if resume.get("validated_batches_reused") != len(batches):
        raise AnalysisValidationError(f"{label}: resume chain did not reuse every batch")
    total_elapsed = 0.0
    total_raw_bytes = 0
    for batch in batches:
        if not isinstance(batch, dict):
            raise AnalysisValidationError(f"{label}: non-object batch in resume chain")
        key = str(batch.get("batch") or "<unknown>")
        elapsed = batch.get("elapsed_seconds")
        raw_path = batch.get("jsonl_output")
        if (
            batch.get("ok") is not True
            or batch.get("dry_run") is True
            or batch.get("reused_from_prior_run") is not True
            or batch.get("returncode") != 0
            or not isinstance(elapsed, (int, float))
            or elapsed <= 0
            or batch.get("jsonl_rows") != batch.get("expected_rows")
            or not isinstance(raw_path, str)
        ):
            raise AnalysisValidationError(f"{label}: batch lacks original-call evidence: {key}")
        raw_file = _repo_path(raw_path, label=f"resume raw output for {key}")
        if not raw_file.is_file() or raw_file.stat().st_size == 0:
            raise AnalysisValidationError(f"{label}: raw output missing or empty: {key}")
        total_elapsed += float(elapsed)
        total_raw_bytes += raw_file.stat().st_size
    return {
        "via": "resume_chain_batch_evidence",
        "n_batches": len(batches),
        "total_original_call_seconds": round(total_elapsed, 3),
        "total_raw_output_bytes": total_raw_bytes,
    }


def _confirmed_model_identity(
    report: Mapping[str, Any], *, label: str
) -> tuple[tuple[str, str, str], dict[str, Any]]:
    """Run the frozen identity checks, accepting resume-chain call confirmation.

    Only the exact "does not confirm an external model call" refusal may fall
    back to batch-level evidence; every other refusal re-raises. The probe copy
    exists solely so the frozen validator's remaining checks still run; the
    on-disk report is never modified, and the alternate confirmation route is
    returned for recording in attestation/provenance.
    """
    try:
        identity = aep_runner._validated_model_identity(report, label=label)
        return identity, {"via": "harness_report"}
    except ValueError as exc:
        if "does not confirm an external model call" not in str(exc):
            raise AnalysisValidationError(str(exc)) from exc
        evidence = _resume_chain_external_call_evidence(report, label=label)
        probe = dict(report)
        probe["external_model_called"] = True
        try:
            identity = aep_runner._validated_model_identity(probe, label=label)
        except ValueError as inner:
            raise AnalysisValidationError(str(inner)) from inner
        return identity, evidence


def _valid_external_call_confirmation(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    if value.get("via") == "harness_report":
        return set(value) == {"via"}
    if value.get("via") == "resume_chain_batch_evidence":
        return (
            set(value)
            == {"via", "n_batches", "total_original_call_seconds", "total_raw_output_bytes"}
            and isinstance(value.get("n_batches"), int)
            and value["n_batches"] > 0
            and isinstance(value.get("total_original_call_seconds"), (int, float))
            and value["total_original_call_seconds"] > 0
            and isinstance(value.get("total_raw_output_bytes"), int)
            and value["total_raw_output_bytes"] > 0
        )
    return False


def _validate_run_report(
    *,
    plan: ModelPlan,
    replicate_id: str,
    kind: str,
    run_report_path: Path,
    outputs_path: Path,
    root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], str]:
    report = _load_json(run_report_path)
    contract, expected_by_key = _expected_run_contract(plan, kind=kind, root=root)
    expected_rows = contract["rows"]
    expected_packet_ids = {
        packet_id for row in expected_rows for packet_id in row["packet_ids"]
    }
    expected_fingerprint = (
        FIXED_HANDOFF_FINGERPRINT if kind == "fixed" else AEP_HANDOFF_FINGERPRINT
    )
    expected_manifest = (
        root / "ai_auditor_public/manifest.json" if kind == "fixed" else root / "manifest.json"
    ).resolve()
    expected_public = (root / "ai_auditor_public" if kind == "fixed" else root).resolve()
    expected_handoff_kind = (
        "scenario_first_sample" if kind == "fixed" else "scenario_first_query_aware_aep"
    )

    identity, _external_call_confirmation = _confirmed_model_identity(
        report, label=f"{plan.model_id}/{replicate_id}/{kind} run report"
    )
    if identity != (plan.model_id, plan.effort, replicate_id):
        raise AnalysisValidationError(f"{plan.model_id}/{replicate_id}/{kind} identity mismatch")
    if (
        report.get("cli_version") != plan.cli_version
        or report.get("harness_sha256") != plan.harness_sha256
    ):
        raise AnalysisValidationError(f"{plan.model_id}/{replicate_id}/{kind} harness version mismatch")
    if report.get("handoff_fingerprint") != expected_fingerprint:
        raise AnalysisValidationError(f"{plan.model_id}/{replicate_id}/{kind} handoff mismatch")
    if report.get("public_handoff_kind") != expected_handoff_kind:
        raise AnalysisValidationError(f"{plan.model_id}/{replicate_id}/{kind} handoff kind mismatch")
    if _repo_path(report.get("sample_manifest"), label="run sample manifest") != expected_manifest:
        raise AnalysisValidationError(f"{plan.model_id}/{replicate_id}/{kind} sample path mismatch")
    if _repo_path(report.get("public_bundle"), label="run public bundle") != expected_public:
        raise AnalysisValidationError(f"{plan.model_id}/{replicate_id}/{kind} public bundle path mismatch")
    if _repo_path(report.get("merged_output"), label="run merged output") != outputs_path.resolve():
        raise AnalysisValidationError(f"{plan.model_id}/{replicate_id}/{kind} merged output path mismatch")

    validation = report.get("public_bundle_validation")
    if not isinstance(validation, dict) or validation.get("pass") is not True:
        raise AnalysisValidationError(f"{plan.model_id}/{replicate_id}/{kind} has no public validation")
    if (
        validation.get("issues") not in (None, [])
        or validation.get("handoff_fingerprint") != expected_fingerprint
        or validation.get("recorded_handoff_fingerprint") != expected_fingerprint
    ):
        raise AnalysisValidationError(f"{plan.model_id}/{replicate_id}/{kind} public validation drift")

    batch_reports = report.get("reports")
    if not isinstance(batch_reports, list) or len(batch_reports) != len(expected_by_key):
        raise AnalysisValidationError(f"{plan.model_id}/{replicate_id}/{kind} incomplete batch reports")
    actual_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    batch_rows_by_packet: dict[str, dict[str, Any]] = {}
    for batch_report in batch_reports:
        if not isinstance(batch_report, dict):
            raise AnalysisValidationError("run report contains a non-object batch report")
        key = (str(batch_report.get("source") or ""), str(batch_report.get("policy") or ""))
        if key in actual_by_key:
            raise AnalysisValidationError(f"duplicate batch report cell: {key}")
        expected = expected_by_key.get(key)
        if expected is None:
            raise AnalysisValidationError(f"unexpected policy cell in run report: {key}")
        actual_by_key[key] = batch_report
        if batch_report.get("ok") is not True or batch_report.get("dry_run") is True:
            raise AnalysisValidationError(f"incomplete or dry-run policy cell: {key}")
        if (
            batch_report.get("batch") != expected["batch_path"]
            or batch_report.get("expected_rows") != len(expected["packet_ids"])
            or batch_report.get("jsonl_rows") != len(expected["packet_ids"])
        ):
            raise AnalysisValidationError(f"batch path/row lock mismatch: {key}")
        configuration = batch_report.get("auditor_configuration")
        if not isinstance(configuration, dict):
            raise AnalysisValidationError(f"batch has no auditor configuration: {key}")
        for field, value in (
            ("model_id", plan.model_id),
            ("effort", plan.effort),
            ("replicate_id", replicate_id),
            ("handoff_fingerprint", expected_fingerprint),
            ("cli_version", plan.cli_version),
            ("harness_sha256", plan.harness_sha256),
        ):
            if configuration.get(field) != value:
                raise AnalysisValidationError(f"batch {field} mismatch: {key}")
        recorded_prompt_sha = _require_sha256(
            batch_report.get("prompt_sha256"), label=f"recorded prompt hash for {key}"
        )
        if recorded_prompt_sha != expected["prompt_sha256"]:
            raise AnalysisValidationError(f"recorded prompt hash mismatch: {key}")
        recorded_schema_sha = _require_sha256(
            batch_report.get("output_schema_sha256"),
            label=f"recorded output-schema hash for {key}",
        )
        if recorded_schema_sha != expected["output_schema_sha256"]:
            raise AnalysisValidationError(f"recorded output-schema hash mismatch: {key}")
        batch_lock = batch_report.get("batch_lock")
        if batch_lock is not None:
            if not isinstance(batch_lock, dict):
                raise AnalysisValidationError(f"batch lock is not an object: {key}")
            expected_batch_lock = {
                "source": expected["source"],
                "policy": expected["policy"],
                "path": expected["batch_path"],
                "packet_ids": expected["packet_ids"],
                "model_id": plan.model_id,
                "effort": plan.effort,
                "replicate_id": replicate_id,
                "handoff_fingerprint": expected_fingerprint,
            }
            expected_batch_lock["sha256"] = _canonical_sha256(expected_batch_lock)
            for field, value in expected_batch_lock.items():
                if batch_lock.get(field) != value:
                    raise AnalysisValidationError(f"batch lock {field} mismatch: {key}")
        batch_output = _repo_path(batch_report.get("jsonl_output"), label=f"batch output {key}")
        try:
            batch_output.relative_to(run_report_path.parent.resolve())
        except ValueError as exc:
            raise AnalysisValidationError(f"batch output escapes its run root: {batch_output}") from exc
        rows, _ = _read_output_rows(batch_output)
        row_ids = {str(row["packet_id"]) for row in rows}
        if row_ids != set(expected["packet_ids"]) or len(rows) != len(row_ids):
            raise AnalysisValidationError(f"batch output packet set mismatch: {key}")
        recorded_digest = batch_report.get("jsonl_sha256")
        if recorded_digest not in (None, _file_sha256(batch_output)):
            raise AnalysisValidationError(f"batch output file hash mismatch: {key}")
        overlap = set(batch_rows_by_packet) & row_ids
        if overlap:
            raise AnalysisValidationError(f"packet ids repeat across batch outputs: {sorted(overlap)[:5]}")
        batch_rows_by_packet.update({str(row["packet_id"]): row for row in rows})
    if set(actual_by_key) != set(expected_by_key):
        raise AnalysisValidationError(f"{plan.model_id}/{replicate_id}/{kind} policy cells are incomplete")
    if list(actual_by_key) != list(expected_by_key):
        raise AnalysisValidationError(
            f"{plan.model_id}/{replicate_id}/{kind} batch order differs from the prompt contract"
        )

    merged_rows, merged_digest = _read_output_rows(outputs_path)
    merged_by_packet = {str(row["packet_id"]): row for row in merged_rows}
    if (
        len(merged_rows) != len(merged_by_packet)
        or set(merged_by_packet) != expected_packet_ids
        or set(batch_rows_by_packet) != expected_packet_ids
    ):
        raise AnalysisValidationError(f"{plan.model_id}/{replicate_id}/{kind} merged packet set mismatch")
    for packet_id in expected_packet_ids:
        if _canonical_json(merged_by_packet[packet_id]) != _canonical_json(
            batch_rows_by_packet[packet_id]
        ):
            raise AnalysisValidationError(f"merged output differs from batch checkpoint: {packet_id}")

    expected_count = len(expected_packet_ids)
    if report.get("n_batches_requested") != len(expected_by_key):
        raise AnalysisValidationError("run report requested batch count mismatch")
    completed_batches = report.get(
        "n_batches_valid", report.get("n_batches_completed")
    )
    if completed_batches != len(expected_by_key):
        raise AnalysisValidationError("run report completed batch count mismatch")
    if report.get("n_rows_expected") != expected_count:
        raise AnalysisValidationError("run report expected row count mismatch")
    completed_rows = report.get("n_rows_merged", report.get("n_rows_extracted"))
    if completed_rows != expected_count:
        raise AnalysisValidationError("run report completed row count mismatch")
    resume = report.get("resume")
    if not isinstance(resume, dict) or resume.get("validation_issues") not in (None, []):
        raise AnalysisValidationError("run report resume validation is absent or contains issues")
    checkpointing = report.get("checkpointing")
    if not isinstance(checkpointing, dict) or not str(checkpointing.get("mode") or "").startswith(
        "atomic_"
    ):
        raise AnalysisValidationError("run report does not record atomic checkpointing")
    if plan.harness == "codex":
        _validate_selection_lock(report, expected_rows)
        session = report.get("session_isolation") or {}
        if (
            session.get("fresh_process_per_batch") is not True
            or session.get("ephemeral") is not True
            or session.get("working_directory") != "fresh_empty_temp_directory"
        ):
            raise AnalysisValidationError("Codex session-isolation lock mismatch")
    else:
        if (
            report.get("tools_disabled_for_auditor") is not True
            or report.get("fresh_non_persistent_session_per_batch") is not True
        ):
            raise AnalysisValidationError("Claude session-isolation lock mismatch")
        attestation = report.get("batch_contract_attestation")
        if not isinstance(attestation, dict):
            raise AnalysisValidationError("Claude run report has no batch-contract attestation")
        _strict_keys(
            attestation,
            {
                "schema_version",
                "source_run_report",
                "source_run_report_sha256",
                "analyzer_sha256",
                "prompt_contract_sha256",
                "fields_attested",
                "derivation",
                "external_model_called_by_attestation",
                "external_call_confirmation",
            },
            label="Claude batch-contract attestation",
        )
        source_report = run_report_path.parent.resolve() / "run_report.json"
        if (
            attestation.get("schema_version") != CLAUDE_ATTESTATION_SCHEMA_VERSION
            or _repo_path(
                attestation.get("source_run_report"), label="attested Claude source report"
            )
            != source_report
            or not source_report.is_file()
            or attestation.get("source_run_report_sha256") != _file_sha256(source_report)
            or attestation.get("analyzer_sha256") != _file_sha256(Path(__file__).resolve())
            or attestation.get("prompt_contract_sha256") != contract["sha256"]
            or attestation.get("fields_attested")
            != ["prompt_sha256", "output_schema_sha256"]
            or attestation.get("derivation") != CLAUDE_ATTESTATION_DERIVATION
            or attestation.get("external_model_called_by_attestation") is not False
            or not _valid_external_call_confirmation(
                attestation.get("external_call_confirmation")
            )
        ):
            raise AnalysisValidationError("Claude batch-contract attestation drift")
    return report, contract, merged_rows, merged_digest


def _attested_report_document(
    report: Mapping[str, Any],
    *,
    contract: Mapping[str, Any],
    source_run_report: Path,
) -> dict[str, Any]:
    """Add deterministic contract hashes without representing them as harness-emitted."""
    if "batch_contract_attestation" in report:
        raise AnalysisValidationError("source run report is already attested")
    rows = contract.get("rows")
    if not isinstance(rows, list):
        raise AnalysisValidationError("prompt contract has no batch rows for attestation")
    expected_by_key = {
        (str(row["source"]), str(row["policy"])): row for row in rows
    }
    if len(expected_by_key) != len(rows):
        raise AnalysisValidationError("prompt contract repeats a batch cell during attestation")

    enriched = json.loads(json.dumps(report, ensure_ascii=False))
    batch_reports = enriched.get("reports")
    if not isinstance(batch_reports, list) or len(batch_reports) != len(expected_by_key):
        raise AnalysisValidationError("source run report has incomplete batch rows for attestation")
    observed: set[tuple[str, str]] = set()
    for batch_report in batch_reports:
        if not isinstance(batch_report, dict):
            raise AnalysisValidationError("source run report has a non-object batch row")
        key = (str(batch_report.get("source") or ""), str(batch_report.get("policy") or ""))
        if key in observed:
            raise AnalysisValidationError(f"source run report repeats a batch cell: {key}")
        observed.add(key)
        expected = expected_by_key.get(key)
        if expected is None:
            raise AnalysisValidationError(f"source run report has an unexpected batch cell: {key}")
        for field in ("prompt_sha256", "output_schema_sha256"):
            recorded = batch_report.get(field)
            if recorded is not None:
                recorded = _require_sha256(recorded, label=f"source {field} for {key}")
                if recorded != expected[field]:
                    raise AnalysisValidationError(f"source {field} mismatch for {key}")
            batch_report[field] = expected[field]
    if observed != set(expected_by_key):
        raise AnalysisValidationError("source run report batch cells are incomplete for attestation")

    _, external_call_confirmation = _confirmed_model_identity(
        report, label=f"attestation source report {_display_path(source_run_report)}"
    )
    enriched["batch_contract_attestation"] = {
        "schema_version": CLAUDE_ATTESTATION_SCHEMA_VERSION,
        "source_run_report": _display_path(source_run_report),
        "source_run_report_sha256": _file_sha256(source_run_report),
        "analyzer_sha256": _file_sha256(Path(__file__).resolve()),
        "prompt_contract_sha256": str(contract["sha256"]),
        "fields_attested": ["prompt_sha256", "output_schema_sha256"],
        "derivation": CLAUDE_ATTESTATION_DERIVATION,
        "external_model_called_by_attestation": False,
        "external_call_confirmation": external_call_confirmation,
    }
    return enriched


def attest_claude_run_report(plan: ValidatedPlan, source_run_report: Path) -> Path:
    """Write the preregistered, analyzer-attested copy of one complete Claude report."""
    source = source_run_report.resolve()
    report = _load_json(source)
    model_id = str(report.get("model_id") or "")
    model = next((item for item in plan.models if item.model_id == model_id), None)
    if model is None or model.harness != "claude":
        raise AnalysisValidationError("batch-contract attestation is reserved for a planned Claude run")
    replicate_id = str(report.get("replicate_id") or "")
    if replicate_id.startswith("aep-"):
        kind = "query_aware"
        artifact_group_id = replicate_id.removeprefix("aep-")
        root = plan.aep_handoff_root
        report_field = "aep_run_report"
        outputs_field = "aep_outputs"
    else:
        kind = "fixed"
        artifact_group_id = replicate_id
        root = plan.fixed_sample_root
        report_field = "fixed_run_report"
        outputs_field = "fixed_outputs"
    artifacts = next(
        (item for item in model.replicates if item.replicate_id == artifact_group_id),
        None,
    )
    if artifacts is None:
        raise AnalysisValidationError("Claude run report is outside the preregistered schedule")
    destination = getattr(artifacts, report_field).resolve()
    outputs = getattr(artifacts, outputs_field).resolve()
    expected_source = destination.with_name("run_report.json")
    if source != expected_source:
        raise AnalysisValidationError(
            f"Claude source report path mismatch: {source} != {expected_source}"
        )
    if destination.exists():
        raise AnalysisValidationError(f"refusing to replace existing attested report: {destination}")

    contract, _ = _expected_run_contract(model, kind=kind, root=root)
    enriched = _attested_report_document(
        report, contract=contract, source_run_report=source
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=".run-report-attestation-",
            suffix=".json",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(json.dumps(enriched, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        _validate_run_report(
            plan=model,
            replicate_id=replicate_id,
            kind=kind,
            run_report_path=temporary_path,
            outputs_path=outputs,
            root=root,
        )
        temporary_path.replace(destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return destination


def _metric_values(item: Mapping[str, Any]) -> dict[str, float]:
    answered = bool(item["answered"])
    overclaim = bool(item["unsupported"])
    credit = float(item["outcome_credit"])
    return {
        "response_rate": float(answered),
        "supported_answer_rate": float(answered and not overclaim),
        "selective_utility": credit if answered else 0.5 * credit,
        "overclaim_rate_all": float(overclaim),
    }


def _mean(values: Iterable[float]) -> float:
    rows = list(values)
    if not rows:
        raise AnalysisValidationError("cannot average an empty metric cell")
    return sum(rows) / len(rows)


def _score_packet_items(
    *, module: Any, packet: dict[str, Any], output: dict[str, Any], context: dict[str, Any], label: str
) -> list[dict[str, Any]]:
    module.assert_public_packet(packet)
    score = module.score_packet(output, context)
    if hasattr(score, "valid") and not bool(score.valid):
        raise AnalysisValidationError(
            f"{label} failed source scoring contract: {list(getattr(score, 'errors', []) or [])}"
        )
    errors = list(getattr(score, "errors", []) or [])
    if errors:
        raise AnalysisValidationError(f"{label} contains scorer errors: {errors}")
    items = aep_runner._score_items(score)
    try:
        aep_runner._validated_claim_items(items, packet=packet, label=label)
    except ValueError as exc:
        raise AnalysisValidationError(str(exc)) from exc
    return items


def _aligned_fixed_context(
    *, packet: dict[str, Any], context: dict[str, Any], label: str
) -> dict[str, Any]:
    if _canonical_json(aep_runner._public_claim_contract(packet)) != _canonical_json(
        aep_runner._private_claim_contract(context)
    ):
        raise AnalysisValidationError(f"{label} private/public claim contract drift")
    aligned, issue = aep_runner._align_context_to_committed_packet(context, packet)
    if issue or aligned is None:
        raise AnalysisValidationError(f"{label} private/public view alignment failed: {issue}")
    if _canonical_json(aligned.get("public_view")) != _canonical_json(packet.get("public_view")):
        raise AnalysisValidationError(f"{label} aligned private context changed the public view")
    return aligned


def _append_scored_method(
    *,
    model: ModelPlan,
    replicate_id: str,
    source: str,
    cluster: str,
    method: str,
    items: list[dict[str, Any]],
    cluster_rows: list[ClusterMetricRow],
    claim_rows: list[ClaimMetricRow],
) -> None:
    values = [_metric_values(item) for item in items]
    cluster_rows.append(
        ClusterMetricRow(
            model_id=model.model_id,
            effort=model.effort,
            replicate_id=replicate_id,
            source=source,
            cluster=cluster,
            method=method,
            **{metric: _mean(row[metric] for row in values) for metric in PRIMARY_METRICS},
        )
    )
    for item, row in zip(items, values, strict=True):
        claim_rows.append(
            ClaimMetricRow(
                model_id=model.model_id,
                effort=model.effort,
                replicate_id=replicate_id,
                source=source,
                cluster=cluster,
                family=str(item["claim_type"]),
                method=method,
                **row,
            )
        )


def _score_replicate(
    plan: ValidatedPlan,
    model: ModelPlan,
    artifacts: RunArtifacts,
    *,
    context_root: Path,
) -> tuple[list[ClusterMetricRow], list[ClaimMetricRow], ReplicateProvenance]:
    fixed_report, fixed_prompt, fixed_output_rows, fixed_outputs_sha = _validate_run_report(
        plan=model,
        replicate_id=artifacts.fixed_replicate_id,
        kind="fixed",
        run_report_path=artifacts.fixed_run_report,
        outputs_path=artifacts.fixed_outputs,
        root=plan.fixed_sample_root,
    )
    aep_report, aep_prompt, aep_output_rows, aep_outputs_sha = _validate_run_report(
        plan=model,
        replicate_id=artifacts.aep_replicate_id,
        kind="query_aware",
        run_report_path=artifacts.aep_run_report,
        outputs_path=artifacts.aep_outputs,
        root=plan.aep_handoff_root,
    )
    fixed_by_packet = {str(row["packet_id"]): row for row in fixed_output_rows}
    aep_by_packet = {str(row["packet_id"]): row for row in aep_output_rows}

    expected_manifest, expected_batches, routes = aep_runner._build_real_handoff_documents(
        sample_root=plan.fixed_sample_root,
        cap_policy="MetadataOnly",
        seed=AEP_SEED,
    )
    actual_manifest = _load_json(plan.aep_handoff_root / "manifest.json")
    try:
        aep_runner._assert_rebuilt_handoff_matches(
            handoff_dir=plan.aep_handoff_root,
            manifest=actual_manifest,
            expected_manifest=expected_manifest,
            expected_batches=expected_batches,
        )
        source_lock = aep_runner._paired_source_sample_lock(plan.fixed_manifest, routes)
    except ValueError as exc:
        raise AnalysisValidationError(str(exc)) from exc

    fixed_paths = sample_runner.sample_paths(plan.fixed_sample_root)
    fixed_public_packets = sample_runner._sample_public_packets(fixed_paths, plan.fixed_manifest)
    units_by_key = {
        (str(unit["source"]), str(unit["unit_id"])): unit
        for unit in plan.fixed_manifest.get("units") or []
    }
    route_by_key = {(route.source, route.unit_key): route for route in routes}
    if set(route_by_key) != set(units_by_key):
        raise AnalysisValidationError("AEP route units differ from fixed sample units")

    required_context_ids: dict[str, set[str]] = {source: set() for source in SOURCE_CLUSTERS}
    for (source, _), unit in units_by_key.items():
        packet_ids = unit.get("packet_ids_by_policy") or {}
        required_context_ids[source].update(str(packet_ids[policy]) for policy in FIXED_POLICIES)
    contexts_by_source: dict[str, dict[str, dict[str, Any]]] = {}
    modules: dict[str, Any] = {}
    for source_config in aep_runner.SOURCES:
        source = source_config.key
        module = aep_runner._module(source_config)
        modules[source] = module
        contexts, blockers = aep_runner._read_context_subset(
            aep_runner._context_path(module, context_root.resolve()),
            required_context_ids[source],
        )
        if blockers:
            raise AnalysisValidationError(
                f"private scorer contexts failed for {source}: {_canonical_json(blockers)}"
            )
        contexts_by_source[source] = contexts

    cluster_rows: list[ClusterMetricRow] = []
    claim_rows: list[ClaimMetricRow] = []
    for key in sorted(units_by_key):
        source, unit_id = key
        unit = units_by_key[key]
        cluster = str(unit["cluster_id"])
        route = route_by_key[key]
        module = modules[source]
        packet_ids = unit["packet_ids_by_policy"]
        fixed_items_by_method: dict[str, list[dict[str, Any]]] = {}
        for policy in FIXED_POLICIES:
            packet_id = str(packet_ids[policy])
            packet = fixed_public_packets.get(packet_id)
            output = fixed_by_packet.get(packet_id)
            context = contexts_by_source[source].get(packet_id)
            if packet is None or output is None or context is None:
                raise AnalysisValidationError(
                    f"incomplete fixed policy cell for {source}/{unit_id}/{policy}"
                )
            aligned = _aligned_fixed_context(
                packet=packet,
                context=context,
                label=f"{model.model_id}/{artifacts.replicate_id}/{source}/{policy}",
            )
            items = _score_packet_items(
                module=module,
                packet=packet,
                output=output,
                context=aligned,
                label=f"{model.model_id}/{artifacts.replicate_id}/{source}/{policy}",
            )
            fixed_items_by_method[policy] = items
            _append_scored_method(
                model=model,
                replicate_id=artifacts.fixed_replicate_id,
                source=source,
                cluster=cluster,
                method=policy,
                items=items,
                cluster_rows=cluster_rows,
                claim_rows=claim_rows,
            )

        fulltrace_id = str(packet_ids["FullTrace"])
        metadata_id = str(packet_ids["MetadataOnly"])
        fulltrace_context = contexts_by_source[source][fulltrace_id]
        metadata_context = contexts_by_source[source][metadata_id]
        try:
            aep_runner._assert_paired_private_ground_truth(
                source=source,
                fulltrace_context=fulltrace_context,
                fixed_context=metadata_context,
            )
            score_context = aep_runner._score_context_for_handoff_packet(
                route=route, context=fulltrace_context
            )
        except ValueError as exc:
            raise AnalysisValidationError(str(exc)) from exc
        aep_packet_id = str(route.handoff_packet["packet_id"])
        aep_output = aep_by_packet.get(aep_packet_id)
        if aep_output is None:
            raise AnalysisValidationError(f"missing query-aware output for {source}/{unit_id}")
        aep_items = _score_packet_items(
            module=module,
            packet=route.handoff_packet,
            output=aep_output,
            context=score_context,
            label=f"{model.model_id}/{artifacts.replicate_id}/{source}/QueryAwareAEP",
        )
        try:
            aep_runner._paired_unit_rows(
                route=route,
                aep_items=aep_items,
                fixed_items=fixed_items_by_method["MetadataOnly"],
            )
        except ValueError as exc:
            raise AnalysisValidationError(str(exc)) from exc
        _append_scored_method(
            model=model,
            replicate_id=artifacts.aep_replicate_id,
            source=source,
            cluster=cluster,
            method="QueryAwareAEP",
            items=aep_items,
            cluster_rows=cluster_rows,
            claim_rows=claim_rows,
        )

    expected_cluster_rows = EXPECTED_UNITS * len(METHODS)
    expected_claim_rows = EXPECTED_CLAIMS * len(METHODS)
    if len(cluster_rows) != expected_cluster_rows or len(claim_rows) != expected_claim_rows:
        raise AnalysisValidationError(
            "scored replicate is incomplete: "
            f"cluster_rows={len(cluster_rows)}/{expected_cluster_rows}, "
            f"claim_rows={len(claim_rows)}/{expected_claim_rows}"
        )
    observed_clusters = Counter(row.source for row in cluster_rows if row.method == "FullTrace")
    if dict(observed_clusters) != SOURCE_CLUSTERS:
        raise AnalysisValidationError("scored replicate source-cluster counts are not 12/9/9")
    if set(fixed_by_packet) != {
        packet_id
        for packet_id, metadata in source_lock["packet_metadata"].items()
        if metadata["policy"] in FIXED_POLICIES
    }:
        raise AnalysisValidationError("fixed outputs are not exactly the locked FT/MO/RA packet set")
    if set(aep_by_packet) != {
        str(route.handoff_packet["packet_id"]) for route in routes
    }:
        raise AnalysisValidationError("AEP outputs are not exactly the locked query-aware packet set")

    provenance = ReplicateProvenance(
        model_id=model.model_id,
        effort=model.effort,
        artifact_group_id=artifacts.replicate_id,
        fixed_condition_replicate_id=artifacts.fixed_replicate_id,
        aep_condition_replicate_id=artifacts.aep_replicate_id,
        statistical_pairing="none_independent_conditions",
        harness=model.harness,
        cli_version=model.cli_version,
        harness_sha256=model.harness_sha256,
        fixed_prompt_contract_sha256=str(fixed_prompt["sha256"]),
        aep_prompt_contract_sha256=str(aep_prompt["sha256"]),
        fixed_run_report_sha256=_file_sha256(artifacts.fixed_run_report),
        fixed_outputs_sha256=fixed_outputs_sha,
        aep_run_report_sha256=_file_sha256(artifacts.aep_run_report),
        aep_outputs_sha256=aep_outputs_sha,
        fixed_model_calls=int((fixed_report.get("resume") or {}).get("new_model_calls", 0)),
        aep_model_calls=int((aep_report.get("resume") or {}).get("new_model_calls", 0)),
    )
    return cluster_rows, claim_rows, provenance


def _rows_as_dicts(rows: Iterable[ClusterMetricRow]) -> list[dict[str, Any]]:
    return [asdict(row) for row in rows]


def _stable_seed(base: int, *labels: str) -> int:
    digest = hashlib.sha256("\x1f".join(labels).encode("utf-8")).hexdigest()
    return base ^ int(digest[:8], 16)


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise AnalysisValidationError("cannot take a percentile of no bootstrap draws")
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def _condition_for_method(method: str) -> str:
    return "query_aware_aep" if method == "QueryAwareAEP" else "fixed"


def _method_replicate_values(
    rows: Sequence[ClusterMetricRow], *, method: str, metric: str
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, list[str]]]:
    values: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row.method == method:
            values[row.replicate_id][row.source][row.cluster] = float(getattr(row, metric))
    if not values:
        raise AnalysisValidationError(f"no scored rows for {method}/{metric}")

    expect_aep_ids = method == "QueryAwareAEP"
    replicate_ids = sorted(values)
    if any(replicate_id.startswith("aep-") != expect_aep_ids for replicate_id in replicate_ids):
        raise AnalysisValidationError(f"condition replicate ids are mislabeled for {method}")

    clusters_by_source: dict[str, list[str]] = {}
    for source in sorted(SOURCE_CLUSTERS):
        expected: set[str] | None = None
        for replicate_id in replicate_ids:
            clusters = set(values[replicate_id].get(source, {}))
            if expected is None:
                expected = clusters
            elif clusters != expected:
                raise AnalysisValidationError(
                    f"condition replicate cluster sets differ for {method}/{source}"
                )
        clusters_by_source[source] = sorted(expected or set())
        if len(clusters_by_source[source]) != SOURCE_CLUSTERS[source]:
            raise AnalysisValidationError(
                f"condition source-cluster count mismatch for {method}/{source}"
            )
    return values, clusters_by_source


def _condition_estimate(
    values: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    replicate_ids: Sequence[str],
    sampled_clusters: Mapping[str, Sequence[str]],
) -> float:
    replicate_estimates = []
    for replicate_id in replicate_ids:
        source_estimates = [
            _mean(values[replicate_id][source][cluster] for cluster in sampled_clusters[source])
            for source in sorted(SOURCE_CLUSTERS)
        ]
        replicate_estimates.append(_mean(source_estimates))
    return _mean(replicate_estimates)


def _condition_two_stage_interval(
    rows: Sequence[ClusterMetricRow],
    *,
    metric: str,
    method: str,
    n_resamples: int,
    confidence: float,
    seed: int,
    label: str,
) -> dict[str, Any]:
    values, clusters_by_source = _method_replicate_values(rows, method=method, metric=metric)
    replicate_ids = sorted(values)
    rng = random.Random(_stable_seed(seed, label, method, metric))
    draws = []
    for _ in range(n_resamples):
        sampled_replicates = [rng.choice(replicate_ids) for _ in replicate_ids]
        sampled_clusters = {
            source: [rng.choice(clusters) for _ in clusters]
            for source, clusters in clusters_by_source.items()
        }
        draws.append(
            _condition_estimate(
                values,
                replicate_ids=sampled_replicates,
                sampled_clusters=sampled_clusters,
            )
        )
    draws.sort()
    tail = (1.0 - confidence) / 2.0
    original = {source: clusters for source, clusters in clusters_by_source.items()}
    return {
        "estimate": _condition_estimate(
            values, replicate_ids=replicate_ids, sampled_clusters=original
        ),
        "lower": _percentile(draws, tail),
        "upper": _percentile(draws, 1.0 - tail),
        "confidence": confidence,
        "n_resamples": n_resamples,
        "seed": seed,
        "n_condition_replicates": len(replicate_ids),
        "condition_replicate_ids": replicate_ids,
        "n_independent_clusters": EXPECTED_UNITS,
        "clusters_by_source": dict(SOURCE_CLUSTERS),
        "method": (
            "condition-specific two-stage percentile bootstrap: replicate ids resampled, "
            "then one whole-cluster draw within source shared only across replicates of that condition"
        ),
    }


def _independent_condition_difference_interval(
    rows: Sequence[ClusterMetricRow],
    *,
    metric: str,
    target_method: str,
    reference_method: str,
    n_resamples: int,
    confidence: float,
    seed: int,
    label: str,
) -> dict[str, Any]:
    target_values, target_clusters = _method_replicate_values(
        rows, method=target_method, metric=metric
    )
    reference_values, reference_clusters = _method_replicate_values(
        rows, method=reference_method, metric=metric
    )
    if target_clusters != reference_clusters:
        raise AnalysisValidationError("condition cluster universes differ for the primary contrast")
    target_ids = sorted(target_values)
    reference_ids = sorted(reference_values)
    target_rng = random.Random(_stable_seed(seed, label, metric, "target_condition"))
    reference_rng = random.Random(_stable_seed(seed, label, metric, "reference_condition"))
    draws = []
    for _ in range(n_resamples):
        sampled_target_ids = [target_rng.choice(target_ids) for _ in target_ids]
        sampled_reference_ids = [reference_rng.choice(reference_ids) for _ in reference_ids]
        sampled_target_clusters = {
            source: [target_rng.choice(clusters) for _ in clusters]
            for source, clusters in target_clusters.items()
        }
        sampled_reference_clusters = {
            source: [reference_rng.choice(clusters) for _ in clusters]
            for source, clusters in reference_clusters.items()
        }
        target_estimate = _condition_estimate(
            target_values,
            replicate_ids=sampled_target_ids,
            sampled_clusters=sampled_target_clusters,
        )
        reference_estimate = _condition_estimate(
            reference_values,
            replicate_ids=sampled_reference_ids,
            sampled_clusters=sampled_reference_clusters,
        )
        draws.append(target_estimate - reference_estimate)
    draws.sort()
    tail = (1.0 - confidence) / 2.0
    original = {source: clusters for source, clusters in target_clusters.items()}
    target_estimate = _condition_estimate(
        target_values, replicate_ids=target_ids, sampled_clusters=original
    )
    reference_estimate = _condition_estimate(
        reference_values, replicate_ids=reference_ids, sampled_clusters=original
    )
    return {
        "estimate": target_estimate - reference_estimate,
        "target_estimate": target_estimate,
        "reference_estimate": reference_estimate,
        "lower": _percentile(draws, tail),
        "upper": _percentile(draws, 1.0 - tail),
        "confidence": confidence,
        "n_resamples": n_resamples,
        "seed": seed,
        "target_condition_replicate_ids": target_ids,
        "reference_condition_replicate_ids": reference_ids,
        "n_target_condition_replicates": len(target_ids),
        "n_reference_condition_replicates": len(reference_ids),
        "n_independent_clusters_per_condition": EXPECTED_UNITS,
        "clusters_by_source": dict(SOURCE_CLUSTERS),
        "replicate_pairing": "none",
        "method": (
            "independent-condition two-stage percentile bootstrap: target and reference "
            "replicate ids and within-source whole-cluster draws are resampled in independent streams"
        ),
    }


def _sample_sd(values: Sequence[float]) -> float | None:
    return statistics.stdev(values) if len(values) >= 2 else None


def _run_level_tables(
    rows: Sequence[ClusterMetricRow], *, seed: int, n_resamples: int, confidence: float
) -> list[dict[str, Any]]:
    run_cells: list[dict[str, Any]] = []
    groups: dict[tuple[str, str, str], list[ClusterMetricRow]] = defaultdict(list)
    for row in rows:
        groups[(row.model_id, row.effort, row.replicate_id)].append(row)
    for (model_id, effort, replicate_id), group in sorted(groups.items()):
        dict_rows = _rows_as_dicts(group)
        methods = sorted({row.method for row in group})
        for method in methods:
            for metric in PRIMARY_METRICS:
                interval = stratified_clustered_mean_interval(
                    [row for row in dict_rows if row["method"] == method],
                    source_key="source",
                    cluster_key="cluster",
                    value_key=metric,
                    n_resamples=n_resamples,
                    confidence=confidence,
                    seed=_stable_seed(seed, model_id, replicate_id, method, metric),
                )
                if interval.clusters_by_source != SOURCE_CLUSTERS:
                    raise AnalysisValidationError("run-level policy interval changed source clusters")
                run_cells.append(
                    {
                        "model_id": model_id,
                        "effort": effort,
                        "condition": _condition_for_method(method),
                        "condition_replicate_id": replicate_id,
                        "method": method,
                        "metric": metric,
                        "estimate": interval.estimate,
                        "ci_lower": interval.lower,
                        "ci_upper": interval.upper,
                        "n_independent_clusters": EXPECTED_UNITS,
                    }
                )
    return run_cells


def _across_replicate_tables(
    rows: Sequence[ClusterMetricRow],
    run_cells: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    n_resamples: int,
    confidence: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    across_cells: list[dict[str, Any]] = []
    across_deltas: list[dict[str, Any]] = []
    models = sorted({row.model_id for row in rows})
    for model_id in models:
        model_rows = [row for row in rows if row.model_id == model_id]
        effort = next(row.effort for row in model_rows)
        for method in METHODS:
            for metric in PRIMARY_METRICS:
                points = [
                    float(row["estimate"])
                    for row in run_cells
                    if row["model_id"] == model_id
                    and row["method"] == method
                    and row["metric"] == metric
                ]
                interval = _condition_two_stage_interval(
                    model_rows,
                    metric=metric,
                    method=method,
                    n_resamples=n_resamples,
                    confidence=confidence,
                    seed=seed,
                    label=f"{model_id}/{method}",
                )
                if abs(interval["estimate"] - _mean(points)) > 1e-12:
                    raise AnalysisValidationError("across-replicate policy estimate drift")
                across_cells.append(
                    {
                        "model_id": model_id,
                        "effort": effort,
                        "condition": _condition_for_method(method),
                        "method": method,
                        "metric": metric,
                        "replicate_mean": _mean(points),
                        "replicate_sd": _sample_sd(points),
                        "replicate_min": min(points),
                        "replicate_max": max(points),
                        "n_condition_replicates": len(points),
                        "condition_replicate_ids": interval["condition_replicate_ids"],
                        "n_independent_clusters": EXPECTED_UNITS,
                        "two_stage_ci_lower": interval["lower"],
                        "two_stage_ci_upper": interval["upper"],
                    }
                )
        for metric in PRIMARY_METRICS:
            target_points = [
                float(row["estimate"])
                for row in run_cells
                if row["model_id"] == model_id
                and row["method"] == "QueryAwareAEP"
                and row["metric"] == metric
            ]
            reference_points = [
                float(row["estimate"])
                for row in run_cells
                if row["model_id"] == model_id
                and row["method"] == "MetadataOnly"
                and row["metric"] == metric
            ]
            interval = _independent_condition_difference_interval(
                model_rows,
                metric=metric,
                target_method="QueryAwareAEP",
                reference_method="MetadataOnly",
                n_resamples=n_resamples,
                confidence=confidence,
                seed=seed,
                label=f"{model_id}/independent_conditions",
            )
            point_delta = _mean(target_points) - _mean(reference_points)
            if abs(interval["estimate"] - point_delta) > 1e-12:
                raise AnalysisValidationError("independent-condition contrast estimate drift")
            across_deltas.append(
                {
                    "model_id": model_id,
                    "effort": effort,
                    "target_method": "QueryAwareAEP",
                    "reference_method": "MetadataOnly",
                    "metric": metric,
                    "delta_of_condition_means": point_delta,
                    "target_replicate_mean": _mean(target_points),
                    "target_replicate_sd": _sample_sd(target_points),
                    "target_replicate_min": min(target_points),
                    "target_replicate_max": max(target_points),
                    "reference_replicate_mean": _mean(reference_points),
                    "reference_replicate_sd": _sample_sd(reference_points),
                    "reference_replicate_min": min(reference_points),
                    "reference_replicate_max": max(reference_points),
                    "n_target_condition_replicates": len(target_points),
                    "n_reference_condition_replicates": len(reference_points),
                    "target_condition_replicate_ids": interval[
                        "target_condition_replicate_ids"
                    ],
                    "reference_condition_replicate_ids": interval[
                        "reference_condition_replicate_ids"
                    ],
                    "replicate_pairing": "none",
                    "n_independent_clusters_per_condition": EXPECTED_UNITS,
                    "two_stage_ci_lower": interval["lower"],
                    "two_stage_ci_upper": interval["upper"],
                    "bootstrap_method": interval["method"],
                }
            )
    return across_cells, across_deltas


def _sensitivity_rows(
    cluster_rows: Sequence[ClusterMetricRow], claim_rows: Sequence[ClaimMetricRow]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    compared_methods = {"MetadataOnly", "QueryAwareAEP"}
    source_groups: dict[tuple[str, str, str, str, str], list[ClusterMetricRow]] = defaultdict(list)
    for row in cluster_rows:
        if row.method in compared_methods:
            source_groups[
                (row.model_id, row.effort, row.replicate_id, row.source, row.method)
            ].append(row)
    for (model_id, effort, replicate_id, source, method), rows in sorted(
        source_groups.items()
    ):
        clusters = {row.cluster for row in rows}
        for metric in PRIMARY_METRICS:
            output.append(
                {
                    "summary_type": "condition_replicate_estimate",
                    "dimension": "source",
                    "name": source,
                    "source": source,
                    "model_id": model_id,
                    "effort": effort,
                    "condition": _condition_for_method(method),
                    "condition_replicate_id": replicate_id,
                    "method": method,
                    "metric": metric,
                    "estimate": _mean(float(getattr(row, metric)) for row in rows),
                    "n_clusters": len(clusters),
                    "n_claims": sum(
                        1
                        for row in claim_rows
                        if row.model_id == model_id
                        and row.replicate_id == replicate_id
                        and row.source == source
                        and row.method == method
                    ),
                    "inferential": False,
                }
            )

    family_cluster_values: dict[
        tuple[str, str, str, str, str, str, str], dict[str, list[float]]
    ] = defaultdict(lambda: defaultdict(list))
    for row in claim_rows:
        if row.method not in compared_methods:
            continue
        key = (
            row.model_id,
            row.effort,
            row.replicate_id,
            row.source,
            row.cluster,
            row.family,
            row.method,
        )
        for metric in PRIMARY_METRICS:
            family_cluster_values[key][metric].append(float(getattr(row, metric)))
    family_groups: dict[
        tuple[str, str, str, str, str, str], list[tuple[str, dict[str, list[float]]]]
    ] = defaultdict(list)
    for (
        model_id,
        effort,
        replicate_id,
        source,
        cluster,
        family,
        method,
    ), values in family_cluster_values.items():
        family_groups[(model_id, effort, replicate_id, source, family, method)].append(
            (cluster, values)
        )
    for (model_id, effort, replicate_id, source, family, method), clusters in sorted(
        family_groups.items()
    ):
        n_claims = sum(
            1
            for row in claim_rows
            if row.model_id == model_id
            and row.replicate_id == replicate_id
            and row.source == source
            and row.family == family
            and row.method == method
        )
        for metric in PRIMARY_METRICS:
            if any(metric not in values for _, values in clusters):
                raise AnalysisValidationError(f"incomplete family cell for {source}/{family}/{metric}")
            output.append(
                {
                    "summary_type": "condition_replicate_estimate",
                    "dimension": "claim_family",
                    "name": family,
                    "source": source,
                    "model_id": model_id,
                    "effort": effort,
                    "condition": _condition_for_method(method),
                    "condition_replicate_id": replicate_id,
                    "method": method,
                    "metric": metric,
                    "estimate": _mean(_mean(values[metric]) for _, values in clusters),
                    "n_clusters": len(clusters),
                    "n_claims": n_claims,
                    "inferential": False,
                }
            )
    return output


def _across_sensitivity(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[
        tuple[str, str, str, str, str, str, str], list[Mapping[str, Any]]
    ] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["dimension"]),
                str(row["name"]),
                str(row["source"]),
                str(row["model_id"]),
                str(row["effort"]),
                str(row["metric"]),
                str(row["method"]),
            )
        ].append(row)
    output: list[dict[str, Any]] = []
    marginal_by_comparison: dict[
        tuple[str, str, str, str, str, str], dict[str, dict[str, Any]]
    ] = defaultdict(dict)
    for (dimension, name, source, model_id, effort, metric, method), group in sorted(
        grouped.items()
    ):
        points = [float(row["estimate"]) for row in group]
        marginal = {
            "summary_type": "condition_marginal",
            "dimension": dimension,
            "name": name,
            "source": source,
            "model_id": model_id,
            "effort": effort,
            "condition": _condition_for_method(method),
            "method": method,
            "metric": metric,
            "replicate_mean": _mean(points),
            "replicate_sd": _sample_sd(points),
            "replicate_min": min(points),
            "replicate_max": max(points),
            "n_condition_replicates": len(points),
            "n_clusters": group[0]["n_clusters"],
            "n_claims_per_replicate": group[0]["n_claims"],
            "inferential": False,
        }
        output.append(marginal)
        marginal_by_comparison[(dimension, name, source, model_id, effort, metric)][method] = marginal

    for (dimension, name, source, model_id, effort, metric), methods in sorted(
        marginal_by_comparison.items()
    ):
        if set(methods) != {"MetadataOnly", "QueryAwareAEP"}:
            raise AnalysisValidationError(
                f"incomplete independent-condition sensitivity cell for {dimension}/{name}/{metric}"
            )
        target = methods["QueryAwareAEP"]
        reference = methods["MetadataOnly"]
        output.append(
            {
                "summary_type": "unpaired_condition_difference",
                "dimension": dimension,
                "name": name,
                "source": source,
                "model_id": model_id,
                "effort": effort,
                "target_method": "QueryAwareAEP",
                "reference_method": "MetadataOnly",
                "metric": metric,
                "delta_of_condition_means": (
                    float(target["replicate_mean"]) - float(reference["replicate_mean"])
                ),
                "n_target_condition_replicates": target["n_condition_replicates"],
                "n_reference_condition_replicates": reference["n_condition_replicates"],
                "replicate_pairing": "none",
                "inferential": False,
            }
        )
    return output


def _overclaim_rows(claim_rows: Sequence[ClaimMetricRow]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[ClaimMetricRow]] = defaultdict(list)
    for row in claim_rows:
        grouped[(row.model_id, row.effort, row.replicate_id, row.method)].append(row)
    output = []
    for (model_id, effort, replicate_id, method), rows in sorted(grouped.items()):
        overclaims = [row for row in rows if row.overclaim_rate_all == 1.0]
        output.append(
            {
                "model_id": model_id,
                "effort": effort,
                "condition": _condition_for_method(method),
                "condition_replicate_id": replicate_id,
                "method": method,
                "n_claims": len(rows),
                "n_overclaimed_claims": len(overclaims),
                "overclaim_rate_all": len(overclaims) / len(rows),
                "n_clusters_with_overclaim": len({row.cluster for row in overclaims}),
                "any_overclaim": bool(overclaims),
            }
        )
    return output


def _validate_scored_matrix(
    cluster_rows: Sequence[ClusterMetricRow],
    claim_rows: Sequence[ClaimMetricRow],
    provenance: Sequence[ReplicateProvenance],
) -> None:
    expected_groups = {
        (model_id, str(config["effort"]), replicate_id)
        for model_id, config in FROZEN_MODEL_CONFIGS.items()
        for replicate_id in config["replicate_ids"]
    }
    provenance_keys = [
        (row.model_id, row.effort, row.artifact_group_id) for row in provenance
    ]
    if len(provenance_keys) != len(set(provenance_keys)):
        raise AnalysisValidationError("duplicate artifact group ids in scored provenance")
    if set(provenance_keys) != expected_groups:
        raise AnalysisValidationError("scored provenance does not match the preregistered replicate schedule")
    for row in provenance:
        frozen = FROZEN_MODEL_CONFIGS[row.model_id]
        if (
            row.harness != frozen["harness"]
            or row.cli_version != frozen["cli_version"]
            or row.harness_sha256 != frozen["harness_sha256"]
        ):
            raise AnalysisValidationError("mixed harness versions in scored provenance")
        if (
            row.fixed_condition_replicate_id != row.artifact_group_id
            or row.aep_condition_replicate_id != f"aep-{row.artifact_group_id}"
            or row.statistical_pairing != "none_independent_conditions"
        ):
            raise AnalysisValidationError("condition replicate provenance is mislabeled or paired")

    expected_run_methods: dict[tuple[str, str, str], tuple[str, ...]] = {}
    for model_id, config in FROZEN_MODEL_CONFIGS.items():
        effort = str(config["effort"])
        for artifact_group_id in config["replicate_ids"]:
            expected_run_methods[(model_id, effort, artifact_group_id)] = FIXED_POLICIES
            expected_run_methods[(model_id, effort, f"aep-{artifact_group_id}")] = (
                "QueryAwareAEP",
            )

    cluster_keys = [
        (row.model_id, row.effort, row.replicate_id, row.source, row.cluster, row.method)
        for row in cluster_rows
    ]
    if len(cluster_keys) != len(set(cluster_keys)):
        raise AnalysisValidationError("duplicate cluster-policy cells in scored rows")
    actual_cluster_runs = {
        (row.model_id, row.effort, row.replicate_id) for row in cluster_rows
    }
    actual_claim_runs = {(row.model_id, row.effort, row.replicate_id) for row in claim_rows}
    if actual_cluster_runs != set(expected_run_methods) or actual_claim_runs != set(
        expected_run_methods
    ):
        raise AnalysisValidationError("scored rows do not match the condition-replicate schedule")
    claim_counts: Counter[tuple[str, str, str, str]] = Counter(
        (row.model_id, row.effort, row.replicate_id, row.method) for row in claim_rows
    )
    common_clusters_by_model: dict[str, set[tuple[str, str]]] = {}
    for run, expected_methods in expected_run_methods.items():
        run_rows = [
            row
            for row in cluster_rows
            if (row.model_id, row.effort, row.replicate_id) == run
        ]
        unexpected_methods = {row.method for row in run_rows} - set(expected_methods)
        if unexpected_methods:
            raise AnalysisValidationError(
                f"condition replicate contains unexpected methods: {run} {sorted(unexpected_methods)}"
            )
        first_method = expected_methods[0]
        reference_clusters = {
            (row.source, row.cluster) for row in run_rows if row.method == first_method
        }
        if len(reference_clusters) != EXPECTED_UNITS:
            raise AnalysisValidationError(
                "condition replicate does not contain exactly 30 independent clusters"
            )
        if Counter(source for source, _ in reference_clusters) != Counter(SOURCE_CLUSTERS):
            raise AnalysisValidationError("condition replicate source-cluster counts are not 12/9/9")
        prior_clusters = common_clusters_by_model.setdefault(run[0], reference_clusters)
        if prior_clusters != reference_clusters:
            raise AnalysisValidationError("condition replicates do not use the same frozen cluster universe")
        for method in expected_methods:
            method_clusters = {
                (row.source, row.cluster) for row in run_rows if row.method == method
            }
            if method_clusters != reference_clusters:
                raise AnalysisValidationError("incomplete condition cells in scored cluster matrix")
            if claim_counts[(*run, method)] != EXPECTED_CLAIMS:
                raise AnalysisValidationError("incomplete condition cells in scored claim matrix")
    for row in (*cluster_rows, *claim_rows):
        for metric in PRIMARY_METRICS:
            value = float(getattr(row, metric))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise AnalysisValidationError(f"invalid {metric} value in scored rows: {value!r}")


def analyze_scored_rows(
    *,
    cluster_rows: Sequence[ClusterMetricRow],
    claim_rows: Sequence[ClaimMetricRow],
    provenance: Sequence[ReplicateProvenance],
    bootstrap_seed: int = BOOTSTRAP_SEED,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_confidence: float = BOOTSTRAP_CONFIDENCE,
) -> dict[str, Any]:
    _validate_scored_matrix(cluster_rows, claim_rows, provenance)
    expected_artifact_groups = len(provenance)
    expected_cluster_rows = expected_artifact_groups * EXPECTED_UNITS * len(METHODS)
    expected_claim_rows = expected_artifact_groups * EXPECTED_CLAIMS * len(METHODS)
    if len(cluster_rows) != expected_cluster_rows or len(claim_rows) != expected_claim_rows:
        raise AnalysisValidationError("aggregate analysis received incomplete scored policy cells")
    run_cells = _run_level_tables(
        cluster_rows,
        seed=bootstrap_seed,
        n_resamples=bootstrap_resamples,
        confidence=bootstrap_confidence,
    )
    across_cells, across_deltas = _across_replicate_tables(
        cluster_rows,
        run_cells,
        seed=bootstrap_seed,
        n_resamples=bootstrap_resamples,
        confidence=bootstrap_confidence,
    )
    sensitivity = _sensitivity_rows(cluster_rows, claim_rows)
    return {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "status": "complete",
        "preregistration_id": PREREGISTRATION_ID,
        "design": {
            "fixed_sample_handoff_fingerprint": FIXED_HANDOFF_FINGERPRINT,
            "aep_handoff_fingerprint": AEP_HANDOFF_FINGERPRINT,
            "sample_seed": SAMPLE_SEED,
            "aep_seed": AEP_SEED,
            "policies": [*FIXED_POLICIES, QUERY_AWARE_POLICY],
            "n_independent_clusters": EXPECTED_UNITS,
            "clusters_by_source": dict(SOURCE_CLUSTERS),
            "n_unique_claims": EXPECTED_CLAIMS,
            "artifact_groups_by_model": {
                model_id: list(config["replicate_ids"])
                for model_id, config in FROZEN_MODEL_CONFIGS.items()
            },
            "condition_replicates_by_model": {
                model_id: {
                    "fixed": list(config["replicate_ids"]),
                    "query_aware_aep": [
                        f"aep-{replicate_id}" for replicate_id in config["replicate_ids"]
                    ],
                }
                for model_id, config in FROZEN_MODEL_CONFIGS.items()
            },
            "replicate_pairing": "none",
            "independence_statement": (
                "The primary unit is the natural source cluster. Fixed and query-aware condition "
                "replicates are independently executed stochastic measurements; matching rNN suffixes "
                "are operational artifact groups, not matched seeds or statistical pairs."
            ),
        },
        "bootstrap": {
            "seed": bootstrap_seed,
            "n_resamples": bootstrap_resamples,
            "confidence": bootstrap_confidence,
            "condition_replicate_marginals": (
                "whole-cluster resampling within source with equal source weight, separately for each "
                "condition replicate"
            ),
            "across_condition_marginals": (
                "replicate ids are resampled within one condition, with a whole-cluster draw shared "
                "only across selected replicates of that same condition"
            ),
            "primary_contrast": (
                "target and reference replicate ids and within-source whole-cluster draws are "
                "resampled in independent streams; no rNN/aep-rNN pairing is used"
            ),
            "caveat": (
                "With two replicates per model, stochastic SD/range and two-stage intervals are "
                "descriptive stability summaries, not a powered model-comparison test."
            ),
        },
        "provenance": [asdict(row) for row in provenance],
        "policy_cells": {"run_level": run_cells, "across_replicates": across_cells},
        "independent_aep_minus_metadata_only": {
            "estimand": (
                "mean QueryAwareAEP condition-replicate marginal minus mean MetadataOnly "
                "condition-replicate marginal"
            ),
            "replicate_pairing": "none",
            "direction": (
                "positive favors QueryAwareAEP for response, support, and utility; "
                "negative favors QueryAwareAEP for overclaim"
            ),
            "condition_replicate_estimates": [
                row
                for row in run_cells
                if row["method"] in {"MetadataOnly", "QueryAwareAEP"}
            ],
            "across_conditions": across_deltas,
        },
        "overclaim": _overclaim_rows(claim_rows),
        "sensitivity": {
            "status": "descriptive_not_inferential",
            "run_level": sensitivity,
            "across_replicates": _across_sensitivity(sensitivity),
        },
        "privacy_boundary": {
            "private_contexts_loaded_after_public_and_provenance_validation": True,
            "per_claim_rows_serialized": False,
            "per_cluster_rows_serialized": False,
            "packet_or_claim_ids_serialized": False,
            "private_witness_or_context_values_serialized": False,
            "external_model_called_by_analyzer": False,
        },
    }


def analyze_plan(plan: ValidatedPlan, *, context_root: Path) -> dict[str, Any]:
    _validate_provenance_lock(plan.provenance_lock, context_root=context_root.resolve())
    cluster_rows: list[ClusterMetricRow] = []
    claim_rows: list[ClaimMetricRow] = []
    provenance: list[ReplicateProvenance] = []
    for model in plan.models:
        for artifacts in model.replicates:
            scored_clusters, scored_claims, run_provenance = _score_replicate(
                plan, model, artifacts, context_root=context_root
            )
            cluster_rows.extend(scored_clusters)
            claim_rows.extend(scored_claims)
            provenance.append(run_provenance)
    report = analyze_scored_rows(
        cluster_rows=cluster_rows,
        claim_rows=claim_rows,
        provenance=provenance,
        bootstrap_seed=plan.bootstrap_seed,
        bootstrap_resamples=plan.bootstrap_resamples,
        bootstrap_confidence=plan.bootstrap_confidence,
    )
    report["input_manifest"] = {
        "path": _display_path(plan.source_path),
        "sha256": _file_sha256(plan.source_path),
        "provenance_lock_sha256": _canonical_sha256(plan.provenance_lock),
        "provenance_file_count": len(plan.provenance_lock["files"]),
    }
    return report


def _csv_text(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        raise AnalysisValidationError("refusing to write an empty CSV table")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def markdown_report(report: Mapping[str, Any]) -> str:
    design = report["design"]
    contrast = report["independent_aep_minus_metadata_only"]
    lines = [
        "# Real-Auditor Replicate Analysis",
        "",
        f"Status: **{report['status']}**",
        "",
        (
            f"Independent sample: n={design['n_independent_clusters']} natural clusters "
            f"({design['clusters_by_source']}); model replicates are repeated measurements, not added n."
        ),
        "",
        "## Independent-Condition Contrast",
        "",
        "| Model | Metric | AEP mean | MetadataOnly mean | Delta | Two-stage 95% interval | R AEP/fixed |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in contrast["across_conditions"]:
        lines.append(
            "| {model_id} ({effort}) | {metric} | {target} | {reference} | {delta} | "
            "[{lower}, {upper}] | {target_n}/{reference_n} |".format(
                model_id=row["model_id"],
                effort=row["effort"],
                metric=row["metric"],
                target=_fmt(row["target_replicate_mean"]),
                reference=_fmt(row["reference_replicate_mean"]),
                delta=_fmt(row["delta_of_condition_means"]),
                lower=_fmt(row["two_stage_ci_lower"]),
                upper=_fmt(row["two_stage_ci_upper"]),
                target_n=row["n_target_condition_replicates"],
                reference_n=row["n_reference_condition_replicates"],
            )
        )
    lines.extend(
        [
            "",
            "## Condition-Replicate Marginals",
            "",
            "| Model | Condition | Replicate | Metric | Estimate | Cluster 95% interval |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for row in contrast["condition_replicate_estimates"]:
        lines.append(
            f"| {row['model_id']} ({row['effort']}) | {row['condition']} | "
            f"{row['condition_replicate_id']} | {row['metric']} | {_fmt(row['estimate'])} | "
            f"[{_fmt(row['ci_lower'])}, {_fmt(row['ci_upper'])}] |"
        )
    lines.extend(
        [
            "",
            "## Overclaim",
            "",
            "| Model | Replicate | Method | Claims | Overclaims | Rate | Clusters |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in report["overclaim"]:
        lines.append(
            f"| {row['model_id']} ({row['effort']}) | {row['condition_replicate_id']} | "
            f"{row['method']} | "
            f"{row['n_claims']} | {row['n_overclaimed_claims']} | {_fmt(row['overclaim_rate_all'])} | "
            f"{row['n_clusters_with_overclaim']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation Lock",
            "",
            f"- {design['independence_statement']}",
            f"- {report['bootstrap']['caveat']}",
            "- Source and claim-family tables are preregistered descriptive sensitivity analyses, not powered tests.",
            "- No model-comparison claim is produced by this analyzer.",
            "",
        ]
    )
    return "\n".join(lines)


def output_documents(report: Mapping[str, Any]) -> dict[str, str]:
    policy_rows = [
        {"level": "condition_replicate", **row}
        for row in report["policy_cells"]["run_level"]
    ] + [
        {"level": "condition_summary", **row}
        for row in report["policy_cells"]["across_replicates"]
    ]
    sensitivity_rows = [
        {"level": "condition_replicate", **row}
        for row in report["sensitivity"]["run_level"]
    ] + [
        {"level": "condition_summary", **row}
        for row in report["sensitivity"]["across_replicates"]
    ]
    return {
        "analysis.json": json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        "condition_replicate_estimates.csv": _csv_text(
            report["independent_aep_minus_metadata_only"]["condition_replicate_estimates"]
        ),
        "across_condition_unpaired_deltas.csv": _csv_text(
            report["independent_aep_minus_metadata_only"]["across_conditions"]
        ),
        "policy_cells.csv": _csv_text(policy_rows),
        "overclaim.csv": _csv_text(report["overclaim"]),
        "sensitivity.csv": _csv_text(sensitivity_rows),
        "analysis.md": markdown_report(report),
    }


def write_outputs(report: Mapping[str, Any], output_dir: Path) -> list[Path]:
    destination = output_dir.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise AnalysisValidationError(f"output directory is not empty: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    documents = output_documents(report)
    with tempfile.TemporaryDirectory(prefix="real-auditor-analysis-", dir=destination.parent) as tmp:
        stage = Path(tmp)
        for name, text in documents.items():
            (stage / name).write_text(text, encoding="utf-8")
        destination.mkdir(parents=True, exist_ok=True)
        for name in documents:
            (stage / name).replace(destination / name)
    return [destination / name for name in documents]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--private-context-root",
        type=Path,
        default=V0_2_SCORER_CONTEXT_ROOT,
        help=(
            "root containing the byte-locked v0.2 scorer-private context JSONL files "
            "(defaults to the frozen real_auditor_v0.2/scorer_contexts snapshot)"
        ),
    )
    parser.add_argument(
        "--print-prompt-locks",
        action="store_true",
        help="print deterministic frozen prompt-contract hashes and exit without reading run artifacts",
    )
    parser.add_argument(
        "--write-input-template",
        type=Path,
        help="write the preregistered path-complete input manifest (contains no result values)",
    )
    parser.add_argument(
        "--verify-input-lock",
        type=Path,
        help="validate all manifest locks without requiring planned run artifacts",
    )
    parser.add_argument(
        "--attest-claude-run-report",
        type=Path,
        help=(
            "write run_report.attested.json with reconstructed mandatory batch hashes; "
            "requires --input-manifest and never invokes Claude"
        ),
    )
    args = parser.parse_args(argv)
    try:
        preflight_modes = sum(
            (
                bool(args.print_prompt_locks),
                args.write_input_template is not None,
                args.verify_input_lock is not None,
                args.attest_claude_run_report is not None,
            )
        )
        if preflight_modes > 1:
            parser.error(
                "--print-prompt-locks, --write-input-template, --verify-input-lock, and "
                "--attest-claude-run-report are mutually exclusive"
            )
        if args.print_prompt_locks:
            locks = {
                harness: {
                    "fixed": prompt_contract(harness, FIXED_SAMPLE_ROOT, kind="fixed")["sha256"],
                    "query_aware": prompt_contract(
                        harness, AEP_HANDOFF_ROOT, kind="query_aware"
                    )["sha256"],
                }
                for harness in ("claude", "codex")
            }
            print(json.dumps(locks, indent=2, sort_keys=True))
            return 0
        if args.write_input_template is not None:
            destination = args.write_input_template.resolve()
            if destination.exists():
                raise AnalysisValidationError(f"refusing to replace existing template: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                json.dumps(
                    input_manifest_template(
                        context_root=args.private_context_root.resolve()
                    ),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            print(json.dumps({"input_manifest": _display_path(destination), "result_data": False}))
            return 0
        if args.verify_input_lock is not None:
            plan = load_plan(
                args.verify_input_lock,
                context_root=args.private_context_root.resolve(),
                require_run_artifacts=False,
            )
            print(
                json.dumps(
                    {
                        "status": "valid",
                        "input_manifest": _display_path(plan.source_path),
                        "provenance_file_count": len(plan.provenance_lock["files"]),
                        "run_artifacts_checked": False,
                        "external_model_called": False,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.attest_claude_run_report is not None:
            if args.input_manifest is None:
                parser.error("--attest-claude-run-report requires --input-manifest")
            plan = load_plan(
                args.input_manifest,
                context_root=args.private_context_root.resolve(),
                require_run_artifacts=False,
            )
            destination = attest_claude_run_report(
                plan, args.attest_claude_run_report
            )
            print(
                json.dumps(
                    {
                        "status": "attested",
                        "attested_run_report": _display_path(destination),
                        "external_model_called": False,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.input_manifest is None or args.output_dir is None:
            parser.error("--input-manifest and --output-dir are required for analysis")
        plan = load_plan(
            args.input_manifest, context_root=args.private_context_root.resolve()
        )
        report = analyze_plan(plan, context_root=args.private_context_root.resolve())
        written = write_outputs(report, args.output_dir)
    except (AnalysisValidationError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "status": report["status"],
                "n_independent_clusters": report["design"]["n_independent_clusters"],
                "outputs": [_display_path(path) for path in written],
                "external_model_called": False,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
