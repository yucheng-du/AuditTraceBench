#!/usr/bin/env python3
"""Run the frozen n30 multi-budget matched-selector AEP frontier offline.

No external model is called. Public selectors run first on hash-locked packets.
The existing deterministic source auditors are then evaluated against exact,
matched scorer-private contexts. Only aggregate private-scored metrics and a
commitment to the selected context rows are written.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first.aep_bridge_reference import (
    canonical_json,
    canonical_sha256,
)
from audittracebench.scenario_first.aep_frontier import (
    DEFAULT_BUDGET_FRACTIONS,
    DEFAULT_RANDOM_SEEDS,
    FRONTIER_PACKET_POLICY,
    METHOD_ORDER,
    QUERY_AGNOSTIC,
    QUERY_AWARE,
    SCHEMA_VERSION,
    SEEDED_RANDOM,
    FrontierContractError,
    FrontierSelection,
    budget_label,
    equal_source_cluster_macro,
    frontier_packet,
    matched_selector_frontier_point,
    summarize_claim_items,
)
from audittracebench.scenario_first.aep_packet_exposure import (
    PROTOCOL_RESIDUAL,
    PUBLIC_VIEW,
    TASK_CONTEXT,
    AUDIT_CLAIMS_QUERY_PRIOR,
    accounting_contract,
    public_scenario_source_identity_sha256,
)
from audittracebench.scenario_first.statistics import (
    stratified_clustered_mean_interval,
    stratified_paired_cluster_difference_interval,
)
from experiments import run_scenario_first_llm_auditor_sample as sample_runner


RUN_DATE = "2026-07-17"
DEFAULT_SAMPLE_ROOT = (
    ROOT
    / "artifacts/scenario_first/llm_auditor_sample_scaled/seed_20260712_n30"
)
DEFAULT_AEP_ROOT = (
    ROOT
    / "artifacts/scenario_first/aep_bridge_scaled/seed_20260712_n30_metadata_cap"
)
DEFAULT_OUTPUT_DIR = ROOT / "artifacts/scenario_first/aep_frontier_v0.1"

EXPECTED_SAMPLE_SCHEMA = "scenario_first_llm_auditor_sample_v0.2"
EXPECTED_SAMPLE_MANIFEST_SHA256 = (
    "2c46408f37dc0f67868015abbe7331dc3a315c355846ba0668ecd28646ff7d83"
)
EXPECTED_SAMPLE_FINGERPRINT = (
    "4c85464527d9562fa38824886f40c766467f5b57b01f40fb4690cd70113972ef"
)
EXPECTED_AEP_MANIFEST_SHA256 = (
    "ff680c9716ccd26ec26beffd40b42a06ae64f1d9c054f767970234c9c9022ac2"
)
EXPECTED_AEP_FINGERPRINT = (
    "078d7af00a5e566e214181a8a4cf6761020acf3e2c79f746a2a3dd4d9a26243c"
)
EXPECTED_CONTEXT_SUBSET_SHA256 = (
    "155653dc10f1790d63d8d5a2d34d40cdbbda1fb526f24d8b3887a72646697122"
)
EXPECTED_COUNTS = {
    "unique_case_task_units": 30,
    "unique_clusters": 30,
    "unique_claims": 125,
    "packets": 210,
}
EXPECTED_SOURCE_COUNTS = {"tau_airline": 12, "privacylens": 9, "trail": 9}

BOOTSTRAP_SEED = 20260717
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_CONFIDENCE = 0.95
UTILITY_ALPHA = 0.5

PERFORMANCE_METRICS = (
    "public_reference_answerable_rate",
    "response_rate",
    "supported_answer_rate",
    "selective_utility",
    "overclaim_rate_all",
)
EXPOSURE_METRICS = (
    "canonical_view_bytes",
    "disclosed_evidence_leaf_count",
    "disclosed_evidence_leaf_bytes",
    "canonical_packet_bytes",
    "packet_component_public_view_bytes",
    "packet_component_query_prior_bytes",
    "packet_component_task_context_bytes",
    "packet_component_protocol_residual_bytes",
)
PRIVATE_METRICS = (
    "response_rate",
    "supported_answer_rate",
    "selective_utility",
    "overclaim_rate_all",
)


class FrozenInputError(ValueError):
    """Raised when an exact frozen frontier input cannot be established."""


@dataclass(frozen=True)
class SourceSpec:
    key: str
    sample_batch_prefix: str
    module_name: str


SOURCES = (
    SourceSpec(
        "tau_airline",
        "tau_airline",
        "audittracebench.scenario_first.tau_airline",
    ),
    SourceSpec(
        "privacylens",
        "privacylens",
        "audittracebench.scenario_first.privacylens",
    ),
    SourceSpec("trail", "trail_otel", "audittracebench.scenario_first.trail"),
)
SOURCE_BY_KEY = {source.key: source for source in SOURCES}


@dataclass
class FrozenUnit:
    source: str
    unit_id: str
    cluster_id: str
    full_packet: dict[str, Any]
    metadata_packet: dict[str, Any]
    frozen_aep_view: dict[str, Any]
    scorer_module: Any
    scorer_context: dict[str, Any]


@dataclass
class FrozenInputs:
    units: list[FrozenUnit]
    input_lock: dict[str, Any]


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n"


def _repo_path(path: Path | str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def _safe_child(root: Path, relative: str) -> Path:
    if not relative or Path(relative).is_absolute():
        raise FrozenInputError(f"unsafe or empty manifest path: {relative!r}")
    resolved_root = root.resolve()
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise FrozenInputError(f"manifest path escapes its root: {relative}") from exc
    return resolved


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FrozenInputError(f"missing exact input: {_display_path(path)}")
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise FrozenInputError(f"cannot read exact JSON input {_display_path(path)}: {exc}") from exc
    if not isinstance(value, dict):
        raise FrozenInputError(f"exact JSON input is not an object: {_display_path(path)}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FrozenInputError(f"missing scorer-private input: {_display_path(path)}")
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise FrozenInputError(
                f"{_display_path(path)}:{line_number}: invalid JSON: {exc.msg}"
            ) from exc
        if not isinstance(value, dict):
            raise FrozenInputError(
                f"{_display_path(path)}:{line_number}: expected an object"
            )
        rows.append(value)
    return rows


def _claim_contract(packet_or_context: Mapping[str, Any]) -> list[dict[str, str]]:
    claims = packet_or_context.get("audit_claims")
    if claims is None:
        claims = packet_or_context.get("claims")
    if not isinstance(claims, list) or not claims:
        raise FrozenInputError("packet or private context has no claims")
    contract: list[dict[str, str]] = []
    for claim in claims:
        if not isinstance(claim, Mapping):
            raise FrozenInputError("claim contract contains a non-object")
        claim_id = claim.get("claim_id")
        claim_type = claim.get("claim_type")
        if not isinstance(claim_id, str) or not isinstance(claim_type, str):
            raise FrozenInputError("claim contract is missing a claim id or type")
        contract.append({"claim_id": claim_id, "claim_type": claim_type})
    if len({row["claim_id"] for row in contract}) != len(contract):
        raise FrozenInputError("claim contract contains duplicate claim ids")
    return contract


def _validate_sample_manifest(
    sample_root: Path,
) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    public_root = sample_root / "ai_auditor_public"
    manifest_path = public_root / "manifest.json"
    manifest = _load_json(manifest_path)
    actual_manifest_sha = _sha256_path(manifest_path)
    if actual_manifest_sha != EXPECTED_SAMPLE_MANIFEST_SHA256:
        raise FrozenInputError(
            "frozen n30 public manifest SHA-256 mismatch: "
            f"{actual_manifest_sha} != {EXPECTED_SAMPLE_MANIFEST_SHA256}"
        )
    validation = sample_runner.validate_public_bundle(output_root=sample_root)
    if validation.get("pass") is not True:
        raise FrozenInputError(
            f"frozen n30 public bundle validation failed: {validation.get('issues')}"
        )
    if manifest.get("schema_version") != EXPECTED_SAMPLE_SCHEMA:
        raise FrozenInputError("frozen n30 sample schema version changed")
    if validation.get("handoff_fingerprint") != EXPECTED_SAMPLE_FINGERPRINT:
        raise FrozenInputError("frozen n30 sample fingerprint changed")
    counts = manifest.get("counts") or {}
    for key, expected in EXPECTED_COUNTS.items():
        if counts.get(key) != expected:
            raise FrozenInputError(
                f"frozen n30 count {key} changed: {counts.get(key)!r} != {expected}"
            )
    if counts.get("unique_case_task_units_by_source") != EXPECTED_SOURCE_COUNTS:
        raise FrozenInputError("frozen n30 source counts changed")
    return manifest, public_root, validation


def _sample_packets(
    manifest: Mapping[str, Any], public_root: Path
) -> dict[tuple[str, str], dict[str, Any]]:
    packets: dict[tuple[str, str], dict[str, Any]] = {}
    expected_keys = {
        (source.key, policy)
        for source in SOURCES
        for policy in ("FullTrace", "MetadataOnly")
    }
    seen_batch_keys: set[tuple[str, str]] = set()
    for batch_row in manifest.get("batches") or []:
        if not isinstance(batch_row, Mapping):
            raise FrozenInputError("sample manifest contains a non-object batch row")
        key = (str(batch_row.get("source") or ""), str(batch_row.get("policy") or ""))
        if key not in expected_keys:
            continue
        if key in seen_batch_keys:
            raise FrozenInputError(f"sample manifest repeats batch {key}")
        seen_batch_keys.add(key)
        batch = _load_json(_safe_child(public_root, str(batch_row.get("path") or "")))
        packet_rows = batch.get("packets")
        if not isinstance(packet_rows, list):
            raise FrozenInputError(f"sample batch {key} has no packet list")
        actual_ids = [packet.get("packet_id") for packet in packet_rows]
        if actual_ids != batch_row.get("packet_ids"):
            raise FrozenInputError(f"sample batch order changed for {key}")
        for packet in packet_rows:
            if not isinstance(packet, dict):
                raise FrozenInputError(f"sample batch {key} contains a non-object packet")
            packet_id = packet.get("packet_id")
            if not isinstance(packet_id, str) or not packet_id:
                raise FrozenInputError(f"sample batch {key} contains an invalid packet id")
            packet_key = (key[0], packet_id)
            if packet_key in packets:
                raise FrozenInputError(f"sample repeats packet {packet_key}")
            packets[packet_key] = packet
    if seen_batch_keys != expected_keys:
        raise FrozenInputError(
            f"sample is missing FullTrace/MetadataOnly batches: {sorted(expected_keys - seen_batch_keys)}"
        )
    if len(packets) != 60:
        raise FrozenInputError(f"expected 60 paired public packets, found {len(packets)}")
    return packets


def _validate_aep_handoff(aep_root: Path) -> tuple[dict[str, Any], dict[tuple[str, str], dict[str, Any]]]:
    manifest_path = aep_root / "manifest.json"
    manifest = _load_json(manifest_path)
    actual_manifest_sha = _sha256_path(manifest_path)
    if actual_manifest_sha != EXPECTED_AEP_MANIFEST_SHA256:
        raise FrozenInputError(
            "frozen AEP manifest SHA-256 mismatch: "
            f"{actual_manifest_sha} != {EXPECTED_AEP_MANIFEST_SHA256}"
        )
    if manifest.get("handoff_fingerprint") != EXPECTED_AEP_FINGERPRINT:
        raise FrozenInputError("frozen AEP handoff fingerprint changed")
    if (manifest.get("source_sample") or {}).get(
        "handoff_fingerprint"
    ) != EXPECTED_SAMPLE_FINGERPRINT:
        raise FrozenInputError("frozen AEP handoff references a different source sample")
    if manifest.get("status") != "ready_for_external_auditor":
        raise FrozenInputError("frozen AEP handoff is not complete")
    if manifest.get("cap_policy") != "MetadataOnly" or manifest.get("seed") != 20260712:
        raise FrozenInputError("frozen AEP cap policy or seed changed")
    counts = manifest.get("counts") or {}
    if counts.get("packets") != 30 or counts.get("by_source") != EXPECTED_SOURCE_COUNTS:
        raise FrozenInputError("frozen AEP packet counts changed")

    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for row in manifest.get("batches") or []:
        if not isinstance(row, Mapping):
            raise FrozenInputError("AEP manifest contains a non-object batch row")
        source = str(row.get("source") or "")
        if source not in SOURCE_BY_KEY:
            raise FrozenInputError(f"AEP manifest contains unknown source {source!r}")
        path = _safe_child(aep_root, str(row.get("path") or ""))
        if _sha256_path(path) != row.get("sha256"):
            raise FrozenInputError(f"frozen AEP batch SHA-256 mismatch: {_display_path(path)}")
        batch = _load_json(path)
        packet_rows = batch.get("packets")
        if not isinstance(packet_rows, list) or len(packet_rows) != row.get("packet_count"):
            raise FrozenInputError(f"frozen AEP batch count mismatch for {source}")
        for packet in packet_rows:
            if not isinstance(packet, dict):
                raise FrozenInputError("frozen AEP batch contains a non-object packet")
            identity = public_scenario_source_identity_sha256(source, packet)
            key = (source, identity)
            if key in indexed:
                raise FrozenInputError(f"frozen AEP repeats public identity {key}")
            indexed[key] = packet
    if len(indexed) != 30:
        raise FrozenInputError(f"expected 30 frozen AEP packets, found {len(indexed)}")
    return manifest, indexed


def _load_private_contexts(
    public_units: list[tuple[dict[str, Any], dict[str, Any], Mapping[str, Any]]]
) -> tuple[dict[tuple[str, str], tuple[Any, dict[str, Any]]], dict[str, Any]]:
    contexts_by_packet: dict[tuple[str, str], tuple[Any, dict[str, Any]]] = {}
    selected_commitment_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []

    units_by_source: dict[str, list[dict[str, Any]]] = {source.key: [] for source in SOURCES}
    for full_packet, _metadata_packet, unit in public_units:
        units_by_source[str(unit.get("source"))].append(full_packet)

    for source in SOURCES:
        module = importlib.import_module(source.module_name)
        contexts_path = Path(module.CONTEXTS)
        rows = _read_jsonl(contexts_path)
        indexed: dict[str, dict[str, Any]] = {}
        for row in rows:
            packet_id = row.get("packet_id")
            if not isinstance(packet_id, str) or not packet_id:
                raise FrozenInputError(f"{source.key} private context is missing packet_id")
            if packet_id in indexed:
                raise FrozenInputError(f"{source.key} repeats private context {packet_id}")
            indexed[packet_id] = row

        selected_count = 0
        for packet in units_by_source[source.key]:
            packet_id = str(packet["packet_id"])
            context = indexed.get(packet_id)
            if context is None:
                raise FrozenInputError(
                    f"{source.key} is missing exact private context {packet_id}"
                )
            if canonical_json(context.get("public_view")) != canonical_json(
                packet.get("public_view")
            ):
                raise FrozenInputError(
                    f"{source.key} private/public FullTrace mismatch for {packet_id}"
                )
            if _claim_contract(context) != _claim_contract(packet):
                raise FrozenInputError(
                    f"{source.key} private/public claim mismatch for {packet_id}"
                )
            contexts_by_packet[(source.key, packet_id)] = (module, context)
            selected_commitment_rows.append(
                {"source": source.key, "packet_id": packet_id, "context": context}
            )
            selected_count += 1
        source_rows.append(
            {
                "source": source.key,
                "selected_rows": selected_count,
            }
        )

    subset_sha = canonical_sha256(selected_commitment_rows)
    if subset_sha != EXPECTED_CONTEXT_SUBSET_SHA256:
        raise FrozenInputError(
            "selected n30 scorer-private context commitment changed: "
            f"{subset_sha} != {EXPECTED_CONTEXT_SUBSET_SHA256}"
        )
    return contexts_by_packet, {
        "selected_context_rows_sha256": subset_sha,
        "selected_rows": len(selected_commitment_rows),
        "sources": source_rows,
        "private_values_serialized": False,
    }


def validate_frozen_inputs(
    *,
    sample_root: Path | str = DEFAULT_SAMPLE_ROOT,
    aep_root: Path | str = DEFAULT_AEP_ROOT,
) -> FrozenInputs:
    sample_root = _repo_path(sample_root)
    aep_root = _repo_path(aep_root)
    manifest, public_root, public_validation = _validate_sample_manifest(sample_root)
    sample_packets = _sample_packets(manifest, public_root)
    aep_manifest, aep_by_identity = _validate_aep_handoff(aep_root)

    units = manifest.get("units")
    if not isinstance(units, list) or len(units) != 30:
        raise FrozenInputError("frozen sample does not contain exactly 30 unit rows")
    public_units: list[tuple[dict[str, Any], dict[str, Any], Mapping[str, Any]]] = []
    sample_identity_keys: set[tuple[str, str]] = set()
    for unit in units:
        if not isinstance(unit, Mapping):
            raise FrozenInputError("frozen sample contains a non-object unit row")
        source = str(unit.get("source") or "")
        unit_id = str(unit.get("unit_id") or "")
        cluster_id = str(unit.get("cluster_id") or "")
        if source not in SOURCE_BY_KEY or not unit_id or not cluster_id:
            raise FrozenInputError("frozen sample unit routing is invalid")
        packet_ids = unit.get("packet_ids_by_policy")
        if not isinstance(packet_ids, Mapping):
            raise FrozenInputError(f"frozen unit {source}/{unit_id} has no packet map")
        full_id = packet_ids.get("FullTrace")
        metadata_id = packet_ids.get("MetadataOnly")
        full_packet = sample_packets.get((source, str(full_id)))
        metadata_packet = sample_packets.get((source, str(metadata_id)))
        if full_packet is None or metadata_packet is None:
            raise FrozenInputError(f"frozen unit {source}/{unit_id} lacks paired packets")
        if _claim_contract(full_packet) != _claim_contract(metadata_packet):
            raise FrozenInputError(f"paired claim contract drift for {source}/{unit_id}")
        identity = public_scenario_source_identity_sha256(source, full_packet)
        if identity != public_scenario_source_identity_sha256(source, metadata_packet):
            raise FrozenInputError(f"paired public identity drift for {source}/{unit_id}")
        sample_identity_keys.add((source, identity))
        public_units.append((full_packet, metadata_packet, unit))
    if sample_identity_keys != set(aep_by_identity):
        raise FrozenInputError("frozen sample and AEP public identity sets differ")

    contexts, context_lock = _load_private_contexts(public_units)
    frozen_units: list[FrozenUnit] = []
    for full_packet, metadata_packet, unit in public_units:
        source = str(unit["source"])
        identity = public_scenario_source_identity_sha256(source, full_packet)
        aep_packet = aep_by_identity[(source, identity)]
        if _claim_contract(aep_packet) != _claim_contract(full_packet):
            raise FrozenInputError(
                f"frozen AEP claim contract drift for {source}/{unit['unit_id']}"
            )
        module, context = contexts[(source, str(full_packet["packet_id"]))]
        frozen_units.append(
            FrozenUnit(
                source=source,
                unit_id=str(unit["unit_id"]),
                cluster_id=str(unit["cluster_id"]),
                full_packet=full_packet,
                metadata_packet=metadata_packet,
                frozen_aep_view=copy.deepcopy(aep_packet["public_view"]),
                scorer_module=module,
                scorer_context=context,
            )
        )

    source_counts = {
        source: sum(unit.source == source for unit in frozen_units)
        for source in EXPECTED_SOURCE_COUNTS
    }
    if source_counts != EXPECTED_SOURCE_COUNTS:
        raise FrozenInputError("validated frozen unit counts are not 12/9/9")
    if len({unit.cluster_id for unit in frozen_units}) != 30:
        raise FrozenInputError("validated frozen units do not have 30 distinct clusters")

    return FrozenInputs(
        units=frozen_units,
        input_lock={
            "sample_root": _display_path(sample_root),
            "sample_manifest_sha256": EXPECTED_SAMPLE_MANIFEST_SHA256,
            "sample_handoff_fingerprint": EXPECTED_SAMPLE_FINGERPRINT,
            "sample_public_validation": public_validation,
            "aep_root": _display_path(aep_root),
            "aep_manifest_sha256": EXPECTED_AEP_MANIFEST_SHA256,
            "aep_handoff_fingerprint": EXPECTED_AEP_FINGERPRINT,
            "aep_source_sample_fingerprint": (aep_manifest.get("source_sample") or {}).get(
                "handoff_fingerprint"
            ),
            "scorer_private_context_commitment": context_lock,
            "counts": {
                "units": 30,
                "clusters": 30,
                "claims": 125,
                "by_source": EXPECTED_SOURCE_COUNTS,
            },
        },
    )


def _audit_row(module: Any, packet: dict[str, Any]) -> dict[str, Any]:
    output = module.audit_packet(packet)
    if isinstance(output, dict) and output.get("packet_id") and output.get("output"):
        return output
    return {"packet_id": packet["packet_id"], "output": output}


def _score_items(packet_score: Any) -> list[dict[str, Any]]:
    if hasattr(packet_score, "claim_scores"):
        return [
            {
                "claim_id": row.claim_id,
                "answered": bool(row.answered),
                "accuracy_credit": float(row.credit),
                "overclaim": bool(row.answered) and float(row.credit) != 1.0,
            }
            for row in packet_score.claim_scores
        ]
    if not hasattr(packet_score, "scores"):
        raise FrozenInputError("source scorer returned an unknown packet-score contract")
    return [
        {
            "claim_id": row.claim_id,
            "answered": row.predicted_verdict != "unknown",
            "accuracy_credit": (1.0 if bool(row.correct) else 0.0)
            if row.predicted_verdict == "unknown" else float(row.credit),
            "overclaim": row.predicted_verdict != "unknown" and float(row.credit) != 1.0,
        }
        for row in packet_score.scores
    ]


def _score_selection(unit: FrozenUnit, selection: FrontierSelection) -> dict[str, float]:
    packet = frontier_packet(unit.full_packet, selection.view)
    unit.scorer_module.assert_public_packet(packet)
    context = copy.deepcopy(unit.scorer_context)
    context["packet_id"] = packet["packet_id"]
    context["policy"] = FRONTIER_PACKET_POLICY
    context["public_policy"] = FRONTIER_PACKET_POLICY
    context["public_order"] = "none"
    context["public_view"] = copy.deepcopy(selection.view)
    score = unit.scorer_module.score_packet(
        _audit_row(unit.scorer_module, packet), context
    )
    if hasattr(score, "valid") and not bool(score.valid):
        raise FrozenInputError(
            f"scorer rejected frontier packet {unit.source}/{unit.unit_id}: {score.errors}"
        )
    items = _score_items(score)
    expected_claim_ids = {
        row["claim_id"] for row in _claim_contract(unit.full_packet)
    }
    actual_claim_ids = {str(row["claim_id"]) for row in items}
    if actual_claim_ids != expected_claim_ids or len(items) != len(expected_claim_ids):
        raise FrozenInputError(
            f"scorer claim set changed for {unit.source}/{unit.unit_id}"
        )
    summary = summarize_claim_items(items, utility_alpha=UTILITY_ALPHA)
    output: dict[str, float] = {}
    for metric in PRIVATE_METRICS:
        value = summary.get(metric)
        if value is None:
            raise FrozenInputError(
                f"private aggregate {metric} is undefined for {unit.source}/{unit.unit_id}"
            )
        output[metric] = float(value)
    return output


def _cluster_row(
    unit: FrozenUnit,
    fraction: float,
    selection: FrontierSelection,
    private_metrics: Mapping[str, float],
) -> dict[str, Any]:
    n_claims = len(_claim_contract(unit.full_packet))
    whole = selection.whole_packet_accounting["total_transmitted_packet"]
    components = whole["component_bytes"]
    return {
        "source": unit.source,
        "unit_id": unit.unit_id,
        "cluster_id": unit.cluster_id,
        "budget_fraction": fraction,
        "budget_label": budget_label(fraction),
        "method": selection.method,
        "seed": selection.seed,
        "public_reference_answerable_rate": len(
            selection.reference_answerable_claim_ids
        )
        / n_claims,
        **private_metrics,
        "canonical_view_bytes": selection.disclosure["canonical_view_bytes"],
        "disclosed_evidence_leaf_count": selection.disclosure[
            "disclosed_evidence_leaf_count"
        ],
        "disclosed_evidence_leaf_bytes": selection.disclosure[
            "disclosed_evidence_leaf_bytes"
        ],
        "canonical_packet_bytes": whole["canonical_packet_bytes"],
        "packet_component_public_view_bytes": components[PUBLIC_VIEW],
        "packet_component_query_prior_bytes": components[AUDIT_CLAIMS_QUERY_PRIOR],
        "packet_component_task_context_bytes": components[TASK_CONTEXT],
        "packet_component_protocol_residual_bytes": components[PROTOCOL_RESIDUAL],
    }


def _public_accounting_row(
    unit: FrozenUnit, fraction: float, selection: FrontierSelection
) -> dict[str, Any]:
    record = selection.public_record()
    record.update(
        {
            "source": unit.source,
            "unit_id": unit.unit_id,
            "cluster_id": unit.cluster_id,
            "source_packet_id": unit.full_packet["packet_id"],
            "budget_fraction": fraction,
            "budget_label": budget_label(fraction),
            "claim_count": len(_claim_contract(unit.full_packet)),
            "cost_match_reference_method": QUERY_AWARE,
        }
    )
    return record


def _metric_interval(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    macro = equal_source_cluster_macro(rows, value_key=metric)
    interval = stratified_clustered_mean_interval(
        rows,
        source_key="source",
        cluster_key="cluster_id",
        value_key=metric,
        n_resamples=BOOTSTRAP_RESAMPLES,
        confidence=BOOTSTRAP_CONFIDENCE,
        seed=BOOTSTRAP_SEED,
    ).to_dict()
    if abs(float(interval["estimate"]) - float(macro["estimate"])) > 1e-12:
        raise FrontierContractError(f"cluster aggregate drift for {metric}")
    interval["by_source"] = macro["by_source"]
    return interval


def _totals_by_seed(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        seed_label = "deterministic" if row["seed"] is None else str(row["seed"])
        grouped.setdefault(seed_label, []).append(row)
    by_seed: dict[str, dict[str, float]] = {}
    for seed, seed_rows in sorted(grouped.items()):
        if len(seed_rows) != 30:
            raise FrontierContractError(
                f"frontier seed {seed} has {len(seed_rows)} rows instead of 30"
            )
        by_seed[seed] = {
            metric: float(sum(float(row[metric]) for row in seed_rows))
            for metric in EXPOSURE_METRICS
        }
    means = {
        metric: sum(seed_totals[metric] for seed_totals in by_seed.values())
        / len(by_seed)
        for metric in EXPOSURE_METRICS
    }
    return {
        "interpretation": (
            "observed sum across the exact 30 units; SeededRandom reports each locked "
            "seed and their arithmetic mean"
        ),
        "by_seed": by_seed,
        "mean_across_locked_seeds": means,
    }


def _cost_match_summary(
    rows: list[dict[str, Any]], query_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    query_by_cluster = {row["cluster_id"]: row for row in query_rows}
    if len(query_by_cluster) != 30:
        raise FrontierContractError("QueryAware cost reference does not have 30 clusters")
    dimensions = (
        "canonical_view_bytes",
        "disclosed_evidence_leaf_count",
        "canonical_packet_bytes",
    )
    output: dict[str, Any] = {}
    for dimension in dimensions:
        slacks: list[float] = []
        exact = 0
        for row in rows:
            query = query_by_cluster.get(row["cluster_id"])
            if query is None:
                raise FrontierContractError("cost-matched row has no QueryAware cluster")
            slack = float(query[dimension]) - float(row[dimension])
            if slack < 0:
                raise FrontierContractError(
                    f"{row['method']} exceeds QueryAware {dimension} in {row['cluster_id']}"
                )
            slacks.append(slack)
            exact += slack == 0
        output[dimension] = {
            "comparisons": len(slacks),
            "all_at_or_below_query_aware": True,
            "exact_matches": exact,
            "mean_query_aware_minus_method": sum(slacks) / len(slacks),
            "max_query_aware_minus_method": max(slacks),
        }
    return output


def _aggregate_cell(
    rows: list[dict[str, Any]], query_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    method = str(rows[0]["method"])
    seeds = sorted({row["seed"] for row in rows if row["seed"] is not None})
    return {
        "method": method,
        "locked_random_seeds": seeds,
        "selection_rows": len(rows),
        "selection_replicates_per_cluster": len(seeds)
        if method == SEEDED_RANDOM
        else 1,
        "performance": {
            metric: _metric_interval(rows, metric) for metric in PERFORMANCE_METRICS
        },
        "exposure_equal_source_cluster_macro": {
            metric: equal_source_cluster_macro(rows, value_key=metric)
            for metric in EXPOSURE_METRICS
        },
        "observed_exposure_totals": _totals_by_seed(rows),
        "cost_match_validation": _cost_match_summary(rows, query_rows),
    }


def _paired_differences(
    rows: list[dict[str, Any]], fractions: Sequence[float]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for fraction in fractions:
        budget_rows = [row for row in rows if row["budget_fraction"] == fraction]
        for baseline in (QUERY_AGNOSTIC, SEEDED_RANDOM):
            comparison_rows = [
                row
                for row in budget_rows
                if row["method"] in {QUERY_AWARE, baseline}
            ]
            metrics = {}
            for metric in PERFORMANCE_METRICS:
                metrics[metric] = stratified_paired_cluster_difference_interval(
                    comparison_rows,
                    source_key="source",
                    cluster_key="cluster_id",
                    method_key="method",
                    value_key=metric,
                    target_method=QUERY_AWARE,
                    reference_method=baseline,
                    n_resamples=BOOTSTRAP_RESAMPLES,
                    confidence=BOOTSTRAP_CONFIDENCE,
                    seed=BOOTSTRAP_SEED,
                ).to_dict()
            output.append(
                {
                    "budget_fraction": fraction,
                    "budget_label": budget_label(fraction),
                    "target_method": QUERY_AWARE,
                    "reference_method": baseline,
                    "direction": "QueryAwareAEP minus reference",
                    "metrics": metrics,
                }
            )
    return output


def _build_frontier(
    frozen: FrozenInputs,
    *,
    fractions: Sequence[float],
    random_seeds: Sequence[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    normalized_fractions = tuple(float(value) for value in fractions)
    cluster_rows: list[dict[str, Any]] = []
    public_rows: list[dict[str, Any]] = []
    frozen_aep_matches = 0

    for unit in frozen.units:
        for fraction in normalized_fractions:
            selections = matched_selector_frontier_point(
                unit.full_packet,
                unit.metadata_packet,
                budget_fraction=fraction,
                unit_key=f"{unit.source}/{unit.unit_id}",
                random_seeds=random_seeds,
            )
            query = selections[0]
            if query.method != QUERY_AWARE:
                raise FrontierContractError("selector order no longer begins with QueryAwareAEP")
            if fraction == 1.0:
                if canonical_json(query.view) != canonical_json(unit.frozen_aep_view):
                    raise FrozenInputError(
                        f"full-cap QueryAware view no longer reproduces frozen AEP: "
                        f"{unit.source}/{unit.unit_id}"
                    )
                frozen_aep_matches += 1
            for selection in selections:
                private_metrics = _score_selection(unit, selection)
                cluster_rows.append(
                    _cluster_row(unit, fraction, selection, private_metrics)
                )
                public_rows.append(_public_accounting_row(unit, fraction, selection))

    expected_rows = len(frozen.units) * len(normalized_fractions) * (
        2 + len(random_seeds)
    )
    if len(cluster_rows) != expected_rows or len(public_rows) != expected_rows:
        raise FrontierContractError("frontier row count does not match its locked design")
    if 1.0 in normalized_fractions and frozen_aep_matches != 30:
        raise FrozenInputError("full-cap QueryAware reproduction did not match all 30 units")

    curve: list[dict[str, Any]] = []
    for fraction in normalized_fractions:
        budget_rows = [row for row in cluster_rows if row["budget_fraction"] == fraction]
        query_rows = [row for row in budget_rows if row["method"] == QUERY_AWARE]
        if len(query_rows) != 30:
            raise FrontierContractError("each budget must contain 30 QueryAware rows")
        cells = []
        for method in METHOD_ORDER:
            method_rows = [row for row in budget_rows if row["method"] == method]
            expected = 30 * len(random_seeds) if method == SEEDED_RANDOM else 30
            if len(method_rows) != expected:
                raise FrontierContractError(
                    f"{budget_label(fraction)}/{method} has {len(method_rows)} rows, expected {expected}"
                )
            cells.append(_aggregate_cell(method_rows, query_rows))
        curve.append(
            {
                "budget_fraction": fraction,
                "budget_label": budget_label(fraction),
                "budget_semantics": (
                    "per unit, skeleton plus this fraction of each independent "
                    "MetadataOnly-minus-skeleton byte and leaf capacity"
                ),
                "methods": cells,
            }
        )

    frontier = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "run_date": RUN_DATE,
        "input_lock": copy.deepcopy(frozen.input_lock),
        "design": {
            "budget_fractions": list(normalized_fractions),
            "random_seeds": list(random_seeds),
            "query_aware_target_cap": (
                "per-unit interpolation from sparse skeleton to frozen MetadataOnly"
            ),
            "control_cost_match": (
                "each control is constrained by QueryAwareAEP's realized per-unit canonical "
                "view bytes and disclosed evidence leaves at that budget; matching is "
                "no-more-than because evidence atoms are discrete"
            ),
            "query_agnostic_atom": "one top-level non-structural node field or one edge",
            "query_agnostic_order": (
                "complete top-level rosters in a fixed generic audit order "
                "(tool identity, error/status, edges, arguments, outputs, messages, "
                "then remaining fields), followed by cheap individual atoms to fill "
                "residual capacity"
            ),
            "random_order": "SHA-256-derived local PRNG stream over the same atom set",
            "whole_packet_accounting": accounting_contract(),
            "external_model_called_by_this_script": False,
        },
        "aggregation": {
            "estimand": (
                "average repeats within cluster, whole clusters within source, then equal weight across sources"
            ),
            "clusters_by_source": EXPECTED_SOURCE_COUNTS,
            "bootstrap": {
                "method": "percentile bootstrap of whole clusters within source",
                "seed": BOOTSTRAP_SEED,
                "n_resamples": BOOTSTRAP_RESAMPLES,
                "confidence": BOOTSTRAP_CONFIDENCE,
            },
            "random_seed_repeats": (
                "locked deterministic sensitivity repeats averaged within cluster; not independent n"
            ),
        },
        "evaluation_boundary": {
            "label": "NON-DEPLOYABLE SCORER-PRIVATE DETERMINISTIC RULE-ORACLE EVALUATION",
            "deployable_method": False,
            "used_for_selection": False,
            "selectors_received_private_context": False,
            "selectors_received_expected_verdicts": False,
            "private_contexts_loaded_by_runner_only_for_validation_and_scoring": True,
            "private_context_paths_serialized": False,
            "private_values_serialized": False,
            "serialized_private_material": "SHA-256 commitment and aggregate metrics only",
            "public_reference_metric": (
                "claim plans are compiled from the complete public FullTrace and checked "
                "against selected evidence; it is separate from private correctness scoring"
            ),
        },
        "frozen_aep_reproduction": {
            "budget_label": "metadata_cap",
            "expected_matches": 30,
            "exact_selected_view_matches": frozen_aep_matches,
            "pass": frozen_aep_matches == 30,
        },
        "curve": curve,
        "paired_differences": _paired_differences(
            cluster_rows, normalized_fractions
        ),
    }
    public_accounting = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "run_date": RUN_DATE,
        "privacy_boundary": {
            "public_derived_only": True,
            "contains_scorer_private_values": False,
            "contains_selected_public_views": False,
            "selected_views_represented_by_sha256": True,
        },
        "cost_match_semantics": frontier["design"]["control_cost_match"],
        "rows": public_rows,
    }
    return frontier, public_accounting


def _fmt_interval(value: Mapping[str, Any]) -> str:
    return (
        f"{float(value['estimate']):.3f} "
        f"[{float(value['lower']):.3f}, {float(value['upper']):.3f}]"
    )


def _fmt_total(value: float) -> str:
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.1f}"


def markdown_report(frontier: Mapping[str, Any]) -> str:
    lines = [
        "# Scenario-First AEP Matched-Selector Frontier",
        "",
        f"Date: {RUN_DATE}",
        "",
        "Status: complete offline extension over the exact frozen n30 public units.",
        "",
        "Each budget starts at the unavoidable sparse graph skeleton and adds 0%, 25%, 50%, "
        "75%, or 100% of the unit's MetadataOnly-minus-skeleton capacity independently for "
        "canonical view bytes and disclosed evidence leaves. Controls are then capped by the "
        "realized QueryAware cost on that same unit.",
        "",
        "| Budget | Selector | Public reference answerable | Private-oracle supported | "
        "Private-oracle utility | View bytes (30-unit sum) | Leaves (30-unit sum) | "
        "Whole packet bytes (30-unit sum) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for budget in frontier["curve"]:
        for cell in budget["methods"]:
            perf = cell["performance"]
            totals = cell["observed_exposure_totals"]["mean_across_locked_seeds"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(budget["budget_label"]),
                        str(cell["method"]),
                        _fmt_interval(perf["public_reference_answerable_rate"]),
                        _fmt_interval(perf["supported_answer_rate"]),
                        _fmt_interval(perf["selective_utility"]),
                        _fmt_total(float(totals["canonical_view_bytes"])),
                        _fmt_total(float(totals["disclosed_evidence_leaf_count"])),
                        _fmt_total(float(totals["canonical_packet_bytes"])),
                    ]
                )
                + " |"
            )

    full_deltas = [
        row
        for row in frontier["paired_differences"]
        if row["budget_fraction"] == 1.0
    ]
    lines.extend(
        [
            "",
            "## Full-Cap Paired Differences",
            "",
            "QueryAwareAEP minus the cost-matched reference; intervals resample whole clusters "
            "within source and give the three sources equal weight.",
            "",
            "| Reference | Public answerable delta | Supported delta | Utility delta | Overclaim delta |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in full_deltas:
        metrics = row["metrics"]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["reference_method"]),
                    _fmt_interval(metrics["public_reference_answerable_rate"]),
                    _fmt_interval(metrics["supported_answer_rate"]),
                    _fmt_interval(metrics["selective_utility"]),
                    _fmt_interval(metrics["overclaim_rate_all"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Interpretation Lock",
            "",
            "- `QueryAwareAEP` is the existing hand-written, same-source bounded reference, not a learned planner.",
            f"- `{QUERY_AGNOSTIC}` and `SeededRandom` never receive claims or private contexts.",
            (
                "- The controls use coarser atoms than QueryAwareAEP and may leave "
                "byte or leaf capacity unused; this frontier does not isolate "
                "conditioning from granularity or realized spend."
            ),
            "- Random seeds are deterministic sensitivity repeats and are averaged within cluster; they are not extra n.",
            "- The scorer-private rule-oracle evaluation is non-deployable, is never used for selection, and publishes no private row or witness.",
            "- Whole-packet bytes include the query prior, task context, instructions/schema, and protocol residual; batch and provider envelopes remain excluded.",
            "- At the 100% budget, all 30 QueryAware views reproduce the frozen MetadataOnly-cap AEP handoff exactly.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_complete_artifacts(
    output_dir: Path,
    frontier: dict[str, Any],
    public_accounting: dict[str, Any],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    frontier_path = output_dir / "frontier.json"
    accounting_path = output_dir / "public_accounting.json"
    report_path = output_dir / "report.md"
    frontier_path.write_text(json_text(frontier))
    accounting_path.write_text(json_text(public_accounting))
    report_path.write_text(markdown_report(frontier))
    blocker_path = output_dir / "blocker_report.json"
    if blocker_path.exists():
        blocker_path.unlink()

    files = []
    for path in (frontier_path, accounting_path, report_path):
        files.append(
            {
                "path": path.name,
                "bytes": path.stat().st_size,
                "sha256": _sha256_path(path),
            }
        )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "run_date": RUN_DATE,
        "files": files,
        "input_lock": copy.deepcopy(frontier["input_lock"]),
        "counts": {
            "units": 30,
            "clusters": 30,
            "claims": 125,
            "budget_points": len(frontier["curve"]),
            "selectors": len(METHOD_ORDER),
            "public_accounting_rows": len(public_accounting["rows"]),
        },
        "external_model_called_by_this_script": False,
        "result_files_authorized": [row["path"] for row in files],
    }
    (output_dir / "manifest.json").write_text(json_text(manifest))
    return manifest


def write_blocker(output_dir: Path | str, error: Exception) -> dict[str, Any]:
    """Record an input/contract failure without emitting a synthetic frontier."""
    output_dir = _repo_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stale = [
        name
        for name in ("frontier.json", "public_accounting.json", "report.md")
        if (output_dir / name).exists()
    ]
    blocker = {
        "schema_version": SCHEMA_VERSION,
        "status": "blocked",
        "run_date": RUN_DATE,
        "code": type(error).__name__,
        "detail": str(error),
        "results_fabricated": False,
        "result_files_written_by_failed_run": [],
        "stale_result_files_present": stale,
        "stale_result_files_authorized": False,
    }
    blocker_path = output_dir / "blocker_report.json"
    blocker_path.write_text(json_text(blocker))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "blocked",
        "run_date": RUN_DATE,
        "blocker": {
            "path": blocker_path.name,
            "sha256": _sha256_path(blocker_path),
        },
        "result_files_authorized": [],
        "external_model_called_by_this_script": False,
    }
    (output_dir / "manifest.json").write_text(json_text(manifest))
    return manifest


def run(
    *,
    sample_root: Path | str = DEFAULT_SAMPLE_ROOT,
    aep_root: Path | str = DEFAULT_AEP_ROOT,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    fractions: Sequence[float] = DEFAULT_BUDGET_FRACTIONS,
    random_seeds: Sequence[int] = DEFAULT_RANDOM_SEEDS,
) -> dict[str, Any]:
    frozen = validate_frozen_inputs(sample_root=sample_root, aep_root=aep_root)
    frontier, public_accounting = _build_frontier(
        frozen,
        fractions=fractions,
        random_seeds=random_seeds,
    )
    manifest = _write_complete_artifacts(
        _repo_path(output_dir), frontier, public_accounting
    )
    return {"manifest": manifest, "frontier": frontier}


def run_or_record_blocker(**kwargs: Any) -> dict[str, Any]:
    output_dir = kwargs.get("output_dir", DEFAULT_OUTPUT_DIR)
    try:
        return run(**kwargs)
    except Exception as exc:
        manifest = write_blocker(output_dir, exc)
        return {"manifest": manifest, "error": str(exc)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=DEFAULT_SAMPLE_ROOT)
    parser.add_argument("--aep-root", type=Path, default=DEFAULT_AEP_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--json", action="store_true", help="print the aggregate frontier")
    args = parser.parse_args(argv)
    result = run_or_record_blocker(
        sample_root=args.sample_root,
        aep_root=args.aep_root,
        output_dir=args.output_dir,
    )
    manifest = result["manifest"]
    if args.json:
        print(json_text(result.get("frontier", manifest)), end="")
    elif manifest["status"] == "complete":
        print(
            "complete: 30 clusters, 125 claims, 5 budgets, "
            f"{manifest['counts']['public_accounting_rows']} public selector rows"
        )
    else:
        print(f"blocked: {result.get('error', 'see blocker_report.json')}", file=sys.stderr)
    return 0 if manifest["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
