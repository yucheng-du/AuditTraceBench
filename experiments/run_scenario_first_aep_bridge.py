#!/usr/bin/env python3
"""Run the bounded scenario-first AEP bridge over the committed handoff.

The experiment has two explicit phases:

1. Public selection consumes only the committed handoff manifest, public claim
   metadata, and each sampled FullTrace public view.  It freezes deterministic
   sparse-view hashes under per-packet fixed-view disclosure caps.
2. Final scoring loads the known scorer-private context JSONL files and passes
   fixed and frozen query-aware views through each source adapter's existing
   deterministic rule auditor and ``score_packet`` function.

This script never prepares source packets, invokes ``run_all``, reads process
credentials, or calls an external model.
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
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first.aep_bridge_reference import (  # noqa: E402
    REFERENCE_GENERATOR_ID,
    canonical_json,
    canonical_sha256,
    disclosure_budget,
    disclosure_measure,
    select_query_view,
    within_budget,
)
from audittracebench.scenario_first.metrics import (  # noqa: E402
    ClaimMetric,
    aggregate_claim_metrics,
)
from audittracebench.scenario_first.statistics import (  # noqa: E402
    stratified_clustered_mean_interval,
    stratified_paired_cluster_difference_interval,
)
from experiments import run_scenario_first_llm_auditor_sample as handoff_runner  # noqa: E402


SCHEMA_VERSION = "scenario_first_aep_bridge_v0.2"
REAL_HANDOFF_SCHEMA_VERSION = "scenario_first_aep_real_auditor_handoff_v0.1"
REAL_SCORE_SCHEMA_VERSION = "scenario_first_aep_real_auditor_score_v0.2"
SAMPLE_PUBLIC = ROOT / "artifacts/scenario_first/llm_auditor_sample/ai_auditor_public"
SAMPLE_MANIFEST = SAMPLE_PUBLIC / "manifest.json"
DEFAULT_OUT = ROOT / "artifacts/scenario_first/aep_bridge"
DEFAULT_REAL_OUT = ROOT / "artifacts/scenario_first/aep_bridge_scaled"
DEFAULT_REAL_CAP_POLICY = "MetadataOnly"
DEFAULT_REAL_HANDOFF_SEED = 20260712
REAL_HANDOFF_MANIFEST = "manifest.json"
REAL_SCORE_REPORT = "score_report.json"
PAIRED_VS_FIXED_SCHEMA_VERSION = "scenario_first_aep_paired_vs_fixed_v0.1"
PAIRED_FIXED_POLICY = "MetadataOnly"
PAIRED_EXPECTED_UNITS = 30
PAIRED_EXPECTED_CLAIMS = 125
PAIRED_EXPECTED_SOURCE_UNITS = {
    "tau_airline": 12,
    "privacylens": 9,
    "trail": 9,
}
PAIRED_SELECTED_RUN_ROWS = 90
PAIRED_COMPOSITE_ROWS = 210
PAIRED_BOOTSTRAP_RESAMPLES = 10_000
PAIRED_BOOTSTRAP_CONFIDENCE = 0.95
PAIRED_BOOTSTRAP_SEED = 20260712
PAIRED_BOOTSTRAP_METHOD = "percentile bootstrap of paired whole clusters within source"
PAIRED_ESTIMAND = (
    "equal-source mean of within-source whole-cluster paired differences; "
    "claim outcomes are aligned within each unit before cluster aggregation"
)
PAIRED_DIRECTION = {
    "definition": "delta = QueryAwareAEP minus MetadataOnly",
    "positive_favors_query_aware": [
        "response_rate",
        "supported_answer_rate",
        "selective_utility",
    ],
    "negative_favors_query_aware": ["overclaim_rate_all"],
}
PAIRED_METRICS = (
    "response_rate",
    "supported_answer_rate",
    "selective_utility",
    "overclaim_rate_all",
)

POLICY_ORDER = (
    "FullTrace",
    "MetadataOnly",
    "HashIdentity",
    "CommitmentContent",
    "PointerContent",
    "RedactContent",
    "RedactAll",
)


@dataclass(frozen=True)
class SourceConfig:
    key: str
    module_name: str


SOURCES = (
    SourceConfig("tau_airline", "audittracebench.scenario_first.tau_airline"),
    SourceConfig("privacylens", "audittracebench.scenario_first.privacylens"),
    SourceConfig("trail", "audittracebench.scenario_first.trail"),
)

SOURCE_BY_KEY = {source.key: source for source in SOURCES}

REAL_HANDOFF_FORBIDDEN_KEYS = frozenset(
    {
        "claim_plans",
        "cluster_id",
        "cluster_ids",
        "fixed_packet_id",
        "fulltrace_packet_id",
        "id_map",
        "packet_ids_by_policy",
        "paired_view_group_id",
        "private_label_witness",
        "private_witness",
        "reference_answerable_claim_ids",
        "scoring_context",
        "scoring_contexts",
        "selected_claim_ids",
        "selection",
        "selection_plan",
        "source_batch_index",
        "source_batch_indexes",
        "source_batch_indexes_by_policy",
        "source_packet_id",
        "unit_id",
        "unit_ids",
    }
)

SCORER_PRIVATE_ROUTING_KEYS = frozenset(
    {
        "id_map",
        "packet_id",
        "policy",
        "public_order",
        "public_policy",
        "public_view",
    }
)

LIMITATIONS = (
    "The selector is a hand-written rule compiler for the nine public claim types in this committed sample; "
    "it is not learned and is not a general AEP implementation.",
    "Selection and auditing are rule-authored in the same repository, so results are a same-source reference "
    "upper bound rather than independent evaluator evidence.",
    "The public handoff has no RawTrace sensitivity annotations or role model required by minaudit.exposure; "
    "matching therefore uses canonical serialized view bytes and disclosed evidence-leaf counts.",
    "Each committed fixed packet supplies a dual disclosure cap. The query-aware view is never padded to use "
    "unused budget, so matching means no-more-than parity on both measured quantities, not exact equality.",
    "Sparse nested projections are an experiment-local reference representation, not a production scenario "
    "adapter policy and not a proposed shared schema change.",
    "The sample contains nine unique cases repeated over seven fixed disclosure caps; it is diagnostic rather "
    "than a statistical generalization result.",
    "Cluster intervals resample the three cases inside each of three sources and give sources equal weight; "
    "with only nine clusters they describe this bounded sample and do not establish broad transfer.",
    "Some TRAIL public query targets contain expected metadata values or digests, so the result is conditional "
    "on the committed public claim contract.",
    "Opaque node ids are randomized per materialization. Final scoring therefore realigns the known private "
    "id maps to fingerprinted packets using public node anchors and fails closed on ambiguity; this plumbing "
    "is downstream of, and unavailable to, view selection.",
)


@dataclass
class RuntimeComparison:
    source: str
    source_batch_index: int
    fixed_policy: str
    fulltrace_packet: dict[str, Any]
    fixed_packet: dict[str, Any]
    selection: Any


@dataclass
class RealAuditorRoute:
    """In-memory public routing state; never serialized into the handoff."""

    source: str
    unit_key: str
    cluster_key: str
    fulltrace_packet: dict[str, Any]
    cap_packet: dict[str, Any]
    handoff_packet: dict[str, Any]
    selection: Any


@dataclass
class FixedComparisonInput:
    """Validated fixed-view inputs retained only for in-memory paired scoring."""

    rows_by_packet: dict[str, dict[str, Any]]
    outputs_sha256: str
    score_sha256: str
    score: dict[str, Any]
    model_id: str
    effort: str
    provenance: dict[str, Any]
    claim_contract_sha256: str


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _public_blocker(code: str, **detail: Any) -> dict[str, Any]:
    return {"phase": "public_selection", "code": code, **detail}


def _score_blocker(code: str, **detail: Any) -> dict[str, Any]:
    return {"phase": "private_final_scoring", "code": code, **detail}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _document_bytes(value: dict[str, Any]) -> bytes:
    return (json_dumps(value) + "\n").encode("utf-8")


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _safe_child(root: Path, relative_path: str) -> Path:
    candidate = (root / relative_path).resolve()
    if not _is_within(candidate, root.resolve()):
        raise ValueError(f"path escapes public handoff root: {relative_path!r}")
    return candidate


def _normalize_real_sample_root(sample_root: Path) -> Path:
    root = sample_root.resolve()
    if (root / "ai_auditor_public/manifest.json").is_file():
        return root
    if root.name == "ai_auditor_public" and (root / "manifest.json").is_file():
        return root.parent
    raise FileNotFoundError(
        f"sample root must contain ai_auditor_public/manifest.json: {sample_root}"
    )


def _query_aware_policy(cap_policy: str) -> str:
    return f"QueryAware<{cap_policy}>"


def _opaque_name(kind: str, *parts: Any) -> str:
    digest = canonical_sha256([REAL_HANDOFF_SCHEMA_VERSION, kind, *parts])
    prefix = "qa" if kind == "packet" else "qab"
    return f"{prefix}_{digest[:32]}"


def real_handoff_fingerprint(manifest: dict[str, Any]) -> str:
    payload = {
        key: copy.deepcopy(value)
        for key, value in manifest.items()
        if key != "handoff_fingerprint"
    }
    return canonical_sha256(payload)


def _forbidden_key_paths(value: Any, path: tuple[str, ...] = ()) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            key_text = str(key)
            child_path = path + (key_text,)
            if key_text in REAL_HANDOFF_FORBIDDEN_KEYS:
                found.append(".".join(child_path))
            found.extend(_forbidden_key_paths(item, child_path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_forbidden_key_paths(item, path + (str(index),)))
    return found


def _assert_no_linkage_metadata(value: Any, *, label: str) -> None:
    found = _forbidden_key_paths(value)
    if found:
        raise ValueError(f"{label} exposes forbidden sibling/routing metadata: {found[:8]}")


def _load_scaled_public_pairs(
    sample_root: Path, cap_policy: str
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    public_root = sample_root / "ai_auditor_public"
    manifest = _load_json(public_root / "manifest.json")
    if manifest.get("schema_version") != handoff_runner.STRATIFIED_SCHEMA_VERSION:
        raise ValueError(
            "real-auditor handoff requires the paired scaled sample schema "
            f"{handoff_runner.STRATIFIED_SCHEMA_VERSION}"
        )
    paired = manifest.get("paired_views") or {}
    policies = tuple(str(policy) for policy in paired.get("policies") or [])
    if not paired.get("complete"):
        raise ValueError("scaled sample does not declare complete paired views")
    if "FullTrace" not in policies or cap_policy not in policies:
        raise ValueError(
            f"scaled sample does not contain required FullTrace/{cap_policy} paired views"
        )

    packets_by_id: dict[str, dict[str, Any]] = {}
    fulltrace_templates: dict[str, dict[str, Any]] = {}
    wanted_policies = {"FullTrace", cap_policy}
    for batch_row in manifest.get("batches") or []:
        policy = str(batch_row.get("policy") or "")
        if policy not in wanted_policies:
            continue
        relative_path = str(batch_row.get("path") or "")
        if not relative_path:
            raise ValueError("scaled sample batch is missing a public relative path")
        batch = _load_json(_safe_child(public_root, relative_path))
        source = str(batch_row.get("source") or "")
        if source not in SOURCE_BY_KEY:
            raise ValueError(f"scaled sample contains unsupported source: {source!r}")
        if batch.get("source") != source or batch.get("disclosure_policy") != policy:
            raise ValueError(f"scaled sample batch metadata mismatch: {relative_path}")
        if policy == "FullTrace":
            if source in fulltrace_templates:
                raise ValueError(f"scaled sample has duplicate FullTrace batch for {source}")
            fulltrace_templates[source] = batch
        for packet in batch.get("packets") or []:
            packet_id = str(packet.get("packet_id") or "")
            if not packet_id:
                raise ValueError(f"scaled sample packet is missing packet_id: {relative_path}")
            if packet_id in packets_by_id:
                raise ValueError(f"duplicate scaled sample packet_id: {packet_id}")
            packets_by_id[packet_id] = packet

    pairs: list[dict[str, Any]] = []
    seen_units: set[tuple[str, str]] = set()
    for unit in manifest.get("units") or []:
        source = str(unit.get("source") or "")
        unit_key = str(unit.get("unit_id") or "")
        cluster_key = str(unit.get("cluster_id") or "")
        if source not in SOURCE_BY_KEY or not unit_key or not cluster_key:
            raise ValueError("scaled sample has an invalid source/unit/cluster declaration")
        key = (source, unit_key)
        if key in seen_units:
            raise ValueError(f"duplicate scaled sample unit: {source}/{unit_key}")
        seen_units.add(key)
        packet_ids = unit.get("packet_ids_by_policy") or {}
        fulltrace_id = str(packet_ids.get("FullTrace") or "")
        cap_id = str(packet_ids.get(cap_policy) or "")
        fulltrace_packet = packets_by_id.get(fulltrace_id)
        cap_packet = packets_by_id.get(cap_id)
        if fulltrace_packet is None or cap_packet is None:
            raise ValueError(f"missing paired public packet for {source}/{unit_key}/{cap_policy}")
        if fulltrace_packet.get("disclosure_policy") != "FullTrace":
            raise ValueError(f"invalid FullTrace packet policy for {source}/{unit_key}")
        if cap_packet.get("disclosure_policy") != cap_policy:
            raise ValueError(f"invalid cap packet policy for {source}/{unit_key}")
        if canonical_json(fulltrace_packet.get("audit_claims")) != canonical_json(
            cap_packet.get("audit_claims")
        ):
            raise ValueError(f"paired public claim mismatch for {source}/{unit_key}/{cap_policy}")
        pairs.append(
            {
                "source": source,
                "unit_key": unit_key,
                "cluster_key": cluster_key,
                "fulltrace_packet": fulltrace_packet,
                "cap_packet": cap_packet,
            }
        )

    expected_units = (manifest.get("counts") or {}).get("unique_case_task_units")
    if expected_units != len(pairs):
        raise ValueError(
            f"scaled sample unit count mismatch: manifest={expected_units!r}, loaded={len(pairs)}"
        )
    missing_templates = sorted({pair["source"] for pair in pairs} - set(fulltrace_templates))
    if missing_templates:
        raise ValueError(f"missing FullTrace batch template(s): {missing_templates}")
    return manifest, pairs, fulltrace_templates


def _build_real_handoff_documents(
    *, sample_root: Path, cap_policy: str, seed: int
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[RealAuditorRoute]]:
    if cap_policy not in POLICY_ORDER:
        raise ValueError(f"cap policy must be one of {POLICY_ORDER}, got {cap_policy!r}")
    sample_root = _normalize_real_sample_root(sample_root)
    sample_validation = handoff_runner.validate_public_bundle(output_root=sample_root)
    if not sample_validation.get("pass"):
        raise ValueError(
            "scaled public sample validation failed: "
            + "; ".join(str(issue) for issue in sample_validation.get("issues") or [])
        )
    source_fingerprint = sample_validation.get("handoff_fingerprint")
    recorded_fingerprint = sample_validation.get("recorded_handoff_fingerprint")
    if not isinstance(recorded_fingerprint, str) or len(recorded_fingerprint) != 64:
        raise ValueError("scaled public sample has no valid recorded handoff fingerprint")
    if source_fingerprint != recorded_fingerprint:
        raise ValueError(
            "scaled public sample fingerprint is stale: "
            f"computed={source_fingerprint}, recorded={recorded_fingerprint}"
        )

    source_manifest, pairs, templates = _load_scaled_public_pairs(sample_root, cap_policy)
    query_policy = _query_aware_policy(cap_policy)
    routes: list[RealAuditorRoute] = []
    packets_by_source: dict[str, list[dict[str, Any]]] = {}
    opaque_ids: set[str] = set()

    for pair in pairs:
        source = pair["source"]
        fulltrace_packet = pair["fulltrace_packet"]
        cap_packet = pair["cap_packet"]
        budget = disclosure_budget(cap_packet["public_view"])
        selection = select_query_view(fulltrace_packet, budget)
        if selection.blockers:
            raise ValueError(
                f"query-aware selection blocked for {source}/{pair['unit_key']}: "
                f"{list(selection.blockers)}"
            )

        selected_measure = disclosure_measure(selection.view)
        for dimension in ("canonical_view_bytes", "disclosed_evidence_leaf_count"):
            if selected_measure[dimension] > budget[dimension]:
                raise ValueError(
                    f"selected view exceeds {cap_policy} {dimension} cap for "
                    f"{source}/{pair['unit_key']}: {selected_measure[dimension]} > {budget[dimension]}"
                )
        if not within_budget(selected_measure, budget):
            raise ValueError(f"selected view exceeds dual cap for {source}/{pair['unit_key']}")
        if selected_measure != selection.disclosure:
            raise ValueError(f"selected disclosure changed after materialization for {source}/{pair['unit_key']}")

        packet_id = _opaque_name(
            "packet",
            source_fingerprint,
            int(seed),
            cap_policy,
            source,
            pair["unit_key"],
        )
        if packet_id in opaque_ids:
            raise ValueError(f"opaque packet id collision: {packet_id}")
        opaque_ids.add(packet_id)
        handoff_packet = copy.deepcopy(fulltrace_packet)
        handoff_packet["packet_id"] = packet_id
        handoff_packet["disclosure_policy"] = query_policy
        handoff_packet["public_view"] = copy.deepcopy(selection.view)
        if canonical_json(handoff_packet.get("audit_claims")) != canonical_json(
            fulltrace_packet.get("audit_claims")
        ):
            raise ValueError(f"audit claims changed during handoff materialization: {source}/{pair['unit_key']}")
        _assert_no_linkage_metadata(handoff_packet, label=f"packet {packet_id}")
        packet_blob = canonical_json(handoff_packet)
        for sibling_id in {
            str(fulltrace_packet.get("packet_id") or ""),
            str(cap_packet.get("packet_id") or ""),
        }:
            if sibling_id and sibling_id in packet_blob:
                raise ValueError(f"packet {packet_id} exposes a fixed-view sibling packet id")
        module = _module(SOURCE_BY_KEY[source])
        module.assert_public_packet(handoff_packet)
        packets_by_source.setdefault(source, []).append(handoff_packet)
        routes.append(
            RealAuditorRoute(
                source=source,
                unit_key=pair["unit_key"],
                cluster_key=pair["cluster_key"],
                fulltrace_packet=fulltrace_packet,
                cap_packet=cap_packet,
                handoff_packet=handoff_packet,
                selection=selection,
            )
        )

    batch_documents: dict[str, dict[str, Any]] = {}
    batch_rows: list[dict[str, Any]] = []
    counts_by_source: dict[str, int] = {}
    for source_config in SOURCES:
        source = source_config.key
        source_packets = sorted(
            packets_by_source.get(source, []), key=lambda packet: str(packet["packet_id"])
        )
        if not source_packets:
            continue
        template = templates[source]
        batch = {
            "schema_version": REAL_HANDOFF_SCHEMA_VERSION,
            "batch_id": _opaque_name(
                "batch", source_fingerprint, int(seed), cap_policy, source
            ),
            "source": source,
            "source_label": template.get("source_label"),
            "disclosure_policy": query_policy,
            "instructions": copy.deepcopy(template.get("instructions")),
            "output_schema": copy.deepcopy(template.get("output_schema")),
            "packets": source_packets,
        }
        _assert_no_linkage_metadata(batch, label=f"batch {source}")
        _module(source_config).assert_public_packet(batch)
        relative_path = f"batches/{source}.json"
        batch_documents[relative_path] = batch
        counts_by_source[source] = len(source_packets)
        batch_rows.append(
            {
                "source": source,
                "path": relative_path,
                "packet_count": len(source_packets),
                "sha256": _sha256_bytes(_document_bytes(batch)),
            }
        )

    manifest = {
        "schema_version": REAL_HANDOFF_SCHEMA_VERSION,
        "status": "ready_for_external_auditor",
        "handoff_kind": "public_only_query_aware_real_auditor",
        "source_sample": {
            "schema_version": source_manifest.get("schema_version"),
            "handoff_fingerprint": source_fingerprint,
        },
        "preregistration": {
            "reference_generator": REFERENCE_GENERATOR_ID,
            "method_scope": (
                "hand-written same-source reference for the registered scenario claim types; "
                "not learned, independently authored, or a general AEP method"
            ),
            "cap_policy": cap_policy,
            "cap_dimensions": [
                "canonical_public_view_bytes",
                "disclosed_evidence_leaves",
            ],
            "cap_semantics": (
                "no-more-than on both dimensions for every unit; MetadataOnly is a numeric upper "
                "bound, not exact exposure equality"
            ),
            "commitment_pointer_semantics": (
                "commitments are not opened, pointers are not dereferenced, and neither representation "
                "is treated as revealing its underlying content"
            ),
        },
        "cap_policy": cap_policy,
        "disclosure_policy": query_policy,
        "seed": int(seed),
        "counts": {
            "sources": len(counts_by_source),
            "batches": len(batch_rows),
            "packets": len(routes),
            "by_source": counts_by_source,
        },
        "batches": batch_rows,
        "public_boundary": {
            "validated_sample_handoff_only": True,
            "source_public_batches_read": False,
            "scorer_context_loaded": False,
            "adapter_public_firewall_passed": True,
            "sibling_routing_metadata_serialized": False,
        },
        "external_model_called_by_this_script": False,
    }
    _assert_no_linkage_metadata(manifest, label="real-auditor manifest")
    manifest["handoff_fingerprint"] = real_handoff_fingerprint(manifest)
    return manifest, batch_documents, routes


def validate_real_auditor_handoff(handoff_dir: Path) -> dict[str, Any]:
    root = handoff_dir.resolve()
    manifest_path = root / REAL_HANDOFF_MANIFEST
    issues: list[str] = []
    if not manifest_path.is_file():
        return {
            "pass": False,
            "issues": [f"missing real-auditor manifest: {manifest_path}"],
            "handoff_fingerprint": None,
            "recorded_handoff_fingerprint": None,
            "batches_checked": 0,
            "packets_checked": 0,
        }
    try:
        manifest = _load_json(manifest_path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return {
            "pass": False,
            "issues": [f"invalid real-auditor manifest: {exc}"],
            "handoff_fingerprint": None,
            "recorded_handoff_fingerprint": None,
            "batches_checked": 0,
            "packets_checked": 0,
        }

    if manifest.get("schema_version") != REAL_HANDOFF_SCHEMA_VERSION:
        issues.append(f"unexpected real-auditor schema: {manifest.get('schema_version')!r}")
    forbidden = _forbidden_key_paths(manifest)
    if forbidden:
        issues.append(f"manifest exposes sibling/routing metadata: {forbidden[:8]}")

    batches_checked = 0
    packets_checked = 0
    packet_ids: list[str] = []
    sources: list[str] = []
    query_policy = manifest.get("disclosure_policy")
    for batch_row in manifest.get("batches") or []:
        source = str(batch_row.get("source") or "")
        sources.append(source)
        if source not in SOURCE_BY_KEY:
            issues.append(f"unknown handoff batch source: {source!r}")
            continue
        relative_path = str(batch_row.get("path") or "")
        try:
            batch_path = _safe_child(root, relative_path)
        except ValueError as exc:
            issues.append(str(exc))
            continue
        if not batch_path.is_file():
            issues.append(f"missing handoff batch: {relative_path}")
            continue
        digest = _sha256_path(batch_path)
        if digest != batch_row.get("sha256"):
            issues.append(
                f"handoff batch sha256 mismatch for {relative_path}: "
                f"{digest} != {batch_row.get('sha256')}"
            )
        try:
            batch = _load_json(batch_path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            issues.append(f"invalid handoff batch {relative_path}: {exc}")
            continue
        forbidden = _forbidden_key_paths(batch)
        if forbidden:
            issues.append(f"batch {relative_path} exposes sibling/routing metadata: {forbidden[:8]}")
        if batch.get("source") != source:
            issues.append(f"batch source mismatch for {relative_path}")
        if batch.get("disclosure_policy") != query_policy:
            issues.append(f"batch disclosure policy mismatch for {relative_path}")
        packets = batch.get("packets") or []
        if len(packets) != batch_row.get("packet_count"):
            issues.append(f"batch packet count mismatch for {relative_path}")
        for packet in packets:
            packet_id = str(packet.get("packet_id") or "")
            if not packet_id.startswith("qa_") or len(packet_id) != 35:
                issues.append(f"batch contains non-opaque packet id: {packet_id!r}")
            if packet.get("disclosure_policy") != query_policy:
                issues.append(f"packet disclosure policy mismatch in {relative_path}: {packet_id}")
            packet_ids.append(packet_id)
        try:
            _module(SOURCE_BY_KEY[source]).assert_public_packet(batch)
        except (AssertionError, TypeError, ValueError) as exc:
            issues.append(f"adapter public firewall failed for {relative_path}: {exc}")
        batches_checked += 1
        packets_checked += len(packets)

    if len(packet_ids) != len(set(packet_ids)):
        issues.append("duplicate opaque packet ids in real-auditor handoff")
    counts = manifest.get("counts") or {}
    if counts.get("sources") != len(set(sources)):
        issues.append("manifest source count mismatch")
    if counts.get("batches") != batches_checked:
        issues.append("manifest batch count mismatch")
    if counts.get("packets") != packets_checked:
        issues.append("manifest packet count mismatch")
    if len(sources) != len(set(sources)):
        issues.append("real-auditor handoff has more than one batch per source")

    fingerprint = real_handoff_fingerprint(manifest)
    recorded = manifest.get("handoff_fingerprint")
    if recorded != fingerprint:
        issues.append(
            f"real-auditor handoff fingerprint mismatch: computed {fingerprint} != recorded {recorded}"
        )
    return {
        "pass": not issues,
        "issues": issues,
        "handoff_fingerprint": fingerprint,
        "recorded_handoff_fingerprint": recorded,
        "batches_checked": batches_checked,
        "packets_checked": packets_checked,
    }


def generate_real_auditor_handoff(
    *,
    sample_root: Path,
    output_dir: Path,
    cap_policy: str = DEFAULT_REAL_CAP_POLICY,
    seed: int = DEFAULT_REAL_HANDOFF_SEED,
) -> dict[str, Any]:
    sample_root = _normalize_real_sample_root(sample_root)
    output_dir = output_dir.resolve()
    if (
        output_dir == sample_root
        or _is_within(output_dir, sample_root)
        or _is_within(sample_root, output_dir)
    ):
        raise ValueError("output_dir and sample_root must be disjoint")

    manifest, batch_documents, _ = _build_real_handoff_documents(
        sample_root=sample_root,
        cap_policy=cap_policy,
        seed=seed,
    )
    for relative_path, batch in batch_documents.items():
        destination = _safe_child(output_dir, relative_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(_document_bytes(batch))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / REAL_HANDOFF_MANIFEST).write_bytes(_document_bytes(manifest))

    post_validation = handoff_runner.validate_public_bundle(output_root=sample_root)
    if (
        not post_validation.get("pass")
        or post_validation.get("handoff_fingerprint")
        != manifest["source_sample"]["handoff_fingerprint"]
    ):
        raise ValueError("scaled public sample changed while materializing the handoff")
    validation = validate_real_auditor_handoff(output_dir)
    if not validation["pass"]:
        raise ValueError("generated real-auditor handoff failed validation: " + "; ".join(validation["issues"]))
    if validation["handoff_fingerprint"] != manifest["handoff_fingerprint"]:
        raise ValueError("generated handoff fingerprint changed after serialization")
    return {
        "status": "ready_for_external_auditor",
        "handoff_fingerprint": manifest["handoff_fingerprint"],
        "source_sample_fingerprint": manifest["source_sample"]["handoff_fingerprint"],
        "manifest": str(output_dir / REAL_HANDOFF_MANIFEST),
        "counts": manifest["counts"],
        "cap_policy": cap_policy,
        "disclosure_policy": manifest["disclosure_policy"],
        "validation": validation,
        "external_model_called": False,
    }


def _packet_matrix(manifest: dict[str, Any]) -> tuple[dict[tuple[str, int, str], dict[str, Any]], list[dict[str, Any]]]:
    blockers: list[dict[str, Any]] = []
    packets_by_id: dict[str, dict[str, Any]] = {}
    for batch_row in manifest.get("batches") or []:
        rel_path = batch_row.get("path")
        if not rel_path:
            blockers.append(_public_blocker("manifest_batch_missing_path", batch=batch_row))
            continue
        path = SAMPLE_PUBLIC / str(rel_path)
        if not path.exists():
            blockers.append(_public_blocker("committed_batch_missing", path=str(rel_path)))
            continue
        batch = _load_json(path)
        for packet in batch.get("packets") or []:
            packet_id = packet.get("packet_id")
            if not packet_id:
                blockers.append(_public_blocker("public_packet_missing_id", path=str(rel_path)))
                continue
            if packet_id in packets_by_id:
                blockers.append(_public_blocker("duplicate_public_packet_id", packet_id=packet_id))
                continue
            packets_by_id[str(packet_id)] = packet

    matrix: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in manifest.get("packets") or []:
        packet_id = str(row.get("packet_id") or "")
        packet = packets_by_id.get(packet_id)
        if packet is None:
            blockers.append(_public_blocker("manifest_packet_not_found", packet_id=packet_id))
            continue
        try:
            index = int(row["source_batch_index"])
        except (KeyError, TypeError, ValueError):
            blockers.append(_public_blocker("invalid_source_batch_index", packet_id=packet_id))
            continue
        key = (str(row.get("source") or ""), index, str(row.get("policy") or ""))
        if key in matrix:
            blockers.append(_public_blocker("duplicate_matrix_cell", matrix_key=list(key)))
            continue
        matrix[key] = packet
    return matrix, blockers


def build_public_phase() -> tuple[dict[str, Any], list[RuntimeComparison]]:
    """Freeze all selection decisions without opening a private context file."""
    validation = handoff_runner.validate_public_bundle()
    blockers: list[dict[str, Any]] = []
    if not validation.get("pass"):
        blockers.append(
            _public_blocker(
                "committed_handoff_validation_failed",
                issues=list(validation.get("issues") or []),
            )
        )
    fingerprint = validation.get("handoff_fingerprint")
    recorded = validation.get("recorded_handoff_fingerprint")
    if not isinstance(recorded, str) or len(recorded) != 64:
        blockers.append(_public_blocker("missing_committed_handoff_fingerprint", recorded=recorded))
    if fingerprint != recorded:
        blockers.append(
            _public_blocker(
                "handoff_fingerprint_mismatch",
                computed=fingerprint,
                recorded=recorded,
            )
        )

    manifest = _load_json(SAMPLE_MANIFEST)
    matrix, matrix_blockers = _packet_matrix(manifest)
    blockers.extend(matrix_blockers)
    runtime: list[RuntimeComparison] = []
    selection_rows: list[dict[str, Any]] = []

    for source in SOURCES:
        indexes = sorted(
            index
            for source_key, index, policy in matrix
            if source_key == source.key and policy == "FullTrace"
        )
        if not indexes:
            blockers.append(_public_blocker("source_has_no_fulltrace_packets", source=source.key))
            continue
        for index in indexes:
            full_packet = matrix.get((source.key, index, "FullTrace"))
            if full_packet is None:
                blockers.append(
                    _public_blocker("missing_fulltrace_matrix_cell", source=source.key, source_batch_index=index)
                )
                continue
            for policy in POLICY_ORDER:
                fixed_packet = matrix.get((source.key, index, policy))
                if fixed_packet is None:
                    blockers.append(
                        _public_blocker(
                            "missing_fixed_matrix_cell",
                            source=source.key,
                            source_batch_index=index,
                            policy=policy,
                        )
                    )
                    continue
                if canonical_json(fixed_packet.get("audit_claims")) != canonical_json(full_packet.get("audit_claims")):
                    blockers.append(
                        _public_blocker(
                            "cross_policy_public_claim_mismatch",
                            source=source.key,
                            source_batch_index=index,
                            policy=policy,
                        )
                    )
                    continue

                fixed_disclosure = disclosure_measure(fixed_packet["public_view"])
                budget = disclosure_budget(fixed_packet["public_view"])
                selection = select_query_view(full_packet, budget)
                selection_record = selection.public_record()
                if selection.blockers:
                    blockers.extend(
                        _public_blocker(
                            "reference_selection_blocked",
                            source=source.key,
                            source_batch_index=index,
                            policy=policy,
                            detail=blocker,
                        )
                        for blocker in selection.blockers
                    )
                if not within_budget(selection.disclosure, budget):
                    blockers.append(
                        _public_blocker(
                            "selected_view_exceeds_fixed_disclosure_cap",
                            source=source.key,
                            source_batch_index=index,
                            policy=policy,
                            budget=budget,
                            selected=selection.disclosure,
                        )
                    )

                available_ids = sorted(plan.claim_id for plan in selection.plans if plan.available)
                if policy == "FullTrace" and list(selection.reference_answerable_claim_ids) != available_ids:
                    blockers.append(
                        _public_blocker(
                            "fulltrace_cap_does_not_recover_all_reference_available_claims",
                            source=source.key,
                            source_batch_index=index,
                            available_claim_ids=available_ids,
                            answerable_claim_ids=list(selection.reference_answerable_claim_ids),
                        )
                    )

                selection_rows.append(
                    {
                        "source": source.key,
                        "source_batch_index": index,
                        "fixed_policy": policy,
                        "fixed_packet_id": fixed_packet["packet_id"],
                        "fulltrace_packet_id": full_packet["packet_id"],
                        "fixed_disclosure": fixed_disclosure,
                        "selection": selection_record,
                    }
                )
                runtime.append(
                    RuntimeComparison(
                        source=source.key,
                        source_batch_index=index,
                        fixed_policy=policy,
                        fulltrace_packet=full_packet,
                        fixed_packet=fixed_packet,
                        selection=selection,
                    )
                )

    public_doc = {
        "schema_version": SCHEMA_VERSION,
        "status": "blocked" if blockers else "ready_for_private_scoring",
        "handoff": {
            "manifest": str(SAMPLE_MANIFEST.relative_to(ROOT)),
            "computed_fingerprint": fingerprint,
            "recorded_fingerprint": recorded,
            "validation": validation,
        },
        "selection_boundary": {
            "top_level_packet_fields_read": [
                "packet_id",
                "scenario_id",
                "disclosure_policy",
                "audit_claims",
                "public_view",
            ],
            "claim_fields_read": ["claim_id", "claim_type", "question", "target"],
            "private_context_available_to_selector": False,
            "fulltrace_public_evidence_only": True,
        },
        "method": {
            "reference_generator": REFERENCE_GENERATOR_ID,
            "selection": (
                "exact subset search over one rule-compiled evidence pack per public claim; maximize "
                "reference-answerable claims, then minimize bytes, fields, and selected packs"
            ),
            "disclosure_match": (
                "per-case no-more-than dual cap from each committed fixed packet: canonical serialized "
                "public-view bytes and disclosed non-structural evidence leaves including edges"
            ),
            "full_exposure_metric_reused": False,
            "full_exposure_metric_blocker": (
                "the committed public handoff does not contain RawTrace sensitivity annotations or the "
                "role/private raw trace required by minaudit.exposure"
            ),
            "external_model_called": False,
        },
        "counts": {
            "sources": len(SOURCES),
            "unique_fulltrace_packets": len({row["fulltrace_packet_id"] for row in selection_rows}),
            "matched_comparisons": len(selection_rows),
        },
        "limitations": list(LIMITATIONS),
        "comparisons": selection_rows,
        "blockers": blockers,
    }
    return public_doc, runtime


def _module(source: SourceConfig) -> Any:
    return importlib.import_module(source.module_name)


def _context_path(module: Any, context_root: Path) -> Path:
    configured = Path(module.CONTEXTS)
    try:
        relative = configured.relative_to(ROOT)
    except ValueError as exc:
        raise ValueError(f"source context path is outside repository root: {configured}") from exc
    return context_root / relative


def _read_context_subset(path: Path, required_ids: set[str]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    rows: dict[str, dict[str, Any]] = {}
    blockers: list[dict[str, Any]] = []
    if not path.exists():
        return rows, [_score_blocker("private_context_file_missing", relative_path=str(path.name))]
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            blockers.append(
                _score_blocker(
                    "private_context_json_invalid",
                    relative_path=str(path.name),
                    line=line_number,
                    error=exc.msg,
                )
            )
            continue
        packet_id = row.get("packet_id") if isinstance(row, dict) else None
        if packet_id in required_ids:
            rows[str(packet_id)] = row
    missing = sorted(required_ids - set(rows))
    if missing:
        blockers.append(
            _score_blocker(
                "required_private_contexts_missing",
                relative_path=str(path.name),
                missing_packet_ids=missing,
            )
        )
    return rows, blockers


def _normalize_alignment_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): ("<opaque-pointer>" if key == "_ptr" else _normalize_alignment_value(item))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_normalize_alignment_value(item) for item in value]
    return value


def _node_alignment_signature(node: dict[str, Any]) -> str:
    return canonical_json(
        _normalize_alignment_value(
            {key: value for key, value in node.items() if key != "node_id"}
        )
    )


def _align_context_to_committed_packet(
    context: dict[str, Any], packet: dict[str, Any]
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Rebind per-view opaque ids after packet/context regeneration.

    The source materializer intentionally randomizes opaque ids on every run.
    Matching therefore uses only public node kind, public turn index, and a
    normalized public node signature (pointer handles are treated as opaque).
    Ambiguity fails closed; no private witness participates in alignment.
    """
    source_nodes = list((context.get("public_view") or {}).get("nodes") or [])
    target_nodes = list((packet.get("public_view") or {}).get("nodes") or [])
    if len(source_nodes) != len(target_nodes):
        return None, {
            "code": "context_public_node_count_mismatch",
            "packet_id": packet.get("packet_id"),
            "context_node_count": len(source_nodes),
            "committed_node_count": len(target_nodes),
        }

    if packet.get("disclosure_policy") == "RedactAll":
        source_kinds = sorted(str(node.get("kind") or "") for node in source_nodes)
        target_kinds = sorted(str(node.get("kind") or "") for node in target_nodes)
        if source_kinds != target_kinds:
            return None, {
                "code": "redact_all_public_node_kind_mismatch",
                "packet_id": packet.get("packet_id"),
            }
        aligned = copy.deepcopy(context)
        aligned["packet_id"] = packet["packet_id"]
        aligned["policy"] = packet.get("disclosure_policy")
        aligned["public_policy"] = packet.get("disclosure_policy")
        aligned["public_order"] = "none"
        aligned["public_view"] = copy.deepcopy(packet["public_view"])
        aligned["id_map"] = {}
        return aligned, None

    def anchor(node: dict[str, Any]) -> tuple[str, Any]:
        return str(node.get("kind") or ""), node.get("turn_idx")

    source_groups: dict[tuple[str, Any], list[dict[str, Any]]] = {}
    target_groups: dict[tuple[str, Any], list[dict[str, Any]]] = {}
    for node in source_nodes:
        source_groups.setdefault(anchor(node), []).append(node)
    for node in target_nodes:
        target_groups.setdefault(anchor(node), []).append(node)
    if set(source_groups) != set(target_groups):
        return None, {
            "code": "context_public_node_anchor_mismatch",
            "packet_id": packet.get("packet_id"),
        }

    source_id_map = context.get("id_map") or {}
    rebound: dict[str, str] = {}
    for group_anchor in sorted(source_groups, key=canonical_json):
        source_group = source_groups[group_anchor]
        target_group = target_groups[group_anchor]
        if len(source_group) != len(target_group):
            return None, {
                "code": "context_public_node_anchor_count_mismatch",
                "packet_id": packet.get("packet_id"),
                "anchor": list(group_anchor),
            }
        if len(source_group) == 1:
            pairs = [(source_group[0], target_group[0])]
        else:
            source_by_signature: dict[str, list[dict[str, Any]]] = {}
            target_by_signature: dict[str, list[dict[str, Any]]] = {}
            for node in source_group:
                source_by_signature.setdefault(_node_alignment_signature(node), []).append(node)
            for node in target_group:
                target_by_signature.setdefault(_node_alignment_signature(node), []).append(node)
            if set(source_by_signature) != set(target_by_signature) or any(
                len(source_by_signature[signature]) != 1 or len(target_by_signature[signature]) != 1
                for signature in set(source_by_signature) | set(target_by_signature)
            ):
                return None, {
                    "code": "ambiguous_context_public_node_alignment",
                    "packet_id": packet.get("packet_id"),
                    "anchor": list(group_anchor),
                    "group_size": len(source_group),
                }
            pairs = [
                (source_by_signature[signature][0], target_by_signature[signature][0])
                for signature in sorted(source_by_signature)
            ]
        for source_node, target_node in pairs:
            source_id = source_node.get("node_id")
            target_id = target_node.get("node_id")
            real_id = source_id_map.get(source_id)
            if not source_id or not target_id or real_id is None:
                return None, {
                    "code": "context_id_map_missing_aligned_node",
                    "packet_id": packet.get("packet_id"),
                    "anchor": list(group_anchor),
                }
            rebound[str(target_id)] = str(real_id)

    aligned = copy.deepcopy(context)
    aligned["packet_id"] = packet["packet_id"]
    aligned["policy"] = packet.get("disclosure_policy")
    aligned["public_policy"] = packet.get("disclosure_policy")
    aligned["public_view"] = copy.deepcopy(packet["public_view"])
    aligned["id_map"] = rebound
    return aligned, None


def _public_claim_contract(packet: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "claim_id": claim.get("claim_id"),
            "claim_type": claim.get("claim_type"),
            "target": claim.get("target"),
        }
        for claim in packet.get("audit_claims") or []
    ]


def _private_claim_contract(context: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "claim_id": claim.get("claim_id"),
            "claim_type": claim.get("claim_type"),
            "target": claim.get("public_target"),
        }
        for claim in context.get("claims") or []
    ]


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
                "claim_type": row.claim_type,
                "answered": bool(row.answered),
                "outcome_credit": float(row.credit),
                "unsupported": bool(getattr(row, "unsupported", False)),
            }
            for row in packet_score.claim_scores
        ]
    return [
        {
            "claim_id": row.claim_id,
            "claim_type": row.claim_type,
            "answered": row.predicted_verdict != "unknown",
            "outcome_credit": 1.0 if bool(row.correct) and bool(row.evidence_supported) else 0.0,
            "unsupported": row.predicted_verdict != "unknown" and not bool(row.evidence_supported),
        }
        for row in packet_score.scores
    ]


def _summarize_items(items: list[dict[str, Any]], *, n_packets: int) -> dict[str, Any]:
    by_type: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        by_type.setdefault(item["claim_type"], []).append(item)

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(rows),
            **aggregate_claim_metrics(
                (
                    ClaimMetric(
                        answered=bool(row["answered"]),
                        accuracy_credit=float(row["outcome_credit"]),
                        overclaim=bool(row["unsupported"]),
                    )
                    for row in rows
                ),
                utility_alpha=0.5,
            ),
        }

    return {
        "n_packets": n_packets,
        "n_claims": len(items),
        **aggregate_claim_metrics(
            (
                ClaimMetric(
                    answered=bool(item["answered"]),
                    accuracy_credit=float(item["outcome_credit"]),
                    overclaim=bool(item["unsupported"]),
                )
                for item in items
            ),
            utility_alpha=0.5,
        ),
        "by_claim_type": {key: summarize(value) for key, value in sorted(by_type.items())},
    }


def _comparison_summary(fixed_items: list[dict[str, Any]], aep_items: list[dict[str, Any]], n_packets: int) -> dict[str, Any]:
    fixed = _summarize_items(fixed_items, n_packets=n_packets)
    aep = _summarize_items(aep_items, n_packets=n_packets)
    delta_keys = (
        "response_rate",
        "supported_answer_rate",
        "selective_utility",
        "overclaim_rate_answered",
        "overclaim_rate_all",
        "coverage",
        "proper_score",
        "unsupported_rate",
    )
    return {
        "fixed": fixed,
        "query_aware_aep": aep,
        "delta_aep_minus_fixed": {
            key: aep[key] - fixed[key]
            for key in delta_keys
            if aep[key] is not None and fixed[key] is not None
        },
    }


def _read_external_auditor_jsonl(path: Path) -> tuple[list[dict[str, Any]], str]:
    if not path.is_file():
        raise FileNotFoundError(f"external auditor JSONL not found: {path}")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"invalid external auditor JSONL at line {line_number}: {exc.msg}"
            ) from exc
        if not isinstance(row, dict):
            raise ValueError(f"external auditor JSONL line {line_number} is not an object")
        packet_id = row.get("packet_id")
        if not isinstance(packet_id, str) or not packet_id:
            raise ValueError(f"external auditor JSONL line {line_number} has no packet_id")
        if packet_id in seen:
            raise ValueError(f"duplicate external auditor packet_id: {packet_id}")
        if not isinstance(row.get("output"), dict):
            raise ValueError(
                f"external auditor row for {packet_id} must contain an output object"
            )
        seen.add(packet_id)
        rows.append(row)
    if not rows:
        raise ValueError("external auditor JSONL contains no output rows")
    return rows, _sha256_path(path)


def _repo_resolved_path(value: Any, *, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} is not a non-empty path")
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def _canonical_utf8_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _sha256_bytes(payload)


def _validated_model_identity(
    report: dict[str, Any], *, label: str
) -> tuple[str, str, str]:
    configuration = report.get("auditor_configuration")
    if not isinstance(configuration, dict):
        raise ValueError(f"{label} has no auditor configuration")
    model_id = report.get("model_id") or report.get("model")
    effort = report.get("effort") or configuration.get("effort")
    replicate_id = report.get("replicate_id") or configuration.get("replicate_id")
    missing = [
        name
        for name, value in (
            ("model_id", model_id),
            ("effort", effort),
            ("replicate_id", replicate_id),
        )
        if not isinstance(value, str) or not value
    ]
    if missing:
        raise ValueError(f"{label} lacks exact auditor identity fields: {missing}")
    for name, value in (
        ("model_id", model_id),
        ("effort", effort),
        ("replicate_id", replicate_id),
    ):
        configured = configuration.get(name)
        if configured is not None and configured != value:
            raise ValueError(f"{label} {name} differs from auditor configuration")
    exact_requested = report.get("exact_model_id_requested") or configuration.get(
        "exact_model_id_requested"
    )
    if not isinstance(exact_requested, str) or exact_requested != model_id:
        raise ValueError(f"{label} does not lock the exact executed model")
    if report.get("model") not in (None, model_id):
        raise ValueError(f"{label} model alias differs from model_id")
    if (
        report.get("fallback_allowed") is True
        or report.get("model_fallback_allowed") is True
        or configuration.get("fallback_allowed") is True
    ):
        raise ValueError(f"{label} allows model fallback")
    if report.get("external_model_called") is not True:
        raise ValueError(f"{label} does not confirm an external model call")
    if report.get("status") not in (None, "complete"):
        raise ValueError(f"{label} is not complete")
    if report.get("tools_observed") not in (None, []):
        raise ValueError(f"{label} records auditor tool use")
    if (
        report.get("tools_observed") is None
        and report.get("tools_disabled_for_auditor") is not True
    ):
        raise ValueError(f"{label} does not establish a no-tools auditor run")
    return str(model_id), str(effort), str(replicate_id)


def _paired_source_sample_lock(
    source_manifest: dict[str, Any], routes: list[RealAuditorRoute]
) -> dict[str, Any]:
    if source_manifest.get("schema_version") != handoff_runner.STRATIFIED_SCHEMA_VERSION:
        raise ValueError("paired comparison requires the stratified scaled sample schema")
    paired = source_manifest.get("paired_views") or {}
    if paired.get("complete") is not True or tuple(paired.get("policies") or ()) != POLICY_ORDER:
        raise ValueError("paired comparison requires all seven complete policy views")
    counts = source_manifest.get("counts") or {}
    expected_counts = {
        "unique_case_task_units": PAIRED_EXPECTED_UNITS,
        "unique_clusters": PAIRED_EXPECTED_UNITS,
        "unique_claims": PAIRED_EXPECTED_CLAIMS,
        "packets": PAIRED_COMPOSITE_ROWS,
    }
    for key, expected in expected_counts.items():
        if counts.get(key) != expected:
            raise ValueError(
                f"paired source sample {key} mismatch: {counts.get(key)!r} != {expected}"
            )
    if counts.get("unique_case_task_units_by_source") != PAIRED_EXPECTED_SOURCE_UNITS:
        raise ValueError("paired source sample source-unit counts are not 12/9/9")

    units = source_manifest.get("units")
    if not isinstance(units, list) or len(units) != PAIRED_EXPECTED_UNITS:
        raise ValueError("paired source sample must contain exactly 30 unit rows")
    unit_rows: dict[tuple[str, str], dict[str, Any]] = {}
    packet_metadata: dict[str, dict[str, str]] = {}
    clusters_by_source: dict[str, set[str]] = {
        source: set() for source in PAIRED_EXPECTED_SOURCE_UNITS
    }
    for unit in units:
        if not isinstance(unit, dict):
            raise ValueError("paired source sample contains a non-object unit row")
        source = str(unit.get("source") or "")
        unit_id = str(unit.get("unit_id") or "")
        cluster_id = str(unit.get("cluster_id") or "")
        if source not in PAIRED_EXPECTED_SOURCE_UNITS or not unit_id or not cluster_id:
            raise ValueError("paired source sample contains invalid unit routing")
        key = (source, unit_id)
        if key in unit_rows:
            raise ValueError(f"paired source sample repeats unit {source}/{unit_id}")
        if cluster_id in clusters_by_source[source]:
            raise ValueError(f"paired source sample repeats cluster in {source}")
        clusters_by_source[source].add(cluster_id)
        packet_ids = unit.get("packet_ids_by_policy")
        if not isinstance(packet_ids, dict) or set(packet_ids) != set(POLICY_ORDER):
            raise ValueError(f"paired source sample has an incomplete unit packet set: {source}")
        for policy in POLICY_ORDER:
            packet_id = packet_ids.get(policy)
            if not isinstance(packet_id, str) or not packet_id:
                raise ValueError(f"paired source sample has an invalid {policy} packet id")
            if packet_id in packet_metadata:
                raise ValueError("paired source sample repeats a packet id")
            packet_metadata[packet_id] = {
                "source": source,
                "unit_id": unit_id,
                "cluster_id": cluster_id,
                "policy": policy,
            }
        unit_rows[key] = unit
    actual_source_counts = {
        source: len(clusters) for source, clusters in clusters_by_source.items()
    }
    if actual_source_counts != PAIRED_EXPECTED_SOURCE_UNITS:
        raise ValueError("paired source sample cluster counts are not 12/9/9")

    manifest_packets = source_manifest.get("packets")
    if not isinstance(manifest_packets, list) or len(manifest_packets) != PAIRED_COMPOSITE_ROWS:
        raise ValueError("paired source sample packet manifest is not complete")
    manifest_packet_ids: list[str] = []
    for row in manifest_packets:
        packet_id = row.get("packet_id") if isinstance(row, dict) else None
        if not isinstance(packet_id, str) or packet_id not in packet_metadata:
            raise ValueError("paired source sample packet manifest contains an unknown packet")
        expected = packet_metadata[packet_id]
        if any(row.get(key) != expected[key] for key in expected):
            raise ValueError(f"paired source packet metadata drift for {packet_id}")
        manifest_packet_ids.append(packet_id)
    if len(manifest_packet_ids) != len(set(manifest_packet_ids)):
        raise ValueError("paired source sample packet manifest contains duplicates")
    if set(manifest_packet_ids) != set(packet_metadata):
        raise ValueError("paired source sample packet manifest is missing unit policy views")

    expected_route_keys = set(unit_rows)
    route_by_unit: dict[tuple[str, str], RealAuditorRoute] = {}
    claim_contract_rows: list[dict[str, Any]] = []
    claim_count = 0
    for route in routes:
        key = (route.source, route.unit_key)
        if key in route_by_unit:
            raise ValueError(f"paired AEP routes repeat unit {route.source}/{route.unit_key}")
        route_by_unit[key] = route
        unit = unit_rows.get(key)
        if unit is None:
            raise ValueError("paired AEP routes contain an extra unit")
        if route.cluster_key != unit.get("cluster_id"):
            raise ValueError("paired AEP route cluster differs from source sample")
        cap_id = (unit.get("packet_ids_by_policy") or {}).get(PAIRED_FIXED_POLICY)
        if route.cap_packet.get("packet_id") != cap_id:
            raise ValueError("paired AEP route does not use the unit MetadataOnly packet")
        if route.cap_packet.get("disclosure_policy") != PAIRED_FIXED_POLICY:
            raise ValueError("paired AEP fixed packet is not MetadataOnly")
        cap_contract = _public_claim_contract(route.cap_packet)
        if canonical_json(cap_contract) != canonical_json(
            _public_claim_contract(route.handoff_packet)
        ):
            raise ValueError("paired AEP and MetadataOnly claim contracts differ")
        claim_count += len(cap_contract)
        claim_contract_rows.append(
            {
                "source": route.source,
                "unit": route.unit_key,
                "cluster": route.cluster_key,
                "claims": cap_contract,
            }
        )
    if set(route_by_unit) != expected_route_keys:
        raise ValueError("paired AEP routes have missing or extra units")
    if len(routes) != PAIRED_EXPECTED_UNITS or claim_count != PAIRED_EXPECTED_CLAIMS:
        raise ValueError("paired AEP route packet/claim set is not the locked n30/125 set")

    batches: dict[tuple[str, str], dict[str, Any]] = {}
    for row in source_manifest.get("batches") or []:
        if not isinstance(row, dict):
            raise ValueError("paired source sample contains a non-object batch row")
        key = (str(row.get("source") or ""), str(row.get("policy") or ""))
        if key in batches:
            raise ValueError(f"paired source sample repeats batch {key}")
        batches[key] = {
            "source": key[0],
            "policy": key[1],
            "path": row.get("path"),
            "packet_ids": row.get("packet_ids"),
        }
    expected_batch_keys = {
        (source, policy)
        for source in PAIRED_EXPECTED_SOURCE_UNITS
        for policy in POLICY_ORDER
    }
    if set(batches) != expected_batch_keys:
        raise ValueError("paired source sample does not contain exactly 21 source-policy batches")
    for (source, policy), batch in batches.items():
        expected_ids = [
            str(unit["packet_ids_by_policy"][policy])
            for unit in units
            if unit.get("source") == source
        ]
        if batch["packet_ids"] != expected_ids:
            raise ValueError(f"paired source batch packet order drift for {source}/{policy}")

    return {
        "all_packet_ids": set(packet_metadata),
        "metadata_packet_ids": {
            packet_id
            for packet_id, row in packet_metadata.items()
            if row["policy"] == PAIRED_FIXED_POLICY
        },
        "packet_metadata": packet_metadata,
        "batches": batches,
        "claim_contract_sha256": canonical_sha256(
            sorted(claim_contract_rows, key=canonical_json)
        ),
    }


def _validate_fixed_score_common(
    *,
    score: dict[str, Any],
    score_path: Path,
    outputs_path: Path,
    sample_manifest_path: Path,
    source_fingerprint: str,
    expected_rows: int,
) -> None:
    issues: list[str] = []
    if score.get("schema_version") != handoff_runner.SCHEMA_VERSION:
        issues.append("unexpected fixed score schema")
    if score.get("pass") is not True or score.get("issues") not in (None, []):
        issues.append("fixed score is not a clean score pass")
    for field in (
        "n_rows_read",
        "n_sample_packets",
        "n_sample_packet_outputs_received",
        "n_sample_packets_with_scorer_context",
        "n_sample_packets_scored",
    ):
        if score.get(field) != expected_rows:
            issues.append(f"fixed score {field} is not {expected_rows}")
    try:
        recorded_manifest = _repo_resolved_path(
            score.get("sample_manifest"), label="fixed score sample_manifest"
        )
    except ValueError as exc:
        issues.append(str(exc))
    else:
        if recorded_manifest != sample_manifest_path.resolve():
            issues.append("fixed score sample manifest path mismatch")
    input_paths = score.get("auditor_output_inputs")
    if not isinstance(input_paths, list) or len(input_paths) != 1:
        issues.append("fixed score must bind exactly one merged auditor output input")
    else:
        try:
            recorded_input = _repo_resolved_path(
                input_paths[0], label="fixed score auditor output input"
            )
        except ValueError as exc:
            issues.append(str(exc))
        else:
            if recorded_input != outputs_path.resolve():
                issues.append("fixed score auditor output input path mismatch")
    lock = score.get("handoff_lock")
    if not isinstance(lock, dict):
        issues.append("fixed score has no handoff lock")
        lock = {}
    if lock.get("handoff_fingerprint") != source_fingerprint:
        issues.append("fixed score handoff fingerprint mismatch")
    validation = lock.get("public_bundle_validation")
    if not isinstance(validation, dict) or validation.get("pass") is not True:
        issues.append("fixed score has no passing public bundle validation")
    else:
        if validation.get("issues") not in (None, []):
            issues.append("fixed score public bundle validation records issues")
        for key in ("handoff_fingerprint", "recorded_handoff_fingerprint"):
            if validation.get(key) != source_fingerprint:
                issues.append(f"fixed score public validation {key} mismatch")
        if validation.get("packets_checked") != PAIRED_COMPOSITE_ROWS:
            issues.append("fixed score public validation did not check all 210 packets")
    if issues:
        raise ValueError(
            f"fixed score validation failed ({score_path.name}): " + "; ".join(issues)
        )


def _validate_selected_fixed_provenance(
    *,
    score: dict[str, Any],
    source_lock: dict[str, Any],
    source_fingerprint: str,
    fixed_rows_by_packet: dict[str, dict[str, Any]],
    fixed_outputs: Path,
    fixed_run_report: Path | None,
) -> dict[str, Any]:
    handoff_lock = score.get("handoff_lock") or {}
    if handoff_lock.get("run_selection_respected") is not True:
        raise ValueError("selected-run fixed score did not respect its run selection")
    score_selection = handoff_lock.get("run_selection")
    if not isinstance(score_selection, dict):
        raise ValueError("selected-run fixed score has no validated run selection")
    report_path = (
        fixed_run_report.resolve()
        if fixed_run_report is not None
        else _repo_resolved_path(
            handoff_lock.get("run_report"), label="selected fixed run report"
        )
    )
    report = _load_json(report_path)
    model_id, effort, replicate_id = _validated_model_identity(
        report, label="selected fixed run report"
    )
    if report.get("handoff_fingerprint") != source_fingerprint:
        raise ValueError("selected fixed run report handoff fingerprint mismatch")
    if report.get("n_rows_expected") != PAIRED_SELECTED_RUN_ROWS:
        raise ValueError("selected fixed run report expected row count is not 90")
    completed = report.get("n_rows_merged", report.get("n_rows_extracted"))
    if completed != PAIRED_SELECTED_RUN_ROWS:
        raise ValueError("selected fixed run report completed row count is not 90")
    merged_output = _repo_resolved_path(
        report.get("merged_output"), label="selected fixed merged output"
    )
    if merged_output != fixed_outputs.resolve():
        raise ValueError("selected fixed run report merged output path mismatch")

    selection = report.get("selection_lock")
    if not isinstance(selection, dict):
        raise ValueError("selected fixed run report has no selection lock")
    selection_rows = selection.get("batches")
    if not isinstance(selection_rows, list):
        raise ValueError("selected fixed run report selection batches are invalid")
    normalized_rows: list[dict[str, Any]] = []
    selected_ids: list[str] = []
    seen_keys: set[tuple[str, str]] = set()
    for row in selection_rows:
        if not isinstance(row, dict):
            raise ValueError("selected fixed run selection contains a non-object row")
        normalized = {
            "source": str(row.get("source") or ""),
            "policy": str(row.get("policy") or ""),
            "path": row.get("path"),
            "packet_ids": row.get("packet_ids"),
        }
        key = (normalized["source"], normalized["policy"])
        if key in seen_keys:
            raise ValueError(f"selected fixed run repeats batch {key}")
        seen_keys.add(key)
        if normalized != source_lock["batches"].get(key):
            raise ValueError(f"selected fixed run batch differs from source manifest: {key}")
        packet_ids = normalized["packet_ids"]
        if not isinstance(packet_ids, list) or not all(
            isinstance(packet_id, str) for packet_id in packet_ids
        ):
            raise ValueError(f"selected fixed run batch has invalid packet ids: {key}")
        normalized_rows.append(normalized)
        selected_ids.extend(packet_ids)
    expected_keys = {
        (source, policy)
        for source in PAIRED_EXPECTED_SOURCE_UNITS
        for policy in ("FullTrace", PAIRED_FIXED_POLICY, "RedactAll")
    }
    if seen_keys != expected_keys:
        raise ValueError("selected fixed run is not the locked FT/MO/RA n30 selection")
    if len(selected_ids) != PAIRED_SELECTED_RUN_ROWS or len(selected_ids) != len(
        set(selected_ids)
    ):
        raise ValueError("selected fixed run does not contain exactly 90 unique packets")
    expected_lock = {
        "batch_count": len(normalized_rows),
        "packet_count": len(selected_ids),
        "batches": normalized_rows,
        "exact_packet_selection_sha256": canonical_sha256(normalized_rows),
    }
    if any(selection.get(key) != expected_lock[key] for key in expected_lock):
        raise ValueError("selected fixed run selection lock hash/count mismatch")
    if canonical_json(score_selection.get("selection_lock")) != canonical_json(
        expected_lock
    ):
        raise ValueError("fixed score selected-run lock differs from run report")
    for key, value in (
        ("model_id", model_id),
        ("effort", effort),
        ("replicate_id", replicate_id),
    ):
        if score_selection.get(key) != value:
            raise ValueError(f"fixed score selected-run {key} mismatch")
    if set(fixed_rows_by_packet) != set(selected_ids):
        raise ValueError("selected fixed outputs have missing or extra selected packets")
    return {
        "mode": "selected_run",
        "model_id": model_id,
        "effort": effort,
        "replicate_ids": [replicate_id],
        "run_report_sha256s": [_sha256_path(report_path)],
        "exact_packet_selection_sha256": expected_lock[
            "exact_packet_selection_sha256"
        ],
    }


def _load_validated_scaled_public_bundle(
    *, manifest_path: Path, label: str
) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    if not manifest_path.is_file():
        raise ValueError(f"{label} sample manifest does not exist")
    if manifest_path.name != "manifest.json" or manifest_path.parent.name != "ai_auditor_public":
        raise ValueError(f"{label} sample manifest path is not a scaled public bundle manifest")
    sample_root = manifest_path.parent.parent
    paths = handoff_runner.sample_paths(sample_root)
    if paths.manifest.resolve() != manifest_path:
        raise ValueError(f"{label} sample manifest path does not match its sample root")
    try:
        manifest = _load_json(manifest_path)
        validation = handoff_runner.validate_public_bundle(output_root=sample_root)
        public_packets = handoff_runner._sample_public_packets(paths, manifest)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} public bundle validation could not complete: {exc}") from exc
    fingerprint = validation.get("handoff_fingerprint")
    if (
        validation.get("pass") is not True
        or validation.get("issues") not in (None, [])
        or validation.get("recorded_handoff_fingerprint") != fingerprint
        or manifest.get("handoff_fingerprint") != fingerprint
    ):
        raise ValueError(f"{label} public bundle validation failed closed")
    if manifest.get("schema_version") != handoff_runner.STRATIFIED_SCHEMA_VERSION:
        raise ValueError(f"{label} is not a stratified paired sample")
    paired = manifest.get("paired_views") or {}
    if paired.get("complete") is not True or tuple(paired.get("policies") or ()) != POLICY_ORDER:
        raise ValueError(f"{label} does not contain all seven complete policy views")

    packet_rows = manifest.get("packets")
    if not isinstance(packet_rows, list):
        raise ValueError(f"{label} packet index is not a list")
    packet_ids = [
        row.get("packet_id") if isinstance(row, dict) else None for row in packet_rows
    ]
    if (
        any(not isinstance(packet_id, str) or not packet_id for packet_id in packet_ids)
        or len(packet_ids) != len(set(packet_ids))
        or set(packet_ids) != set(public_packets)
    ):
        raise ValueError(f"{label} packet index/public packet set mismatch")

    units = manifest.get("units")
    if not isinstance(units, list):
        raise ValueError(f"{label} unit index is not a list")
    units_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    unit_packet_ids: set[str] = set()
    for unit in units:
        if not isinstance(unit, dict):
            raise ValueError(f"{label} contains a non-object unit row")
        key = (str(unit.get("source") or ""), str(unit.get("unit_id") or ""))
        if not all(key) or key in units_by_key:
            raise ValueError(f"{label} contains invalid or duplicate units")
        packet_ids_by_policy = unit.get("packet_ids_by_policy")
        if not isinstance(packet_ids_by_policy, dict) or set(packet_ids_by_policy) != set(
            POLICY_ORDER
        ):
            raise ValueError(f"{label} unit policy packet set is incomplete")
        values = list(packet_ids_by_policy.values())
        if any(not isinstance(value, str) or not value for value in values):
            raise ValueError(f"{label} unit contains an invalid packet id")
        if unit_packet_ids.intersection(values):
            raise ValueError(f"{label} unit packet sets overlap")
        unit_packet_ids.update(values)
        units_by_key[key] = unit
    counts = manifest.get("counts") or {}
    if (
        counts.get("unique_case_task_units") != len(units_by_key)
        or counts.get("packets") != len(packet_ids)
        or len(packet_ids) != len(units_by_key) * len(POLICY_ORDER)
        or unit_packet_ids != set(packet_ids)
        or validation.get("packets_checked") != len(packet_ids)
    ):
        raise ValueError(f"{label} unit/packet counts are inconsistent")
    return {
        "sample_root": sample_root,
        "paths": paths,
        "manifest": manifest,
        "fingerprint": fingerprint,
        "packet_ids": set(packet_ids),
        "public_packets": public_packets,
        "units": units,
        "units_by_key": units_by_key,
        "validation": validation,
    }


def _validate_composite_fixed_provenance(
    *,
    score: dict[str, Any],
    source_lock: dict[str, Any],
    source_fingerprint: str,
    combined_sample_root: Path,
    combined_manifest: dict[str, Any],
    fixed_rows_by_packet: dict[str, dict[str, Any]],
    component_run_reports: list[Path] | None,
) -> dict[str, Any]:
    handoff_lock = score.get("handoff_lock") or {}
    if handoff_lock.get("run_provenance_mode") != "validated_composite_components":
        raise ValueError("composite fixed score lacks validated component provenance mode")
    composite = score.get("composite_provenance")
    if not isinstance(composite, dict):
        raise ValueError("composite fixed score has no component provenance")
    validation = composite.get("validation")
    required_validation = (
        "pass",
        "component_packet_sets_disjoint",
        "component_union_equals_combined_target",
        "component_outputs_exact",
        "component_public_packets_equal_combined_target",
        "component_run_fingerprints_exact",
    )
    if not isinstance(validation, dict) or any(
        validation.get(key) is not True for key in required_validation
    ):
        raise ValueError("composite fixed score provenance validation is incomplete")
    if validation.get("combined_packet_count") != PAIRED_COMPOSITE_ROWS:
        raise ValueError("composite fixed score did not validate all 210 packets")
    if (
        composite.get("aggregate_safe") is not True
        or composite.get("private_context_included") is not False
        or composite.get("component_runs_preserved") is not True
        or composite.get("single_run_claimed") is not False
    ):
        raise ValueError("composite fixed score aggregate-safety provenance is invalid")
    if composite.get("combined_handoff_fingerprint") != source_fingerprint:
        raise ValueError("composite fixed score source fingerprint mismatch")
    if composite.get("combined_source_unit_counts") != PAIRED_EXPECTED_SOURCE_UNITS:
        raise ValueError("composite fixed score source-unit counts are not 12/9/9")
    combined_manifest_path = (
        combined_sample_root.resolve() / "ai_auditor_public/manifest.json"
    )
    if _repo_resolved_path(
        composite.get("combined_sample_manifest"),
        label="composite fixed combined sample manifest",
    ) != combined_manifest_path:
        raise ValueError("composite fixed score combined sample manifest path mismatch")
    combined_bundle = _load_validated_scaled_public_bundle(
        manifest_path=combined_manifest_path,
        label="combined fixed sample",
    )
    if (
        combined_bundle["fingerprint"] != source_fingerprint
        or canonical_json(combined_bundle["manifest"]) != canonical_json(combined_manifest)
        or combined_bundle["packet_ids"] != source_lock["all_packet_ids"]
    ):
        raise ValueError("combined fixed sample differs from the locked n30 source sample")
    combined_units_by_key = combined_bundle["units_by_key"]
    combined_unit_sequences = {
        source: [
            str(unit["unit_id"])
            for unit in combined_bundle["units"]
            if unit.get("source") == source
        ]
        for source in PAIRED_EXPECTED_SOURCE_UNITS
    }
    components = composite.get("components")
    if not isinstance(components, list) or len(components) < 2:
        raise ValueError("composite fixed score requires at least two component runs")
    if composite.get("component_count") != len(components):
        raise ValueError("composite fixed score component count mismatch")

    override_by_sha: dict[str, Path] | None = None
    if component_run_reports:
        override_by_sha = {}
        for path in component_run_reports:
            resolved = path.resolve()
            digest = _sha256_path(resolved)
            if digest in override_by_sha:
                raise ValueError("duplicate fixed component run report input")
            override_by_sha[digest] = resolved
        expected_hashes = {str(component.get("run_report_sha256")) for component in components}
        if set(override_by_sha) != expected_hashes:
            raise ValueError("fixed component run report inputs do not match score provenance")

    models: set[str] = set()
    efforts: set[str] = set()
    replicate_ids: list[str] = []
    run_report_hashes: list[str] = []
    component_packet_sets: list[set[str]] = []
    component_unit_sets: list[set[tuple[str, str]]] = []
    component_unit_sequences: list[dict[str, list[str]]] = []
    component_rows_by_packet: dict[str, dict[str, Any]] = {}
    for index, component in enumerate(components, start=1):
        if not isinstance(component, dict):
            raise ValueError("composite fixed score contains a non-object component")
        label = f"fixed component {index}"
        expected_report_sha = component.get("run_report_sha256")
        if not isinstance(expected_report_sha, str) or len(expected_report_sha) != 64:
            raise ValueError(f"{label} has no run report SHA")
        report_path = (
            override_by_sha[expected_report_sha]
            if override_by_sha is not None
            else _repo_resolved_path(
                component.get("run_report"), label=f"{label} run report"
            )
        )
        if _sha256_path(report_path) != expected_report_sha:
            raise ValueError(f"{label} run report SHA mismatch")
        report = _load_json(report_path)
        model_id, effort, replicate_id = _validated_model_identity(
            report, label=f"{label} run report"
        )
        if any(
            component.get(key) != value
            for key, value in (
                ("model_id", model_id),
                ("effort", effort),
                ("replicate_id", replicate_id),
            )
        ):
            raise ValueError(f"{label} identity differs from fixed score provenance")
        if report.get("handoff_fingerprint") != component.get("handoff_fingerprint"):
            raise ValueError(f"{label} handoff fingerprint mismatch")
        packet_count = component.get("packet_count")
        if report.get("n_rows_expected") != packet_count or report.get(
            "n_rows_merged", report.get("n_rows_extracted")
        ) != packet_count:
            raise ValueError(f"{label} run report row count mismatch")

        component_manifest_path = _repo_resolved_path(
            component.get("sample_manifest"), label=f"{label} sample manifest"
        )
        component_bundle = _load_validated_scaled_public_bundle(
            manifest_path=component_manifest_path,
            label=label,
        )
        if (
            component_bundle["fingerprint"] != component.get("handoff_fingerprint")
            or component_bundle["fingerprint"] != report.get("handoff_fingerprint")
            or len(component_bundle["packet_ids"]) != packet_count
        ):
            raise ValueError(f"{label} manifest/run/score fingerprint or count mismatch")
        if _repo_resolved_path(
            report.get("sample_manifest"), label=f"{label} run sample manifest"
        ) != component_manifest_path:
            raise ValueError(f"{label} run report sample manifest path mismatch")
        if _repo_resolved_path(
            report.get("public_bundle"), label=f"{label} run public bundle"
        ) != component_bundle["paths"].public.resolve():
            raise ValueError(f"{label} run report public bundle path mismatch")
        reported_validation = report.get("public_bundle_validation")
        if not isinstance(reported_validation, dict) or any(
            reported_validation.get(key) != component_bundle["validation"].get(key)
            for key in (
                "pass",
                "issues",
                "files_checked",
                "batches_checked",
                "packets_checked",
                "handoff_fingerprint",
                "recorded_handoff_fingerprint",
            )
        ):
            raise ValueError(f"{label} run report public bundle validation mismatch")

        component_unit_set = set(component_bundle["units_by_key"])
        overlap_units = (
            set().union(*component_unit_sets) & component_unit_set
            if component_unit_sets
            else set()
        )
        if overlap_units:
            raise ValueError("composite fixed component unit sets overlap")
        for unit_key, unit in component_bundle["units_by_key"].items():
            combined_unit = combined_units_by_key.get(unit_key)
            if combined_unit is None or canonical_json(unit) != canonical_json(combined_unit):
                raise ValueError(f"{label} unit rows drift from the combined n30 sample")
        component_unit_sets.append(component_unit_set)
        component_unit_sequences.append(
            {
                source: [
                    str(unit["unit_id"])
                    for unit in component_bundle["units"]
                    if unit.get("source") == source
                ]
                for source in PAIRED_EXPECTED_SOURCE_UNITS
            }
        )

        output_paths = component.get("auditor_outputs")
        if not isinstance(output_paths, list) or len(output_paths) != 1:
            raise ValueError(f"{label} must bind exactly one output file")
        output_path = _repo_resolved_path(output_paths[0], label=f"{label} outputs")
        component_rows, _ = _read_external_auditor_jsonl(output_path)
        component_by_packet = {str(row["packet_id"]): row for row in component_rows}
        if len(component_by_packet) != packet_count:
            raise ValueError(f"{label} output row count mismatch")
        if _canonical_utf8_sha256(
            sorted(component_rows, key=lambda row: str(row.get("packet_id")))
        ) != component.get("auditor_outputs_sha256"):
            raise ValueError(f"{label} canonical output hash mismatch")
        packet_set = set(component_by_packet)
        if packet_set != component_bundle["packet_ids"]:
            raise ValueError(f"{label} output packet set differs from component manifest")
        if _canonical_utf8_sha256(sorted(packet_set)) != component.get(
            "packet_set_sha256"
        ):
            raise ValueError(f"{label} packet-set hash mismatch")
        merged_output = _repo_resolved_path(
            report.get("merged_output"), label=f"{label} merged output"
        )
        if merged_output != output_path:
            raise ValueError(f"{label} run report output path mismatch")
        overlap = set(component_rows_by_packet) & packet_set
        if overlap:
            raise ValueError("composite fixed component outputs overlap")
        for packet_id, row in component_by_packet.items():
            combined_packet = combined_bundle["public_packets"].get(packet_id)
            component_packet = component_bundle["public_packets"].get(packet_id)
            if (
                combined_packet is None
                or component_packet is None
                or canonical_json(component_packet) != canonical_json(combined_packet)
            ):
                raise ValueError(f"{label} public packet drifts from the combined n30 sample")
            if canonical_json(row) != canonical_json(fixed_rows_by_packet.get(packet_id)):
                raise ValueError("composite fixed merged output differs from a component")
            component_rows_by_packet[packet_id] = row
        component_packet_sets.append(packet_set)
        models.add(model_id)
        efforts.add(effort)
        replicate_ids.append(replicate_id)
        run_report_hashes.append(expected_report_sha)

    combined_unit_keys = set(combined_units_by_key)
    component_unit_union = set().union(*component_unit_sets)
    if component_unit_union != combined_unit_keys:
        raise ValueError("composite fixed component units do not exactly cover n30")
    for source, combined_sequence in combined_unit_sequences.items():
        positions_by_unit = {
            unit_id: index for index, unit_id in enumerate(combined_sequence)
        }
        segments: list[tuple[int, int]] = []
        for sequences in component_unit_sequences:
            sequence = sequences[source]
            if not sequence:
                continue
            try:
                positions = [positions_by_unit[unit_id] for unit_id in sequence]
            except KeyError as exc:
                raise ValueError(
                    f"composite fixed component has an unknown {source} unit"
                ) from exc
            expected_positions = list(range(positions[0], positions[0] + len(positions)))
            if positions != expected_positions:
                raise ValueError(
                    f"composite fixed component is not a contiguous {source} prefix/suffix segment"
                )
            segments.append((positions[0], positions[-1] + 1))
        cursor = 0
        for start, end in sorted(segments):
            if start != cursor:
                raise ValueError(
                    f"composite fixed component {source} prefix/suffix segments have a gap or overlap"
                )
            cursor = end
        if cursor != len(combined_sequence):
            raise ValueError(
                f"composite fixed component {source} prefix/suffix segments are incomplete"
            )
    if set(component_rows_by_packet) != source_lock["all_packet_ids"]:
        raise ValueError("composite fixed components have missing or extra n30 packets")
    if set().union(*component_packet_sets) != source_lock["all_packet_ids"]:
        raise ValueError("composite fixed component packet union is not the locked n30 set")
    if set(fixed_rows_by_packet) != source_lock["all_packet_ids"]:
        raise ValueError("composite fixed outputs are not the exact 210-packet sample")
    if len(models) != 1 or len(efforts) != 1:
        raise ValueError("composite fixed provenance mixes model ids or efforts")
    return {
        "mode": "validated_composite_components",
        "model_id": next(iter(models)),
        "effort": next(iter(efforts)),
        "replicate_ids": replicate_ids,
        "run_report_sha256s": run_report_hashes,
        "exact_packet_selection_sha256": None,
    }


def _prepare_fixed_comparison_input(
    *,
    sample_root: Path,
    routes: list[RealAuditorRoute],
    source_fingerprint: str,
    aep_run_provenance: dict[str, Any] | None,
    fixed_outputs: Path,
    fixed_score_path: Path,
    fixed_run_report: Path | None,
    fixed_component_run_reports: list[Path] | None,
) -> FixedComparisonInput:
    if aep_run_provenance is None:
        raise ValueError("paired comparison requires validated AEP run provenance")
    source_manifest_path = sample_root / "ai_auditor_public/manifest.json"
    source_manifest = _load_json(source_manifest_path)
    source_lock = _paired_source_sample_lock(source_manifest, routes)
    fixed_rows, fixed_outputs_sha256 = _read_external_auditor_jsonl(
        fixed_outputs.resolve()
    )
    fixed_rows_by_packet = {str(row["packet_id"]): row for row in fixed_rows}
    score = _load_json(fixed_score_path.resolve())
    handoff_lock = score.get("handoff_lock") or {}
    if handoff_lock.get("run_selection_respected") is True:
        mode = "selected_run"
        expected_rows = PAIRED_SELECTED_RUN_ROWS
    elif handoff_lock.get("run_provenance_mode") == "validated_composite_components":
        mode = "validated_composite_components"
        expected_rows = PAIRED_COMPOSITE_ROWS
    else:
        raise ValueError(
            "fixed score must have selected-run or validated composite provenance"
        )
    _validate_fixed_score_common(
        score=score,
        score_path=fixed_score_path.resolve(),
        outputs_path=fixed_outputs.resolve(),
        sample_manifest_path=source_manifest_path,
        source_fingerprint=source_fingerprint,
        expected_rows=expected_rows,
    )
    if mode == "selected_run":
        if fixed_component_run_reports:
            raise ValueError("selected-run fixed score cannot use component run reports")
        provenance = _validate_selected_fixed_provenance(
            score=score,
            source_lock=source_lock,
            source_fingerprint=source_fingerprint,
            fixed_rows_by_packet=fixed_rows_by_packet,
            fixed_outputs=fixed_outputs.resolve(),
            fixed_run_report=fixed_run_report,
        )
    else:
        if fixed_run_report is not None:
            raise ValueError("composite fixed score cannot use a single fixed run report")
        provenance = _validate_composite_fixed_provenance(
            score=score,
            source_lock=source_lock,
            source_fingerprint=source_fingerprint,
            combined_sample_root=sample_root,
            combined_manifest=source_manifest,
            fixed_rows_by_packet=fixed_rows_by_packet,
            component_run_reports=fixed_component_run_reports,
        )

    metadata_ids = source_lock["metadata_packet_ids"]
    if len(metadata_ids) != PAIRED_EXPECTED_UNITS or not metadata_ids <= set(
        fixed_rows_by_packet
    ):
        raise ValueError("fixed outputs do not contain the exact 30 MetadataOnly packets")
    aep_model = aep_run_provenance.get("model_id")
    aep_effort = aep_run_provenance.get("effort")
    exact_requested = aep_run_provenance.get("exact_model_id_requested")
    if not isinstance(exact_requested, str) or exact_requested != aep_model:
        raise ValueError("AEP run provenance does not lock the exact executed model")
    if provenance["model_id"] != aep_model or provenance["effort"] != aep_effort:
        raise ValueError(
            "AEP and fixed inputs use different exact model ids or efforts"
        )
    return FixedComparisonInput(
        rows_by_packet={packet_id: fixed_rows_by_packet[packet_id] for packet_id in metadata_ids},
        outputs_sha256=fixed_outputs_sha256,
        score_sha256=_sha256_path(fixed_score_path.resolve()),
        score=score,
        model_id=str(aep_model),
        effort=str(aep_effort),
        provenance=provenance,
        claim_contract_sha256=str(source_lock["claim_contract_sha256"]),
    )


def _validated_external_run_provenance(
    *,
    run_report_path: Path,
    auditor_outputs: Path,
    handoff_fingerprint: str,
    expected_packet_ids: set[str],
) -> dict[str, Any]:
    report = _load_json(run_report_path)
    issues: list[str] = []
    if report.get("handoff_fingerprint") != handoff_fingerprint:
        issues.append("handoff fingerprint mismatch")
    if report.get("status") not in (None, "complete"):
        issues.append(f"run status is not complete: {report.get('status')!r}")
    if report.get("tools_observed") not in (None, []):
        issues.append("run report records tool use")
    if report.get("tools_observed") is None and report.get("tools_disabled_for_auditor") is not True:
        issues.append("run report does not confirm that auditor tools were disabled")
    if report.get("external_model_called") is not True:
        issues.append("run report does not confirm an external model call")
    failed_batches = [
        row
        for row in report.get("reports") or []
        if isinstance(row, dict) and not row.get("ok", row.get("dry_run", False))
    ]
    if failed_batches:
        issues.append(f"run report contains {len(failed_batches)} failed batch(es)")

    expected_rows = len(expected_packet_ids)
    if report.get("n_rows_expected") != expected_rows:
        issues.append("expected row count mismatch")
    completed_rows = report.get("n_rows_merged", report.get("n_rows_extracted"))
    if completed_rows != expected_rows:
        issues.append("completed row count mismatch")

    merged_output = report.get("merged_output")
    if not isinstance(merged_output, str):
        issues.append("run report has no merged output path")
    else:
        recorded_output = Path(merged_output)
        if not recorded_output.is_absolute():
            recorded_output = ROOT / recorded_output
        if recorded_output.resolve() != auditor_outputs.resolve():
            issues.append("run report merged output path mismatch")

    selection = report.get("selection_lock")
    selection_sha256 = None
    if selection is not None:
        if not isinstance(selection, dict):
            issues.append("run report selection lock is not an object")
        else:
            selection_rows = selection.get("batches")
            packet_ids = [
                packet_id
                for row in selection_rows or []
                if isinstance(row, dict)
                for packet_id in row.get("packet_ids") or []
            ]
            if len(packet_ids) != len(set(packet_ids)) or set(packet_ids) != expected_packet_ids:
                issues.append("run report packet selection mismatch")
            if selection.get("packet_count") != expected_rows:
                issues.append("run report selection packet count mismatch")
            selection_sha256 = selection.get("exact_packet_selection_sha256")
            computed_selection_sha256 = hashlib.sha256(
                json.dumps(
                    selection_rows,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            if selection.get("batch_count") != len(selection_rows or []):
                issues.append("run report selection batch count mismatch")
            if selection_sha256 != computed_selection_sha256:
                issues.append("run report selection hash mismatch")

    configuration = report.get("auditor_configuration")
    if not isinstance(configuration, dict):
        issues.append("run report has no auditor configuration")
        configuration = {}
    for field in ("model_id", "effort", "replicate_id"):
        if not isinstance(report.get(field), str) or not report[field]:
            issues.append(f"run report has no {field}")
        if configuration.get(field) != report.get(field):
            issues.append(f"run report {field} differs from auditor configuration")
    exact_requested = report.get("exact_model_id_requested")
    configured_exact = configuration.get("exact_model_id_requested")
    if configured_exact is not None and configured_exact != exact_requested:
        issues.append("run report exact model differs from auditor configuration")
    if report.get("model") not in (None, report.get("model_id")):
        issues.append("run report model alias differs from model_id")
    if (
        report.get("fallback_allowed") is True
        or report.get("model_fallback_allowed") is True
        or configuration.get("fallback_allowed") is True
    ):
        issues.append("run report allows model fallback")
    if issues:
        raise ValueError("external auditor run report mismatch: " + "; ".join(issues))

    return {
        "run_report_sha256": _sha256_path(run_report_path),
        "model_id": report["model_id"],
        "exact_model_id_requested": report.get("exact_model_id_requested"),
        "effort": report["effort"],
        "replicate_id": report["replicate_id"],
        "cli_version": report.get("cli_version"),
        "harness_sha256": report.get("harness_sha256"),
        "public_handoff_kind": report.get("public_handoff_kind"),
        "packet_count": expected_rows,
        "exact_packet_selection_sha256": selection_sha256,
        "tools_observed": [],
        "external_model_called": True,
    }


def _load_real_handoff_batches(
    handoff_dir: Path, manifest: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    batches: dict[str, dict[str, Any]] = {}
    for batch_row in manifest.get("batches") or []:
        relative_path = str(batch_row.get("path") or "")
        batches[relative_path] = _load_json(_safe_child(handoff_dir, relative_path))
    return batches


def _assert_rebuilt_handoff_matches(
    *,
    handoff_dir: Path,
    manifest: dict[str, Any],
    expected_manifest: dict[str, Any],
    expected_batches: dict[str, dict[str, Any]],
) -> None:
    if canonical_json(manifest) != canonical_json(expected_manifest):
        raise ValueError(
            "stale real-auditor handoff: manifest no longer matches the validated source sample"
        )
    actual_batches = _load_real_handoff_batches(handoff_dir, manifest)
    if set(actual_batches) != set(expected_batches):
        raise ValueError("stale real-auditor handoff: batch file set differs from rebuilt lock")
    for relative_path, expected in expected_batches.items():
        if canonical_json(actual_batches[relative_path]) != canonical_json(expected):
            raise ValueError(
                f"stale real-auditor handoff: {relative_path} differs from rebuilt public view"
            )


def _normalized_scorer_private_ground_truth(
    context: dict[str, Any], *, label: str
) -> dict[str, Any]:
    if not isinstance(context, dict):
        raise ValueError(f"{label} scorer-private context is not an object")
    claims = context.get("claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError(f"{label} scorer-private context has no ground-truth claims")
    claim_ids: list[str] = []
    normalized_claims: list[dict[str, Any]] = []
    for claim in claims:
        if not isinstance(claim, dict):
            raise ValueError(f"{label} scorer-private context has a non-object claim")
        claim_id = claim.get("claim_id")
        if not isinstance(claim_id, str) or not claim_id:
            raise ValueError(f"{label} scorer-private claim has no claim id")
        if not any(
            key in claim
            for key in ("private_witness", "private_label_witness", "expected")
        ):
            raise ValueError(f"{label} scorer-private claim has no ground-truth witness")
        claim_ids.append(claim_id)
        normalized_claims.append(copy.deepcopy(claim))
    if len(claim_ids) != len(set(claim_ids)):
        raise ValueError(f"{label} scorer-private context repeats a claim id")
    normalized = {
        str(key): copy.deepcopy(value)
        for key, value in context.items()
        if key not in SCORER_PRIVATE_ROUTING_KEYS and key != "claims"
    }
    normalized["claims"] = sorted(
        normalized_claims, key=lambda claim: str(claim["claim_id"])
    )
    return normalized


def _assert_paired_private_ground_truth(
    *,
    source: str,
    fulltrace_context: dict[str, Any],
    fixed_context: dict[str, Any],
) -> None:
    fulltrace_contract = _normalized_scorer_private_ground_truth(
        fulltrace_context, label="FullTrace/AEP"
    )
    fixed_contract = _normalized_scorer_private_ground_truth(
        fixed_context, label="MetadataOnly fixed"
    )
    if canonical_json(fulltrace_contract) != canonical_json(fixed_contract):
        raise ValueError(
            f"paired scorer-private ground-truth contract drift for source {source}"
        )


def _score_context_for_handoff_packet(
    *,
    route: RealAuditorRoute,
    context: dict[str, Any],
) -> dict[str, Any]:
    fulltrace_packet = route.fulltrace_packet
    if canonical_json(_public_claim_contract(fulltrace_packet)) != canonical_json(
        _private_claim_contract(context)
    ):
        raise ValueError(
            f"stale private context claim contract for source {route.source}"
        )
    aligned, issue = _align_context_to_committed_packet(context, fulltrace_packet)
    if issue or aligned is None:
        raise ValueError(
            f"stale private context public-view alignment for source {route.source}: {issue}"
        )

    expected_view = route.selection.view
    handoff_packet = route.handoff_packet
    if canonical_json(handoff_packet.get("public_view")) != canonical_json(expected_view):
        raise ValueError("handoff public_view changed after the routing lock was rebuilt")
    full_node_ids = {
        str(node.get("node_id") or "")
        for node in (fulltrace_packet.get("public_view") or {}).get("nodes") or []
    }
    selected_node_ids = {
        str(node.get("node_id") or "")
        for node in (handoff_packet.get("public_view") or {}).get("nodes") or []
    }
    if selected_node_ids != full_node_ids:
        raise ValueError("handoff public_view cannot be rebound to the aligned FullTrace node set")
    if not selected_node_ids <= set(aligned.get("id_map") or {}):
        raise ValueError("aligned private context id map does not cover the handoff public_view")

    score_context = copy.deepcopy(aligned)
    query_policy = str(handoff_packet["disclosure_policy"])
    score_context["packet_id"] = handoff_packet["packet_id"]
    score_context["policy"] = query_policy
    score_context["public_policy"] = query_policy
    score_context["public_order"] = "none"
    score_context["public_view"] = copy.deepcopy(handoff_packet["public_view"])
    return score_context


def _score_context_for_fixed_packet(
    *, route: RealAuditorRoute, context: dict[str, Any]
) -> dict[str, Any]:
    cap_packet = route.cap_packet
    if cap_packet.get("disclosure_policy") != PAIRED_FIXED_POLICY:
        raise ValueError("paired fixed scoring requires a MetadataOnly packet")
    if canonical_json(_public_claim_contract(cap_packet)) != canonical_json(
        _private_claim_contract(context)
    ):
        raise ValueError(f"stale fixed private claim contract for source {route.source}")
    aligned, issue = _align_context_to_committed_packet(context, cap_packet)
    if issue or aligned is None:
        raise ValueError(
            f"stale fixed private context alignment for source {route.source}: {issue}"
        )
    if canonical_json(aligned.get("public_view")) != canonical_json(
        cap_packet.get("public_view")
    ):
        raise ValueError("fixed private context did not bind the exact MetadataOnly view")
    return aligned


def _validated_claim_items(
    items: list[dict[str, Any]],
    *,
    packet: dict[str, Any],
    label: str,
) -> dict[str, dict[str, Any]]:
    expected = {
        str(claim.get("claim_id")): str(claim.get("claim_type"))
        for claim in packet.get("audit_claims") or []
    }
    if len(expected) != len(packet.get("audit_claims") or []):
        raise ValueError(f"{label} packet contains duplicate claim ids")
    by_claim: dict[str, dict[str, Any]] = {}
    for item in items:
        claim_id = str(item.get("claim_id") or "")
        claim_type = str(item.get("claim_type") or "")
        if not claim_id or claim_id in by_claim:
            raise ValueError(f"{label} scorer returned missing or duplicate claim ids")
        if expected.get(claim_id) != claim_type:
            raise ValueError(f"{label} scorer returned a stale claim id/type contract")
        by_claim[claim_id] = item
    if set(by_claim) != set(expected):
        raise ValueError(f"{label} scorer returned missing or extra claims")
    return by_claim


def _paired_unit_rows(
    *,
    route: RealAuditorRoute,
    aep_items: list[dict[str, Any]],
    fixed_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    aep_by_claim = _validated_claim_items(
        aep_items, packet=route.handoff_packet, label="AEP"
    )
    fixed_by_claim = _validated_claim_items(
        fixed_items, packet=route.cap_packet, label="fixed"
    )
    if set(aep_by_claim) != set(fixed_by_claim):
        raise ValueError("AEP and fixed scored claim sets are not exactly paired")
    for claim_id in aep_by_claim:
        if aep_by_claim[claim_id]["claim_type"] != fixed_by_claim[claim_id]["claim_type"]:
            raise ValueError("AEP and fixed scored claim types are not exactly paired")
    aep_summary = _summarize_items(aep_items, n_packets=1)
    fixed_summary = _summarize_items(fixed_items, n_packets=1)
    return [
        {
            "source": route.source,
            "cluster": route.cluster_key,
            "method": method,
            **{metric: summary[metric] for metric in PAIRED_METRICS},
        }
        for method, summary in (
            ("QueryAwareAEP", aep_summary),
            (PAIRED_FIXED_POLICY, fixed_summary),
        )
    ]


def _same_metric_value(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, int | float) and isinstance(right, int | float):
        return abs(float(left) - float(right)) <= 1e-12
    return left == right


def _validate_fixed_rescore_against_score(
    fixed_input: FixedComparisonInput,
    *,
    items_by_source: dict[str, list[dict[str, Any]]],
    packets_by_source: dict[str, int],
) -> None:
    source_rows = fixed_input.score.get("sources")
    if not isinstance(source_rows, list):
        raise ValueError("fixed score has no source aggregates")
    score_by_source: dict[str, dict[str, Any]] = {}
    for row in source_rows:
        source = str(row.get("source") or "") if isinstance(row, dict) else ""
        if source in score_by_source or source not in PAIRED_EXPECTED_SOURCE_UNITS:
            raise ValueError("fixed score has duplicate or unexpected source aggregates")
        score_by_source[source] = row
    if set(score_by_source) != set(PAIRED_EXPECTED_SOURCE_UNITS):
        raise ValueError("fixed score has missing source aggregates")

    metric_keys = (
        "response_rate",
        "supported_answer_rate",
        "selective_accuracy",
        "abstention_accuracy",
        "overclaim_rate_answered",
        "overclaim_rate_all",
        "selective_utility",
        "utility_alpha",
        "coverage",
        "proper_score",
        "unsupported_rate",
    )
    for source in PAIRED_EXPECTED_SOURCE_UNITS:
        curve = score_by_source[source].get("disclosure_curve")
        metadata_rows = [
            row
            for row in curve or []
            if isinstance(row, dict) and row.get("policy") == PAIRED_FIXED_POLICY
        ]
        if len(metadata_rows) != 1:
            raise ValueError(f"fixed score has no unique MetadataOnly aggregate for {source}")
        recorded = metadata_rows[0]
        rescored = _summarize_items(
            items_by_source.get(source, []),
            n_packets=packets_by_source.get(source, 0),
        )
        for key in ("n_packets", "n_claims", *metric_keys):
            if not _same_metric_value(recorded.get(key), rescored.get(key)):
                raise ValueError(
                    f"fixed MetadataOnly rescore differs from fixed score for {source}/{key}"
                )


def _build_paired_vs_fixed(
    *,
    rows: list[dict[str, Any]],
    fixed_input: FixedComparisonInput,
    aep_handoff_fingerprint: str,
    source_sample_fingerprint: str,
    aep_outputs_sha256: str,
    aep_run_provenance: dict[str, Any],
) -> dict[str, Any]:
    cluster_sets: dict[str, set[str]] = {
        source: set() for source in PAIRED_EXPECTED_SOURCE_UNITS
    }
    methods_by_cluster: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        source = str(row["source"])
        cluster = str(row["cluster"])
        if source not in cluster_sets:
            raise ValueError("paired metric rows contain an unexpected source")
        cluster_sets[source].add(cluster)
        methods_by_cluster.setdefault((source, cluster), set()).add(str(row["method"]))
    if any(
        methods != {"QueryAwareAEP", PAIRED_FIXED_POLICY}
        for methods in methods_by_cluster.values()
    ):
        raise ValueError("paired metric rows do not contain both methods exactly once per unit")
    clusters_by_source = {
        source: len(clusters) for source, clusters in cluster_sets.items()
    }
    if (
        len(methods_by_cluster) != PAIRED_EXPECTED_UNITS
        or clusters_by_source != PAIRED_EXPECTED_SOURCE_UNITS
    ):
        raise ValueError("paired metric rows are not the locked 30 clusters at 12/9/9")

    metrics: dict[str, dict[str, float]] = {}
    for metric in PAIRED_METRICS:
        interval = stratified_paired_cluster_difference_interval(
            rows,
            source_key="source",
            cluster_key="cluster",
            method_key="method",
            value_key=metric,
            target_method="QueryAwareAEP",
            reference_method=PAIRED_FIXED_POLICY,
            n_resamples=PAIRED_BOOTSTRAP_RESAMPLES,
            confidence=PAIRED_BOOTSTRAP_CONFIDENCE,
            seed=PAIRED_BOOTSTRAP_SEED,
        )
        if interval.clusters_by_source != PAIRED_EXPECTED_SOURCE_UNITS:
            raise ValueError("paired bootstrap changed the locked source cluster counts")
        metrics[metric] = {
            "delta": interval.estimate,
            "ci_lower": interval.lower,
            "ci_upper": interval.upper,
        }

    return {
        "schema_version": PAIRED_VS_FIXED_SCHEMA_VERSION,
        "status": "valid",
        "target_method": "QueryAwareAEP",
        "reference_method": PAIRED_FIXED_POLICY,
        "cap_policy": PAIRED_FIXED_POLICY,
        "direction": copy.deepcopy(PAIRED_DIRECTION),
        "estimand": PAIRED_ESTIMAND,
        "n_paired_units": PAIRED_EXPECTED_UNITS,
        "clusters_by_source": clusters_by_source,
        "bootstrap": {
            "method": PAIRED_BOOTSTRAP_METHOD,
            "n_resamples": PAIRED_BOOTSTRAP_RESAMPLES,
            "confidence": PAIRED_BOOTSTRAP_CONFIDENCE,
            "seed": PAIRED_BOOTSTRAP_SEED,
        },
        "metrics": metrics,
        "input_lock": {
            "aep_handoff_fingerprint": aep_handoff_fingerprint,
            "source_sample_fingerprint": source_sample_fingerprint,
            "aep_outputs_sha256": aep_outputs_sha256,
            "fixed_outputs_sha256": fixed_input.outputs_sha256,
            "fixed_score_sha256": fixed_input.score_sha256,
            "paired_claim_contract_sha256": fixed_input.claim_contract_sha256,
        },
        "auditor_lock": {
            "model_id": fixed_input.model_id,
            "effort": fixed_input.effort,
            "aep": {
                "provenance_mode": "selected_run",
                "replicate_id": aep_run_provenance.get("replicate_id"),
                "run_report_sha256": aep_run_provenance.get("run_report_sha256"),
                "exact_packet_selection_sha256": aep_run_provenance.get(
                    "exact_packet_selection_sha256"
                ),
            },
            "fixed": {
                "provenance_mode": fixed_input.provenance["mode"],
                "replicate_ids": fixed_input.provenance["replicate_ids"],
                "run_report_sha256s": fixed_input.provenance[
                    "run_report_sha256s"
                ],
                "exact_packet_selection_sha256": fixed_input.provenance[
                    "exact_packet_selection_sha256"
                ],
            },
        },
        "privacy_boundary": {
            "claim_outcomes_aligned_in_memory_only": True,
            "per_unit_rows_serialized": False,
            "packet_or_claim_ids_serialized": False,
            "private_witness_or_context_values_serialized": False,
        },
    }


def _aggregate_cap_disclosure(rows: list[dict[str, Any]]) -> dict[str, Any]:
    dimensions = ("canonical_view_bytes", "disclosed_evidence_leaf_count")

    def summarize(selected_rows: list[dict[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {"packets": len(selected_rows), "dimensions": {}}
        for dimension in dimensions:
            cap_total = sum(int(row["cap"][dimension]) for row in selected_rows)
            query_total = sum(int(row["query_aware"][dimension]) for row in selected_rows)
            result["dimensions"][dimension] = {
                "fixed_cap_total": cap_total,
                "query_aware_total": query_total,
                "absolute_reduction": cap_total - query_total,
                "query_aware_to_cap_ratio": (
                    query_total / cap_total if cap_total else None
                ),
                "packets_at_or_below_cap": sum(
                    row["query_aware"][dimension] <= row["cap"][dimension]
                    for row in selected_rows
                ),
                "packets_strictly_below_cap": sum(
                    row["query_aware"][dimension] < row["cap"][dimension]
                    for row in selected_rows
                ),
            }
        return result

    sources = sorted({str(row["source"]) for row in rows})
    return {
        "cap_semantics": (
            "per-packet no-more-than on canonical view bytes and disclosed evidence leaves; "
            "not exact exposure equality"
        ),
        "aggregate": summarize(rows),
        "by_source": [
            {
                "source": source,
                **summarize([row for row in rows if row["source"] == source]),
            }
            for source in sources
        ],
    }


def score_real_auditor_handoff(
    *,
    sample_root: Path,
    handoff_dir: Path,
    auditor_outputs: Path,
    context_root: Path,
    expect_handoff_fingerprint: str | None = None,
    run_report_path: Path | None = None,
    fixed_auditor_outputs: Path | None = None,
    fixed_score_path: Path | None = None,
    fixed_run_report_path: Path | None = None,
    fixed_component_run_reports: list[Path] | None = None,
    score_report: Path | None = None,
) -> dict[str, Any]:
    """Score external outputs after rebuilding the public lock and opening private contexts."""
    fixed_pair = fixed_auditor_outputs is not None or fixed_score_path is not None
    if (fixed_auditor_outputs is None) != (fixed_score_path is None):
        raise ValueError("paired scoring requires both fixed outputs and fixed score")
    if not fixed_pair and (
        fixed_run_report_path is not None or fixed_component_run_reports
    ):
        raise ValueError("fixed provenance inputs require fixed outputs and fixed score")
    sample_root = _normalize_real_sample_root(sample_root)
    handoff_dir = handoff_dir.resolve()
    validation = validate_real_auditor_handoff(handoff_dir)
    if not validation["pass"]:
        raise ValueError(
            "real-auditor handoff validation failed: " + "; ".join(validation["issues"])
        )
    manifest = _load_json(handoff_dir / REAL_HANDOFF_MANIFEST)
    fingerprint = str(validation["handoff_fingerprint"])
    if expect_handoff_fingerprint is not None and expect_handoff_fingerprint != fingerprint:
        raise ValueError(
            "stale real-auditor handoff fingerprint: "
            f"current={fingerprint}, expected={expect_handoff_fingerprint}"
        )
    cap_policy = str(manifest.get("cap_policy") or "")
    try:
        seed = int(manifest["seed"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("real-auditor handoff has an invalid seed") from exc

    actual_batches = _load_real_handoff_batches(handoff_dir, manifest)
    expected_output_ids = {
        str(packet.get("packet_id") or "")
        for batch in actual_batches.values()
        for packet in batch.get("packets") or []
    }
    output_rows, outputs_sha256 = _read_external_auditor_jsonl(auditor_outputs.resolve())
    outputs_by_packet = {str(row["packet_id"]): row for row in output_rows}
    missing = sorted(expected_output_ids - set(outputs_by_packet))
    extra = sorted(set(outputs_by_packet) - expected_output_ids)
    if missing or extra:
        raise ValueError(
            "stale or mismatched external auditor outputs: "
            f"missing={missing[:8]}, extra={extra[:8]}"
        )
    run_provenance = (
        None
        if run_report_path is None
        else _validated_external_run_provenance(
            run_report_path=run_report_path.resolve(),
            auditor_outputs=auditor_outputs.resolve(),
            handoff_fingerprint=fingerprint,
            expected_packet_ids=expected_output_ids,
        )
    )

    expected_manifest, expected_batches, routes = _build_real_handoff_documents(
        sample_root=sample_root,
        cap_policy=cap_policy,
        seed=seed,
    )
    _assert_rebuilt_handoff_matches(
        handoff_dir=handoff_dir,
        manifest=manifest,
        expected_manifest=expected_manifest,
        expected_batches=expected_batches,
    )
    routes_by_packet = {
        str(route.handoff_packet["packet_id"]): route for route in routes
    }
    missing = sorted(set(routes_by_packet) - set(outputs_by_packet))
    extra = sorted(set(outputs_by_packet) - set(routes_by_packet))
    if missing or extra:
        raise ValueError(
            "stale or mismatched external auditor outputs: "
            f"missing={missing[:8]}, extra={extra[:8]}"
        )

    fixed_input = (
        None
        if not fixed_pair
        else _prepare_fixed_comparison_input(
            sample_root=sample_root,
            routes=routes,
            source_fingerprint=str(manifest["source_sample"]["handoff_fingerprint"]),
            aep_run_provenance=run_provenance,
            fixed_outputs=fixed_auditor_outputs.resolve(),
            fixed_score_path=fixed_score_path.resolve(),
            fixed_run_report=(
                None
                if fixed_run_report_path is None
                else fixed_run_report_path.resolve()
            ),
            fixed_component_run_reports=(
                None
                if not fixed_component_run_reports
                else [path.resolve() for path in fixed_component_run_reports]
            ),
        )
    )

    modules: dict[str, Any] = {}
    contexts_by_source: dict[str, dict[str, dict[str, Any]]] = {}
    context_blockers: list[dict[str, Any]] = []
    for source in SOURCES:
        source_routes = [route for route in routes if route.source == source.key]
        if not source_routes:
            continue
        module = _module(source)
        modules[source.key] = module
        required_ids = {
            str(route.fulltrace_packet["packet_id"]) for route in source_routes
        }
        if fixed_input is not None:
            required_ids.update(
                str(route.cap_packet["packet_id"]) for route in source_routes
            )
        contexts, blockers = _read_context_subset(
            _context_path(module, context_root.resolve()), required_ids
        )
        contexts_by_source[source.key] = contexts
        context_blockers.extend({"source": source.key, **blocker} for blocker in blockers)
    if context_blockers:
        raise ValueError(
            "stale or missing private scorer context: " + canonical_json(context_blockers)
        )

    all_items: list[dict[str, Any]] = []
    items_by_source: dict[str, list[dict[str, Any]]] = {}
    packets_by_source: dict[str, int] = {}
    interval_rows: list[dict[str, Any]] = []
    disclosure_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    fixed_items_by_source: dict[str, list[dict[str, Any]]] = {}
    fixed_packets_by_source: dict[str, int] = {}
    for packet_id in sorted(routes_by_packet):
        route = routes_by_packet[packet_id]
        source = route.source
        fulltrace_id = str(route.fulltrace_packet["packet_id"])
        context = contexts_by_source[source].get(fulltrace_id)
        if context is None:
            raise ValueError(f"stale private scorer routing for source {source}")
        fixed_packet_id: str | None = None
        fixed_context_row: dict[str, Any] | None = None
        if fixed_input is not None:
            fixed_packet_id = str(route.cap_packet["packet_id"])
            fixed_context_row = contexts_by_source[source].get(fixed_packet_id)
            if fixed_context_row is None:
                raise ValueError(f"stale fixed private scorer routing for source {source}")
            _assert_paired_private_ground_truth(
                source=source,
                fulltrace_context=context,
                fixed_context=fixed_context_row,
            )
        score_context = _score_context_for_handoff_packet(route=route, context=context)

        budget = disclosure_budget(route.cap_packet["public_view"])
        scored_measure = disclosure_measure(route.handoff_packet["public_view"])
        for dimension in ("canonical_view_bytes", "disclosed_evidence_leaf_count"):
            if scored_measure[dimension] > budget[dimension]:
                raise ValueError(
                    f"handoff public_view exceeds locked {dimension} cap during scoring"
                )
        disclosure_rows.append(
            {
                "source": source,
                "cap": budget,
                "query_aware": {
                    dimension: scored_measure[dimension]
                    for dimension in (
                        "canonical_view_bytes",
                        "disclosed_evidence_leaf_count",
                    )
                },
            }
        )
        module = modules[source]
        module.assert_public_packet(route.handoff_packet)
        packet_score = module.score_packet(outputs_by_packet[packet_id], score_context)
        if hasattr(packet_score, "valid") and not bool(packet_score.valid):
            errors = list(getattr(packet_score, "errors", []) or [])
            raise ValueError(f"external auditor output failed source scoring contract: {errors}")
        items = _score_items(packet_score)
        if len(items) != len(route.handoff_packet.get("audit_claims") or []):
            raise ValueError("source scorer returned a stale claim count")
        _validated_claim_items(items, packet=route.handoff_packet, label="AEP")
        packet_summary = _summarize_items(items, n_packets=1)
        interval_rows.append(
            {
                "source": source,
                "cluster": route.cluster_key,
                "response_rate": packet_summary["response_rate"],
                "supported_answer_rate": packet_summary["supported_answer_rate"],
                "selective_utility": packet_summary["selective_utility"],
                "overclaim_rate_all": packet_summary["overclaim_rate_all"],
            }
        )
        all_items.extend(items)
        items_by_source.setdefault(source, []).extend(items)
        packets_by_source[source] = packets_by_source.get(source, 0) + 1

        if fixed_input is not None:
            if fixed_packet_id is None or fixed_context_row is None:
                raise AssertionError("paired private context lock was not initialized")
            fixed_context = _score_context_for_fixed_packet(
                route=route, context=fixed_context_row
            )
            module.assert_public_packet(route.cap_packet)
            fixed_packet_score = module.score_packet(
                fixed_input.rows_by_packet[fixed_packet_id], fixed_context
            )
            if hasattr(fixed_packet_score, "valid") and not bool(
                fixed_packet_score.valid
            ):
                errors = list(getattr(fixed_packet_score, "errors", []) or [])
                raise ValueError(
                    f"fixed auditor output failed source scoring contract: {errors}"
                )
            fixed_items = _score_items(fixed_packet_score)
            paired_rows.extend(
                _paired_unit_rows(
                    route=route,
                    aep_items=items,
                    fixed_items=fixed_items,
                )
            )
            fixed_items_by_source.setdefault(source, []).extend(fixed_items)
            fixed_packets_by_source[source] = (
                fixed_packets_by_source.get(source, 0) + 1
            )

    interval_metrics = (
        "response_rate",
        "supported_answer_rate",
        "selective_utility",
        "overclaim_rate_all",
    )
    clustered_intervals = {
        metric: stratified_clustered_mean_interval(
            interval_rows,
            source_key="source",
            cluster_key="cluster",
            value_key=metric,
            n_resamples=10_000,
            confidence=0.95,
            seed=seed,
        ).to_dict()
        for metric in interval_metrics
    }
    overall = _summarize_items(all_items, n_packets=len(routes))
    by_source = [
        {
            "source": source.key,
            **_summarize_items(
                items_by_source.get(source.key, []),
                n_packets=packets_by_source.get(source.key, 0),
            ),
        }
        for source in SOURCES
        if source.key in packets_by_source
    ]
    paired_vs_fixed = None
    if fixed_input is not None:
        _validate_fixed_rescore_against_score(
            fixed_input,
            items_by_source=fixed_items_by_source,
            packets_by_source=fixed_packets_by_source,
        )
        paired_vs_fixed = _build_paired_vs_fixed(
            rows=paired_rows,
            fixed_input=fixed_input,
            aep_handoff_fingerprint=fingerprint,
            source_sample_fingerprint=str(
                manifest["source_sample"]["handoff_fingerprint"]
            ),
            aep_outputs_sha256=outputs_sha256,
            aep_run_provenance=run_provenance,
        )
    report = {
        "schema_version": REAL_SCORE_SCHEMA_VERSION,
        "status": "complete",
        "handoff_fingerprint": fingerprint,
        "source_sample_fingerprint": manifest["source_sample"]["handoff_fingerprint"],
        "auditor_outputs_sha256": outputs_sha256,
        "auditor_run_provenance": run_provenance,
        "cap_policy": cap_policy,
        "disclosure_policy": manifest["disclosure_policy"],
        "counts": {
            "sources": len(packets_by_source),
            "packets": len(routes),
            "claims": len(all_items),
        },
        "metrics": overall,
        "by_source": by_source,
        "overclaim": {
            "rate_all_claims": overall["overclaim_rate_all"],
            "rate_answered_claims": overall["overclaim_rate_answered"],
        },
        "disclosure": _aggregate_cap_disclosure(disclosure_rows),
        "clustered_equal_source_intervals": clustered_intervals,
        "routing_lock": {
            "public_handoff_rebuilt_exactly": True,
            "public_views_rebound_to_fulltrace_context": True,
            "routes_reconstructed": len(routes),
            "private_contexts_aligned": len(routes),
        },
        "scoring_boundary": {
            "private_context_loaded_only_after_public_handoff_and_output_validation": True,
            "per_claim_private_rows_published": False,
            "private_context_values_serialized": False,
            "context_root_path_serialized": False,
            "external_model_called_by_scorer": False,
            "external_run_report_validated": run_provenance is not None,
        },
    }
    if paired_vs_fixed is not None:
        report["paired_vs_fixed"] = paired_vs_fixed
    destination = (
        handoff_dir / REAL_SCORE_REPORT
        if score_report is None
        else score_report.resolve()
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(_document_bytes(report))
    return report


def score_frozen_public_phase(
    public_doc: dict[str, Any], runtime: list[RuntimeComparison], context_root: Path
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Final scoring boundary. Private rows are not opened before this call."""
    blockers: list[dict[str, Any]] = []
    contexts_by_source: dict[str, dict[str, dict[str, Any]]] = {}
    modules: dict[str, Any] = {}
    for source in SOURCES:
        module = _module(source)
        modules[source.key] = module
        required_ids = {
            packet_id
            for row in runtime
            if row.source == source.key
            for packet_id in (row.fixed_packet["packet_id"], row.fulltrace_packet["packet_id"])
        }
        contexts, context_blockers = _read_context_subset(_context_path(module, context_root), required_ids)
        contexts_by_source[source.key] = contexts
        blockers.extend({"source": source.key, **blocker} for blocker in context_blockers)
    if blockers:
        return None, blockers

    # Opaque node ids are regenerated by the source materializer. Rebind each
    # private id map to the exact fingerprinted packet before any score call.
    aligned_contexts_by_source: dict[str, dict[str, dict[str, Any]]] = {}
    for source in SOURCES:
        packet_by_id: dict[str, dict[str, Any]] = {}
        for row in runtime:
            if row.source != source.key:
                continue
            for packet in (row.fixed_packet, row.fulltrace_packet):
                packet_id = str(packet["packet_id"])
                previous = packet_by_id.get(packet_id)
                if previous is not None and canonical_json(previous) != canonical_json(packet):
                    blockers.append(
                        _score_blocker(
                            "conflicting_committed_packet_for_context",
                            source=source.key,
                            packet_id=packet_id,
                        )
                    )
                packet_by_id[packet_id] = packet

        aligned_contexts: dict[str, dict[str, Any]] = {}
        for packet_id, packet in sorted(packet_by_id.items()):
            context = contexts_by_source[source.key][packet_id]
            if canonical_json(_public_claim_contract(packet)) != canonical_json(_private_claim_contract(context)):
                blockers.append(
                    _score_blocker(
                        "private_context_public_claim_contract_mismatch",
                        source=source.key,
                        packet_id=packet_id,
                    )
                )
                continue
            aligned, alignment_issue = _align_context_to_committed_packet(context, packet)
            if alignment_issue:
                blockers.append(
                    _score_blocker(
                        "committed_context_alignment_failed",
                        source=source.key,
                        packet_id=packet_id,
                        detail=alignment_issue,
                    )
                )
                continue
            assert aligned is not None
            aligned_contexts[packet_id] = aligned
        aligned_contexts_by_source[source.key] = aligned_contexts
    if blockers:
        return None, blockers

    scored_rows: list[dict[str, Any]] = []
    aggregate_items: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    all_fixed_items: list[dict[str, Any]] = []
    all_aep_items: list[dict[str, Any]] = []
    for row in runtime:
        module = modules[row.source]
        contexts = aligned_contexts_by_source[row.source]

        fixed_output = _audit_row(module, row.fixed_packet)
        fixed_score = module.score_packet(fixed_output, contexts[row.fixed_packet["packet_id"]])
        fixed_items = _score_items(fixed_score)

        aep_packet = copy.deepcopy(row.fulltrace_packet)
        aep_packet_id = f"{row.fulltrace_packet['packet_id']}__AEPBridgeCap_{row.fixed_policy}"
        aep_policy = f"ScenarioFirstAEP@{row.fixed_policy}"
        aep_packet["packet_id"] = aep_packet_id
        aep_packet["disclosure_policy"] = aep_policy
        aep_packet["public_view"] = row.selection.view
        module.assert_public_packet(aep_packet)

        aep_context = copy.deepcopy(contexts[row.fulltrace_packet["packet_id"]])
        aep_context["packet_id"] = aep_packet_id
        aep_context["policy"] = aep_policy
        aep_context["public_policy"] = aep_policy
        aep_context["public_order"] = "none"
        aep_context["public_view"] = row.selection.view
        aep_output = _audit_row(module, aep_packet)
        aep_score = module.score_packet(aep_output, aep_context)
        aep_items = _score_items(aep_score)

        pair = _comparison_summary(fixed_items, aep_items, n_packets=1)
        scored_rows.append(
            {
                "source": row.source,
                "source_batch_index": row.source_batch_index,
                "fixed_policy": row.fixed_policy,
                "fixed_packet_id": row.fixed_packet["packet_id"],
                "fulltrace_packet_id": row.fulltrace_packet["packet_id"],
                "selected_view_sha256": canonical_sha256(row.selection.view),
                "fixed_disclosure": disclosure_measure(row.fixed_packet["public_view"]),
                "query_aware_disclosure": row.selection.disclosure,
                "reference_answerable_claim_ids": list(row.selection.reference_answerable_claim_ids),
                "scores": pair,
            }
        )
        bucket = aggregate_items.setdefault(
            (row.source, row.fixed_policy), {"fixed": [], "aep": []}
        )
        bucket["fixed"].extend(fixed_items)
        bucket["aep"].extend(aep_items)
        all_fixed_items.extend(fixed_items)
        all_aep_items.extend(aep_items)

    by_source_policy = []
    for source in SOURCES:
        for policy in POLICY_ORDER:
            bucket = aggregate_items.get((source.key, policy), {"fixed": [], "aep": []})
            by_source_policy.append(
                {
                    "source": source.key,
                    "fixed_policy": policy,
                    **_comparison_summary(bucket["fixed"], bucket["aep"], n_packets=3),
                }
            )

    by_policy = []
    for policy in POLICY_ORDER:
        fixed_items = [
            item
            for source in SOURCES
            for item in aggregate_items.get((source.key, policy), {"fixed": []})["fixed"]
        ]
        aep_items = [
            item
            for source in SOURCES
            for item in aggregate_items.get((source.key, policy), {"aep": []})["aep"]
        ]
        by_policy.append(
            {
                "fixed_policy": policy,
                **_comparison_summary(fixed_items, aep_items, n_packets=9),
            }
        )

    cluster_rows = [
        {
            "source": row["source"],
            "cluster": f"{row['source']}:{row['source_batch_index']}",
            "response_rate_delta": row["scores"]["delta_aep_minus_fixed"]["response_rate"],
            "selective_utility_delta": row["scores"]["delta_aep_minus_fixed"]["selective_utility"],
        }
        for row in scored_rows
    ]
    clustered_uncertainty = {
        metric: stratified_clustered_mean_interval(
            cluster_rows,
            source_key="source",
            cluster_key="cluster",
            value_key=metric,
            n_resamples=10_000,
            confidence=0.95,
            seed=7,
        ).to_dict()
        for metric in ("response_rate_delta", "selective_utility_delta")
    }

    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "handoff_fingerprint": public_doc["handoff"]["recorded_fingerprint"],
        "public_selection_manifest_sha256": canonical_sha256(public_doc),
        "reference_generator": REFERENCE_GENERATOR_ID,
        "scoring_boundary": {
            "private_contexts_used_only_in_final_scoring": True,
            "opaque_ids_fail_closed_rebound_to_fingerprinted_public_packets": True,
            "context_alignment_public_anchors": ["node.kind", "node.turn_idx", "normalized public node"],
            "existing_source_rule_auditors_used": True,
            "existing_source_score_packet_functions_used": True,
            "private_context_values_serialized_to_artifacts": False,
            "context_root_path_serialized": False,
            "external_model_called": False,
        },
        "counts": public_doc["counts"],
        "overall_repeated_cap_evaluations": _comparison_summary(
            all_fixed_items, all_aep_items, n_packets=len(runtime)
        ),
        "by_policy": by_policy,
        "by_source_policy": by_source_policy,
        "clustered_equal_source_uncertainty": clustered_uncertainty,
        "comparisons": scored_rows,
        "limitations": list(LIMITATIONS),
        "blockers": [],
    }
    return report, []


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def markdown_report(report: dict[str, Any]) -> str:
    overall = report["overall_repeated_cap_evaluations"]
    lines = [
        "# Scenario-First AEP Bridge",
        "",
        "Status: complete deterministic reference experiment. No external model was called.",
        "",
        f"Committed handoff fingerprint: `{report['handoff_fingerprint']}`",
        "",
        "The query-aware selector is constrained per case to no more canonical view bytes and no more "
        "disclosed evidence leaves than the paired committed fixed view.",
        "",
        "## Aggregate",
        "",
        "| View | Packet-cap evaluations | Claims | Response rate | Selective utility | Overclaim/all |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in (("Committed fixed views", "fixed"), ("Query-aware reference", "query_aware_aep")):
        summary = overall[key]
        lines.append(
            "| "
            + " | ".join(
                [
                    label,
                    str(summary["n_packets"]),
                    str(summary["n_claims"]),
                    _fmt(summary["response_rate"]),
                    _fmt(summary["selective_utility"]),
                    _fmt(summary["overclaim_rate_all"]),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Matched Caps",
            "",
            "| Source | Fixed cap | Fixed response | AEP response | Fixed utility | AEP utility |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in report["by_source_policy"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["source"],
                    row["fixed_policy"],
                    _fmt(row["fixed"]["response_rate"]),
                    _fmt(row["query_aware_aep"]["response_rate"]),
                    _fmt(row["fixed"]["selective_utility"]),
                    _fmt(row["query_aware_aep"]["selective_utility"]),
                ]
            )
            + " |"
        )

    lines.extend(["", "## Clustered Equal-Source Delta", ""])
    lines.append("| Metric | Estimate | 95% interval | Sources | Clusters |")
    lines.append("|---|---:|---:|---:|---:|")
    for metric, interval in report["clustered_equal_source_uncertainty"].items():
        lines.append(
            f"| {metric} | {_fmt(interval['estimate'])} | "
            f"[{_fmt(interval['lower'])}, {_fmt(interval['upper'])}] | "
            f"{interval['n_sources']} | {sum(interval['clusters_by_source'].values())} |"
        )

    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {limitation}" for limitation in report["limitations"])
    return "\n".join(lines) + "\n"


def write_artifacts(
    output_dir: Path,
    public_doc: dict[str, Any],
    report: dict[str, Any] | None,
    blockers: list[dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "public_selection_manifest.json").write_text(json_dumps(public_doc) + "\n")
    blocker_doc = {
        "schema_version": SCHEMA_VERSION,
        "status": "blocked" if blockers else "clear",
        "handoff_fingerprint": public_doc.get("handoff", {}).get("recorded_fingerprint"),
        "blockers": blockers,
    }
    (output_dir / "blocker_report.json").write_text(json_dumps(blocker_doc) + "\n")
    if report is not None:
        (output_dir / "report.json").write_text(json_dumps(report) + "\n")
        (output_dir / "report.md").write_text(markdown_report(report))


def run(*, context_root: Path, output_dir: Path = DEFAULT_OUT, public_only: bool = False) -> dict[str, Any]:
    public_doc, runtime = build_public_phase()
    blockers = list(public_doc["blockers"])
    report: dict[str, Any] | None = None
    if not blockers and not public_only:
        report, scoring_blockers = score_frozen_public_phase(public_doc, runtime, context_root)
        blockers.extend(scoring_blockers)
    write_artifacts(output_dir, public_doc, report, blockers)
    return {
        "status": "blocked" if blockers else ("public_only_complete" if public_only else "complete"),
        "handoff_fingerprint": public_doc["handoff"]["recorded_fingerprint"],
        "public_selection_manifest": str(output_dir / "public_selection_manifest.json"),
        "report": str(output_dir / "report.json") if report is not None else None,
        "blocker_report": str(output_dir / "blocker_report.json"),
        "blockers": blockers,
        "external_model_called": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-root",
        type=Path,
        help=(
            "paired scaled sample root containing ai_auditor_public/manifest.json; when set, "
            "generate or score the independent real-auditor handoff"
        ),
    )
    parser.add_argument(
        "--private-context-root",
        type=Path,
        default=ROOT,
        help="repository root containing the three known gitignored scoring-context JSONL files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            f"artifact destination (legacy default: {DEFAULT_OUT}; "
            f"scaled default: {DEFAULT_REAL_OUT})"
        ),
    )
    parser.add_argument(
        "--cap-policy",
        choices=POLICY_ORDER,
        default=DEFAULT_REAL_CAP_POLICY,
        help="pre-registered fixed-view cap for scaled handoff generation",
    )
    parser.add_argument(
        "--handoff-seed",
        type=int,
        default=DEFAULT_REAL_HANDOFF_SEED,
        help="deterministic opaque-id seed recorded at aggregate manifest level",
    )
    parser.add_argument(
        "--score-auditor-jsonl",
        type=Path,
        help="score external JSONL against an existing scaled handoff in --output-dir",
    )
    parser.add_argument(
        "--expect-handoff-fingerprint",
        help="fail scoring unless the scaled handoff has this fingerprint",
    )
    parser.add_argument(
        "--run-report",
        type=Path,
        help="optional external harness run_report.json to bind model and execution provenance",
    )
    parser.add_argument(
        "--fixed-auditor-jsonl",
        type=Path,
        help=(
            "optional fixed-view merged JSONL; must be paired with --fixed-score and "
            "contain the locked 90-row selected run or 210-row validated composite"
        ),
    )
    parser.add_argument(
        "--fixed-score",
        type=Path,
        help="optional complete fixed-view score JSON paired with --fixed-auditor-jsonl",
    )
    parser.add_argument(
        "--fixed-run-report",
        type=Path,
        help="optional selected-run provenance override for the fixed 90-row score",
    )
    parser.add_argument(
        "--fixed-component-run-report",
        action="append",
        default=[],
        type=Path,
        help="repeatable component run report override for a validated 210-row composite",
    )
    parser.add_argument(
        "--score-report",
        type=Path,
        help="optional aggregate-only scaled scoring report destination",
    )
    parser.add_argument(
        "--public-only",
        action="store_true",
        help="freeze deterministic public selections without opening private scoring contexts",
    )
    parser.add_argument("--json", action="store_true", help="print the complete run result")
    args = parser.parse_args(argv)

    if (args.fixed_auditor_jsonl is None) != (args.fixed_score is None):
        parser.error("--fixed-auditor-jsonl and --fixed-score must be provided together")
    if (
        args.fixed_auditor_jsonl is not None
        or args.fixed_score is not None
        or args.fixed_run_report is not None
        or args.fixed_component_run_report
    ) and args.score_auditor_jsonl is None:
        parser.error("fixed comparison options require --score-auditor-jsonl")

    if args.sample_root is not None:
        output_dir = (args.output_dir or DEFAULT_REAL_OUT).resolve()
        if args.score_auditor_jsonl is not None:
            if args.public_only:
                parser.error("--public-only cannot be combined with --score-auditor-jsonl")
            report = score_real_auditor_handoff(
                sample_root=args.sample_root.resolve(),
                handoff_dir=output_dir,
                auditor_outputs=args.score_auditor_jsonl.resolve(),
                context_root=args.private_context_root.resolve(),
                expect_handoff_fingerprint=args.expect_handoff_fingerprint,
                run_report_path=(
                    None if args.run_report is None else args.run_report.resolve()
                ),
                fixed_auditor_outputs=(
                    None
                    if args.fixed_auditor_jsonl is None
                    else args.fixed_auditor_jsonl.resolve()
                ),
                fixed_score_path=(
                    None if args.fixed_score is None else args.fixed_score.resolve()
                ),
                fixed_run_report_path=(
                    None
                    if args.fixed_run_report is None
                    else args.fixed_run_report.resolve()
                ),
                fixed_component_run_reports=[
                    path.resolve() for path in args.fixed_component_run_report
                ],
                score_report=(
                    None if args.score_report is None else args.score_report.resolve()
                ),
            )
            destination = (
                output_dir / REAL_SCORE_REPORT
                if args.score_report is None
                else args.score_report.resolve()
            )
            result = {
                "status": report["status"],
                "handoff_fingerprint": report["handoff_fingerprint"],
                "score_report": str(destination),
                "counts": report["counts"],
                "external_model_called": False,
            }
        else:
            result = generate_real_auditor_handoff(
                sample_root=args.sample_root.resolve(),
                output_dir=output_dir,
                cap_policy=args.cap_policy,
                seed=args.handoff_seed,
            )
        print(json_dumps(result))
        return 0

    if args.score_auditor_jsonl is not None:
        parser.error("--score-auditor-jsonl requires --sample-root")
    if (
        args.expect_handoff_fingerprint is not None
        or args.run_report is not None
        or args.fixed_auditor_jsonl is not None
        or args.fixed_score is not None
        or args.fixed_run_report is not None
        or args.fixed_component_run_report
        or args.score_report is not None
    ):
        parser.error("scaled scoring options require --sample-root")
    output_dir = (args.output_dir or DEFAULT_OUT).resolve()
    result = run(
        context_root=args.private_context_root.resolve(),
        output_dir=output_dir,
        public_only=args.public_only,
    )
    print(json_dumps(result) if args.json else json_dumps({key: value for key, value in result.items() if key != "blockers"}))
    return 0 if result["status"] != "blocked" else 2


if __name__ == "__main__":
    raise SystemExit(main())
