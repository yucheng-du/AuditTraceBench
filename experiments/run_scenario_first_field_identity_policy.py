#!/usr/bin/env python3
"""Evaluate FieldIdentityLinkage as a read-only scenario-first sidecar.

The experiment derives each new view from an existing FullTrace public packet,
keeps its opaque graph identifiers unchanged, copies the matching private scorer
context only in memory, and invokes the source's existing rule auditor/scorer.
Only aggregate results are written.  No adapter preparation or trace
materialization entry point is used.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench import view as V
from audittracebench.scenario_first.aep_bridge_reference import disclosure_measure
from audittracebench.scenario_first.metrics import (
    LEGACY_METRIC_ALIASES,
    ClaimMetric,
    aggregate_claim_metrics,
)
from audittracebench.scenario_first.packet_accounting import account_packets


SCHEMA_VERSION = "scenario_first_field_identity_policy_v0.1"
UTILITY_ALPHA = 0.5
FIELD_POLICY = "FieldIdentityLinkage"
FULL_TRACE = "FullTrace"
LEGACY_HASH = "HashIdentity"
COMPARISON_POLICIES = (FULL_TRACE, LEGACY_HASH, FIELD_POLICY)
LEGACY_LADDER = (
    "FullTrace",
    "MetadataOnly",
    "HashIdentity",
    "CommitmentContent",
    "PointerContent",
    "RedactContent",
    "RedactAll",
)
CANONICAL_METRICS = (
    "response_rate",
    "supported_answer_rate",
    "selective_accuracy",
    "abstention_accuracy",
    "overclaim_rate_answered",
    "overclaim_rate_all",
    "selective_utility",
    "utility_alpha",
)
REPORT_PATH = (
    ROOT
    / "artifacts/scenario_first/field_identity_policy/aggregate_report.json"
)


@dataclass(frozen=True)
class SourceConfig:
    key: str
    module_name: str
    artifact_dir: str

    @property
    def root(self) -> Path:
        return ROOT / "artifacts/scenario_first" / self.artifact_dir

    def batch_path(self, policy: str) -> Path:
        return self.root / "ai_auditor_public/batches/by_policy" / f"{policy}.json"

    @property
    def contexts_path(self) -> Path:
        return self.root / "ai_auditor_private/scoring_contexts.jsonl"

    @property
    def curve_path(self) -> Path:
        return self.root / "pilot_curve.json"


SOURCES = (
    SourceConfig(
        "tau_airline",
        "audittracebench.scenario_first.tau_airline",
        "tau_airline",
    ),
    SourceConfig(
        "tau_non_airline",
        "audittracebench.scenario_first.tau_non_airline",
        "tau_non_airline_sample",
    ),
    SourceConfig(
        "privacylens",
        "audittracebench.scenario_first.privacylens",
        "privacylens",
    ),
    SourceConfig(
        "trail",
        "audittracebench.scenario_first.trail",
        "trail_otel",
    ),
    SourceConfig(
        "excytin",
        "audittracebench.scenario_first.excytin",
        "excytin_incident_response",
    ),
    SourceConfig(
        "mantra",
        "audittracebench.scenario_first.mantra",
        "mantra",
    ),
)


class SourceContractError(RuntimeError):
    """A source cannot be evaluated without changing its established interface."""

    def __init__(self, code: str, stage: str):
        super().__init__(code)
        self.code = code
        self.stage = stage


@dataclass
class PolicyRun:
    policy: str
    packet_count: int
    claims: list[ClaimMetric]
    disclosure: dict[str, Any]

    def public_summary(self) -> dict[str, Any]:
        return summarize_claim_metrics(
            self.claims,
            packet_count=self.packet_count,
            disclosure=self.disclosure,
        )


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise SourceContractError("context_row_not_object", "load_contexts")
        rows.append(row)
    return rows


def protected_artifact_paths() -> tuple[Path, ...]:
    """Existing natural/7-view inputs that this sidecar promises not to write."""
    paths: list[Path] = []
    for source in SOURCES:
        paths.extend(source.batch_path(policy) for policy in LEGACY_LADDER)
        paths.extend(
            (
                source.contexts_path,
                source.curve_path,
                source.root / "scenario_cases.json",
            )
        )
    return tuple(path for path in paths if path.exists())


def _validate_policy_contract() -> V.MinimizationPolicy:
    legacy = V.hash_identity()
    expected_legacy = {
        ("call", "arguments"): V.T.SALTED_HASH,
        ("result", "output"): V.T.SALTED_HASH,
    }
    if legacy.name != LEGACY_HASH or legacy.field_overrides != expected_legacy:
        raise SourceContractError("legacy_hash_identity_semantics_changed", "policy_contract")

    policy = V.field_identity_linkage()
    if policy.name != FIELD_POLICY:
        raise SourceContractError("field_identity_policy_name_mismatch", "policy_contract")
    if not callable(getattr(V, "_apply_recursive", None)):
        raise SourceContractError("recursive_field_transform_unavailable", "policy_contract")
    if ("call", "arguments") in policy.field_overrides:
        raise SourceContractError("field_identity_regressed_to_whole_arguments", "policy_contract")
    if ("result", "output") in policy.field_overrides:
        raise SourceContractError("field_identity_regressed_to_whole_output", "policy_contract")
    return policy


def _field_secret(policy_name: str, source_key: str, packet_index: int) -> bytes:
    if policy_name == LEGACY_HASH:
        seed = f"{SCHEMA_VERSION}\0legacy-hash-experiment-scope".encode("utf-8")
    else:
        seed = (
            f"{SCHEMA_VERSION}\0field-identity-per-view\0{source_key}\0{packet_index}"
        ).encode("utf-8")
    return hashlib.sha256(seed).digest()


def _opaque_scaffold(graph: Mapping[str, Any]) -> tuple[Any, ...]:
    nodes = graph.get("nodes")
    edges = graph.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise SourceContractError("public_view_graph_shape_mismatch", "derive_view")
    return (
        graph.get("trace_id"),
        graph.get("task_id"),
        tuple(node.get("node_id") for node in nodes if isinstance(node, dict)),
        _canonical_json(edges),
    )


def _count_hash_markers(value: Any) -> int:
    if isinstance(value, dict):
        if set(value) == {"_hash"}:
            return 1
        return sum(_count_hash_markers(child) for child in value.values())
    if isinstance(value, list):
        return sum(_count_hash_markers(child) for child in value)
    return 0


def _derive_policy_view(
    public_view: Mapping[str, Any],
    *,
    source_key: str,
    packet_index: int,
    policy: V.MinimizationPolicy,
) -> tuple[dict[str, Any], int]:
    """Apply one policy with an explicit key and no opaque-id materialization."""
    graph = copy.deepcopy(dict(public_view))
    before_scaffold = _opaque_scaffold(graph)
    before_markers = _count_hash_markers(graph)
    secret = _field_secret(policy.name, source_key, packet_index)

    for node in graph["nodes"]:
        if not isinstance(node, dict):
            raise SourceContractError("public_view_node_not_object", "derive_view")
        kind = node.get("kind")
        for field_name in V.NODE_FIELDS.get(kind, ()):
            if field_name not in node:
                continue
            leaf_transforms = policy.leaf_transforms(kind, field_name)
            transform = policy.field_transform(kind, field_name)
            node_id = str(node.get("node_id") or "")
            ptr_id = f"sidecar::{node_id}::{field_name}"
            field_context = f"sidecar::{node_id}::{field_name}"
            if leaf_transforms:
                node[field_name] = V._apply_recursive(
                    node[field_name],
                    fallback=transform,
                    overrides=leaf_transforms,
                    field_secret=secret,
                    ptr_id=ptr_id,
                    field_context=field_context,
                )
            elif transform != V.T.KEEP_RAW:
                node[field_name] = V.apply_field(
                    transform,
                    node[field_name],
                    field_secret=secret,
                    ptr_id=ptr_id,
                    field_context=field_context,
                )

    if _opaque_scaffold(graph) != before_scaffold:
        raise SourceContractError("opaque_scaffold_changed", "derive_view")
    V.assert_firewall(graph)
    return graph, _count_hash_markers(graph) - before_markers


def derive_field_identity_view(
    public_view: Mapping[str, Any],
    *,
    source_key: str,
    packet_index: int,
    policy: V.MinimizationPolicy | None = None,
) -> tuple[dict[str, Any], int]:
    """Apply the new leaf policy without re-keying any existing opaque identifier."""
    selected = policy or _validate_policy_contract()
    if selected.name != FIELD_POLICY:
        raise SourceContractError("field_identity_policy_required", "derive_view")
    return _derive_policy_view(
        public_view,
        source_key=source_key,
        packet_index=packet_index,
        policy=selected,
    )


def _packet_list(batch: Any) -> list[dict[str, Any]]:
    if not isinstance(batch, dict) or not isinstance(batch.get("packets"), list):
        raise SourceContractError("public_batch_shape_mismatch", "load_packets")
    packets = batch["packets"]
    if not packets or any(not isinstance(packet, dict) for packet in packets):
        raise SourceContractError("public_batch_packet_shape_mismatch", "load_packets")
    return packets


def _contexts_by_id(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    contexts: dict[str, dict[str, Any]] = {}
    for row in rows:
        packet_id = row.get("packet_id")
        if not isinstance(packet_id, str) or not packet_id:
            raise SourceContractError("context_packet_id_missing", "load_contexts")
        if packet_id in contexts:
            raise SourceContractError("duplicate_context_packet_id", "load_contexts")
        contexts[packet_id] = row
    return contexts


def _case_keys(packets: Iterable[dict[str, Any]], policy: str) -> set[str]:
    suffix = f"__{policy}"
    keys: set[str] = set()
    for packet in packets:
        packet_id = packet.get("packet_id")
        if not isinstance(packet_id, str) or not packet_id.endswith(suffix):
            raise SourceContractError("packet_id_policy_suffix_mismatch", "match_packets")
        keys.add(packet_id[: -len(suffix)])
    return keys


def _with_policy(packet: dict[str, Any], policy: str) -> None:
    fields = [field for field in ("disclosure_policy", "policy") if field in packet]
    if not fields:
        raise SourceContractError("packet_policy_field_missing", "derive_packet")
    for field in fields:
        packet[field] = policy


def _derive_packet_and_context(
    packet: dict[str, Any],
    context: dict[str, Any],
    *,
    source_key: str,
    packet_index: int,
    policy: V.MinimizationPolicy,
) -> tuple[dict[str, Any], dict[str, Any], int]:
    original_id = packet.get("packet_id")
    if not isinstance(original_id, str) or not original_id:
        raise SourceContractError("packet_id_missing", "derive_packet")
    if context.get("packet_id") != original_id:
        raise SourceContractError("fulltrace_context_mismatch", "derive_packet")

    derived = copy.deepcopy(packet)
    graph, token_count = _derive_policy_view(
        packet.get("public_view") or {},
        source_key=source_key,
        packet_index=packet_index,
        policy=policy,
    )
    fulltrace_suffix = f"__{FULL_TRACE}"
    if not original_id.endswith(fulltrace_suffix):
        raise SourceContractError("fulltrace_packet_id_suffix_mismatch", "derive_packet")
    derived_id = f"{original_id[:-len(fulltrace_suffix)]}__{policy.name}"
    derived["packet_id"] = derived_id
    _with_policy(derived, policy.name)
    derived["public_view"] = graph
    if "disclosure" in derived:
        derived["disclosure"] = V.disclosure(
            V.PublicView(graph=graph, policy=policy.name, order=policy.order.value)
        )

    derived_context = copy.deepcopy(context)
    derived_context["packet_id"] = derived_id
    derived_context["policy"] = policy.name
    if "public_policy" in derived_context:
        derived_context["public_policy"] = policy.name
    if "public_order" in derived_context:
        derived_context["public_order"] = policy.order.value
    derived_context["public_view"] = graph
    return derived, derived_context, token_count


def _audit_row(module: Any, packet: dict[str, Any]) -> dict[str, Any]:
    output = module.audit_packet(packet)
    if isinstance(output, dict) and output.get("packet_id") and output.get("output"):
        return output
    if not isinstance(output, dict):
        raise SourceContractError("rule_auditor_output_shape_mismatch", "audit_packet")
    return {"packet_id": packet["packet_id"], "output": output}


def _score_claim_metrics(score: Any) -> list[ClaimMetric]:
    if isinstance(score, dict):
        rows = score.get("scores")
        if not isinstance(rows, list):
            raise SourceContractError("dict_scorer_shape_mismatch", "score_packet")
        normalized: list[ClaimMetric] = []
        for row in rows:
            if not isinstance(row, dict):
                raise SourceContractError("dict_claim_score_shape_mismatch", "score_packet")
            predicted = row.get("predicted_verdict")
            expected = row.get("expected_verdict")
            answered = predicted is not None and predicted != "unknown"
            correct_abstention = predicted == "unknown" and expected == "unknown"
            supported_answer = (
                answered
                and predicted == "verified"
                and expected == "verified"
                and float(row.get("credit") or 0.0) == 1.0
            )
            normalized.append(
                ClaimMetric(
                    answered=answered,
                    accuracy_credit=(
                        float(row.get("credit") or 0.0)
                        if answered
                        else float(correct_abstention)
                    ),
                    overclaim=answered and not supported_answer,
                )
            )
        return normalized

    valid = getattr(score, "valid", True)
    errors = getattr(score, "errors", [])
    if valid is not True or errors:
        raise SourceContractError("scorer_marked_packet_invalid", "score_packet")

    common_rows = getattr(score, "claim_scores", None)
    if common_rows is not None:
        if not isinstance(common_rows, list):
            raise SourceContractError("claim_scores_shape_mismatch", "score_packet")
        return [
            ClaimMetric(
                answered=bool(row.answered),
                accuracy_credit=float(row.credit),
                overclaim=bool(getattr(row, "unsupported", False)),
            )
            for row in common_rows
        ]

    trail_rows = getattr(score, "scores", None)
    if trail_rows is not None:
        if not isinstance(trail_rows, list):
            raise SourceContractError("scores_shape_mismatch", "score_packet")
        normalized = []
        for row in trail_rows:
            answered = row.predicted_verdict != "unknown"
            normalized.append(
                ClaimMetric(
                    answered=answered,
                    accuracy_credit=float(row.credit) if answered else float(row.correct),
                    overclaim=answered and not bool(row.evidence_supported),
                )
            )
        return normalized

    raise SourceContractError("unknown_scorer_shape", "score_packet")


def _score_packets(
    source: SourceConfig,
    module: Any,
    policy: str,
    packets: list[dict[str, Any]],
    contexts: Mapping[str, dict[str, Any]],
) -> PolicyRun:
    claims: list[ClaimMetric] = []
    for packet in packets:
        packet_id = packet.get("packet_id")
        if not isinstance(packet_id, str) or packet_id not in contexts:
            raise SourceContractError("matching_context_missing", "score_packet")
        module.assert_public_packet(packet)
        row = _audit_row(module, packet)
        score = module.score_packet(row, copy.deepcopy(contexts[packet_id]))
        claims.extend(_score_claim_metrics(score))
    return PolicyRun(
        policy=policy,
        packet_count=len(packets),
        claims=claims,
        disclosure=_disclosure_summary(packets),
    )


def _ratio(numerator: int | float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _disclosure_summary(packets: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    packet_rows = list(packets)
    accounting = account_packets(packet_rows)
    measures = [disclosure_measure(packet["public_view"]) for packet in packet_rows]
    packet_count = len(packet_rows)
    packet_bytes = int(accounting["whole_packet"]["bytes"])
    marginal_bytes = int(accounting["marginal_evidence_disclosure"]["bytes"])
    view_bytes = sum(int(row["canonical_view_bytes"]) for row in measures)
    evidence_leaves = sum(int(row["disclosed_evidence_leaf_count"]) for row in measures)
    visible_leaves = sum(int(row["auditor_visible_leaf_count"]) for row in measures)
    return {
        "canonical_packet_bytes": {
            "total": packet_bytes,
            "mean_per_packet": _ratio(packet_bytes, packet_count),
        },
        "canonical_marginal_evidence_bytes": {
            "total": marginal_bytes,
            "mean_per_packet": _ratio(marginal_bytes, packet_count),
        },
        "canonical_public_view_bytes": {
            "total": view_bytes,
            "mean_per_packet": _ratio(view_bytes, packet_count),
        },
        "disclosed_evidence_leaves": {
            "total": evidence_leaves,
            "mean_per_packet": _ratio(evidence_leaves, packet_count),
        },
        "auditor_visible_evidence_leaves": {
            "total": visible_leaves,
            "mean_per_packet": _ratio(visible_leaves, packet_count),
        },
    }


def summarize_claim_metrics(
    claims: Iterable[ClaimMetric],
    *,
    packet_count: int,
    disclosure: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows = list(claims)
    metrics = aggregate_claim_metrics(rows, utility_alpha=UTILITY_ALPHA)
    return {
        "n_packets": packet_count,
        "n_claims": len(rows),
        "canonical_metrics": {name: metrics[name] for name in CANONICAL_METRICS},
        "legacy_compatibility_aliases": {
            name: metrics[name] for name in LEGACY_METRIC_ALIASES
        },
        "disclosure": disclosure,
    }


def _curve_rows(value: Any) -> list[dict[str, Any]]:
    rows = value if isinstance(value, list) else None
    if rows is None and isinstance(value, dict):
        rows = value.get("disclosure_curve") or value.get("curve")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise SourceContractError("legacy_curve_shape_mismatch", "load_legacy_curve")
    return rows


def _curve_metric(row: Mapping[str, Any], canonical_name: str) -> tuple[Any, str]:
    if canonical_name in row:
        return row[canonical_name], "canonical"
    reverse_aliases = {canonical: legacy for legacy, canonical in LEGACY_METRIC_ALIASES.items()}
    legacy_name = reverse_aliases.get(canonical_name)
    if legacy_name is not None and legacy_name in row:
        return row[legacy_name], "legacy_compatibility"
    raise SourceContractError("curve_metric_missing", "load_legacy_curve")


def _signature_values(response_rate: Any, selective_utility: Any) -> tuple[Any, Any]:
    return (
        round(float(response_rate), 9) if response_rate is not None else None,
        round(float(selective_utility), 9) if selective_utility is not None else None,
    )


def _summary_signature(summary: Mapping[str, Any]) -> tuple[Any, Any]:
    metrics = summary["canonical_metrics"]
    return _signature_values(metrics["response_rate"], metrics["selective_utility"])


def _legacy_curve_signatures(
    rows: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, tuple[Any, Any]], dict[str, int]]:
    signatures: dict[str, tuple[Any, Any]] = {}
    modes: Counter[str] = Counter()
    for row in rows:
        policy = row.get("policy")
        if not isinstance(policy, str) or policy in signatures:
            raise SourceContractError("legacy_curve_policy_mismatch", "load_legacy_curve")
        response_rate, response_mode = _curve_metric(row, "response_rate")
        utility, utility_mode = _curve_metric(row, "selective_utility")
        mode = response_mode if response_mode == utility_mode else "mixed"
        modes[mode] += 1
        signatures[policy] = _signature_values(response_rate, utility)
    if set(signatures) != set(LEGACY_LADDER):
        raise SourceContractError("legacy_curve_policy_set_mismatch", "load_legacy_curve")
    return signatures, dict(sorted(modes.items()))


def _policy_callable(module: Any, name: str) -> Any:
    value = getattr(module, name, None)
    if not callable(value):
        raise SourceContractError("source_callable_missing", "source_interface")
    return value


def _run_source(
    source: SourceConfig,
    policy: V.MinimizationPolicy,
) -> tuple[dict[str, Any], dict[str, PolicyRun]]:
    module = importlib.import_module(source.module_name)
    for callable_name in ("assert_public_packet", "audit_packet", "score_packet"):
        _policy_callable(module, callable_name)

    full_packets = _packet_list(_load_json(source.batch_path(FULL_TRACE)))
    historical_hash_packets = _packet_list(_load_json(source.batch_path(LEGACY_HASH)))
    if len(full_packets) != len(historical_hash_packets):
        raise SourceContractError("comparison_packet_count_mismatch", "match_packets")
    if _case_keys(full_packets, FULL_TRACE) != _case_keys(
        historical_hash_packets, LEGACY_HASH
    ):
        raise SourceContractError("comparison_case_set_mismatch", "match_packets")

    contexts = _contexts_by_id(_read_jsonl(source.contexts_path))
    full_contexts = {
        packet["packet_id"]: contexts[packet["packet_id"]]
        for packet in full_packets
        if packet.get("packet_id") in contexts
    }
    if len(full_contexts) != len(full_packets):
        raise SourceContractError("fulltrace_context_set_incomplete", "match_packets")

    runs: dict[str, PolicyRun] = {}
    runs[FULL_TRACE] = _score_packets(
        source,
        module,
        FULL_TRACE,
        full_packets,
        contexts,
    )
    derived_packets: list[dict[str, Any]] = []
    derived_contexts: dict[str, dict[str, Any]] = {}
    packets_with_tokens = 0
    token_count = 0
    packets_with_view_change = 0
    for packet_index, packet in enumerate(full_packets):
        original_id = packet["packet_id"]
        derived_packet, derived_context, packet_tokens = _derive_packet_and_context(
            packet,
            full_contexts[original_id],
            source_key=source.key,
            packet_index=packet_index,
            policy=policy,
        )
        derived_packets.append(derived_packet)
        derived_contexts[derived_packet["packet_id"]] = derived_context
        token_count += packet_tokens
        packets_with_tokens += int(packet_tokens > 0)
        packets_with_view_change += int(
            _canonical_json(packet["public_view"])
            != _canonical_json(derived_packet["public_view"])
        )

    # The committed HashIdentity packets are the historical baseline. Re-deriving
    # them here would mix a transform-implementation change into the policy
    # comparison and can invalidate their frozen scorer context.
    runs[LEGACY_HASH] = _score_packets(
        source,
        module,
        LEGACY_HASH,
        historical_hash_packets,
        contexts,
    )
    runs[FIELD_POLICY] = _score_packets(
        source,
        module,
        FIELD_POLICY,
        derived_packets,
        derived_contexts,
    )

    canonical_ladder_runs: dict[str, PolicyRun] = {
        FULL_TRACE: runs[FULL_TRACE],
        LEGACY_HASH: runs[LEGACY_HASH],
    }
    full_case_keys = _case_keys(full_packets, FULL_TRACE)
    for policy_name in LEGACY_LADDER:
        if policy_name in canonical_ladder_runs:
            continue
        policy_packets = _packet_list(_load_json(source.batch_path(policy_name)))
        if len(policy_packets) != len(full_packets):
            raise SourceContractError("ladder_packet_count_mismatch", "match_packets")
        if _case_keys(policy_packets, policy_name) != full_case_keys:
            raise SourceContractError("ladder_case_set_mismatch", "match_packets")
        canonical_ladder_runs[policy_name] = _score_packets(
            source,
            module,
            policy_name,
            policy_packets,
            contexts,
        )

    claim_counts = {run.public_summary()["n_claims"] for run in runs.values()}
    if len(claim_counts) != 1:
        raise SourceContractError("comparison_claim_count_mismatch", "aggregate")

    policy_summaries = {
        policy_name: runs[policy_name].public_summary()
        for policy_name in COMPARISON_POLICIES
    }
    canonical_ladder_signatures = {
        policy_name: _summary_signature(run.public_summary())
        for policy_name, run in canonical_ladder_runs.items()
    }
    historical, metric_modes = _legacy_curve_signatures(
        _curve_rows(_load_json(source.curve_path))
    )
    rescore_mismatches = sorted(
        policy_name
        for policy_name, signature in canonical_ladder_signatures.items()
        if signature != historical[policy_name]
    )
    if rescore_mismatches:
        raise SourceContractError(
            "aligned_context_rescore_differs_from_frozen_curve",
            "score_legacy_ladder",
        )
    field_signature = _summary_signature(policy_summaries[FIELD_POLICY])
    matching_policies = sorted(
        policy_name
        for policy_name, signature in canonical_ladder_signatures.items()
        if signature == field_signature
    )
    canonical_ladder_distinct = len(set(canonical_ladder_signatures.values()))

    source_report = {
        "source": source.key,
        "policy_results": [
            {"policy": policy_name, **policy_summaries[policy_name]}
            for policy_name in COMPARISON_POLICIES
        ],
        "derivation_aggregate": {
            "packets_with_identity_linkage_tokens": packets_with_tokens,
            "packets_with_public_view_change": packets_with_view_change,
            "identity_linkage_token_count": token_count,
            "opaque_scaffold_preserved_for_all_packets": True,
        },
        "distinct_curve_point": {
            "signature_metrics": ["response_rate", "selective_utility"],
            "signature_round_digits": 9,
            "canonical_legacy_ladder_policy_count": len(canonical_ladder_signatures),
            "canonical_legacy_ladder_distinct_point_count": canonical_ladder_distinct,
            "with_field_identity_distinct_point_count": canonical_ladder_distinct
            + int(not matching_policies),
            "field_identity_adds_distinct_point": not matching_policies,
            "field_identity_matches_legacy_policies": matching_policies,
            "historical_artifact_compatibility": {
                "metric_input_modes": metric_modes,
                "historical_distinct_point_count": len(set(historical.values())),
                "all_policy_rescores_match_historical_signatures": True,
                "policy_signature_mismatches": [],
                "fulltrace_rescore_matches_historical_signature": (
                    _summary_signature(policy_summaries[FULL_TRACE]) == historical[FULL_TRACE]
                ),
                "legacy_hash_rescore_matches_historical_signature": (
                    _summary_signature(policy_summaries[LEGACY_HASH])
                    == historical[LEGACY_HASH]
                ),
            },
        },
    }
    return source_report, runs


def _combine_disclosures(runs: Iterable[PolicyRun]) -> dict[str, Any]:
    rows = list(runs)
    packet_count = sum(run.packet_count for run in rows)
    keys = (
        "canonical_packet_bytes",
        "canonical_marginal_evidence_bytes",
        "canonical_public_view_bytes",
        "disclosed_evidence_leaves",
        "auditor_visible_evidence_leaves",
    )
    combined: dict[str, Any] = {}
    for key in keys:
        total = sum(int(run.disclosure[key]["total"]) for run in rows)
        combined[key] = {
            "total": total,
            "mean_per_packet": _ratio(total, packet_count),
        }
    return combined


def _aggregate_policy_runs(
    source_runs: Iterable[dict[str, PolicyRun]],
) -> list[dict[str, Any]]:
    rows = list(source_runs)
    aggregate: list[dict[str, Any]] = []
    for policy in COMPARISON_POLICIES:
        policy_runs = [source_run[policy] for source_run in rows]
        claims = [claim for run in policy_runs for claim in run.claims]
        packet_count = sum(run.packet_count for run in policy_runs)
        aggregate.append(
            {
                "policy": policy,
                **summarize_claim_metrics(
                    claims,
                    packet_count=packet_count,
                    disclosure=_combine_disclosures(policy_runs),
                ),
            }
        )
    return aggregate


_FORBIDDEN_REPORT_KEYS = frozenset(
    {
        "packet_id",
        "claim_id",
        "target",
        "raw_target",
        "private_witness",
        "id_map",
        "public_view",
        "source_path",
        "source_file",
        "artifact_path",
        "context",
        "contexts",
    }
)


def assert_aggregate_safe(report: Mapping[str, Any]) -> None:
    """Reject row-level identifiers, private structures, paths, and non-finite values."""
    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                normalized = str(key).lower()
                if normalized in _FORBIDDEN_REPORT_KEYS or normalized.startswith("raw_"):
                    raise AssertionError(f"aggregate report contains forbidden key class: {normalized}")
                walk(child)
            return
        if isinstance(value, list):
            for child in value:
                walk(child)
            return
        if isinstance(value, str) and str(ROOT) in value:
            raise AssertionError("aggregate report contains a source path")

    walk(report)
    _canonical_json(report)


def _blocker(source: str | None, exc: Exception) -> dict[str, Any]:
    if isinstance(exc, SourceContractError):
        code = exc.code
        stage = exc.stage
    else:
        code = "unexpected_source_interface_failure"
        stage = "source_run"
    row: dict[str, Any] = {
        "code": code,
        "stage": stage,
        "exception_type": type(exc).__name__,
    }
    if source is not None:
        row["source"] = source
    return row


def build_report() -> dict[str, Any]:
    blockers: list[dict[str, Any]] = []
    source_reports: list[dict[str, Any]] = []
    source_runs: list[dict[str, PolicyRun]] = []
    try:
        policy = _validate_policy_contract()
    except Exception as exc:
        blockers.append(_blocker(None, exc))
        policy = None

    if policy is not None:
        for source in SOURCES:
            try:
                source_report, runs = _run_source(source, policy)
            except Exception as exc:
                blockers.append(_blocker(source.key, exc))
                continue
            source_reports.append(source_report)
            source_runs.append(runs)

    aggregate_results = _aggregate_policy_runs(source_runs)
    sources_with_new_point = sum(
        bool(row["distinct_curve_point"]["field_identity_adds_distinct_point"])
        for row in source_reports
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete" if not blockers and len(source_reports) == len(SOURCES) else "blocked",
        "method": {
            "source_count_expected": len(SOURCES),
            "source_count_completed": len(source_reports),
            "comparison_policies": list(COMPARISON_POLICIES),
            "distinct_point_reference": "canonical rescore of the existing seven-view ladder",
            "derived_policies": [FIELD_POLICY],
            "policy_derivation": (
                "FieldIdentityLinkage derives from existing FullTrace public packets in memory; "
                "FullTrace and HashIdentity use their frozen committed packets"
            ),
            "private_context_handling": (
                "aligned matching context copied in memory for the derived field policy"
            ),
            "deterministic_private_field_secret_injected": True,
            "default_policy_secret_behavior_relied_on": False,
            "field_secret_scope": {
                FIELD_POLICY: "deterministic per-view isolated scope",
            },
            "opaque_ids_regenerated": False,
            "external_model_called": False,
            "row_level_outputs_persisted": False,
        },
        "policy_contract": {
            LEGACY_HASH: {
                "role": "legacy_compatibility",
                "semantics": "legacy whole-field hash of call arguments and result output",
                "changed_by_sidecar": False,
            },
            FIELD_POLICY: {
                "role": "new_policy",
                "semantics": "field-level identity linkage tokens with non-identity payload retained",
                "derived_from": FULL_TRACE,
            },
        },
        "canonical_metric_priority": {
            "canonical_metrics": list(CANONICAL_METRICS),
            "legacy_aliases_are_compatibility_only": dict(LEGACY_METRIC_ALIASES),
            "distinct_signature_metrics": ["response_rate", "selective_utility"],
            "distinct_signature_round_digits": 9,
        },
        "sources": source_reports,
        "aggregate_policy_results": aggregate_results,
        "distinct_curve_point_aggregate": {
            "sources_evaluated": len(source_reports),
            "sources_with_new_distinct_point": sources_with_new_point,
            "sources_without_new_distinct_point": len(source_reports) - sources_with_new_point,
        },
        "blockers": blockers,
    }
    assert_aggregate_safe(report)
    return report


def write_report(report: Mapping[str, Any], path: Path = REPORT_PATH) -> None:
    assert_aggregate_safe(report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def run(path: Path = REPORT_PATH) -> dict[str, Any]:
    report = build_report()
    write_report(report, path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print the aggregate-safe report")
    args = parser.parse_args(argv)
    report = run()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        distinct = report["distinct_curve_point_aggregate"]
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "sources_completed": report["method"]["source_count_completed"],
                    "sources_with_new_distinct_point": distinct[
                        "sources_with_new_distinct_point"
                    ],
                    "blocker_count": len(report["blockers"]),
                },
                sort_keys=True,
            )
        )
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
