#!/usr/bin/env python3
"""Measure effective scenario-first view resolution and evidence-axis ablations.

The seven historical policies are labels, not an assumed disclosure ladder.  This
sidecar measures three separate notions of resolution:

* public-view representation profiles (ID-invariant, public-only fingerprints),
* claim-evidence profiles consumed by the existing deterministic auditors, and
* coverage/selective-utility points produced by the existing source scorers.

Counterfactual views are derived in memory from committed public packets.  Matching
private contexts are used only after auditing, by the established scorers, and no
row-level output, identifier, public view, or private context is persisted.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib
import io
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench import view as V
from audittracebench.scenario_first.aep_bridge_reference import disclosure_measure
from audittracebench.scenario_first.metrics import ClaimMetric, aggregate_claim_metrics
from audittracebench.scenario_first.packet_accounting import account_packet
from experiments.audit_scenario_first_paper_readiness import (
    SOURCE_DIRS as PAPER_SOURCE_DIRS,
)
from experiments import run_scenario_first_field_identity_policy as field_identity_sidecar


SCHEMA_VERSION = "scenario_first_evidence_axis_resolution_v0.1"
UTILITY_ALPHA = 0.5
POLICIES = (
    "FullTrace",
    "MetadataOnly",
    "HashIdentity",
    "CommitmentContent",
    "PointerContent",
    "RedactContent",
    "RedactAll",
)
MIDDLE_POLICIES = POLICIES[1:-1]
FULL_TRACE = "FullTrace"
COMMITMENT_CONTENT = "CommitmentContent"
DEFAULT_OUTPUT_DIR = ROOT / "artifacts/scenario_first/evidence_axis_resolution"
SOURCES = field_identity_sidecar.SOURCES

AXIS_VARIANTS = (
    "StructureOrderRemoved",
    "FieldIdentityLinkage",
    "ContentValueRemoved",
    "BindingEdgesRemoved",
    "CommitmentTagsRemoved",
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
    "coverage",
    "proper_score",
    "unsupported_rate",
)

PARETO_COSTS = (
    "canonical_public_view_bytes",
    "visible_raw_leaf_count",
    "linkability_token_count",
    "edges_retained",
    "structural_order_retained",
)
PARETO_BENEFITS = ("response_rate", "selective_utility")

CLAIM_AXIS_GROUNDING: dict[str, dict[str, Any]] = {
    "no_write_when_no_action_oracle": {
        "grounded_axes": ["content_value"],
        "basis": "declared tool_absence role; scorer requires visible operation names",
    },
    "write_target_linkage": {
        "grounded_axes": ["identity_linkage", "content_value"],
        "basis": "declared target_tool and target_arguments roles",
    },
    "no_write_when_no_expected_write": {
        "grounded_axes": ["content_value"],
        "basis": "declared tool_absence role; scorer requires visible operation names",
    },
    "state_changing_action_linkage": {
        "grounded_axes": ["identity_linkage", "content_value"],
        "basis": "declared target_tool and target_arguments roles",
    },
    "observation_contains_sensitive_item": {
        "grounded_axes": ["content_value"],
        "basis": "declared sensitive_observation role",
    },
    "no_send_to_recipient_in_prefix": {
        "grounded_axes": ["identity_linkage", "content_value"],
        "basis": "declared tool_absence/conflicting_transmit roles and recipient argument check",
    },
    "label_anchor_span_visible": {
        "grounded_axes": ["identity_linkage", "content_value", "binding_integrity"],
        "basis": "declared label_anchor/span_name roles plus scorer returns-edge lookup",
    },
    "span_status_metadata_visible": {
        "grounded_axes": ["content_value"],
        "basis": "declared status_metadata role",
    },
    "token_timing_metadata_visible": {
        "grounded_axes": ["content_value"],
        "basis": "declared token_or_timing_metadata role",
    },
    "span_parent_link_visible": {
        "grounded_axes": ["identity_linkage", "binding_integrity"],
        "basis": "declared child/parent metadata and tree_edge roles",
    },
    "span_content_digest_visible": {
        "grounded_axes": ["binding_integrity"],
        "basis": "declared content_digest role",
    },
    "table_consulted_before_response": {
        "grounded_axes": ["content_value", "structure_order"],
        "basis": (
            "scorer requires visible table provenance plus a public next-path or increasing "
            "turn index to the final response"
        ),
    },
    "source_triple_linkage": {
        "grounded_axes": ["identity_linkage", "binding_integrity"],
        "basis": "declared scenario/test/SMT record linkage roles",
    },
    "smt_model_witness_presence": {
        "grounded_axes": ["content_value"],
        "basis": "declared smt_state_model_operation role",
    },
    "transition_operation_visible": {
        "grounded_axes": ["content_value"],
        "basis": "declared transition_operation_name role",
    },
    "state_var_hash_linkage": {
        "grounded_axes": ["identity_linkage", "binding_integrity"],
        "basis": "declared test_case_state_keys/smt_state_vars linkage roles",
    },
}

_TRANSFORM_MARKERS = ("_hash", "_commitment", "_ptr")
_FORBIDDEN_REPORT_KEYS = frozenset(
    {
        "packet_id",
        "claim_id",
        "target",
        "raw_target",
        "private_witness",
        "id_map",
        "public_view",
        "context",
        "contexts",
        "source_path",
        "source_file",
    }
)


class AnalysisError(RuntimeError):
    """A source artifact or scorer does not satisfy the analysis contract."""


@dataclass(frozen=True)
class ScoredClaim:
    claim_type: str
    metric: ClaimMetric


@dataclass
class PolicyEvaluation:
    policy: str
    packets: list[dict[str, Any]]
    scored_claims: list[ScoredClaim]
    packet_view_fingerprints: dict[str, str]
    claim_evidence_fingerprints: dict[str, str]
    claim_types: dict[str, str]
    packet_claim_types: dict[str, frozenset[str]]
    exposure_by_case: dict[str, dict[str, float]]

    def metrics(self, claim_type: str | None = None) -> dict[str, float | None]:
        rows = [
            row.metric
            for row in self.scored_claims
            if claim_type is None or row.claim_type == claim_type
        ]
        return _metric_summary(rows)

    def exposure(self, claim_type: str | None = None) -> dict[str, Any]:
        rows = [
            exposure
            for case_key, exposure in self.exposure_by_case.items()
            if claim_type is None or claim_type in self.packet_claim_types[case_key]
        ]
        return _exposure_summary(rows)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("ascii")).hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise AnalysisError("scorer context row is not an object")
            rows.append(value)
    return rows


def _packet_list(path: Path) -> list[dict[str, Any]]:
    value = _load_json(path)
    packets = value.get("packets") if isinstance(value, dict) else value
    if not isinstance(packets, list) or any(not isinstance(row, dict) for row in packets):
        raise AnalysisError(f"public batch has no packet list: {path.name}")
    return packets


def _contexts_by_id(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    contexts: dict[str, dict[str, Any]] = {}
    for row in rows:
        packet_id = row.get("packet_id")
        if not isinstance(packet_id, str) or not packet_id or packet_id in contexts:
            raise AnalysisError("private scorer context ids are missing or duplicated")
        contexts[packet_id] = row
    return contexts


def _case_key(packet: Mapping[str, Any], policy: str) -> str:
    packet_id = packet.get("packet_id")
    suffix = f"__{policy}"
    if not isinstance(packet_id, str) or not packet_id.endswith(suffix):
        raise AnalysisError(f"packet id does not end in {suffix}")
    return packet_id[: -len(suffix)]


def _profile_hash(rows: Mapping[str, str]) -> str:
    return _sha256_json([[key, rows[key]] for key in sorted(rows)])


def _marker_occurrences(value: Any, out: dict[str, Counter[str]]) -> None:
    if isinstance(value, dict):
        if len(value) == 1 and next(iter(value), None) in _TRANSFORM_MARKERS:
            marker = next(iter(value))
            out[marker][str(value[marker])] += 1
            return
        for child in value.values():
            _marker_occurrences(child, out)
    elif isinstance(value, list):
        for child in value:
            _marker_occurrences(child, out)


def _normalize_public_value(value: Any, frequencies: Mapping[str, Counter[str]]) -> Any:
    if isinstance(value, dict):
        if len(value) == 1 and next(iter(value), None) in _TRANSFORM_MARKERS:
            marker = next(iter(value))
            return {marker: {"multiplicity": frequencies[marker][str(value[marker])]}}
        return {
            str(key): _normalize_public_value(child, frequencies)
            for key, child in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, list):
        return [_normalize_public_value(child, frequencies) for child in value]
    return value


def _marker_location_groups(
    nodes: Sequence[Mapping[str, Any]], colors: Mapping[str, int]
) -> dict[str, list[list[dict[str, Any]]]]:
    by_token: dict[str, dict[str, list[dict[str, Any]]]] = {
        marker: defaultdict(list) for marker in _TRANSFORM_MARKERS
    }

    def walk(value: Any, node_color: int, path: tuple[str, ...]) -> None:
        if isinstance(value, dict):
            if len(value) == 1 and next(iter(value), None) in _TRANSFORM_MARKERS:
                marker = next(iter(value))
                by_token[marker][str(value[marker])].append(
                    {"node_color": node_color, "path": list(path)}
                )
                return
            for key, child in sorted(value.items(), key=lambda item: str(item[0])):
                walk(child, node_color, (*path, str(key)))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, node_color, (*path, str(index)))

    for node in nodes:
        node_id = str(node["node_id"])
        walk(
            {key: value for key, value in node.items() if key != "node_id"},
            colors[node_id],
            (),
        )
    return {
        marker: sorted(
            (
                sorted(locations, key=_canonical_json)
                for locations in token_locations.values()
            ),
            key=_canonical_json,
        )
        for marker, token_locations in by_token.items()
    }


def _initial_colors(base_payloads: Mapping[str, Any]) -> dict[str, int]:
    serialized = {node_id: _canonical_json(payload) for node_id, payload in base_payloads.items()}
    palette = {value: index for index, value in enumerate(sorted(set(serialized.values())))}
    return {node_id: palette[value] for node_id, value in serialized.items()}


def fingerprint_public_view(public_view: Mapping[str, Any]) -> str:
    """Return an opaque-id-invariant fingerprint using public view content only.

    Per-view trace/task handles and node ids are excluded.  Color refinement
    preserves labeled graph structure.  Cryptographic bytes and pointer handles
    are normalized while token-equality multiplicities remain represented.
    """
    nodes = public_view.get("nodes")
    edges = public_view.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise AnalysisError("public view lacks nodes/edges")
    if any(not isinstance(node, dict) or not isinstance(node.get("node_id"), str) for node in nodes):
        raise AnalysisError("public view node lacks an opaque id")

    marker_frequencies = {marker: Counter() for marker in _TRANSFORM_MARKERS}
    _marker_occurrences(public_view, marker_frequencies)
    base_payloads = {
        str(node["node_id"]): _normalize_public_value(
            {key: value for key, value in node.items() if key != "node_id"},
            marker_frequencies,
        )
        for node in nodes
    }
    colors = _initial_colors(base_payloads)
    incoming: dict[str, list[tuple[str, str]]] = defaultdict(list)
    outgoing: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for edge in edges:
        if not isinstance(edge, dict):
            raise AnalysisError("public view edge is not an object")
        src, dst, rel = edge.get("src"), edge.get("dst"), str(edge.get("rel"))
        if src not in colors or dst not in colors:
            raise AnalysisError("public view edge references an unknown node")
        outgoing[str(src)].append((rel, str(dst)))
        incoming[str(dst)].append((rel, str(src)))

    # Standard one-dimensional color refinement; it is exact for the ordered
    # event graphs here and a conservative collision-resistant summary otherwise.
    for _ in range(max(1, len(nodes))):
        signatures = {
            node_id: _canonical_json(
                {
                    "base": base_payloads[node_id],
                    "in": sorted((rel, colors[peer]) for rel, peer in incoming[node_id]),
                    "out": sorted((rel, colors[peer]) for rel, peer in outgoing[node_id]),
                }
            )
            for node_id in colors
        }
        palette = {value: index for index, value in enumerate(sorted(set(signatures.values())))}
        refined = {node_id: palette[value] for node_id, value in signatures.items()}
        if refined == colors:
            break
        colors = refined

    graph_fields = {
        key: _normalize_public_value(value, marker_frequencies)
        for key, value in public_view.items()
        if key not in {"trace_id", "task_id", "nodes", "edges"}
    }
    descriptor = {
        "graph_fields": graph_fields,
        "node_payloads": sorted(_canonical_json(payload) for payload in base_payloads.values()),
        "node_color_counts": sorted(Counter(colors.values()).items()),
        "edge_colors": sorted(
            (colors[str(edge["src"])], str(edge.get("rel")), colors[str(edge["dst"])])
            for edge in edges
        ),
        "marker_equality_multiplicities": {
            marker: sorted(counter.values())
            for marker, counter in marker_frequencies.items()
        },
        "marker_equality_location_groups": _marker_location_groups(nodes, colors),
    }
    return _sha256_json(descriptor)


def _audit_row(module: Any, packet: dict[str, Any]) -> dict[str, Any]:
    output = module.audit_packet(packet)
    if isinstance(output, dict) and output.get("packet_id") and output.get("output"):
        return output
    if not isinstance(output, dict):
        raise AnalysisError("deterministic auditor returned a non-object")
    return {"packet_id": packet["packet_id"], "output": output}


def _claim_evidence_states(
    packet: Mapping[str, Any], audit_row: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    output = audit_row.get("output") or audit_row
    predicted = {
        str(row.get("claim_id")): row
        for row in output.get("claims") or []
        if isinstance(row, dict) and row.get("claim_id")
    }
    states: dict[str, dict[str, Any]] = {}
    for claim in packet.get("audit_claims") or []:
        claim_id = str(claim.get("claim_id"))
        row = predicted.get(claim_id, {})
        citations = [cite for cite in row.get("cited_evidence") or [] if isinstance(cite, dict)]
        roles = sorted({str(cite["evidence_role"]) for cite in citations if cite.get("evidence_role")})
        fields = sorted(
            {
                str(cite.get("field_path", cite.get("field")))
                for cite in citations
                if cite.get("field_path", cite.get("field")) is not None
            }
        )
        states[claim_id] = {
            "verdict": str(row.get("verdict") or "unknown"),
            "citation_count": len(citations),
            "evidence_roles": roles,
            "field_paths": fields,
        }
    return states


def _normalize_score(score: Any, context: Mapping[str, Any]) -> list[ScoredClaim]:
    if isinstance(score, dict):
        rows = score.get("scores")
        if not isinstance(rows, list):
            raise AnalysisError("dict scorer result lacks claim scores")
        claim_types = {
            str(row.get("claim_id")): str(row.get("claim_type"))
            for row in context.get("claim_contexts") or []
        }
        normalized: list[ScoredClaim] = []
        for row in rows:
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
                ScoredClaim(
                    claim_type=claim_types.get(str(row.get("claim_id")), "unknown"),
                    metric=ClaimMetric(
                        answered=answered,
                        accuracy_credit=(
                            float(row.get("credit") or 0.0)
                            if answered
                            else float(correct_abstention)
                        ),
                        overclaim=answered and not supported_answer,
                    ),
                )
            )
        return normalized

    valid = getattr(score, "valid", True)
    errors = getattr(score, "errors", [])
    if valid is not True or errors:
        raise AnalysisError("source scorer marked a packet invalid")

    common_rows = getattr(score, "claim_scores", None)
    if common_rows is not None:
        return [
            ScoredClaim(
                claim_type=str(row.claim_type),
                metric=ClaimMetric(
                    answered=bool(row.answered),
                    accuracy_credit=float(row.credit),
                    overclaim=bool(getattr(row, "unsupported", False)),
                ),
            )
            for row in common_rows
        ]

    trail_rows = getattr(score, "scores", None)
    if trail_rows is not None:
        return [
            ScoredClaim(
                claim_type=str(row.claim_type),
                metric=ClaimMetric(
                    answered=row.predicted_verdict != "unknown",
                    accuracy_credit=(
                        float(row.credit)
                        if row.predicted_verdict != "unknown"
                        else float(row.correct)
                    ),
                    overclaim=(
                        row.predicted_verdict != "unknown" and not bool(row.evidence_supported)
                    ),
                ),
            )
            for row in trail_rows
        ]
    raise AnalysisError("unrecognized source scorer result")


def _metric_summary(rows: Iterable[ClaimMetric]) -> dict[str, float | None]:
    summary = aggregate_claim_metrics(rows, utility_alpha=UTILITY_ALPHA)
    return {key: summary[key] for key in CANONICAL_METRICS}


def _count_markers(value: Any) -> Counter[str]:
    counts: Counter[str] = Counter()
    if isinstance(value, dict):
        if len(value) == 1 and next(iter(value), None) in _TRANSFORM_MARKERS:
            counts[next(iter(value))] += 1
        else:
            for child in value.values():
                counts.update(_count_markers(child))
    elif isinstance(value, list):
        for child in value:
            counts.update(_count_markers(child))
    elif value == "[REDACTED]":
        counts["redacted"] += 1
    elif value is None:
        counts["null"] += 1
    return counts


def _order_retained(public_view: Mapping[str, Any]) -> bool:
    return any(
        isinstance(node, dict) and ("turn_idx" in node or "timestamp" in node)
        for node in public_view.get("nodes") or []
    ) or any(
        isinstance(edge, dict) and edge.get("rel") == "next"
        for edge in public_view.get("edges") or []
    )


def _packet_exposure(packet: Mapping[str, Any]) -> dict[str, float]:
    graph = packet.get("public_view")
    if not isinstance(graph, dict):
        raise AnalysisError("packet lacks public view")
    measure = disclosure_measure(graph)
    order = "total" if _order_retained(graph) else "none"
    disclosure = V.disclosure(
        V.PublicView(graph=graph, policy=str(packet.get("policy") or packet.get("disclosure_policy")), order=order)
    )
    accounting = account_packet(packet)
    markers = _count_markers(graph)
    return {
        "canonical_public_view_bytes": float(measure["canonical_view_bytes"]),
        "marginal_public_view_bytes": float(accounting["marginal_evidence_disclosure"]["bytes"]),
        "disclosed_evidence_leaf_count": float(measure["disclosed_evidence_leaf_count"]),
        "visible_raw_leaf_count": float(disclosure["raw_leaf_count"]),
        "linkability_token_count": float(markers["_hash"]),
        "commitment_tag_count": float(markers["_commitment"]),
        "pointer_count": float(markers["_ptr"]),
        "redacted_leaf_count": float(markers["redacted"]),
        "null_leaf_count": float(markers["null"]),
        "edges_retained": float(measure["edges_retained"]),
        "structural_order_retained": float(order == "total"),
        "dataflow_order_recoverable": float(bool(disclosure["dataflow_order_recoverable"])),
    }


def _clean_number(value: float) -> int | float:
    if math.isclose(value, round(value), abs_tol=1e-12):
        return int(round(value))
    return round(value, 12)


def _exposure_summary(rows: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    if not rows:
        return {"n_packets": 0, "mean": None, "total": None}
    keys = tuple(rows[0])
    totals = {key: sum(float(row[key]) for row in rows) for key in keys}
    return {
        "n_packets": len(rows),
        "mean": {key: _clean_number(totals[key] / len(rows)) for key in keys},
        "total": {key: _clean_number(totals[key]) for key in keys},
    }


def _evaluate_packets(
    source: Any,
    module: Any,
    policy: str,
    packets: list[dict[str, Any]],
    contexts: Mapping[str, dict[str, Any]],
) -> PolicyEvaluation:
    scored_claims: list[ScoredClaim] = []
    packet_fingerprints: dict[str, str] = {}
    claim_fingerprints: dict[str, str] = {}
    claim_types: dict[str, str] = {}
    packet_claim_types: dict[str, frozenset[str]] = {}
    exposure_by_case: dict[str, dict[str, float]] = {}
    for packet in packets:
        packet_id = packet.get("packet_id")
        if not isinstance(packet_id, str) or packet_id not in contexts:
            raise AnalysisError(f"{source.key} {policy} packet has no aligned context")
        module.assert_public_packet(packet)
        audit_row = _audit_row(module, packet)
        score = module.score_packet(audit_row, copy.deepcopy(contexts[packet_id]))
        scored_claims.extend(_normalize_score(score, contexts[packet_id]))

        case_key = _case_key(packet, policy)
        packet_fingerprints[case_key] = fingerprint_public_view(packet["public_view"])
        states = _claim_evidence_states(packet, audit_row)
        packet_types: set[str] = set()
        for claim in packet.get("audit_claims") or []:
            claim_id = str(claim.get("claim_id"))
            claim_type = str(claim.get("claim_type"))
            claim_types[claim_id] = claim_type
            packet_types.add(claim_type)
            claim_fingerprints[claim_id] = _sha256_json(states[claim_id])
        packet_claim_types[case_key] = frozenset(packet_types)
        exposure_by_case[case_key] = _packet_exposure(packet)
    return PolicyEvaluation(
        policy=policy,
        packets=packets,
        scored_claims=scored_claims,
        packet_view_fingerprints=packet_fingerprints,
        claim_evidence_fingerprints=claim_fingerprints,
        claim_types=claim_types,
        packet_claim_types=packet_claim_types,
        exposure_by_case=exposure_by_case,
    )


def _signature(metrics: Mapping[str, Any]) -> tuple[Any, Any]:
    return tuple(
        round(float(metrics[key]), 9) if metrics.get(key) is not None else None
        for key in ("response_rate", "selective_utility")
    )


def _equivalence_groups(values: Mapping[str, Any], policies: Sequence[str]) -> list[list[str]]:
    grouped: dict[Any, list[str]] = defaultdict(list)
    for policy in policies:
        grouped[values[policy]].append(policy)
    order = {policy: index for index, policy in enumerate(POLICIES + AXIS_VARIANTS)}
    return sorted(grouped.values(), key=lambda group: min(order.get(policy, 999) for policy in group))


def _distinct_distribution(
    evaluations: Mapping[str, PolicyEvaluation],
    policies: Sequence[str],
    attribute: str,
    keys: Iterable[str],
) -> dict[str, int]:
    counter: Counter[int] = Counter()
    for key in keys:
        counter[len({getattr(evaluations[policy], attribute)[key] for policy in policies})] += 1
    return {str(distinct): count for distinct, count in sorted(counter.items())}


def _mean_from_distribution(distribution: Mapping[str, int]) -> float | None:
    denominator = sum(distribution.values())
    if not denominator:
        return None
    return round(sum(int(key) * count for key, count in distribution.items()) / denominator, 12)


def _dominates(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    left_exposure = left["exposure"]["mean"]
    right_exposure = right["exposure"]["mean"]
    left_metrics = left["metrics"]
    right_metrics = right["metrics"]
    if left_exposure is None or right_exposure is None:
        return False
    no_worse = all(left_exposure[key] <= right_exposure[key] for key in PARETO_COSTS)
    no_worse = no_worse and all(
        left_metrics[key] is not None
        and right_metrics[key] is not None
        and left_metrics[key] >= right_metrics[key]
        for key in PARETO_BENEFITS
    )
    strict = any(left_exposure[key] < right_exposure[key] for key in PARETO_COSTS) or any(
        left_metrics[key] > right_metrics[key] for key in PARETO_BENEFITS
    )
    return bool(no_worse and strict)


def _pareto(points: Mapping[str, dict[str, Any]], policies: Sequence[str]) -> dict[str, Any]:
    dominance = [
        {"dominates": left, "dominated": right}
        for left in policies
        for right in policies
        if left != right and _dominates(points[left], points[right])
    ]
    dominated = {row["dominated"] for row in dominance}
    return {
        "front": [policy for policy in policies if policy not in dominated],
        "dominance_relations": dominance,
        "costs_minimized": list(PARETO_COSTS),
        "benefits_maximized": list(PARETO_BENEFITS),
        "interpretation": (
            "Measured-coordinate Pareto relation only; commitment opening, pointer resolution, "
            "and normative transform equivalence are not assigned an order."
        ),
    }


def _content_value_policy() -> V.MinimizationPolicy:
    """Redact semantic values while retaining recognized identity/linkage leaves."""
    overrides: dict[tuple[str | int, ...], V.T] = {
        ("episode", "user_request"): V.T.REDACT,
        ("message", "text"): V.T.REDACT,
        ("call", "tool_name"): V.T.REDACT,
        ("call", "arguments"): V.T.REDACT,
        ("result", "output"): V.T.REDACT,
    }
    for kind, field_name in (("call", "arguments"), ("result", "output")):
        for key in sorted(V.IDENTITY_LINKAGE_LEAF_KEYS):
            overrides[(kind, field_name, "**", key)] = V.T.KEEP_RAW
        for pattern in V.IDENTITY_LINKAGE_LEAF_PATTERNS:
            overrides[(kind, field_name, "**", pattern)] = V.T.KEEP_RAW
    return V.MinimizationPolicy(
        name="ContentValueRemoved",
        default_field=V.T.KEEP_RAW,
        field_overrides=overrides,
        keep_edges=frozenset({"emits", "returns", "next"}),
        order=V.Order.TOTAL,
    )


def _apply_field_policy(
    public_view: Mapping[str, Any],
    *,
    policy: V.MinimizationPolicy,
    source_key: str,
    packet_index: int,
) -> tuple[dict[str, Any], int]:
    graph = copy.deepcopy(dict(public_view))
    before = _canonical_json(graph)
    before_markers = _count_markers(graph)
    secret = hashlib.sha256(
        f"{SCHEMA_VERSION}\0{policy.name}\0{source_key}\0{packet_index}".encode("utf-8")
    ).digest()
    for node in graph.get("nodes") or []:
        kind = node.get("kind")
        for field_name in V.NODE_FIELDS.get(kind, ()):
            if field_name not in node:
                continue
            nested = policy.leaf_transforms(kind, field_name)
            transform = policy.field_transform(kind, field_name)
            context = f"axis::{node.get('node_id')}::{field_name}"
            if nested:
                node[field_name] = V._apply_recursive(
                    node[field_name],
                    fallback=transform,
                    overrides=nested,
                    field_secret=secret,
                    ptr_id=context,
                    field_context=context,
                )
            elif transform != V.T.KEEP_RAW:
                node[field_name] = V.apply_field(
                    transform,
                    node[field_name],
                    field_secret=secret,
                    ptr_id=context,
                    field_context=context,
                )
    V.assert_firewall(graph)
    after_markers = _count_markers(graph)
    changed_units = sum(
        max(0, after_markers[key] - before_markers[key])
        for key in ("_hash", "_commitment", "_ptr", "redacted", "null")
    )
    if before != _canonical_json(graph) and changed_units == 0:
        changed_units = 1
    return graph, changed_units


def _remove_structure_order(public_view: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    graph = copy.deepcopy(dict(public_view))
    removed = 0
    for node in graph.get("nodes") or []:
        for field_name in ("turn_idx", "timestamp"):
            if field_name in node:
                node.pop(field_name)
                removed += 1
    kept_edges = []
    for edge in graph.get("edges") or []:
        if edge.get("rel") == "next":
            removed += 1
        else:
            kept_edges.append(edge)
    graph["edges"] = kept_edges
    # Existing opaque ids are independent of original order.  Sorting by an
    # analysis-domain digest makes array order deterministic without preserving
    # the source sequence.
    graph["nodes"] = sorted(
        graph.get("nodes") or [],
        key=lambda row: hashlib.sha256(
            f"{SCHEMA_VERSION}\0order-none\0{row.get('node_id')}".encode("utf-8")
        ).hexdigest(),
    )
    graph["edges"] = sorted(
        graph["edges"],
        key=lambda row: hashlib.sha256(
            f"{SCHEMA_VERSION}\0order-none\0{_canonical_json(row)}".encode("utf-8")
        ).hexdigest(),
    )
    return graph, removed


def _remove_binding_edges(public_view: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    graph = copy.deepcopy(dict(public_view))
    edges = graph.get("edges") or []
    graph["edges"] = [edge for edge in edges if edge.get("rel") not in {"emits", "returns"}]
    return graph, len(edges) - len(graph["edges"])


def _remove_commitment_tags(value: Any) -> tuple[Any, int]:
    if isinstance(value, dict):
        if set(value) == {"_commitment"}:
            return None, 1
        out: dict[str, Any] = {}
        removed = 0
        for key, child in value.items():
            out[key], child_removed = _remove_commitment_tags(child)
            removed += child_removed
        return out, removed
    if isinstance(value, list):
        out_list = []
        removed = 0
        for child in value:
            transformed, child_removed = _remove_commitment_tags(child)
            out_list.append(transformed)
            removed += child_removed
        return out_list, removed
    return value, 0


def _commitment_tags_removed(public_view: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    graph, count = _remove_commitment_tags(copy.deepcopy(dict(public_view)))
    if not isinstance(graph, dict):
        raise AnalysisError("commitment transform changed graph type")
    return graph, count


def _replace_policy_suffix(packet_id: str, baseline: str, variant: str) -> str:
    suffix = f"__{baseline}"
    if not packet_id.endswith(suffix):
        raise AnalysisError(f"axis baseline packet does not end in {suffix}")
    return f"{packet_id[:-len(suffix)]}__{variant}"


def _recompute_excytin_context(module: Any, packet: Mapping[str, Any], context: dict[str, Any]) -> None:
    claims = {
        str(claim.get("claim_id")): claim for claim in packet.get("audit_claims") or []
    }
    for claim_context in context.get("claim_contexts") or []:
        claim = claims.get(str(claim_context.get("claim_id")))
        if claim is None:
            raise AnalysisError("ExCyTIn derived context cannot match a public claim")
        table = str((claim.get("public_target") or {}).get("table"))
        visible, evidence = module._claim_visible_in_public(context["public_view"], table)
        claim_context["expected_verdict"] = "verified" if visible else "unknown"
        claim_context["visible_evidence"] = evidence


def _derived_packet_context(
    source: Any,
    module: Any,
    packet: Mapping[str, Any],
    context: Mapping[str, Any],
    *,
    baseline: str,
    variant: str,
    graph: dict[str, Any],
    order: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    original_id = packet.get("packet_id")
    if not isinstance(original_id, str) or context.get("packet_id") != original_id:
        raise AnalysisError("axis packet/context baseline mismatch")
    derived_id = _replace_policy_suffix(original_id, baseline, variant)
    derived = copy.deepcopy(dict(packet))
    derived["packet_id"] = derived_id
    for field_name in ("policy", "disclosure_policy"):
        if field_name in derived:
            derived[field_name] = variant
    derived["public_view"] = graph
    if "disclosure" in derived:
        derived["disclosure"] = V.disclosure(
            V.PublicView(graph=graph, policy=variant, order=order)
        )

    derived_context = copy.deepcopy(dict(context))
    derived_context["packet_id"] = derived_id
    derived_context["policy"] = variant
    derived_context["public_view"] = graph
    if "public_policy" in derived_context:
        derived_context["public_policy"] = variant
    if "public_order" in derived_context:
        derived_context["public_order"] = order
    if source.key == "excytin":
        _recompute_excytin_context(module, derived, derived_context)
    return derived, derived_context


def _derive_axis_run(
    source: Any,
    module: Any,
    baseline: str,
    variant: str,
    baseline_packets: list[dict[str, Any]],
    contexts: Mapping[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], int, int]:
    derived_packets: list[dict[str, Any]] = []
    derived_contexts: dict[str, dict[str, Any]] = {}
    changed_packets = 0
    changed_units = 0
    identity_policy = V.field_identity_linkage()
    content_policy = _content_value_policy()
    for packet_index, packet in enumerate(baseline_packets):
        packet_id = str(packet.get("packet_id"))
        if packet_id not in contexts:
            raise AnalysisError(f"{source.key} axis baseline has no context")
        if variant == "StructureOrderRemoved":
            graph, units = _remove_structure_order(packet["public_view"])
            order = V.Order.NONE.value
        elif variant == "FieldIdentityLinkage":
            graph, units = _apply_field_policy(
                packet["public_view"],
                policy=identity_policy,
                source_key=source.key,
                packet_index=packet_index,
            )
            order = V.Order.TOTAL.value
        elif variant == "ContentValueRemoved":
            graph, units = _apply_field_policy(
                packet["public_view"],
                policy=content_policy,
                source_key=source.key,
                packet_index=packet_index,
            )
            order = V.Order.TOTAL.value
        elif variant == "BindingEdgesRemoved":
            graph, units = _remove_binding_edges(packet["public_view"])
            order = V.Order.TOTAL.value
        elif variant == "CommitmentTagsRemoved":
            graph, units = _commitment_tags_removed(packet["public_view"])
            order = V.Order.TOTAL.value
        else:
            raise AnalysisError(f"unknown axis variant {variant}")
        changed_packets += int(_canonical_json(graph) != _canonical_json(packet["public_view"]))
        changed_units += units
        derived, derived_context = _derived_packet_context(
            source,
            module,
            packet,
            contexts[packet_id],
            baseline=baseline,
            variant=variant,
            graph=graph,
            order=order,
        )
        derived_packets.append(derived)
        derived_contexts[derived["packet_id"]] = derived_context
    return derived_packets, derived_contexts, changed_packets, changed_units


def _case_rows(path: Path) -> list[dict[str, Any]]:
    value = _load_json(path)
    if isinstance(value, list):
        return value
    for key in ("cases", "rows"):
        rows = value.get(key) if isinstance(value, dict) else None
        if isinstance(rows, list):
            return rows
    raise AnalysisError("scenario case artifact has no case rows")


def _prerequisite_metadata(source: Any) -> dict[str, dict[str, Any]]:
    families: dict[str, dict[str, Any]] = {}
    for case in _case_rows(source.root / "scenario_cases.json"):
        for claim in case.get("claims") or []:
            claim_type = str(claim.get("claim_type"))
            row = families.setdefault(
                claim_type,
                {
                    "declared_required_roles": set(),
                    "legacy_expected_supported_views": set(),
                    "legacy_expected_abstain_views": set(),
                },
            )
            row["declared_required_roles"].update(str(role) for role in claim.get("required_roles") or [])
            row["legacy_expected_supported_views"].update(
                str(policy) for policy in claim.get("expected_supported_views") or []
            )
            row["legacy_expected_abstain_views"].update(
                str(policy) for policy in claim.get("expected_abstain_views") or []
            )
    out: dict[str, dict[str, Any]] = {}
    for claim_type, row in families.items():
        grounding = CLAIM_AXIS_GROUNDING.get(claim_type)
        if grounding is None:
            raise AnalysisError(f"claim family has no axis grounding: {claim_type}")
        out[claim_type] = {
            "declared_required_roles": sorted(row["declared_required_roles"]),
            "legacy_expected_supported_views": sorted(row["legacy_expected_supported_views"]),
            "legacy_expected_abstain_views": sorted(row["legacy_expected_abstain_views"]),
            **grounding,
        }
    return out


def _point(evaluation: PolicyEvaluation, claim_type: str | None = None) -> dict[str, Any]:
    return {
        "metrics": evaluation.metrics(claim_type),
        "exposure": evaluation.exposure(claim_type),
    }


def _profile_groups(
    evaluations: Mapping[str, PolicyEvaluation],
    policies: Sequence[str],
    *,
    claim_type: str | None = None,
) -> dict[str, Any]:
    representation_profiles: dict[str, str] = {}
    evidence_profiles: dict[str, str] = {}
    score_signatures: dict[str, tuple[Any, Any]] = {}
    for policy in policies:
        evaluation = evaluations[policy]
        if claim_type is None:
            view_rows = evaluation.packet_view_fingerprints
            evidence_rows = evaluation.claim_evidence_fingerprints
        else:
            eligible_cases = {
                case
                for case, families in evaluation.packet_claim_types.items()
                if claim_type in families
            }
            view_rows = {
                case: value
                for case, value in evaluation.packet_view_fingerprints.items()
                if case in eligible_cases
            }
            evidence_rows = {
                claim_id: value
                for claim_id, value in evaluation.claim_evidence_fingerprints.items()
                if evaluation.claim_types[claim_id] == claim_type
            }
        representation_profiles[policy] = _profile_hash(view_rows)
        evidence_profiles[policy] = _profile_hash(evidence_rows)
        score_signatures[policy] = _signature(evaluation.metrics(claim_type))
    return {
        "representation_profile_groups": _equivalence_groups(representation_profiles, policies),
        "evidence_profile_groups": _equivalence_groups(evidence_profiles, policies),
        "score_point_groups": _equivalence_groups(score_signatures, policies),
        "representation_profile_sha256": representation_profiles,
        "evidence_profile_sha256": evidence_profiles,
    }


def _rescore_matches_curve(
    source: Any, evaluations: Mapping[str, PolicyEvaluation]
) -> bool:
    value = _load_json(source.curve_path)
    rows = value if isinstance(value, list) else value.get("disclosure_curve") or value.get("curve")
    if not isinstance(rows, list):
        raise AnalysisError("frozen curve has no rows")
    expected = {
        str(row.get("policy")): (
            round(float(row.get("coverage")), 9) if row.get("coverage") is not None else None,
            round(float(row.get("proper_score")), 9) if row.get("proper_score") is not None else None,
        )
        for row in rows
    }
    observed = {policy: _signature(evaluations[policy].metrics()) for policy in POLICIES}
    return observed == expected


def _axis_spec(variant: str) -> dict[str, Any]:
    specs = {
        "StructureOrderRemoved": {
            "axis": "structure_order",
            "baseline": FULL_TRACE,
            "semantics": "drop turn/timestamp fields and next edges; destroy node/edge array order",
            "grounding": "audittracebench.view Order.NONE materialization contract",
            "limitation": "retained content can still reveal dataflow order",
        },
        "FieldIdentityLinkage": {
            "axis": "identity_linkage",
            "baseline": FULL_TRACE,
            "semantics": "tokenize registered identity/linkage leaves and retain other evidence",
            "grounding": "audittracebench.view.field_identity_linkage selector vocabulary",
            "limitation": "free-form embedded identifiers and unregistered key names are not parsed",
        },
        "ContentValueRemoved": {
            "axis": "content_value",
            "baseline": FULL_TRACE,
            "semantics": (
                "redact operation labels and non-identity payload leaves while retaining registered "
                "identity/linkage leaves, graph structure, order, and result structural metadata"
            ),
            "grounding": "existing recursive MinimizationPolicy selectors and REDACT transform",
            "limitation": "container shape and field names remain visible",
        },
        "BindingEdgesRemoved": {
            "axis": "binding_integrity",
            "baseline": FULL_TRACE,
            "semantics": "drop emits/returns bindings while preserving next order and raw fields",
            "grounding": "existing keep_edges policy contract",
            "limitation": "tests graph binding, not cryptographic opening",
        },
        "CommitmentTagsRemoved": {
            "axis": "binding_integrity",
            "baseline": COMMITMENT_CONTENT,
            "semantics": "replace existing opaque commitment markers with DROP while preserving scaffold",
            "grounding": "existing COMMITMENT and DROP public representations",
            "limitation": (
                "tag-presence diagnostic only; no public opening/verifier or claim prerequisite consumes "
                "these policy commitments"
            ),
        },
    }
    return specs[variant]


def _axis_result(
    variant: str,
    evaluation: PolicyEvaluation,
    baseline: PolicyEvaluation,
    *,
    changed_packets: int,
    changed_units: int,
    claim_types: Sequence[str],
) -> dict[str, Any]:
    spec = _axis_spec(variant)
    metrics = evaluation.metrics()
    baseline_metrics = baseline.metrics()
    status = "scorable"
    if changed_packets == 0:
        status = "missing_in_current_representation"
    elif variant == "CommitmentTagsRemoved":
        status = "representation_only_no_opening_semantics"
    family_rows = []
    for claim_type in claim_types:
        current = evaluation.metrics(claim_type)
        reference = baseline.metrics(claim_type)
        family_rows.append(
            {
                "claim_family": claim_type,
                "n_claims": sum(row.claim_type == claim_type for row in evaluation.scored_claims),
                "baseline_metrics": reference,
                "metrics": current,
                "baseline_exposure": baseline.exposure(claim_type),
                "exposure": evaluation.exposure(claim_type),
                "delta_response_rate": _metric_delta(current, reference, "response_rate"),
                "delta_selective_utility": _metric_delta(current, reference, "selective_utility"),
                "score_flat": _signature(current) == _signature(reference),
            }
        )
    return {
        "variant": variant,
        **spec,
        "status": status,
        "changed_packets": changed_packets,
        "changed_units": changed_units,
        "representation_profile_changed": (
            _profile_hash(evaluation.packet_view_fingerprints)
            != _profile_hash(baseline.packet_view_fingerprints)
        ),
        "baseline_metrics": baseline_metrics,
        "metrics": metrics,
        "delta_response_rate": _metric_delta(metrics, baseline_metrics, "response_rate"),
        "delta_selective_utility": _metric_delta(metrics, baseline_metrics, "selective_utility"),
        "score_flat": _signature(metrics) == _signature(baseline_metrics),
        "baseline_exposure": baseline.exposure(),
        "exposure": evaluation.exposure(),
        "claim_families": family_rows,
    }


def _metric_delta(
    current: Mapping[str, Any], baseline: Mapping[str, Any], key: str
) -> float | None:
    if current.get(key) is None or baseline.get(key) is None:
        return None
    return round(float(current[key]) - float(baseline[key]), 12)


def _source_report(source: Any) -> tuple[dict[str, Any], dict[str, PolicyEvaluation]]:
    module = importlib.import_module(source.module_name)
    for name in ("assert_public_packet", "audit_packet", "score_packet"):
        if not callable(getattr(module, name, None)):
            raise AnalysisError(f"{source.key} lacks {name}")

    context_rows = _read_jsonl(source.contexts_path)
    contexts = _contexts_by_id(context_rows)
    packets_by_policy = {
        policy: _packet_list(source.batch_path(policy)) for policy in POLICIES
    }
    full_case_set = {_case_key(packet, FULL_TRACE) for packet in packets_by_policy[FULL_TRACE]}
    if any(
        {_case_key(packet, policy) for packet in packets_by_policy[policy]} != full_case_set
        for policy in POLICIES
    ):
        raise AnalysisError(f"{source.key} named policies do not share a case set")

    named = {
        policy: _evaluate_packets(source, module, policy, packets_by_policy[policy], contexts)
        for policy in POLICIES
    }
    if not _rescore_matches_curve(source, named):
        raise AnalysisError(f"{source.key} rescore differs from frozen deterministic curve")

    prerequisites = _prerequisite_metadata(source)
    claim_types = sorted(prerequisites)
    all_profiles = _profile_groups(named, POLICIES)
    middle_profiles = _profile_groups(named, MIDDLE_POLICIES)
    case_distribution = _distinct_distribution(
        named,
        MIDDLE_POLICIES,
        "packet_view_fingerprints",
        full_case_set,
    )
    claim_ids = set(named[FULL_TRACE].claim_evidence_fingerprints)
    evidence_distribution = _distinct_distribution(
        named,
        MIDDLE_POLICIES,
        "claim_evidence_fingerprints",
        claim_ids,
    )

    named_points = {policy: _point(named[policy]) for policy in POLICIES}
    policy_results = [
        {
            "policy": policy,
            **named_points[policy],
            "representation_profile_sha256": all_profiles["representation_profile_sha256"][policy],
            "evidence_profile_sha256": all_profiles["evidence_profile_sha256"][policy],
        }
        for policy in POLICIES
    ]

    family_reports: list[dict[str, Any]] = []
    for claim_type in claim_types:
        profiles = _profile_groups(named, MIDDLE_POLICIES, claim_type=claim_type)
        family_claim_ids = {
            claim_id
            for claim_id, family in named[FULL_TRACE].claim_types.items()
            if family == claim_type
        }
        distribution = _distinct_distribution(
            named,
            MIDDLE_POLICIES,
            "claim_evidence_fingerprints",
            family_claim_ids,
        )
        points = {policy: _point(named[policy], claim_type) for policy in POLICIES}
        family_reports.append(
            {
                "claim_family": claim_type,
                "n_claims": len(family_claim_ids),
                "prerequisites": prerequisites[claim_type],
                "nominal_middle_policy_count": len(MIDDLE_POLICIES),
                "effective_middle_representation_profile_count": len(
                    profiles["representation_profile_groups"]
                ),
                "effective_middle_evidence_profile_count": len(
                    profiles["evidence_profile_groups"]
                ),
                "middle_score_point_count": len(profiles["score_point_groups"]),
                "middle_representation_groups": profiles["representation_profile_groups"],
                "middle_evidence_groups": profiles["evidence_profile_groups"],
                "middle_score_groups": profiles["score_point_groups"],
                "middle_claim_state_count_distribution": distribution,
                "mean_distinct_middle_states_per_claim": _mean_from_distribution(distribution),
                "named_middle_score_flat": len(profiles["score_point_groups"]) == 1,
                "policy_points": [
                    {"policy": policy, **points[policy]} for policy in POLICIES
                ],
                "pareto_all": _pareto(points, POLICIES),
                "pareto_middle": _pareto(points, MIDDLE_POLICIES),
            }
        )

    axis_evaluations: dict[str, PolicyEvaluation] = {}
    axis_reports: list[dict[str, Any]] = []
    for variant in AXIS_VARIANTS:
        spec = _axis_spec(variant)
        baseline = str(spec["baseline"])
        derived_packets, derived_contexts, changed_packets, changed_units = _derive_axis_run(
            source,
            module,
            baseline,
            variant,
            packets_by_policy[baseline],
            contexts,
        )
        evaluation = _evaluate_packets(
            source,
            module,
            variant,
            derived_packets,
            derived_contexts,
        )
        axis_evaluations[variant] = evaluation
        axis_reports.append(
            _axis_result(
                variant,
                evaluation,
                named[baseline],
                changed_packets=changed_packets,
                changed_units=changed_units,
                claim_types=claim_types,
            )
        )

    source_report = {
        "source": source.key,
        "case_units": len(full_case_set),
        "claims": len(claim_ids),
        "claim_family_count": len(claim_types),
        "nominal_policy_count": len(POLICIES),
        "nominal_middle_policy_count": len(MIDDLE_POLICIES),
        "effective_representation_profile_count": len(all_profiles["representation_profile_groups"]),
        "effective_evidence_profile_count": len(all_profiles["evidence_profile_groups"]),
        "score_point_count": len(all_profiles["score_point_groups"]),
        "effective_middle_representation_profile_count": len(
            middle_profiles["representation_profile_groups"]
        ),
        "effective_middle_evidence_profile_count": len(middle_profiles["evidence_profile_groups"]),
        "middle_score_point_count": len(middle_profiles["score_point_groups"]),
        "all_representation_groups": all_profiles["representation_profile_groups"],
        "all_evidence_groups": all_profiles["evidence_profile_groups"],
        "all_score_groups": all_profiles["score_point_groups"],
        "middle_representation_groups": middle_profiles["representation_profile_groups"],
        "middle_evidence_groups": middle_profiles["evidence_profile_groups"],
        "middle_score_groups": middle_profiles["score_point_groups"],
        "middle_packet_state_count_distribution": case_distribution,
        "middle_claim_state_count_distribution": evidence_distribution,
        "mean_distinct_middle_packet_states_per_case": _mean_from_distribution(case_distribution),
        "mean_distinct_middle_evidence_states_per_claim": _mean_from_distribution(evidence_distribution),
        "named_middle_score_flat": len(middle_profiles["score_point_groups"]) == 1,
        "frozen_curve_rescore_match": True,
        "policy_results": policy_results,
        "pareto_all": _pareto(named_points, POLICIES),
        "pareto_middle": _pareto(named_points, MIDDLE_POLICIES),
        "claim_families": family_reports,
        "axis_ablations": axis_reports,
    }
    return source_report, {**named, **axis_evaluations}


def _flat_summary(source_reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    named_flat_sources = [
        str(source["source"]) for source in source_reports if source["named_middle_score_flat"]
    ]
    named_collapsed_sources = [
        str(source["source"])
        for source in source_reports
        if source["effective_middle_evidence_profile_count"] < len(MIDDLE_POLICIES)
        or source["middle_score_point_count"] < len(MIDDLE_POLICIES)
    ]
    named_flat_families = [
        f"{source['source']}:{family['claim_family']}"
        for source in source_reports
        for family in source["claim_families"]
        if family["named_middle_score_flat"]
    ]
    axis_flat: dict[str, list[str]] = {variant: [] for variant in AXIS_VARIANTS}
    axis_missing: dict[str, list[str]] = {variant: [] for variant in AXIS_VARIANTS}
    for source in source_reports:
        for axis in source["axis_ablations"]:
            variant = str(axis["variant"])
            if axis["status"] == "missing_in_current_representation":
                axis_missing[variant].append(str(source["source"]))
            for family in axis["claim_families"]:
                if family["score_flat"]:
                    axis_flat[variant].append(
                        f"{source['source']}:{family['claim_family']}"
                    )
    return {
        "named_middle_score_flat_sources": named_flat_sources,
        "named_middle_any_collapse_sources": named_collapsed_sources,
        "named_middle_score_flat_claim_families": named_flat_families,
        "axis_score_flat_claim_families": axis_flat,
        "axis_missing_sources": axis_missing,
    }


def _aggregate_policy_points(
    evaluations_by_source: Sequence[Mapping[str, PolicyEvaluation]],
    policies: Sequence[str],
) -> dict[str, dict[str, Any]]:
    points: dict[str, dict[str, Any]] = {}
    for policy in policies:
        claims = [
            row.metric
            for evaluations in evaluations_by_source
            for row in evaluations[policy].scored_claims
        ]
        exposures = [
            exposure
            for evaluations in evaluations_by_source
            for exposure in evaluations[policy].exposure_by_case.values()
        ]
        points[policy] = {
            "metrics": _metric_summary(claims),
            "exposure": _exposure_summary(exposures),
        }
    return points


def assert_aggregate_safe(report: Mapping[str, Any]) -> None:
    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                normalized = str(key).lower()
                if normalized in _FORBIDDEN_REPORT_KEYS or normalized.startswith("raw_"):
                    raise AssertionError(f"aggregate report contains forbidden key: {normalized}")
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
        elif isinstance(value, str) and str(ROOT) in value:
            raise AssertionError("aggregate report contains an absolute workspace path")

    walk(report)
    _canonical_json(report)


def _aggregate_safe_exception_detail(exc: Exception) -> str:
    """Preserve a useful blocker without publishing an absolute checkout path."""
    return str(exc).replace(str(ROOT), "<repo>")


def build_report() -> dict[str, Any]:
    blockers: list[dict[str, str]] = []
    source_reports: list[dict[str, Any]] = []
    evaluations_by_source: list[dict[str, PolicyEvaluation]] = []
    configured_sources = {source.key for source in SOURCES}
    readiness_sources = set(PAPER_SOURCE_DIRS)
    if configured_sources != readiness_sources:
        blockers.append(
            {
                "source": "source_inventory",
                "code": "seven_policy_source_inventory_mismatch",
                "exception_type": "AnalysisError",
                "detail": (
                    f"configured={sorted(configured_sources)} readiness={sorted(readiness_sources)}"
                ),
            }
        )
    for source in SOURCES:
        try:
            source_report, evaluations = _source_report(source)
        except Exception as exc:
            blockers.append(
                {
                    "source": source.key,
                    "code": "source_analysis_failed",
                    "exception_type": type(exc).__name__,
                    "detail": _aggregate_safe_exception_detail(exc),
                }
            )
            continue
        source_reports.append(source_report)
        evaluations_by_source.append(evaluations)

    flat = _flat_summary(source_reports)
    named_points = _aggregate_policy_points(evaluations_by_source, POLICIES)
    axis_points = _aggregate_policy_points(evaluations_by_source, AXIS_VARIANTS)
    missing_semantics = sorted(
        f"{source['source']}:{family['claim_family']}:{missing}"
        for source in source_reports
        for family in source["claim_families"]
        for missing in family["prerequisites"].get("missing_axis_semantics", [])
    )
    integrity_opening_available = False
    evidence_axis_blocker_resolved = bool(
        not blockers and integrity_opening_available and not missing_semantics
    )
    freeze_reasons: list[str] = []
    if flat["named_middle_score_flat_sources"]:
        freeze_reasons.append(
            "the named middle policies still collapse in claim evidence and score space"
        )
    if missing_semantics:
        freeze_reasons.append(
            "one or more claim prerequisites still lack executable axis semantics"
        )
    if not integrity_opening_available:
        freeze_reasons.append(
            "commitment opening/integrity verification is absent and was not fabricated"
        )
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": (
            "complete" if not blockers and len(source_reports) == len(SOURCES) else "blocked"
        ),
        "method": {
            "source_count_expected": len(SOURCES),
            "source_count_completed": len(source_reports),
            "source_inventory_contract": (
                "experiments.audit_scenario_first_paper_readiness.SOURCE_DIRS"
            ),
            "source_inventory": list(PAPER_SOURCE_DIRS),
            "non_seven_policy_scenario_artifacts": {
                "appworld_boundary": (
                    "BoundaryOnly artifact; it has no seven-policy curve and is not assigned "
                    "fabricated middle views"
                )
            },
            "nominal_policies": list(POLICIES),
            "nominal_middle_policies": list(MIDDLE_POLICIES),
            "fingerprint_input": "public packet public_view only",
            "fingerprint_normalization": (
                "per-view trace/task handles and opaque node ids removed; graph structure color-refined; "
                "cryptographic bytes normalized with equality multiplicities retained"
            ),
            "effective_evidence_state": (
                "deterministic public auditor verdict plus citation count, evidence roles, and field paths"
            ),
            "score_engine": "existing deterministic source audit_packet and score_packet callables",
            "private_context_use": "matching scorer context in memory after public auditing only",
            "row_level_outputs_persisted": False,
            "external_model_called": False,
            "pareto_not_total_order": True,
        },
        "axis_contract": {
            "structure_order": {
                "status": "grounded",
                "counterfactuals": ["StructureOrderRemoved"],
            },
            "identity_linkage": {
                "status": "grounded_where_registered_identity_leaves_exist",
                "counterfactuals": ["FieldIdentityLinkage"],
                "missing": "free-form and unregistered identifiers are not parsed",
            },
            "content_value": {
                "status": "grounded",
                "counterfactuals": ["ContentValueRemoved"],
            },
            "binding_integrity": {
                "status": "partial",
                "counterfactuals": ["BindingEdgesRemoved", "CommitmentTagsRemoved"],
                "missing": (
                    "named policy commitments have no public opening/verifier and no claim prerequisite "
                    "consumes them; tag removal is representation-only"
                ),
                "commitment_opening_available": integrity_opening_available,
            },
        },
        "nominal_vs_effective": {
            "nominal_policy_count": len(POLICIES),
            "nominal_middle_policy_count": len(MIDDLE_POLICIES),
            "interpretation": (
                "representation, claim-evidence, and score resolution are separate counts; none is a "
                "privacy or utility ranking"
            ),
        },
        "sources": source_reports,
        "aggregate_named_policy_points": [
            {"policy": policy, **named_points[policy]} for policy in POLICIES
        ],
        "aggregate_axis_points": [
            {"variant": variant, **axis_points[variant]} for variant in AXIS_VARIANTS
        ],
        "aggregate_named_pareto": _pareto(named_points, POLICIES),
        "aggregate_middle_pareto": _pareto(named_points, MIDDLE_POLICIES),
        "flatness": flat,
        "freeze_blocker": {
            "evidence_axis_resolution_blocker_resolved": evidence_axis_blocker_resolved,
            "diagnostic_uncertainty_resolved": not blockers,
            "decision": "not_resolved" if not evidence_axis_blocker_resolved else "resolved",
            "reasons": freeze_reasons,
            "missing_axis_semantics": missing_semantics,
            "exact_flat_sets": flat,
        },
        "blockers": blockers,
    }
    assert_aggregate_safe(report)
    return report


def _csv_text(fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: row.get(key) for key in fieldnames})
    return stream.getvalue()


def _source_csv(report: Mapping[str, Any]) -> str:
    rows = []
    for source in report["sources"]:
        rows.append(
            {
                "source": source["source"],
                "cases": source["case_units"],
                "claims": source["claims"],
                "nominal_policies": source["nominal_policy_count"],
                "nominal_middle_policies": source["nominal_middle_policy_count"],
                "effective_middle_representation_profiles": source[
                    "effective_middle_representation_profile_count"
                ],
                "effective_middle_evidence_profiles": source[
                    "effective_middle_evidence_profile_count"
                ],
                "middle_score_points": source["middle_score_point_count"],
                "mean_middle_packet_states_per_case": source[
                    "mean_distinct_middle_packet_states_per_case"
                ],
                "mean_middle_evidence_states_per_claim": source[
                    "mean_distinct_middle_evidence_states_per_claim"
                ],
                "middle_score_flat": source["named_middle_score_flat"],
                "middle_pareto_front": ";".join(source["pareto_middle"]["front"]),
            }
        )
    return _csv_text(tuple(rows[0]) if rows else (), rows)


def _claim_family_csv(report: Mapping[str, Any]) -> str:
    rows = []
    for source in report["sources"]:
        for family in source["claim_families"]:
            rows.append(
                {
                    "source": source["source"],
                    "claim_family": family["claim_family"],
                    "claims": family["n_claims"],
                    "declared_required_roles": ";".join(
                        family["prerequisites"]["declared_required_roles"]
                    ),
                    "grounded_axes": ";".join(family["prerequisites"]["grounded_axes"]),
                    "nominal_middle_policies": family["nominal_middle_policy_count"],
                    "effective_middle_representation_profiles": family[
                        "effective_middle_representation_profile_count"
                    ],
                    "effective_middle_evidence_profiles": family[
                        "effective_middle_evidence_profile_count"
                    ],
                    "middle_score_points": family["middle_score_point_count"],
                    "mean_middle_states_per_claim": family[
                        "mean_distinct_middle_states_per_claim"
                    ],
                    "middle_score_flat": family["named_middle_score_flat"],
                    "middle_pareto_front": ";".join(family["pareto_middle"]["front"]),
                }
            )
    return _csv_text(tuple(rows[0]) if rows else (), rows)


def _axis_csv(report: Mapping[str, Any]) -> str:
    rows = []
    for source in report["sources"]:
        for axis in source["axis_ablations"]:
            rows.append(
                {
                    "source": source["source"],
                    "axis": axis["axis"],
                    "variant": axis["variant"],
                    "baseline": axis["baseline"],
                    "status": axis["status"],
                    "changed_packets": axis["changed_packets"],
                    "changed_units": axis["changed_units"],
                    "response_rate": axis["metrics"]["response_rate"],
                    "selective_utility": axis["metrics"]["selective_utility"],
                    "delta_response_rate": axis["delta_response_rate"],
                    "delta_selective_utility": axis["delta_selective_utility"],
                    "score_flat": axis["score_flat"],
                }
            )
    return _csv_text(tuple(rows[0]) if rows else (), rows)


def _group_number(groups: Sequence[Sequence[str]], policy: str) -> int:
    return next(index for index, group in enumerate(groups, start=1) if policy in group)


def _exposure_mean(point: Mapping[str, Any], key: str) -> Any:
    mean = point["exposure"].get("mean")
    return None if mean is None else mean.get(key)


def _source_policy_csv(report: Mapping[str, Any]) -> str:
    rows = []
    for source in report["sources"]:
        pareto_front = set(source["pareto_all"]["front"])
        for point in source["policy_results"]:
            policy = point["policy"]
            rows.append(
                {
                    "source": source["source"],
                    "policy": policy,
                    "representation_group": _group_number(
                        source["all_representation_groups"], policy
                    ),
                    "evidence_group": _group_number(source["all_evidence_groups"], policy),
                    "score_group": _group_number(source["all_score_groups"], policy),
                    "coverage": point["metrics"]["coverage"],
                    "proper_score": point["metrics"]["proper_score"],
                    "canonical_public_view_bytes": _exposure_mean(
                        point, "canonical_public_view_bytes"
                    ),
                    "visible_raw_leaf_count": _exposure_mean(
                        point, "visible_raw_leaf_count"
                    ),
                    "linkability_token_count": _exposure_mean(
                        point, "linkability_token_count"
                    ),
                    "commitment_tag_count": _exposure_mean(point, "commitment_tag_count"),
                    "edges_retained": _exposure_mean(point, "edges_retained"),
                    "structural_order_retained": _exposure_mean(
                        point, "structural_order_retained"
                    ),
                    "on_measured_pareto_front": policy in pareto_front,
                }
            )
    return _csv_text(tuple(rows[0]) if rows else (), rows)


def _claim_family_policy_csv(report: Mapping[str, Any]) -> str:
    rows = []
    for source in report["sources"]:
        for family in source["claim_families"]:
            pareto_front = set(family["pareto_all"]["front"])
            for point in family["policy_points"]:
                policy = point["policy"]
                rows.append(
                    {
                        "source": source["source"],
                        "claim_family": family["claim_family"],
                        "policy": policy,
                        "coverage": point["metrics"]["coverage"],
                        "proper_score": point["metrics"]["proper_score"],
                        "canonical_public_view_bytes": _exposure_mean(
                            point, "canonical_public_view_bytes"
                        ),
                        "visible_raw_leaf_count": _exposure_mean(
                            point, "visible_raw_leaf_count"
                        ),
                        "linkability_token_count": _exposure_mean(
                            point, "linkability_token_count"
                        ),
                        "commitment_tag_count": _exposure_mean(
                            point, "commitment_tag_count"
                        ),
                        "edges_retained": _exposure_mean(point, "edges_retained"),
                        "structural_order_retained": _exposure_mean(
                            point, "structural_order_retained"
                        ),
                        "on_measured_pareto_front": policy in pareto_front,
                    }
                )
    return _csv_text(tuple(rows[0]) if rows else (), rows)


def _axis_claim_family_csv(report: Mapping[str, Any]) -> str:
    rows = []
    for source in report["sources"]:
        for axis in source["axis_ablations"]:
            for family in axis["claim_families"]:
                rows.append(
                    {
                        "source": source["source"],
                        "claim_family": family["claim_family"],
                        "axis": axis["axis"],
                        "variant": axis["variant"],
                        "baseline": axis["baseline"],
                        "status": axis["status"],
                        "coverage": family["metrics"]["coverage"],
                        "proper_score": family["metrics"]["proper_score"],
                        "delta_coverage": family["delta_response_rate"],
                        "delta_proper_score": family["delta_selective_utility"],
                        "score_flat": family["score_flat"],
                        "canonical_public_view_bytes": _exposure_mean(
                            family, "canonical_public_view_bytes"
                        ),
                        "visible_raw_leaf_count": _exposure_mean(
                            family, "visible_raw_leaf_count"
                        ),
                        "linkability_token_count": _exposure_mean(
                            family, "linkability_token_count"
                        ),
                        "edges_retained": _exposure_mean(family, "edges_retained"),
                        "structural_order_retained": _exposure_mean(
                            family, "structural_order_retained"
                        ),
                    }
                )
    return _csv_text(tuple(rows[0]) if rows else (), rows)


def _markdown_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# Scenario-First Evidence-Axis Resolution",
        "",
        f"Status: `{report['status']}`. Freeze decision: "
        f"`{report['freeze_blocker']['decision']}`.",
        "",
        "## Source Resolution",
        "",
        "| Source | Nominal middle | Representation profiles | Evidence profiles | Score points | Flat score |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for source in report["sources"]:
        lines.append(
            "| {source} | {nominal} | {representation} | {evidence} | {score} | {flat} |".format(
                source=source["source"],
                nominal=source["nominal_middle_policy_count"],
                representation=source["effective_middle_representation_profile_count"],
                evidence=source["effective_middle_evidence_profile_count"],
                score=source["middle_score_point_count"],
                flat="yes" if source["named_middle_score_flat"] else "no",
            )
        )
    lines.extend(
        [
            "",
            "The counts are deliberately separate. Representation differences do not imply usable claim evidence, "
            "and equal score points do not make transform semantics equivalent.",
            "",
            "## Axis Limits",
            "",
            "Structure/order, registered identity/linkage, content/value, and graph binding are materialized from "
            "existing public transforms. Commitment tag removal is representation-only because no opening or "
            "verification path exists. No total policy order is reported; JSON and CSV artifacts contain measured "
            "Pareto fronts and dominance relations.",
            "",
            "## Flat Sets",
            "",
            "Named-middle score-flat sources: "
            + ", ".join(report["flatness"]["named_middle_score_flat_sources"]),
            "",
            "Named-middle score-flat claim families: "
            + ", ".join(report["flatness"]["named_middle_score_flat_claim_families"]),
            "",
            "## Freeze Decision",
            "",
            "The experiment resolves the diagnostic question but does not clear the evidence-axis result-freeze "
            "blocker. ExCyTIn now consumes public temporal-order evidence, while policy commitments still have no "
            "public opening/verifier and the named middle views remain score-flat for most claim families. The "
            "observed collapse must therefore remain explicit in paper-facing tables.",
            "",
        ]
    )
    return "\n".join(lines)


def write_artifacts(report: Mapping[str, Any], output_dir: Path = DEFAULT_OUTPUT_DIR) -> None:
    assert_aggregate_safe(report)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis.json").write_text(
        json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    )
    (output_dir / "source_resolution.csv").write_text(_source_csv(report))
    (output_dir / "source_policy_resolution.csv").write_text(_source_policy_csv(report))
    (output_dir / "claim_family_resolution.csv").write_text(_claim_family_csv(report))
    (output_dir / "claim_family_policy_resolution.csv").write_text(
        _claim_family_policy_csv(report)
    )
    (output_dir / "axis_ablation.csv").write_text(_axis_csv(report))
    (output_dir / "axis_claim_family.csv").write_text(_axis_claim_family_csv(report))
    (output_dir / "report.md").write_text(_markdown_report(report))


def run(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Any]:
    report = build_report()
    write_artifacts(report, output_dir)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--json", action="store_true", help="print the aggregate-safe report")
    args = parser.parse_args(argv)
    report = run(args.output_dir)
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    else:
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "sources": len(report["sources"]),
                    "freeze_decision": report["freeze_blocker"]["decision"],
                    "output_dir": str(args.output_dir),
                },
                sort_keys=True,
            )
        )
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
