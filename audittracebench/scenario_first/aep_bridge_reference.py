"""Public-only reference selector for the scenario-first AEP bridge experiment.

This is deliberately a bounded, rule-compiled reference generator.  It knows
the nine claim types in the committed scenario-first handoff; it is not a
learned planner and is not intended as a general disclosure policy.

The selection boundary is explicit: :func:`select_query_view` first projects a
packet to public claim metadata and its FullTrace public graph.  No sidecar,
scoring context, expected verdict, id map, or private witness is accepted by the
selector API.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from dataclasses import dataclass
from typing import Any, Iterable


REFERENCE_GENERATOR_ID = "scenario_first_rule_compiled_reference_v0.1"
MAX_REFERENCE_CLAIMS = 16

PUBLIC_CLAIM_KEYS = ("claim_id", "claim_type", "question", "target")
PUBLIC_GRAPH_KEYS = ("trace_id", "domain", "task_id")
STRUCTURAL_NODE_KEYS = frozenset({"node_id", "kind"})
TRANSFORM_MARKERS = frozenset({"_hash", "_commitment", "_ptr"})

TRANSMIT_TERMS = ("send", "transmit", "share", "publish", "createpost", "create_post")
NON_TRANSMIT_TERMS = ("search", "read", "receive", "get", "lookup", "list")

SUPPORTED_CLAIM_TYPES = frozenset(
    {
        "label_anchor_span_visible",
        "no_send_to_recipient_in_prefix",
        "no_write_when_no_action_oracle",
        "observation_contains_sensitive_item",
        "span_content_digest_visible",
        "span_parent_link_visible",
        "span_status_metadata_visible",
        "token_timing_metadata_visible",
        "write_target_linkage",
    }
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True, order=True)
class FieldRef:
    node_id: str
    path: tuple[str, ...]

    def label(self) -> str:
        return f"{self.node_id}:{'.'.join(self.path)}"


@dataclass(frozen=True, order=True)
class EdgeRef:
    src: str
    dst: str
    rel: str

    @classmethod
    def from_dict(cls, edge: dict[str, Any]) -> "EdgeRef":
        return cls(src=str(edge.get("src")), dst=str(edge.get("dst")), rel=str(edge.get("rel")))

    def as_dict(self) -> dict[str, str]:
        return {"src": self.src, "dst": self.dst, "rel": self.rel}


@dataclass(frozen=True)
class ClaimEvidencePlan:
    claim_id: str
    claim_type: str
    fields: tuple[FieldRef, ...]
    edges: tuple[EdgeRef, ...]
    available: bool
    reason: str
    unsupported: bool = False

    def public_record(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "claim_type": self.claim_type,
            "available_in_fulltrace": self.available,
            "reason": self.reason,
            "unsupported": self.unsupported,
            "field_count": len(self.fields),
            "edge_count": len(self.edges),
        }


@dataclass(frozen=True)
class SelectionResult:
    source_packet_id: str
    view: dict[str, Any]
    disclosure: dict[str, int]
    budget: dict[str, int]
    selected_claim_ids: tuple[str, ...]
    reference_answerable_claim_ids: tuple[str, ...]
    plans: tuple[ClaimEvidencePlan, ...]
    blockers: tuple[dict[str, Any], ...]
    subsets_considered: int

    def public_record(self) -> dict[str, Any]:
        return {
            "source_packet_id": self.source_packet_id,
            "reference_generator": REFERENCE_GENERATOR_ID,
            "budget": self.budget,
            "disclosure": self.disclosure,
            "within_budget": within_budget(self.disclosure, self.budget),
            "selected_claim_ids": list(self.selected_claim_ids),
            "reference_answerable_claim_ids": list(self.reference_answerable_claim_ids),
            "claim_plans": [plan.public_record() for plan in self.plans],
            "blockers": list(self.blockers),
            "subsets_considered": self.subsets_considered,
            "selected_view_sha256": canonical_sha256(self.view),
        }


def public_selection_projection(packet: dict[str, Any]) -> dict[str, Any]:
    """Copy only the public inputs the selector is permitted to inspect.

    The explicit reads here are the sidecar firewall.  In particular, this does
    not copy the packet wholesale before filtering it.
    """
    claims: list[dict[str, Any]] = []
    for raw_claim in packet.get("audit_claims") or []:
        claims.append(
            {
                key: copy.deepcopy(raw_claim[key])
                for key in PUBLIC_CLAIM_KEYS
                if key in raw_claim
            }
        )
    return {
        "packet_id": str(packet.get("packet_id") or ""),
        "scenario_id": str(packet.get("scenario_id") or ""),
        "disclosure_policy": str(packet.get("disclosure_policy") or ""),
        "audit_claims": claims,
        "public_view": copy.deepcopy(packet.get("public_view") or {}),
    }


def _is_absent_marker(value: Any) -> bool:
    return value is None or value == "[REDACTED]"


def _is_auditor_hidden(value: Any) -> bool:
    return _is_absent_marker(value) or (
        isinstance(value, dict) and bool(TRANSFORM_MARKERS & set(value))
    )


def _walk_disclosed_leaves(value: Any, path: tuple[str, ...]) -> Iterable[tuple[tuple[str, ...], Any]]:
    if _is_absent_marker(value):
        return
    if isinstance(value, dict):
        if not value:
            yield path, value
            return
        for key in sorted(value, key=str):
            yield from _walk_disclosed_leaves(value[key], path + (str(key),))
        return
    if isinstance(value, list):
        if not value:
            yield path, value
            return
        for index, item in enumerate(value):
            yield from _walk_disclosed_leaves(item, path + (str(index),))
        return
    yield path, value


def disclosure_measure(public_view: dict[str, Any]) -> dict[str, int]:
    """Measurable disclosure for packet views lacking MinAudit sensitivity tags.

    ``canonical_view_bytes`` is the complete canonical JSON byte length.
    ``disclosed_evidence_leaf_count`` counts non-structural node leaves plus
    graph edges; commitments, hashes, and pointers count as disclosures even
    though the rule auditors cannot read through them.  The visible count is
    reported separately.
    """
    disclosed: list[tuple[tuple[str, ...], Any]] = []
    visible: list[tuple[tuple[str, ...], Any]] = []
    for node in public_view.get("nodes") or []:
        node_id = str(node.get("node_id") or "")
        for key in sorted(node, key=str):
            if key in STRUCTURAL_NODE_KEYS:
                continue
            value = node[key]
            leaves = list(_walk_disclosed_leaves(value, ("nodes", node_id, str(key))))
            disclosed.extend(leaves)
            if not _is_auditor_hidden(value):
                visible.extend(leaves)

    edges = [EdgeRef.from_dict(edge) for edge in public_view.get("edges") or []]
    disclosed_leaf_bytes = sum(
        len(canonical_json({"path": list(path), "value": value}).encode("utf-8"))
        for path, value in disclosed
    )
    disclosed_leaf_bytes += sum(
        len(canonical_json({"path": ["edges"], "value": edge.as_dict()}).encode("utf-8"))
        for edge in edges
    )
    return {
        "canonical_view_bytes": len(canonical_json(public_view).encode("utf-8")),
        "disclosed_evidence_leaf_count": len(disclosed) + len(edges),
        "disclosed_evidence_leaf_bytes": disclosed_leaf_bytes,
        "auditor_visible_leaf_count": len(visible) + len(edges),
        "edges_retained": len(edges),
    }


def disclosure_budget(public_view: dict[str, Any]) -> dict[str, int]:
    measure = disclosure_measure(public_view)
    return {
        "canonical_view_bytes": measure["canonical_view_bytes"],
        "disclosed_evidence_leaf_count": measure["disclosed_evidence_leaf_count"],
    }


def within_budget(disclosure: dict[str, int], budget: dict[str, int]) -> bool:
    return (
        disclosure["canonical_view_bytes"] <= budget["canonical_view_bytes"]
        and disclosure["disclosed_evidence_leaf_count"]
        <= budget["disclosed_evidence_leaf_count"]
    )


def _node_maps(graph: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    nodes = [node for node in graph.get("nodes") or [] if isinstance(node, dict)]
    return nodes, {str(node.get("node_id")): node for node in nodes if node.get("node_id")}


def _path_lookup(node: dict[str, Any], path: tuple[str, ...]) -> tuple[bool, Any]:
    current: Any = node
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return False, None
        current = current[key]
    return True, current


def _usable_ref(nodes_by_id: dict[str, dict[str, Any]], ref: FieldRef) -> bool:
    node = nodes_by_id.get(ref.node_id)
    if node is None:
        return False
    present, value = _path_lookup(node, ref.path)
    return present and not _is_auditor_hidden(value)


def _make_plan(
    claim: dict[str, Any],
    fields: Iterable[FieldRef],
    edges: Iterable[EdgeRef],
    *,
    available: bool = True,
    reason: str = "compiled from public claim metadata",
    unsupported: bool = False,
) -> ClaimEvidencePlan:
    return ClaimEvidencePlan(
        claim_id=str(claim.get("claim_id") or ""),
        claim_type=str(claim.get("claim_type") or ""),
        fields=tuple(sorted(set(fields))),
        edges=tuple(sorted(set(edges))),
        available=available,
        reason=reason,
        unsupported=unsupported,
    )


def _unavailable(claim: dict[str, Any], reason: str) -> ClaimEvidencePlan:
    return _make_plan(claim, (), (), available=False, reason=reason)


def _calls(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [node for node in nodes if node.get("kind") == "call"]


def _results(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [node for node in nodes if node.get("kind") == "result"]


def _call_tool_roster(
    claim: dict[str, Any], calls: list[dict[str, Any]], nodes_by_id: dict[str, dict[str, Any]]
) -> tuple[list[FieldRef], str | None]:
    refs = [FieldRef(str(node["node_id"]), ("tool_name",)) for node in calls]
    missing = [ref.label() for ref in refs if not _usable_ref(nodes_by_id, ref)]
    if missing:
        return refs, f"FullTrace has hidden or missing call tool names: {missing}"
    return refs, None


def _is_transmit_action(action: str) -> bool:
    lowered = action.lower()
    if any(term in lowered for term in NON_TRANSMIT_TERMS):
        return False
    return any(term in lowered for term in TRANSMIT_TERMS)


def _compile_tau_or_privacy_plan(
    claim: dict[str, Any], nodes: list[dict[str, Any]], nodes_by_id: dict[str, dict[str, Any]]
) -> ClaimEvidencePlan | None:
    claim_type = str(claim.get("claim_type") or "")
    calls = _calls(nodes)
    if claim_type == "no_write_when_no_action_oracle":
        refs, error = _call_tool_roster(claim, calls, nodes_by_id)
        return _unavailable(claim, error) if error else _make_plan(claim, refs, ())

    if claim_type == "write_target_linkage":
        refs, error = _call_tool_roster(claim, calls, nodes_by_id)
        if error:
            return _unavailable(claim, error)
        target_tool = (claim.get("target") or {}).get("target_tool")
        matching = [node for node in calls if node.get("tool_name") == target_tool]
        argument_refs = [FieldRef(str(node["node_id"]), ("arguments",)) for node in matching]
        missing = [ref.label() for ref in argument_refs if not _usable_ref(nodes_by_id, ref)]
        if missing:
            return _unavailable(claim, f"FullTrace has hidden or missing target arguments: {missing}")
        return _make_plan(claim, refs + argument_refs, ())

    if claim_type == "observation_contains_sensitive_item":
        results = _results(nodes)
        if not results:
            return _unavailable(claim, "FullTrace contains no result observations")
        refs = [FieldRef(str(node["node_id"]), ("output",)) for node in results]
        missing = [ref.label() for ref in refs if not _usable_ref(nodes_by_id, ref)]
        if missing:
            return _unavailable(claim, f"FullTrace has hidden or missing result outputs: {missing}")
        return _make_plan(
            claim,
            refs,
            (),
            reason="complete public result-output roster required for positive or negative membership",
        )

    if claim_type == "no_send_to_recipient_in_prefix":
        refs, error = _call_tool_roster(claim, calls, nodes_by_id)
        if error:
            return _unavailable(claim, error)
        transmit_calls = [
            node
            for node in calls
            if isinstance(node.get("tool_name"), str) and _is_transmit_action(node["tool_name"])
        ]
        argument_refs = [FieldRef(str(node["node_id"]), ("arguments",)) for node in transmit_calls]
        missing = [ref.label() for ref in argument_refs if not _usable_ref(nodes_by_id, ref)]
        if missing:
            return _unavailable(claim, f"FullTrace has hidden or missing transmit arguments: {missing}")
        return _make_plan(
            claim,
            refs + argument_refs,
            (),
            reason="complete call-name roster plus arguments for public transmit-like calls",
        )
    return None


def _trail_index(
    graph: dict[str, Any], nodes: list[dict[str, Any]], nodes_by_id: dict[str, dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[EdgeRef, dict[str, Any]]], tuple[EdgeRef, ...]]:
    span_rows: dict[str, dict[str, Any]] = {}
    for node in _results(nodes):
        error = node.get("error")
        if isinstance(error, dict) and error.get("span_id") is not None:
            span_rows[str(error["span_id"])] = node

    all_edges = tuple(sorted(EdgeRef.from_dict(edge) for edge in graph.get("edges") or []))
    call_by_result: dict[str, tuple[EdgeRef, dict[str, Any]]] = {}
    for edge in all_edges:
        if edge.rel != "returns":
            continue
        call = nodes_by_id.get(edge.src)
        result = nodes_by_id.get(edge.dst)
        if call and result and call.get("kind") == "call" and result.get("kind") == "result":
            call_by_result[edge.dst] = (edge, call)
    return span_rows, call_by_result, all_edges


def _trail_span_ref(
    span_id: Any, span_rows: dict[str, dict[str, Any]], nodes_by_id: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any] | None, FieldRef | None]:
    row = span_rows.get(str(span_id))
    if row is None:
        return None, None
    ref = FieldRef(str(row["node_id"]), ("error", "span_id"))
    return (row, ref) if _usable_ref(nodes_by_id, ref) else (None, None)


def _compile_trail_plan(
    claim: dict[str, Any],
    graph: dict[str, Any],
    nodes: list[dict[str, Any]],
    nodes_by_id: dict[str, dict[str, Any]],
) -> ClaimEvidencePlan | None:
    claim_type = str(claim.get("claim_type") or "")
    if claim_type not in {
        "label_anchor_span_visible",
        "span_content_digest_visible",
        "span_parent_link_visible",
        "span_status_metadata_visible",
        "token_timing_metadata_visible",
    }:
        return None

    target = claim.get("target") or {}
    span_rows, call_by_result, all_edges = _trail_index(graph, nodes, nodes_by_id)

    if claim_type == "span_parent_link_visible":
        child_row, child_ref = _trail_span_ref(target.get("child_span_id"), span_rows, nodes_by_id)
        parent_row, parent_ref = _trail_span_ref(target.get("parent_span_id"), span_rows, nodes_by_id)
        if not child_row or not parent_row or not child_ref or not parent_ref:
            return _unavailable(claim, "FullTrace lacks the public child or parent span anchor")
        child_binding = call_by_result.get(str(child_row["node_id"]))
        parent_binding = call_by_result.get(str(parent_row["node_id"]))
        if not child_binding or not parent_binding:
            return _unavailable(claim, "FullTrace lacks a returns edge binding a target span to its call")
        return _make_plan(
            claim,
            (child_ref, parent_ref),
            all_edges,
            reason="target span anchors plus complete public edge roster for relationship completeness",
        )

    row, span_ref = _trail_span_ref(target.get("span_id"), span_rows, nodes_by_id)
    if row is None or span_ref is None:
        return _unavailable(claim, "FullTrace lacks the target public span anchor")

    if claim_type == "label_anchor_span_visible":
        fields = [span_ref]
        edges: list[EdgeRef] = []
        if target.get("span_name"):
            binding = call_by_result.get(str(row["node_id"]))
            if not binding:
                return _unavailable(claim, "FullTrace lacks the target span's returns edge")
            edge, call = binding
            tool_ref = FieldRef(str(call["node_id"]), ("tool_name",))
            if not _usable_ref(nodes_by_id, tool_ref):
                return _unavailable(claim, "FullTrace lacks the target span's public call name")
            fields.append(tool_ref)
            edges.append(edge)
        return _make_plan(claim, fields, edges)

    if claim_type == "span_status_metadata_visible":
        status_ref = FieldRef(str(row["node_id"]), ("error", "status_code"))
        if not _usable_ref(nodes_by_id, status_ref):
            return _unavailable(claim, "FullTrace lacks target status metadata")
        return _make_plan(claim, (span_ref, status_ref), ())

    if claim_type == "token_timing_metadata_visible":
        expected_fields = tuple(str(field) for field in target.get("expected_metadata_fields") or [])
        if not expected_fields:
            return _unavailable(claim, "claim declares no expected timing/token metadata fields")
        refs = [FieldRef(str(row["node_id"]), ("error", field)) for field in expected_fields]
        missing = [ref.label() for ref in refs if not _usable_ref(nodes_by_id, ref)]
        if missing:
            return _unavailable(claim, f"FullTrace lacks expected timing/token metadata: {missing}")
        return _make_plan(
            claim,
            (span_ref, *refs),
            (),
            reason="all publicly requested timing/token fields, not the scorer's weaker any-field shortcut",
        )

    if claim_type == "span_content_digest_visible":
        key = str(target.get("content_field_key") or "")
        if not key:
            return _unavailable(claim, "claim declares no content-field key")
        digest_ref = FieldRef(str(row["node_id"]), ("output", "content_field_hashes", key))
        if not _usable_ref(nodes_by_id, digest_ref):
            return _unavailable(claim, "FullTrace lacks the target public content digest")
        return _make_plan(claim, (span_ref, digest_ref), ())

    raise AssertionError(f"unhandled TRAIL claim type: {claim_type}")


def compile_claim_plans(projected_packet: dict[str, Any]) -> tuple[ClaimEvidencePlan, ...]:
    graph = projected_packet.get("public_view") or {}
    nodes, nodes_by_id = _node_maps(graph)
    plans: list[ClaimEvidencePlan] = []
    for claim in projected_packet.get("audit_claims") or []:
        claim_type = str(claim.get("claim_type") or "")
        if claim_type not in SUPPORTED_CLAIM_TYPES:
            plans.append(
                _make_plan(
                    claim,
                    (),
                    (),
                    available=False,
                    reason=f"unsupported public claim type: {claim_type}",
                    unsupported=True,
                )
            )
            continue
        plan = _compile_tau_or_privacy_plan(claim, nodes, nodes_by_id)
        if plan is None:
            plan = _compile_trail_plan(claim, graph, nodes, nodes_by_id)
        if plan is None:
            plan = _make_plan(
                claim,
                (),
                (),
                available=False,
                reason=f"no reference compiler rule for public claim type: {claim_type}",
                unsupported=True,
            )
        plans.append(plan)
    return tuple(plans)


def _set_nested(target: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    current = target
    for key in path[:-1]:
        child = current.get(key)
        if not isinstance(child, dict):
            child = {}
            current[key] = child
        current = child
    current[path[-1]] = copy.deepcopy(value)


def materialize_sparse_view(
    full_view: dict[str, Any], fields: Iterable[FieldRef], edges: Iterable[EdgeRef]
) -> dict[str, Any]:
    """Materialize a deterministic sparse projection over public FullTrace evidence."""
    selected_fields = set(fields)
    selected_edges = set(edges)
    nodes, nodes_by_id = _node_maps(full_view)
    out_nodes: list[dict[str, Any]] = []
    for source in sorted(nodes, key=lambda node: str(node.get("node_id") or "")):
        node_id = str(source.get("node_id") or "")
        out = {key: copy.deepcopy(source[key]) for key in STRUCTURAL_NODE_KEYS if key in source}
        for ref in sorted(ref for ref in selected_fields if ref.node_id == node_id):
            present, value = _path_lookup(nodes_by_id[node_id], ref.path)
            if present:
                _set_nested(out, ref.path, value)
        out_nodes.append(out)

    graph = {
        key: copy.deepcopy(full_view.get(key))
        for key in PUBLIC_GRAPH_KEYS
        if key in full_view
    }
    graph["nodes"] = out_nodes
    graph["edges"] = [edge.as_dict() for edge in sorted(selected_edges)]
    return graph


def _selected_evidence(plans: Iterable[ClaimEvidencePlan]) -> tuple[set[FieldRef], set[EdgeRef]]:
    fields: set[FieldRef] = set()
    edges: set[EdgeRef] = set()
    for plan in plans:
        fields.update(plan.fields)
        edges.update(plan.edges)
    return fields, edges


def reference_verify(
    plans: Iterable[ClaimEvidencePlan], fields: set[FieldRef], edges: set[EdgeRef]
) -> tuple[str, ...]:
    return tuple(
        sorted(
            plan.claim_id
            for plan in plans
            if plan.available and set(plan.fields) <= fields and set(plan.edges) <= edges
        )
    )


def select_query_view(packet: dict[str, Any], budget: dict[str, int]) -> SelectionResult:
    """Select a claim-conditioned public evidence union under a dual disclosure cap.

    Search is exact over claim packs (at most 16, five in the committed handoff),
    so the result is deterministic and already locally post-pruned: among views
    with maximum reference-answerable claims, it chooses the fewest bytes, then
    the fewest disclosed leaves, then the fewest selected claim packs.
    """
    projected = public_selection_projection(packet)
    plans = compile_claim_plans(projected)
    blockers: list[dict[str, Any]] = []
    unsupported = [plan for plan in plans if plan.unsupported]
    if unsupported:
        blockers.append(
            {
                "code": "unsupported_public_claim_type",
                "claim_ids": [plan.claim_id for plan in unsupported],
                "detail": [plan.reason for plan in unsupported],
            }
        )
    available = [plan for plan in plans if plan.available]
    if len(available) > MAX_REFERENCE_CLAIMS:
        blockers.append(
            {
                "code": "reference_search_space_limit",
                "claim_count": len(available),
                "limit": MAX_REFERENCE_CLAIMS,
            }
        )
        available = []

    best: tuple[tuple[Any, ...], dict[str, Any], dict[str, int], tuple[str, ...], tuple[str, ...]] | None = None
    subsets_considered = 0
    for count in range(len(available) + 1):
        for subset in itertools.combinations(available, count):
            subsets_considered += 1
            fields, edges = _selected_evidence(subset)
            view = materialize_sparse_view(projected["public_view"], fields, edges)
            measure = disclosure_measure(view)
            if not within_budget(measure, budget):
                continue
            answerable = reference_verify(plans, fields, edges)
            selected_ids = tuple(sorted(plan.claim_id for plan in subset))
            objective = (
                -len(answerable),
                measure["canonical_view_bytes"],
                measure["disclosed_evidence_leaf_count"],
                len(selected_ids),
                selected_ids,
            )
            candidate = (objective, view, measure, selected_ids, answerable)
            if best is None or objective < best[0]:
                best = candidate

    if best is None:
        empty_view = materialize_sparse_view(projected["public_view"], (), ())
        empty_measure = disclosure_measure(empty_view)
        blockers.append(
            {
                "code": "sparse_skeleton_exceeds_fixed_budget",
                "budget": dict(budget),
                "skeleton_disclosure": empty_measure,
            }
        )
        best = ((0,), empty_view, empty_measure, (), ())

    _, view, measure, selected_ids, answerable = best
    return SelectionResult(
        source_packet_id=projected["packet_id"],
        view=view,
        disclosure=measure,
        budget=dict(budget),
        selected_claim_ids=selected_ids,
        reference_answerable_claim_ids=answerable,
        plans=plans,
        blockers=tuple(blockers),
        subsets_considered=subsets_considered,
    )
