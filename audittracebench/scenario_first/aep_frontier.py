"""Matched-selector frontier primitives for the frozen scenario-first sample.

The selectors in this module consume public data only. QueryAwareAEP reuses the
bounded claim compiler from :mod:`aep_bridge_reference`; the two controls accept
only a public FullTrace graph, which makes claim or scorer-private access
impossible through their APIs.

Costs are matched per unit with two hard dimensions: canonical public-view
bytes and disclosed evidence leaves. Whole-packet bytes are reported in
addition to, but are not substituted for, either selection constraint.
"""
from __future__ import annotations

import copy
import hashlib
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from audittracebench.scenario_first.aep_bridge_reference import (
    EdgeRef,
    FieldRef,
    STRUCTURAL_NODE_KEYS,
    TRANSFORM_MARKERS,
    canonical_json,
    canonical_sha256,
    compile_claim_plans,
    disclosure_measure,
    materialize_sparse_view,
    public_selection_projection,
    select_query_view,
    within_budget,
)
from audittracebench.scenario_first.aep_packet_exposure import (
    account_transmitted_packet,
)
from audittracebench.scenario_first.metrics import ClaimMetric, aggregate_claim_metrics


SCHEMA_VERSION = "scenario_first_aep_frontier_v0.1"

QUERY_AWARE = "QueryAwareAEP"
QUERY_AGNOSTIC = "QueryAgnosticRosterFirst"
SEEDED_RANDOM = "SeededRandom"
METHOD_ORDER = (QUERY_AWARE, QUERY_AGNOSTIC, SEEDED_RANDOM)

FRONTIER_PACKET_POLICY = "SparseFrontier"
DEFAULT_BUDGET_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_RANDOM_SEEDS = (20260717, 20260718, 20260719)

CAP_KEYS = ("canonical_view_bytes", "disclosed_evidence_leaf_count")
EXPOSURE_KEYS = (
    "canonical_view_bytes",
    "disclosed_evidence_leaf_count",
    "disclosed_evidence_leaf_bytes",
    "auditor_visible_leaf_count",
    "edges_retained",
)

GENERIC_ROSTER_PRIORITY = {
    "field:tool_name": 0,
    "field:error": 1,
    "edges:complete": 2,
    "field:arguments": 3,
    "field:output": 4,
    "field:text": 5,
}


class FrontierContractError(ValueError):
    """Raised when a selector or matched-frontier invariant is violated."""


def _is_hidden(value: Any) -> bool:
    return value is None or value == "[REDACTED]" or (
        isinstance(value, Mapping) and bool(TRANSFORM_MARKERS & set(value))
    )


@dataclass(frozen=True)
class EvidenceAtom:
    """One query-agnostic public evidence unit.

    Node fields are intentionally atomic at the top-level field boundary. This
    gives controls the same source graph while preserving the mechanism under
    test: a query-aware selector may choose a narrower nested path.
    """

    field: FieldRef | None = None
    edge: EdgeRef | None = None

    def __post_init__(self) -> None:
        if (self.field is None) == (self.edge is None):
            raise FrontierContractError("an evidence atom must contain exactly one field or edge")

    @property
    def label(self) -> str:
        if self.field is not None:
            return f"field:{self.field.label()}"
        assert self.edge is not None
        return f"edge:{self.edge.src}:{self.edge.rel}:{self.edge.dst}"


@dataclass(frozen=True)
class ControlSelection:
    view: dict[str, Any]
    disclosure: dict[str, int]
    selected_atom_labels: tuple[str, ...]
    candidates_considered: int
    random_stream_sha256: str | None = None


@dataclass(frozen=True)
class FrontierSelection:
    method: str
    seed: int | None
    view: dict[str, Any]
    disclosure: dict[str, int]
    target_budget: dict[str, int]
    cost_match_budget: dict[str, int]
    selected_item_count: int
    candidates_considered: int
    reference_answerable_claim_ids: tuple[str, ...]
    whole_packet_accounting: dict[str, Any]
    random_stream_sha256: str | None = None

    def public_record(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "seed": self.seed,
            "target_budget": dict(self.target_budget),
            "cost_match_budget": dict(self.cost_match_budget),
            "disclosure": dict(self.disclosure),
            "within_target_budget": within_budget(self.disclosure, self.target_budget),
            "within_cost_match_budget": within_budget(
                self.disclosure, self.cost_match_budget
            ),
            "selected_item_count": self.selected_item_count,
            "candidates_considered": self.candidates_considered,
            "reference_answerable_claim_count": len(
                self.reference_answerable_claim_ids
            ),
            "selected_view_sha256": canonical_sha256(self.view),
            "whole_packet_accounting": copy.deepcopy(self.whole_packet_accounting),
            "random_stream_sha256": self.random_stream_sha256,
        }


def budget_label(fraction: float) -> str:
    _validate_fraction(fraction)
    if fraction == 0.0:
        return "skeleton"
    if fraction == 1.0:
        return "metadata_cap"
    return f"optional_capacity_{round(fraction * 100):03d}pct"


def _validate_fraction(fraction: float) -> None:
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise FrontierContractError("budget fraction must be numeric")
    if not math.isfinite(float(fraction)) or not 0.0 <= float(fraction) <= 1.0:
        raise FrontierContractError("budget fraction must be finite and in [0, 1]")


def sparse_skeleton(public_view: Mapping[str, Any]) -> dict[str, Any]:
    return materialize_sparse_view(dict(public_view), (), ())


def interpolated_budget(
    full_view: Mapping[str, Any],
    metadata_view: Mapping[str, Any],
    fraction: float,
) -> dict[str, int]:
    """Interpolate each cap from the unavoidable skeleton to MetadataOnly."""
    _validate_fraction(fraction)
    lower = disclosure_measure(sparse_skeleton(full_view))
    upper = disclosure_measure(dict(metadata_view))
    budget: dict[str, int] = {}
    for key in CAP_KEYS:
        if upper[key] < lower[key]:
            raise FrontierContractError(
                f"MetadataOnly {key} is below the sparse skeleton: "
                f"{upper[key]} < {lower[key]}"
            )
        if fraction == 1.0:
            budget[key] = upper[key]
        else:
            budget[key] = lower[key] + math.floor(
                float(fraction) * (upper[key] - lower[key])
            )
    return budget


def budget_grid(
    full_view: Mapping[str, Any],
    metadata_view: Mapping[str, Any],
    fractions: Sequence[float] = DEFAULT_BUDGET_FRACTIONS,
) -> tuple[dict[str, Any], ...]:
    if not fractions:
        raise FrontierContractError("the frontier requires at least one budget")
    normalized = tuple(float(value) for value in fractions)
    if tuple(sorted(set(normalized))) != normalized:
        raise FrontierContractError("budget fractions must be unique and increasing")
    return tuple(
        {
            "fraction": fraction,
            "label": budget_label(fraction),
            "budget": interpolated_budget(full_view, metadata_view, fraction),
        }
        for fraction in normalized
    )


def evidence_atoms(public_view: Mapping[str, Any]) -> tuple[EvidenceAtom, ...]:
    """Enumerate query-agnostic top-level node fields and graph edges."""
    atoms: list[EvidenceAtom] = []
    seen_node_ids: set[str] = set()
    for raw_node in public_view.get("nodes") or []:
        if not isinstance(raw_node, Mapping):
            raise FrontierContractError("public_view.nodes must contain only objects")
        node_id = raw_node.get("node_id")
        if not isinstance(node_id, str) or not node_id:
            raise FrontierContractError("every public node must have a non-empty node_id")
        if node_id in seen_node_ids:
            raise FrontierContractError(f"duplicate public node_id: {node_id}")
        seen_node_ids.add(node_id)
        for key in sorted(raw_node, key=str):
            if key in STRUCTURAL_NODE_KEYS:
                continue
            if _is_hidden(raw_node[key]):
                continue
            atoms.append(EvidenceAtom(field=FieldRef(node_id, (str(key),))))

    for raw_edge in public_view.get("edges") or []:
        if not isinstance(raw_edge, Mapping):
            raise FrontierContractError("public_view.edges must contain only objects")
        if any(not isinstance(raw_edge.get(key), str) or not raw_edge.get(key) for key in ("src", "dst", "rel")):
            raise FrontierContractError("every public edge must have non-empty src, dst, and rel")
        atoms.append(EvidenceAtom(edge=EdgeRef.from_dict(dict(raw_edge))))

    labels = [atom.label for atom in atoms]
    if len(labels) != len(set(labels)):
        raise FrontierContractError("public graph contains duplicate evidence atoms")
    return tuple(sorted(atoms, key=lambda atom: atom.label))


def _atom_sets(atoms: Iterable[EvidenceAtom]) -> tuple[set[FieldRef], set[EdgeRef]]:
    fields = {atom.field for atom in atoms if atom.field is not None}
    edges = {atom.edge for atom in atoms if atom.edge is not None}
    return fields, edges


def _view_for_atoms(
    public_view: Mapping[str, Any], atoms: Iterable[EvidenceAtom]
) -> dict[str, Any]:
    fields, edges = _atom_sets(atoms)
    return materialize_sparse_view(dict(public_view), fields, edges)


def _cheapest_first_order(
    public_view: Mapping[str, Any], atoms: Sequence[EvidenceAtom]
) -> tuple[EvidenceAtom, ...]:
    base = disclosure_measure(sparse_skeleton(public_view))
    ranked: list[tuple[tuple[int, int, str], EvidenceAtom]] = []
    for atom in atoms:
        measure = disclosure_measure(_view_for_atoms(public_view, (atom,)))
        ranked.append(
            (
                (
                    measure["canonical_view_bytes"] - base["canonical_view_bytes"],
                    measure["disclosed_evidence_leaf_count"]
                    - base["disclosed_evidence_leaf_count"],
                    atom.label,
                ),
                atom,
            )
        )
    return tuple(atom for _, atom in sorted(ranked, key=lambda row: row[0]))


def _greedy_select(
    public_view: Mapping[str, Any],
    budget: Mapping[str, int],
    ordered_atoms: Sequence[EvidenceAtom],
    *,
    random_stream_sha256: str | None = None,
) -> ControlSelection:
    normalized_budget = {key: int(budget[key]) for key in CAP_KEYS}
    selected: list[EvidenceAtom] = []
    view = sparse_skeleton(public_view)
    measure = disclosure_measure(view)
    if not within_budget(measure, normalized_budget):
        raise FrontierContractError(
            "control selector budget is below the unavoidable sparse skeleton"
        )

    for atom in ordered_atoms:
        candidate_atoms = (*selected, atom)
        candidate_view = _view_for_atoms(public_view, candidate_atoms)
        candidate_measure = disclosure_measure(candidate_view)
        if within_budget(candidate_measure, normalized_budget):
            selected.append(atom)
            view = candidate_view
            measure = candidate_measure

    return ControlSelection(
        view=view,
        disclosure=measure,
        selected_atom_labels=tuple(atom.label for atom in selected),
        candidates_considered=len(ordered_atoms),
        random_stream_sha256=random_stream_sha256,
    )


def select_query_agnostic_view(
    full_view: Mapping[str, Any], budget: Mapping[str, int]
) -> ControlSelection:
    """Prefer complete field/edge rosters without accepting query input.

    Complete rosters are useful generic audit objects because they preserve
    absence and relationship semantics. Residual capacity is filled with cheap
    individual atoms, still without inspecting claims.
    """
    atoms = evidence_atoms(full_view)
    normalized_budget = {key: int(budget[key]) for key in CAP_KEYS}
    skeleton = sparse_skeleton(full_view)
    skeleton_measure = disclosure_measure(skeleton)
    if not within_budget(skeleton_measure, normalized_budget):
        raise FrontierContractError(
            "query-agnostic selector budget is below the unavoidable sparse skeleton"
        )

    grouped: dict[str, list[EvidenceAtom]] = {}
    for atom in atoms:
        family = (
            f"field:{atom.field.path[0]}"
            if atom.field is not None
            else "edges:complete"
        )
        grouped.setdefault(family, []).append(atom)
    ranked_families: list[
        tuple[tuple[int, int, int, str], tuple[EvidenceAtom, ...]]
    ] = []
    for family, family_atoms in grouped.items():
        roster = tuple(sorted(family_atoms, key=lambda atom: atom.label))
        measure = disclosure_measure(_view_for_atoms(full_view, roster))
        ranked_families.append(
            (
                (
                    GENERIC_ROSTER_PRIORITY.get(family, 100),
                    measure["canonical_view_bytes"]
                    - skeleton_measure["canonical_view_bytes"],
                    measure["disclosed_evidence_leaf_count"]
                    - skeleton_measure["disclosed_evidence_leaf_count"],
                    family,
                ),
                roster,
            )
        )

    selected: list[EvidenceAtom] = []
    selected_labels: set[str] = set()
    view = skeleton
    measure = skeleton_measure
    for _, roster in sorted(ranked_families, key=lambda row: row[0]):
        candidate = (*selected, *roster)
        candidate_view = _view_for_atoms(full_view, candidate)
        candidate_measure = disclosure_measure(candidate_view)
        if within_budget(candidate_measure, normalized_budget):
            selected.extend(roster)
            selected_labels.update(atom.label for atom in roster)
            view = candidate_view
            measure = candidate_measure

    residual = tuple(
        atom
        for atom in _cheapest_first_order(full_view, atoms)
        if atom.label not in selected_labels
    )
    for atom in residual:
        candidate = (*selected, atom)
        candidate_view = _view_for_atoms(full_view, candidate)
        candidate_measure = disclosure_measure(candidate_view)
        if within_budget(candidate_measure, normalized_budget):
            selected.append(atom)
            selected_labels.add(atom.label)
            view = candidate_view
            measure = candidate_measure

    return ControlSelection(
        view=view,
        disclosure=measure,
        selected_atom_labels=tuple(atom.label for atom in selected),
        candidates_considered=len(atoms),
    )


def select_seeded_random_view(
    full_view: Mapping[str, Any],
    budget: Mapping[str, int],
    *,
    seed: int,
    unit_key: str,
) -> ControlSelection:
    """Select a deterministic seeded permutation without accepting query data."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise FrontierContractError("random selector seed must be an integer")
    if not isinstance(unit_key, str) or not unit_key:
        raise FrontierContractError("random selector unit_key must be non-empty")
    atoms = list(evidence_atoms(full_view))
    stream_payload = {
        "method": SEEDED_RANDOM,
        "seed": seed,
        "unit_key": unit_key,
        "candidate_atom_labels": [atom.label for atom in atoms],
    }
    stream_hash = hashlib.sha256(canonical_json(stream_payload).encode("utf-8")).hexdigest()
    random.Random(int(stream_hash, 16)).shuffle(atoms)
    return _greedy_select(
        full_view,
        budget,
        atoms,
        random_stream_sha256=stream_hash,
    )


def _visible_path(node: Mapping[str, Any], path: tuple[str, ...]) -> bool:
    current: Any = node
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return False
        current = current[key]
    return not _is_hidden(current)


def reference_answerable_claim_ids(
    full_packet: Mapping[str, Any], selected_view: Mapping[str, Any]
) -> tuple[str, ...]:
    """Score selected evidence against plans compiled from the complete public graph.

    Compiling against FullTrace is important for negative and relationship claims:
    a sparse view cannot redefine an omitted edge or call as if it never existed.
    """
    projected = public_selection_projection(dict(full_packet))
    plans = compile_claim_plans(projected)
    nodes = {
        str(node.get("node_id")): node
        for node in selected_view.get("nodes") or []
        if isinstance(node, Mapping) and node.get("node_id")
    }
    edges = {
        EdgeRef.from_dict(dict(edge))
        for edge in selected_view.get("edges") or []
        if isinstance(edge, Mapping)
    }
    answerable = []
    for plan in plans:
        if not plan.available:
            continue
        fields_present = all(
            ref.node_id in nodes and _visible_path(nodes[ref.node_id], ref.path)
            for ref in plan.fields
        )
        if fields_present and set(plan.edges) <= edges:
            answerable.append(plan.claim_id)
    return tuple(sorted(answerable))


def frontier_packet(
    full_packet: Mapping[str, Any], selected_view: Mapping[str, Any]
) -> dict[str, Any]:
    """Build the method-neutral hypothetical packet used for whole-packet costs."""
    packet = copy.deepcopy(dict(full_packet))
    packet["disclosure_policy"] = FRONTIER_PACKET_POLICY
    packet["public_view"] = copy.deepcopy(dict(selected_view))
    return packet


def _selection(
    *,
    method: str,
    seed: int | None,
    full_packet: Mapping[str, Any],
    view: dict[str, Any],
    disclosure: dict[str, int],
    target_budget: Mapping[str, int],
    cost_match_budget: Mapping[str, int],
    selected_item_count: int,
    candidates_considered: int,
    random_stream_sha256: str | None = None,
) -> FrontierSelection:
    measured = disclosure_measure(view)
    if measured != disclosure:
        raise FrontierContractError(f"{method} returned stale disclosure accounting")
    if not within_budget(measured, dict(target_budget)):
        raise FrontierContractError(f"{method} exceeded the target budget")
    if not within_budget(measured, dict(cost_match_budget)):
        raise FrontierContractError(f"{method} exceeded the cost-match budget")
    packet_account = account_transmitted_packet(frontier_packet(full_packet, view))
    return FrontierSelection(
        method=method,
        seed=seed,
        view=view,
        disclosure=measured,
        target_budget={key: int(target_budget[key]) for key in CAP_KEYS},
        cost_match_budget={key: int(cost_match_budget[key]) for key in CAP_KEYS},
        selected_item_count=selected_item_count,
        candidates_considered=candidates_considered,
        reference_answerable_claim_ids=reference_answerable_claim_ids(
            full_packet, view
        ),
        whole_packet_accounting=packet_account,
        random_stream_sha256=random_stream_sha256,
    )


def matched_selector_frontier_point(
    full_packet: Mapping[str, Any],
    metadata_packet: Mapping[str, Any],
    *,
    budget_fraction: float,
    unit_key: str,
    random_seeds: Sequence[int] = DEFAULT_RANDOM_SEEDS,
) -> tuple[FrontierSelection, ...]:
    """Return paired selectors under a per-unit realized QueryAware cost cap."""
    if canonical_json(full_packet.get("audit_claims") or []) != canonical_json(
        metadata_packet.get("audit_claims") or []
    ):
        raise FrontierContractError("FullTrace and MetadataOnly claim contracts differ")
    if not random_seeds or len(set(random_seeds)) != len(random_seeds):
        raise FrontierContractError("random selector seeds must be non-empty and unique")

    target_budget = interpolated_budget(
        full_packet.get("public_view") or {},
        metadata_packet.get("public_view") or {},
        budget_fraction,
    )
    query = select_query_view(dict(full_packet), target_budget)
    if query.blockers:
        raise FrontierContractError(
            f"QueryAwareAEP returned blockers for {unit_key}: {list(query.blockers)}"
        )
    realized_cap = {key: query.disclosure[key] for key in CAP_KEYS}
    selections = [
        _selection(
            method=QUERY_AWARE,
            seed=None,
            full_packet=full_packet,
            view=query.view,
            disclosure=query.disclosure,
            target_budget=target_budget,
            cost_match_budget=realized_cap,
            selected_item_count=len(query.selected_claim_ids),
            candidates_considered=query.subsets_considered,
        )
    ]

    agnostic = select_query_agnostic_view(
        full_packet.get("public_view") or {}, realized_cap
    )
    selections.append(
        _selection(
            method=QUERY_AGNOSTIC,
            seed=None,
            full_packet=full_packet,
            view=agnostic.view,
            disclosure=agnostic.disclosure,
            target_budget=target_budget,
            cost_match_budget=realized_cap,
            selected_item_count=len(agnostic.selected_atom_labels),
            candidates_considered=agnostic.candidates_considered,
        )
    )

    for seed in random_seeds:
        random_selection = select_seeded_random_view(
            full_packet.get("public_view") or {},
            realized_cap,
            seed=seed,
            unit_key=unit_key,
        )
        selections.append(
            _selection(
                method=SEEDED_RANDOM,
                seed=seed,
                full_packet=full_packet,
                view=random_selection.view,
                disclosure=random_selection.disclosure,
                target_budget=target_budget,
                cost_match_budget=realized_cap,
                selected_item_count=len(random_selection.selected_atom_labels),
                candidates_considered=random_selection.candidates_considered,
                random_stream_sha256=random_selection.random_stream_sha256,
            )
        )

    query_packet_bytes = selections[0].whole_packet_accounting[
        "total_transmitted_packet"
    ]["canonical_packet_bytes"]
    for selection in selections[1:]:
        if selection.whole_packet_accounting["total_transmitted_packet"][
            "canonical_packet_bytes"
        ] > query_packet_bytes:
            raise FrontierContractError(
                f"{selection.method} exceeded QueryAwareAEP whole-packet bytes"
            )
    return tuple(selections)


def summarize_claim_items(
    rows: Iterable[Mapping[str, Any]], *, utility_alpha: float = 0.5
) -> dict[str, float | None]:
    normalized = list(rows)
    return aggregate_claim_metrics(
        (
            ClaimMetric(
                answered=bool(row["answered"]),
                accuracy_credit=float(row["accuracy_credit"]),
                overclaim=bool(row.get("overclaim", False)),
            )
            for row in normalized
        ),
        utility_alpha=utility_alpha,
    )


def equal_source_cluster_macro(
    rows: Iterable[Mapping[str, Any]], *, value_key: str
) -> dict[str, Any]:
    """Average repeats within cluster, clusters within source, then sources."""
    grouped: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    n_rows = 0
    for row in rows:
        for key in ("source", "cluster_id", value_key):
            if key not in row:
                raise FrontierContractError(f"aggregate row is missing {key!r}")
        source = str(row["source"])
        cluster_id = str(row["cluster_id"])
        value = float(row[value_key])
        if not source or not cluster_id or not math.isfinite(value):
            raise FrontierContractError("aggregate source, cluster, and value must be valid")
        grouped[source][cluster_id].append(value)
        n_rows += 1
    if not grouped:
        raise FrontierContractError("cannot aggregate an empty frontier")

    by_source: dict[str, float] = {}
    clusters_by_source: dict[str, int] = {}
    for source in sorted(grouped):
        cluster_means = [
            sum(values) / len(values)
            for _, values in sorted(grouped[source].items())
        ]
        by_source[source] = sum(cluster_means) / len(cluster_means)
        clusters_by_source[source] = len(cluster_means)
    return {
        "estimate": sum(by_source.values()) / len(by_source),
        "by_source": by_source,
        "clusters_by_source": clusters_by_source,
        "n_sources": len(by_source),
        "n_clusters": sum(clusters_by_source.values()),
        "n_rows": n_rows,
        "estimand": "equal_source_cluster_macro",
    }
