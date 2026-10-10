"""Post-hoc query-signal interventions with common public evidence atoms.

The cap is supplied independently of any claim-aware output. Query masking
changes only lexical relevance; the candidate atoms, tie stream and packing
rule are shared. A second intervention fixes the query-blind allocation to
exact (field/edge, bytes, leaves) strata before changing within-stratum order.
It estimates lexical selection among cost-exchangeable objects, not the causal
effect of QueryAwareAEP's hand-written compiler.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from audittracebench.scenario_first.aep_bridge_reference import (
    canonical_sha256,
    disclosure_measure,
    public_selection_projection,
    within_budget,
)
from audittracebench.scenario_first.aep_frontier import (
    CAP_KEYS,
    ControlSelection,
    EvidenceAtom,
    FrontierContractError,
    _view_for_atoms,
    evidence_atoms,
    sparse_skeleton,
)
from audittracebench.scenario_first.selector_baselines import (
    DEFAULT_LEXICAL_CONFIG,
    LexicalConfig,
    _nodes_by_id,
    lexical_atom_order,
)

BLIND = "MaskedQuery"
QUERY = "QueryLexical"
EXACT = "CostStratifiedQueryLexical"


@dataclass(frozen=True)
class AtomCost:
    atom: EvidenceAtom
    view_bytes: int
    leaves: int

    @property
    def stratum(self) -> tuple[bool, int, int]:
        return (self.atom.edge is not None, self.view_bytes, self.leaves)


@dataclass
class PublicAtomPool:
    """Projection-only state: no packet sidecars, contexts or expected verdicts."""

    view: dict[str, Any]
    claims: list[dict[str, Any]]
    atoms: tuple[AtomCost, ...]
    skeleton: dict[str, int]

    @classmethod
    def from_packet(cls, packet: Mapping[str, Any]) -> PublicAtomPool:
        projected = public_selection_projection(dict(packet))
        view = projected["public_view"]
        skeleton = disclosure_measure(sparse_skeleton(view))
        costs = []
        for atom in evidence_atoms(view):
            measure = disclosure_measure(_view_for_atoms(view, (atom,)))
            costs.append(AtomCost(
                atom,
                measure["canonical_view_bytes"] - skeleton["canonical_view_bytes"],
                measure["disclosed_evidence_leaf_count"]
                - skeleton["disclosed_evidence_leaf_count"],
            ))
        pool = cls(view, projected["audit_claims"], tuple(costs), skeleton)
        # Top-level fields are disjoint. Edges share just the first list comma.
        # This validation also rejects accidental reuse with nested atomization.
        pool.materialize(pool.atoms)
        return pool

    def cost(self, selected: Sequence[AtomCost]) -> dict[str, int]:
        n_edges = sum(item.atom.edge is not None for item in selected)
        return {
            "canonical_view_bytes": self.skeleton["canonical_view_bytes"]
            + sum(item.view_bytes for item in selected) + max(0, n_edges - 1),
            "disclosed_evidence_leaf_count": self.skeleton[
                "disclosed_evidence_leaf_count"
            ] + sum(item.leaves for item in selected),
        }

    def materialize(self, selected: Sequence[AtomCost]) -> ControlSelection:
        view = _view_for_atoms(self.view, [item.atom for item in selected])
        measure = disclosure_measure(view)
        if {key: measure[key] for key in CAP_KEYS} != self.cost(selected):
            raise FrontierContractError("top-level atom cost additivity failed")
        return ControlSelection(
            view, measure, tuple(item.atom.label for item in selected), len(self.atoms)
        )

    def relevance(self, config: LexicalConfig) -> dict[str, float]:
        return dict((atom.label, score) for score, atom in lexical_atom_order(
            self.claims, [item.atom for item in self.atoms],
            _nodes_by_id(self.view), config,
        ))

    def diagnostics(self) -> dict[str, int]:
        sizes = Counter(item.stratum for item in self.atoms)
        return {
            "candidate_atoms": len(self.atoms),
            "cost_strata": len(sizes),
            "atoms_in_nonsingleton_cost_strata": sum(n for n in sizes.values() if n > 1),
        }


def _tie_keys(pool: PublicAtomPool, seed: int, unit_key: str) -> dict[str, str]:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise FrontierContractError("seed must be an integer")
    if not unit_key:
        raise FrontierContractError("unit_key must be nonempty")
    return {item.atom.label: canonical_sha256({
        "experiment": "query_signal_control_v1", "seed": seed,
        "unit_key": unit_key, "atom": item.atom.label,
    }) for item in pool.atoms}


def rank_atoms(
    pool: PublicAtomPool, relevance: Mapping[str, float], *, seed: int, unit_key: str,
) -> tuple[AtomCost, ...]:
    """Identical ranking with actual relevance or the all-zero masked query."""
    ties = _tie_keys(pool, seed, unit_key)
    return tuple(sorted(pool.atoms, key=lambda item: (
        -relevance.get(item.atom.label, 0.0), ties[item.atom.label], item.atom.label,
    )))


def greedy_pack(
    pool: PublicAtomPool, ordered: Sequence[AtomCost], budget: Mapping[str, int],
) -> tuple[AtomCost, ...]:
    """Shared two-cap greedy fill, equivalent to aep_frontier._greedy_select."""
    if set(budget) != set(CAP_KEYS) or any(
        isinstance(budget[key], bool) or not isinstance(budget[key], int)
        for key in CAP_KEYS
    ):
        raise FrontierContractError("budget requires exactly two integer cap dimensions")
    if not within_budget(pool.skeleton, dict(budget)):
        raise FrontierContractError("budget is below the sparse skeleton")
    selected: list[AtomCost] = []
    for item in ordered:
        if within_budget(pool.cost((*selected, item)), dict(budget)):
            selected.append(item)
    return tuple(selected)


def stratum_pack(
    ordered: Sequence[AtomCost], quotas: Mapping[tuple[bool, int, int], int],
) -> tuple[AtomCost, ...]:
    """Select the same number from each exact-cost stratum under either query."""
    selected = []
    used: Counter = Counter()
    for item in ordered:
        if used[item.stratum] < quotas.get(item.stratum, 0):
            selected.append(item)
            used[item.stratum] += 1
    if dict(used) != {key: value for key, value in quotas.items() if value}:
        raise FrontierContractError("stratum quota could not be filled")
    return tuple(selected)


def paired_selections(
    pool: PublicAtomPool, budget: Mapping[str, int], *, seed: int, unit_key: str,
    config: LexicalConfig = DEFAULT_LEXICAL_CONFIG,
    relevance: Mapping[str, float] | None = None,
) -> tuple[dict[str, ControlSelection], dict[str, Any]]:
    """Run query mask and exact-spend interventions using only public state."""
    blind_order = rank_atoms(pool, {}, seed=seed, unit_key=unit_key)
    query_order = rank_atoms(
        pool, pool.relevance(config) if relevance is None else relevance,
        seed=seed, unit_key=unit_key,
    )
    blind = greedy_pack(pool, blind_order, budget)
    query = greedy_pack(pool, query_order, budget)
    quotas = Counter(item.stratum for item in blind)
    # Both stratum arms share the same allocator; masking exactly recovers blind.
    masked_stratum = stratum_pack(blind_order, quotas)
    if set(masked_stratum) != set(blind):
        raise FrontierContractError("masked stratum arm differs from its blind allocation")
    exact = stratum_pack(query_order, quotas)
    selections = {
        BLIND: pool.materialize(blind), QUERY: pool.materialize(query),
        EXACT: pool.materialize(exact),
    }
    for key in CAP_KEYS:
        if selections[BLIND].disclosure[key] != selections[EXACT].disclosure[key]:
            raise FrontierContractError("exact-spend pair has unequal disclosure")
    sizes = Counter(item.stratum for item in pool.atoms)
    active = {key for key, n in quotas.items() if 0 < n < sizes[key]}
    label_sets = {key: set(value.selected_atom_labels) for key, value in selections.items()}
    by_stratum: dict[tuple[bool, int, int], list[AtomCost]] = defaultdict(list)
    for item in pool.atoms:
        by_stratum[item.stratum].append(item)
    scores = pool.relevance(config) if relevance is None else relevance
    signal_strata = {key for key in active if len({
        scores.get(item.atom.label, 0.0) for item in by_stratum[key]
    }) > 1}
    diagnostics = {
        "active_cost_strata": len(active),
        "active_strata_with_nonconstant_query_score": len(signal_strata),
        "selected_atoms_in_active_strata": sum(quotas[key] for key in active),
        "exact_pair_replaced_atoms": len(label_sets[EXACT] - label_sets[BLIND]),
        "common_cap_pair_replaced_atoms": len(label_sets[QUERY] - label_sets[BLIND]),
        "candidate_pool_sha256": canonical_sha256([
            {"label": item.atom.label, "stratum": item.stratum} for item in pool.atoms
        ]),
        "blind_rank_sha256": canonical_sha256([item.atom.label for item in blind_order]),
        "query_rank_sha256": canonical_sha256([item.atom.label for item in query_order]),
        "allocation_sha256": canonical_sha256([
            {"stratum": key, "quota": value} for key, value in sorted(quotas.items())
        ]),
    }
    return selections, diagnostics
