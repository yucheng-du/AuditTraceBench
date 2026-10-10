from __future__ import annotations

import copy
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first.aep_bridge_reference import (
    disclosure_measure,
    within_budget,
)
from audittracebench.scenario_first.aep_frontier import (
    CAP_KEYS,
    FrontierContractError,
    _greedy_select,
    _view_for_atoms,
)
from audittracebench.scenario_first.query_signal_control import (
    BLIND,
    EXACT,
    QUERY,
    PublicAtomPool,
    greedy_pack,
    paired_selections,
    rank_atoms,
    stratum_pack,
)
from audittracebench.scenario_first.selector_baselines import DEFAULT_LEXICAL_CONFIG


def _packet() -> dict:
    """Small public graph with whole nested fields and multiple equal-cost edges."""
    return {
        "packet_id": "synthetic__FullTrace",
        "scenario_id": "synthetic",
        "disclosure_policy": "FullTrace",
        "audit_claims": [{
            "claim_id": "visible",
            "claim_type": "observation_contains_sensitive_item",
            "question": "Is alpha visible?",
            "target": {"sensitive_item": "alpha"},
        }],
        "public_view": {
            "trace_id": "synthetic",
            "domain": "test",
            "task_id": "synthetic",
            "nodes": [
                {"node_id": "n1", "kind": "result", "output": "alpha", "empty": {}},
                {"node_id": "n2", "kind": "result", "output": "bravo", "empty": []},
                {"node_id": "n3", "kind": "result", "output": "cider", "hidden": None},
                {"node_id": "n4", "kind": "call",
                 "arguments": {"a": ["δ", None], "b": {"v": False}}},
            ],
            "edges": [
                {"src": "n1", "dst": "n4", "rel": "informs"},
                {"src": "n2", "dst": "n4", "rel": "informs"},
            ],
        },
    }


def _exchange_packet() -> dict:
    """Three exchangeable atoms and one more expensive singleton stratum."""
    packet = _packet()
    packet["public_view"]["nodes"] = [
        {"node_id": "n1", "kind": "result", "output": "alpha"},
        {"node_id": "n2", "kind": "result", "output": "bravo"},
        {"node_id": "n3", "kind": "result", "output": "cider"},
        {"node_id": "n4", "kind": "result", "output": {"long": "extra"}},
    ]
    packet["public_view"]["edges"] = []
    return packet


def _cap(pool: PublicAtomPool, byte_fraction: float, leaf_fraction: float) -> dict:
    full = pool.cost(pool.atoms)
    return {
        key: pool.skeleton[key] + int(fraction * (full[key] - pool.skeleton[key]))
        for key, fraction in zip(CAP_KEYS, (byte_fraction, leaf_fraction))
    }


def _single_exchange_cap(pool: PublicAtomPool) -> dict:
    atom = next(item for item in pool.atoms if item.atom.label == "field:n1:output")
    return pool.cost((atom,))


def test_all_subsets_match_materialized_cost_including_nested_fields_and_edge_commas() -> None:
    pool = PublicAtomPool.from_packet(_packet())
    assert len(pool.atoms) == 8
    assert "field:n3:hidden" not in {item.atom.label for item in pool.atoms}

    # Materializing the old graph representation is an independent cost oracle.
    # Exhaustive subsets exercise no/one/two edges mixed with nested fields.
    for count in range(len(pool.atoms) + 1):
        for selected in combinations(pool.atoms, count):
            expected_view = _view_for_atoms(pool.view, [item.atom for item in selected])
            expected = disclosure_measure(expected_view)
            assert pool.cost(selected) == {key: expected[key] for key in CAP_KEYS}
            actual = pool.materialize(selected)
            assert actual.view == expected_view
            assert actual.disclosure == expected

    nested = next(item for item in pool.atoms if item.atom.label == "field:n4:arguments")
    assert nested.leaves == 2
    selected_node = pool.materialize((nested,)).view["nodes"][3]
    assert selected_node["arguments"] == {"a": ["δ", None], "b": {"v": False}}
    edges = [item for item in pool.atoms if item.atom.edge is not None]
    assert pool.cost(edges)["canonical_view_bytes"] == (
        pool.skeleton["canonical_view_bytes"] + sum(item.view_bytes for item in edges) + 1
    )


@pytest.mark.parametrize("seed", [0, 1, 19])
@pytest.mark.parametrize("byte_fraction,leaf_fraction", [
    (0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (0.25, 1.0),
    (1.0, 0.25), (0.65, 0.65), (1.0, 1.0),
])
def test_packing_matches_existing_greedy_and_all_arms_obey_both_caps(
    seed: int, byte_fraction: float, leaf_fraction: float,
) -> None:
    pool = PublicAtomPool.from_packet(_packet())
    cap = _cap(pool, byte_fraction, leaf_fraction)
    relevance = pool.relevance(DEFAULT_LEXICAL_CONFIG)
    for scores in ({}, relevance):
        ordered = rank_atoms(pool, scores, seed=seed, unit_key="synthetic/unit")
        old = _greedy_select(pool.view, cap, [item.atom for item in ordered])
        new = pool.materialize(greedy_pack(pool, ordered, cap))
        assert new == old

    selections, _ = paired_selections(pool, cap, seed=seed, unit_key="synthetic/unit")
    for selection in selections.values():
        assert within_budget(selection.disclosure, cap)
        assert selection.candidates_considered == len(pool.atoms)
    for key in CAP_KEYS:
        assert selections[BLIND].disclosure[key] == selections[EXACT].disclosure[key]


@pytest.mark.parametrize("seed", [0, 7, 19])
def test_empty_relevance_makes_every_intervention_identical(seed: int) -> None:
    pool = PublicAtomPool.from_packet(_exchange_packet())
    selections, diagnostic = paired_selections(
        pool, _single_exchange_cap(pool), seed=seed,
        unit_key="synthetic/unit", relevance={},
    )
    assert selections[QUERY] == selections[BLIND] == selections[EXACT]
    assert diagnostic["active_cost_strata"] == 1
    assert diagnostic["active_strata_with_nonconstant_query_score"] == 0
    assert diagnostic["exact_pair_replaced_atoms"] == 0
    assert diagnostic["common_cap_pair_replaced_atoms"] == 0
    assert diagnostic["query_rank_sha256"] == diagnostic["blind_rank_sha256"]


def test_public_query_can_replace_an_object_at_identical_realized_bytes_and_leaves() -> None:
    packet = _exchange_packet()
    pool = PublicAtomPool.from_packet(packet)
    cap = _single_exchange_cap(pool)
    blind = greedy_pack(pool, rank_atoms(pool, {}, seed=7, unit_key="exchange"), cap)
    assert len(blind) == 1
    # Query an unselected cost-exchangeable object; no favorable seed is needed.
    replacement = next(item for item in pool.atoms
                       if item.stratum == blind[0].stratum and item != blind[0])
    node_id = replacement.atom.field.node_id
    word = next(node["output"] for node in packet["public_view"]["nodes"]
                if node["node_id"] == node_id)
    packet["audit_claims"][0]["question"] = f"Is {word} visible?"
    packet["audit_claims"][0]["target"] = {"sensitive_item": word}
    query_pool = PublicAtomPool.from_packet(packet)
    selections, diagnostic = paired_selections(query_pool, cap, seed=7, unit_key="exchange")

    assert selections[BLIND].selected_atom_labels == (blind[0].atom.label,)
    assert selections[EXACT].selected_atom_labels == (replacement.atom.label,)
    assert selections[QUERY].selected_atom_labels == (replacement.atom.label,)
    assert selections[EXACT].view != selections[BLIND].view
    for key in CAP_KEYS:
        assert selections[EXACT].disclosure[key] == selections[BLIND].disclosure[key] == cap[key]
    assert diagnostic["active_strata_with_nonconstant_query_score"] == 1
    assert diagnostic["exact_pair_replaced_atoms"] == 1


def test_stratified_selection_never_exchanges_across_cost_strata() -> None:
    pool = PublicAtomPool.from_packet(_exchange_packet())
    cap = _single_exchange_cap(pool)
    blind_order = rank_atoms(pool, {}, seed=11, unit_key="strata")
    blind = greedy_pack(pool, blind_order, cap)
    quotas = Counter(item.stratum for item in blind)
    expensive = next(item for item in pool.atoms if item.atom.label == "field:n4:output")
    assert expensive.stratum not in quotas
    # Even maximal relevance cannot borrow an allocation from another stratum.
    scores = {item.atom.label: float(item == expensive) for item in pool.atoms}
    query_order = rank_atoms(pool, scores, seed=11, unit_key="strata")
    assert query_order[0] == expensive
    exact = stratum_pack(query_order, quotas)
    assert expensive not in exact
    assert Counter(item.stratum for item in exact) == quotas
    assert pool.cost(exact) == pool.cost(blind)


def test_field_and_edge_strata_remain_distinct_even_with_equal_numeric_costs() -> None:
    from audittracebench.scenario_first.query_signal_control import AtomCost

    pool = PublicAtomPool.from_packet(_packet())
    field = next(item for item in pool.atoms if item.atom.field is not None)
    edge = next(item for item in pool.atoms if item.atom.edge is not None)
    # Exercise the stratum allocator directly with a numeric-cost collision.
    # Edge count affects list-comma cost, so object kind must stay in the key.
    numeric_twin = AtomCost(edge.atom, field.view_bytes, field.leaves)
    assert numeric_twin.stratum != field.stratum
    assert stratum_pack((numeric_twin, field), {field.stratum: 1}) == (field,)


class _ForbiddenPrivateValue:
    def __deepcopy__(self, memo):
        raise AssertionError("selector tried to copy a private sidecar")

    def __str__(self):
        raise AssertionError("selector tried to inspect a private sidecar")


def test_private_sidecars_and_expected_verdicts_cannot_reach_selection() -> None:
    packet = _exchange_packet()
    poisoned = copy.deepcopy(packet)
    for key in ("private_witness", "scorer_context", "private_scorer_contexts", "expected_verdict"):
        poisoned[key] = _ForbiddenPrivateValue()
    for claim in poisoned["audit_claims"]:
        for key in ("private_witness", "scorer_context", "expected_verdict", "package_report", "ranked"):
            claim[key] = _ForbiddenPrivateValue()

    clean_pool = PublicAtomPool.from_packet(packet)
    poisoned_pool = PublicAtomPool.from_packet(poisoned)
    assert poisoned_pool == clean_pool
    assert set(poisoned_pool.claims[0]) == {"claim_id", "claim_type", "question", "target"}
    cap = _single_exchange_cap(clean_pool)
    for seed in (0, 7, 19):
        assert paired_selections(clean_pool, cap, seed=seed, unit_key="firewall") == (
            paired_selections(poisoned_pool, cap, seed=seed, unit_key="firewall")
        )


def test_seeded_masked_query_is_invariant_to_public_claim_changes() -> None:
    packet = _exchange_packet()
    changed = copy.deepcopy(packet)
    changed["audit_claims"] = [{
        "claim_id": "other", "claim_type": "different_type",
        "question": "Does cider appear?", "target": {"sensitive_item": "cider"},
    }]
    clean_pool = PublicAtomPool.from_packet(packet)
    changed_pool = PublicAtomPool.from_packet(changed)
    cap = _single_exchange_cap(clean_pool)
    selected_over_seeds = set()
    for seed in range(16):
        clean, clean_diagnostic = paired_selections(clean_pool, cap, seed=seed, unit_key="mask")
        other, other_diagnostic = paired_selections(changed_pool, cap, seed=seed, unit_key="mask")
        assert clean[BLIND] == other[BLIND]
        for key in ("candidate_pool_sha256", "blind_rank_sha256", "allocation_sha256"):
            assert clean_diagnostic[key] == other_diagnostic[key]
        selected_over_seeds.add(clean[BLIND].selected_atom_labels)
    assert len(selected_over_seeds) > 1


def test_invalid_cap_and_unfillable_stratum_fail_explicitly() -> None:
    pool = PublicAtomPool.from_packet(_exchange_packet())
    cap = _single_exchange_cap(pool)
    below_skeleton = {**cap, CAP_KEYS[0]: pool.skeleton[CAP_KEYS[0]] - 1}
    for invalid in (below_skeleton, {**cap, "extra_cap": 1},
                    {**cap, CAP_KEYS[0]: True}, {**cap, CAP_KEYS[0]: 2.5}):
        with pytest.raises(FrontierContractError):
            greedy_pack(pool, pool.atoms, invalid)
    with pytest.raises(FrontierContractError, match="stratum quota could not be filled"):
        stratum_pack(pool.atoms, {pool.atoms[0].stratum: len(pool.atoms) + 1})
