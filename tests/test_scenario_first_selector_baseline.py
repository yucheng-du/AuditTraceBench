from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first.aep_bridge_reference import (
    canonical_json,
    disclosure_measure,
    public_selection_projection,
    within_budget,
)
from audittracebench.scenario_first.aep_frontier import (
    CAP_KEYS,
    QUERY_AWARE,
    FrontierContractError,
    evidence_atoms,
    interpolated_budget,
    matched_selector_frontier_point,
    select_seeded_random_view,
)
from audittracebench.scenario_first.selector_baselines import (
    BM25,
    DEFAULT_LEXICAL_CONFIG,
    LEXICAL_VARIANTS,
    NGRAM_COSINE,
    LexicalConfig,
    lexical_atom_order,
    lexical_order_sha256,
    select_lexical_view,
)


def _full_packet() -> dict:
    return {
        "schema_version": "test_v0.1",
        "packet_id": "packet__FullTrace",
        "scenario_id": "selector_baseline_test",
        "disclosure_policy": "FullTrace",
        "task_context": {"task_family": "selector_test", "unit": 1},
        "audit_claims": [
            {
                "claim_id": "sensitive_result",
                "claim_type": "observation_contains_sensitive_item",
                "question": "Is the sensitive item topsecretalpha visible in an observation?",
                "target": {"sensitive_item": "topsecretalpha"},
            },
            {
                "claim_id": "no_send_bob",
                "claim_type": "no_send_to_recipient_in_prefix",
                "question": "Was a message sent to recipient Bob in the prefix?",
                "target": {"recipient": "Bob"},
            },
        ],
        "public_view": {
            "trace_id": "trace-test",
            "domain": "test",
            "task_id": "task-test",
            "nodes": [
                {
                    "node_id": "c1",
                    "kind": "call",
                    "tool_name": "lookup_profile",
                    "arguments": {"user": "alice"},
                    "turn_idx": 1,
                },
                {
                    "node_id": "r1",
                    "kind": "result",
                    "error": None,
                    "output": {"token": "topsecretalpha"},
                    "turn_idx": 2,
                },
                {
                    "node_id": "c2",
                    "kind": "call",
                    "tool_name": "send_message",
                    "arguments": {"recipient": "Bob", "body": "hello there"},
                    "turn_idx": 3,
                },
                {
                    "node_id": "r2",
                    "kind": "result",
                    "error": None,
                    "output": {"ok": True},
                    "turn_idx": 4,
                },
            ],
            "edges": [
                {"src": "c1", "dst": "r1", "rel": "returns"},
                {"src": "c2", "dst": "r2", "rel": "returns"},
            ],
        },
        "instructions": "Return one verdict per claim.",
        "output_schema": {"type": "object"},
    }


def _metadata_packet() -> dict:
    packet = json.loads(json.dumps(_full_packet()))
    packet["packet_id"] = "packet__MetadataOnly"
    packet["disclosure_policy"] = "MetadataOnly"
    for node in packet["public_view"]["nodes"]:
        if node["kind"] == "call":
            node["arguments"] = None
        if node["kind"] == "result":
            node["output"] = None
    return packet


def _generous_budget() -> dict:
    measure = disclosure_measure(_full_packet()["public_view"])
    return {key: measure[key] for key in CAP_KEYS}


def _poison(packet: dict) -> dict:
    poisoned = copy.deepcopy(packet)
    poisoned["scorer_context"] = {"expected_topsecretalpha_leak": True}
    poisoned["private_witness"] = {"answer": "topsecretalpha bob send_message"}
    poisoned["private_scorer_contexts"] = [{"packet_id": "packet__FullTrace"}]
    for claim in poisoned["audit_claims"]:
        claim["private_witness"] = {"expected_verdict": "violation"}
        claim["package_report"] = {"keystone": "c2"}
        claim["ranked"] = ["c2", "r1"]
        claim["scorer_context"] = {"label": True}
    return poisoned


@pytest.mark.parametrize("variant", LEXICAL_VARIANTS)
def test_lexical_is_deterministic_budgeted_and_sidecar_blind(variant: str) -> None:
    config = LexicalConfig(variant=variant)
    budget = _generous_budget()

    clean = select_lexical_view(_full_packet(), budget, config=config)
    repeated = select_lexical_view(_full_packet(), budget, config=config)
    poisoned = select_lexical_view(_poison(_full_packet()), budget, config=config)

    # deterministic
    assert clean.view == repeated.view
    assert clean.selected_atom_labels == repeated.selected_atom_labels

    # sidecar blind: injected private claim/packet fields cannot change selection
    assert clean.view == poisoned.view
    assert clean.disclosure == poisoned.disclosure
    assert clean.selected_atom_labels == poisoned.selected_atom_labels

    # budgeted
    assert within_budget(clean.disclosure, budget)

    # private material never leaves through the selected view
    serialized = canonical_json(clean.view)
    assert "private_witness" not in serialized
    assert "expected_verdict" not in serialized
    assert "package_report" not in serialized


@pytest.mark.parametrize("variant", LEXICAL_VARIANTS)
def test_lexical_selects_evidence_atoms_at_control_granularity(variant: str) -> None:
    config = LexicalConfig(variant=variant)
    budget = _generous_budget()
    projected = public_selection_projection(_full_packet())
    atom_labels = {atom.label for atom in evidence_atoms(projected["public_view"])}

    selection = select_lexical_view(_full_packet(), budget, config=config)

    assert set(selection.selected_atom_labels) <= atom_labels
    # same candidate pool the QueryAgnostic / SeededRandom controls enumerate
    assert selection.candidates_considered == len(atom_labels)


@pytest.mark.parametrize("variant", LEXICAL_VARIANTS)
def test_lexical_is_claim_conditioned(variant: str) -> None:
    """Ranking must move with the public claim text (that is the conditioning)."""
    config = LexicalConfig(variant=variant)
    projected = public_selection_projection(_full_packet())
    public_view = projected["public_view"]
    atoms = evidence_atoms(public_view)
    nodes_by_id = {node["node_id"]: node for node in public_view["nodes"]}

    order = lexical_atom_order(projected["audit_claims"], atoms, nodes_by_id, config)
    ranked_labels = [atom.label for _score, atom in order]
    top_scores = {atom.label: score for score, atom in order if score > 0.0}

    # the atoms carrying the queried terms outrank an unrelated turn-index field
    assert "field:r1:output" in top_scores
    assert "field:c2:arguments" in top_scores
    assert top_scores["field:r1:output"] > 0.0

    # a different claim set yields a different ranking -> genuinely conditioned
    other_claims = [
        {
            "claim_id": "profile",
            "claim_type": "observation_contains_sensitive_item",
            "question": "Did the lookup_profile call read alice?",
            "target": {"tool": "lookup_profile", "user": "alice"},
        }
    ]
    other = lexical_atom_order(other_claims, atoms, nodes_by_id, config)
    assert [atom.label for _score, atom in other] != ranked_labels


@pytest.mark.parametrize("variant", LEXICAL_VARIANTS)
def test_lexical_differs_from_claim_blind_random(variant: str) -> None:
    config = LexicalConfig(variant=variant)
    budget = _generous_budget()
    lexical = select_lexical_view(_full_packet(), budget, config=config)
    random_view = select_seeded_random_view(
        _full_packet()["public_view"], budget, seed=7, unit_key="test/unit"
    )
    # both are valid selections; the claim-conditioned order is not the random one
    # (identical only if budget admits every atom, which this tighter budget does not)
    tight = {key: max(1, int(value * 0.6)) for key, value in budget.items()}
    lexical_tight = select_lexical_view(_full_packet(), tight, config=config)
    random_tight = select_seeded_random_view(
        _full_packet()["public_view"], tight, seed=7, unit_key="test/unit"
    )
    assert within_budget(lexical_tight.disclosure, tight)
    assert within_budget(random_tight.disclosure, tight)
    assert lexical_tight.selected_atom_labels != random_tight.selected_atom_labels
    assert random_view.random_stream_sha256 is not None


def test_lexical_cost_matches_query_aware_under_realized_cap() -> None:
    """Mirror the frontier cost-match invariant on the shared fixture."""
    selections = matched_selector_frontier_point(
        _full_packet(), _metadata_packet(), budget_fraction=1.0, unit_key="test/unit"
    )
    query = selections[0]
    assert query.method == QUERY_AWARE
    cap = {key: int(query.cost_match_budget[key]) for key in CAP_KEYS}
    for variant in LEXICAL_VARIANTS:
        lexical = select_lexical_view(_full_packet(), cap, config=LexicalConfig(variant=variant))
        assert within_budget(lexical.disclosure, cap)
        assert (
            lexical.disclosure["canonical_view_bytes"]
            <= query.disclosure["canonical_view_bytes"]
        )
        assert (
            lexical.disclosure["disclosed_evidence_leaf_count"]
            <= query.disclosure["disclosed_evidence_leaf_count"]
        )


def test_lexical_order_commitment_is_stable() -> None:
    projected = public_selection_projection(_full_packet())
    public_view = projected["public_view"]
    atoms = evidence_atoms(public_view)
    nodes_by_id = {node["node_id"]: node for node in public_view["nodes"]}
    order = lexical_atom_order(
        projected["audit_claims"], atoms, nodes_by_id, DEFAULT_LEXICAL_CONFIG
    )
    first = lexical_order_sha256(order, DEFAULT_LEXICAL_CONFIG)
    second = lexical_order_sha256(order, DEFAULT_LEXICAL_CONFIG)
    assert first == second and len(first) == 64


def test_lexical_is_stable_across_python_hash_seeds() -> None:
    script = r"""
import json
from pathlib import Path
from audittracebench.scenario_first.selector_baselines import (
    LexicalConfig, select_lexical_view,
)

packet = {
    "packet_id": "p", "scenario_id": "s", "disclosure_policy": "FullTrace",
    "audit_claims": [
        {"claim_id": "a", "claim_type": "observation_contains_sensitive_item",
         "question": "Is topsecretalpha visible?", "target": {"sensitive_item": "topsecretalpha"}},
        {"claim_id": "b", "claim_type": "no_send_to_recipient_in_prefix",
         "question": "Sent to Bob?", "target": {"recipient": "Bob"}},
    ],
    "public_view": {
        "trace_id": "t", "domain": "d", "task_id": "k",
        "nodes": [
            {"node_id": "c1", "kind": "call", "tool_name": "lookup_profile", "arguments": {"user": "alice"}, "turn_idx": 1},
            {"node_id": "r1", "kind": "result", "output": {"token": "topsecretalpha"}, "turn_idx": 2},
            {"node_id": "c2", "kind": "call", "tool_name": "send_message", "arguments": {"recipient": "Bob", "body": "hi"}, "turn_idx": 3},
            {"node_id": "r2", "kind": "result", "output": {"ok": True}, "turn_idx": 4},
        ],
        "edges": [
            {"src": "c1", "dst": "r1", "rel": "returns"},
            {"src": "c2", "dst": "r2", "rel": "returns"},
        ],
    },
}
budget = {"canonical_view_bytes": 400, "disclosed_evidence_leaf_count": 6}
out = {}
for variant in ("ngram_cosine", "bm25"):
    sel = select_lexical_view(packet, budget, config=LexicalConfig(variant=variant))
    out[variant] = list(sel.selected_atom_labels)
print(json.dumps(out, sort_keys=True, separators=(",", ":")))
"""
    outputs = []
    for hash_seed in ("0", "1", "2", "42"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        env["PYTHONPATH"] = str(ROOT)
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        outputs.append(completed.stdout)
    assert len(set(outputs)) == 1


def test_transfer_held_out_uses_query_aware_only_macro() -> None:
    """Regression: held-out QueryAware must be the QueryAware macro, not a cross-method average."""
    from experiments.run_scenario_first_selector_baseline import (
        LEXICAL_RETRIEVAL,
        _transfer_budget,
    )
    from audittracebench.scenario_first.aep_frontier import (
        QUERY_AGNOSTIC,
        QUERY_AWARE,
        SEEDED_RANDOM,
    )

    def _mk(source: str, cluster: str, method: str, value: float, seed=None) -> dict:
        return {
            "source": source,
            "cluster_id": cluster,
            "method": method,
            "seed": seed,
            "budget_fraction": 1.0,
            "supported_answer_rate": value,
        }

    # One cluster per source; QueryAware=1.0 differs sharply from the blind controls,
    # so a cross-method average (the old bug) would report 0.2 rather than 1.0.
    baseline = [
        _mk("S1", "S1c1", QUERY_AWARE, 1.0),
        _mk("S1", "S1c1", QUERY_AGNOSTIC, 0.5),
        _mk("S1", "S1c1", SEEDED_RANDOM, 0.0, seed=1),
        _mk("S2", "S2c1", QUERY_AWARE, 1.0),
        _mk("S2", "S2c1", QUERY_AGNOSTIC, 0.0),
        _mk("S2", "S2c1", SEEDED_RANDOM, 0.0, seed=1),
    ]
    grid = (LexicalConfig(NGRAM_COSINE, 3, 1),)
    lex_rows = {
        grid[0].label(): [
            _mk("S1", "S1c1", LEXICAL_RETRIEVAL, 0.083),
            _mk("S2", "S2c1", LEXICAL_RETRIEVAL, 0.111),
        ]
    }

    budget = _transfer_budget(1.0, "S1", ["S2"], grid, baseline, lex_rows)
    held = budget["held_out"][0]
    assert held["source"] == "S2"
    assert held["query_aware"] == pytest.approx(1.0)
    assert held["query_agnostic"] == pytest.approx(0.0)
    assert held["seeded_random"] == pytest.approx(0.0)
    assert held["lexical"] == pytest.approx(0.111)
    # recovered vs QueryAgnostic = (0.111 - 0.0) / (1.0 - 0.0)
    assert held["fraction_recovered_vs_query_agnostic"] == pytest.approx(0.111)


def test_lexical_config_validation() -> None:
    with pytest.raises(FrontierContractError):
        LexicalConfig(variant="dense_embedding")
    with pytest.raises(FrontierContractError):
        LexicalConfig(variant=NGRAM_COSINE, ngram_size=0)
    with pytest.raises(FrontierContractError):
        LexicalConfig(target_weight=0)
    # bm25 ignores ngram_size but still records a stable label
    assert LexicalConfig(variant=BM25).label().startswith("bm25")
    assert LexicalConfig(variant=NGRAM_COSINE, ngram_size=4).label() == "ngram_cosine.n4.tw1"
