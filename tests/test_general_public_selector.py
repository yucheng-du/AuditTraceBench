import copy

import pytest

from audittracebench.scenario_first.aep_bridge_reference import canonical_json, disclosure_measure
from audittracebench.scenario_first.aep_frontier import CAP_KEYS, FrontierContractError, _view_for_atoms, evidence_atoms, sparse_skeleton
from audittracebench.scenario_first.general_public_selector import selector_payload, select_ranked_public_view, validate_ranking


@pytest.fixture
def packet():
    return {"packet_id": "synthetic", "audit_claims": [{"claim_id": "c1", "claim_type": "existential", "question": "Did a message get sent?", "target": {"tool": "send"}}],
            "public_view": {"nodes": [{"node_id": "n1", "kind": "tool", "tool_name": "send", "arguments": {"message": "x" * 100}},
                                      {"node_id": "n2", "kind": "tool", "tool_name": "read"}], "edges": []}}


def caps(packet):
    return [{key: disclosure_measure(packet["public_view"])[key] for key in CAP_KEYS}]


def test_private_sidecars_do_not_reach_prompt_or_change_selection(packet):
    injected = copy.deepcopy(packet)
    injected.update(expected_verdict="SECRET", private_witness="SECRET", scorer_context={"a": "SECRET"}, answer="SECRET", id_map={"secret": "private"})
    injected["audit_claims"][0].update(expected_verdict="SECRET", witness="SECRET", evidence_required="SECRET")
    clean = selector_payload(packet, caps(packet))
    assert selector_payload(injected, caps(packet)) == clean
    assert "SECRET" not in canonical_json(clean)
    ranking = {"ranked_atom_ids": [row["atom_id"] for row in clean["candidates"]]}
    assert select_ranked_public_view(injected, caps(packet)[0], ranking) == select_ranked_public_view(packet, caps(packet)[0], ranking)


@pytest.mark.parametrize("ranked", [["a0000"], ["a0000", "a0000", "a0001"], ["a0000", "a0001", "private"], [1, 2, 3]])
def test_rejects_incomplete_duplicate_or_nonpublic_ranking(packet, ranked):
    with pytest.raises(FrontierContractError):
        validate_ranking({"ranked_atom_ids": ranked}, selector_payload(packet, caps(packet)))


def test_projection_skips_unaffordable_atom_and_keeps_exact_public_values(packet):
    view = packet["public_view"]
    atoms = evidence_atoms(view)
    tools = [a for a in atoms if a.field.path == ("tool_name",)]
    measure = disclosure_measure(_view_for_atoms(view, tools))
    cap = {key: measure[key] for key in CAP_KEYS}
    payload = selector_payload(packet, [cap])
    # The expensive arguments atom comes first alphabetically, is skipped, then
    # both names fit; this tests actual budgets rather than ranking construction.
    result = select_ranked_public_view(packet, cap, {"ranked_atom_ids": [c["atom_id"] for c in payload["candidates"]]})
    assert result.view == _view_for_atoms(view, tools)
    assert all(result.disclosure[key] <= cap[key] for key in CAP_KEYS)
    assert result.view["nodes"][0]["tool_name"] == "send"
    assert "arguments" not in result.view["nodes"][0]


def test_zero_optional_budget_discloses_only_skeleton(packet):
    view = packet["public_view"]
    skeleton = sparse_skeleton(view)
    cap = {key: disclosure_measure(skeleton)[key] for key in CAP_KEYS}
    payload = selector_payload(packet, [cap])
    result = select_ranked_public_view(packet, cap, {"ranked_atom_ids": [c["atom_id"] for c in payload["candidates"]]})
    assert result.view == skeleton
    assert result.selected_atom_labels == ()


def test_no_selector_output_can_invent_or_modify_evidence(packet):
    payload = selector_payload(packet, caps(packet))
    with pytest.raises(FrontierContractError):
        validate_ranking({"ranked_atom_ids": [c["atom_id"] for c in payload["candidates"]], "new_evidence": "made up"}, payload)


def test_completed_scientific_artifact_cannot_be_silently_replaced(tmp_path):
    from experiments.run_general_public_selector_arr_october import read_json, write_scientific_json
    path = tmp_path / "selected_views.json"
    write_scientific_json(path, {"selected": ["a1"]})
    with pytest.raises(ValueError, match="new analysis/run version"):
        write_scientific_json(path, {"selected": ["a2"]})
    assert read_json(path) == {"selected": ["a1"]}


def test_runtime_provenance_can_change_without_invalidating_same_result(tmp_path):
    from experiments.run_general_public_selector_arr_october import read_json, write_scientific_json
    path = tmp_path / "analysis.json"
    write_scientific_json(path, {"cells": [0.5], "receipt": "runtime1"}, identity_keys=("cells",))
    write_scientific_json(path, {"cells": [0.5], "receipt": "runtime2"}, identity_keys=("cells",))
    assert read_json(path)["receipt"] == "runtime2"
    with pytest.raises(ValueError):
        write_scientific_json(path, {"cells": [1.0], "receipt": "runtime2"}, identity_keys=("cells",))
