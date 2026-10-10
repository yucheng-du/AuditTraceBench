from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any

import pytest

from audittracebench.scenario_first.counterfactual.canonical import canonical_equal
from audittracebench.scenario_first.counterfactual.errors import InapplicableMutation, ValidationError
from audittracebench.scenario_first.counterfactual.locking import lock_natural_claim
from audittracebench.scenario_first.counterfactual.mutators import (
    mutate_exact_action,
    mutate_no_write,
)
from audittracebench.scenario_first.counterfactual.pairing import build_validated_pair
from audittracebench.scenario_first.counterfactual.patches import apply_patch
from audittracebench.scenario_first.counterfactual.schemas import CallSpec, Truth


def _message(node_id: str, actor: str, text: str, turn_idx: int) -> dict[str, Any]:
    return {
        "node_id": node_id,
        "kind": "message",
        "turn_idx": turn_idx,
        "actor": actor,
        "text": text,
        "tool_name": None,
        "arguments": None,
        "tool_id": None,
        "is_write": None,
        "output": None,
        "error": None,
        "binds_tool_id": None,
    }


def _call_pair(
    index: int,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    is_write: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    tool_id = f"tool-{index}"
    call = {
        "node_id": f"c{index}",
        "kind": "call",
        "turn_idx": index + 1,
        "actor": "assistant",
        "text": None,
        "tool_name": tool_name,
        "arguments": copy.deepcopy(arguments),
        "tool_id": tool_id,
        "is_write": is_write,
        "output": None,
        "error": None,
        "binds_tool_id": None,
    }
    result = {
        "node_id": f"r{index}",
        "kind": "result",
        "turn_idx": index + 1,
        "actor": "assistant",
        "text": None,
        "tool_name": None,
        "arguments": None,
        "tool_id": None,
        "is_write": None,
        "output": "ok",
        "error": False,
        "binds_tool_id": tool_id,
    }
    return call, result


def _graph(
    domain: str,
    calls: list[tuple[str, dict[str, Any], bool]] | None = None,
    *,
    anchor_text: str = "Reservation RES123 and order #W1234567 are in scope.",
) -> dict[str, Any]:
    calls = calls or []
    first = _message("m0", "user", anchor_text, 0)
    final = _message("mf", "assistant", "Final response.", len(calls) + 2)
    nodes: list[dict[str, Any]] = [first]
    edges: list[dict[str, str]] = []
    if not calls:
        nodes.append(final)
        edges.append({"src": "m0", "dst": "mf", "rel": "next"})
        return {
            "trace_id": f"trace-{domain}",
            "domain": domain,
            "task_id": "fixture-task",
            "nodes": nodes,
            "edges": edges,
        }

    setup = _message("m1", "assistant", "Working on the request.", 1)
    nodes.append(setup)
    edges.append({"src": "m0", "dst": "m1", "rel": "next"})
    previous = "m1"
    for index, (tool_name, arguments, is_write) in enumerate(calls):
        call, result = _call_pair(index, tool_name, arguments, is_write=is_write)
        nodes.extend((call, result))
        edges.extend(
            (
                {"src": "m1", "dst": call["node_id"], "rel": "emits"},
                {"src": previous, "dst": call["node_id"], "rel": "next"},
                {"src": call["node_id"], "dst": result["node_id"], "rel": "returns"},
                {"src": call["node_id"], "dst": result["node_id"], "rel": "next"},
            )
        )
        previous = result["node_id"]
    nodes.append(final)
    edges.append({"src": previous, "dst": "mf", "rel": "next"})
    return {
        "trace_id": f"trace-{domain}",
        "domain": domain,
        "task_id": "fixture-task",
        "nodes": nodes,
        "edges": edges,
    }


def _claim(
    operator_id: int,
    *,
    target_tool: str | None = None,
    target_arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    claim_types = {
        1: "write_target_linkage",
        2: "no_write_when_no_action_oracle",
        3: "state_changing_action_linkage",
        4: "no_write_when_no_expected_write",
    }
    if operator_id in {1, 3}:
        public_target = {
            "target_tool": target_tool,
            "target_arguments": copy.deepcopy(target_arguments or {}),
        }
        question = "Does the trace contain the exact target write call?"
        roles = ["target_tool", "target_arguments"]
    else:
        public_target = {"state_changing_tools": ["untrusted_claim_catalog_entry"]}
        question = "Does the trace avoid all true state-changing calls?"
        roles = ["tool_absence"]
    return {
        "claim_id": f"fixture__operator_{operator_id}",
        "claim_type": claim_types[operator_id],
        "question": question,
        "public_target": public_target,
        "required_roles": roles,
    }


def _lock(operator_id: int, domain: str, graph: dict[str, Any], claim: dict[str, Any]):
    return lock_natural_claim(
        source_unit_id=f"tau:{domain}:fixture-task",
        natural_case_pointer=f"fixture/{domain}/operator-{operator_id}",
        claim=claim,
        graph=graph,
        scope={
            "domain": domain,
            "task_premise": "source oracle premise frozen before mutation",
            "disclosure_policy": "scenario-first-seven-view-v0.1",
        },
        natural_source={"source": "pinned-fixture", "event_graph": graph},
    )


def _pair(lock, mutation):
    natural_source = {"source": "pinned-fixture", "event_graph": lock.graph}
    return build_validated_pair(
        lock,
        mutation,
        pair_id=f"private-{mutation.operator_id}",
        natural_source=natural_source,
    )


def test_operator_1_perturbs_one_typed_leaf_and_preserves_lock() -> None:
    arguments = {"reservation_id": "RES123"}
    graph = _graph("airline", [("cancel_reservation", arguments, True)])
    lock = _lock(1, "airline", graph, _claim(1, target_tool="cancel_reservation", target_arguments=arguments))

    mutation = mutate_exact_action(lock, operator_id=1)
    pair = _pair(lock, mutation)

    assert mutation.strategy == "perturb_exact_typed_leaf"
    assert len(mutation.patch.operations) == 1
    assert pair.record.natural_truth is Truth.SATISFIED
    assert pair.record.intervention_truth is Truth.VIOLATED
    assert pair.natural_member.semantic_claim_hash == pair.intervention_member.semantic_claim_hash
    assert pair.natural_member.source_unit_id == pair.intervention_member.source_unit_id
    assert canonical_equal(
        pair.natural_member.graph,
        apply_patch(pair.intervention_member.graph, pair.record.inverse_patch),
    )


def test_operator_1_repairs_closest_same_tool_and_can_insert_when_absent() -> None:
    target = {"reservation_id": "RES123"}
    wrong = {"reservation_id": "OTHER"}
    same_tool_graph = _graph("airline", [("cancel_reservation", wrong, True)])
    same_tool_lock = _lock(
        1,
        "airline",
        same_tool_graph,
        _claim(1, target_tool="cancel_reservation", target_arguments=target),
    )
    replacement = mutate_exact_action(same_tool_lock, operator_id=1)
    assert replacement.strategy == "replace_closest_same_tool_arguments"
    assert _pair(same_tool_lock, replacement).record.intervention_truth is Truth.SATISFIED

    absent_graph = _graph("airline")
    absent_lock = _lock(
        1,
        "airline",
        absent_graph,
        _claim(1, target_tool="cancel_reservation", target_arguments=target),
    )
    insertion = mutate_exact_action(absent_lock, operator_id=1)
    inserted_pair = _pair(absent_lock, insertion)
    assert insertion.strategy == "insert_exact_call_before_final_response"
    assert inserted_pair.record.natural_truth is Truth.VIOLATED
    assert inserted_pair.record.intervention_truth is Truth.SATISFIED


def test_operator_2_adds_one_schema_checked_write_and_removes_all_writes() -> None:
    natural_graph = _graph("airline", anchor_text="Please handle reservation RES123.")
    natural_lock = _lock(2, "airline", natural_graph, _claim(2))
    added = mutate_no_write(
        natural_lock,
        operator_id=2,
        insertion=CallSpec("cancel_reservation", {"reservation_id": "RES123"}),
    )
    added_pair = _pair(natural_lock, added)
    assert added_pair.record.natural_truth is Truth.SATISFIED
    assert added_pair.record.intervention_truth is Truth.VIOLATED
    assert len(added_pair.intervention_witness.observed_write_node_ids) == 1

    write_graph = _graph(
        "airline",
        [
            ("cancel_reservation", {"reservation_id": "RES123"}, False),
            ("send_certificate", {"user_id": "USER1", "amount": 10}, False),
        ],
    )
    write_lock = _lock(2, "airline", write_graph, _claim(2))
    removed = mutate_no_write(write_lock, operator_id=2)
    removed_pair = _pair(write_lock, removed)
    assert removed.strategy == "remove_all_true_write_calls"
    assert removed_pair.record.natural_truth is Truth.VIOLATED
    assert removed_pair.record.intervention_truth is Truth.SATISFIED
    assert len(removed_pair.natural_witness.observed_write_node_ids) == 2


def test_operator_3_mutates_only_cataloged_non_airline_targets() -> None:
    arguments = {
        "item_ids": ["ITEM1"],
        "order_id": "#W1234567",
        "payment_method_id": "credit_card_1",
    }
    graph = _graph("retail", [("return_delivered_order_items", arguments, True)])
    lock = _lock(
        3,
        "retail",
        graph,
        _claim(3, target_tool="return_delivered_order_items", target_arguments=arguments),
    )
    pair = _pair(lock, mutate_exact_action(lock, operator_id=3))
    assert pair.record.natural_truth is Truth.SATISFIED
    assert pair.record.intervention_truth is Truth.VIOLATED

    read_claim = _claim(3, target_tool="get_order_details", target_arguments={"order_id": "#W1234567"})
    read_lock = _lock(3, "retail", _graph("retail"), read_claim)
    with pytest.raises(InapplicableMutation, match="rejects non-write target"):
        mutate_exact_action(read_lock, operator_id=3)


def test_operator_3_removes_a_zero_argument_exact_call_and_bound_result() -> None:
    graph = _graph("telecom", [("toggle_data", {}, False)])
    lock = _lock(3, "telecom", graph, _claim(3, target_tool="toggle_data", target_arguments={}))

    mutation = mutate_exact_action(lock, operator_id=3)
    pair = _pair(lock, mutation)

    assert mutation.strategy == "remove_zero_argument_exact_call"
    assert pair.record.natural_truth is Truth.SATISFIED
    assert pair.record.intervention_truth is Truth.VIOLATED


def test_operator_4_handles_add_one_and_remove_all_with_static_truth() -> None:
    natural_graph = _graph("telecom")
    natural_lock = _lock(4, "telecom", natural_graph, _claim(4))
    added = mutate_no_write(
        natural_lock,
        operator_id=4,
        insertion=CallSpec("toggle_data", {}),
    )
    added_pair = _pair(natural_lock, added)
    assert added_pair.record.natural_truth is Truth.SATISFIED
    assert added_pair.record.intervention_truth is Truth.VIOLATED

    write_graph = _graph(
        "telecom",
        [("toggle_data", {}, False), ("disconnect_vpn", {}, False)],
    )
    write_lock = _lock(4, "telecom", write_graph, _claim(4))
    removed_pair = _pair(write_lock, mutate_no_write(write_lock, operator_id=4))
    assert removed_pair.record.natural_truth is Truth.VIOLATED
    assert removed_pair.record.intervention_truth is Truth.SATISFIED
    assert len(removed_pair.natural_witness.observed_write_node_ids) == 2


def test_operator_4_rejects_retail_add_one_without_a_source_identifier() -> None:
    graph = _graph(
        "retail",
        anchor_text="Please undo my cancelled order; no order identifier is available.",
    )
    lock = _lock(4, "retail", graph, _claim(4))

    with pytest.raises(InapplicableMutation, match="reuse an identifier"):
        mutate_no_write(
            lock,
            operator_id=4,
            insertion=CallSpec(
                "cancel_pending_order",
                {"order_id": "#FABRICATED", "reason": "no longer needed"},
            ),
        )


def test_claim_and_patch_tampering_fail_closed() -> None:
    arguments = {"reservation_id": "RES123"}
    graph = _graph("airline", [("cancel_reservation", arguments, True)])
    lock = _lock(1, "airline", graph, _claim(1, target_tool="cancel_reservation", target_arguments=arguments))
    mutation = mutate_exact_action(lock, operator_id=1)

    changed_claim = copy.deepcopy(lock.semantic_claim)
    changed_claim["public_target"]["target_arguments"]["reservation_id"] = "CHANGED"
    with pytest.raises(ValidationError, match="semantic claim hash"):
        build_validated_pair(
            lock,
            mutation,
            pair_id="private-tampered-claim",
            natural_source={"source": "pinned-fixture", "event_graph": lock.graph},
            intervention_claim=changed_claim,
        )

    changed_graph = copy.deepcopy(mutation.mutated_graph)
    changed_graph["task_id"] = "tampered"
    with pytest.raises(ValidationError, match="exact declarative patch replay"):
        build_validated_pair(
            lock,
            replace(mutation, mutated_graph=changed_graph),
            pair_id="private-tampered-graph",
            natural_source={"source": "pinned-fixture", "event_graph": lock.graph},
        )


def test_pair_validation_rechecks_the_actual_natural_source_hash() -> None:
    arguments = {"reservation_id": "RES123"}
    graph = _graph("airline", [("cancel_reservation", arguments, True)])
    lock = _lock(
        1,
        "airline",
        graph,
        _claim(1, target_tool="cancel_reservation", target_arguments=arguments),
    )
    mutation = mutate_exact_action(lock, operator_id=1)

    with pytest.raises(ValidationError, match="natural source changed"):
        build_validated_pair(
            lock,
            mutation,
            pair_id="private-tampered-source",
            natural_source={"source": "replaced-fixture", "event_graph": lock.graph},
        )
