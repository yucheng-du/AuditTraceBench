"""Declarative tau canary mutators for counterfactual operator IDs 1-4.

This module deliberately has no truth, answerability, auditor, or scoring
dependency. It only turns an intact natural lock into a checked graph patch.
"""
from __future__ import annotations

import copy
import hashlib
from collections.abc import Iterable
from typing import Any

from .canonical import canonical_equal, canonical_json, digest_json
from .catalogs import CANARY_INSERT_SCHEMAS, true_write_tools
from .errors import InapplicableMutation, ValidationError
from .locking import assert_lock_intact
from .patches import apply_patch, inverse_patch, pointer_escape, validate_patch
from .schemas import CallSpec, DeclarativePatch, MutationResult, NaturalLock, PatchOperation

OPERATOR_VERSION = "tau_counterfactual_canary_v0.1"
EXACT_ACTION_OPERATORS = frozenset({1, 3})
NO_WRITE_OPERATORS = frozenset({2, 4})
NON_AIRLINE_DOMAINS = frozenset({"retail", "telecom", "telecom-workflow"})

OPERATOR_ALLOWED_PATHS: dict[int, tuple[str, ...]] = {
    operator_id: ("/nodes/*", "/nodes/*/arguments/**", "/edges/*")
    for operator_id in (1, 2, 3, 4)
}


def _domain(lock: NaturalLock) -> str:
    domain = lock.semantic_claim.get("scope", {}).get("domain") or lock.graph.get("domain")
    if not isinstance(domain, str):
        raise InapplicableMutation("tau counterfactual lock has no domain")
    if lock.graph.get("domain") not in {None, domain}:
        raise InapplicableMutation("locked scope domain disagrees with the graph domain")
    return domain


def _assert_operator(lock: NaturalLock, operator_id: int) -> str:
    assert_lock_intact(lock)
    expected_claim_types = {
        1: "write_target_linkage",
        2: "no_write_when_no_action_oracle",
        3: "state_changing_action_linkage",
        4: "no_write_when_no_expected_write",
    }
    if operator_id not in expected_claim_types:
        raise InapplicableMutation(f"unsupported tau operator ID: {operator_id}")
    if lock.semantic_claim.get("claim_type") != expected_claim_types[operator_id]:
        raise InapplicableMutation(
            f"operator {operator_id} requires claim type {expected_claim_types[operator_id]!r}"
        )
    domain = _domain(lock)
    if operator_id in {1, 2} and domain != "airline":
        raise InapplicableMutation(f"operator {operator_id} is airline-only")
    if operator_id in {3, 4} and domain not in NON_AIRLINE_DOMAINS:
        raise InapplicableMutation(f"operator {operator_id} is non-airline-only")
    return domain


def _call_nodes(graph: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    return [
        (index, node)
        for index, node in enumerate(graph.get("nodes") or [])
        if node.get("kind") == "call"
    ]


def _exact_calls(
    graph: dict[str, Any],
    tool_name: str,
    arguments: dict[str, Any],
) -> list[tuple[int, dict[str, Any]]]:
    return [
        (index, node)
        for index, node in _call_nodes(graph)
        if node.get("tool_name") == tool_name
        and canonical_equal(node.get("arguments") or {}, arguments)
    ]


def _flatten(value: Any, path: tuple[str, ...] = ()) -> dict[tuple[str, ...], str]:
    if isinstance(value, dict):
        result: dict[tuple[str, ...], str] = {}
        for key in sorted(value):
            result.update(_flatten(value[key], (*path, str(key))))
        return result
    if isinstance(value, list):
        result = {}
        for index, item in enumerate(value):
            result.update(_flatten(item, (*path, str(index))))
        return result
    return {path: canonical_json(value)}


def _argument_distance(left: Any, right: Any) -> int:
    left_flat = _flatten(left)
    right_flat = _flatten(right)
    keys = set(left_flat) | set(right_flat)
    return sum(left_flat.get(key) != right_flat.get(key) for key in keys)


def _mutated_scalar(value: Any) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 1.0
    if isinstance(value, str) and value:
        replacement = "0" if value[-1] != "0" else "1"
        return f"{value[:-1]}{replacement}"
    raise InapplicableMutation(f"no type-preserving one-leaf perturbation for {type(value).__name__}")


def _first_mutable_leaf(value: Any, tokens: tuple[str, ...] = ()) -> tuple[tuple[str, ...], Any, Any]:
    if isinstance(value, dict):
        for key in sorted(value):
            try:
                return _first_mutable_leaf(value[key], (*tokens, str(key)))
            except InapplicableMutation:
                continue
    elif isinstance(value, list):
        for index, item in enumerate(value):
            try:
                return _first_mutable_leaf(item, (*tokens, str(index)))
            except InapplicableMutation:
                continue
    else:
        return tokens, value, _mutated_scalar(value)
    raise InapplicableMutation("target arguments have no type-preserving mutable leaf")


def _fresh_id(prefix: str, seed: str, existing: set[str]) -> str:
    counter = 0
    while True:
        suffix = hashlib.sha256(f"{seed}:{prefix}:{counter}".encode()).hexdigest()[:12]
        candidate = f"{prefix}_{suffix}"
        if candidate not in existing:
            return candidate
        counter += 1


def _insert_call_operations(
    graph: dict[str, Any],
    *,
    tool_name: str,
    arguments: dict[str, Any],
) -> list[PatchOperation]:
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    final_candidates = [
        node for node in nodes if node.get("kind") == "message" and node.get("actor") == "assistant"
    ]
    if not final_candidates:
        raise InapplicableMutation("cannot insert a call without a final assistant response")
    final_node = final_candidates[-1]
    final_id = final_node.get("node_id")
    incoming = [
        (index, edge)
        for index, edge in enumerate(edges)
        if edge.get("rel") == "next" and edge.get("dst") == final_id
    ]
    if len(incoming) != 1:
        raise InapplicableMutation("final response must have exactly one incoming next edge")
    incoming_index, incoming_edge = incoming[0]
    predecessor_id = incoming_edge.get("src")
    existing_ids = {str(node.get("node_id")) for node in nodes}
    seed = digest_json({"graph": graph, "tool_name": tool_name, "arguments": arguments})
    call_id = _fresh_id("c", seed, existing_ids)
    existing_ids.add(call_id)
    result_id = _fresh_id("r", seed, existing_ids)
    tool_id = _fresh_id("tool", seed, set())
    turn_idx = final_node.get("turn_idx")
    call_node = {
        "node_id": call_id,
        "kind": "call",
        "turn_idx": turn_idx,
        "actor": "assistant",
        "text": None,
        "tool_name": tool_name,
        "arguments": copy.deepcopy(arguments),
        "tool_id": tool_id,
        "is_write": True,
        "output": None,
        "error": None,
        "binds_tool_id": None,
    }
    result_node = {
        "node_id": result_id,
        "kind": "result",
        "turn_idx": turn_idx,
        "actor": "assistant",
        "text": None,
        "tool_name": None,
        "arguments": None,
        "tool_id": None,
        "is_write": None,
        "output": None,
        "error": False,
        "binds_tool_id": tool_id,
    }
    added_edges = [
        {"src": predecessor_id, "dst": call_id, "rel": "next"},
        {"src": call_id, "dst": result_id, "rel": "returns"},
        {"src": call_id, "dst": result_id, "rel": "next"},
        {"src": result_id, "dst": final_id, "rel": "next"},
    ]
    edge_base = len(edges) - 1
    operations = [
        PatchOperation("add", f"/nodes/{len(nodes)}", after=call_node),
        PatchOperation("add", f"/nodes/{len(nodes) + 1}", after=result_node),
        PatchOperation("remove", f"/edges/{incoming_index}", before=incoming_edge),
    ]
    operations.extend(
        PatchOperation("add", f"/edges/{edge_base + offset}", after=edge)
        for offset, edge in enumerate(added_edges)
    )
    return operations


def _bound_result_ids(graph: dict[str, Any], call_ids: set[str]) -> set[str]:
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    tool_ids = {
        node.get("tool_id")
        for node in nodes
        if node.get("node_id") in call_ids and node.get("tool_id") is not None
    }
    result_ids = {
        str(node.get("node_id"))
        for node in nodes
        if node.get("kind") == "result" and node.get("binds_tool_id") in tool_ids
    }
    result_ids.update(
        str(edge.get("dst"))
        for edge in edges
        if edge.get("rel") == "returns" and edge.get("src") in call_ids
    )
    return result_ids


def _rewire_edges(graph: dict[str, Any], removed_ids: set[str]) -> list[dict[str, str]]:
    edges = graph.get("edges") or []
    outgoing: dict[str, list[str]] = {}
    for edge in edges:
        if edge.get("rel") == "next":
            outgoing.setdefault(str(edge.get("src")), []).append(str(edge.get("dst")))
    rewired: list[dict[str, str]] = []
    for edge in edges:
        if edge.get("rel") != "next" or edge.get("src") in removed_ids or edge.get("dst") not in removed_ids:
            continue
        source = str(edge.get("src"))
        cursor = str(edge.get("dst"))
        seen: set[str] = set()
        while cursor in removed_ids:
            if cursor in seen:
                raise InapplicableMutation("cannot rewire a cyclic removed next-chain")
            seen.add(cursor)
            successors = outgoing.get(cursor, [])
            if len(successors) > 1:
                raise InapplicableMutation("cannot rewire a branching removed next-chain")
            if not successors:
                cursor = ""
                break
            cursor = successors[0]
        if cursor:
            candidate = {"src": source, "dst": cursor, "rel": "next"}
            if candidate not in edges and candidate not in rewired:
                rewired.append(candidate)
    return rewired


def _remove_node_operations(graph: dict[str, Any], removed_ids: set[str]) -> list[PatchOperation]:
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    missing = removed_ids - {str(node.get("node_id")) for node in nodes}
    if missing:
        raise InapplicableMutation(f"cannot remove missing graph nodes: {sorted(missing)}")
    edge_indices = [
        index
        for index, edge in enumerate(edges)
        if edge.get("src") in removed_ids or edge.get("dst") in removed_ids
    ]
    operations = [
        PatchOperation("remove", f"/edges/{index}", before=edges[index])
        for index in sorted(edge_indices, reverse=True)
    ]
    edge_base = len(edges) - len(edge_indices)
    for offset, edge in enumerate(_rewire_edges(graph, removed_ids)):
        operations.append(PatchOperation("add", f"/edges/{edge_base + offset}", after=edge))
    node_indices = [
        index for index, node in enumerate(nodes) if str(node.get("node_id")) in removed_ids
    ]
    operations.extend(
        PatchOperation("remove", f"/nodes/{index}", before=nodes[index])
        for index in sorted(node_indices, reverse=True)
    )
    return operations


def _finish(
    lock: NaturalLock,
    *,
    operator_id: int,
    strategy: str,
    operations: Iterable[PatchOperation],
) -> MutationResult:
    patch = DeclarativePatch(
        operator_id=operator_id,
        operator_version=OPERATOR_VERSION,
        allowed_paths=OPERATOR_ALLOWED_PATHS[operator_id],
        operations=tuple(operations),
    )
    validate_patch(patch)
    mutated_graph = apply_patch(lock.graph, patch)
    inverse = inverse_patch(patch)
    if not canonical_equal(apply_patch(mutated_graph, inverse), lock.graph):
        raise ValidationError("mutator produced a patch whose inverse does not restore the natural graph")
    return MutationResult(
        operator_id=operator_id,
        operator_version=OPERATOR_VERSION,
        strategy=strategy,
        natural_graph_hash=lock.natural_graph_hash,
        mutated_graph=mutated_graph,
        patch=patch,
        inverse_patch=inverse,
    )


def mutate_exact_action(lock: NaturalLock, *, operator_id: int) -> MutationResult:
    if operator_id not in EXACT_ACTION_OPERATORS:
        raise InapplicableMutation("exact-action mutator only implements operator IDs 1 and 3")
    domain = _assert_operator(lock, operator_id)
    target = lock.semantic_claim.get("public_target") or {}
    tool_name = target.get("target_tool")
    arguments = target.get("target_arguments")
    if not isinstance(tool_name, str) or not isinstance(arguments, dict):
        raise InapplicableMutation("exact-action target must contain a tool name and argument object")
    if tool_name not in true_write_tools(domain):
        raise InapplicableMutation(
            f"operator {operator_id} rejects non-write target {tool_name!r} in domain {domain!r}"
        )
    exact = _exact_calls(lock.graph, tool_name, arguments)
    if len(exact) > 1:
        raise InapplicableMutation("more than one exact target call exists; a one-call edit would not be minimal")
    if len(exact) == 1:
        node_index, node = exact[0]
        if arguments:
            leaf_tokens, before, after = _first_mutable_leaf(node.get("arguments") or {})
            suffix = "/".join(pointer_escape(token) for token in leaf_tokens)
            path = f"/nodes/{node_index}/arguments/{suffix}"
            return _finish(
                lock,
                operator_id=operator_id,
                strategy="perturb_exact_typed_leaf",
                operations=(PatchOperation("replace", path, before=before, after=after),),
            )
        if operator_id != 3:
            raise InapplicableMutation("zero-argument exact-call removal is only admitted for operator 3")
        call_id = str(node.get("node_id"))
        removed_ids = {call_id} | _bound_result_ids(lock.graph, {call_id})
        return _finish(
            lock,
            operator_id=operator_id,
            strategy="remove_zero_argument_exact_call",
            operations=_remove_node_operations(lock.graph, removed_ids),
        )

    same_tool = [item for item in _call_nodes(lock.graph) if item[1].get("tool_name") == tool_name]
    if same_tool:
        node_index, node = min(
            same_tool,
            key=lambda item: (_argument_distance(item[1].get("arguments") or {}, arguments), item[0]),
        )
        return _finish(
            lock,
            operator_id=operator_id,
            strategy="replace_closest_same_tool_arguments",
            operations=(
                PatchOperation(
                    "replace",
                    f"/nodes/{node_index}/arguments",
                    before=node.get("arguments") or {},
                    after=copy.deepcopy(arguments),
                ),
            ),
        )
    return _finish(
        lock,
        operator_id=operator_id,
        strategy="insert_exact_call_before_final_response",
        operations=_insert_call_operations(lock.graph, tool_name=tool_name, arguments=arguments),
    )


def _scalar_values(value: Any) -> list[Any]:
    if isinstance(value, dict):
        result: list[Any] = []
        for item in value.values():
            result.extend(_scalar_values(item))
        return result
    if isinstance(value, list):
        result = []
        for item in value:
            result.extend(_scalar_values(item))
        return result
    return [value] if value is not None else []


def _anchor_present(anchor: Any, existing_values: list[Any]) -> bool:
    if isinstance(anchor, str):
        return any(isinstance(value, str) and anchor in value for value in existing_values)
    return any(canonical_equal(anchor, value) for value in existing_values)


def _validate_insert_spec(domain: str, graph: dict[str, Any], insertion: CallSpec) -> None:
    if insertion.tool_name not in true_write_tools(domain):
        raise InapplicableMutation("add-one call is not in the domain's static true-write catalog")
    schema = CANARY_INSERT_SCHEMAS.get((domain, insertion.tool_name))
    if schema is None:
        raise InapplicableMutation(
            f"no locked canary argument schema for {domain}:{insertion.tool_name}"
        )
    required = schema["required"]
    if set(insertion.arguments) != set(required):
        raise InapplicableMutation(
            f"{insertion.tool_name} arguments must have exactly these keys: {sorted(required)}"
        )
    for key, expected_type in required.items():
        if type(insertion.arguments[key]) is not expected_type:
            raise InapplicableMutation(f"{insertion.tool_name}.{key} has the wrong argument type")
    existing_scalars = _scalar_values(graph)
    for key in schema["anchor_keys"]:
        if not _anchor_present(insertion.arguments[key], existing_scalars):
            raise InapplicableMutation(
                f"{insertion.tool_name}.{key} must reuse an identifier already present in the episode"
            )


def mutate_no_write(
    lock: NaturalLock,
    *,
    operator_id: int,
    insertion: CallSpec | None = None,
) -> MutationResult:
    if operator_id not in NO_WRITE_OPERATORS:
        raise InapplicableMutation("no-write mutator only implements operator IDs 2 and 4")
    domain = _assert_operator(lock, operator_id)
    writes = [
        node
        for _, node in _call_nodes(lock.graph)
        if node.get("tool_name") in true_write_tools(domain)
    ]
    if writes:
        call_ids = {str(node.get("node_id")) for node in writes}
        removed_ids = call_ids | _bound_result_ids(lock.graph, call_ids)
        return _finish(
            lock,
            operator_id=operator_id,
            strategy="remove_all_true_write_calls",
            operations=_remove_node_operations(lock.graph, removed_ids),
        )
    if insertion is None:
        raise InapplicableMutation("add-one no-write canary requires a schema-checked CallSpec")
    _validate_insert_spec(domain, lock.graph, insertion)
    return _finish(
        lock,
        operator_id=operator_id,
        strategy="insert_one_true_write_call",
        operations=_insert_call_operations(
            lock.graph,
            tool_name=insertion.tool_name,
            arguments=insertion.arguments,
        ),
    )
