"""Validation gates and private pair assembly for tau canaries."""
from __future__ import annotations

import copy
from collections import Counter
from typing import Any, Mapping

from .canonical import canonical_equal, canonical_json
from .errors import ValidationError
from .locking import assert_lock_intact, semantic_claim_hash
from .patches import apply_patch, inverse_patch, validate_patch
from .schemas import (
    AnswerabilityBits,
    MutationResult,
    NaturalLock,
    PairMember,
    PairRecord,
    Truth,
    ValidatedPair,
    WitnessRecord,
)
from .witness import compile_witness


def _node_map(graph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    nodes = graph.get("nodes")
    if not isinstance(nodes, list):
        raise ValidationError("event graph nodes must be a list")
    result: dict[str, dict[str, Any]] = {}
    for node in nodes:
        if not isinstance(node, dict) or not isinstance(node.get("node_id"), str):
            raise ValidationError("every graph node must have a string node_id")
        node_id = node["node_id"]
        if node_id in result:
            raise ValidationError(f"duplicate graph node_id: {node_id}")
        result[node_id] = node
    return result


def _assert_graph_well_formed(graph: dict[str, Any]) -> None:
    nodes = _node_map(graph)
    edges = graph.get("edges")
    if not isinstance(edges, list):
        raise ValidationError("event graph edges must be a list")
    seen_edges: set[str] = set()
    next_edges: dict[str, str] = {}
    next_incoming: set[str] = set()
    for edge in edges:
        if not isinstance(edge, dict) or not all(key in edge for key in ("src", "dst", "rel")):
            raise ValidationError("every graph edge must contain src, dst, and rel")
        if edge["src"] not in nodes or edge["dst"] not in nodes:
            raise ValidationError(f"dangling graph edge: {edge}")
        fingerprint = canonical_json(edge)
        if fingerprint in seen_edges:
            raise ValidationError(f"duplicate graph edge: {edge}")
        seen_edges.add(fingerprint)
        if edge["rel"] == "next":
            if edge["src"] in next_edges:
                raise ValidationError(f"branching next edge from {edge['src']}")
            if edge["dst"] in next_incoming:
                raise ValidationError(f"multiple incoming next edges to {edge['dst']}")
            next_edges[str(edge["src"])] = str(edge["dst"])
            next_incoming.add(str(edge["dst"]))
    for start in next_edges:
        seen: set[str] = set()
        cursor = start
        while cursor in next_edges:
            if cursor in seen:
                raise ValidationError("next edges contain a cycle")
            seen.add(cursor)
            cursor = next_edges[cursor]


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


def _node_delta(
    natural: dict[str, Any], intervention: dict[str, Any]
) -> tuple[set[str], set[str], set[str]]:
    natural_nodes = _node_map(natural)
    intervention_nodes = _node_map(intervention)
    deleted = set(natural_nodes) - set(intervention_nodes)
    added = set(intervention_nodes) - set(natural_nodes)
    changed = {
        node_id
        for node_id in set(natural_nodes) & set(intervention_nodes)
        if not canonical_equal(natural_nodes[node_id], intervention_nodes[node_id])
    }
    return deleted, added, changed


def _assert_common_nodes_unchanged(
    natural: dict[str, Any], intervention: dict[str, Any], *, allowed_changed: set[str] = frozenset()
) -> None:
    natural_nodes = _node_map(natural)
    intervention_nodes = _node_map(intervention)
    for node_id in set(natural_nodes) & set(intervention_nodes):
        if node_id in allowed_changed:
            continue
        if not canonical_equal(natural_nodes[node_id], intervention_nodes[node_id]):
            raise ValidationError(f"unchanged node {node_id} is not canonical-byte equal")


def _edge_counter(graph: dict[str, Any]) -> Counter[str]:
    return Counter(canonical_json(edge) for edge in graph.get("edges") or [])


def _next_path(graph: dict[str, Any], source: str, destination: str) -> list[str] | None:
    next_edges = {
        str(edge.get("src")): str(edge.get("dst"))
        for edge in graph.get("edges") or []
        if edge.get("rel") == "next"
    }
    path = [source]
    cursor = source
    seen: set[str] = set()
    while cursor in next_edges and cursor not in seen:
        seen.add(cursor)
        cursor = next_edges[cursor]
        path.append(cursor)
        if cursor == destination:
            return path
    return None


def _assert_edge_locality(
    natural: dict[str, Any], intervention: dict[str, Any], *, changed_ids: set[str]
) -> None:
    natural_edges = {canonical_json(edge): edge for edge in natural.get("edges") or []}
    intervention_edges = {canonical_json(edge): edge for edge in intervention.get("edges") or []}
    for edge_key in set(natural_edges) - set(intervention_edges):
        edge = natural_edges[edge_key]
        if edge.get("src") not in changed_ids and edge.get("dst") not in changed_ids:
            if edge.get("rel") != "next":
                raise ValidationError(f"unrelated edge was removed: {edge}")
            replacement_path = _next_path(
                intervention, str(edge.get("src")), str(edge.get("dst"))
            )
            if (
                replacement_path is None
                or len(replacement_path) < 3
                or not set(replacement_path[1:-1]).issubset(changed_ids)
            ):
                raise ValidationError(f"removed next edge was not replaced through changed nodes: {edge}")
    for edge_key in set(intervention_edges) - set(natural_edges):
        edge = intervention_edges[edge_key]
        if edge.get("src") not in changed_ids and edge.get("dst") not in changed_ids:
            if edge.get("rel") != "next":
                raise ValidationError(f"unrelated edge was added: {edge}")
            replaced_path = _next_path(natural, str(edge.get("src")), str(edge.get("dst")))
            if (
                replaced_path is None
                or len(replaced_path) < 3
                or not set(replaced_path[1:-1]).issubset(changed_ids)
            ):
                raise ValidationError(f"added next edge did not replace a changed-node path: {edge}")


def _without_arguments(node: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in node.items() if key != "arguments"}


def _leaf_differences(left: Any, right: Any, path: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            raise ValidationError(f"typed-leaf mutation changed object structure at {'/'.join(path)}")
        differences: list[tuple[str, ...]] = []
        for key in sorted(left):
            differences.extend(_leaf_differences(left[key], right[key], (*path, str(key))))
        return differences
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            raise ValidationError(f"typed-leaf mutation changed list structure at {'/'.join(path)}")
        differences = []
        for index, (left_item, right_item) in enumerate(zip(left, right, strict=True)):
            differences.extend(_leaf_differences(left_item, right_item, (*path, str(index))))
        return differences
    if canonical_equal(left, right):
        return []
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        raise ValidationError(f"typed-leaf mutation replaced a container at {'/'.join(path)}")
    if type(left) is not type(right):
        raise ValidationError(f"typed-leaf mutation changed type at {'/'.join(path)}")
    return [path]


def _assert_exact_action_minimal(
    lock: NaturalLock,
    intervention: dict[str, Any],
    natural_witness: WitnessRecord,
    intervention_witness: WitnessRecord,
) -> None:
    natural = lock.graph
    target = lock.semantic_claim["public_target"]
    target_tool = target["target_tool"]
    target_arguments = target["target_arguments"]
    natural_nodes = _node_map(natural)
    intervention_nodes = _node_map(intervention)
    deleted, added, changed = _node_delta(natural, intervention)
    if natural_witness.truth is Truth.SATISFIED:
        if len(natural_witness.matched_node_ids) != 1:
            raise ValidationError("satisfied exact-action canary requires one sole natural match")
        target_id = natural_witness.matched_node_ids[0]
        if target_arguments:
            if deleted or added or changed != {target_id}:
                raise ValidationError("typed-leaf exact-action canary changed more than its sole target call")
            if not canonical_equal(
                _without_arguments(natural_nodes[target_id]),
                _without_arguments(intervention_nodes[target_id]),
            ):
                raise ValidationError("typed-leaf exact-action canary changed a non-argument call field")
            differences = _leaf_differences(
                natural_nodes[target_id].get("arguments") or {},
                intervention_nodes[target_id].get("arguments") or {},
            )
            if len(differences) != 1:
                raise ValidationError("exact-action perturbation must change exactly one typed leaf")
            if _edge_counter(natural) != _edge_counter(intervention):
                raise ValidationError("argument-only exact-action canary changed graph edges")
            return
        expected_deleted = {target_id} | _bound_result_ids(natural, {target_id})
        if deleted != expected_deleted or added or changed:
            raise ValidationError("zero-argument canary did not remove exactly the target call and bound result")
        _assert_common_nodes_unchanged(natural, intervention)
        _assert_edge_locality(natural, intervention, changed_ids=deleted)
        return

    if len(intervention_witness.matched_node_ids) != 1:
        raise ValidationError("violated exact-action canary must create one sole intervention match")
    match_id = intervention_witness.matched_node_ids[0]
    natural_same_tool = {
        node_id
        for node_id, node in natural_nodes.items()
        if node.get("kind") == "call" and node.get("tool_name") == target_tool
    }
    if natural_same_tool:
        if deleted or added or changed != {match_id} or match_id not in natural_same_tool:
            raise ValidationError("same-tool repair changed more than the closest existing call")
        if not canonical_equal(
            _without_arguments(natural_nodes[match_id]),
            _without_arguments(intervention_nodes[match_id]),
        ):
            raise ValidationError("same-tool repair changed a non-argument call field")
        if not canonical_equal(intervention_nodes[match_id].get("arguments") or {}, target_arguments):
            raise ValidationError("same-tool repair did not install the locked target arguments")
        if _edge_counter(natural) != _edge_counter(intervention):
            raise ValidationError("same-tool argument repair changed graph edges")
        return
    bound_results = _bound_result_ids(intervention, {match_id})
    expected_added = {match_id} | bound_results
    if len(bound_results) != 1 or added != expected_added or deleted or changed:
        raise ValidationError("exact-call insertion must add only one call and one bound null result")
    result_node = intervention_nodes[next(iter(bound_results))]
    if result_node.get("output") is not None:
        raise ValidationError("exact-call insertion result must be null")
    _assert_common_nodes_unchanged(natural, intervention)
    _assert_edge_locality(natural, intervention, changed_ids=added)


def _assert_no_write_minimal(
    lock: NaturalLock,
    intervention: dict[str, Any],
    natural_witness: WitnessRecord,
    intervention_witness: WitnessRecord,
) -> None:
    natural = lock.graph
    intervention_nodes = _node_map(intervention)
    deleted, added, changed = _node_delta(natural, intervention)
    if natural_witness.truth is Truth.SATISFIED:
        write_ids = set(intervention_witness.observed_write_node_ids)
        if len(write_ids) != 1:
            raise ValidationError("add-one no-write canary must add exactly one static-catalog write")
        bound_results = _bound_result_ids(intervention, write_ids)
        expected_added = write_ids | bound_results
        if len(bound_results) != 1 or added != expected_added or deleted or changed:
            raise ValidationError("add-one no-write canary changed more than one call and bound result")
        result_node = intervention_nodes[next(iter(bound_results))]
        if result_node.get("output") is not None:
            raise ValidationError("add-one no-write result must be null")
        _assert_common_nodes_unchanged(natural, intervention)
        _assert_edge_locality(natural, intervention, changed_ids=added)
        return
    write_ids = set(natural_witness.observed_write_node_ids)
    expected_deleted = write_ids | _bound_result_ids(natural, write_ids)
    if deleted != expected_deleted or added or changed:
        raise ValidationError("remove-all no-write canary did not remove exactly all writes and bound results")
    _assert_common_nodes_unchanged(natural, intervention)
    _assert_edge_locality(natural, intervention, changed_ids=deleted)


def _assert_minimal_diff(
    lock: NaturalLock,
    mutation: MutationResult,
    natural_witness: WitnessRecord,
    intervention_witness: WitnessRecord,
) -> None:
    if mutation.operator_id in {1, 3}:
        _assert_exact_action_minimal(
            lock, mutation.mutated_graph, natural_witness, intervention_witness
        )
    else:
        _assert_no_write_minimal(
            lock, mutation.mutated_graph, natural_witness, intervention_witness
        )


def build_validated_pair(
    lock: NaturalLock,
    mutation: MutationResult,
    *,
    pair_id: str,
    natural_source: Any,
    answerability_by_view: Mapping[str, AnswerabilityBits] | None = None,
    intervention_claim: Mapping[str, Any] | None = None,
) -> ValidatedPair:
    if not pair_id:
        raise ValidationError("private pair_id is required")
    assert_lock_intact(lock, natural_source=natural_source)
    if mutation.natural_graph_hash != lock.natural_graph_hash:
        raise ValidationError("mutation was not derived from this locked natural graph")
    if mutation.operator_id != mutation.patch.operator_id:
        raise ValidationError("mutation and patch operator IDs disagree")
    if mutation.operator_version != mutation.patch.operator_version:
        raise ValidationError("mutation and patch operator versions disagree")
    validate_patch(mutation.patch)
    replayed = apply_patch(lock.graph, mutation.patch)
    if not canonical_equal(replayed, mutation.mutated_graph):
        raise ValidationError("mutated graph is not the exact declarative patch replay")
    computed_inverse = inverse_patch(mutation.patch)
    if mutation.inverse_patch != computed_inverse:
        raise ValidationError("stored inverse patch does not match the declarative inverse")
    if not canonical_equal(apply_patch(mutation.mutated_graph, mutation.inverse_patch), lock.graph):
        raise ValidationError("inverse patch does not restore the canonical natural graph")

    intervention_semantic = copy.deepcopy(
        dict(intervention_claim) if intervention_claim is not None else lock.semantic_claim
    )
    if semantic_claim_hash(intervention_semantic) != lock.semantic_claim_hash:
        raise ValidationError("intervention semantic claim hash differs from the pre-mutation lock")
    _assert_graph_well_formed(lock.graph)
    _assert_graph_well_formed(mutation.mutated_graph)

    natural_witness = compile_witness(lock, lock.graph, template_id=mutation.operator_id)
    intervention_witness = compile_witness(
        lock, mutation.mutated_graph, template_id=mutation.operator_id
    )
    if {natural_witness.truth, intervention_witness.truth} != {
        Truth.SATISFIED,
        Truth.VIOLATED,
    }:
        raise ValidationError("pair must contain exactly one satisfied and one violated truth")
    if (
        natural_witness.catalog_version != intervention_witness.catalog_version
        or natural_witness.catalog_hash != intervention_witness.catalog_hash
    ):
        raise ValidationError("natural and intervention witnesses used different write catalogs")
    _assert_minimal_diff(lock, mutation, natural_witness, intervention_witness)

    bits = dict(
        answerability_by_view
        or {"FullTrace": AnswerabilityBits(natural=True, intervention=True)}
    )
    if not bits or not all(isinstance(value, AnswerabilityBits) for value in bits.values()):
        raise ValidationError("pair record requires typed per-view answerability bits")
    natural_member = PairMember(
        source_unit_id=lock.source_unit_id,
        claim_id=lock.claim_id,
        semantic_claim=copy.deepcopy(lock.semantic_claim),
        semantic_claim_hash=lock.semantic_claim_hash,
        graph=copy.deepcopy(lock.graph),
    )
    intervention_member = PairMember(
        source_unit_id=lock.source_unit_id,
        claim_id=lock.claim_id,
        semantic_claim=intervention_semantic,
        semantic_claim_hash=lock.semantic_claim_hash,
        graph=copy.deepcopy(mutation.mutated_graph),
    )
    if natural_member.source_unit_id != intervention_member.source_unit_id:
        raise ValidationError("pair members left their source-unit cluster")
    assert_lock_intact(lock, natural_source=natural_source)
    record = PairRecord(
        pair_id=pair_id,
        source_unit_id=lock.source_unit_id,
        natural_case_pointer=lock.natural_case_pointer,
        template_id=mutation.operator_id,
        semantic_claim_hash=lock.semantic_claim_hash,
        natural_source_hash=lock.natural_source_hash,
        operator_id=mutation.operator_id,
        operator_version=mutation.operator_version,
        patch=mutation.patch,
        allowed_paths=mutation.patch.allowed_paths,
        inverse_patch=mutation.inverse_patch,
        natural_truth=natural_witness.truth,
        intervention_truth=intervention_witness.truth,
        answerability_by_view=bits,
    )
    return ValidatedPair(
        record=record,
        natural_member=natural_member,
        intervention_member=intervention_member,
        natural_witness=natural_witness,
        intervention_witness=intervention_witness,
    )
