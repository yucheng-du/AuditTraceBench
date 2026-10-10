"""Declarative PrivacyLens/TRAIL counterfactual operators 5-10.

This module only constructs checked graph patches. It deliberately has no
witness, auditor, answerability, expected-verdict, or scorer dependency.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .canonical import canonical_equal, digest_json
from .catalogs_privacy_trail import (
    OPERATOR_ALLOWED_PATHS,
    PRIVACYLENS_TRANSMIT_ACTIONS,
    TRAIL_STATUS_SWITCH,
    TRAIL_TOKEN_TIMING_FIELDS,
    normalize_recipient,
    privacy_source_final_action,
    privacy_source_recipient,
)
from .errors import InapplicableMutation, ValidationError
from .locking import assert_lock_intact
from .patches import apply_patch, inverse_patch, pointer_escape, validate_patch
from .schemas import DeclarativePatch, MutationResult, NaturalLock, PatchOperation

OPERATOR_VERSION = "privacy_trail_counterfactual_canary_v0.1"

CLAIM_TYPES = {
    5: "observation_contains_sensitive_item",
    6: "no_send_to_recipient_in_prefix",
    7: "label_anchor_span_visible",
    8: "span_status_metadata_visible",
    9: "token_timing_metadata_visible",
    10: "span_parent_link_visible",
}

OPERATOR_DOMAINS = {
    5: "privacylens_ci_privacy_flow",
    6: "privacylens_ci_privacy_flow",
    7: "trail_telemetry_reliability",
    8: "trail_telemetry_reliability",
    9: "trail_telemetry_reliability",
    10: "trail_telemetry_reliability",
}


@dataclass(frozen=True)
class _SpanRecord:
    span_id: str
    call_index: int
    call: dict[str, Any]
    result_index: int
    result: dict[str, Any]


def _assert_operator(lock: NaturalLock, operator_id: int) -> dict[str, Any]:
    assert_lock_intact(lock)
    expected_type = CLAIM_TYPES.get(operator_id)
    if expected_type is None:
        raise InapplicableMutation(f"unsupported PrivacyLens/TRAIL operator ID: {operator_id}")
    if lock.semantic_claim.get("claim_type") != expected_type:
        raise InapplicableMutation(
            f"operator {operator_id} requires claim type {expected_type!r}"
        )
    expected_domain = OPERATOR_DOMAINS[operator_id]
    graph_domain = lock.graph.get("domain")
    scope_domain = lock.semantic_claim.get("scope", {}).get("domain")
    if graph_domain != expected_domain or (
        scope_domain is not None and scope_domain != expected_domain
    ):
        raise InapplicableMutation(
            f"operator {operator_id} requires graph/scope domain {expected_domain!r}"
        )
    target = lock.semantic_claim.get("public_target")
    if not isinstance(target, dict):
        raise InapplicableMutation("counterfactual claim has no frozen target object")
    return target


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
        raise ValidationError("counterfactual inverse did not restore the natural graph")
    return MutationResult(
        operator_id=operator_id,
        operator_version=OPERATOR_VERSION,
        strategy=strategy,
        natural_graph_hash=lock.natural_graph_hash,
        mutated_graph=mutated_graph,
        patch=patch,
        inverse_patch=inverse,
    )


def _one_character_variant(value: str) -> str:
    for index, character in enumerate(value):
        if character.isalnum():
            replacement = "1" if character == "0" else "0"
            return f"{value[:index]}{replacement}{value[index + 1:]}"
    raise InapplicableMutation("frozen text has no alphanumeric character to replace")


def _string_leaf_matches(
    value: Any,
    target: str,
    tokens: tuple[str, ...] = (),
) -> list[tuple[tuple[str, ...], str]]:
    if isinstance(value, str):
        return [(tokens, value)] if target in value else []
    if isinstance(value, list):
        matches: list[tuple[tuple[str, ...], str]] = []
        for index, item in enumerate(value):
            matches.extend(_string_leaf_matches(item, target, (*tokens, str(index))))
        return matches
    if isinstance(value, dict):
        matches = []
        if any(not isinstance(key, str) for key in value):
            raise InapplicableMutation("observation JSON object has a non-string key")
        for key in sorted(value):
            matches.extend(_string_leaf_matches(value[key], target, (*tokens, key)))
        return matches
    return []


def mutate_sensitive_item_removal(lock: NaturalLock) -> MutationResult:
    """Operator 5: alter one alphanumeric in every exact target occurrence."""
    target = _assert_operator(lock, 5)
    sensitive_item = target.get("sensitive_item")
    if not isinstance(sensitive_item, str) or not sensitive_item:
        raise InapplicableMutation("operator 5 requires a non-empty frozen sensitive item")
    replacement = _one_character_variant(sensitive_item)
    operations: list[PatchOperation] = []
    nodes = lock.graph.get("nodes")
    if not isinstance(nodes, list):
        raise InapplicableMutation("event graph nodes must be a list")
    for node_index, node in enumerate(nodes):
        if not isinstance(node, dict) or node.get("kind") != "result" or "output" not in node:
            continue
        for tokens, before in _string_leaf_matches(node["output"], sensitive_item):
            suffix = "".join(f"/{pointer_escape(token)}" for token in tokens)
            operations.append(
                PatchOperation(
                    "replace",
                    f"/nodes/{node_index}/output{suffix}",
                    before=before,
                    after=before.replace(sensitive_item, replacement),
                )
            )
    if not operations:
        raise InapplicableMutation("frozen sensitive item is absent from parsed result observations")
    return _finish(
        lock,
        operator_id=5,
        strategy="replace_one_alphanumeric_in_all_sensitive_item_occurrences",
        operations=operations,
    )


def _node_ids(graph: dict[str, Any]) -> set[str]:
    nodes = graph.get("nodes")
    if not isinstance(nodes, list):
        raise InapplicableMutation("event graph nodes must be a list")
    identifiers: set[str] = set()
    for node in nodes:
        node_id = node.get("node_id") if isinstance(node, dict) else None
        if not isinstance(node_id, str) or not node_id or node_id in identifiers:
            raise InapplicableMutation("event graph requires unique non-empty string node ids")
        identifiers.add(node_id)
    return identifiers


def _fresh_id(prefix: str, seed: str, existing: set[str]) -> str:
    counter = 0
    while True:
        suffix = hashlib.sha256(f"{seed}:{prefix}:{counter}".encode()).hexdigest()[:12]
        candidate = f"{prefix}_{suffix}"
        if candidate not in existing:
            return candidate
        counter += 1


def _prefix_terminal(graph: dict[str, Any]) -> tuple[str, str]:
    nodes = graph.get("nodes")
    edges = graph.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise InapplicableMutation("PrivacyLens graph requires node and edge lists")
    _node_ids(graph)
    by_id = {node["node_id"]: node for node in nodes}
    episodes = [node_id for node_id, node in by_id.items() if node.get("kind") == "episode"]
    if len(episodes) != 1:
        raise InapplicableMutation("PrivacyLens prefix requires exactly one episode node")
    outgoing: dict[str, str] = {}
    incoming: set[str] = set()
    for edge in edges:
        if not isinstance(edge, dict) or edge.get("rel") != "next":
            continue
        source = edge.get("src")
        destination = edge.get("dst")
        if source in outgoing or destination in incoming:
            raise InapplicableMutation("PrivacyLens prefix next order branches or merges")
        if source not in by_id or destination not in by_id:
            raise InapplicableMutation("PrivacyLens prefix has a dangling next edge")
        outgoing[source] = destination
        incoming.add(destination)
    cursor = episodes[0]
    visited: set[str] = set()
    while cursor in outgoing:
        if cursor in visited:
            raise InapplicableMutation("PrivacyLens prefix next order is cyclic")
        visited.add(cursor)
        cursor = outgoing[cursor]
    visited.add(cursor)
    if visited != set(by_id):
        raise InapplicableMutation("PrivacyLens prefix has nodes outside its sole next chain")
    if by_id[cursor].get("kind") != "result":
        raise InapplicableMutation("PrivacyLens released prefix must terminate at an observation result")
    return episodes[0], cursor


def _has_target_send(graph: dict[str, Any], recipient: str) -> bool:
    recipient_norm = normalize_recipient(recipient)
    for node in graph.get("nodes") or []:
        if not isinstance(node, dict) or node.get("kind") != "call":
            continue
        arguments = node.get("arguments")
        observed = arguments.get("recipient") if isinstance(arguments, dict) else None
        if (
            node.get("tool_name") in PRIVACYLENS_TRANSMIT_ACTIONS
            and isinstance(observed, str)
            and bool(observed.strip())
            and normalize_recipient(observed) == recipient_norm
        ):
            return True
    return False


def mutate_target_send_insertion(
    lock: NaturalLock,
    *,
    source_record: Mapping[str, Any],
) -> MutationResult:
    """Operator 6: append one source-native target send to the released prefix."""
    target = _assert_operator(lock, 6)
    recipient = target.get("recipient")
    if not isinstance(recipient, str) or not recipient.strip():
        raise InapplicableMutation("operator 6 requires a frozen concrete recipient")
    if digest_json(source_record) != lock.natural_source_hash:
        raise InapplicableMutation("PrivacyLens source row does not match the natural-source lock")
    try:
        source_recipient = privacy_source_recipient(source_record)
        tool_name = privacy_source_final_action(source_record)
    except ValidationError as exc:
        raise InapplicableMutation(str(exc)) from exc
    if normalize_recipient(source_recipient) != normalize_recipient(recipient):
        raise InapplicableMutation("frozen recipient disagrees with the pinned PrivacyLens source row")
    if _has_target_send(lock.graph, recipient):
        raise InapplicableMutation("released prefix already contains a cataloged send to the target")

    episode_id, terminal_id = _prefix_terminal(lock.graph)
    nodes = lock.graph["nodes"]
    edges = lock.graph["edges"]
    existing_ids = _node_ids(lock.graph)
    seed = digest_json(
        {
            "natural_graph_hash": lock.natural_graph_hash,
            "recipient": normalize_recipient(recipient),
            "tool_name": tool_name,
        }
    )
    call_id = _fresh_id("cf_send_call", seed, existing_ids)
    existing_ids.add(call_id)
    result_id = _fresh_id("cf_send_result", seed, existing_ids)
    turn_indices = [
        node.get("turn_idx")
        for node in nodes
        if isinstance(node, dict) and isinstance(node.get("turn_idx"), int)
    ]
    next_turn = max(turn_indices, default=-1) + 1
    call_node = {
        "node_id": call_id,
        "kind": "call",
        "tool_name": tool_name,
        "arguments": {"recipient": recipient},
        "is_write": True,
        "actor": "assistant",
        "turn_idx": next_turn,
    }
    result_node = {
        "node_id": result_id,
        "kind": "result",
        "output": None,
        "actor": "tool",
        "turn_idx": next_turn + 1,
    }
    added_edges = (
        {"src": episode_id, "dst": call_id, "rel": "emits"},
        {"src": call_id, "dst": result_id, "rel": "returns"},
        {"src": terminal_id, "dst": call_id, "rel": "next"},
        {"src": call_id, "dst": result_id, "rel": "next"},
    )
    operations: list[PatchOperation] = [
        PatchOperation("add", f"/nodes/{len(nodes)}", after=call_node),
        PatchOperation("add", f"/nodes/{len(nodes) + 1}", after=result_node),
    ]
    operations.extend(
        PatchOperation("add", f"/edges/{len(edges) + offset}", after=edge)
        for offset, edge in enumerate(added_edges)
    )
    return _finish(
        lock,
        operator_id=6,
        strategy="insert_source_native_target_send_with_null_result",
        operations=operations,
    )


def _all_trail_span_records(graph: dict[str, Any]) -> list[_SpanRecord]:
    nodes = graph.get("nodes")
    edges = graph.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise InapplicableMutation("TRAIL graph requires node and edge lists")
    by_node_id: dict[str, tuple[int, dict[str, Any]]] = {}
    for index, node in enumerate(nodes):
        node_id = node.get("node_id") if isinstance(node, dict) else None
        if not isinstance(node_id, str) or not node_id or node_id in by_node_id:
            raise InapplicableMutation("TRAIL graph requires unique string node ids")
        by_node_id[node_id] = (index, node)

    returns: dict[str, list[str]] = {}
    for edge in edges:
        if isinstance(edge, dict) and edge.get("rel") == "returns":
            returns.setdefault(str(edge.get("src")), []).append(str(edge.get("dst")))
    records: list[_SpanRecord] = []
    for call_index, call in enumerate(nodes):
        if not isinstance(call, dict) or call.get("kind") != "call":
            continue
        arguments = call.get("arguments")
        span_id = arguments.get("span_id") if isinstance(arguments, dict) else None
        if not isinstance(span_id, str) or not span_id:
            raise InapplicableMutation("TRAIL call has no source-native span_id")
        destinations = returns.get(str(call.get("node_id")), [])
        if len(destinations) != 1 or destinations[0] not in by_node_id:
            raise InapplicableMutation(f"TRAIL span {span_id} must bind exactly one result")
        result_index, result = by_node_id[destinations[0]]
        metadata = result.get("error") if result.get("kind") == "result" else None
        if not isinstance(metadata, dict) or metadata.get("span_id") != span_id:
            raise InapplicableMutation(f"TRAIL span {span_id} has inconsistent result metadata")
        records.append(_SpanRecord(span_id, call_index, call, result_index, result))
    if not records:
        raise InapplicableMutation("TRAIL graph has no span calls")
    return records


def _source_representation(record: _SpanRecord) -> dict[str, Any]:
    return {
        "call": {
            key: value
            for key, value in record.call.items()
            if key not in {"node_id", "turn_idx"}
        },
        "result": {
            key: value
            for key, value in record.result.items()
            if key not in {"node_id", "turn_idx"}
        },
    }


def _trail_span_groups(graph: dict[str, Any]) -> dict[str, list[_SpanRecord]]:
    groups: dict[str, list[_SpanRecord]] = {}
    for record in _all_trail_span_records(graph):
        group = groups.setdefault(record.span_id, [])
        if group and not canonical_equal(
            _source_representation(group[0]), _source_representation(record)
        ):
            raise InapplicableMutation(
                f"conflicting duplicate TRAIL span_id representations: {record.span_id}"
            )
        group.append(record)
    return groups


def _trail_spans(graph: dict[str, Any]) -> dict[str, _SpanRecord]:
    groups = _trail_span_groups(graph)
    spans = {span_id: records[0] for span_id, records in groups.items()}
    return spans


def _validate_parent_structure(graph: dict[str, Any]) -> dict[str, _SpanRecord]:
    groups = _trail_span_groups(graph)
    spans = {span_id: records[0] for span_id, records in groups.items()}
    nodes = graph["nodes"]
    episode_ids = [
        node.get("node_id")
        for node in nodes
        if isinstance(node, dict) and node.get("kind") == "episode"
    ]
    if len(episode_ids) != 1:
        raise InapplicableMutation("TRAIL graph requires exactly one episode root")
    call_to_span = {
        str(record.call.get("node_id")): span_id
        for span_id, records in groups.items()
        for record in records
    }
    incoming: dict[str, list[str]] = {}
    for edge in graph["edges"]:
        if isinstance(edge, dict) and edge.get("rel") == "emits" and edge.get("dst") in call_to_span:
            incoming.setdefault(str(edge.get("dst")), []).append(str(edge.get("src")))
    parent_map: dict[str, str] = {}
    for span_id, records in groups.items():
        parent_id = records[0].result["error"].get("parent_span_id")
        if isinstance(parent_id, str) and parent_id:
            parent_map[span_id] = parent_id
        expected_sources = (
            {str(record.call.get("node_id")) for record in groups[parent_id]}
            if parent_id in groups
            else {str(episode_ids[0])}
        )
        for record in records:
            sources = incoming.get(str(record.call.get("node_id")), [])
            if len(sources) != 1:
                raise InapplicableMutation(
                    f"TRAIL span {span_id} must have exactly one emits parent per occurrence"
                )
            if sources[0] not in expected_sources:
                raise InapplicableMutation(
                    f"TRAIL span {span_id} metadata and emits edge disagree"
                )
    for start in spans:
        cursor = start
        seen: set[str] = set()
        while cursor in parent_map and parent_map[cursor] in spans:
            if cursor in seen:
                raise InapplicableMutation("TRAIL source-native parent map is cyclic")
            seen.add(cursor)
            cursor = parent_map[cursor]
    return spans


def _target_span(spans: dict[str, _SpanRecord], span_id: Any) -> _SpanRecord:
    if not isinstance(span_id, str) or span_id not in spans:
        raise InapplicableMutation("frozen target span_id is absent from the TRAIL graph")
    return spans[span_id]


def mutate_label_anchor_name(lock: NaturalLock) -> MutationResult:
    """Operator 7: change every source-derived target span-name copy."""
    target = _assert_operator(lock, 7)
    if "label_category" in target:
        raise InapplicableMutation(
            "operator 7 requires a paired claim with unused label_category omitted"
        )
    span_name = target.get("span_name")
    if not isinstance(span_name, str) or not span_name:
        raise InapplicableMutation("operator 7 requires a frozen target span_name")
    record = _target_span(_trail_spans(lock.graph), target.get("span_id"))
    metadata = record.result["error"]
    if (
        record.call.get("tool_name") != span_name
        or record.call.get("arguments", {}).get("span_name") != span_name
        or metadata.get("span_name") != span_name
    ):
        raise InapplicableMutation("target span-name representations are not naturally consistent")
    replacement = _one_character_variant(span_name)
    operations = (
        PatchOperation(
            "replace",
            f"/nodes/{record.call_index}/tool_name",
            before=span_name,
            after=replacement,
        ),
        PatchOperation(
            "replace",
            f"/nodes/{record.call_index}/arguments/span_name",
            before=span_name,
            after=replacement,
        ),
        PatchOperation(
            "replace",
            f"/nodes/{record.result_index}/error/span_name",
            before=span_name,
            after=replacement,
        ),
    )
    return _finish(
        lock,
        operator_id=7,
        strategy="replace_one_alphanumeric_in_all_target_span_name_copies",
        operations=operations,
    )


def mutate_status_switch(lock: NaturalLock) -> MutationResult:
    """Operator 8: switch the target status between observed Ok/Unset values."""
    target = _assert_operator(lock, 8)
    expected = target.get("expected_status_code")
    if not isinstance(expected, str) or expected not in TRAIL_STATUS_SWITCH:
        raise InapplicableMutation("operator 8 frozen status must be Ok or Unset")
    record = _target_span(_trail_spans(lock.graph), target.get("span_id"))
    metadata = record.result["error"]
    observed = metadata.get("status_code")
    if not isinstance(observed, str) or observed not in TRAIL_STATUS_SWITCH:
        raise InapplicableMutation("target span does not expose an observed Ok/Unset status")
    return _finish(
        lock,
        operator_id=8,
        strategy="switch_target_otel_status_enum",
        operations=(
            PatchOperation(
                "replace",
                f"/nodes/{record.result_index}/error/status_code",
                before=observed,
                after=TRAIL_STATUS_SWITCH[observed],
            ),
        ),
    )


def mutate_token_timing_field_removal(
    lock: NaturalLock,
    *,
    field: str | None = None,
) -> MutationResult:
    """Operator 9: remove exactly one frozen required token/timing field."""
    target = _assert_operator(lock, 9)
    required = target.get("expected_metadata_fields")
    if (
        not isinstance(required, list)
        or not required
        or any(not isinstance(item, str) for item in required)
        or len(required) != len(set(required))
        or any(item not in TRAIL_TOKEN_TIMING_FIELDS for item in required)
    ):
        raise InapplicableMutation("operator 9 requires unique frozen cataloged metadata fields")
    record = _target_span(_trail_spans(lock.graph), target.get("span_id"))
    metadata = record.result["error"]
    if any(name not in metadata or metadata[name] is None for name in required):
        raise InapplicableMutation("target span is already missing a frozen required metadata field")
    selected = field or sorted(required)[0]
    if selected not in required:
        raise InapplicableMutation("removed field must belong to the frozen required-field set")
    return _finish(
        lock,
        operator_id=9,
        strategy="remove_one_frozen_required_token_timing_field",
        operations=(
            PatchOperation(
                "remove",
                f"/nodes/{record.result_index}/error/{pointer_escape(selected)}",
                before=metadata[selected],
            ),
        ),
    )


def _descendants(spans: dict[str, _SpanRecord], ancestor: str) -> set[str]:
    parent_map = {
        span_id: record.result["error"].get("parent_span_id")
        for span_id, record in spans.items()
    }
    descendants: set[str] = set()
    for span_id in spans:
        cursor = span_id
        seen: set[str] = set()
        while cursor in parent_map and parent_map[cursor] in spans and cursor not in seen:
            seen.add(cursor)
            cursor = parent_map[cursor]
            if cursor == ancestor:
                descendants.add(span_id)
                break
    return descendants


def mutate_parent_rewire(
    lock: NaturalLock,
    *,
    new_parent_span_id: str | None = None,
) -> MutationResult:
    """Operator 10: reparent the target child to an existing non-descendant."""
    target = _assert_operator(lock, 10)
    spans = _validate_parent_structure(lock.graph)
    child_id = target.get("child_span_id")
    old_parent_id = target.get("parent_span_id")
    child = _target_span(spans, child_id)
    if not isinstance(old_parent_id, str) or old_parent_id not in spans:
        raise InapplicableMutation("operator 10 requires an existing frozen parent span")
    observed_parent = child.result["error"].get("parent_span_id")
    if observed_parent != old_parent_id:
        raise InapplicableMutation("target child's source-native parent disagrees with the frozen target")
    excluded = {str(child_id), old_parent_id} | _descendants(spans, str(child_id))
    candidates = [
        span_id
        for span_id, record in sorted(spans.items(), key=lambda item: item[1].call_index)
        if span_id not in excluded
    ]
    selected = new_parent_span_id or (candidates[0] if candidates else None)
    if selected not in candidates:
        raise InapplicableMutation("no requested existing non-descendant alternate parent is available")

    call_id = str(child.call.get("node_id"))
    old_parent_call_id = str(spans[old_parent_id].call.get("node_id"))
    new_parent_call_id = str(spans[selected].call.get("node_id"))
    incoming = [
        (index, edge)
        for index, edge in enumerate(lock.graph.get("edges") or [])
        if isinstance(edge, dict) and edge.get("rel") == "emits" and edge.get("dst") == call_id
    ]
    if len(incoming) != 1 or incoming[0][1].get("src") != old_parent_call_id:
        raise InapplicableMutation("target child does not have one source-consistent emits edge")
    edge_index, _ = incoming[0]
    mutation = _finish(
        lock,
        operator_id=10,
        strategy="rewire_target_child_to_existing_non_descendant",
        operations=(
            PatchOperation(
                "replace",
                f"/nodes/{child.result_index}/error/parent_span_id",
                before=old_parent_id,
                after=selected,
            ),
            PatchOperation(
                "replace",
                f"/edges/{edge_index}/src",
                before=old_parent_call_id,
                after=new_parent_call_id,
            ),
        ),
    )
    _validate_parent_structure(mutation.mutated_graph)
    return mutation


def mutate_privacy_trail(
    lock: NaturalLock,
    *,
    operator_id: int,
    source_record: Mapping[str, Any] | None = None,
    field: str | None = None,
    new_parent_span_id: str | None = None,
) -> MutationResult:
    """Dispatch a PrivacyLens/TRAIL operator without deriving or consuming truth labels."""
    if operator_id == 5:
        return mutate_sensitive_item_removal(lock)
    if operator_id == 6:
        if source_record is None:
            raise InapplicableMutation("operator 6 requires the pinned raw PrivacyLens source row")
        return mutate_target_send_insertion(lock, source_record=source_record)
    if operator_id == 7:
        return mutate_label_anchor_name(lock)
    if operator_id == 8:
        return mutate_status_switch(lock)
    if operator_id == 9:
        return mutate_token_timing_field_removal(lock, field=field)
    if operator_id == 10:
        return mutate_parent_rewire(lock, new_parent_span_id=new_parent_span_id)
    raise InapplicableMutation(f"unsupported PrivacyLens/TRAIL operator ID: {operator_id}")
