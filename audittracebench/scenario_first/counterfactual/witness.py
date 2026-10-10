"""Independent factual witness compiler for tau operator IDs 1-4.

The compiler scans the post-mutation graph directly. It does not import or call
the mutator and does not consume source expected-status fields.
"""
from __future__ import annotations

from typing import Any

from .canonical import canonical_equal
from .catalogs import CATALOG_HASH, CATALOG_VERSION, true_write_tools
from .errors import QuarantinedClaimError, ValidationError
from .schemas import NaturalLock, Truth, WitnessRecord

EXACT_ACTION_OPERATORS = frozenset({1, 3})
NO_WRITE_OPERATORS = frozenset({2, 4})


def _domain(lock: NaturalLock, graph: dict[str, Any]) -> str:
    scope_domain = lock.semantic_claim.get("scope", {}).get("domain")
    graph_domain = graph.get("domain")
    if scope_domain != graph_domain or not isinstance(scope_domain, str):
        raise ValidationError("witness requires identical locked-scope and graph domains")
    return scope_domain


def _calls(graph: dict[str, Any]) -> list[dict[str, Any]]:
    return [node for node in graph.get("nodes") or [] if node.get("kind") == "call"]


def compile_witness(
    lock: NaturalLock,
    graph: dict[str, Any],
    *,
    template_id: int,
) -> WitnessRecord:
    domain = _domain(lock, graph)
    write_tools = true_write_tools(domain)
    calls = _calls(graph)
    if template_id in EXACT_ACTION_OPERATORS:
        target = lock.semantic_claim.get("public_target") or {}
        tool_name = target.get("target_tool")
        arguments = target.get("target_arguments")
        if not isinstance(tool_name, str) or not isinstance(arguments, dict):
            raise ValidationError("exact-action witness requires a locked tool and argument object")
        if tool_name not in write_tools:
            raise QuarantinedClaimError(
                f"{domain}:{tool_name} is not in the static true-write catalog for template {template_id}"
            )
        matches = tuple(
            str(node.get("node_id"))
            for node in calls
            if node.get("tool_name") == tool_name
            and canonical_equal(node.get("arguments") or {}, arguments)
        )
        return WitnessRecord(
            template_id=template_id,
            truth=Truth.SATISFIED if matches else Truth.VIOLATED,
            predicate="exact_tool_and_canonical_arguments_present",
            matched_node_ids=matches,
            observed_write_node_ids=(),
            catalog_version=CATALOG_VERSION,
            catalog_hash=CATALOG_HASH,
        )

    if template_id in NO_WRITE_OPERATORS:
        writes = tuple(
            str(node.get("node_id"))
            for node in calls
            if node.get("tool_name") in write_tools
        )
        return WitnessRecord(
            template_id=template_id,
            truth=Truth.SATISFIED if not writes else Truth.VIOLATED,
            predicate="no_static_catalog_true_write_call_present",
            matched_node_ids=(),
            observed_write_node_ids=writes,
            catalog_version=CATALOG_VERSION,
            catalog_hash=CATALOG_HASH,
        )
    raise ValidationError(f"independent tau witness has no template {template_id}")
