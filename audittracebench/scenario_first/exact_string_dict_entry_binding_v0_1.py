"""Exact, lossless string-valued dict-entry citation sensitivity rule.

This module is an append-only diagnostic companion to the frozen TRAIL
scorer.  It does not replace or modify ``trail._quote_supported``.  The
paper-facing sensitivity analyzer combines the frozen strict decision with
the overlay exposed here::

    sensitivity_supported = strict_supported or exact_entry_supported

The overlay changes only quote serialization.  It resolves the citation's
declared node and field path once, requires a visible dictionary, and accepts
exactly one unambiguous string-valued member expression in one of three forms:
``key=value``, ``key: value``, or a JSON member fragment.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal

from audittracebench.scenario_first import trail


SCHEMA_VERSION: Final = "scenario_first_exact_string_dict_entry_binding_v0.1"
Syntax = Literal["key_equals", "key_colon_space", "json_member_fragment"]


@dataclass(frozen=True)
class ExactDictEntryMatch:
    """One unique lossless match in the cited visible dictionary."""

    syntax: Syntax
    key: str
    value: str


@dataclass(frozen=True)
class BindingDecision:
    """Keep strict pass-through separate from the diagnostic overlay."""

    strict_supported: bool
    exact_entry_supported: bool
    sensitivity_supported: bool
    transition: bool
    match: ExactDictEntryMatch | None


def _json_member_fragment(quote: str) -> tuple[str, str] | None:
    """Parse one JSON object member without accepting a full JSON object.

    ``object_pairs_hook`` is required: the default JSON decoder silently
    collapses duplicate keys, which would make an extra-member expression look
    like a single member after parsing.
    """

    try:
        pairs = json.loads(
            "{" + quote + "}",
            object_pairs_hook=lambda value: value,
        )
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(pairs, list) or len(pairs) != 1:
        return None
    pair = pairs[0]
    if (
        not isinstance(pair, tuple)
        or len(pair) != 2
        or type(pair[0]) is not str
        or type(pair[1]) is not str
    ):
        return None
    return pair[0], pair[1]


def _visible_string_entries(value: Any) -> list[tuple[str, str]]:
    if type(value) is not dict:
        return []
    # A marker-bearing object is not a visible value even if a malformed
    # synthetic fixture also places plaintext beside the marker.
    if trail.visible_value(value) is None:
        return []
    rows: list[tuple[str, str]] = []
    for key, raw in value.items():
        if type(key) is not str or type(raw) is not str:
            continue
        visible = trail.visible_value(raw)
        if type(visible) is str:
            rows.append((key, visible))
    return rows


def match_normalized_exact_string_dict_entry(
    cite: Mapping[str, Any],
    public_view: Mapping[str, Any],
) -> ExactDictEntryMatch | None:
    """Return the unique exact-entry overlay match, otherwise fail closed.

    No coercion, trimming, case folding, substring search, sibling-node search,
    or alternate-field search is performed.  The frozen field resolver is used
    once so the sensitivity changes quote serialization and nothing else.
    """

    if type(cite) is not dict or type(public_view) is not dict:
        return None
    node_id = cite.get("view_node_id")
    field_path = cite.get("field_path")
    quote = cite.get("quote")
    if (
        type(node_id) is not str
        or not node_id
        or type(field_path) is not str
        or not field_path
        or type(quote) is not str
    ):
        return None
    nodes = public_view.get("nodes")
    if not isinstance(nodes, list):
        return None
    matched_nodes = [
        node
        for node in nodes
        if type(node) is dict and node.get("node_id") == node_id
    ]
    if len(matched_nodes) != 1:
        return None
    resolved = trail.visible_value(
        trail._field_value(matched_nodes[0], field_path)
    )
    entries = _visible_string_entries(resolved)
    if not entries:
        return None

    candidates: list[ExactDictEntryMatch] = []
    for key, value in entries:
        if quote == f"{key}={value}":
            candidates.append(ExactDictEntryMatch("key_equals", key, value))
        if quote == f"{key}: {value}":
            candidates.append(
                ExactDictEntryMatch("key_colon_space", key, value)
            )

    json_member = _json_member_fragment(quote)
    if json_member is not None:
        json_key, json_value = json_member
        for key, value in entries:
            if json_key == key and json_value == value:
                candidates.append(
                    ExactDictEntryMatch(
                        "json_member_fragment",
                        key,
                        value,
                    )
                )

    # A text that can represent two entries is ambiguous even if both happen
    # to carry the same value.  Exactly one syntax/key/value match is required.
    if len(candidates) != 1:
        return None
    return candidates[0]


def binding_decision(
    cite: Mapping[str, Any],
    public_view: Mapping[str, Any],
) -> BindingDecision:
    """Return strict, overlay, combined, and transition decisions separately."""

    strict = bool(trail._quote_supported(dict(cite), dict(public_view)))
    match = match_normalized_exact_string_dict_entry(cite, public_view)
    exact = match is not None
    return BindingDecision(
        strict_supported=strict,
        exact_entry_supported=exact,
        sensitivity_supported=strict or exact,
        transition=(not strict and exact),
        match=match,
    )
