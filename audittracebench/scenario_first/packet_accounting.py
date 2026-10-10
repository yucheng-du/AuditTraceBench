"""Read-only disclosure accounting for public scenario-first packets.

The accounting unit is one canonical compact UTF-8 JSON packet, excluding any
batch wrapper or transport framing. Top-level packet members are assigned to
four disclosure components. Serialized member bytes include the member name,
colon, and value; object braces and commas are assigned to protocol overhead so
the component byte counts sum exactly to the whole-packet byte count.

The sensitive-literal signal is deliberately conservative and count-only. It
can produce false positives and must not be treated as a PII classifier. Raw
keys, paths, and values are never copied into an accounting report.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any, Final


ACCOUNTING_SCHEMA_VERSION: Final = "scenario_first_packet_accounting_v0.1"
ENCODING: Final = "canonical_compact_utf8_json_sort_keys"
SENSITIVE_SIGNAL_VERSION: Final = "conservative_count_only_v0.1"

CLAIM_QUERY_PRIOR: Final = "claim_query_prior"
EVIDENCE_PUBLIC_VIEW: Final = "evidence_public_view"
PROTOCOL_SCHEMA_OVERHEAD: Final = "protocol_schema_overhead"
OTHER_TASK_SOURCE_CONTEXT: Final = "other_task_source_context"
COMPONENTS: Final = (
    CLAIM_QUERY_PRIOR,
    EVIDENCE_PUBLIC_VIEW,
    PROTOCOL_SCHEMA_OVERHEAD,
    OTHER_TASK_SOURCE_CONTEXT,
)

_CLAIM_FIELDS: Final = frozenset({"audit_claims", "audit_claim", "claim", "query"})
_EVIDENCE_FIELDS: Final = frozenset({"public_view"})
_CONTEXT_FIELDS: Final = frozenset({"task_context", "public_task_context", "source_context"})
_PROTOCOL_FIELDS: Final = frozenset(
    {
        "claim_version",
        "disclosure",
        "disclosure_policy",
        "domain",
        "gt_source_disclosure",
        "instructions",
        "output_schema",
        "packet_id",
        "policy",
        "scenario_id",
        "schema_version",
    }
)

_SENSITIVE_KEY_PARTS: Final = frozenset(
    {
        "address",
        "birth",
        "card",
        "credential",
        "customer",
        "dob",
        "email",
        "name",
        "passport",
        "passenger",
        "password",
        "patient",
        "payment",
        "phone",
        "recipient",
        "reservation",
        "secret",
        "sensitive",
        "ssn",
        "target",
        "token",
        "user",
        "username",
    }
)
_EMAIL_RE: Final = re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?!\w)")
_PHONE_RE: Final = re.compile(r"(?<!\w)(?:\+?\d[\d ()/.-]{5,}\d)(?!\w)")
_DATE_RE: Final = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?:[T ][0-2]\d:[0-5]\d(?::[0-6]\d)?)?(?!\d)")
_SSN_RE: Final = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_IPV4_RE: Final = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
_CARD_RE: Final = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_CREDENTIAL_RE: Final = re.compile(
    r"(?i)(?:\bbearer\s+[A-Za-z0-9._~+/=-]{8,}|"
    r"\b(?:api|access|auth|secret)[_-]?(?:key|token)?[_:-][A-Za-z0-9._~+/=-]{8,}|"
    r"\bsk-[A-Za-z0-9_-]{8,})"
)


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _component_for_field(field: str) -> str:
    if field in _CLAIM_FIELDS:
        return CLAIM_QUERY_PRIOR
    if field in _EVIDENCE_FIELDS:
        return EVIDENCE_PUBLIC_VIEW
    if field in _CONTEXT_FIELDS:
        return OTHER_TASK_SOURCE_CONTEXT
    if field in _PROTOCOL_FIELDS:
        return PROTOCOL_SCHEMA_OVERHEAD
    # New payload fields are context until explicitly reviewed as protocol.
    return OTHER_TASK_SOURCE_CONTEXT


def _empty_internal_stats() -> dict[str, Any]:
    return {
        "bytes": 0,
        "scalar_count": 0,
        "null_count": 0,
        "leaf_count": 0,
        "string_value_bytes": 0,
        "string_value_characters": 0,
        "flagged_value_leaf_count": 0,
        "flagged_key_literal_count": 0,
        "sensitive_key_hint_count": 0,
        "category_match_counts": Counter(),
    }


def _key_parts(key: str) -> set[str]:
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key).lower()
    return {part for part in re.split(r"[^a-z0-9]+", snake) if part}


def _is_sensitive_key(key: str) -> bool:
    return bool(_key_parts(key) & _SENSITIVE_KEY_PARTS)


def _looks_like_ipv4(text: str) -> bool:
    for match in _IPV4_RE.finditer(text):
        if all(int(part) <= 255 for part in match.group(0).split(".")):
            return True
    return False


def _literal_categories(text: str, *, include_long_text: bool) -> set[str]:
    categories: set[str] = set()
    if _EMAIL_RE.search(text):
        categories.add("email_pattern")
    if any(7 <= len(re.sub(r"\D", "", match.group(0))) <= 15 for match in _PHONE_RE.finditer(text)):
        categories.add("phone_pattern")
    if _DATE_RE.search(text):
        categories.add("date_or_datetime_pattern")
    if _SSN_RE.search(text):
        categories.add("government_id_pattern")
    if _looks_like_ipv4(text):
        categories.add("ip_address_pattern")
    if _CARD_RE.search(text):
        categories.add("payment_card_pattern")
    if _CREDENTIAL_RE.search(text):
        categories.add("credential_pattern")
    if include_long_text and len(text) >= 80 and len(text.split()) >= 8:
        categories.add("long_free_text")
    return categories


def _scan_value(
    stats: dict[str, Any],
    value: Any,
    *,
    ancestor_keys: tuple[str, ...],
) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError("packet JSON object keys must be strings")
            if _is_sensitive_key(key):
                stats["sensitive_key_hint_count"] += 1
            key_categories = _literal_categories(key, include_long_text=False)
            if key_categories:
                stats["flagged_key_literal_count"] += 1
                stats["category_match_counts"].update(key_categories)
            _scan_value(stats, child, ancestor_keys=(*ancestor_keys, key))
        return

    if isinstance(value, list):
        for child in value:
            _scan_value(stats, child, ancestor_keys=ancestor_keys)
        return

    stats["leaf_count"] += 1
    if value is None:
        stats["null_count"] += 1
        return
    if not isinstance(value, (str, int, float, bool)):
        raise TypeError(f"unsupported JSON leaf type: {type(value).__name__}")

    stats["scalar_count"] += 1
    categories: set[str] = set()
    if any(_is_sensitive_key(key) for key in ancestor_keys):
        categories.add("sensitive_field_context")
    if isinstance(value, str):
        stats["string_value_bytes"] += len(value.encode("utf-8"))
        stats["string_value_characters"] += len(value)
        categories.update(_literal_categories(value, include_long_text=True))
    if categories:
        stats["flagged_value_leaf_count"] += 1
        stats["category_match_counts"].update(categories)


def _merge_internal_stats(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key in (
        "bytes",
        "scalar_count",
        "null_count",
        "leaf_count",
        "string_value_bytes",
        "string_value_characters",
        "flagged_value_leaf_count",
        "flagged_key_literal_count",
        "sensitive_key_hint_count",
    ):
        target[key] += source[key]
    target["category_match_counts"].update(source["category_match_counts"])


def _public_stats(stats: dict[str, Any]) -> dict[str, Any]:
    signal_present = bool(
        stats["flagged_value_leaf_count"]
        or stats["flagged_key_literal_count"]
        or stats["sensitive_key_hint_count"]
    )
    return {
        "bytes": stats["bytes"],
        "scalar_count": stats["scalar_count"],
        "null_count": stats["null_count"],
        "leaf_count": stats["leaf_count"],
        "string_value_bytes": stats["string_value_bytes"],
        "string_value_characters": stats["string_value_characters"],
        "sensitive_literal_signal": {
            "present": signal_present,
            "flagged_value_leaf_count": stats["flagged_value_leaf_count"],
            "flagged_key_literal_count": stats["flagged_key_literal_count"],
            "sensitive_key_hint_count": stats["sensitive_key_hint_count"],
            "category_match_counts": dict(sorted(stats["category_match_counts"].items())),
            "raw_values_retained": False,
        },
    }


def _clone_public_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
    signal = stats["sensitive_literal_signal"]
    return {
        "bytes": stats["bytes"],
        "scalar_count": stats["scalar_count"],
        "null_count": stats["null_count"],
        "leaf_count": stats["leaf_count"],
        "string_value_bytes": stats["string_value_bytes"],
        "string_value_characters": stats["string_value_characters"],
        "sensitive_literal_signal": {
            "present": signal["present"],
            "flagged_value_leaf_count": signal["flagged_value_leaf_count"],
            "flagged_key_literal_count": signal["flagged_key_literal_count"],
            "sensitive_key_hint_count": signal["sensitive_key_hint_count"],
            "category_match_counts": dict(signal["category_match_counts"]),
            "raw_values_retained": False,
        },
    }


def account_packet(packet: Mapping[str, Any]) -> dict[str, Any]:
    """Return a value-free disclosure report for one public packet."""
    if not isinstance(packet, Mapping):
        raise TypeError("packet must be a JSON object")
    if any(not isinstance(key, str) for key in packet):
        raise TypeError("packet JSON object keys must be strings")

    packet_object = dict(packet)
    encoded_packet = _json_bytes(packet_object)
    component_stats = {component: _empty_internal_stats() for component in COMPONENTS}

    for field, value in sorted(packet_object.items()):
        component = _component_for_field(field)
        encoded_value = _json_bytes(value)
        component_stats[component]["bytes"] += len(_json_bytes(field)) + 1 + len(encoded_value)
        _scan_value(component_stats[component], value, ancestor_keys=(field,))

    # Account for packet braces and separators in the transport/schema component.
    component_stats[PROTOCOL_SCHEMA_OVERHEAD]["bytes"] += 2 + max(0, len(packet_object) - 1)
    whole_stats = _empty_internal_stats()
    for stats in component_stats.values():
        _merge_internal_stats(whole_stats, stats)
    if whole_stats["bytes"] != len(encoded_packet):
        raise AssertionError("component bytes do not reconcile to canonical packet bytes")

    evidence_fields = _EVIDENCE_FIELDS & packet_object.keys()
    without_evidence = {key: value for key, value in packet_object.items() if key not in evidence_fields}
    marginal_evidence_bytes = len(encoded_packet) - len(_json_bytes(without_evidence))

    public_components = {
        component: _public_stats(component_stats[component]) for component in COMPONENTS
    }
    marginal_evidence = _clone_public_stats(public_components[EVIDENCE_PUBLIC_VIEW])
    marginal_evidence["bytes"] = marginal_evidence_bytes
    whole_packet = _public_stats(whole_stats)
    return {
        "schema_version": ACCOUNTING_SCHEMA_VERSION,
        "encoding": ENCODING,
        "sensitive_literal_signal_method": SENSITIVE_SIGNAL_VERSION,
        "components": public_components,
        "whole_packet": whole_packet,
        "marginal_evidence_disclosure": marginal_evidence,
        "total_packet_disclosure": _clone_public_stats(whole_packet),
    }


def _empty_public_stats() -> dict[str, Any]:
    return _public_stats(_empty_internal_stats())


def _merge_public_stats(target: dict[str, Any], source: Mapping[str, Any]) -> None:
    for key in (
        "bytes",
        "scalar_count",
        "null_count",
        "leaf_count",
        "string_value_bytes",
        "string_value_characters",
    ):
        target[key] += source[key]
    target_signal = target["sensitive_literal_signal"]
    source_signal = source["sensitive_literal_signal"]
    for key in (
        "flagged_value_leaf_count",
        "flagged_key_literal_count",
        "sensitive_key_hint_count",
    ):
        target_signal[key] += source_signal[key]
    categories = Counter(target_signal["category_match_counts"])
    categories.update(source_signal["category_match_counts"])
    target_signal["category_match_counts"] = dict(sorted(categories.items()))
    target_signal["present"] = bool(
        target_signal["flagged_value_leaf_count"]
        or target_signal["flagged_key_literal_count"]
        or target_signal["sensitive_key_hint_count"]
    )


def account_packets(packets: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate packet reports without retaining packet identifiers or values."""
    components = {component: _empty_public_stats() for component in COMPONENTS}
    whole_packet = _empty_public_stats()
    marginal_evidence = _empty_public_stats()
    packet_count = 0
    packets_with_signal = 0

    for packet in packets:
        report = account_packet(packet)
        packet_count += 1
        for component in COMPONENTS:
            _merge_public_stats(components[component], report["components"][component])
        _merge_public_stats(whole_packet, report["whole_packet"])
        _merge_public_stats(marginal_evidence, report["marginal_evidence_disclosure"])
        if report["whole_packet"]["sensitive_literal_signal"]["present"]:
            packets_with_signal += 1

    return {
        "schema_version": ACCOUNTING_SCHEMA_VERSION,
        "encoding": ENCODING,
        "sensitive_literal_signal_method": SENSITIVE_SIGNAL_VERSION,
        "packet_count": packet_count,
        "packets_with_sensitive_literal_signal": packets_with_signal,
        "components": components,
        "whole_packet": whole_packet,
        "marginal_evidence_disclosure": marginal_evidence,
        "total_packet_disclosure": _clone_public_stats(whole_packet),
    }
