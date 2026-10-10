"""Whole-packet exposure accounting for matched scenario-first AEP packets.

The view-only metric is the canonical byte length of the ``public_view`` value,
matching the AEP bridge's disclosure-cap convention. Whole-packet accounting
uses the complete canonical packet object. Top-level member names, colons, and
values are assigned to one of four components; object braces and separators are
assigned to protocol/residual fields so the components reconcile exactly.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any, Final

from .aep_bridge_reference import canonical_json, canonical_sha256


ACCOUNTING_SCHEMA_VERSION: Final = "scenario_first_aep_packet_exposure_v0.1"
QUERY_AWARE_METHOD: Final = "QueryAwareAEP"
METADATA_ONLY_METHOD: Final = "MetadataOnly"

PUBLIC_VIEW: Final = "public_view"
AUDIT_CLAIMS_QUERY_PRIOR: Final = "audit_claims_query_prior"
TASK_CONTEXT: Final = "task_context"
PROTOCOL_RESIDUAL: Final = "instructions_schema_protocol_and_residual_public_fields"
TRANSMITTED_COMPONENTS: Final = (
    PUBLIC_VIEW,
    AUDIT_CLAIMS_QUERY_PRIOR,
    TASK_CONTEXT,
    PROTOCOL_RESIDUAL,
)

_CLAIM_FIELDS: Final = frozenset(
    {"audit_claims", "audit_claim", "claim", "claims", "query", "query_prior"}
)
_TASK_CONTEXT_FIELDS: Final = frozenset(
    {"task_context", "public_task_context", "source_context"}
)
_PAIR_VARIANT_FIELDS: Final = frozenset(
    {"packet_id", "disclosure_policy", "policy", "public_view"}
)


class PacketExposureError(ValueError):
    """Raised when packet accounting or matched-set validation fails."""


def canonical_byte_count(value: Any) -> int:
    """Return UTF-8 bytes under the AEP bridge's canonical JSON convention."""
    return len(canonical_json(value).encode("utf-8"))


def _component_for_field(field: str) -> str:
    if field == "public_view":
        return PUBLIC_VIEW
    if field in _CLAIM_FIELDS:
        return AUDIT_CLAIMS_QUERY_PRIOR
    if field in _TASK_CONTEXT_FIELDS:
        return TASK_CONTEXT
    return PROTOCOL_RESIDUAL


def account_transmitted_packet(packet: Mapping[str, Any]) -> dict[str, Any]:
    """Account one canonical packet without batch or API transport framing."""
    if not isinstance(packet, Mapping):
        raise PacketExposureError("packet must be a JSON object")
    if any(not isinstance(field, str) for field in packet):
        raise PacketExposureError("packet JSON object keys must be strings")
    if "public_view" not in packet:
        raise PacketExposureError("packet is missing public_view")

    packet_object = dict(packet)
    components = {component: 0 for component in TRANSMITTED_COMPONENTS}
    for field, value in sorted(packet_object.items()):
        component = _component_for_field(field)
        components[component] += (
            canonical_byte_count(field) + 1 + canonical_byte_count(value)
        )

    # Packet braces and member separators are transport/protocol syntax.
    components[PROTOCOL_RESIDUAL] += 2 + max(0, len(packet_object) - 1)
    total_bytes = canonical_byte_count(packet_object)
    if sum(components.values()) != total_bytes:
        raise AssertionError("transmitted packet components do not reconcile")

    return {
        "view_only": {
            "canonical_public_view_bytes": canonical_byte_count(
                packet_object["public_view"]
            ),
        },
        "total_transmitted_packet": {
            "canonical_packet_bytes": total_bytes,
            "component_bytes": components,
        },
    }


def public_scenario_source_identity(
    source: str, packet: Mapping[str, Any]
) -> dict[str, Any]:
    """Project stable public fields used to match a source scenario."""
    if not isinstance(source, str) or not source:
        raise PacketExposureError("packet source must be a non-empty string")
    scenario_id = packet.get("scenario_id")
    schema_version = packet.get("schema_version")
    task_context = packet.get("task_context")
    if not isinstance(scenario_id, str) or not scenario_id:
        raise PacketExposureError("packet scenario_id must be a non-empty string")
    if not isinstance(schema_version, str) or not schema_version:
        raise PacketExposureError("packet schema_version must be a non-empty string")
    if not isinstance(task_context, Mapping):
        raise PacketExposureError("packet task_context must be a JSON object")
    return {
        "source": source,
        "scenario_id": scenario_id,
        "schema_version": schema_version,
        "task_context": dict(task_context),
    }


def public_scenario_source_identity_sha256(
    source: str, packet: Mapping[str, Any]
) -> str:
    return canonical_sha256(public_scenario_source_identity(source, packet))


def _index_packets(
    packets: Iterable[tuple[str, Mapping[str, Any]]], *, label: str
) -> dict[str, tuple[str, dict[str, Any]]]:
    indexed: dict[str, tuple[str, dict[str, Any]]] = {}
    packet_ids: set[str] = set()
    for source, raw_packet in packets:
        if not isinstance(raw_packet, Mapping):
            raise PacketExposureError(f"{label} packet must be a JSON object")
        packet = dict(raw_packet)
        packet_id = packet.get("packet_id")
        if not isinstance(packet_id, str) or not packet_id:
            raise PacketExposureError(f"{label} packet_id must be a non-empty string")
        if packet_id in packet_ids:
            raise PacketExposureError(f"{label} has duplicate packet_id: {packet_id}")
        packet_ids.add(packet_id)

        identity = public_scenario_source_identity_sha256(source, packet)
        if identity in indexed:
            raise PacketExposureError(
                f"{label} has duplicate public scenario/source identity: {identity}"
            )
        indexed[identity] = (source, packet)
    return indexed


def _changed_invariant_fields(
    query_packet: Mapping[str, Any], metadata_packet: Mapping[str, Any]
) -> list[str]:
    changed: list[str] = []
    fields = (set(query_packet) | set(metadata_packet)) - _PAIR_VARIANT_FIELDS
    for field in sorted(fields):
        if field not in query_packet or field not in metadata_packet:
            changed.append(field)
            continue
        if canonical_json(query_packet[field]) != canonical_json(metadata_packet[field]):
            changed.append(field)
    return changed


def _pair_metric(query_bytes: int, metadata_bytes: int) -> dict[str, Any]:
    return {
        "query_aware_aep_bytes": query_bytes,
        "metadata_only_bytes": metadata_bytes,
        "metadata_only_minus_query_aware_aep_bytes": metadata_bytes - query_bytes,
        "query_aware_aep_to_metadata_only_ratio": (
            query_bytes / metadata_bytes if metadata_bytes else None
        ),
        "query_aware_aep_at_or_below_metadata_only": query_bytes <= metadata_bytes,
        "query_aware_aep_strictly_below_metadata_only": query_bytes < metadata_bytes,
    }


def _summarize_metric(metrics: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(metrics)
    query_total = sum(int(row["query_aware_aep_bytes"]) for row in rows)
    metadata_total = sum(int(row["metadata_only_bytes"]) for row in rows)
    return {
        "pairs": len(rows),
        "query_aware_aep_bytes": query_total,
        "metadata_only_bytes": metadata_total,
        "metadata_only_minus_query_aware_aep_bytes": metadata_total - query_total,
        "query_aware_aep_to_metadata_only_ratio": (
            query_total / metadata_total if metadata_total else None
        ),
        "pairs_at_or_below_metadata_only": sum(
            bool(row["query_aware_aep_at_or_below_metadata_only"]) for row in rows
        ),
        "pairs_strictly_below_metadata_only": sum(
            bool(row["query_aware_aep_strictly_below_metadata_only"])
            for row in rows
        ),
    }


def _summarize_pairs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "pair_count": len(rows),
        "view_only": {
            "canonical_public_view_bytes": _summarize_metric(
                row["view_only"]["canonical_public_view_bytes"] for row in rows
            )
        },
        "total_transmitted_packet": {
            "canonical_packet_bytes": _summarize_metric(
                row["total_transmitted_packet"]["canonical_packet_bytes"]
                for row in rows
            ),
            "component_bytes": {
                component: _summarize_metric(
                    row["total_transmitted_packet"]["component_bytes"][component]
                    for row in rows
                )
                for component in TRANSMITTED_COMPONENTS
            },
        },
    }


def compare_matched_packet_exposure(
    query_aware_packets: Iterable[tuple[str, Mapping[str, Any]]],
    metadata_only_packets: Iterable[tuple[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Pair public packets by scenario/source identity and compare exposure."""
    query_index = _index_packets(query_aware_packets, label=QUERY_AWARE_METHOD)
    metadata_index = _index_packets(metadata_only_packets, label=METADATA_ONLY_METHOD)
    query_identities = set(query_index)
    metadata_identities = set(metadata_index)
    if query_identities != metadata_identities:
        missing_query = sorted(metadata_identities - query_identities)
        missing_metadata = sorted(query_identities - metadata_identities)
        raise PacketExposureError(
            "public scenario/source identity sets do not match: "
            f"missing_query_aware={missing_query}, missing_metadata_only={missing_metadata}"
        )

    pair_rows: list[dict[str, Any]] = []
    for identity in sorted(query_identities):
        source, query_packet = query_index[identity]
        metadata_source, metadata_packet = metadata_index[identity]
        if source != metadata_source:
            raise AssertionError("source is part of the matched identity")
        changed_fields = _changed_invariant_fields(query_packet, metadata_packet)
        if changed_fields:
            raise PacketExposureError(
                "matched non-view public fields differ for identity "
                f"{identity}: {changed_fields}"
            )

        query_account = account_transmitted_packet(query_packet)
        metadata_account = account_transmitted_packet(metadata_packet)
        pair_rows.append(
            {
                "source": source,
                "scenario_id": query_packet["scenario_id"],
                "public_scenario_source_identity_sha256": identity,
                "packet_ids": {
                    QUERY_AWARE_METHOD: query_packet["packet_id"],
                    METADATA_ONLY_METHOD: metadata_packet["packet_id"],
                },
                "disclosure_policies": {
                    QUERY_AWARE_METHOD: query_packet.get("disclosure_policy"),
                    METADATA_ONLY_METHOD: metadata_packet.get("disclosure_policy"),
                },
                "view_only": {
                    "canonical_public_view_bytes": _pair_metric(
                        query_account["view_only"]["canonical_public_view_bytes"],
                        metadata_account["view_only"]["canonical_public_view_bytes"],
                    )
                },
                "total_transmitted_packet": {
                    "canonical_packet_bytes": _pair_metric(
                        query_account["total_transmitted_packet"][
                            "canonical_packet_bytes"
                        ],
                        metadata_account["total_transmitted_packet"][
                            "canonical_packet_bytes"
                        ],
                    ),
                    "component_bytes": {
                        component: _pair_metric(
                            query_account["total_transmitted_packet"][
                                "component_bytes"
                            ][component],
                            metadata_account["total_transmitted_packet"][
                                "component_bytes"
                            ][component],
                        )
                        for component in TRANSMITTED_COMPONENTS
                    },
                },
            }
        )

    pair_rows.sort(
        key=lambda row: (
            str(row["source"]),
            str(row["public_scenario_source_identity_sha256"]),
        )
    )
    source_counts = Counter(str(row["source"]) for row in pair_rows)
    return {
        "pairing_validation": {
            "pairing_key": (
                "SHA-256 of canonical public {source, scenario_id, schema_version, "
                "task_context}"
            ),
            "identity_sets_equal": True,
            "identities_unique_within_each_method": True,
            "matched_non_view_public_fields_equal": True,
            "matched_identity_set_sha256": canonical_sha256(
                sorted(query_identities)
            ),
            "pair_count": len(pair_rows),
            "pair_count_by_source": dict(sorted(source_counts.items())),
        },
        "aggregate": _summarize_pairs(pair_rows),
        "by_source": [
            {
                "source": source,
                **_summarize_pairs(
                    [row for row in pair_rows if row["source"] == source]
                ),
            }
            for source in sorted(source_counts)
        ],
        "per_packet": pair_rows,
    }


def accounting_contract() -> dict[str, Any]:
    """Return the stable, serializable interpretation of the byte metrics."""
    return {
        "accounting_unit": (
            "one public packet object from batch.packets; batch wrappers, prompt framing, "
            "and provider/API envelopes are excluded"
        ),
        "canonicalization": {
            "helper": "audittracebench.scenario_first.aep_bridge_reference.canonical_json",
            "json_options": {
                "ensure_ascii": True,
                "sort_keys": True,
                "separators": [",", ":"],
            },
            "byte_encoding": "UTF-8",
        },
        "view_only": {
            "canonical_public_view_bytes": (
                "canonical bytes of the public_view value only; excludes the top-level "
                "field name and packet framing and matches the AEP disclosure cap"
            )
        },
        "total_transmitted_packet": {
            "canonical_packet_bytes": "canonical bytes of the complete packet object",
            "component_allocation": (
                "each top-level field name, colon, and value is assigned to one component; "
                "packet braces and member separators are assigned to protocol/residual so "
                "component bytes sum exactly to canonical_packet_bytes"
            ),
            "components": {
                PUBLIC_VIEW: ["public_view"],
                AUDIT_CLAIMS_QUERY_PRIOR: sorted(_CLAIM_FIELDS),
                TASK_CONTEXT: sorted(_TASK_CONTEXT_FIELDS),
                PROTOCOL_RESIDUAL: (
                    "all remaining public fields, including instructions, schemas, packet "
                    "identity/policy fields, disclosure notes, and packet JSON framing"
                ),
            },
        },
        "ratio_direction": (
            "QueryAwareAEP bytes divided by matched MetadataOnly bytes; at or below means "
            "ratio <= 1 for that metric"
        ),
    }
