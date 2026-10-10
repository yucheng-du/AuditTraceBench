from __future__ import annotations

import json
from typing import Any

from audittracebench.scenario_first.packet_accounting import (
    CLAIM_QUERY_PRIOR,
    COMPONENTS,
    EVIDENCE_PUBLIC_VIEW,
    OTHER_TASK_SOURCE_CONTEXT,
    PROTOCOL_SCHEMA_OVERHEAD,
    account_packet,
    account_packets,
)


def _canonical_size(value: Any) -> int:
    return len(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )


def _packet() -> dict[str, Any]:
    return {
        "packet_id": "private-looking-packet-id",
        "schema_version": "v1",
        "audit_claims": [
            {
                "question": "Is the target recipient visible?",
                "target": {"email": "auditor-target@example.com"},
            }
        ],
        "task_context": {"owner": None, "purpose": "review"},
        "public_view": {"nodes": [{"text": "caf\u00e9"}], "edges": []},
        "output_schema": {"verdict": "string"},
    }


def test_component_bytes_reconcile_and_marginal_evidence_is_explicit() -> None:
    packet = _packet()
    report = account_packet(packet)

    assert set(report["components"]) == set(COMPONENTS)
    assert sum(row["bytes"] for row in report["components"].values()) == _canonical_size(packet)
    assert report["whole_packet"]["bytes"] == _canonical_size(packet)
    assert report["total_packet_disclosure"] == report["whole_packet"]

    without_evidence = {key: value for key, value in packet.items() if key != "public_view"}
    expected_marginal = _canonical_size(packet) - _canonical_size(without_evidence)
    assert report["marginal_evidence_disclosure"]["bytes"] == expected_marginal
    assert report["marginal_evidence_disclosure"]["bytes"] < report["whole_packet"]["bytes"]
    assert report["components"][EVIDENCE_PUBLIC_VIEW]["scalar_count"] == 1


def test_counts_scalars_null_leaves_and_defaults_unknown_payload_to_context() -> None:
    packet = _packet()
    packet["new_unreviewed_payload"] = {"count": 3}
    report = account_packet(packet)

    context = report["components"][OTHER_TASK_SOURCE_CONTEXT]
    assert context["scalar_count"] == 2
    assert context["null_count"] == 1
    assert context["leaf_count"] == 3
    assert report["whole_packet"]["leaf_count"] == (
        report["whole_packet"]["scalar_count"] + report["whole_packet"]["null_count"]
    )
    assert report["components"][PROTOCOL_SCHEMA_OVERHEAD]["bytes"] > 0


def test_sensitive_signal_is_conservative_and_never_copies_literals() -> None:
    packet = _packet()
    report = account_packet(packet)
    encoded_report = json.dumps(report, sort_keys=True)

    signal = report["components"][CLAIM_QUERY_PRIOR]["sensitive_literal_signal"]
    assert signal["present"] is True
    assert signal["flagged_value_leaf_count"] > 0
    assert signal["category_match_counts"]["email_pattern"] == 1
    assert signal["raw_values_retained"] is False
    assert "auditor-target@example.com" not in encoded_report
    assert "private-looking-packet-id" not in encoded_report


def test_aggregate_reports_transmitted_totals_without_packet_values() -> None:
    packet = _packet()
    aggregate = account_packets([packet, packet])

    assert aggregate["packet_count"] == 2
    assert aggregate["whole_packet"]["bytes"] == 2 * _canonical_size(packet)
    assert aggregate["packets_with_sensitive_literal_signal"] == 2
    assert sum(row["bytes"] for row in aggregate["components"].values()) == aggregate[
        "whole_packet"
    ]["bytes"]
    assert "private-looking-packet-id" not in json.dumps(aggregate, sort_keys=True)
