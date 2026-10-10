from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from audittracebench.scenario_first.aep_bridge_reference import canonical_json
from audittracebench.scenario_first.aep_packet_exposure import (
    AUDIT_CLAIMS_QUERY_PRIOR,
    METADATA_ONLY_METHOD,
    PROTOCOL_RESIDUAL,
    PUBLIC_VIEW,
    QUERY_AWARE_METHOD,
    TASK_CONTEXT,
    TRANSMITTED_COMPONENTS,
    PacketExposureError,
    account_transmitted_packet,
    canonical_byte_count,
    compare_matched_packet_exposure,
)
from experiments import analyze_scenario_first_aep_packet_exposure as experiment


ROOT = Path(__file__).resolve().parents[1]
COMMITTED_ARTIFACT = (
    ROOT
    / "artifacts/scenario_first/aep_bridge_scaled/seed_20260712_n30_metadata_cap"
    / "packet_exposure_accounting.json"
)


def _packet(
    *,
    packet_id: str,
    policy: str,
    task_id: str,
    public_view: dict[str, Any],
) -> dict[str, Any]:
    return {
        "packet_id": packet_id,
        "disclosure_policy": policy,
        "scenario_id": "test_scenario",
        "schema_version": "test_packet_v1",
        "task_context": {"task_id": task_id, "purpose": "matched test"},
        "audit_claims": [
            {
                "claim_id": f"claim_{task_id}",
                "question": "Is the named public field visible?",
            }
        ],
        "instructions": "Use only this packet.",
        "output_schema": {"verdict": "satisfied|violated|unknown"},
        "residual_public_note": "counted with protocol fields",
        "public_view": public_view,
    }


def _matched_pair(task_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata = _packet(
        packet_id=f"metadata_{task_id}",
        policy="MetadataOnly",
        task_id=task_id,
        public_view={
            "nodes": [{"node_id": "n1", "kind": "result", "text": "caf\u00e9 visible"}],
            "edges": [],
        },
    )
    query = copy.deepcopy(metadata)
    query["packet_id"] = f"qa_{task_id}"
    query["disclosure_policy"] = "QueryAware<MetadataOnly>"
    query["public_view"] = {"nodes": [], "edges": []}
    return query, metadata


def test_packet_components_reconcile_and_view_only_uses_bridge_canonical_json() -> None:
    query, _ = _matched_pair("one")
    account = account_transmitted_packet(query)
    total = account["total_transmitted_packet"]

    assert canonical_byte_count(query) == len(canonical_json(query).encode("utf-8"))
    assert account["view_only"]["canonical_public_view_bytes"] == canonical_byte_count(
        query["public_view"]
    )
    assert set(total["component_bytes"]) == set(TRANSMITTED_COMPONENTS)
    assert sum(total["component_bytes"].values()) == total["canonical_packet_bytes"]
    assert total["canonical_packet_bytes"] == canonical_byte_count(query)
    assert total["component_bytes"][PUBLIC_VIEW] > account["view_only"][
        "canonical_public_view_bytes"
    ]
    assert total["component_bytes"][AUDIT_CLAIMS_QUERY_PRIOR] > 0
    assert total["component_bytes"][TASK_CONTEXT] > 0
    assert total["component_bytes"][PROTOCOL_RESIDUAL] > 0


def test_pairing_is_order_independent_and_reports_all_requested_levels() -> None:
    query_a, metadata_a = _matched_pair("a")
    query_b, metadata_b = _matched_pair("b")
    report = compare_matched_packet_exposure(
        [("source", query_a), ("source", query_b)],
        [("source", metadata_b), ("source", metadata_a)],
    )

    assert report["pairing_validation"]["identity_sets_equal"] is True
    assert report["pairing_validation"]["pair_count"] == 2
    assert report["pairing_validation"]["pair_count_by_source"] == {"source": 2}
    assert report["aggregate"]["pair_count"] == 2
    assert report["by_source"][0]["pair_count"] == 2
    assert len(report["per_packet"]) == 2
    assert {
        row["packet_ids"][METADATA_ONLY_METHOD] for row in report["per_packet"]
    } == {"metadata_a", "metadata_b"}

    aggregate_view = report["aggregate"]["view_only"][
        "canonical_public_view_bytes"
    ]
    aggregate_total = report["aggregate"]["total_transmitted_packet"][
        "canonical_packet_bytes"
    ]
    assert aggregate_view["pairs_at_or_below_metadata_only"] == 2
    assert aggregate_total["pairs_at_or_below_metadata_only"] == 2
    for row in report["per_packet"]:
        total_metric = row["total_transmitted_packet"]["canonical_packet_bytes"]
        components = row["total_transmitted_packet"]["component_bytes"]
        for method_key in ("query_aware_aep_bytes", "metadata_only_bytes"):
            assert sum(component[method_key] for component in components.values()) == (
                total_metric[method_key]
            )
        assert row["view_only"]["canonical_public_view_bytes"][
            "query_aware_aep_at_or_below_metadata_only"
        ] is True


def test_duplicate_and_unmatched_public_identities_fail_closed() -> None:
    query, metadata = _matched_pair("same")
    duplicate = copy.deepcopy(query)
    duplicate["packet_id"] = "another_query_packet"
    with pytest.raises(PacketExposureError, match="duplicate public scenario/source identity"):
        compare_matched_packet_exposure(
            [("source", query), ("source", duplicate)], [("source", metadata)]
        )

    unmatched = copy.deepcopy(metadata)
    unmatched["task_context"]["task_id"] = "different"
    with pytest.raises(PacketExposureError, match="identity sets do not match"):
        compare_matched_packet_exposure(
            [("source", query)], [("source", unmatched)]
        )


def test_matched_non_view_public_field_drift_fails_closed() -> None:
    query, metadata = _matched_pair("same")
    metadata["instructions"] = "Different instructions are not a matched packet."

    with pytest.raises(PacketExposureError, match="instructions"):
        compare_matched_packet_exposure(
            [("source", query)], [("source", metadata)]
        )


def test_committed_n30_artifact_is_exactly_reproducible_and_labels_total() -> None:
    report = experiment.build_report()
    assert COMMITTED_ARTIFACT.read_text() == experiment.json_text(report)
    assert json.loads(COMMITTED_ARTIFACT.read_text()) == report

    assert report["pairing_validation"]["pair_count"] == 30
    assert report["pairing_validation"]["pair_count_by_source"] == {
        "privacylens": 9,
        "tau_airline": 12,
        "trail": 9,
    }
    aggregate = report["aggregate"]
    view = aggregate["view_only"]["canonical_public_view_bytes"]
    total = aggregate["total_transmitted_packet"]["canonical_packet_bytes"]
    components = aggregate["total_transmitted_packet"]["component_bytes"]

    assert (view["query_aware_aep_bytes"], view["metadata_only_bytes"]) == (
        72_611,
        178_709,
    )
    assert view["query_aware_aep_to_metadata_only_ratio"] == pytest.approx(
        0.4063085798700681
    )
    assert view["pairs_at_or_below_metadata_only"] == 30
    assert (total["query_aware_aep_bytes"], total["metadata_only_bytes"]) == (
        183_838,
        289_607,
    )
    assert total["query_aware_aep_to_metadata_only_ratio"] == pytest.approx(
        0.6347843802118043
    )
    assert total["pairs_at_or_below_metadata_only"] == 30
    assert components[AUDIT_CLAIMS_QUERY_PRIOR][
        "query_aware_aep_to_metadata_only_ratio"
    ] == 1.0
    assert components[TASK_CONTEXT]["query_aware_aep_to_metadata_only_ratio"] == 1.0
    assert components[PROTOCOL_RESIDUAL]["pairs_at_or_below_metadata_only"] == 0
    assert all(
        row["total_transmitted_packet"]["canonical_packet_bytes"][
            "query_aware_aep_at_or_below_metadata_only"
        ]
        for row in report["per_packet"]
    )

    by_source = {row["source"]: row for row in report["by_source"]}
    assert by_source["privacylens"]["total_transmitted_packet"][
        "canonical_packet_bytes"
    ]["query_aware_aep_to_metadata_only_ratio"] == pytest.approx(0.7870035087719298)
    assert by_source["tau_airline"]["total_transmitted_packet"][
        "canonical_packet_bytes"
    ]["query_aware_aep_to_metadata_only_ratio"] == pytest.approx(0.521311615945135)
    assert by_source["trail"]["total_transmitted_packet"][
        "canonical_packet_bytes"
    ]["query_aware_aep_to_metadata_only_ratio"] == pytest.approx(0.6916814726356566)
    assert all(
        row["total_transmitted_packet"]["canonical_packet_bytes"][
            "pairs_at_or_below_metadata_only"
        ]
        == row["pair_count"]
        for row in report["by_source"]
    )

    assert QUERY_AWARE_METHOD == report["comparison"]["target_method"]
    assert METADATA_ONLY_METHOD == report["comparison"]["reference_method"]
