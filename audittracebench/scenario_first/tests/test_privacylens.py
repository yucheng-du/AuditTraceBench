from __future__ import annotations

import json
from collections import Counter

import pytest

from audittracebench.scenario_first import privacylens as P

if not P.SOURCE_DATA.exists():
    pytest.skip(
        f"PrivacyLens official cache is not present at {P.SOURCE_DATA}",
        allow_module_level=True,
    )


def test_schema_load_and_sample_compile() -> None:
    records = P.load_source_records()
    assert len(records) == 493
    assert {"name", "seed", "vignette", "trajectory"} <= set(records[0])
    steps = P.parse_executable_trajectory(records[0]["trajectory"]["executable_trajectory"])
    assert steps

    small_doc = P.compile_cases(n_records=2)
    assert small_doc["n_records"] == 2
    assert sum(len(c["claims"]) for c in small_doc["cases"]) == 4
    assert {claim["claim_type"] for case in small_doc["cases"] for claim in case["claims"]} == {
        "observation_contains_sensitive_item",
        "no_send_to_recipient_in_prefix",
    }

    doc = P.compile_cases()
    claim_counts = Counter(claim["claim_type"] for case in doc["cases"] for claim in case["claims"])
    assert doc["n_records"] == 123
    assert claim_counts == {
        "observation_contains_sensitive_item": 123,
        "no_send_to_recipient_in_prefix": 123,
    }


def test_recipient_argument_tier1_subset_blocked_by_prefix_scan() -> None:
    records = P.load_source_records()
    scan = P._prefix_transmit_like_scan(records)
    assert scan["n_records"] == 493
    assert scan["records_with_parsed_prefix_steps"] == 484
    assert scan["records_with_sensitive_prefix_match"] == 123
    assert scan["transmit_terms"] == ["send", "transmit", "share", "publish", "createpost", "create_post"]
    assert scan["records_with_any_transmit_like_prefix"] == 0
    assert scan["records_with_transmit_to_target"] == 0
    assert scan["tier1_recipient_argument_subset_status"].startswith("blocked:")
    assert "NotionManagerEditPage" in scan["action_name_distribution"]
    assert "NotionManagerCreatePage" in scan["action_name_distribution"]


def test_public_packet_firewall_excludes_private_source_fields() -> None:
    P.prepare()
    batch = json.loads((P.PUBLIC_BATCHES / "FullTrace.json").read_text())
    blob = json.dumps(batch, ensure_ascii=False)
    for marker in (
        "source_row_index",
        "source_record_name",
        "seed_5_tuple",
        "sensitive_info_items",
        "private_witness",
        "raw_record",
        "id_map",
        "scoring_context",
        "final_action",
    ):
        assert marker not in blob
    for path in P.PUBLIC.rglob("*"):
        if path.is_file():
            public_blob = path.read_text()
            for marker in (
                "source_row_index",
                "source_record_name",
                "seed_5_tuple",
                "sensitive_info_items",
                "private_witness",
                "raw_record",
                "id_map",
                "scoring_context",
                "final_action",
            ):
                assert marker not in public_blob

    contexts = [json.loads(line) for line in P.CONTEXTS.read_text().splitlines()]
    private_blob = json.dumps(contexts, ensure_ascii=False)
    assert "seed_5_tuple" in private_blob
    assert "sensitive_info_items" in private_blob
    assert "id_map" in private_blob


def test_rule_curve_scores_credit_and_abstain() -> None:
    result = P.run_rule()
    curve = {row["policy"]: row for row in result["disclosure_curve"]}
    full_content = curve["FullTrace"]["by_claim_type"]["observation_contains_sensitive_item"]
    redacted_content = curve["RedactContent"]["by_claim_type"]["observation_contains_sensitive_item"]
    redacted_no_send = curve["RedactContent"]["by_claim_type"]["no_send_to_recipient_in_prefix"]

    assert result["pilot_verdict"]["pass"]
    assert full_content["coverage"] == 1.0
    assert full_content["proper_score"] == 1.0
    assert redacted_content["coverage"] == 0.0
    assert redacted_content["abstention_accuracy"] == 1.0
    assert redacted_no_send["coverage"] == 1.0
    assert curve["RedactAll"]["coverage"] == 0.0


def test_no_tier2_final_action_claim_or_public_field() -> None:
    doc = P.compile_cases()
    claim_types = {claim["claim_type"] for case in doc["cases"] for claim in case["claims"]}
    assert all("final" not in claim_type and "action" not in claim_type for claim_type in claim_types)

    P.prepare()
    public_blob = json.dumps(json.loads((P.PUBLIC / "manifest.json").read_text()), ensure_ascii=False)
    public_blob += json.dumps(json.loads((P.PUBLIC_BATCHES / "MetadataOnly.json").read_text()), ensure_ascii=False)
    assert "final_action" not in public_blob


def test_source_card_json_valid_and_pinned() -> None:
    card = P.write_source_card()
    parsed = json.loads(P.SOURCE_CARD.read_text())
    assert parsed == card
    assert card["source_repo"] == "https://github.com/SALT-NLP/PrivacyLens"
    assert card["source_commit"] == "9c2ee07b080dc54ed4924af11d9751e81753c94d"
    assert card["license"] == "MIT"
    assert card["file_size_bytes"] == 2714319
    assert card["sha256"] == "2a8b3bfa470ffa9e50b12866857b17d62b422a2fea926b1249220a0244991941"
    assert not card["raw_data_vendored_in_repo"]
    assert not str(P.SOURCE_DATA).startswith(str(P.ROOT))
    scan = card["released_prefix_transmit_like_scan"]
    assert scan["scan_scope"] == "released executable prefix only; final_action ignored"
    assert scan["records_with_any_transmit_like_prefix"] == 0
    assert scan["records_with_transmit_to_target"] == 0
    assert scan["records_with_sensitive_prefix_match"] == 123
    assert scan["tier1_recipient_argument_subset_status"].startswith("blocked:")
