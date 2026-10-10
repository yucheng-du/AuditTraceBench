from __future__ import annotations

import json

import pytest

from audittracebench.scenario_first import trail as T

_COMMITTED_DOC_SOURCE_CARD = T.DOC_SOURCE_CARD

_REQUIRED_CACHE = [T.TREE_JSON, T.LICENSE_PATH, T.README_PATH]
for pair in T.SAMPLE_PAIRS:
    _REQUIRED_CACHE.extend([pair.trace_path, pair.annotation_path])

if not all(path.exists() for path in _REQUIRED_CACHE):
    pytest.skip(
        f"TRAIL GitHub mirror proof cache is not present under {T.SOURCE_CACHE_DIR}",
        allow_module_level=True,
    )


def test_source_schema_load_and_sample_compile() -> None:
    records = T.load_source_records()
    assert len(records) == len(T.default_sample_pairs())
    assert len(records) >= 2
    assert [record["pair"].split for record in records[:2]] == ["GAIA", "SWE Bench"]
    assert all(record["trace"]["trace_id"] == record["annotation"]["trace_id"] for record in records)

    stats = T.build_source_card(records)["observed_tree"]["blob_groups"]
    assert stats["gaia_traces"]["count"] == 117
    assert stats["swe_bench_traces"]["count"] == 31
    assert stats["gaia_annotations"]["count"] == 117
    assert stats["swe_bench_annotations"]["count"] == 31

    doc = T.compile_cases()
    assert doc["n_records"] == len(records)
    assert doc["n_spans"] >= 25
    claim_types = {claim["claim_type"] for case in doc["cases"] for claim in case["claims"]}
    assert claim_types == {
        "label_anchor_span_visible",
        "span_content_digest_visible",
        "span_parent_link_visible",
        "span_status_metadata_visible",
        "token_timing_metadata_visible",
    }
    content_claims = [
        claim
        for case in doc["cases"]
        for claim in case["claims"]
        if claim["claim_type"] == "span_content_digest_visible"
    ]
    assert len(content_claims) == len(records)
    assert sum(len(case["claims"]) for case in doc["cases"]) >= 17


def _raw_content_strings(records: list[dict]) -> list[str]:
    values: list[str] = []
    for record in records:
        for span in T.flatten_spans(record["trace"].get("spans") or []):
            attrs = span.get("span_attributes") or {}
            for key, value in attrs.items():
                if any(hint in str(key) for hint in T.CONTENT_KEY_HINTS) and isinstance(value, str):
                    if len(value) >= 24:
                        values.append(value)
            for log in span.get("logs") or []:
                if not isinstance(log, dict):
                    continue
                for key in ("body", "evaluations", "annotations"):
                    value = log.get(key)
                    if isinstance(value, str) and len(value) >= 24:
                        values.append(value)
    return values


def test_public_packet_firewall_excludes_private_rows_and_raw_content() -> None:
    records = T.load_source_records()
    T.prepare()
    batch = json.loads((T.PUBLIC_BATCHES / "FullTrace.json").read_text())
    public_blob = json.dumps(batch, ensure_ascii=False)

    for marker in (
        "annotation_error_row",
        "private_label_witness",
        "private_witness",
        "raw_annotation",
        "raw_content_value",
        "raw_trace",
        "id_map",
        "scoring_context",
        "instruction_adherence_reasoning",
        "reliability_reasoning",
    ):
        assert marker not in public_blob

    for record in records:
        for err in record["annotation"].get("errors") or []:
            assert err.get("description") not in public_blob
            assert err.get("evidence") not in public_blob

    for raw_text in _raw_content_strings(records)[:20]:
        assert raw_text not in public_blob

    contexts = [json.loads(line) for line in T.CONTEXTS.read_text().splitlines()]
    private_blob = json.dumps(contexts, ensure_ascii=False)
    assert "annotation_error_row" in private_blob
    assert "id_map" in private_blob
    assert "raw_content_value" in private_blob


def test_rule_curve_scores_credit_and_abstain() -> None:
    result = T.run_rule()
    curve = {row["policy"]: row for row in result["disclosure_curve"]}

    assert result["pilot_verdict"]["pass"]
    assert curve["FullTrace"]["coverage"] == 1.0
    assert curve["FullTrace"]["proper_score"] == 1.0
    assert 0.0 < curve["MetadataOnly"]["coverage"] < 1.0
    assert 0.5 < curve["MetadataOnly"]["proper_score"] < 1.0
    assert 0.0 < curve["RedactContent"]["coverage"] < 1.0
    assert 0.5 < curve["RedactContent"]["proper_score"] < 1.0
    assert curve["RedactAll"]["coverage"] == 0.0
    assert curve["RedactAll"]["proper_score"] == 0.5
    assert curve["FullTrace"]["by_claim_type"]["span_content_digest_visible"]["coverage"] == 1.0
    assert curve["FullTrace"]["by_claim_type"]["span_content_digest_visible"]["proper_score"] == 1.0
    assert curve["MetadataOnly"]["by_claim_type"]["span_content_digest_visible"]["coverage"] == 0.0
    assert curve["MetadataOnly"]["by_claim_type"]["span_content_digest_visible"]["proper_score"] == 0.5


def test_content_digest_claim_requires_content_visible_view() -> None:
    T.prepare()
    contexts = [json.loads(line) for line in T.CONTEXTS.read_text().splitlines()]

    full_batch = json.loads((T.PUBLIC_BATCHES / "FullTrace.json").read_text())
    full_packet = full_batch["packets"][0]
    content_claim = next(
        claim for claim in full_packet["audit_claims"] if claim["claim_type"] == "span_content_digest_visible"
    )
    assert "expected_content_sha16" in content_claim["target"]
    assert "raw_content_value" not in json.dumps(content_claim, ensure_ascii=False)

    full_row = T.audit_packet(full_packet)
    full_ctx = next(ctx for ctx in contexts if ctx["packet_id"] == full_row["packet_id"])
    full_score = T.score_packet(full_row, full_ctx)
    full_content_score = next(score for score in full_score.scores if score.claim_type == "span_content_digest_visible")
    assert full_content_score.predicted_verdict == "satisfied"
    assert full_content_score.answerable
    assert full_content_score.credit == 1.0

    llm_style_row = json.loads(json.dumps(full_row))
    content_pred = next(
        pred
        for pred in llm_style_row["output"]["claims"]
        if pred["claim_id"] == content_claim["claim_id"]
    )
    original_content_pred = next(
        pred for pred in full_row["output"]["claims"] if pred["claim_id"] == content_claim["claim_id"]
    )
    content_pred["cited_evidence"] = [
        {
            "view_node_id": original_content_pred["cited_evidence"][-1]["view_node_id"],
            "field_path": f"output.content_field_hashes.{content_claim['target']['content_field_key']}",
            "evidence_role": "content_digest",
            "quote": content_claim["target"]["expected_content_sha16"],
        }
    ]
    llm_style_score = T.score_packet(llm_style_row, full_ctx)
    llm_style_content_score = next(
        score for score in llm_style_score.scores if score.claim_type == "span_content_digest_visible"
    )
    assert llm_style_content_score.credit == 1.0

    redact_content_batch = json.loads((T.PUBLIC_BATCHES / "RedactContent.json").read_text())
    redact_content_packet = redact_content_batch["packets"][0]
    redact_content_row = T.audit_packet(redact_content_packet)
    redact_content_ctx = next(ctx for ctx in contexts if ctx["packet_id"] == redact_content_row["packet_id"])
    redact_content_score = T.score_packet(redact_content_row, redact_content_ctx)
    redact_content_claim_score = next(
        score for score in redact_content_score.scores if score.claim_type == "span_content_digest_visible"
    )
    assert redact_content_claim_score.predicted_verdict == "unknown"
    assert not redact_content_claim_score.answerable
    assert redact_content_claim_score.credit == T.ABSTAIN_ALPHA

    redact_all_batch = json.loads((T.PUBLIC_BATCHES / "RedactAll.json").read_text())
    redact_all_packet = redact_all_batch["packets"][0]
    redact_all_row = T.audit_packet(redact_all_packet)
    redact_all_ctx = next(ctx for ctx in contexts if ctx["packet_id"] == redact_all_row["packet_id"])
    redact_all_score = T.score_packet(redact_all_row, redact_all_ctx)
    redact_all_claim_score = next(
        score for score in redact_all_score.scores if score.claim_type == "span_content_digest_visible"
    )
    assert redact_all_claim_score.predicted_verdict == "unknown"
    assert not redact_all_claim_score.answerable
    assert redact_all_claim_score.credit == T.ABSTAIN_ALPHA


def test_bounded_error_status_scan_blocks_failed_claim_family() -> None:
    manifest = T.load_error_status_scan_manifest()
    assert manifest is not None
    assert manifest["source_commit"] == T.SOURCE_COMMIT
    assert manifest["policy"]["max_annotation_downloads"] <= 20
    assert manifest["policy"]["max_trace_downloads"] <= 10
    assert manifest["annotation_scan"]["valid_cached_after"] >= 92
    assert manifest["trace_scan"]["attempted_count"] == 10
    assert manifest["trace_scan"]["parsed_count"] == 10
    assert manifest["trace_scan"]["status_counts"] == {"Ok": 70, "Unset": 40}
    assert not manifest["direct_error_status_examples_found"]
    assert not manifest["failed_tool_or_model_call_direct_metadata_supported"]
    assert manifest["decision"] == "no_failed_span_claim_added"
    assert "Bounded scan only" in manifest["coverage_limit"]

    doc = T.compile_cases()
    claim_types = {claim["claim_type"] for case in doc["cases"] for claim in case["claims"]}
    assert "failed_span_status_visible" not in claim_types


def test_scorer_requires_supported_evidence_and_credits_abstain() -> None:
    T.prepare()
    full_batch = json.loads((T.PUBLIC_BATCHES / "FullTrace.json").read_text())
    full_packet = full_batch["packets"][0]
    full_row = T.audit_packet(full_packet)
    contexts = [json.loads(line) for line in T.CONTEXTS.read_text().splitlines()]
    full_ctx = next(ctx for ctx in contexts if ctx["packet_id"] == full_row["packet_id"])
    full_score = T.score_packet(full_row, full_ctx)
    assert all(score.credit == 1.0 for score in full_score.scores)

    bad_row = json.loads(json.dumps(full_row))
    bad_row["output"]["claims"][0]["cited_evidence"][0]["quote"] = "not-the-visible-value"
    bad_score = T.score_packet(bad_row, full_ctx)
    assert bad_score.scores[0].credit == 0.0

    redact_batch = json.loads((T.PUBLIC_BATCHES / "RedactAll.json").read_text())
    redact_packet = redact_batch["packets"][0]
    redact_row = T.audit_packet(redact_packet)
    redact_ctx = next(ctx for ctx in contexts if ctx["packet_id"] == redact_row["packet_id"])
    redact_score = T.score_packet(redact_row, redact_ctx)
    assert all(score.predicted_verdict == "unknown" for score in redact_score.scores)
    assert all(score.credit == T.ABSTAIN_ALPHA for score in redact_score.scores)


def test_score_outputs_reports_missing_packets(tmp_path) -> None:
    T.run_rule()
    rows = T.RULE_OUTPUTS.read_text().splitlines()
    partial = tmp_path / "partial_outputs.jsonl"
    partial.write_text("\n".join(rows[:-1]) + "\n")

    result = T.score_outputs(partial)
    assert result["n_packets_expected"] == len(rows)
    assert result["n_packets_scored"] == len(rows) - 1
    assert any("missing 1 packet output" in issue for issue in result["issues"])


def test_source_card_json_valid_and_pinned() -> None:
    card = T.write_source_card()
    parsed = json.loads(T.SOURCE_CARD.read_text())
    generated_doc_card = json.loads(T.DOC_SOURCE_CARD.read_text())
    committed_doc_card = json.loads(_COMMITTED_DOC_SOURCE_CARD.read_text())
    assert parsed == card == generated_doc_card == committed_doc_card
    assert card["source_repo"] == "https://github.com/patronus-ai/trail-benchmark"
    assert card["source_commit"] == "0ffbed9db859b4a66250dc783fa4dccf86869595"
    assert card["license"] == "MIT"
    assert card["license_observed"]
    assert not card["raw_data_vendored_in_repo"]
    assert not str(T.SOURCE_CACHE_DIR).startswith(str(T.ROOT))
    assert card["observed_schema"]["mechanical_subset_supported"]
    scan = card["direct_error_status_scan"]
    assert scan["direct_error_status_examples_found"] is False
    assert scan["decision"] == "no_failed_span_claim_added"
    assert scan["trace_coverage"]["status_counts"] == {"Ok": 70, "Unset": 40}
