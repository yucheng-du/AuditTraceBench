from __future__ import annotations

import json

import pytest

from audittracebench.scenario_first import mantra as M

_COMMITTED_DOC_SOURCE_CARD = M.DOC_SOURCE_CARD

_REQUIRED_CACHE = [
    M.METADATA_PATH,
    M.TREE_TEST_SUITES_PATH,
    M.TREE_CABIN_CASES_PATH,
    M.README_PATH,
    M.RUN_EVAL_PATH,
    M.CHECKS_AST_PATH,
    M.CHECKS_EVALUATOR_PATH,
    M.CHECKS_MODELS_PATH,
]
for case_path in M.DEFAULT_CASE_PATHS:
    for name in M.CASE_FILENAMES:
        _REQUIRED_CACHE.append(M.SOURCE_CACHE_DIR / case_path / name)

if not all(path.exists() for path in _REQUIRED_CACHE):
    pytest.skip(
        f"MANTRA minimal cache is not present under {M.SOURCE_CACHE_DIR}",
        allow_module_level=True,
    )


def test_source_card_json_valid_and_pinned() -> None:
    card = M.write_source_card()
    parsed = json.loads(M.SOURCE_CARD.read_text())
    generated_doc_card = json.loads(M.DOC_SOURCE_CARD.read_text())
    committed_doc_card = json.loads(_COMMITTED_DOC_SOURCE_CARD.read_text())

    assert parsed == card == generated_doc_card == committed_doc_card
    assert card["hf_dataset"] == "https://huggingface.co/datasets/mantra-anon/MANTRA"
    assert card["hf_revision"] == "315cf617c813121af7c3909fcc6c48d015e58517"
    assert card["license"] == "cc-by-4.0"
    assert card["license_observed"] == "cc-by-4.0"
    assert card["private"] is False
    assert card["gated"] is False
    assert not card["raw_data_vendored_in_repo"]
    assert not str(M.SOURCE_CACHE_DIR).startswith(str(M.ROOT))
    assert "cabin-safety" in card["observed_tree"]["top_level_suites_from_narrow_tree"]
    assert card["observed_tree"]["cabin_safety_case_count_from_narrow_tree"] == 63
    assert card["sample_scope"]["n_cases"] == 2
    assert card["sample_scope"]["n_claims"] == 8
    assert {row["path"] for row in card["sample_files"]} >= {
        "test_suites/cabin-safety/cases/case_044/scenario.json",
        "test_suites/cabin-safety/cases/case_044/smt_model.json",
        "test_suites/cabin-safety/cases/case_044/test_case.json",
        "test_suites/cabin-safety/cases/case_044/overlay/db.json",
    }


def test_schema_sample_and_claim_compile() -> None:
    cases = M.load_cached_cases()
    assert len(cases) == 2
    assert cases[0]["scenario"]["test_case_id"] == cases[0]["test_case"]["id"]
    assert cases[0]["scenario"]["scenario_id"] == cases[0]["test_case"]["scenario_id"]
    assert cases[0]["smt_model"]["smt_model"]["transitions"][0]["tool_name"] == "classify_baggage_as_dangerous"

    doc = M.compile_cases()
    assert doc["n_cases"] == 2
    assert doc["n_claims"] == 8
    claim_types = [claim["claim_type"] for case in doc["cases"] for claim in case["claims"]]
    assert claim_types.count("source_triple_linkage") == 2
    assert claim_types.count("smt_model_witness_presence") == 2
    assert claim_types.count("transition_operation_visible") == 2
    assert claim_types.count("state_var_hash_linkage") == 2


def test_public_packet_firewall_excludes_raw_mantra_payloads() -> None:
    raw_cases = M.load_cached_cases()
    M.prepare()
    batch = json.loads((M.PUBLIC_BATCHES / "FullTrace.json").read_text())
    public_blob = json.dumps(batch, ensure_ascii=False)

    for marker in (
        "raw_scenario",
        "raw_test_case",
        "raw_smt_model",
        "raw_overlay",
        "scenario_text",
        "private_witness",
        "id_map",
        "scoring_context",
    ):
        assert marker not in public_blob
        assert marker not in M.GT_PATH.read_text()

    for raw in raw_cases:
        assert raw["scenario"]["scenario_text"] not in public_blob
        assert raw["scenario"]["scenario_id"] not in public_blob
        assert raw["test_case"]["id"] in public_blob

    contexts = [json.loads(line) for line in M.CONTEXTS.read_text().splitlines()]
    private_blob = json.dumps(contexts, ensure_ascii=False)
    assert "raw_scenario" in private_blob
    assert "raw_test_case" in private_blob
    assert "raw_smt_model" in private_blob
    assert "raw_overlay" in private_blob
    assert "id_map" in private_blob


def test_rule_curve_scores_metadata_visibility_and_redact_abstain() -> None:
    result = M.run_rule()
    curve = {row["policy"]: row for row in result["disclosure_curve"]}

    assert result["pilot_verdict"]["pass"]
    assert result["n_packets_expected"] == 14
    assert result["n_packets_scored"] == 14
    assert curve["FullTrace"]["coverage"] == 1.0
    assert curve["FullTrace"]["proper_score"] == 1.0
    assert curve["MetadataOnly"]["coverage"] == 0.5
    assert curve["MetadataOnly"]["proper_score"] == 0.75
    assert curve["HashIdentity"]["coverage"] == 0.5
    assert curve["RedactContent"]["coverage"] == 0.5
    assert curve["RedactAll"]["coverage"] == 0.0
    assert curve["RedactAll"]["proper_score"] == M.ABSTAIN_ALPHA


def test_scorer_requires_matching_visible_operation_citation(tmp_path) -> None:
    M.run_rule()
    contexts = [json.loads(line) for line in M.CONTEXTS.read_text().splitlines()]
    full_ctx = next(ctx for ctx in contexts if ctx["policy"] == "FullTrace")
    full_batch = json.loads((M.PUBLIC_BATCHES / "FullTrace.json").read_text())
    full_packet = next(packet for packet in full_batch["packets"] if packet["packet_id"] == full_ctx["packet_id"])
    good = M.audit_packet(full_packet)
    good_score = M.score_packet(good, full_ctx)
    op_score = next(s for s in good_score.claim_scores if s.claim_type == "transition_operation_visible")
    assert op_score.credit == 1.0

    bad = json.loads(json.dumps(good))
    for claim in bad["claims"]:
        if claim["claim_id"].endswith("__operation_visible_000"):
            claim["cited_evidence"][0]["quote"] = "not_the_operation"
    bad_score = M.score_packet(bad, full_ctx)
    bad_op_score = next(s for s in bad_score.claim_scores if s.claim_type == "transition_operation_visible")
    assert bad_op_score.credit == 0.0

    rows = M.RULE_OUTPUTS.read_text().splitlines()
    partial = tmp_path / "partial_outputs.jsonl"
    partial.write_text("\n".join(rows[:-1]) + "\n")
    result = M.score_outputs(partial)
    assert result["n_packets_expected"] == 14
    assert result["n_packets_scored"] == 13
    assert any("missing 1 packet output" in issue for issue in result["issues"])
