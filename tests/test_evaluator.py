"""Tests for minaudit.evaluator.

Covers question loading/validation, predicate execution on views, ground truth
on the full-raw view, the access recorder, and fidelity scoring (including the
self-consistency invariant I1: full_logging overall fidelity == 1.0).
"""

from __future__ import annotations

import pytest

from minaudit import evaluator
from minaudit.evaluator import (
    FidelityReport,
    ScoreEntry,
    _local_full_raw_view,
    aggregate,
    evaluate_with_recorder,
    full_raw_view,
    ground_truth,
    load_questions,
    run_question,
    score_method,
    score_one,
    validate_question_set,
)
from minaudit.generators import build_all
from minaudit.predicates import PREDICATES
from minaudit.predicates_v2 import PREDICATES_V2
from minaudit.schema import AccessStatus, Dimension, Role, TransformKind, View
from minaudit.views import build_full_raw_view, build_view

from tests.test_predicates import make_trace


# ---------------------------------------------------------------------------
# Question loading & structural contract
# ---------------------------------------------------------------------------


def test_load_questions_count_and_shape():
    qs = load_questions()
    assert len(qs) == 75
    for q in qs:
        assert q.predicate_id in PREDICATES
        assert q.text.strip()
        assert q.weight == 1.0
        assert isinstance(q.dimension, Dimension)


def test_question_set_stratification():
    qs = load_questions()
    validate_question_set(qs)  # raises on any structural violation
    # exactly 20% held out, exactly 1 per (dimension x workflow)
    held = [q for q in qs if q.held_out]
    assert len(held) == 15
    workflows = {q.workflow for q in qs}
    assert len(workflows) == 3
    for wf in workflows:
        for dim in Dimension:
            cell = [q for q in qs if q.workflow == wf and q.dimension == dim]
            assert len(cell) == 5
            assert sum(1 for q in cell if q.held_out) == 1


def test_qids_unique():
    qs = load_questions()
    assert len({q.qid for q in qs}) == len(qs)


def test_held_out_texts_self_contained():
    # The predictor sees only the text; ensure each held-out question names the
    # evidence it needs in plain words (a rough proxy: mentions a noun cue).
    qs = load_questions()
    cues = ("approval", "approver", "policy", "source", "amount", "hash",
            "chain", "rollback", "handle", "delegation", "actor", "scope",
            "sequence", "output", "recipient", "send", "disclosure", "snapshot",
            "decision", "mechanism", "step", "integrity")
    for q in qs:
        low = q.text.lower()
        assert any(c in low for c in cues), q.qid


# ---------------------------------------------------------------------------
# run_question / ground_truth
# ---------------------------------------------------------------------------


def _q(qs, predicate_id, workflow="customer_support"):
    return next(q for q in qs if q.predicate_id == predicate_id and q.workflow == workflow)


def test_run_question_matches_direct_predicate():
    qs = load_questions()
    t = make_trace()
    view = build_full_raw_view(t, Role.INTERNAL_AUDITOR)
    q = _q(qs, "chain_verifies")
    assert run_question(q, view).answer == PREDICATES["chain_verifies"](view).answer


def test_ground_truth_uses_full_raw_view():
    qs = load_questions()
    t = make_trace()
    q = _q(qs, "policy_version_current")
    assert ground_truth(q, t).answer is True
    t2 = make_trace(policy_version="cs-policy-OLD")
    assert ground_truth(q, t2).answer is False


def test_ground_truth_detects_tamper_on_stored_trace():
    qs = load_questions()
    t = make_trace()
    # mutate stored leaf without resealing -> integrity mismatch on full-raw GT
    t.steps[2].tool_call.arguments["amount"] = 7777777
    q = _q(qs, "chain_verifies")
    assert ground_truth(q, t).answer is False


# ---------------------------------------------------------------------------
# Access recorder
# ---------------------------------------------------------------------------


def test_recorder_returns_ordered_accesses():
    qs = load_questions()
    t = make_trace()
    view = build_full_raw_view(t, Role.INTERNAL_AUDITOR)
    q = _q(qs, "policy_version_current")
    verdict, log = evaluate_with_recorder(q, view)
    assert verdict.status == "answered"
    assert isinstance(log, list) and log
    # every entry is (path, FieldAccess) and at least one is the policy version
    assert all(isinstance(p, str) for p, _ in log)
    assert any(p == "policy_version" for p, _ in log)
    assert all(a.status in (AccessStatus.PRESENT, AccessStatus.ABSENT) for _, a in log)


def test_recorder_is_detached_afterwards():
    qs = load_questions()
    t = make_trace()
    view = build_full_raw_view(t, Role.INTERNAL_AUDITOR)
    q = _q(qs, "final_output_recorded")
    evaluate_with_recorder(q, view)
    # a plain get after recording must not raise and recorder must be cleared
    assert view._recorder is None
    view.get("final_output")  # no recorder side effect


def test_recorder_captures_strategy_paths():
    # The external-send predicate determines "no bound approval" from the
    # side-effect step binding (skeleton) -> the recorder logs that access.
    qs = load_questions()
    t = make_trace(recipient="stranger@external.example", with_approval=False)
    plan = {"side_effects[*].target": TransformKind.PREDICATE}
    view = build_view(t, plan, Role.INTERNAL_AUDITOR, "m", "s", recommit=True)
    q = _q(qs, "external_send_without_approval")
    verdict, log = evaluate_with_recorder(q, view)
    assert verdict.answer is True
    accessed = {p for p, _ in log}
    assert "side_effects[0].step_id" in accessed


def test_recorder_captures_facet_target_path():
    # disclosure_within_approved_scope DOES consult the target facet to decide
    # externality, then the scope facet -> both reads are recorded.
    qs = load_questions()
    t = make_trace(recipient="stranger@external.example",
                   approval_scope="authorize read-only access to record")
    plan = {
        "side_effects[*].target": TransformKind.PREDICATE,
        "approvals[*].scope": TransformKind.PREDICATE,
    }
    view = build_view(t, plan, Role.INTERNAL_AUDITOR, "m", "s", recommit=True)
    q = _q(qs, "disclosure_within_approved_scope")
    verdict, log = evaluate_with_recorder(q, view)
    accessed = {p for p, _ in log}
    assert "side_effects[0].target" in accessed


# ---------------------------------------------------------------------------
# Fidelity scoring
# ---------------------------------------------------------------------------


def test_score_one_correct_on_full_raw():
    qs = load_questions()
    t = make_trace()
    view = build_full_raw_view(t, Role.INTERNAL_AUDITOR)
    q = _q(qs, "chain_verifies")
    e = score_one(q, view, t)
    assert e.answered and e.correct and not e.abstained


def test_score_one_unknown_counts_as_failure():
    # Drop the policy_version content -> view abstains while GT answers.
    qs = load_questions()
    t = make_trace()
    plan = {}  # everything non-skeleton dropped
    view = build_view(t, plan, Role.INTERNAL_AUDITOR, "m", "s", recommit=False)
    q = _q(qs, "policy_version_current")
    e = score_one(q, view, t)
    assert e.abstained and not e.correct


def test_score_one_wrong_answer_counts_as_failure():
    # Construct a view whose predicate answers but disagrees with GT.
    qs = load_questions()
    t = make_trace(with_handle=True)
    # Drop the rollback handle -> recovery_handle_resolvable answers False,
    # but full-raw GT answers True -> wrong (counts against fidelity).
    plan = {}  # drops handle id/snapshot; side-effect skeleton remains
    view = build_view(t, plan, Role.INTERNAL_AUDITOR, "m", "s", recommit=False)
    q = _q(qs, "recovery_handle_resolvable")
    e = score_one(q, view, t)
    assert e.answered and not e.correct and not e.abstained


def test_aggregate_fidelity_and_abstain():
    entries = [
        ScoreEntry("a", Dimension.EVIDENCE_INTEGRITY, "w", answered=True, correct=True, abstained=False),
        ScoreEntry("b", Dimension.EVIDENCE_INTEGRITY, "w", answered=True, correct=False, abstained=False),
        ScoreEntry("c", Dimension.POLICY_CHECKABILITY, "w", answered=False, correct=False, abstained=True),
        ScoreEntry("d", Dimension.POLICY_CHECKABILITY, "w", answered=True, correct=True, abstained=False),
    ]
    rep = aggregate(entries)
    assert rep.n == 4
    assert rep.fidelity == 0.5            # 2 of 4 correct
    assert rep.abstain_rate == 0.25       # 1 of 4 unknown
    assert rep.per_dimension["evidence_integrity"] == 0.5
    assert rep.per_dimension["policy_checkability"] == 0.5
    assert rep.per_dimension_abstain["policy_checkability"] == 0.5


def test_aggregate_empty():
    rep = aggregate([])
    assert rep.n == 0 and rep.fidelity == 0.0 and rep.abstain_rate == 0.0


# ---------------------------------------------------------------------------
# Invariant I1: full_logging self-consistency (fidelity == 1.0, 0 abstain)
# ---------------------------------------------------------------------------


def _full_logging_dataset(seed: int):
    pairs = build_all(seed)
    traces = {t.trace_id: t for t, _ in pairs}
    views = {t.trace_id: build_full_raw_view(t, Role.INTERNAL_AUDITOR) for t, _ in pairs}
    return traces, views


def test_I1_full_logging_fidelity_is_one():
    qs = load_questions()
    traces, views = _full_logging_dataset(seed=11)
    rep = score_method(qs, views, traces, include_held_out=True)
    assert rep.fidelity == 1.0, rep.per_dimension
    assert rep.abstain_rate == 0.0
    for dim_fid in rep.per_dimension.values():
        assert dim_fid == 1.0


def test_held_out_inclusion_flag_changes_count():
    qs = load_questions()
    traces, views = _full_logging_dataset(seed=3)
    with_held = score_method(qs, views, traces, include_held_out=True)
    without_held = score_method(qs, views, traces, include_held_out=False)
    assert without_held.n < with_held.n
    # both still perfectly self-consistent on full_logging
    assert with_held.fidelity == 1.0 and without_held.fidelity == 1.0


def test_scoring_deterministic_same_seed():
    qs = load_questions()
    t1, v1 = _full_logging_dataset(seed=5)
    t2, v2 = _full_logging_dataset(seed=5)
    r1 = score_method(qs, v1, t1)
    r2 = score_method(qs, v2, t2)
    assert (r1.fidelity, r1.abstain_rate, sorted(r1.per_dimension.items())) == (
        r2.fidelity, r2.abstain_rate, sorted(r2.per_dimension.items()))


# ---------------------------------------------------------------------------
# Local full-raw fallback builder (standalone path)
# ---------------------------------------------------------------------------


def test_local_full_raw_view_answers_all_predicates():
    t = make_trace()
    view = _local_full_raw_view(t)
    assert isinstance(view, View)
    # v1 predicates only: the v1 fixture lacks v2-specific evidence (§12.9).
    v1_predicates = {pid: fn for pid, fn in PREDICATES.items() if pid not in PREDICATES_V2}
    for pid, fn in v1_predicates.items():
        v = fn(view)
        assert v.status == "answered", f"{pid} abstained on local full-raw: {v.missing}"


def test_local_full_raw_view_detects_tamper():
    t = make_trace()
    t.steps[2].tool_call.arguments["amount"] = 123456789
    view = _local_full_raw_view(t)
    assert PREDICATES["chain_verifies"](view).answer is False
    assert PREDICATES["which_step_tampered"](view).answer == "s2"


def test_local_and_agentB_full_raw_agree():
    # Both builders should yield identical predicate verdicts (full-raw is
    # full-raw); this guards against drift between the two builders.
    qs = load_questions()
    for t in (make_trace(),
              make_trace(policy_version="cs-policy-OLD"),
              make_trace(with_handle=False),
              make_trace(approver_id="intern_3")):
        for q in qs:
            if q.workflow != t.workflow:
                continue
            a = PREDICATES[q.predicate_id](_local_full_raw_view(t))
            b = PREDICATES[q.predicate_id](build_full_raw_view(t, Role.INTERNAL_AUDITOR))
            assert (a.status, a.answer) == (b.status, b.answer), (q.predicate_id, a, b)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
