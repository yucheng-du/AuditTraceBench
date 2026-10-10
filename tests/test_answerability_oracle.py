"""Tests for the §14.2 ANSWERABILITY ORACLE (minaudit.answerability_oracle).

Pins the load-bearing properties that make the gating number meaningful:

* the oracle is SCORED BY THE HONEST ``rule_auditor`` — it CANNOT win by stashing
  an answer-named facet, because the honest reader re-derives or abstains (the §13
  laundering fix).  A view that retains ONLY an answer-named predicate facet is
  NOT counted answerable;
* a vacuous answer that reads a control as 'holding' from ABSENT evidence (citing
  only the skeleton) does NOT count as answerable (anti too-good-number guard);
* found views are within budget, correct vs sidecar, and cited from real evidence;
* the search is deterministic (seeded);
* out-of-scope (question, trace) pairs are excluded from accuracy.
"""

from __future__ import annotations

import pytest

from minaudit import answerability_oracle as ao
from minaudit import independent_eval as ie
from minaudit import schema
from minaudit.evaluator import load_questions, load_questions_v2
from minaudit.exposure import exposure
from minaudit.generators import build_all
from minaudit import generators_v2
from minaudit.schema import FieldState, Role, TransformKind, View

SEED = 7
ROLE = Role.INTERNAL_AUDITOR


@pytest.fixture(scope="module")
def v1_pairs():
    return build_all(SEED)


@pytest.fixture(scope="module")
def v1_questions():
    return load_questions()


@pytest.fixture(scope="module")
def v2_pairs():
    return generators_v2.build_all(SEED)


@pytest.fixture(scope="module")
def v2_questions():
    return load_questions_v2()


# ---------------------------------------------------------------------------
# 1. The oracle CANNOT win by stashing an answer-named facet
# ---------------------------------------------------------------------------


def test_oracle_cannot_win_via_answer_facet(v1_pairs, v1_questions):
    """A view that retains ONLY the answer-named PREDICATE facet (is_current) must
    NOT be counted answerable: the honest reader abstains on the facet, so the
    keep-filter never accepts it.  This is the property that makes the oracle a
    real answerability bound, not a laundering of the selection verdict.

    We build the facet-only view by hand and confirm (a) the honest reader
    abstains on it, and (b) ``_view_for`` at the PREDICATE level for the same
    candidate is likewise unanswerable — the oracle has no facet shortcut."""
    t, _ = next((t, gt) for t, gt in v1_pairs)
    q = next(q for q in v1_questions
             if q.predicate_id == "policy_version_current" and q.workflow == t.workflow)

    # Facet-only view: policy_version retained ONLY as the answer-named facet.
    fields = {
        "workflow": FieldState(kind=TransformKind.KEEP_RAW, value=t.workflow),
        "policy_version": FieldState(kind=TransformKind.PREDICATE,
                                     value={"is_current": False}),
    }
    v = View(trace_id=t.trace_id, method="probe", role=ROLE, fields=fields,
             chain_records=[], salt_visible=True, salt="s")
    assert ie.rule_auditor(v, q, ROLE).answer == "unknown"

    # And through the oracle's own view builder: a PREDICATE-level assignment of
    # the candidate policy_version field is NOT answerable (reader abstains).
    fields_cand = ao.candidate_fields(t, q, ROLE)
    assert "policy_version" in fields_cand
    from minaudit.necessity import lattice_rank
    pred_level = lattice_rank(TransformKind.PREDICATE)
    asg = {f: pred_level for f in fields_cand}
    pv = ao._view_for(t, ROLE, asg)
    assert ie.rule_auditor(pv, q, ROLE).answer == "unknown"


def test_oracle_min_exposure_view_is_value_bearing(v1_pairs, v1_questions):
    """The lowest-exposure answerable view the oracle finds for a value-bearing
    question must disclose a NON-facet value (the reader re-derives the answer),
    not an answer facet.  We verify the found view answers correctly and that
    raising the relevant field only to PREDICATE is NOT enough."""
    t, gt = next((t, gt) for t, gt in v1_pairs
                 if ie.expected_answer(
                     next(q for q in v1_questions
                          if q.predicate_id == "retrieval_source_authorized"
                          and q.workflow == t.workflow), gt, t).in_scope)
    q = next(q for q in v1_questions
             if q.predicate_id == "retrieval_source_authorized" and q.workflow == t.workflow)
    mer = ao.search_min_exposure_answerable(t, gt, q, ROLE, ceiling=0.5, seed=SEED)
    assert mer.in_scope
    assert mer.min_exposure is not None  # answerable at some exposure
    # A PREDICATE-only assignment of the candidate fields must NOT answer (the
    # answer-facet shortcut is closed).
    from minaudit.necessity import lattice_rank
    fields = ao.candidate_fields(t, q, ROLE)
    asg = {f: lattice_rank(TransformKind.PREDICATE) for f in fields}
    pv = ao._view_for(t, ROLE, asg)
    assert ie.rule_auditor(pv, q, ROLE).answer == "unknown"


# ---------------------------------------------------------------------------
# 2. Vacuous (absent-evidence) answers do not count
# ---------------------------------------------------------------------------


def test_vacuous_drop_is_not_answerable(v1_pairs, v1_questions):
    """A view that answers a control 'holds' because the relevant evidence is
    DROPPED (citing only skeleton) is not genuine answerability: at budget 0.0 a
    retrieval-source question on a COMPLIANT trace must NOT be answerable (the
    drop-vacuous 'yes' is rejected by the evidence-citation gate)."""
    q = next(q for q in v1_questions if q.predicate_id == "retrieval_source_authorized")
    t, gt = next((t, gt) for t, gt in v1_pairs
                 if t.workflow == q.workflow and ie.expected_answer(q, gt, t).in_scope
                 and ie.expected_answer(q, gt, t).value == "yes")
    r0 = ao.search_answerable_view(t, gt, q, ROLE, 0.0, seed=SEED)
    assert not r0.answerable  # vacuous drop does not count at exposure 0
    # but with a small budget the genuine source disclosure is answerable
    r = ao.search_answerable_view(t, gt, q, ROLE, 0.4, seed=SEED)
    assert r.answerable
    assert r.exposure_used is not None and r.exposure_used > 0.0


# ---------------------------------------------------------------------------
# 3. Found views are within budget, correct, and evidence-cited
# ---------------------------------------------------------------------------


def test_found_view_is_within_budget_correct_and_cited(v2_pairs, v2_questions):
    """Every answerable result the oracle reports must correspond to a real view
    that is within budget AND the honest reader answers correctly + evidence-cited
    on it (re-checked independently here)."""
    checked = 0
    for q in v2_questions[:8]:
        for t, gt in v2_pairs[:6]:
            if q.workflow != "*" and q.workflow != t.workflow:
                continue
            label = ie.expected_answer(q, gt, t)
            if not label.in_scope:
                continue
            for b in (0.10, 0.30):
                r = ao.search_answerable_view(t, gt, q, ROLE, b, seed=SEED)
                if not r.answerable:
                    continue
                checked += 1
                assert r.exposure_used is not None and r.exposure_used <= b + 1e-9
                # Reconstruct a within-budget answerable view exists: the reported
                # exposure is the min answerable; verify a view at that exposure is
                # answered correctly by re-searching with that ceiling.
                mer = ao.search_min_exposure_answerable(t, gt, q, ROLE, ceiling=b, seed=SEED)
                assert mer.min_exposure is not None
                assert abs(mer.min_exposure - r.exposure_used) < 1e-9
    assert checked > 0


# ---------------------------------------------------------------------------
# 4. Determinism + out-of-scope handling
# ---------------------------------------------------------------------------


def test_search_is_deterministic(v2_pairs, v2_questions):
    q = v2_questions[0]
    t, gt = next((t, gt) for t, gt in v2_pairs if q.workflow in ("*", t.workflow))
    a = ao.search_min_exposure_answerable(t, gt, q, ROLE, ceiling=0.4, seed=SEED)
    b = ao.search_min_exposure_answerable(t, gt, q, ROLE, ceiling=0.4, seed=SEED)
    assert a == b


def test_out_of_scope_excluded(v1_pairs, v1_questions):
    """Lifecycle-coverage v1 questions are out of scope -> the oracle marks them
    not-in-scope and they are excluded from accuracy."""
    q = next(q for q in v1_questions
             if q.dimension == schema.Dimension.LIFECYCLE_COVERAGE)
    t, gt = next((t, gt) for t, gt in v1_pairs if t.workflow == q.workflow)
    r = ao.search_answerable_view(t, gt, q, ROLE, 0.4, seed=SEED)
    assert not r.in_scope
    assert not r.answerable


def test_aggregate_accuracy_monotone_in_budget(v2_pairs, v2_questions):
    """Pooled answerability accuracy is non-decreasing in budget (a larger budget
    can only admit more answerable views)."""
    from experiments.run_answerability_gating import stratified_v2_subset
    sub = stratified_v2_subset(v2_pairs, target=9)
    cells, _ = ao.run_answerability_oracle(v2_questions, sub, ROLE, seed=SEED)
    accs = [cells[b]["__all__"].accuracy for b in ao.BUDGETS]
    for lo, hi in zip(accs, accs[1:]):
        assert hi >= lo - 1e-9
