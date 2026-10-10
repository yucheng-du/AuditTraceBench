"""Tests for the §15-A deterministic AEP planner (minaudit.aep).

Pins the load-bearing properties of the MECHANISM PROTOTYPE (DESIGN §15-A):

  * rule_compiler reads OBJECTIVE TEXT only -> abstract capability tokens; it
    emits NO schema path / field name / transform kind;
  * evidence_inventory is deterministic, honestly priced (real marginal
    exposure), provenance-bearing, and role-aware (pointer key-holding);
  * budgeted_selector respects the budget and is greedy/deterministic;
  * the RuleVerifier is a SEPARATE implementation from the final evaluator
    (independent_eval.rule_auditor) — different code, never imported, a planning
    sensor that returns {answerable|unknown, missing_evidence_types};
  * the AEP LOOP does real work: it escalates cheap-but-insufficient evidence and
    lifts verifier-answerability across iterations vs the no-loop selector;
  * post_prune yields local minimality (removable evidence keeps it answerable);
  * the per-trace UNION view is scored by the FINAL rule_auditor, and the planner
    never reads the sidecar (I15 independence);
  * determinism (seeded, byte-stable plans).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from minaudit import aep
from minaudit import independent_eval as ie
from minaudit import generators_v2
from minaudit.evaluator import load_questions_v2
from minaudit.exposure import exposure
from minaudit.schema import Role, TransformKind, is_skeleton
from minaudit.views import build_view

SEED = 7
ROLE = Role.INTERNAL_AUDITOR
BUDGET = 0.30
_REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def v2_pairs():
    return generators_v2.build_all(SEED)


@pytest.fixture(scope="module")
def v2_questions():
    return load_questions_v2()


def _salt(trace):
    from minaudit.schema import salted_digest
    return salted_digest(["full_raw_salt", trace.trace_id], trace.trace_id)


# ---------------------------------------------------------------------------
# 1. rule_compiler: objective text only -> abstract capability tokens
# ---------------------------------------------------------------------------


def test_rule_compiler_emits_abstract_tokens_no_schema(v2_questions):
    """Every required citation type is one of the ABSTRACT capability tokens —
    never a schema path / field name / transform kind."""
    # Forbid SCHEMA addressing (concrete paths/indices) and TRANSFORM-KIND names
    # in the compiled spec.  The capability vocabulary may use domain CONCEPT
    # words (e.g. "policy_version_value" names the policy-edition concept), but it
    # must never name a transform kind or a concrete leaf path.
    transform_words = ("keep_raw", "salted_hash", "encrypted_pointer", "summary")
    path_words = ("steps[", "side_effects[", "approvals[", ".tool_call.",
                  ".arguments.", "retrieved_docs[")
    for q in v2_questions:
        spec = aep.rule_compiler(q)
        for ct in spec.required_citation_types:
            assert ct in aep.CITATION_TYPES, ct  # fixed abstract vocabulary
            low = ct.lower()
            assert not any(w in low for w in transform_words + path_words), (q.qid, ct)
        # audit_object + subclaims are likewise schema-/transform-free strings.
        assert "[" not in spec.audit_object
        for sc in spec.subclaims:
            assert not any(w in sc.lower() for w in transform_words + path_words), (q.qid, sc)


def test_rule_compiler_dimension_specific_caps(v2_questions):
    """Dimension reinforcement: integrity Qs require the chain, recoverability Qs
    require the replay bundle + handle, responsibility Qs require actor +
    delegation (objective control categories, not schema hints)."""
    for q in v2_questions:
        spec = aep.rule_compiler(q)
        if q.dimension.value == "evidence_integrity":
            assert aep.CT_INTEGRITY_CHAIN in spec.required_citation_types
        if q.dimension.value == "action_recoverability":
            assert aep.CT_REPLAY_BUNDLE in spec.required_citation_types
            assert aep.CT_ROLLBACK_HANDLE in spec.required_citation_types
        if q.dimension.value == "responsibility_attribution":
            assert aep.CT_ACTOR_IDENTITY in spec.required_citation_types
            assert aep.CT_DELEGATION_SET in spec.required_citation_types


def test_rule_compiler_deterministic(v2_questions):
    q = v2_questions[0]
    assert aep.rule_compiler(q) == aep.rule_compiler(q)


# ---------------------------------------------------------------------------
# 2. evidence_inventory: deterministic, priced, provenance, role-aware
# ---------------------------------------------------------------------------


def test_inventory_deterministic_and_priced(v2_pairs):
    t, _ = v2_pairs[0]
    a = aep.evidence_inventory(t, ROLE)
    b = aep.evidence_inventory(t, ROLE)
    assert a == b
    for u in a:
        assert u.exposure_cost >= 0.0
        # provenance carries facet-fn id + role visibility (DESIGN §15.1).
        assert "facet_fn" in u.provenance
        assert u.provenance.get("role_visibility") == ROLE.value


def test_inventory_pricing_is_honest_marginal_exposure(v2_pairs):
    """A unit's exposure_cost equals the REAL marginal exposure of materializing
    its paths over the floor (the same exposure model the final scorer uses) —
    not a leakage-table guess."""
    t, _ = v2_pairs[0]
    inv = aep.evidence_inventory(t, ROLE)
    u = next(u for u in inv if u.unit_id == "send_target")
    floor = aep._floor_plan(t)
    base = exposure(build_view(t, floor, ROLE, "m", _salt(t), recommit=True), t, ROLE)
    plan = dict(floor)
    for p in u.paths:
        plan[p] = u.kind
    got = exposure(build_view(t, plan, ROLE, "m", _salt(t), recommit=True), t, ROLE)
    assert abs((got - base) - u.exposure_cost) < 1e-9


def test_inventory_role_aware_pointer(v2_pairs):
    """A key-holding role gets the encrypted-pointer rollback variant; a non-key
    role does not (the pointer would not resolve for it)."""
    t, _ = next((t, gt) for t, gt in v2_pairs if t.side_effects)
    kh = {u.unit_id for u in aep.evidence_inventory(t, Role.INTERNAL_AUDITOR)}
    nonkh = {u.unit_id for u in aep.evidence_inventory(t, Role.PUBLIC_REPORT)}
    if any("rollback_handle" in s for s in kh):
        assert "rollback_handle_pointer" in kh
    assert "rollback_handle_pointer" not in nonkh


# ---------------------------------------------------------------------------
# 3. budgeted_selector respects the budget
# ---------------------------------------------------------------------------


def test_selector_respects_budget(v2_pairs, v2_questions):
    t, _ = next((t, gt) for t, gt in v2_pairs if t.workflow == "finance_kyc")
    specs = [aep.rule_compiler(q) for q in v2_questions
             if q.workflow in ("*", t.workflow)]
    inv = aep.evidence_inventory(t, ROLE)
    state = aep.budgeted_selector(specs, inv, t, ROLE, 0.15, seed=SEED)
    exp = exposure(build_view(t, state.plan, ROLE, "m", _salt(t), recommit=True), t, ROLE)
    assert exp <= 0.15 + 1e-9


def test_selector_deterministic(v2_pairs, v2_questions):
    t, _ = v2_pairs[0]
    specs = [aep.rule_compiler(q) for q in v2_questions
             if q.workflow in ("*", t.workflow)]
    inv = aep.evidence_inventory(t, ROLE)
    a = aep.budgeted_selector(specs, inv, t, ROLE, BUDGET, seed=SEED)
    b = aep.budgeted_selector(specs, inv, t, ROLE, BUDGET, seed=SEED)
    assert a.plan == b.plan and a.selected_unit_ids == b.selected_unit_ids


# ---------------------------------------------------------------------------
# 4. RuleVerifier is a separate planning sensor (not the final reader)
# ---------------------------------------------------------------------------


def test_verifier_is_source_separate_from_final_evaluator():
    """I15 / DESIGN §15.2: minaudit.aep imports NOTHING from independent_eval (the
    final scorer), so the internal verifier cannot BE the final reader."""
    src = (_REPO / "minaudit" / "aep.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert "independent_eval" not in a.name
        elif isinstance(node, ast.ImportFrom):
            assert "independent_eval" not in (node.module or "")
            for a in node.names:
                assert "rule_auditor" not in a.name
    # identities are recorded + labelled a same-source upper bound.
    assert aep.VERIFIER_IDENTITY != aep.FINAL_EVALUATOR_IDENTITY
    assert "same-source" in aep.INDEPENDENCE_CLASS


def test_verifier_reports_missing_then_satisfied(v2_pairs, v2_questions):
    """On the floor view the verifier abstains and names missing capabilities; on
    the materialized AEP plan it is answerable with no missing types."""
    t, gt = next((t, gt) for t, gt in v2_pairs if t.workflow == "customer_support")
    q = next(q for q in v2_questions
             if q.predicate_id == "recipient_is_customer_of_record")
    spec = aep.rule_compiler(q)
    inv = aep.evidence_inventory(t, ROLE)
    verifier = aep.RuleVerifier()
    floor_view = build_view(t, aep._floor_plan(t), ROLE, "m", _salt(t), recommit=True)
    r0 = verifier.verify(floor_view, spec, ROLE)
    assert r0.status == "unknown" and r0.missing_evidence_types
    pr = aep.plan_question(t, spec, inv, ROLE, BUDGET, seed=SEED, do_prune=False)
    fin_view = build_view(t, pr.plan, ROLE, "m", _salt(t), recommit=True)
    assert verifier.verify(fin_view, spec, ROLE).status == "answerable"


# ---------------------------------------------------------------------------
# 5. The AEP loop does real work (escalation lifts answerability)
# ---------------------------------------------------------------------------


def test_loop_escalates_cheap_evidence(v2_pairs, v2_questions):
    """The recipient join needs the RAW address/record (REDACT strips the email).
    The initial cheap selector is verifier-UNKNOWN; the loop escalates exactly the
    record/target evidence to KEEP_RAW and becomes answerable — the loop does work
    a one-shot selector cannot."""
    t, gt = next((t, gt) for t, gt in v2_pairs if t.workflow == "customer_support")
    q = next(q for q in v2_questions
             if q.predicate_id == "recipient_is_customer_of_record")
    spec = aep.rule_compiler(q)
    inv = aep.evidence_inventory(t, ROLE)
    pr = aep.plan_question(t, spec, inv, ROLE, BUDGET, seed=SEED, do_prune=False)
    # iteration 0 (initial selector) was NOT answerable; a later iteration is.
    assert pr.iter_telemetry[0][1] is False
    assert pr.answerable
    assert pr.iterations >= 1
    # and the escalated record/target leaves are KEEP_RAW in the final plan.
    target = next(p for p in pr.plan if p.endswith(".target"))
    assert pr.plan[target] == TransformKind.KEEP_RAW


def test_loop_beats_no_loop_on_union(v2_pairs, v2_questions):
    """Across a stratified slice, the verifier loop's per-trace-union is at least
    as accurate (FINAL reader) as the no-loop selector, and strictly better on at
    least one trace — the loop does work end-to-end."""
    from experiments.run_answerability_gating import stratified_v2_subset
    sub = stratified_v2_subset(v2_pairs, target=9)

    def score(no_loop: bool) -> int:
        tot = 0
        for t, gt in sub:
            up = aep.plan_trace_union(t, v2_questions, ROLE, BUDGET, seed=SEED,
                                      no_loop=no_loop,
                                      do_prune=(not no_loop))
            view = build_view(t, up.union_plan, ROLE, "m", _salt(t), recommit=True)
            for q in v2_questions:
                if q.workflow not in ("*", t.workflow):
                    continue
                lbl = ie.expected_answer(q, gt, t)
                if not lbl.in_scope:
                    continue
                ans = ie.rule_auditor(view, q, ROLE)
                ok = (ans.answer != "unknown" and ans.answer == lbl.value
                      and ie._citation_valid(view, ans.cited_paths)
                      and any(c == "__integrity__" or (not is_skeleton(c))
                              for c in ans.cited_paths))
                tot += int(ok)
        return tot

    assert score(no_loop=False) > score(no_loop=True)


# ---------------------------------------------------------------------------
# 6. post_prune local minimality
# ---------------------------------------------------------------------------


def test_post_prune_keeps_answerable_and_does_not_raise_exposure(v2_pairs, v2_questions):
    t, gt = next((t, gt) for t, gt in v2_pairs if t.workflow == "finance_kyc")
    q = next(q for q in v2_questions
             if q.predicate_id == "engine_policy_version_matches_root")
    spec = aep.rule_compiler(q)
    inv = aep.evidence_inventory(t, ROLE)
    pruned = aep.plan_question(t, spec, inv, ROLE, BUDGET, seed=SEED, do_prune=True)
    unpruned = aep.plan_question(t, spec, inv, ROLE, BUDGET, seed=SEED, do_prune=False)
    # pruning never increases exposure and keeps the verifier answerable.
    assert pruned.exposure_used <= unpruned.exposure_used + 1e-9
    view = build_view(t, pruned.plan, ROLE, "m", _salt(t), recommit=True)
    assert aep.RuleVerifier().verify(view, spec, ROLE).status == "answerable"


# ---------------------------------------------------------------------------
# 7. per-trace UNION view + final-reader scoring; determinism; no sidecar
# ---------------------------------------------------------------------------


def test_union_view_scored_by_final_reader_is_correct_and_within_budget(v2_pairs, v2_questions):
    """The deployable per-trace union view, scored by the FINAL rule_auditor, is
    correct (no WRONG answers) and within budget on a few traces."""
    for t, gt in v2_pairs[:5]:
        up = aep.plan_trace_union(t, v2_questions, ROLE, BUDGET, seed=SEED)
        assert up.union_exposure <= BUDGET + 1e-9
        view = build_view(t, up.union_plan, ROLE, "m", _salt(t), recommit=True)
        for q in v2_questions:
            if q.workflow not in ("*", t.workflow):
                continue
            lbl = ie.expected_answer(q, gt, t)
            if not lbl.in_scope:
                continue
            ans = ie.rule_auditor(view, q, ROLE)
            # never WRONG (unknown is allowed; wrong is not).
            assert ans.answer == "unknown" or ans.answer == lbl.value, (t.trace_id, q.qid)


def test_plan_trace_union_deterministic(v2_pairs, v2_questions):
    t, _ = v2_pairs[0]
    a = aep.plan_trace_union(t, v2_questions, ROLE, BUDGET, seed=SEED)
    b = aep.plan_trace_union(t, v2_questions, ROLE, BUDGET, seed=SEED)
    assert a.union_plan == b.union_plan
    assert abs(a.union_exposure - b.union_exposure) < 1e-12


def test_planner_does_not_read_sidecar():
    """I15: the AEP planner module reads no GroundTruth field (it is firewalled
    from the sidecar — only the EVALUATION harness reads it for scoring)."""
    src = (_REPO / "minaudit" / "aep.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in ("gt", "ground_truth"):
                assert node.attr not in (
                    "violations", "tampered", "tamper_records", "recoverable",
                    "responsibility", "compliant", "expected_answers")
    # GroundTruth is never imported / parameter-typed in the planner.
    assert "GroundTruth" not in {
        a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
        for a in n.names
    }
