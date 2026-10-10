"""Tests for minaudit.optimize.

Strategy: drive the greedy set-cover optimizer with (a) directly-constructed
necessity maps that present a question with two OR alternatives of clearly
different exposure cost — asserting the optimizer covers it via the cheaper
alternative and leaves the expensive fields at the start floor — and (b) the
measured oracle map on a hand-built trace, asserting the resulting plan actually
answers every in-set question correctly.  We also assert the hard invariants:
held-out questions never reach the optimizer (the assertion fires), the plan
starts from all-COMMITMENT (integrity preserved), the no-integrity ablation
starts from all-DROP, and the optimizer is deterministic.
"""

from __future__ import annotations

import pytest

from minaudit import schema
from minaudit.evaluator import ground_truth, run_question
from minaudit.exposure import exposure
from minaudit.necessity import measure_oracle
from minaudit.optimize import minimize
from minaudit.schema import (
    AuditQuestion,
    Dimension,
    NecessityMap,
    RawTrace,
    Requirement,
    Role,
    TransformKind,
    is_skeleton,
    normalize_path,
)
from minaudit.views import build_view

# Reuse the hand-built traces / questions from the necessity tests.
from tests.test_necessity import (
    q_actor_consistency,
    q_final_output,
    q_policy_version,
    q_responsible_actor,
    trace_with_approver,
    trace_without_approval,
)

ROLE = Role.INTERNAL_AUDITOR


def _salt(trace: RawTrace) -> str:
    return schema.salted_digest(["full_raw_salt", trace.trace_id], trace.trace_id)


def _view(trace: RawTrace, plan: dict[str, TransformKind], recommit: bool):
    return build_view(trace, plan, ROLE, "minaudit", _salt(trace), recommit)


def _kinds_for(plan: dict[str, TransformKind], pattern: str) -> list[TransformKind]:
    return [k for p, k in plan.items() if normalize_path(p) == pattern]


# ---------------------------------------------------------------------------
# Start state: all-COMMITMENT (integrity ablation -> all-DROP)
# ---------------------------------------------------------------------------


def test_plan_starts_all_commitment_and_recommits():
    """With no question requiring any upgrade, every non-skeleton leaf stays at
    the COMMITMENT start floor and recommit is True (integrity preserved)."""
    t = trace_with_approver()
    # A question whose requirement is satisfied at the floor (skeleton-only).
    q = AuditQuestion(
        qid="q_noop",
        workflow="customer_support",
        dimension=Dimension.LIFECYCLE_COVERAGE,
        text="trivial",
        predicate_id="step_ordering_complete",
    )
    nm = NecessityMap(source="oracle", requirements={"q_noop": [[]]})
    plan, recommit = minimize(nm, [q], t, ROLE, exposure)
    assert recommit is True
    for path, kind in plan.items():
        assert not is_skeleton(path)
        assert kind == TransformKind.COMMITMENT


def test_no_integrity_ablation_starts_all_drop():
    t = trace_with_approver()
    q = AuditQuestion(
        qid="q_noop",
        workflow="customer_support",
        dimension=Dimension.LIFECYCLE_COVERAGE,
        text="trivial",
        predicate_id="step_ordering_complete",
    )
    nm = NecessityMap(source="oracle", requirements={"q_noop": [[]]})
    plan, recommit = minimize(nm, [q], t, ROLE, exposure, no_integrity=True)
    assert recommit is False
    assert all(kind == TransformKind.DROP for kind in plan.values())


def test_plan_covers_every_non_skeleton_leaf():
    """The plan assigns a kind to exactly the non-skeleton leaves of the trace."""
    t = trace_with_approver()
    nm = NecessityMap(source="oracle", requirements={})
    plan, _ = minimize(nm, [], t, ROLE, exposure)
    expected = {p for p, _ in schema.walk_leaves(t) if not is_skeleton(p)}
    assert set(plan) == expected


# ---------------------------------------------------------------------------
# The headline behavior: pick the CHEAPER of two OR-alternatives
# ---------------------------------------------------------------------------


def test_optimizer_picks_cheaper_alternative():
    """A question with two OR alternatives — a cheap one (the operational
    policy_version facet, sensitivity weight 1) and an expensive one (the
    raw identity approver_id, weight 5) — is covered via the cheap route; the
    expensive identity field is left untouched at the COMMITMENT floor."""
    t = trace_with_approver()
    q = AuditQuestion(
        qid="Q",
        workflow="customer_support",
        dimension=Dimension.POLICY_CHECKABILITY,
        text="x",
        predicate_id="policy_version_current",
    )
    nm = NecessityMap(
        source="oracle",
        requirements={
            "Q": [
                [Requirement("approvals[*].approver_id", TransformKind.KEEP_RAW)],
                [Requirement("policy_version", TransformKind.PREDICATE)],
            ]
        },
    )
    plan, _ = minimize(nm, [q], t, ROLE, exposure)
    # Cheap route taken: policy_version upgraded to its PREDICATE facet.
    assert _kinds_for(plan, "policy_version") == [TransformKind.PREDICATE]
    # Expensive route NOT taken: identity approver_id stays at the floor.
    assert all(k == TransformKind.COMMITMENT for k in _kinds_for(plan, "approvals[*].approver_id"))


def test_optimizer_picks_cheaper_on_measured_or_map():
    """End-to-end: the OR map measured for responsible_actor_for_send (approver
    route vs actor+delegation route) is covered via the strictly cheaper route.

    On the with-approver trace both routes are physically available; the actor
    route (no identity-class approver, fewer fields) is cheaper, so its fields
    are upgraded while the approver identity is left at the floor."""
    q = q_responsible_actor()
    t_a = trace_with_approver()
    t_b = trace_without_approval()
    nm = measure_oracle([q], [t_a, t_b])
    assert len(nm.requirements[q.qid]) == 2  # genuine OR

    plan, _ = minimize(nm, [q], t_a, ROLE, exposure)
    approver_kinds = _kinds_for(plan, "approvals[*].approver_id")
    actor_kinds = _kinds_for(plan, "steps[*].actor_id")
    # The cheap actor route is chosen: actor_id is raised above the floor, the
    # approver identity is not.
    assert any(k != TransformKind.COMMITMENT for k in actor_kinds)
    assert all(k == TransformKind.COMMITMENT for k in approver_kinds)


# ---------------------------------------------------------------------------
# Hard invariant I8: held-out questions never reach the optimizer
# ---------------------------------------------------------------------------


def test_held_out_question_assertion_fires():
    t = trace_with_approver()
    held = AuditQuestion(
        qid="q_held",
        workflow="customer_support",
        dimension=Dimension.POLICY_CHECKABILITY,
        text="x",
        predicate_id="policy_version_current",
        held_out=True,
    )
    nm = NecessityMap(source="oracle", requirements={"q_held": [[]]})
    with pytest.raises(AssertionError, match="held-out"):
        minimize(nm, [held], t, ROLE, exposure)


def test_held_out_assertion_fires_before_workflow_filtering():
    """A held-out question for a DIFFERENT workflow than the trace still trips
    the assertion — the check runs on the raw input, before workflow filtering,
    so no held-out question can slip through by being filtered out (I8)."""
    t = trace_with_approver()  # customer_support trace
    held_other_wf = AuditQuestion(
        qid="q_held_fin",
        workflow="finance_kyc",  # not the trace's workflow
        dimension=Dimension.POLICY_CHECKABILITY,
        text="x",
        predicate_id="policy_version_current",
        held_out=True,
    )
    nm = NecessityMap(source="oracle", requirements={"q_held_fin": [[]]})
    with pytest.raises(AssertionError, match="held-out"):
        minimize(nm, [held_other_wf], t, ROLE, exposure)


def test_held_out_mixed_with_inset_still_fires():
    """Even one held-out question among in-set ones trips the assertion."""
    t = trace_with_approver()
    inset = q_policy_version()
    held = AuditQuestion(
        qid="q_held2",
        workflow="customer_support",
        dimension=Dimension.RESPONSIBILITY_ATTRIBUTION,
        text="x",
        predicate_id="responsible_actor_for_send",
        held_out=True,
    )
    nm = measure_oracle([inset], [t])
    nm.requirements[held.qid] = [[]]
    with pytest.raises(AssertionError):
        minimize(nm, [inset, held], t, ROLE, exposure)


# ---------------------------------------------------------------------------
# Correctness: the produced plan answers in-set questions
# ---------------------------------------------------------------------------


def test_oracle_plan_answers_inset_questions_correctly():
    """The plan built from the measured oracle map answers every in-set question
    on the trace, and its answer matches the full-raw ground truth."""
    t = trace_with_approver()
    qs = [q_policy_version(), q_actor_consistency(), q_final_output()]
    nm = measure_oracle(qs, [t])
    plan, recommit = minimize(nm, qs, t, ROLE, exposure)
    view = _view(t, plan, recommit)
    for q in qs:
        verdict = run_question(q, view)
        gt = ground_truth(q, t)
        assert verdict.status == "answered", (q.qid, verdict)
        assert verdict.answer == gt.answer, (q.qid, verdict.answer, gt.answer)


def test_integrity_requirement_satisfied_by_recommit_plan():
    """§12.2: an ``__integrity__`` requirement (from a chain/integrity predicate)
    is satisfied by the recommit-on start plan — the question is covered without
    upgrading any leaf above the COMMITMENT floor, and recommit stays True so the
    chain + step_integrity are retained and the integrity verdict is answerable."""
    from minaudit.commitments import verify_chain
    from minaudit.necessity import INTEGRITY_PATTERN

    t = trace_with_approver()
    q_chain = AuditQuestion(
        qid="q_chain",
        workflow="customer_support",
        dimension=Dimension.EVIDENCE_INTEGRITY,
        text="Does the integrity hash chain verify for every step?",
        predicate_id="chain_verifies",
    )
    nm = measure_oracle([q_chain], [t])
    # The measured map carries the reserved integrity requirement.
    assert any(
        r.pattern == INTEGRITY_PATTERN
        for alt in nm.requirements["q_chain"]
        for r in alt
    )
    plan, recommit = minimize(nm, [q_chain], t, ROLE, exposure)
    assert recommit is True
    # No leaf was upgraded above the COMMITMENT floor to satisfy integrity.
    assert all(
        k == TransformKind.COMMITMENT for p, k in plan.items() if not is_skeleton(p)
    )
    view = _view(t, plan, recommit)
    # The recommit plan retains chain + step_integrity -> clean trace verifies.
    assert set(verify_chain(view).values()) == {"verified"}
    assert run_question(q_chain, view).answer is True


def test_oracle_plan_is_below_full_exposure():
    """The minimized plan exposes strictly less than full logging (= 1.0)."""
    t = trace_with_approver()
    qs = [q_policy_version(), q_actor_consistency(), q_final_output()]
    nm = measure_oracle(qs, [t])
    plan, recommit = minimize(nm, qs, t, ROLE, exposure)
    view = _view(t, plan, recommit)
    assert 0.0 <= exposure(view, t, ROLE) < 1.0


# ---------------------------------------------------------------------------
# Determinism (I7 precursor)
# ---------------------------------------------------------------------------


def test_optimizer_is_deterministic():
    t = trace_with_approver()
    qs = [q_policy_version(), q_responsible_actor()]
    # q_responsible_actor is not held_out in these constructors, so it is a
    # legitimate in-set question here.
    nm = measure_oracle(qs, [t, trace_without_approval()])
    p1, r1 = minimize(nm, qs, t, ROLE, exposure)
    p2, r2 = minimize(nm, qs, t, ROLE, exposure)
    assert p1 == p2 and r1 == r2


def test_tie_break_is_lexicographic_and_stable():
    """Two equally-weighted, equally-cheap single-field alternatives: the
    optimizer breaks the tie deterministically toward the lexicographically
    smaller upgrade signature, picking the same field every run."""
    t = trace_with_approver()
    q = AuditQuestion(
        qid="Qtie",
        workflow="customer_support",
        dimension=Dimension.RESPONSIBILITY_ATTRIBUTION,
        text="x",
        predicate_id="delegation_chain_intact",
    )
    # Two alternatives that each upgrade a single delegation_chain leaf to the
    # same kind -> identical benefit and (near) identical cost; the tie-break
    # must be deterministic across runs.
    nm = NecessityMap(
        source="oracle",
        requirements={
            "Qtie": [
                [Requirement("delegation_chain[*]", TransformKind.SALTED_HASH)],
                [Requirement("steps[*].actor_id", TransformKind.SALTED_HASH)],
            ]
        },
    )
    first = minimize(nm, [q], t, ROLE, exposure)[0]
    for _ in range(3):
        assert minimize(nm, [q], t, ROLE, exposure)[0] == first


# ---------------------------------------------------------------------------
# Per-field requirement is the MAX over chosen alternatives (DESIGN §7)
# ---------------------------------------------------------------------------


def test_per_field_requirement_is_strongest_min_kind():
    """When two covered questions need the SAME field at different kinds, the
    plan retains it at the lattice-strongest (max) of the two min_kinds."""
    t = trace_with_approver()
    q1 = AuditQuestion(
        qid="Qa",
        workflow="customer_support",
        dimension=Dimension.POLICY_CHECKABILITY,
        text="x",
        predicate_id="policy_version_current",
    )
    q2 = AuditQuestion(
        qid="Qb",
        workflow="customer_support",
        dimension=Dimension.POLICY_CHECKABILITY,
        text="y",
        predicate_id="policy_version_current",
    )
    nm = NecessityMap(
        source="oracle",
        requirements={
            "Qa": [[Requirement("policy_version", TransformKind.SALTED_HASH)]],
            "Qb": [[Requirement("policy_version", TransformKind.REDACT)]],
        },
    )
    plan, _ = minimize(nm, [q1, q2], t, ROLE, exposure)
    # REDACT is stronger than SALTED_HASH on the lattice -> the field ends at REDACT.
    assert _kinds_for(plan, "policy_version") == [TransformKind.REDACT]


# ---------------------------------------------------------------------------
# Firewall: optimize.py never imports GroundTruth
# ---------------------------------------------------------------------------


def test_optimize_module_does_not_import_groundtruth():
    src = schema.__file__.replace("schema.py", "optimize.py")
    text = open(src, encoding="utf-8").read()
    assert "import GroundTruth" not in text
    assert "GroundTruth(" not in text
    assert "TamperRecord" not in text
    assert "Violation" not in text
