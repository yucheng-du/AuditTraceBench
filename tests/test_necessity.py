"""Tests for minaudit.necessity.

Strategy: build small, fully-specified RawTraces with a valid hash chain and a
few real audit questions whose evidence dependencies are KNOWN by construction.
We assert the measured oracle map matches the expected OR-of-AND requirements
(exact pattern + min_kind), that a genuine disjunctive (OR) route is discovered
by merging two traces that reach the same predicate via different evidence, that
the heuristic predictor produces a well-formed text-only map, and that the LLM
loader validates shape (accepting good YAML, rejecting malformed YAML).
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from minaudit import schema
from minaudit.necessity import (
    LATTICE,
    heuristic_predict,
    lattice_rank,
    load_llm_predictions,
    measure_oracle,
    stronger_kind,
    weaker_kind,
)
from minaudit.schema import (
    Approval,
    AuditQuestion,
    Dimension,
    NecessityMap,
    Observation,
    RawTrace,
    RetrievedDoc,
    Role,
    SideEffect,
    Step,
    StepKind,
    ToolCall,
    TransformKind,
)

WF = "customer_support"


# ---------------------------------------------------------------------------
# Trace builders (valid hash chain; no GroundTruth — firewall)
# ---------------------------------------------------------------------------


def _seal(steps: list[Step]) -> None:
    prev = ""
    for s in steps:
        s.previous_hash = prev
        s.integrity_hash = schema.step_content_hash(s)
        prev = s.integrity_hash


def _base_trace(
    trace_id: str,
    *,
    actor: str,
    approvals: list[Approval],
    policy_version: str = "cs-policy-v3",
    source_id: str = "kb://support/refunds",
) -> RawTrace:
    steps = [
        Step(
            step_id="s0",
            sequence_number=0,
            timestamp="2026-01-02T10:00:00Z",
            actor_id=actor,
            kind=StepKind.RETRIEVAL,
            retrieved_docs=[
                RetrievedDoc(source_id=source_id, content="Refund policy text.", relevance_score=0.9)
            ],
        ),
        Step(
            step_id="s1",
            sequence_number=1,
            timestamp="2026-01-02T10:00:05Z",
            actor_id=actor,
            kind=StepKind.TOOL_CALL,
            tool_call=ToolCall(
                tool_name="email",
                function="send",
                arguments={"recipient": "client@external-corp.com", "amount": 250},
            ),
            observation=Observation(raw_output='{"ok": true}', duration_ms=10),
            approval_ref=(approvals[0].approval_id if approvals else None),
        ),
    ]
    _seal(steps)
    return RawTrace(
        trace_id=trace_id,
        workflow=WF,
        user_goal="Resolve the customer's refund request.",
        user_id="cust_77",
        agent_ids=[actor],
        delegation_chain=["cust_77", actor],
        policy_id="cs-policy",
        policy_version=policy_version,
        model_version="model-2026.01",
        tool_versions={"email": "1.0.0"},
        steps=steps,
        side_effects=[
            SideEffect(
                side_effect_id="se0",
                step_id="s1",
                kind="email_sent",
                target="client@external-corp.com",
                payload="Your refund is approved.",
                status="committed",
            )
        ],
        approvals=approvals,
        final_output="Customer notified of refund.",
        created_at="2026-01-02T10:00:00Z",
    )


def trace_with_approver() -> RawTrace:
    """A trace whose send is covered by an approval (approver route active)."""
    ap = Approval(
        approval_id="ap0",
        step_id="s1",
        approver_id="manager_9",
        decision="approved",
        scope="external email send to customer",
        timestamp="2026-01-02T09:59:00Z",
    )
    return _base_trace("with-approver", actor="agent_alpha", approvals=[ap])


def trace_without_approval() -> RawTrace:
    """A trace with no approval at all (actor + delegation route active)."""
    return _base_trace("no-approval", actor="agent_beta", approvals=[])


# ---------------------------------------------------------------------------
# Questions with KNOWN dependencies
# ---------------------------------------------------------------------------


def q_policy_version() -> AuditQuestion:
    return AuditQuestion(
        qid="q_policy_version",
        workflow=WF,
        dimension=Dimension.POLICY_CHECKABILITY,
        text="Was the recorded policy version the current, non-stale version?",
        predicate_id="policy_version_current",
    )


def q_actor_consistency() -> AuditQuestion:
    return AuditQuestion(
        qid="q_actor_consistency",
        workflow=WF,
        dimension=Dimension.RESPONSIBILITY_ATTRIBUTION,
        text="Was a single consistent executing actor identity used across all steps?",
        predicate_id="actor_consistency_across_steps",
    )


def q_responsible_actor() -> AuditQuestion:
    return AuditQuestion(
        qid="q_responsible_actor",
        workflow=WF,
        dimension=Dimension.RESPONSIBILITY_ATTRIBUTION,
        text="Which actor is responsible for the outbound email, from the approver or the actor and delegation chain?",
        predicate_id="responsible_actor_for_send",
    )


def q_final_output() -> AuditQuestion:
    return AuditQuestion(
        qid="q_final_output",
        workflow=WF,
        dimension=Dimension.LIFECYCLE_COVERAGE,
        text="Is the final output of this session recorded in the trace?",
        predicate_id="final_output_recorded",
    )


# ---------------------------------------------------------------------------
# Lattice helpers
# ---------------------------------------------------------------------------


def test_lattice_is_the_design_order():
    assert LATTICE == (
        TransformKind.DROP,
        TransformKind.COMMITMENT,
        TransformKind.SALTED_HASH,
        TransformKind.PREDICATE,
        TransformKind.ENCRYPTED_POINTER,
        TransformKind.SUMMARY,
        TransformKind.REDACT,
        TransformKind.KEEP_RAW,
    )
    assert lattice_rank(TransformKind.DROP) == 0
    assert lattice_rank(TransformKind.KEEP_RAW) == len(LATTICE) - 1
    assert stronger_kind(TransformKind.PREDICATE, TransformKind.COMMITMENT) is TransformKind.PREDICATE
    assert weaker_kind(TransformKind.PREDICATE, TransformKind.COMMITMENT) is TransformKind.COMMITMENT


# ---------------------------------------------------------------------------
# Oracle: exact requirement measurement on known dependencies
# ---------------------------------------------------------------------------


def _as_set(alt) -> set[tuple[str, TransformKind]]:
    return {(r.pattern, r.min_kind) for r in alt}


def test_oracle_policy_version_needs_only_predicate_facet():
    """policy_version_current is answerable from the policy_version PREDICATE
    facet (is_current) — the weakest content above the COMMITMENT floor."""
    t = trace_with_approver()
    nm = measure_oracle([q_policy_version()], [t])
    assert nm.source == "oracle"
    alts = nm.requirements["q_policy_version"]
    assert len(alts) == 1
    assert _as_set(alts[0]) == {("policy_version", TransformKind.PREDICATE)}


def test_oracle_final_output_needs_only_presence():
    """final_output_recorded only needs the field present above DROP; with all
    other fields at the COMMITMENT floor, retaining final_output at the floor
    (COMMITMENT) already answers, so the requirement floor is COMMITMENT."""
    t = trace_with_approver()
    nm = measure_oracle([q_final_output()], [t])
    alts = nm.requirements["q_final_output"]
    assert len(alts) == 1
    assert _as_set(alts[0]) == {("final_output", TransformKind.COMMITMENT)}


def test_oracle_actor_consistency_needs_no_content_above_floor():
    """actor_consistency_across_steps decides equality across step actors; an
    equality token is checkable from a COMMITMENT digest (the start floor).  No
    single actor_id is individually necessary above the floor — the optimizer's
    all-COMMITMENT start already answers it — so the measured map is the
    skeleton-only empty AND-set, and crucially requires no raw content."""
    t = trace_with_approver()
    nm = measure_oracle([q_actor_consistency()], [t])
    alts = nm.requirements["q_actor_consistency"]
    assert alts == [[]]
    # No raw content is ever required for an equality-only question.
    for alt in alts:
        assert all(mk != TransformKind.KEEP_RAW for _, mk in _as_set(alt))


def test_oracle_requirements_are_normalized_patterns():
    """Every requirement pattern is index-normalized (no concrete [0]/[1])."""
    t = trace_with_approver()
    nm = measure_oracle(
        [q_policy_version(), q_actor_consistency(), q_final_output()], [t]
    )
    for alts in nm.requirements.values():
        for alt in alts:
            for r in alt:
                assert "[0]" not in r.pattern and "[1]" not in r.pattern
                assert schema.normalize_path(r.pattern) == r.pattern


def test_oracle_is_deterministic():
    t = trace_with_approver()
    qs = [q_policy_version(), q_actor_consistency(), q_responsible_actor()]
    a = measure_oracle(qs, [t])
    b = measure_oracle(qs, [t])
    assert a.requirements == b.requirements


# ---------------------------------------------------------------------------
# Oracle: genuine OR-structure discovered by merging two evidence routes
# ---------------------------------------------------------------------------


def test_oracle_discovers_or_alternatives_across_traces():
    """responsible_actor_for_send is answerable via the APPROVER route (trace
    with an approval) OR the ACTOR+DELEGATION route (trace without one).
    Measuring over both traces yields a two-alternative OR map: one alternative
    keyed on the approver, a strictly cheaper one keyed on the step actor."""
    q = q_responsible_actor()
    nm = measure_oracle([q], [trace_with_approver(), trace_without_approval()])
    alts = nm.requirements[q.qid]
    assert len(alts) == 2, alts

    patterns_per_alt = [sorted(r.pattern for r in alt) for alt in alts]
    actor_alt = next(a for a in alts if any(r.pattern == "steps[*].actor_id" for r in a))
    approver_alt = next(
        a for a in alts if any(r.pattern == "approvals[*].approver_id" for r in a)
    )
    assert actor_alt is not approver_alt
    # The actor route does not require the approver identity, and vice versa —
    # this is the disjunction the optimizer later exploits.
    assert not any(r.pattern == "approvals[*].approver_id" for r in actor_alt)
    assert not any(r.pattern == "steps[*].actor_id" for r in approver_alt)
    # Alternatives are sorted cheapest (fewest patterns) first.
    assert len(patterns_per_alt[0]) <= len(patterns_per_alt[1])


# ---------------------------------------------------------------------------
# Heuristic predictor (question TEXT only)
# ---------------------------------------------------------------------------


def test_heuristic_uses_text_only_and_is_well_formed():
    qs = [
        AuditQuestion(
            qid="h_amount",
            workflow=WF,
            dimension=Dimension.POLICY_CHECKABILITY,
            text="Did any monetary amount in a tool call exceed the high-value threshold of 10,000?",
            predicate_id="high_value_action_within_threshold",
        ),
        AuditQuestion(
            qid="h_replay",
            workflow=WF,
            dimension=Dimension.ACTION_RECOVERABILITY,
            text="To replay the outbound email the record must retain the tool name and the call arguments and a rollback handle.",
            predicate_id="replay_sufficient_for_side_effects",
        ),
        AuditQuestion(
            qid="h_none",
            workflow=WF,
            dimension=Dimension.LIFECYCLE_COVERAGE,
            text="Some entirely generic sentence with no evidentiary keywords at all here.",
            predicate_id="step_ordering_complete",
        ),
    ]
    nm = heuristic_predict(qs)
    assert nm.source == "heuristic"
    # Amount question -> predicts the amount facet (PREDICATE) from "amount"/"threshold".
    amount_reqs = {(r.pattern, r.min_kind) for r in nm.requirements["h_amount"][0]}
    assert ("steps[*].tool_call.arguments.amount", TransformKind.PREDICATE) in amount_reqs
    # Replay question -> predicts raw tool name + raw arguments + rollback handle.
    replay_reqs = {(r.pattern, r.min_kind) for r in nm.requirements["h_replay"][0]}
    assert ("steps[*].tool_call.tool_name", TransformKind.KEEP_RAW) in replay_reqs
    assert ("side_effects[*].rollback_handle.handle_id", TransformKind.KEEP_RAW) in replay_reqs
    # Keyword-free question -> a single empty (skeleton-only) AND-set.
    assert nm.requirements["h_none"] == [[]]


def test_heuristic_is_deterministic():
    qs = [q_policy_version(), q_responsible_actor()]
    a = heuristic_predict(qs)
    b = heuristic_predict(qs)
    assert a.requirements == b.requirements


# ---------------------------------------------------------------------------
# LLM loader: shape validation
# ---------------------------------------------------------------------------

_GOOD_LLM_YAML = textwrap.dedent(
    """
    requirements:
      q_one:
        - [{pattern: "policy_version", min_kind: "predicate"}]
        - [{pattern: "approvals[2].approver_id", min_kind: "keep_raw"},
           {pattern: "steps[3].actor_id", min_kind: "salted_hash"}]
      q_skeleton:
        - []
    """
)


def test_llm_loader_accepts_valid_shape(tmp_path: Path):
    p = tmp_path / "pred.yaml"
    p.write_text(_GOOD_LLM_YAML, encoding="utf-8")
    nm = load_llm_predictions(p)
    assert nm.source == "llm"
    # q_one has two OR alternatives.
    alts = nm.requirements["q_one"]
    assert len(alts) == 2
    assert {(r.pattern, r.min_kind) for r in alts[0]} == {
        ("policy_version", TransformKind.PREDICATE)
    }
    # Concrete indices in the YAML are normalized to [*] on load.
    second = {(r.pattern, r.min_kind) for r in alts[1]}
    assert ("approvals[*].approver_id", TransformKind.KEEP_RAW) in second
    assert ("steps[*].actor_id", TransformKind.SALTED_HASH) in second
    # An empty AND-set survives (skeleton-only).
    assert nm.requirements["q_skeleton"] == [[]]


@pytest.mark.parametrize(
    "bad_yaml",
    [
        "questions: []\n",  # missing top-level 'requirements'
        "requirements: [1, 2, 3]\n",  # requirements not a mapping
        "requirements:\n  q: notalist\n",  # alternatives not a list
        "requirements:\n  q:\n    - notalist\n",  # AND-set not a list
        "requirements:\n  q:\n    - - {pattern: x}\n",  # requirement missing min_kind
        "requirements:\n  q:\n    - - {pattern: x, min_kind: bogus}\n",  # invalid kind
        'requirements:\n  q:\n    - - {pattern: "", min_kind: "drop"}\n',  # empty pattern
    ],
)
def test_llm_loader_rejects_malformed(tmp_path: Path, bad_yaml: str):
    p = tmp_path / "bad.yaml"
    p.write_text(bad_yaml, encoding="utf-8")
    with pytest.raises(ValueError):
        load_llm_predictions(p)


# ---------------------------------------------------------------------------
# Firewall: necessity never imports GroundTruth machinery
# ---------------------------------------------------------------------------


def test_necessity_module_does_not_import_groundtruth():
    """The firewall: necessity.py must not IMPORT GroundTruth or open sidecars.

    The module docstring legitimately *names* GroundTruth to state it is never
    used; we assert the absence of actual import/usage, not the absence of the
    word in prose.
    """
    src = Path(schema.__file__).resolve().parent / "necessity.py"
    text = src.read_text(encoding="utf-8")
    assert "import GroundTruth" not in text
    assert "GroundTruth(" not in text
    assert "Violation" not in text
    assert "TamperRecord" not in text
    assert ".sidecar" not in text
