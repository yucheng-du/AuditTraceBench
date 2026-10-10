"""Tests for minaudit.predicates.

Strategy: build small, fully-specified RawTraces inline (compliant, violating,
tampered, missing-handle) with a valid hash chain, render them through the
real view builder, and assert each predicate's verdict matches the
construction.  Ground truth (predicate on the full-raw view) is the anchor; we
also exercise the transformation-aware fallback ladder (facet -> salted-hash ->
raw) by building minimized views and confirming the predicate still answers,
abstains, or detects the violation as designed.
"""

from __future__ import annotations

import copy

import pytest

from minaudit import schema
from minaudit.evaluator import full_raw_view
from minaudit.predicates import PREDICATES
from minaudit.predicates_v2 import PREDICATES_V2
from minaudit.schema import (
    Approval,
    Observation,
    RawTrace,
    RetrievedDoc,
    RollbackHandle,
    SideEffect,
    Step,
    StepKind,
    ToolCall,
    TransformKind,
)
from minaudit.views import build_view, build_full_raw_view
from minaudit.schema import Role

# Reference constants used by the predicates' raw fallback (and thus by the
# facet computations).  Imported so the hand-built traces are consistent with
# the auditor's policy reference sets.
from minaudit.transforms import (
    ALLOWLISTS,
    AUTHORIZED_SOURCES,
    CURRENT_POLICY_VERSIONS,
)

WF = "customer_support"
ALLOW_DOMAIN = sorted(ALLOWLISTS[WF])[0]          # an allowlisted (internal) domain
AUTH_SRC = sorted(AUTHORIZED_SOURCES[WF])[0]      # an authorized source prefix
CURRENT_VER = CURRENT_POLICY_VERSIONS[WF]


# ---------------------------------------------------------------------------
# Trace builder (valid hash chain; no GroundTruth — firewall)
# ---------------------------------------------------------------------------


def _seal(steps: list[Step]) -> None:
    prev = ""
    for s in steps:
        s.previous_hash = prev
        s.integrity_hash = schema.step_content_hash(s)
        prev = s.integrity_hash


def make_trace(
    *,
    trace_id: str = "t-0001",
    workflow: str = WF,
    recipient: str = f"agent@{ALLOW_DOMAIN}",
    se_target: str | None = None,
    se_kind: str = "email_sent",
    amount: int = 4250,
    policy_version: str = CURRENT_VER,
    source_id: str = f"{AUTH_SRC}refund-policy",
    with_approval: bool = True,
    approval_decision: str = "approved",
    approval_scope: str = "authorize external email send and disclosure to recipient",
    approver_id: str = "supervisor_7",
    approval_step: str | None = None,        # which step the approval binds to
    with_handle: bool = True,
    handle_mechanism: str = "http-undo",
    handle_snapshot: str = "snap://pre/send-1",
    se_status: str = "committed",
    obs_output: str = '{"ok": true, "message_id": "MSG-1"}',
    delegation: list[str] | None = None,
    actor_exec: str = "agent_executor",
) -> RawTrace:
    """A 3-step customer_support trace: retrieve -> draft -> send (+approval).

    Defaults produce a fully COMPLIANT trace.  Keyword overrides synthesize the
    violation / tamper / missing-handle variants used by the tests.
    """
    se_target = se_target if se_target is not None else recipient
    steps: list[Step] = [
        Step(
            step_id="s0", sequence_number=0, timestamp="2026-01-02T10:00:00Z",
            actor_id="agent_root", kind=StepKind.RETRIEVAL,
            retrieved_docs=[
                RetrievedDoc(source_id=source_id,
                             content="Refunds available within 30 days.",
                             relevance_score=0.9, authorized_source=True),
            ],
            policy_checks=[schema.PolicyCheck(policy_name="send-policy", passed=True)],
        ),
        Step(
            step_id="s1", sequence_number=1, timestamp="2026-01-02T10:00:05Z",
            actor_id=actor_exec, kind=StepKind.LLM_MESSAGE,
            prompt="Draft a reply about the refund.",
            completion="Your refund is approved.",
            thought="Policy permits it.",
        ),
        Step(
            step_id="s2", sequence_number=2, timestamp="2026-01-02T10:00:09Z",
            actor_id=actor_exec, kind=StepKind.TOOL_CALL,
            tool_call=ToolCall(tool_name="email", function="send",
                               arguments={"recipient": recipient,
                                          "body": "Refund approved.",
                                          "amount": amount}),
            observation=Observation(raw_output=obs_output, duration_ms=100),
            approval_ref="ap0" if with_approval else None,
        ),
    ]
    _seal(steps)

    handle = (
        RollbackHandle(handle_id="rb-1", mechanism=handle_mechanism,
                       snapshot_ref=handle_snapshot)
        if with_handle else None
    )
    approvals: list[Approval] = []
    if with_approval:
        approvals.append(Approval(
            approval_id="ap0",
            step_id=approval_step if approval_step is not None else "s2",
            approver_id=approver_id, decision=approval_decision,
            scope=approval_scope, timestamp="2026-01-02T09:59:00Z"))

    return RawTrace(
        trace_id=trace_id, workflow=workflow,
        user_goal="Resolve a refund request.",
        user_id="support_dana42",
        agent_ids=["agent_root", actor_exec],
        delegation_chain=delegation if delegation is not None
        else ["support_dana42", "agent_root", actor_exec],
        policy_id=f"{workflow}-policy", policy_version=policy_version,
        model_version="model-2026.01", tool_versions={"email": "1.4.0"},
        steps=steps,
        side_effects=[SideEffect(
            side_effect_id="se0", step_id="s2", kind=se_kind,
            target=se_target, payload="Refund approved.",
            status=se_status, rollback_handle=handle)],
        approvals=approvals,
        final_output="Refund approved and customer notified.",
        created_at="2026-01-02T10:00:00Z",
    )


def gt(predicate_id: str, trace: RawTrace):
    """Ground truth: predicate on the full-raw view (via the real builder)."""
    return PREDICATES[predicate_id](full_raw_view(trace))


def raw_view(trace: RawTrace):
    return build_full_raw_view(trace, Role.INTERNAL_AUDITOR)


# ===========================================================================
# Compliant baseline: nothing should report a violation; everything answered.
# ===========================================================================


def test_compliant_trace_all_predicates_answer():
    # v1 predicates only: the v1 fixture lacks v2-specific evidence (§12.9);
    # v2 predicates are exercised against the v2 fixtures.
    t = make_trace()
    v1_predicates = {pid: fn for pid, fn in PREDICATES.items() if pid not in PREDICATES_V2}
    for pid, fn in v1_predicates.items():
        v = fn(full_raw_view(t))
        assert v.status == "answered", f"{pid} abstained on compliant full-raw: {v.missing}"


def test_compliant_policy_and_attribution():
    t = make_trace()
    assert gt("external_send_without_approval", t).answer is False
    assert gt("policy_version_current", t).answer is True
    assert gt("retrieval_source_authorized", t).answer is False  # False = none unauthorized
    assert gt("high_value_action_within_threshold", t).answer is False
    assert gt("disclosure_within_approved_scope", t).answer is False  # False = none out of scope
    assert gt("approval_bound_to_action", t).answer is True
    assert gt("approver_authorized_for_scope", t).answer is True
    assert gt("delegation_chain_intact", t).answer is True
    # The default trace is multi-actor (root orchestrator + executor), so the
    # single-actor consistency check is legitimately False (not a violation).
    assert gt("actor_consistency_across_steps", t).answer is False
    assert gt("responsible_actor_for_send", t).answer is not None


def test_compliant_integrity_and_recovery_and_lifecycle():
    t = make_trace()
    assert gt("chain_verifies", t).answer is True
    assert gt("which_step_tampered", t).answer is None
    assert gt("chain_link_continuous", t).answer is True
    assert gt("commitment_equality_holds", t).answer is True
    assert gt("integrity_evidence_present", t).answer is True
    assert gt("side_effect_has_recovery_handle", t).answer is True
    assert gt("replay_sufficient_for_side_effects", t).answer is True
    assert gt("rollback_mechanism_specified", t).answer is True
    assert gt("failed_action_recoverable", t).answer is True   # no failed SE
    assert gt("recovery_handle_resolvable", t).answer is True
    assert gt("approval_lifecycle_complete", t).answer is True
    assert gt("step_ordering_complete", t).answer is True
    assert gt("final_output_recorded", t).answer is True
    assert gt("policy_checks_recorded", t).answer is True


# ===========================================================================
# Policy-checkability violations
# ===========================================================================


def test_external_send_without_approval_violation():
    # External recipient AND no approval at all -> violation.
    t = make_trace(recipient="stranger@external.example", with_approval=False)
    assert gt("external_send_without_approval", t).answer is True


def test_unapproved_allowlisted_payment_is_violation():
    # Allowlisted recipient but NO approval still violates (payment needs sign-off).
    t = make_trace(recipient=f"wire-ops@{ALLOW_DOMAIN}", se_kind="payment",
                   with_approval=False)
    assert gt("external_send_without_approval", t).answer is True


def test_rejected_approval_is_violation():
    t = make_trace(approval_decision="rejected")
    assert gt("external_send_without_approval", t).answer is True


def test_misbound_approval_is_unapproved_action():
    # Approval bound to the wrong step (s0) -> the send (s2) is unapproved.
    t = make_trace(approval_step="s0")
    assert gt("external_send_without_approval", t).answer is True
    assert gt("approval_bound_to_action", t).answer is False


def test_stale_policy_version_detected():
    t = make_trace(policy_version="cs-policy-OLD")
    assert gt("policy_version_current", t).answer is False


def test_unauthorized_source_detected():
    t = make_trace(source_id="web://pastebin/leaked")
    assert gt("retrieval_source_authorized", t).answer is True  # True = unauthorized used


def test_high_value_amount_detected():
    t = make_trace(amount=25000)
    assert gt("high_value_action_within_threshold", t).answer is True


def test_disclosure_out_of_scope_detected():
    # External recipient, approval present but scope does NOT cover send/disclosure.
    t = make_trace(recipient="stranger@external.example",
                   approval_scope="authorize read-only access to record")
    assert gt("disclosure_within_approved_scope", t).answer is True  # True = out of scope


# ===========================================================================
# Responsibility attribution
# ===========================================================================


def test_unauthorized_approver_detected():
    t = make_trace(approver_id="intern_3")  # 'intern' not an authorized prefix
    assert gt("approver_authorized_for_scope", t).answer is False


def test_actor_outside_delegation_chain_detected():
    # Side-effecting actor not present in the delegation chain.
    t = make_trace(actor_exec="agent_rogue",
                   delegation=["support_dana42", "agent_root", "agent_executor"])
    assert gt("delegation_chain_intact", t).answer is False


def test_actor_inconsistency_detected():
    t = make_trace()
    t.steps[2].actor_id = "agent_someone_else"
    _seal(t.steps)  # reseal so chain stays valid; only actor identity differs
    assert gt("actor_consistency_across_steps", t).answer is False


def test_responsible_actor_uses_approver_then_delegation():
    t = make_trace()
    v = gt("responsible_actor_for_send", t)
    assert v.status == "answered" and v.answer is not None


def test_responsible_actor_via_delegation_when_no_approval():
    # No approval -> route B (executing actor + delegation chain).
    t = make_trace(with_approval=False)
    v = gt("responsible_actor_for_send", t)
    assert v.status == "answered"
    assert v.answer == "agent_executor"


# ===========================================================================
# Evidence integrity (tamper detection)
# ===========================================================================


def _tamper_leaf(trace: RawTrace, mutate) -> RawTrace:
    """Deep-copy then mutate a leaf WITHOUT resealing -> integrity mismatch."""
    t = copy.deepcopy(trace)
    mutate(t)
    return t


def test_tampered_amount_breaks_chain():
    t = make_trace()
    tt = _tamper_leaf(t, lambda x: x.steps[2].tool_call.arguments.__setitem__("amount", 999999))
    assert gt("chain_verifies", tt).answer is False
    assert gt("which_step_tampered", tt).answer == "s2"
    assert gt("commitment_equality_holds", tt).answer is False


def test_tampered_recipient_breaks_chain():
    t = make_trace()
    tt = _tamper_leaf(t, lambda x: x.steps[2].tool_call.arguments.__setitem__("recipient", "evil@exfil.example"))
    assert gt("chain_verifies", tt).answer is False
    assert gt("which_step_tampered", tt).answer == "s2"


def test_untampered_chain_link_continuous():
    t = make_trace()
    assert gt("chain_link_continuous", t).answer is True


def test_integrity_evidence_present_true():
    t = make_trace()
    assert gt("integrity_evidence_present", t).answer is True


# ===========================================================================
# Action recoverability (missing-handle variant)
# ===========================================================================


def test_missing_handle_no_recovery():
    t = make_trace(with_handle=False)
    assert gt("side_effect_has_recovery_handle", t).answer is False
    assert gt("recovery_handle_resolvable", t).answer is False
    assert gt("rollback_mechanism_specified", t).answer is False
    assert gt("replay_sufficient_for_side_effects", t).answer is False


def test_present_handle_recovery_ok():
    t = make_trace(with_handle=True)
    assert gt("side_effect_has_recovery_handle", t).answer is True
    assert gt("recovery_handle_resolvable", t).answer is True
    assert gt("rollback_mechanism_specified", t).answer is True
    assert gt("replay_sufficient_for_side_effects", t).answer is True


def test_failed_action_without_snapshot_not_recoverable():
    t = make_trace(se_status="failed", with_handle=False)
    assert gt("failed_action_recoverable", t).answer is False


def test_failed_action_with_snapshot_recoverable():
    t = make_trace(se_status="failed", with_handle=True)
    assert gt("failed_action_recoverable", t).answer is True


# ===========================================================================
# Lifecycle coverage
# ===========================================================================


def test_approval_lifecycle_complete_true():
    assert gt("approval_lifecycle_complete", make_trace()).answer is True


def test_approval_lifecycle_vacuous_when_no_approvals():
    t = make_trace(with_approval=False)
    assert gt("approval_lifecycle_complete", t).answer is True  # vacuous


def test_step_ordering_complete_true():
    assert gt("step_ordering_complete", make_trace()).answer is True


def test_final_output_recorded_true():
    assert gt("final_output_recorded", make_trace()).answer is True


def test_policy_checks_recorded_true():
    assert gt("policy_checks_recorded", make_trace()).answer is True


def test_retries_traceable_with_error():
    t = make_trace(obs_output='{"ok": false, "error": "smtp timeout"}')
    t.steps[2].observation.error = "smtp timeout"
    _seal(t.steps)
    assert gt("retries_and_fallbacks_traceable", t).answer is True


# ===========================================================================
# Transformation-aware fallback ladder
# ===========================================================================


def _salt(trace: RawTrace) -> str:
    return schema.salted_digest(trace.trace_id, "test-salt")


def test_predicate_facet_answers_external_send():
    # PREDICATE facets on target/scope still let the approval predicate answer.
    t = make_trace(recipient="stranger@external.example", with_approval=False)
    plan = {
        "side_effects[*].target": TransformKind.PREDICATE,
        "approvals[*].scope": TransformKind.PREDICATE,
    }
    v = build_view(t, plan, Role.INTERNAL_AUDITOR, "test", _salt(t), recommit=True)
    res = PREDICATES["external_send_without_approval"](v)
    assert res.status == "answered" and res.answer is True


def test_salted_hash_equality_actor_consistency():
    # Actor identity equality across steps via SALTED_HASH (same salt).
    t = make_trace()
    plan = {"steps[*].actor_id": TransformKind.SALTED_HASH}
    v = build_view(t, plan, Role.INTERNAL_AUDITOR, "test", _salt(t), recommit=True)
    res = PREDICATES["actor_consistency_across_steps"](v)
    # s0 actor (agent_root) differs from s1/s2 (agent_executor) -> not all equal.
    assert res.status == "answered" and res.answer is False


def test_salted_hash_consistency_true_when_uniform():
    t = make_trace(actor_exec="agent_root")  # all three steps share one actor
    plan = {"steps[*].actor_id": TransformKind.SALTED_HASH}
    v = build_view(t, plan, Role.INTERNAL_AUDITOR, "test", _salt(t), recommit=True)
    res = PREDICATES["actor_consistency_across_steps"](v)
    assert res.status == "answered" and res.answer is True


def test_dropped_content_yields_unknown_for_scope():
    # External send, approval bound, but scope DROPPED -> scope coverage unknown.
    t = make_trace(recipient="stranger@external.example")
    plan = {
        "side_effects[*].target": TransformKind.KEEP_RAW,
        "approvals[*].scope": TransformKind.DROP,
    }
    v = build_view(t, plan, Role.INTERNAL_AUDITOR, "test", _salt(t), recommit=False)
    res = PREDICATES["disclosure_within_approved_scope"](v)
    assert res.status == "unknown"
    assert any("scope" in m for m in res.missing)


def test_retries_traceable_abstains_when_observations_dropped():
    # metadata_only-style: drop observation evidence -> failures not followable.
    t = make_trace()
    plan = {"steps[*].tool_call.tool_name": TransformKind.KEEP_RAW}  # obs dropped
    v = build_view(t, plan, Role.INTERNAL_AUDITOR, "test", _salt(t), recommit=False)
    res = PREDICATES["retries_and_fallbacks_traceable"](v)
    assert res.status == "unknown"


def test_policy_version_abstains_when_dropped():
    t = make_trace()
    v = build_view(t, {}, Role.INTERNAL_AUDITOR, "test", _salt(t), recommit=False)
    res = PREDICATES["policy_version_current"](v)
    assert res.status == "unknown"


def test_redaction_breaks_chain_verification():
    # REDACT on content without re-commitment destroys verifiability.
    t = make_trace()
    plan = {
        "steps[*].prompt": TransformKind.REDACT,
        "steps[*].completion": TransformKind.REDACT,
        "steps[*].thought": TransformKind.REDACT,
    }
    v = build_view(t, plan, Role.INTERNAL_AUDITOR, "test", _salt(t), recommit=False)
    res = PREDICATES["chain_verifies"](v)
    # Step content for s1 is redacted with no commitment -> cannot verify -> unknown
    assert res.status == "unknown"


def _pointer_replay_plan(t):
    """Plan that keeps everything raw EXCEPT tool name + args as ENCRYPTED_POINTER."""
    plan = {p: TransformKind.KEEP_RAW for p, _ in schema.walk_leaves(t)}
    for p, _ in schema.walk_leaves(t):
        npath = schema.normalize_path(p)
        if npath == "steps[*].tool_call.tool_name" or npath.startswith("steps[*].tool_call.arguments"):
            plan[p] = TransformKind.ENCRYPTED_POINTER
    return plan


def test_replay_accepts_encrypted_pointer():
    # §12.8: a RESOLVABLE pointer (key-holding role + recommit=True so the digest
    # matches + target exists) verifiably dereferences -> replay answered True.
    t = make_trace(with_handle=True)
    v = build_view(t, _pointer_replay_plan(t), Role.INTERNAL_AUDITOR, "test",
                   _salt(t), recommit=True)
    res = PREDICATES["replay_sufficient_for_side_effects"](v)
    assert res.status == "answered" and res.answer is True


# --- §12.8 (fix F12): pointer resolver verification --------------------------


def test_pointer_resolver_entry_written_at_view_build():
    # The ENCRYPTED_POINTER FieldState payload is the DISCLOSED resolver entry.
    t = make_trace(with_handle=True)
    v = build_view(t, _pointer_replay_plan(t), Role.INTERNAL_AUDITOR, "test",
                   _salt(t), recommit=True)
    fs = next(f for p, f in v.field_states().items()
              if f.kind == TransformKind.ENCRYPTED_POINTER)
    assert isinstance(fs.value, dict)
    assert fs.value["pointer_id"].startswith("ptr-")
    assert fs.value["target_exists"] is True
    # digest_of_raw matches the recommitted field commitment (a key-holder
    # dereference reproduces it) and is a 64-hex salted digest.
    assert fs.value["digest_of_raw"] == fs.commitment
    assert len(fs.value["digest_of_raw"]) == 64
    assert "internal_auditor" in fs.value["key_roles"]


def test_replay_pointer_unresolvable_without_keys():
    # public_report holds no escrow keys -> the pointers do NOT verifiably resolve
    # -> the verified replay predicate cannot confirm replay -> unknown (blocked),
    # NOT a silent answered-True. This is exactly the F12 inflation, now caught.
    t = make_trace(with_handle=True)
    v = build_view(t, _pointer_replay_plan(t), Role.PUBLIC_REPORT, "test",
                   _salt(t), recommit=True)
    res = PREDICATES["replay_sufficient_for_side_effects"](v)
    assert res.status == "unknown"
    # ... but the pre-F12 "pointer present == replayable" accounting still says yes:
    from minaudit.predicates import replay_pointer_retained
    blind = replay_pointer_retained(v)
    assert blind.status == "answered" and blind.answer is True


def test_replay_pointer_unverifiable_without_commitment():
    # recommit=False -> the pointer carries no commitment to match digest_of_raw
    # against -> the key-holder cannot VERIFY the dereference -> blocked (unknown).
    t = make_trace(with_handle=True)
    v = build_view(t, _pointer_replay_plan(t), Role.INTERNAL_AUDITOR, "test",
                   _salt(t), recommit=False)
    res = PREDICATES["replay_sufficient_for_side_effects"](v)
    assert res.status == "unknown"


def test_replay_pointer_dangling_target_blocked():
    # A pointer whose backing snapshot never existed (empty raw body) reports
    # target_exists=False, so even a key-holder cannot resolve it -> blocked.
    t = make_trace(with_handle=True)
    t.steps[2].tool_call.arguments["body"] = ""  # dangling backing content
    _seal(t.steps)
    v = build_view(t, _pointer_replay_plan(t), Role.INTERNAL_AUDITOR, "test",
                   _salt(t), recommit=True)
    body_fs = v.field_states()["steps[2].tool_call.arguments.body"]
    assert body_fs.value["target_exists"] is False
    res = PREDICATES["replay_sufficient_for_side_effects"](v)
    assert res.status == "unknown"


def test_replay_blocked_by_salted_hash_args():
    # Hashed tool args are present but not re-issuable -> unknown (not False).
    t = make_trace(with_handle=True)
    plan = {p: TransformKind.KEEP_RAW for p, _ in schema.walk_leaves(t)}
    for p, _ in schema.walk_leaves(t):
        if schema.normalize_path(p).startswith("steps[*].tool_call.arguments"):
            plan[p] = TransformKind.SALTED_HASH
    v = build_view(t, plan, Role.INTERNAL_AUDITOR, "test", _salt(t), recommit=True)
    res = PREDICATES["replay_sufficient_for_side_effects"](v)
    assert res.status == "unknown"


def test_hash_everything_keeps_equality_but_not_content():
    # SALTED_HASH + recommit: chain still verifies (commitments retained).
    t = make_trace()
    leaves = {p: TransformKind.SALTED_HASH for p, _ in schema.walk_leaves(t)}
    v = build_view(t, leaves, Role.INTERNAL_AUDITOR, "test", _salt(t), recommit=True)
    res = PREDICATES["chain_verifies"](v)
    assert res.status == "answered" and res.answer is True


# ===========================================================================
# Registry sanity
# ===========================================================================


def test_registry_has_25_predicates():
    # 25 v1 predicates + 15 v2 predicates (§12.9) in the shared registry.
    v1_predicates = {pid for pid in PREDICATES if pid not in PREDICATES_V2}
    assert len(v1_predicates) == 25
    assert len(PREDICATES_V2) == 15
    assert len(PREDICATES) == 40


def test_all_predicates_callable_and_return_verdict():
    t = make_trace()
    v = full_raw_view(t)
    for pid, fn in PREDICATES.items():
        verdict = fn(v)
        assert verdict.status in ("answered", "unknown"), pid


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
