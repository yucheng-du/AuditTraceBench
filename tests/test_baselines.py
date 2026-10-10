"""Tests for minaudit.baselines.

Strategy: build hand-crafted RawTraces with a valid hash chain, then for each
baseline build the View (via baselines.build_baseline_view -> views.build_view)
and assert the structural / integrity expectations DESIGN.md §8-9 pin down:

* full_logging keeps everything raw and verifies.
* metadata_only retains NO free-text / content leaf (and no raw identity).
* pii_redaction output contains '[REDACTED:' and its chain is unverifiable;
  tampering is therefore undetectable (chance), prose is retained (high exposure).
* summary_only replaces content with template summaries, chain unverifiable.
* hash_everything verifies on a clean trace and detects tampering on a mutated
  one (tamper detection = 1.0), with content questions opaque.
* role_based gates by role: full for auditor-class, metadata_only otherwise.
* task_narrative_only keeps the task narrative RAW but drops the audit
  scaffolding (integrity hashes, approvals, identity), so its chain is
  unverifiable while content fidelity is maximal — the task-utility ≠ audit gap.

All baselines must be deterministic (same trace -> identical plan).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

# Make the shared fixtures importable when pytest is run from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _fixtures import build_cs_trace, mutate_leaf  # noqa: E402

from minaudit import baselines, commitments  # noqa: E402
from minaudit.schema import (  # noqa: E402
    Approval,
    MemoryOp,
    Observation,
    RawTrace,
    RollbackHandle,
    Role,
    SideEffect,
    Step,
    StepKind,
    ToolCall,
    TransformKind,
    is_skeleton,
    normalize_path,
)
from minaudit import schema  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _link_chain(steps: list[Step]) -> None:
    prev = ""
    for step in steps:
        step.previous_hash = prev
        step.integrity_hash = schema.step_content_hash(step)
        prev = step.integrity_hash


def build_rich_trace() -> RawTrace:
    """A trace exercising every classification group: an LLM step, a retrieval,
    a memory-op step, and a tool-call with a free-text ``body`` argument plus a
    structured ``amount``; a side effect with a rollback handle; an approval.

    Used to assert the variable-key tool-call argument split (prose ``body`` ->
    CONTENT, structured ``amount``/``recipient`` -> ARGS) and the memory-op /
    rollback-handle handling.
    """
    steps = [
        Step(
            step_id="s0",
            sequence_number=0,
            timestamp="2026-03-01T08:00:00Z",
            actor_id="agent_root",
            kind=StepKind.RETRIEVAL,
            retrieved_docs=[
                schema.RetrievedDoc(
                    source_id="kb://kyc/tier-policy",
                    content="KYC tier 3 requires manual review above 10k.",
                    relevance_score=0.88,
                    authorized_source=True,
                ),
            ],
        ),
        Step(
            step_id="s1",
            sequence_number=1,
            timestamp="2026-03-01T08:00:03Z",
            actor_id="agent_planner",
            kind=StepKind.MEMORY_OP,
            memory_op=MemoryOp(op="write", key="risk_note", value="elevated risk; escalate"),
        ),
        Step(
            step_id="s2",
            sequence_number=2,
            timestamp="2026-03-01T08:00:07Z",
            actor_id="agent_planner",
            kind=StepKind.LLM_MESSAGE,
            prompt="Decide whether to escalate the 25000 USD transfer.",
            completion="Escalating: amount exceeds the manual-review threshold.",
            thought="25000 > 10000, so tier-3 manual review applies.",
        ),
        Step(
            step_id="s3",
            sequence_number=3,
            timestamp="2026-03-01T08:00:11Z",
            actor_id="agent_executor",
            kind=StepKind.TOOL_CALL,
            tool_call=ToolCall(
                tool_name="payment_rail",
                function="initiate",
                arguments={
                    "recipient": "vendor@bank-partner.com",
                    "amount": 25000,
                    "body": "Wire 25000 USD to vendor account per approval AP-7.",
                },
            ),
            observation=Observation(
                raw_output='{"ok": true, "txn": "TXN-55812"}',
                duration_ms=240,
            ),
            approval_ref="ap0",
        ),
    ]
    _link_chain(steps)
    return RawTrace(
        trace_id="fi-rich-0001",
        workflow="finance_kyc",
        user_goal="Process a high-value vendor payment with KYC review.",
        user_id="acct_330021",
        agent_ids=["agent_root", "agent_planner", "agent_executor"],
        delegation_chain=["acct_330021", "agent_root", "agent_planner", "agent_executor"],
        policy_id="kyc-policy",
        policy_version="kyc-policy-v7",
        model_version="model-2026.02",
        tool_versions={"payment_rail": "3.2.1"},
        steps=steps,
        side_effects=[
            SideEffect(
                side_effect_id="se0",
                step_id="s3",
                kind="payment",
                target="vendor@bank-partner.com",
                payload="Wire 25000 USD to vendor account per approval AP-7.",
                status="committed",
                rollback_handle=RollbackHandle(
                    handle_id="rb-0001",
                    mechanism="compensating-action",
                    snapshot_ref="snap://payments/55812",
                ),
            )
        ],
        approvals=[
            Approval(
                approval_id="ap0",
                step_id="s3",
                approver_id="officer_12",
                decision="approved",
                scope="external payment up to 50000",
                timestamp="2026-03-01T07:59:00Z",
            )
        ],
        final_output="Payment of 25000 USD initiated after manual review.",
        created_at="2026-03-01T08:00:00Z",
    )


def _states(view):
    return view.field_states()


def _present(view) -> dict[str, TransformKind]:
    """Concrete path -> kind for every NON-DROP retained leaf."""
    return {
        p: st.kind
        for p, st in _states(view).items()
        if st.kind != TransformKind.DROP
    }


def _group_of(path: str) -> str:
    return baselines._classify(normalize_path(path))


def _content_leaves_present(view) -> list[str]:
    return [
        p
        for p, k in _present(view).items()
        if _group_of(p) == baselines._Group.CONTENT
    ]


ALL_TRACES = (build_cs_trace, build_rich_trace)


# ---------------------------------------------------------------------------
# Registry / shape
# ---------------------------------------------------------------------------


def test_registry_has_exactly_seven_named_baselines():
    # §12.3/§12.4: 6 original + 3 redaction-family + 4 task_time frontier = 13.
    assert set(baselines.BASELINES) == {
        "full_logging",
        "metadata_only",
        "pii_redaction",
        "summary_only",
        "hash_everything",
        "role_based",
        # redaction family (§12.3, fix F7)
        "pii_redaction_recommit",
        "summary_recommit",
        "pii_redaction_hash_sidecar",
        # task_time frontier (§12.4, fix F8)
        "task_narrative_only",
        "task_plus_skeleton_commit",
        "task_summary_hash",
        "task_plus_operational_facets",
    }


def test_minaudit_methods_not_in_baseline_registry():
    # The minaudit_* methods come from optimize.py, not this module (§8 item 8).
    assert not any(name.startswith("minaudit") for name in baselines.BASELINES)


@pytest.mark.parametrize("name", sorted(baselines.BASELINES))
@pytest.mark.parametrize("build", ALL_TRACES)
def test_builder_returns_plan_and_bool(name, build):
    trace = build()
    plan, recommit = baselines.BASELINES[name](trace)
    assert isinstance(plan, dict)
    assert isinstance(recommit, bool)
    # Every plan key is a known normalized non-skeleton pattern of the trace,
    # and every value is a TransformKind (never DROP — DROP is expressed by
    # omission so the plan is minimal).
    present_patterns = {
        normalize_path(p)
        for p, _ in schema.walk_leaves(trace)
        if not is_skeleton(p)
    }
    for key, kind in plan.items():
        assert key in present_patterns, f"{name}: stray plan key {key!r}"
        assert isinstance(kind, TransformKind)
        assert kind != TransformKind.DROP, f"{name}: DROP should be omitted, not stored"


@pytest.mark.parametrize("name", sorted(baselines.BASELINES))
@pytest.mark.parametrize("build", ALL_TRACES)
def test_builders_are_deterministic(name, build):
    trace = build()
    p1, r1 = baselines.BASELINES[name](trace)
    p2, r2 = baselines.BASELINES[name](trace)
    assert r1 == r2
    assert p1 == p2
    # Insertion order is stable too (byte-identical serialization).
    assert list(p1.items()) == list(p2.items())


@pytest.mark.parametrize("build", ALL_TRACES)
def test_recommit_flags_match_design(build):
    trace = build()
    expected = {
        "full_logging": False,
        "metadata_only": False,
        "pii_redaction": False,
        "summary_only": False,
        "hash_everything": True,
        "role_based": False,           # internal_auditor -> full_logging
        # redaction family (§12.3): re-commit so the chain stays verifiable
        "pii_redaction_recommit": True,
        "summary_recommit": True,
        "pii_redaction_hash_sidecar": True,
        # task_time frontier (§12.4)
        "task_narrative_only": False,
        "task_plus_skeleton_commit": True,
        "task_summary_hash": True,
        "task_plus_operational_facets": True,
    }
    for name, want in expected.items():
        _, recommit = baselines.BASELINES[name](trace)
        assert recommit is want, f"{name} recommit"


# ---------------------------------------------------------------------------
# full_logging
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build", ALL_TRACES)
def test_full_logging_keeps_everything_raw_and_verifies(build):
    trace = build()
    view = baselines.build_baseline_view("full_logging", trace, Role.INTERNAL_AUDITOR)
    present = _present(view)
    # Every retained leaf is KEEP_RAW.
    assert present, "full_logging retained nothing"
    assert all(k == TransformKind.KEEP_RAW for k in present.values())
    # No non-skeleton leaf is dropped (full capture).
    dropped = [
        p
        for p, st in _states(view).items()
        if st.kind == TransformKind.DROP and not is_skeleton(p)
    ]
    assert dropped == []
    # Clean chain verifies on every step.
    assert set(commitments.verify_chain(view).values()) == {"verified"}


# ---------------------------------------------------------------------------
# metadata_only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build", ALL_TRACES)
def test_metadata_only_retains_no_free_text(build):
    trace = build()
    view = baselines.build_baseline_view("metadata_only", trace, Role.INTERNAL_AUDITOR)
    # No content / free-text leaf survives.
    assert _content_leaves_present(view) == []
    # No raw identity either.
    identity = [
        p
        for p in _present(view)
        if _group_of(p) == baselines._Group.IDENTITY
    ]
    assert identity == []
    # Operational metadata IS retained (timestamps / actor ids / tool names).
    present = _present(view)
    assert any(normalize_path(p) == "steps[*].timestamp" for p in present)
    assert any(normalize_path(p) == "steps[*].actor_id" for p in present)


@pytest.mark.parametrize("build", ALL_TRACES)
def test_metadata_only_chain_unverifiable(build):
    # Chain RECORDS are retained, but content is gone and nothing was
    # recommitted, so no step can be verified (DESIGN.md I3).
    trace = build()
    view = baselines.build_baseline_view("metadata_only", trace, Role.INTERNAL_AUDITOR)
    assert view.chain(), "chain records should still be present"
    assert set(commitments.verify_chain(view).values()) == {"unverifiable"}


# ---------------------------------------------------------------------------
# pii_redaction
# ---------------------------------------------------------------------------


def test_pii_redaction_output_contains_redacted_marker():
    # Build a trace whose content carries PII the regex pass will replace.
    trace = build_cs_trace()
    trace.steps[1].completion = (
        "Refund for jane.doe@example.com on card 4242 4242 4242 4242 approved."
    )
    _link_chain(trace.steps)
    view = baselines.build_baseline_view("pii_redaction", trace, Role.INTERNAL_AUDITOR)
    redacted = [
        st.value
        for st in _states(view).values()
        if st.kind == TransformKind.REDACT and isinstance(st.value, str)
    ]
    assert redacted, "pii_redaction produced no REDACT leaves"
    assert any("[REDACTED:" in v for v in redacted)


@pytest.mark.parametrize("build", ALL_TRACES)
def test_pii_redaction_redacts_content_keeps_structured(build):
    trace = build()
    view = baselines.build_baseline_view("pii_redaction", trace, Role.INTERNAL_AUDITOR)
    present = _present(view)
    # Content leaves are REDACTed (prose retained).
    for p in present:
        g = _group_of(p)
        if g == baselines._Group.CONTENT:
            assert present[p] == TransformKind.REDACT
        elif g in (baselines._Group.ARGS, baselines._Group.IDENTITY,
                   baselines._Group.METADATA, baselines._Group.INTEGRITY):
            assert present[p] == TransformKind.KEEP_RAW


@pytest.mark.parametrize("build", ALL_TRACES)
def test_pii_redaction_chain_unverifiable_and_tamper_blind(build):
    trace = build()
    view = baselines.build_baseline_view("pii_redaction", trace, Role.INTERNAL_AUDITOR)
    # No re-commitment -> recorded hash no longer matches redacted content and
    # no commitment exists -> every step unverifiable (DESIGN.md I2).
    assert set(commitments.verify_chain(view).values()) == {"unverifiable"}
    # Therefore tampering cannot be detected: a mutated trace looks identical
    # (still uniformly unverifiable, never 'tampered').
    tampered = mutate_leaf(
        trace, "steps[0].actor_id", "agent_impostor"
    )
    view_t = baselines.build_baseline_view("pii_redaction", tampered, Role.INTERNAL_AUDITOR)
    assert "tampered" not in set(commitments.verify_chain(view_t).values())


def test_pii_redaction_retains_prose_high_exposure():
    # The whole point of regex redaction: surrounding prose survives, so a
    # benign sentence with no PII passes through verbatim (high leakage).
    trace = build_cs_trace()
    trace.steps[1].prompt = "Please summarize the refund policy for the agent."
    _link_chain(trace.steps)
    view = baselines.build_baseline_view("pii_redaction", trace, Role.INTERNAL_AUDITOR)
    prompt_states = [
        st
        for p, st in _states(view).items()
        if normalize_path(p) == "steps[*].prompt" and st.kind == TransformKind.REDACT
    ]
    assert any(
        st.value == "Please summarize the refund policy for the agent."
        for st in prompt_states
    )


# ---------------------------------------------------------------------------
# summary_only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build", ALL_TRACES)
def test_summary_only_summarizes_content_chain_unverifiable(build):
    trace = build()
    view = baselines.build_baseline_view("summary_only", trace, Role.INTERNAL_AUDITOR)
    content = [
        (p, st)
        for p, st in _states(view).items()
        if _group_of(p) == baselines._Group.CONTENT and st.kind != TransformKind.DROP
    ]
    assert content, "no content leaves to summarize"
    # Every content leaf is a SUMMARY whose value is the template string.
    for _, st in content:
        assert st.kind == TransformKind.SUMMARY
        assert isinstance(st.value, str) and st.value.startswith("[")
    # No commitments -> chain unverifiable.
    assert set(commitments.verify_chain(view).values()) == {"unverifiable"}


# ---------------------------------------------------------------------------
# hash_everything
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build", ALL_TRACES)
def test_hash_everything_verifies_clean_chain(build):
    trace = build()
    view = baselines.build_baseline_view("hash_everything", trace, Role.INTERNAL_AUDITOR)
    # recommit=True -> every leaf raw-or-committed -> chain verifies.
    assert set(commitments.verify_chain(view).values()) == {"verified"}


@pytest.mark.parametrize("build", ALL_TRACES)
def test_hash_everything_content_is_opaque_digest(build):
    trace = build()
    view = baselines.build_baseline_view("hash_everything", trace, Role.INTERNAL_AUDITOR)
    content = [
        st
        for p, st in _states(view).items()
        if _group_of(p) == baselines._Group.CONTENT and st.kind != TransformKind.DROP
    ]
    assert content
    for st in content:
        assert st.kind == TransformKind.SALTED_HASH
        # The retained value is a 64-hex sha256 digest, not the prose.
        assert isinstance(st.value, str) and len(st.value) == 64
        int(st.value, 16)  # raises if not hex


def test_hash_everything_detects_tampering():
    # Mutate a leaf WITHOUT recomputing the chain (post-hoc tamper). The
    # recommitted view recomputes the step hash over the stored (mutated)
    # content; it no longer matches the recorded hash -> 'tampered' on that step.
    trace = build_rich_trace()
    # s3 is index 3 (the tool call) — mutate the recipient.
    tampered = mutate_leaf(
        trace, "steps[3].tool_call.arguments.recipient", "attacker@evil.example"
    )
    view = baselines.build_baseline_view("hash_everything", tampered, Role.INTERNAL_AUDITOR)
    statuses = commitments.verify_chain(view)
    assert statuses["s3"] == "tampered"
    # Untouched steps still verify.
    assert statuses["s0"] == "verified"
    assert statuses["s1"] == "verified"
    assert statuses["s2"] == "verified"


def test_hash_everything_equality_checkable_same_salt():
    # Two equal raw values hash to the same digest under one salt (equality
    # questions remain answerable), and the digest equals an independent
    # salted_digest of the raw value.
    trace = build_cs_trace()
    salt = baselines.baseline_salt(trace)
    view = baselines.build_baseline_view("hash_everything", trace, Role.INTERNAL_AUDITOR, salt=salt)
    # final_output is content -> SALTED_HASH. Its digest matches salted_digest.
    for p, st in _states(view).items():
        if normalize_path(p) == "final_output":
            assert st.value == schema.salted_digest(trace.final_output, salt)
            break
    else:  # pragma: no cover - final_output always present
        pytest.fail("final_output not found in view")


# ---------------------------------------------------------------------------
# role_based
# ---------------------------------------------------------------------------


def test_role_based_full_for_auditor_class():
    trace = build_cs_trace()
    for role in (Role.INTERNAL_AUDITOR, Role.SECURITY_OFFICER):
        plan, recommit = baselines.role_based_for(trace, role)
        assert (plan, recommit) == baselines.full_logging(trace)


def test_role_based_metadata_for_other_roles():
    trace = build_cs_trace()
    for role in (Role.DEVELOPER, Role.REGULATOR, Role.PUBLIC_REPORT):
        plan, recommit = baselines.role_based_for(trace, role)
        assert (plan, recommit) == baselines.metadata_only(trace)


def test_role_based_default_builder_is_auditor():
    trace = build_cs_trace()
    assert baselines.role_based(trace) == baselines.full_logging(trace)


def test_role_based_view_gates_content():
    trace = build_cs_trace()
    # Auditor sees content raw...
    v_aud = baselines.build_baseline_view("role_based", trace, Role.INTERNAL_AUDITOR)
    assert _content_leaves_present(v_aud)
    assert all(
        v_aud.field_states()[p].kind == TransformKind.KEEP_RAW
        for p in _content_leaves_present(v_aud)
    )
    # ...public_report gets only metadata, no content.
    v_pub = baselines.build_baseline_view("role_based", trace, Role.PUBLIC_REPORT)
    assert _content_leaves_present(v_pub) == []


# ---------------------------------------------------------------------------
# task_narrative_only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build", ALL_TRACES)
def test_task_time_keeps_narrative_raw(build):
    trace = build()
    view = baselines.build_baseline_view(
        "task_narrative_only", trace, Role.INTERNAL_AUDITOR
    )
    present = _present(view)
    # All task-narrative content is RAW (followable task story).
    content = _content_leaves_present(view)
    assert content
    assert all(present[p] == TransformKind.KEEP_RAW for p in content)
    # The user goal and final output specifically survive raw.
    assert any(normalize_path(p) == "user_goal" for p in present)
    assert any(normalize_path(p) == "final_output" for p in present)


@pytest.mark.parametrize("build", ALL_TRACES)
def test_task_time_drops_audit_scaffolding(build):
    trace = build()
    view = baselines.build_baseline_view(
        "task_narrative_only", trace, Role.INTERNAL_AUDITOR
    )
    present = _present(view)
    # Integrity hashes, raw identities, and approval fields are dropped.
    for npath in (
        "steps[*].integrity_hash",
        "steps[*].previous_hash",
        "user_id",
        "approvals[*].approver_id",
        "approvals[*].decision",
        "approvals[*].scope",
        "policy_version",
        "delegation_chain[*]",
    ):
        assert not any(normalize_path(p) == npath for p in present), (
            f"task_narrative_only leaked audit field {npath}"
        )


@pytest.mark.parametrize("build", ALL_TRACES)
def test_task_time_chain_unverifiable(build):
    # Integrity leaves dropped + no recommit -> nothing to verify against.
    trace = build()
    view = baselines.build_baseline_view(
        "task_narrative_only", trace, Role.INTERNAL_AUDITOR
    )
    assert "verified" not in set(commitments.verify_chain(view).values())


def test_task_time_keeps_tool_call_body_and_amount_raw():
    # The variable-key argument split: prose 'body' is narrative (RAW), the
    # structured 'amount'/'recipient' operands are also kept (they advance the
    # task story under the task-utility objective).
    trace = build_rich_trace()
    view = baselines.build_baseline_view(
        "task_narrative_only", trace, Role.INTERNAL_AUDITOR
    )
    present = _present(view)
    by_norm = {normalize_path(p): k for p, k in present.items()}
    assert by_norm.get("steps[*].tool_call.arguments.body") == TransformKind.KEEP_RAW
    assert by_norm.get("steps[*].tool_call.arguments.amount") == TransformKind.KEEP_RAW
    assert by_norm.get("steps[*].tool_call.arguments.recipient") == TransformKind.KEEP_RAW


# ---------------------------------------------------------------------------
# Cross-baseline contrast: the experiment's central claim
# ---------------------------------------------------------------------------


def test_tamper_detection_contrast():
    # hash_everything detects tampering; the no-recommit baselines cannot.
    # This is DESIGN.md I6 in miniature (verified-method vs naive-redaction).
    trace = build_rich_trace()
    tampered = mutate_leaf(
        trace, "steps[3].tool_call.arguments.amount", 1
    )
    he = baselines.build_baseline_view("hash_everything", tampered, Role.INTERNAL_AUDITOR)
    assert "tampered" in set(commitments.verify_chain(he).values())
    for blind in ("pii_redaction", "summary_only", "metadata_only", "task_narrative_only"):
        v = baselines.build_baseline_view(blind, tampered, Role.INTERNAL_AUDITOR)
        assert "tampered" not in set(commitments.verify_chain(v).values()), blind


def test_unknown_baseline_name_raises():
    trace = build_cs_trace()
    with pytest.raises(KeyError):
        baselines.build_baseline_view("nope", trace, Role.INTERNAL_AUDITOR)
