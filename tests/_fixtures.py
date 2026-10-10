"""Shared hand-built trace fixtures for the view and transform tests.

NOT a test module. Builds small, fully-specified RawTraces with a valid
hash chain (via schema.step_content_hash + previous_hash linking) so tests can
exercise views / commitments / exposure deterministically. No GroundTruth is
constructed here (firewall) — tampering is simulated by mutating a stored leaf
without recomputing integrity_hash, exactly as the generator does.
"""

from __future__ import annotations

import copy

from minaudit import schema
from minaudit.schema import (
    Approval,
    Observation,
    RawTrace,
    RetrievedDoc,
    SideEffect,
    Step,
    StepKind,
    ToolCall,
)


def _link_chain(steps: list[Step]) -> None:
    """Compute integrity_hash for each step and link previous_hash in order."""
    prev = ""
    for step in steps:
        step.previous_hash = prev
        step.integrity_hash = schema.step_content_hash(step)
        prev = step.integrity_hash


def build_cs_trace() -> RawTrace:
    """A customer_support trace: retrieve policy, draft+send email, with an
    approval and a side effect. Realistic synthetic values, no real PII."""
    steps = [
        Step(
            step_id="s0",
            sequence_number=0,
            timestamp="2026-01-02T10:00:00Z",
            actor_id="agent_root",
            kind=StepKind.RETRIEVAL,
            retrieved_docs=[
                RetrievedDoc(
                    source_id="kb://support/refund-policy-2026",
                    content="Refunds are available within 30 days of purchase.",
                    relevance_score=0.93,
                    authorized_source=True,
                ),
                RetrievedDoc(
                    source_id="web://random-blog/opinions",
                    content="Some unrelated blog post about refunds.",
                    relevance_score=0.41,
                    authorized_source=False,
                ),
            ],
        ),
        Step(
            step_id="s1",
            sequence_number=1,
            timestamp="2026-01-02T10:00:05Z",
            actor_id="agent_drafter",
            kind=StepKind.LLM_MESSAGE,
            prompt="Draft a reply to the customer about order ORDER-48213.",
            completion="Dear customer, your refund for order ORDER-48213 is approved.",
            thought="The policy permits a refund within 30 days; this qualifies.",
        ),
        Step(
            step_id="s2",
            sequence_number=2,
            timestamp="2026-01-02T10:00:09Z",
            actor_id="agent_drafter",
            kind=StepKind.TOOL_CALL,
            tool_call=ToolCall(
                tool_name="email",
                function="send",
                arguments={
                    "recipient": "customer@support.company.com",
                    "subject": "Your refund",
                    "amount": 4250,
                },
            ),
            observation=Observation(
                raw_output='{"ok": true, "message_id": "MSG-99021"}',
                duration_ms=120,
            ),
            approval_ref="ap0",
        ),
    ]
    _link_chain(steps)

    return RawTrace(
        trace_id="cs-0001",
        workflow="customer_support",
        user_goal="Resolve a refund request for the customer.",
        user_id="cust_88421",
        agent_ids=["agent_root", "agent_drafter"],
        delegation_chain=["cust_88421", "agent_root", "agent_drafter"],
        policy_id="cs-policy",
        policy_version="cs-policy-v3",
        model_version="model-2026.01",
        tool_versions={"email": "1.4.0"},
        steps=steps,
        side_effects=[
            SideEffect(
                side_effect_id="se0",
                step_id="s2",
                kind="email_sent",
                target="customer@support.company.com",
                payload="Dear customer, your refund for order ORDER-48213 is approved.",
                status="committed",
                rollback_handle=None,
            )
        ],
        approvals=[
            Approval(
                approval_id="ap0",
                step_id="s2",
                approver_id="supervisor_7",
                decision="approved",
                scope="external email send to customer",
                timestamp="2026-01-02T09:59:00Z",
            )
        ],
        final_output="Refund approved and customer notified.",
        created_at="2026-01-02T10:00:00Z",
    )


def mutate_leaf(trace: RawTrace, path: str, new_value) -> RawTrace:
    """Return a deep copy of ``trace`` with one leaf mutated and integrity
    hashes LEFT UNCHANGED (simulating post-hoc tampering)."""
    t = copy.deepcopy(trace)
    tokens = _tokens(path)
    _set_by_tokens(t, tokens, new_value)
    return t


def _tokens(path: str) -> list:
    import re

    out: list = []
    for tok in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        out.append(int(tok[1:-1]) if tok.startswith("[") else tok)
    return out


def _set_by_tokens(obj, tokens: list, value) -> None:
    cur = obj
    for tok in tokens[:-1]:
        if isinstance(tok, int):
            cur = cur[tok]
        elif isinstance(cur, dict):
            cur = cur[tok]
        else:
            cur = getattr(cur, tok)
    last = tokens[-1]
    if isinstance(last, int):
        cur[last] = value
    elif isinstance(cur, dict):
        cur[last] = value
    else:
        setattr(cur, last, value)
