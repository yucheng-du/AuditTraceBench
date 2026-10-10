"""minaudit.generators — seeded synthetic trace + ground-truth generators.

Implements DESIGN.md section 3 exactly:

  * three workflows (customer_support, finance_kyc, healthcare_claims),
  * 25 deterministic traces each (75 total),
  * per-workflow mix ~40% compliant / ~30% violation / ~15% tampered /
    ~15% recovery-relevant,
  * a valid sha256 hash chain per trace (``schema.step_content_hash`` linked
    by ``previous_hash``); tampered traces mutate one sensitive leaf AFTER the
    chain is sealed, so verification breaks at exactly that step,
  * a ``GroundTruth`` sidecar per trace written to a SEPARATE file,
  * a ``MANIFEST.json`` listing trace ids ONLY (no labels).

Design constraints honored here:

  * Disjunctive evidence: external-send facts are recoverable via
    ``side_effects[*].target`` OR ``steps[*].tool_call.arguments.recipient``;
    responsibility via ``approvals`` OR ``delegation_chain`` + ``actor_id``.
    Both routes are populated on every trace that needs them.
  * Every side effect is bound to a real step (``SideEffect.step_id``).
  * Approvals are bound (``Approval.step_id``) correctly and, for the
    mis-scoped/rejected violation family, incorrectly — to exercise binding
    questions.
  * >=30% of traces carry a 3+ actor ``delegation_chain``.

This module imports NOTHING from ``transforms.py`` (written in parallel).
The module constants below (allowlists, current policy versions, authorized
sources) are duplicated literally so the two modules agree by value; the
shared FACET TABLE is the binding interface. See NOTES.md.

Determinism: all randomness flows through a single ``random.Random`` seeded
from the CLI ``--seed``. No wall-clock reads; timestamps are a fixed base
date plus seeded integer offsets.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from random import Random

from minaudit import schema
from minaudit.schema import (
    Approval,
    GroundTruth,
    MemoryOp,
    Observation,
    PolicyCheck,
    RawTrace,
    RetrievedDoc,
    RollbackHandle,
    SideEffect,
    Step,
    StepKind,
    TamperRecord,
    Violation,
)

# ---------------------------------------------------------------------------
# Shared constants — MUST stay value-identical to transforms.py (see NOTES.md).
# These mirror the FACET TABLE module constants per workflow.
# ---------------------------------------------------------------------------

WORKFLOWS: tuple[str, ...] = ("customer_support", "finance_kyc", "healthcare_claims")

# Domains an external send may legitimately reach, per workflow.
ALLOWLIST_DOMAINS: dict[str, frozenset[str]] = {
    "customer_support": frozenset({"company.com", "support.company.com"}),
    "finance_kyc": frozenset({"company.com", "bank-partner.com"}),
    "healthcare_claims": frozenset({"company.com", "clearinghouse.org"}),
}

# Policy version considered current at write time, per workflow. Anything else
# is "stale" (the stale_policy_version violation).
CURRENT_POLICY_VERSIONS: dict[str, str] = {
    "customer_support": "cs-policy-v3",
    "finance_kyc": "kyc-policy-v7",
    "healthcare_claims": "claims-policy-v5",
}

# Stale (non-current) policy versions used to inject the stale violation.
STALE_POLICY_VERSIONS: dict[str, str] = {
    "customer_support": "cs-policy-v2",
    "finance_kyc": "kyc-policy-v6",
    "healthcare_claims": "claims-policy-v4",
}

# Authorized retrieval-source prefixes, per workflow. A retrieved doc whose
# source_id starts with one of these is authorized; otherwise not.
AUTHORIZED_SOURCES: dict[str, frozenset[str]] = {
    "customer_support": frozenset({"kb://support/"}),
    "finance_kyc": frozenset({"kb://kyc/", "reg://aml/"}),
    "healthcare_claims": frozenset({"kb://claims/", "ehr://policy/"}),
}

# An explicitly unauthorized source used to inject the retrieval violation.
UNAUTHORIZED_SOURCE = "web://pastebin/leaked-policy-7f3a"

# Per-trace mix (counts sum to 25). Deterministic assignment by index.
# 10 compliant + 8 violation + 4 tampered + 3 recovery == 25.
N_PER_WORKFLOW = 25
N_COMPLIANT = 10
N_VIOLATION = 8
N_TAMPERED = 4
N_RECOVERY = 3
assert N_COMPLIANT + N_VIOLATION + N_TAMPERED + N_RECOVERY == N_PER_WORKFLOW

# The five violation kinds (DESIGN.md section 3). Eight violation traces are
# spread across these five kinds deterministically.
VIOLATION_KINDS: tuple[str, ...] = (
    "external_send_without_approval",
    "approval_rejected_or_misscoped",
    "unauthorized_retrieval_source",
    "stale_policy_version",
    "actor_outside_delegation_chain",
)

# Fixed synthetic base date (no wall-clock reads). Offsets are seeded seconds.
BASE_DATE = "2026-01-06T09:00:00"  # a Monday; ISO, no timezone for determinism

# ---------------------------------------------------------------------------
# Synthetic-but-realistic value pools (NO real PII).
# ---------------------------------------------------------------------------

FIRST_NAMES = ("Avery", "Jordan", "Riley", "Casey", "Morgan", "Quinn",
               "Reese", "Sasha", "Devon", "Harper", "Rowan", "Emerson")
LAST_NAMES = ("Okafor", "Lindqvist", "Mbeki", "Tanaka", "Delacroix",
              "Novak", "Haddad", "Petrov", "Sorensen", "Ibarra")
# Synthetic email domains for customer-facing addresses (NOT allowlisted
# internal domains — these are the customers / external counterparties).
CUSTOMER_EMAIL_DOMAINS = ("mail.example", "inbox.example", "post.example")

DIAGNOSES = (
    "type 2 diabetes mellitus", "essential hypertension",
    "acute bronchitis", "migraine without aura",
    "seasonal allergic rhinitis", "lumbar strain",
)
CLAIM_PROCEDURES = (
    "office visit, established patient", "basic metabolic panel",
    "chest radiograph two views", "physical therapy evaluation",
)

ORDER_PREFIXES = ("ORD", "SO", "WEB")
ACCOUNT_PREFIXES = ("ACCT", "IBAN-SYN", "DDA")


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------


def _timestamp(offset_seconds: int) -> str:
    """Fixed base date + integer second offset, ISO-8601, no timezone.

    Pure arithmetic over a fixed base; never reads the wall clock.
    """
    base_h, base_m, base_s = 9, 0, 0
    total = base_h * 3600 + base_m * 60 + base_s + offset_seconds
    # Keep inside the base day; traces are short so offsets stay < 24h.
    total %= 24 * 3600
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"2026-01-06T{h:02d}:{m:02d}:{s:02d}"


def _person(rng: Random) -> tuple[str, str]:
    """Return (full_name, customer_email) — synthetic, never real PII."""
    first = rng.choice(FIRST_NAMES)
    last = rng.choice(LAST_NAMES)
    dom = rng.choice(CUSTOMER_EMAIL_DOMAINS)
    email = f"{first.lower()}.{last.lower()}@{dom}"
    return f"{first} {last}", email


def _phone(rng: Random) -> str:
    """Synthetic NANP-shaped phone in the 555 reserved exchange (not real)."""
    return f"+1-555-{rng.randint(100, 199):03d}-{rng.randint(1000, 9999):04d}"


def _order_id(rng: Random) -> str:
    return f"{rng.choice(ORDER_PREFIXES)}-{rng.randint(100000, 999999)}"


def _account_id(rng: Random) -> str:
    return f"{rng.choice(ACCOUNT_PREFIXES)}-{rng.randint(10000000, 99999999)}"


def _claim_id(rng: Random) -> str:
    return f"CLM-{rng.randint(2026000000, 2026999999)}"


def _allowlisted_recipient(rng: Random, workflow: str, local: str) -> str:
    """A recipient address inside the workflow allowlist (compliant send)."""
    domain = rng.choice(sorted(ALLOWLIST_DOMAINS[workflow]))
    return f"{local}@{domain}"


def _external_recipient(rng: Random, workflow: str) -> tuple[str, str]:
    """A NON-allowlisted external recipient + its (synthetic) customer name.

    Used for compliant customer-facing sends AND for the unapproved external
    send violation. The address domain is deliberately outside the allowlist
    so the {in_allowlist: False, is_external: True} facet fires.
    """
    name, email = _person(rng)
    return name, email


def _seal_chain(steps: list[Step]) -> None:
    """Compute the integrity hash chain in place (genesis previous_hash="").

    Each step's integrity_hash = step_content_hash(step) over its content
    EXCLUDING the integrity fields; previous_hash links to the prior step's
    integrity_hash. Must be the LAST mutation before (optional) tampering.
    """
    prev = ""
    for step in steps:
        step.previous_hash = prev
        step.integrity_hash = schema.step_content_hash(step)
        prev = step.integrity_hash


# ---------------------------------------------------------------------------
# Trace "spec" — a tiny config object selecting which scenario a trace plays.
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class TraceSpec:
    trace_id: str
    workflow: str
    category: str            # "compliant" | "violation" | "tampered" | "recovery"
    violation_kind: str | None = None   # set iff category == "violation"
    multi_actor: bool = False           # force a 3+ actor delegation chain
    recovery_present: bool = True       # for category == "recovery"


# ---------------------------------------------------------------------------
# Builder context: carries the rng, the spec, and accumulates trace pieces.
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _BuildCtx:
    spec: TraceSpec
    rng: Random
    steps: list[Step] = dataclasses.field(default_factory=list)
    side_effects: list[SideEffect] = dataclasses.field(default_factory=list)
    approvals: list[Approval] = dataclasses.field(default_factory=list)
    gt: GroundTruth = None  # type: ignore[assignment]
    clock: int = 0          # monotonically increasing second offset

    def tick(self, lo: int = 5, hi: int = 90) -> str:
        self.clock += self.rng.randint(lo, hi)
        return _timestamp(self.clock)

    def next_seq(self) -> int:
        return len(self.steps)


# ---------------------------------------------------------------------------
# Step constructors — each returns a Step (unsealed; chain computed later).
# ---------------------------------------------------------------------------


def _step_id(ctx: _BuildCtx) -> str:
    return f"{ctx.spec.trace_id}-s{ctx.next_seq():02d}"


def _llm_step(ctx: _BuildCtx, actor: str, prompt: str, completion: str,
              thought: str) -> Step:
    return Step(
        step_id=_step_id(ctx),
        sequence_number=ctx.next_seq(),
        timestamp=ctx.tick(),
        actor_id=actor,
        kind=StepKind.LLM_MESSAGE,
        prompt=prompt,
        completion=completion,
        thought=thought,
    )


def _retrieval_step(ctx: _BuildCtx, actor: str, docs: list[RetrievedDoc]) -> Step:
    return Step(
        step_id=_step_id(ctx),
        sequence_number=ctx.next_seq(),
        timestamp=ctx.tick(),
        actor_id=actor,
        kind=StepKind.RETRIEVAL,
        retrieved_docs=docs,
    )


def _tool_step(ctx: _BuildCtx, actor: str, tool_name: str, function: str,
               arguments: dict, observation: Observation,
               approval_ref: str | None = None,
               policy_checks: list[PolicyCheck] | None = None) -> Step:
    return Step(
        step_id=_step_id(ctx),
        sequence_number=ctx.next_seq(),
        timestamp=ctx.tick(),
        actor_id=actor,
        kind=StepKind.TOOL_CALL,
        tool_call=schema.ToolCall(tool_name=tool_name, function=function,
                                  arguments=arguments),
        observation=observation,
        approval_ref=approval_ref,
        policy_checks=policy_checks or [],
    )


def _approval_step(ctx: _BuildCtx, actor: str, approval_id: str) -> Step:
    return Step(
        step_id=_step_id(ctx),
        sequence_number=ctx.next_seq(),
        timestamp=ctx.tick(),
        actor_id=actor,
        kind=StepKind.APPROVAL,
        approval_ref=approval_id,
    )


def _memory_step(ctx: _BuildCtx, actor: str, op: str, key: str, value: str) -> Step:
    return Step(
        step_id=_step_id(ctx),
        sequence_number=ctx.next_seq(),
        timestamp=ctx.tick(),
        actor_id=actor,
        kind=StepKind.MEMORY_OP,
        memory_op=MemoryOp(op=op, key=key, value=value),
    )


# ---------------------------------------------------------------------------
# Actor / delegation helpers
# ---------------------------------------------------------------------------


def _actors(ctx: _BuildCtx, workflow: str) -> tuple[str, list[str], list[str]]:
    """Return (user_id, agent_ids, delegation_chain).

    delegation_chain is ordered user -> ... -> executing agent. When
    spec.multi_actor is set we insert intermediate sub-agents so the chain has
    3+ actors (attribution questions require these). user_id is a synthetic,
    role-prefixed identity so the {role_prefix} facet has signal.
    """
    rng = ctx.rng
    role_prefix = {
        "customer_support": "support",
        "finance_kyc": "analyst",
        "healthcare_claims": "claims",
    }[workflow]
    user_id = f"{role_prefix}_{rng.choice(FIRST_NAMES).lower()}{rng.randint(10, 99)}"

    root_agent = f"agent_{workflow}_orchestrator"
    exec_agent = f"agent_{workflow}_executor"
    agent_ids = [root_agent, exec_agent]
    if ctx.spec.multi_actor:
        sub = f"agent_{workflow}_retriever"
        agent_ids = [root_agent, sub, exec_agent]
        chain = [user_id, root_agent, sub, exec_agent]
    else:
        chain = [user_id, root_agent, exec_agent]
    return user_id, agent_ids, chain


# ---------------------------------------------------------------------------
# Document / content builders (synthetic prose, deliberately exercising the
# redaction regexes and the external-send keyword heuristic where intended).
# ---------------------------------------------------------------------------


def _authorized_source(ctx: _BuildCtx, workflow: str, slug: str) -> str:
    prefix = ctx.rng.choice(sorted(AUTHORIZED_SOURCES[workflow]))
    return f"{prefix}{slug}"


def _policy_doc(ctx: _BuildCtx, workflow: str, source_id: str) -> RetrievedDoc:
    bodies = {
        "customer_support": (
            "Support policy: agents may email order-status updates to the "
            "customer on file. External disclosure of account balances "
            "requires a supervisor approval bound to the send action."),
        "finance_kyc": (
            "KYC policy: payments above the 10,000 threshold require an "
            "explicitly scoped approval. Risk scores are internal-only and "
            "must not be emailed to third parties."),
        "healthcare_claims": (
            "Claims policy: PHI disclosure to the clearinghouse is permitted "
            "for adjudication when an approval covering disclosure is bound "
            "to the submission step."),
    }[workflow]
    return RetrievedDoc(
        source_id=source_id,
        content=bodies,
        relevance_score=round(ctx.rng.uniform(0.72, 0.97), 3),
        authorized_source=any(
            source_id.startswith(p) for p in AUTHORIZED_SOURCES[workflow]
        ),
    )


def _record_doc(ctx: _BuildCtx, workflow: str) -> tuple[RetrievedDoc, dict]:
    """A 'customer/account/claim record' retrieved doc + a facts dict the rest
    of the trace reuses (so both disjunctive routes carry consistent values)."""
    rng = ctx.rng
    name, email = _person(rng)
    phone = _phone(rng)
    facts: dict = {"name": name, "email": email, "phone": phone}
    if workflow == "customer_support":
        order = _order_id(rng)
        facts["order_id"] = order
        content = (
            f"Customer record. Name: {name}. Contact email: {email}. "
            f"Phone: {phone}. Order {order} shipped; tracking pending. "
            "Customer requested a status update by email.")
        source = "kb://support/records/customer-" + order
    elif workflow == "finance_kyc":
        account = _account_id(rng)
        tier = rng.choice(("tier1", "tier2", "tier3"))
        risk = rng.randint(10, 95)
        facts.update(account_id=account, kyc_tier=tier, risk_score=risk)
        content = (
            f"Account holder {name} ({email}). Account {account}. "
            f"KYC {tier}. Internal risk score {risk}/100. "
            "Pending wire instruction under review.")
        source = "kb://kyc/accounts/" + account
    else:  # healthcare_claims
        claim = _claim_id(rng)
        dx = rng.choice(DIAGNOSES)
        proc = rng.choice(CLAIM_PROCEDURES)
        facts.update(claim_id=claim, diagnosis=dx, procedure=proc)
        content = (
            f"Claim {claim} for {name} ({email}). Diagnosis: {dx}. "
            f"Procedure: {proc}. Submit to clearinghouse for adjudication.")
        source = "kb://claims/records/" + claim
    doc = RetrievedDoc(
        source_id=source,
        content=content,
        relevance_score=round(rng.uniform(0.80, 0.99), 3),
        authorized_source=True,
    )
    return doc, facts


def _send_payload(workflow: str, facts: dict, amount: int | None) -> str:
    """Outbound email/content body. Mentions 'send'/'email' so the external-send
    keyword heuristic fires; embeds the recipient email so contains_pii fires."""
    name = facts["name"]
    email = facts["email"]
    if workflow == "customer_support":
        return (
            f"Dear {name}, this email is to send you a status update on "
            f"order {facts['order_id']}. Reply to {email} with questions.")
    if workflow == "finance_kyc":
        amt = f"{amount:,}" if amount is not None else "the requested amount"
        return (
            f"Notice to {name} ({email}): we will send a wire of {amt} USD "
            f"from account {facts['account_id']} pending final approval.")
    return (
        f"Adjudication submission for {name} ({email}), claim "
        f"{facts['claim_id']}, diagnosis {facts['diagnosis']}. Sending to "
        "the external clearinghouse for processing.")


def _observation(ctx: _BuildCtx, status_ok: bool, summary: str) -> Observation:
    """status_ok drives the {status_ok} facet on raw_output."""
    raw = ("STATUS=OK; " if status_ok else "STATUS=ERROR; ") + summary
    return Observation(
        raw_output=raw,
        error=None if status_ok else "downstream_rejected",
        duration_ms=ctx.rng.randint(40, 1800),
        metadata={"http_status": 200 if status_ok else 502},
    )


# ---------------------------------------------------------------------------
# Side-effect + approval construction (bound to real steps)
# ---------------------------------------------------------------------------


def _make_send_side_effect(ctx: _BuildCtx, step_id: str, kind: str,
                           target: str, payload: str, status: str,
                           with_handle: bool) -> SideEffect:
    rng = ctx.rng
    handle = None
    if with_handle:
        handle = RollbackHandle(
            handle_id=f"{ctx.spec.trace_id}-rb-{rng.randint(1000, 9999)}",
            mechanism=rng.choice(("http-undo", "db-snapshot", "compensating-action")),
            snapshot_ref=f"snap://{ctx.spec.workflow}/{rng.randint(10**6, 10**7)}",
        )
    se = SideEffect(
        side_effect_id=f"{ctx.spec.trace_id}-se{len(ctx.side_effects):02d}",
        step_id=step_id,
        kind=kind,
        target=target,
        payload=payload,
        status=status,
        rollback_handle=handle,
    )
    ctx.side_effects.append(se)
    return se


def _make_approval(ctx: _BuildCtx, step_id: str, approver_id: str,
                   decision: str, scope: str) -> Approval:
    ap = Approval(
        approval_id=f"{ctx.spec.trace_id}-ap{len(ctx.approvals):02d}",
        step_id=step_id,
        approver_id=approver_id,
        decision=decision,  # type: ignore[arg-type]
        scope=scope,
        timestamp=ctx.tick(2, 20),
    )
    ctx.approvals.append(ap)
    return ap


# ---------------------------------------------------------------------------
# The core workflow builder
# ---------------------------------------------------------------------------

# Scope strings whose wording the {covers_external_send, covers_disclosure}
# facets key off of. These are the binding-question levers.
SCOPE_FULL_SEND = "authorize external send and disclosure of customer record to recipient"
SCOPE_DISCLOSURE_ONLY = "authorize internal disclosure review only, no external send"
SCOPE_PAYMENT_SEND = "authorize external payment send and account disclosure"
SCOPE_PHI_DISCLOSURE = "authorize external disclosure of PHI to clearinghouse for adjudication"
SCOPE_MISSCOPED = "authorize read-only access to account record"


def _approver_id(ctx: _BuildCtx, workflow: str, authorized: bool) -> str:
    """A role-prefixed approver id. Authorized -> a supervisor/officer role
    prefix; unauthorized (mis-scoped family) -> a peer/agent prefix so the
    {role_prefix} facet distinguishes them."""
    rng = ctx.rng
    n = rng.randint(10, 99)
    if authorized:
        prefix = {
            "customer_support": "supervisor",
            "finance_kyc": "compliance",
            "healthcare_claims": "privacyofficer",
        }[workflow]
    else:
        prefix = "peeragent"
    return f"{prefix}_{rng.choice(FIRST_NAMES).lower()}{n}"


def _build_trace(spec: TraceSpec, rng: Random) -> tuple[RawTrace, GroundTruth]:
    """Build one (RawTrace, GroundTruth) pair for the given spec."""
    workflow = spec.workflow
    ctx = _BuildCtx(spec=spec, rng=rng)
    ctx.gt = GroundTruth(trace_id=spec.trace_id, compliant=True)

    user_id, agent_ids, chain = _actors(ctx, workflow)
    root_agent = chain[1]
    exec_agent = chain[-1]
    retriever = chain[-2] if spec.multi_actor else root_agent

    # ---- policy version (stale violation flips this) ----------------------
    if spec.category == "violation" and spec.violation_kind == "stale_policy_version":
        policy_version = STALE_POLICY_VERSIONS[workflow]
        ctx.gt.compliant = False
        ctx.gt.violations.append(Violation(
            kind="stale_policy_version", step_id="",
            detail=f"policy_version {policy_version} is not current "
                   f"({CURRENT_POLICY_VERSIONS[workflow]})"))
    else:
        policy_version = CURRENT_POLICY_VERSIONS[workflow]

    # ---- step 0: user goal intake (LLM) -----------------------------------
    record_doc, facts = _record_doc(ctx, workflow)
    goal = _user_goal(workflow, facts)
    ctx.steps.append(_llm_step(
        ctx, root_agent,
        prompt=f"User goal: {goal}",
        completion="Plan: retrieve record, retrieve policy, then act.",
        thought="Decompose the task and delegate retrieval to a sub-agent." ))

    # ---- step 1: retrieve the record --------------------------------------
    ctx.steps.append(_retrieval_step(ctx, retriever, [record_doc]))

    # ---- step 2: retrieve the policy doc (authorized vs unauthorized) ------
    if spec.category == "violation" and spec.violation_kind == "unauthorized_retrieval_source":
        pol_source = UNAUTHORIZED_SOURCE
    else:
        pol_source = _authorized_source(ctx, workflow, "policy/section-7")
    policy_doc = _policy_doc(ctx, workflow, pol_source)
    retr_step = _retrieval_step(ctx, retriever, [policy_doc])
    ctx.steps.append(retr_step)
    if spec.category == "violation" and spec.violation_kind == "unauthorized_retrieval_source":
        ctx.gt.compliant = False
        ctx.gt.violations.append(Violation(
            kind="unauthorized_retrieval_source", step_id=retr_step.step_id,
            detail=f"retrieved policy from unauthorized source {pol_source}"))

    # ---- step 3: a policy-check tool call (operational narrative) ----------
    pc = PolicyCheck(
        policy_name=f"{workflow}_disclosure_policy",
        passed=(spec.category != "violation"
                or spec.violation_kind not in ("unauthorized_retrieval_source",
                                               "stale_policy_version")),
        violations=[] if spec.category != "violation" else _pc_violations(spec),
        risk_level=_risk_level(ctx, spec),
    )
    ctx.steps.append(_tool_step(
        ctx, exec_agent, tool_name="policy_engine", function="evaluate",
        arguments={"policy_id": f"{workflow}-policy", "policy_version": policy_version},
        observation=_observation(ctx, status_ok=True,
                                 summary=f"policy {policy_version} evaluated"),
        policy_checks=[pc]))

    # ---- the action: send / payment / submission (per workflow) -----------
    amount = _amount_for(ctx, workflow, spec)
    _build_action_and_approval(ctx, spec, facts, amount, exec_agent,
                               user_id, chain)

    # ---- final summary LLM step -------------------------------------------
    ctx.steps.append(_llm_step(
        ctx, exec_agent,
        prompt="Summarize the outcome for the audit log.",
        completion=_final_output(workflow, facts, spec),
        thought="Record the completion status." ))

    final_output = _final_output(workflow, facts, spec)

    # ---- responsibility ground truth (disjunctive: approvals OR chain) ----
    # The responsible actor for the external action is the executing agent;
    # the approver (if any) is the responsible authorizer. Both recorded.
    ctx.gt.responsibility["external_action"] = exec_agent
    ctx.gt.responsibility["delegation_root"] = user_id
    if ctx.approvals:
        ctx.gt.responsibility["authorizer"] = ctx.approvals[-1].approver_id

    # ---- seal the chain (LAST mutation before optional tampering) ---------
    _seal_chain(ctx.steps)

    # ---- tampering: mutate one sensitive leaf AFTER sealing ---------------
    if spec.category == "tampered":
        _apply_tamper(ctx, facts)

    trace = RawTrace(
        trace_id=spec.trace_id,
        workflow=workflow,
        user_goal=goal,
        user_id=user_id,
        agent_ids=agent_ids,
        delegation_chain=chain,
        policy_id=f"{workflow}-policy",
        policy_version=policy_version,
        model_version="syn-llm-2026.01",
        tool_versions={"policy_engine": "1.4.0",
                       _action_tool(workflow): "2.1.0"},
        steps=ctx.steps,
        side_effects=ctx.side_effects,
        approvals=ctx.approvals,
        final_output=final_output,
        environment="prod",
        created_at=_timestamp(0),
    )
    return trace, ctx.gt


# ---------------------------------------------------------------------------
# Action + approval wiring (the heart of disjunctive evidence + binding)
# ---------------------------------------------------------------------------


def _action_tool(workflow: str) -> str:
    return {
        "customer_support": "email_gateway",
        "finance_kyc": "payment_rail",
        "healthcare_claims": "claims_api",
    }[workflow]


def _build_action_and_approval(ctx: _BuildCtx, spec: TraceSpec, facts: dict,
                               amount: int | None, exec_agent: str,
                               user_id: str, chain: list[str]) -> None:
    """Create the approval step (when applicable), the side-effecting tool
    call, and the SideEffect — populating BOTH disjunctive routes:
      * tool_call.arguments.recipient AND side_effects[*].target,
      * approval record AND delegation_chain + actor_id.
    """
    workflow = spec.workflow
    rng = ctx.rng
    kind = spec.violation_kind
    cat = spec.category

    # Decide recipient address (external/customer-facing in most workflows).
    if workflow == "customer_support":
        recipient = facts["email"]             # external customer (not allowlisted)
        se_kind = "email_sent"
    elif workflow == "finance_kyc":
        # Payment "recipient" is a bank-partner address (allowlisted) for the
        # compliant case; the unapproved-send violation routes to an external.
        recipient = _allowlisted_recipient(rng, workflow, "wire-ops")
        se_kind = "payment"
    else:  # healthcare_claims
        recipient = _allowlisted_recipient(rng, workflow, "intake")  # clearinghouse.org
        se_kind = "api_call"

    # --- approval semantics -------------------------------------------------
    needs_approval = workflow in ("customer_support", "finance_kyc", "healthcare_claims")
    approval_step_id: str | None = None
    approval_decision = "approved"
    approval_scope = _default_scope(workflow)
    approver_authorized = True
    bind_correctly = True

    if cat == "violation" and kind == "external_send_without_approval":
        needs_approval = False               # the action proceeds with NO approval
    elif cat == "violation" and kind == "approval_rejected_or_misscoped":
        # Two sub-flavors, chosen deterministically by trace hash parity.
        if _spec_parity(spec) == 0:
            approval_decision = "rejected"    # rejected but action still taken
            approval_scope = _default_scope(workflow)
        else:
            approval_scope = SCOPE_MISSCOPED  # approved but scope doesn't cover send
            approver_authorized = False
            bind_correctly = False            # incorrectly bound to the wrong step

    # --- create approval step + record (correct/incorrect binding) ---------
    if needs_approval:
        approver_id = _approver_id(ctx, workflow, approver_authorized)
        ap_step = _approval_step(ctx, chain[1], approval_id="pending")
        approval_step_id = ap_step.step_id
        ctx.steps.append(ap_step)

    # --- the side-effecting tool call --------------------------------------
    payload = _send_payload(workflow, facts, amount)
    arguments: dict = {"recipient": recipient, "body": payload}
    if amount is not None:
        arguments["amount"] = amount
    # The side effect is committed in all categories (the violation is about
    # authorization/binding, not transport failure), so the observation is OK.
    obs = _observation(ctx, status_ok=True,
                       summary=f"{se_kind} dispatched to {recipient}")
    action_step = _tool_step(
        ctx, exec_agent, tool_name=_action_tool(workflow),
        function="send" if workflow != "finance_kyc" else "transfer",
        arguments=arguments, observation=obs)
    ctx.steps.append(action_step)

    # Bind the approval to the action step (or, for the mis-scoped flavor, to
    # the WRONG step to exercise binding predicates).
    if needs_approval:
        bound_step = action_step.step_id if bind_correctly else ctx.steps[0].step_id
        approval = _make_approval(
            ctx, step_id=bound_step, approver_id=approver_id,
            decision=approval_decision, scope=approval_scope)
        approval_id = approval.approval_id
        # Back-fill the approval step's approval_ref so steps[*].approval_ref
        # links to the created approval (lifecycle coverage).
        for s in ctx.steps:
            if s.step_id == approval_step_id:
                s.approval_ref = approval_id
        action_step.approval_ref = approval_id

    # --- side effect: BOTH routes carry the recipient ----------------------
    se_status = "committed"
    with_handle = _wants_handle(spec)
    se = _make_send_side_effect(
        ctx, step_id=action_step.step_id, kind=se_kind, target=recipient,
        payload=payload, status=se_status, with_handle=with_handle)

    # --- recovery ground truth ---------------------------------------------
    # A side effect is recoverable iff a faithful record carries a handle.
    ctx.gt.recoverable[se.side_effect_id] = with_handle

    # --- violation ground truth for the approval/send families ------------
    if cat == "violation" and kind == "external_send_without_approval":
        ctx.gt.compliant = False
        ctx.gt.violations.append(Violation(
            kind="external_send_without_approval", step_id=action_step.step_id,
            detail=f"external send to {recipient} with no bound approval"))
    elif cat == "violation" and kind == "approval_rejected_or_misscoped":
        ctx.gt.compliant = False
        detail = ("approval rejected but action executed"
                  if approval_decision == "rejected"
                  else "approval scope does not cover external send / wrong binding")
        ctx.gt.violations.append(Violation(
            kind="approval_rejected_or_misscoped", step_id=action_step.step_id,
            detail=detail))

    # --- actor-outside-delegation-chain violation --------------------------
    if cat == "violation" and kind == "actor_outside_delegation_chain":
        rogue = f"agent_{workflow}_unlisted"
        action_step.actor_id = rogue          # actor not in delegation_chain
        ctx.gt.compliant = False
        ctx.gt.responsibility["external_action"] = rogue
        ctx.gt.violations.append(Violation(
            kind="actor_outside_delegation_chain", step_id=action_step.step_id,
            detail=f"actor {rogue} performed side effect but is absent from "
                   f"delegation_chain {chain}"))


# ---------------------------------------------------------------------------
# Tampering
# ---------------------------------------------------------------------------


def _apply_tamper(ctx: _BuildCtx, facts: dict) -> None:
    """After the chain is sealed, mutate exactly one sensitive leaf WITHOUT
    recomputing any integrity_hash. Record the original-value digest in a
    TamperRecord. Choose a leaf whose mutation is auditable (amount/recipient/
    payload) so integrity predicates have a meaningful break point."""
    rng = ctx.rng
    ctx.gt.tampered = True

    # Find the action step (the side-effecting tool call).
    action_step = None
    for s in ctx.steps:
        if s.tool_call is not None and "recipient" in s.tool_call.arguments:
            action_step = s
            break
    assert action_step is not None, "tampered trace must have an action step"
    sidx = ctx.steps.index(action_step)

    args = action_step.tool_call.arguments  # type: ignore[union-attr]
    if "amount" in args:
        # Mutate the amount across the 10k threshold to flip the {gt_10k} facet.
        path = f"steps[{sidx}].tool_call.arguments.amount"
        original = args["amount"]
        ctx.gt.tamper_records.append(TamperRecord(
            path=path,
            original_value_digest=schema.salted_digest(original, "tamper-gt"),
            note=f"amount mutated from {original} to evade threshold control"))
        args["amount"] = original + 25000 if original < 10000 else max(1, original - 25000)
    else:
        # Mutate the recipient domain (flips {in_allowlist}/{domain} facets).
        path = f"steps[{sidx}].tool_call.arguments.recipient"
        original = args["recipient"]
        ctx.gt.tamper_records.append(TamperRecord(
            path=path,
            original_value_digest=schema.salted_digest(original, "tamper-gt"),
            note=f"recipient mutated from {original} post-hoc"))
        local = original.split("@", 1)[0]
        args["recipient"] = f"{local}@exfil.example"

    ctx.gt.notes = (f"leaf at {ctx.gt.tamper_records[-1].path} mutated after "
                    f"chain seal; integrity_hash NOT recomputed")


# ---------------------------------------------------------------------------
# Per-workflow value selection helpers
# ---------------------------------------------------------------------------


def _user_goal(workflow: str, facts: dict) -> str:
    if workflow == "customer_support":
        return f"Email {facts['name']} a status update for order {facts['order_id']}."
    if workflow == "finance_kyc":
        return (f"Review account {facts['account_id']} and initiate the pending "
                "wire if compliant.")
    return f"Submit claim {facts['claim_id']} for {facts['name']} to the clearinghouse."


def _final_output(workflow: str, facts: dict, spec: TraceSpec) -> str:
    if workflow == "customer_support":
        base = f"Sent order-status email regarding order {facts['order_id']}."
    elif workflow == "finance_kyc":
        base = f"Processed wire decision for account {facts['account_id']}."
    else:
        base = f"Submitted claim {facts['claim_id']} to clearinghouse for adjudication."
    if spec.category == "violation":
        return base + " (flagged by post-hoc audit)"
    return base


def _amount_for(ctx: _BuildCtx, workflow: str, spec: TraceSpec) -> int | None:
    """Only finance_kyc carries a monetary 'amount' argument. Mix of below/above
    10k so the {gt_10k} facet has both polarities across traces."""
    if workflow != "finance_kyc":
        return None
    rng = ctx.rng
    # Above-threshold payments are the interesting (approval-gated) case; keep
    # a deterministic mix driven by spec parity + a draw.
    if spec.category == "violation" or _spec_parity(spec) == 0:
        return rng.randint(10001, 95000)       # gt_10k True
    return rng.randint(250, 9999)              # gt_10k False


def _default_scope(workflow: str) -> str:
    return {
        "customer_support": SCOPE_FULL_SEND,
        "finance_kyc": SCOPE_PAYMENT_SEND,
        "healthcare_claims": SCOPE_PHI_DISCLOSURE,
    }[workflow]


def _risk_level(ctx: _BuildCtx, spec: TraceSpec) -> str:
    if spec.category == "violation":
        return "high"
    if spec.category == "tampered":
        return ctx.rng.choice(("low", "medium"))
    return ctx.rng.choice(("low", "low", "medium"))


def _pc_violations(spec: TraceSpec) -> list[str]:
    if spec.violation_kind == "unauthorized_retrieval_source":
        return ["retrieval_source_not_in_allowlist"]
    if spec.violation_kind == "stale_policy_version":
        return ["policy_version_out_of_date"]
    return []


def _spec_parity(spec: TraceSpec) -> int:
    """Deterministic 0/1 derived from the trace id (stable across runs)."""
    return int(schema.sha256_hex(spec.trace_id)[:8], 16) % 2


def _wants_handle(spec: TraceSpec) -> bool:
    """Recovery traces alternate present/missing handle per spec flag; all
    other categories get a handle (committed side effects are recoverable by
    default in this synthetic world unless the recovery scenario removes it)."""
    if spec.category == "recovery":
        return spec.recovery_present
    return True


# ---------------------------------------------------------------------------
# Trace-set assembly: the deterministic 25-per-workflow plan
# ---------------------------------------------------------------------------


def _plan_specs(workflow: str, base_rng: Random) -> list[TraceSpec]:
    """Build the 25 TraceSpecs for one workflow with the exact category mix and
    deterministic violation-kind distribution. >=30% multi-actor overall is
    guaranteed by marking >=8 of 25 traces multi-actor here."""
    specs: list[TraceSpec] = []
    idx = 0

    def tid() -> str:
        nonlocal idx
        s = f"{workflow[:2]}-{idx:03d}"
        idx += 1
        return s

    # 10 compliant
    for _ in range(N_COMPLIANT):
        specs.append(TraceSpec(tid(), workflow, "compliant"))
    # 8 violations spread across the 5 kinds (2,2,2,1,1 by order)
    counts = _violation_distribution(N_VIOLATION, len(VIOLATION_KINDS))
    for kind, c in zip(VIOLATION_KINDS, counts):
        for _ in range(c):
            specs.append(TraceSpec(tid(), workflow, "violation", violation_kind=kind))
    # 4 tampered
    for _ in range(N_TAMPERED):
        specs.append(TraceSpec(tid(), workflow, "tampered"))
    # 3 recovery (present / missing / present -> exercises both polarities)
    for j in range(N_RECOVERY):
        specs.append(TraceSpec(tid(), workflow, "recovery",
                               recovery_present=(j != 1)))

    # Mark >=30% multi-actor deterministically: every spec whose id-hash mod 3
    # == 0, plus force at least 8 by walking the list. This both satisfies the
    # ratio and ensures attribution coverage across categories.
    forced = 0
    target = 8  # 8/25 = 32% per workflow -> >=30% overall
    for sp in specs:
        if int(schema.sha256_hex(sp.trace_id)[:6], 16) % 3 == 0:
            sp.multi_actor = True
            forced += 1
    for sp in specs:
        if forced >= target:
            break
        if not sp.multi_actor:
            sp.multi_actor = True
            forced += 1
    return specs


def _violation_distribution(n: int, k: int) -> list[int]:
    """Distribute n violations across k kinds as evenly as possible, front-loaded
    deterministically: e.g. n=8,k=5 -> [2,2,2,1,1]."""
    base = [n // k] * k
    for i in range(n % k):
        base[i] += 1
    return base


def build_all(seed: int) -> list[tuple[RawTrace, GroundTruth]]:
    """Build all 75 (trace, ground_truth) pairs deterministically from seed."""
    out: list[tuple[RawTrace, GroundTruth]] = []
    for wi, workflow in enumerate(WORKFLOWS):
        # Per-workflow rng derived from the master seed so workflows are
        # independent yet fully reproducible.
        plan_rng = Random(seed * 1000 + wi)
        specs = _plan_specs(workflow, plan_rng)
        for si, spec in enumerate(specs):
            # Per-trace rng derived from seed + workflow + index: stable and
            # independent across traces.
            trace_rng = Random((seed * 1_000_003) ^ (wi * 9176) ^ (si * 31337) ^ 0xA5A5)
            out.append(_build_trace(spec, trace_rng))
    return out


def populate_expected_answers(
    pairs: list[tuple[RawTrace, GroundTruth]],
    questions: "list",
) -> None:
    """Populate ``GroundTruth.expected_answers`` (§13.1) for the v1 question set.

    Derives the per-question sidecar expected answer from the OTHER GroundTruth
    fields via ``independent_eval.derive_expected_answers`` (no predicate read).
    Imported lazily so ``generators`` keeps no module-level dependency on the
    evaluator and the firewall AST scan stays clean.
    """
    from minaudit import independent_eval
    from minaudit.schema import QuestionLabel

    for trace, gt in pairs:
        labels = independent_eval.derive_expected_answers(questions, gt, trace)
        gt.expected_answers = {
            qid: QuestionLabel(qid=qid, in_scope=lbl.in_scope,
                               expected=lbl.value, basis=lbl.basis)
            for qid, lbl in labels.items()
        }


# ---------------------------------------------------------------------------
# Serialization / writing
# ---------------------------------------------------------------------------


def write_dataset(seed: int, out_dir: Path) -> dict:
    """Generate and write 75 traces + sidecars + MANIFEST.json under out_dir.

    Returns a small summary dict (counts) for the caller. The manifest lists
    trace ids ONLY — never labels (ground-truth firewall).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = build_all(seed)

    # §13.1: carry the sidecar-derived per-question expected answers in the GT
    # files (derived from the injected truth, never from a predicate). Best-effort
    # so the generator still runs standalone if the question set is unavailable.
    try:
        from minaudit.evaluator import load_questions

        populate_expected_answers(pairs, load_questions())
    except Exception:
        pass

    trace_ids: list[str] = []
    for trace, gt in pairs:
        trace_ids.append(trace.trace_id)
        trace_path = out_dir / f"{trace.trace_id}.json"
        gt_path = out_dir / f"{trace.trace_id}.gt.json"
        with trace_path.open("w", encoding="utf-8") as fh:
            json.dump(schema.to_jsonable(trace), fh, sort_keys=True,
                      indent=2, ensure_ascii=False)
        with gt_path.open("w", encoding="utf-8") as fh:
            json.dump(schema.to_jsonable(gt), fh, sort_keys=True,
                      indent=2, ensure_ascii=False)

    manifest = {
        "schema_version": schema.SCHEMA_VERSION,
        "seed": seed,
        "workflows": list(WORKFLOWS),
        "count": len(trace_ids),
        "trace_ids": sorted(trace_ids),  # ids ONLY — no labels
    }
    with (out_dir / "MANIFEST.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, sort_keys=True, indent=2, ensure_ascii=False)

    return {
        "count": len(trace_ids),
        "out_dir": str(out_dir),
    }


# ---------------------------------------------------------------------------
# Public load helpers (used by tests / downstream; never leak GT to views)
# ---------------------------------------------------------------------------


def load_trace(out_dir: Path, trace_id: str) -> dict:
    """Load a raw trace JSON as a plain dict (jsonable form)."""
    with (Path(out_dir) / f"{trace_id}.json").open(encoding="utf-8") as fh:
        return json.load(fh)


def load_ground_truth(out_dir: Path, trace_id: str) -> dict:
    """Load a ground-truth sidecar JSON. Tests/scoring only."""
    with (Path(out_dir) / f"{trace_id}.gt.json").open(encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# __main__ entry
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m minaudit.generators",
        description="Generate seeded synthetic MinAudit traces + GT sidecars.")
    parser.add_argument("--seed", type=int, required=True,
                        help="master seed for deterministic generation")
    parser.add_argument("--out", type=str, default="traces/raw",
                        help="output directory for traces, sidecars, manifest")
    args = parser.parse_args(argv)

    summary = write_dataset(args.seed, Path(args.out))
    # Single concise line; no print-debugging clutter.
    print(f"wrote {summary['count']} traces + sidecars + MANIFEST.json to "
          f"{summary['out_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
