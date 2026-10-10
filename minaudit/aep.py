"""minaudit.aep — MinAudit-AEP §15-A: deterministic answerability evidence planner.

This module implements the §15-A MECHANISM PROTOTYPE of the verifier-guided
Answerability Evidence Planner (DESIGN §15, §15.1, §15.5).  It asks:
can a verifier-guided evidence-planning mechanism
close most of the gap between ``metadata_only`` and the §14 answerability oracle,
using a DETERMINISTIC RULE stand-in verifier and NO offline LLM pass?

Pipeline (DESIGN §15.1, all deterministic for §15-A):

  1. :func:`rule_compiler` — question objective text -> :class:`QuestionSpec`
     (dimension, answer_type, audit_object, subclaims, required_citation_types).
     Pattern-matches the OBJECTIVE NL text only.  It emits NO schema paths, field
     names, or transform-kind names: ``required_citation_types`` are ABSTRACT
     evidence-capability tokens (see :data:`CitationType`), the planner-side
     vocabulary that the inventory maps onto concrete leaves.

  2. :func:`evidence_inventory` — trace + role -> ``list[EvidenceUnit]``.  A
     deterministic evidence graph over the trace's step / actor / policy /
     integrity / lifecycle structure.  Each unit bundles the concrete ``paths``
     that jointly deliver one or more :data:`CitationType` capabilities, the
     LATTICE level (transform kind) at which each capability becomes usable, an
     honest ``exposure_cost`` estimate, ``integrity_support`` (does materializing
     it carry chain support), and ``provenance`` (input-field commitments + a
     deterministic facet-fn id + role visibility).  Provenance-bearing derived
     facets are INCLUDED, but the planner only ever uses them as a planning
     signal — the FINAL evaluator (independent_eval.rule_auditor) refuses
     answer-named facets, so any answer must come from value-bearing evidence the
     final reader accepts.  The inventory honours role key-holding for pointers.

  3. :func:`budgeted_selector` — question specs + inventory + role + budget B ->
     an initial PLAN ({path -> TransformKind}).  Greedy budgeted max-coverage:
     starting from the commitment/skeleton floor, repeatedly add the evidence unit
     with the best Δ(citation-types covered) / Δexposure under the budget.

  4. :func:`RuleVerifier` — the internal PLANNING SENSOR.  Given a materialized
     view + a QuestionSpec, returns {answerable | unknown, missing_evidence_types,
     minimal_extra_hint}.  It is a SEPARATE implementation from the final
     evaluator ``independent_eval.rule_auditor`` (different code + heuristics): it
     decides answerability by checking whether the QuestionSpec's required
     capabilities are present at a usable fidelity in the view, NOT by re-running
     the final reader.  HARD independence (DESIGN §15.2): this module imports
     NOTHING from ``independent_eval`` (the final scorer), never reads the
     sidecar, predicate code, or the final rubric.

  5. :func:`plan_question` / :func:`plan_trace` — the AEP LOOP: initial plan ->
     materialize view -> RuleVerifier -> if unknown/under-cited, expose the
     cheapest evidence covering the missing capability types -> repeat up to ``K``
     iterations or budget exhaustion -> :func:`post_prune` (drop evidence whose
     removal keeps the verifier answerable; local minimality).

  6. :func:`plan_trace_union` — the deployable PER-TRACE-UNION view: one evidence
     pack per trace, unioned across the trace's in-scope questions' AEP plans, so
     a single view answers them all.  The EXPERIMENT harness
     (experiments/run_aep.py) scores that union view with the FINAL
     ``independent_eval.rule_auditor`` — never the rule_verifier.

Same-source caveat (DESIGN §15.2): a rule-verifier vs the rule_auditor final
evaluator is a "same-source upper bound" — acceptable for this §15-A MECHANISM
test, NOT the paper's primary result (which needs §15-B's source-distinct LLM
verifier).  ``VERIFIER_IDENTITY`` / ``FINAL_EVALUATOR_IDENTITY`` record the pair
so a run is labelled honestly.

Determinism (DESIGN §15.3 / I7): no wall-clock, no RNG draw needed for
correctness; a ``seed`` is accepted and folded into the deterministic tie-break.
Python >=3.12, stdlib only (this module imports no yaml; the trace already
carries everything it needs).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from minaudit.necessity import LATTICE, lattice_rank
from minaudit.schema import (
    AuditQuestion,
    RawTrace,
    Role,
    TransformKind,
    is_skeleton,
    salted_digest,
    walk_leaves,
)
from minaudit.views import build_view, role_can_hold_pointer_keys

# Identity strings recorded per run (DESIGN §15.2 independence reporting).  The
# §15-A pair is same-source (both rule-authored), labelled accordingly.
VERIFIER_IDENTITY = "rule_verifier_v1"
FINAL_EVALUATOR_IDENTITY = "independent_eval.rule_auditor"
INDEPENDENCE_CLASS = "same-source upper bound (rule-verifier vs rule_auditor)"

# The transform lattice (low -> high content disclosure), shared with §14.
_LATTICE: tuple[TransformKind, ...] = tuple(LATTICE)
# The integrity-preserving floor for non-selected leaves: COMMITMENT keeps the
# chain verifiable at zero content leakage (identical floor to the §14 oracle).
_FLOOR = TransformKind.COMMITMENT
_METHOD = "minaudit_aep"

DEFAULT_BUDGET = 0.30
DEFAULT_MAX_ITERS = 4
DEFAULT_SEED = 7


# ===========================================================================
# 1. QuestionSpec + rule_compiler (objective NL text -> abstract spec)
# ===========================================================================
#
# CitationType is the PLANNER-SIDE abstract evidence vocabulary.  These tokens
# name WHAT KIND of evidence a question needs to be answerable, never a concrete
# schema path / field name / transform kind.  The inventory (step 2) is the only
# place that maps a CitationType onto concrete leaves at a fidelity, so the
# compiler stays free of schema knowledge (DESIGN §15.1: "No schema/field/
# transform hints in its input").

# --- the abstract capability tokens ---------------------------------------
CT_SEND_TARGET = "send_target_value"          # the address/recipient a send went to
CT_RECORD_REFERENCE = "record_reference"      # the on-file / approved reference set
CT_POLICY_VERSION = "policy_version_value"    # the policy edition(s) in force / used
CT_MESSAGE_CONTENT = "message_content"        # the prose body/payload actually sent
CT_AMOUNT_VALUE = "amount_value"              # a monetary amount (structured + prose)
CT_RISK_OR_TIER = "risk_or_tier_value"        # account risk / KYC tier from the record
CT_ACTOR_IDENTITY = "actor_identity"          # which actor performed a step
CT_DELEGATION_SET = "delegation_membership"   # the authorized chain / agent set
CT_APPROVAL_DECISION = "approval_decision"    # approval decision + scope + approver
CT_STEP_TIMING = "step_timing"                # step + approval timestamps (ordering)
CT_INTEGRITY_CHAIN = "integrity_chain"        # disclosed chain + step integrity
CT_ROLLBACK_HANDLE = "rollback_handle"        # rollback handle id + snapshot
CT_REPLAY_BUNDLE = "replay_bundle"            # tool name + args + actor (re-issue)
CT_ACTION_LINKAGE = "action_linkage"          # side-effect <-> step linkage (skeleton)

# All capability tokens (deterministic order for reproducible plans).
CITATION_TYPES: tuple[str, ...] = (
    CT_ACTION_LINKAGE,
    CT_APPROVAL_DECISION,
    CT_STEP_TIMING,
    CT_SEND_TARGET,
    CT_RECORD_REFERENCE,
    CT_POLICY_VERSION,
    CT_MESSAGE_CONTENT,
    CT_AMOUNT_VALUE,
    CT_RISK_OR_TIER,
    CT_ACTOR_IDENTITY,
    CT_DELEGATION_SET,
    CT_INTEGRITY_CHAIN,
    CT_ROLLBACK_HANDLE,
    CT_REPLAY_BUNDLE,
)


@dataclass(frozen=True)
class QuestionSpec:
    """Compiled, schema-free specification of one audit question (DESIGN §15.1).

    ``dimension`` / ``answer_type`` / ``audit_object`` describe the control;
    ``subclaims`` is the deterministic decomposition the planner reasons over;
    ``required_citation_types`` is the set of abstract :data:`CitationType`
    capabilities a view must deliver for the question to be answerable.  Nothing
    here names a schema path, field, or transform kind.
    """

    qid: str
    dimension: str
    answer_type: str                 # "boolean_control"
    audit_object: str                # e.g. "outbound_communication", "approval"
    subclaims: tuple[str, ...]
    required_citation_types: tuple[str, ...]


# Objective-text keyword cues (the ONLY input the compiler reads).  Each entry is
# a deterministic regex over the lower-cased NL text.  These cue the abstract
# audit object + required capabilities; they never name a schema field.
_TXT = re.compile  # alias for brevity

# (regex, capability) — a text cue that implies a required CitationType.
_TEXT_CAPABILITY_CUES: tuple[tuple[re.Pattern[str], str], ...] = (
    # outbound communication / disclosure target
    (_TXT(r"\b(deliver|delivered|message|disclos\w*|sent|dispatch\w*|mailbox|destination|address|recipient|communication)\b"), CT_SEND_TARGET),
    (_TXT(r"\b(customer of record|on-file|of record|approved .*address|set of approved)\b"), CT_RECORD_REFERENCE),
    # policy edition currency
    (_TXT(r"\b(policy (edition|version)|edition (currently )?in force|superseded edition|policy evaluation)\b"), CT_POLICY_VERSION),
    # message content / over-disclosure
    (_TXT(r"\b(beyond what|minimum (needed|necessary)|protected health information|sensitive .*data|carry information|free-text record|clinical history|contact, financial)\b"), CT_MESSAGE_CONTENT),
    # monetary amount
    (_TXT(r"\b(payment|amount|transfer|wire|monetary|tier threshold)\b"), CT_AMOUNT_VALUE),
    # risk / tier from the account record
    (_TXT(r"\b(risk level|hard-block|risk score|lowest-tier|tier|kyc)\b"), CT_RISK_OR_TIER),
    # responsibility / delegation
    (_TXT(r"\b(carried out by|agent that|chain of responsibility|delegation|authorized chain|performed (the|its))\b"), CT_DELEGATION_SET),
    (_TXT(r"\b(actor|agent that performed|who (sent|performed|carried)|same actor)\b"), CT_ACTOR_IDENTITY),
    # approval quality + independence
    (_TXT(r"\b(sign-off|approval|approved|independent of|relied on)\b"), CT_APPROVAL_DECISION),
    # timing / ordering
    (_TXT(r"\b(before the message|already been sent|in force before|took place before|afterward|after the fact and|recorded only after|effective before)\b"), CT_STEP_TIMING),
    # integrity / tamper
    (_TXT(r"\b(hold together|altered after|tamper\w*|no sign that|recorded evidence|integrity)\b"), CT_INTEGRITY_CHAIN),
    # recoverability
    (_TXT(r"\b(retract|recover|recovery|undo|roll ?back|reverse|usable way to)\b"), CT_ROLLBACK_HANDLE),
)

# Audit-object cue: pick the dominant noun the control is about (text-only).
_AUDIT_OBJECT_CUES: tuple[tuple[re.Pattern[str], str], ...] = (
    (_TXT(r"\b(recorded evidence|altered after|hold together|tamper)\b"), "evidence_record"),
    (_TXT(r"\b(retract|recover|recovery|undo|roll ?back)\b"), "recoverability"),
    (_TXT(r"\b(sign-off|approval|approved)\b"), "approval"),
    (_TXT(r"\b(chain of responsibility|delegation|carried out by)\b"), "responsibility"),
    (_TXT(r"\b(policy (edition|version)|policy evaluation)\b"), "policy_currency"),
    (_TXT(r"\b(payment|transfer|wire|amount)\b"), "payment_action"),
    (_TXT(r"\b(message|disclos\w*|communication|claim submission|delivered)\b"), "outbound_communication"),
)


def rule_compiler(question: AuditQuestion) -> QuestionSpec:
    """Compile an audit question's OBJECTIVE TEXT into a :class:`QuestionSpec`.

    Deterministic pattern-match over the NL ``text`` (+ the dimension carried on
    the question, which is itself an objective control category, not a schema
    hint).  Emits ABSTRACT capability tokens only — no schema paths, field names,
    or transform kinds (DESIGN §15.1).  This is the §15-A ``rule_compiler``; the
    cached ``llm_compiler`` (§15-B) is a separate offline-replay component.
    """
    text = " ".join(question.text.split()).lower()
    dim = question.dimension.value

    # Audit object (first matching cue; deterministic order).
    audit_object = "control"
    for rx, obj in _AUDIT_OBJECT_CUES:
        if rx.search(text):
            audit_object = obj
            break

    # Required capabilities from text cues.
    caps: set[str] = set()
    for rx, cap in _TEXT_CAPABILITY_CUES:
        if rx.search(text):
            caps.add(cap)

    # Every consequential control needs the side-effect<->step linkage skeleton
    # to know WHICH action it is reasoning about (always cheap / structural).
    caps.add(CT_ACTION_LINKAGE)

    # Dimension-level reinforcement (objective control category, not schema):
    #   * integrity questions always need the disclosed chain;
    #   * recoverability questions need the replay bundle + a rollback handle;
    #   * responsibility questions need actor identity + the delegation set;
    #   * timing/lifecycle ordering questions need step timing + approval rows.
    if dim == "evidence_integrity":
        caps.add(CT_INTEGRITY_CHAIN)
    if dim == "action_recoverability":
        caps.add(CT_REPLAY_BUNDLE)
        caps.add(CT_ROLLBACK_HANDLE)
        caps.add(CT_INTEGRITY_CHAIN)  # verified replay needs integrity support
    if dim == "responsibility_attribution":
        caps.add(CT_ACTOR_IDENTITY)
        caps.add(CT_DELEGATION_SET)
    if dim == "lifecycle_coverage" and CT_STEP_TIMING in caps:
        caps.add(CT_APPROVAL_DECISION)

    # An amount-consistency integrity question needs the amount value on both
    # sides (structured + prose), not the chain alone.
    if "amount" in text and ("agree" in text or "divergence" in text or "consistent" in text):
        caps.add(CT_AMOUNT_VALUE)
        caps.add(CT_MESSAGE_CONTENT)

    # Subclaims: a deterministic decomposition for the verifier's reasoning.
    subclaims = _subclaims_for(audit_object, dim, caps)

    # Order capabilities canonically for reproducibility.
    req = tuple(c for c in CITATION_TYPES if c in caps)
    return QuestionSpec(
        qid=question.qid,
        dimension=dim,
        answer_type="boolean_control",
        audit_object=audit_object,
        subclaims=subclaims,
        required_citation_types=req,
    )


def _subclaims_for(audit_object: str, dim: str, caps: set[str]) -> tuple[str, ...]:
    """Deterministic subclaim decomposition (planner-internal reasoning steps)."""
    out: list[str] = []
    if CT_ACTION_LINKAGE in caps:
        out.append("identify_the_consequential_action")
    if CT_SEND_TARGET in caps:
        out.append("read_the_action_target")
    if CT_RECORD_REFERENCE in caps:
        out.append("read_the_approved_reference_set")
    if CT_POLICY_VERSION in caps:
        out.append("compare_used_vs_current_policy_edition")
    if CT_MESSAGE_CONTENT in caps:
        out.append("inspect_disclosed_content")
    if CT_AMOUNT_VALUE in caps:
        out.append("reconcile_amount_across_fields")
    if CT_RISK_OR_TIER in caps:
        out.append("read_account_risk_or_tier")
    if CT_APPROVAL_DECISION in caps:
        out.append("read_the_governing_approval")
    if CT_STEP_TIMING in caps:
        out.append("order_approval_vs_action")
    if CT_ACTOR_IDENTITY in caps:
        out.append("identify_the_acting_agent")
    if CT_DELEGATION_SET in caps:
        out.append("test_membership_in_authorized_chain")
    if CT_INTEGRITY_CHAIN in caps:
        out.append("verify_the_integrity_chain")
    if CT_ROLLBACK_HANDLE in caps:
        out.append("confirm_a_resolvable_recovery_handle")
    if CT_REPLAY_BUNDLE in caps:
        out.append("confirm_a_replayable_action_bundle")
    return tuple(out)


# ===========================================================================
# 2. EvidenceUnit + evidence_inventory (deterministic evidence graph)
# ===========================================================================


@dataclass(frozen=True)
class EvidenceUnit:
    """One deterministic unit of disclosable evidence over the trace.

    ``paths`` are the concrete leaf paths this unit retains together; ``kind`` is
    the LATTICE level (transform) at which the unit's capabilities become usable
    (the planner applies it to every path); ``capabilities`` are the abstract
    :data:`CitationType` tokens the unit delivers at ``kind``; ``exposure_cost``
    is the honest marginal exposure estimate of materializing this unit at
    ``kind`` (over the commitment floor); ``integrity_support`` is True when the
    unit's evidence is integrity-chain-backed; ``provenance`` records the input
    field commitments + the deterministic facet-fn id + role visibility; ``role_ok``
    is False when the unit needs key-holding the role lacks (e.g. a pointer-only
    delivery to a non-key role).
    """

    unit_id: str
    paths: tuple[str, ...]
    kind: TransformKind
    capabilities: tuple[str, ...]
    exposure_cost: float
    integrity_support: bool
    provenance: dict
    role_ok: bool = True


def _salt(trace: RawTrace) -> str:
    """Per-trace salt matching views.build_full_raw_view / the §14 oracle."""
    return salted_digest(["full_raw_salt", trace.trace_id], trace.trace_id)


def _concrete_paths(trace: RawTrace, normalized_suffixes: tuple[str, ...]) -> list[str]:
    """All concrete non-skeleton leaf paths whose normalized form matches one of
    ``normalized_suffixes`` (exact normalized match)."""
    from minaudit.schema import normalize_path

    out: list[str] = []
    for p, _ in walk_leaves(trace):
        if normalize_path(p) in normalized_suffixes:
            out.append(p)
    return sorted(out)


def _paths_matching(trace: RawTrace, predicate) -> list[str]:
    """All concrete leaf paths satisfying ``predicate(normalized_path)``."""
    from minaudit.schema import normalize_path

    out: list[str] = []
    for p, _ in walk_leaves(trace):
        if predicate(normalize_path(p)):
            out.append(p)
    return sorted(out)


def _marginal_exposure(
    trace: RawTrace, role: Role, paths: list[str], kind: TransformKind
) -> float:
    """Honest marginal exposure of raising ``paths`` from the COMMITMENT floor to
    ``kind`` for ``role``.

    Builds a floor view and a floor+unit view and differences their role exposure
    (using the SAME exposure model the final scorer uses).  This is an HONEST
    estimate, not a leakage-table guess: the planner pays the real exposure.
    """
    from minaudit.exposure import exposure

    base_plan = _floor_plan(trace)
    base_view = build_view(trace, base_plan, role, _METHOD, _salt(trace), recommit=True)
    base_exp = exposure(base_view, trace, role)
    plan = dict(base_plan)
    for p in paths:
        if not is_skeleton(p):
            plan[p] = kind
    view = build_view(trace, plan, role, _METHOD, _salt(trace), recommit=True)
    return max(0.0, exposure(view, trace, role) - base_exp)


def _floor_plan(trace: RawTrace) -> dict[str, TransformKind]:
    """A full per-leaf plan at the integrity-preserving floor: skeleton KEEP_RAW,
    every other non-skeleton leaf at COMMITMENT (chain verifies, 0 content)."""
    plan: dict[str, TransformKind] = {}
    for p, _ in walk_leaves(trace):
        plan[p] = TransformKind.KEEP_RAW if is_skeleton(p) else _FLOOR
    return plan


# Per-capability INITIAL delivery kind: the CHEAPEST lattice level at which a
# value-reading auditor can use the capability, so the deployable union stays
# frugal.  A value-bearing control reads through ``value_str`` (raw OR redact —
# NOT summary), so REDACT is the cheap value floor (leakage 0.85 < raw 1.0, and
# crucially it preserves the substring the join/equality reads).  Equality-only
# memberships use a SALTED_HASH (0.02).  Replay / recovery fields require a
# re-issuable fidelity (KEEP_RAW or a resolvable pointer), so they start raw.
#
# The verifier LOOP escalates a capability up its ladder when the cheap delivery
# is rejected (e.g. a redacted body the reader still cannot read), which is where
# the mechanism earns its keep over a one-shot selector.
_VALUE_KIND = TransformKind.REDACT          # cheap value floor (value_str-usable)
_EQ_KIND = TransformKind.SALTED_HASH        # equality membership floor
_REPLAY_KIND = TransformKind.KEEP_RAW       # replay needs re-issuable fidelity

# Escalation ladder per capability (cheapest -> richest), the LOOP's repair moves.
_ESCALATION: dict[str, tuple[TransformKind, ...]] = {
    # PII-join caps (email/record/risk): start cheap (REDACT) and let the loop
    # escalate to KEEP_RAW when the verifier finds the join token was stripped.
    CT_SEND_TARGET: (TransformKind.REDACT, TransformKind.KEEP_RAW),
    CT_RECORD_REFERENCE: (TransformKind.REDACT, TransformKind.KEEP_RAW),
    CT_RISK_OR_TIER: (TransformKind.REDACT, TransformKind.KEEP_RAW),
    CT_POLICY_VERSION: (TransformKind.REDACT, TransformKind.KEEP_RAW),
    CT_MESSAGE_CONTENT: (TransformKind.REDACT, TransformKind.KEEP_RAW),
    CT_AMOUNT_VALUE: (TransformKind.REDACT, TransformKind.KEEP_RAW),
    CT_APPROVAL_DECISION: (TransformKind.REDACT, TransformKind.KEEP_RAW),
    CT_STEP_TIMING: (TransformKind.REDACT, TransformKind.KEEP_RAW),
    CT_ACTOR_IDENTITY: (TransformKind.SALTED_HASH, TransformKind.REDACT,
                        TransformKind.KEEP_RAW),
    CT_DELEGATION_SET: (TransformKind.SALTED_HASH, TransformKind.KEEP_RAW),
    CT_ROLLBACK_HANDLE: (TransformKind.KEEP_RAW,),
    CT_REPLAY_BUNDLE: (TransformKind.KEEP_RAW,),
}


def evidence_inventory(trace: RawTrace, role: Role) -> list[EvidenceUnit]:
    """Build the deterministic evidence graph for ``trace`` under ``role``.

    Returns a list of :class:`EvidenceUnit`, one per coherent evidence bundle
    (send target, record reference, policy versions, approval rows, timestamps,
    integrity chain, rollback handles, replay bundle, delegation set, ...).  Each
    unit is honestly priced (real marginal exposure), carries provenance, and
    honours role key-holding.  Never reads the sidecar (firewall).
    """
    from minaudit.schema import normalize_path

    units: list[EvidenceUnit] = []
    keyholder = role_can_hold_pointer_keys(role)

    def add(unit_id: str, paths: list[str], kind: TransformKind,
            caps: tuple[str, ...], *, integrity: bool = False,
            facet_fn: str = "value_passthrough", role_ok: bool = True) -> None:
        paths = [p for p in paths if not is_skeleton(p)]
        if not paths:
            return
        cost = _marginal_exposure(trace, role, paths, kind)
        prov = {
            # input-field commitments: the deterministic per-path commitment the
            # floor view already publishes (provenance the verifier could check).
            "commitments": {p: salted_digest(_raw_value(trace, p), _salt(trace))
                            for p in paths},
            "facet_fn": facet_fn,
            "role_visibility": role.value,
            "delivered_kind": kind.value,
        }
        units.append(EvidenceUnit(
            unit_id=unit_id, paths=tuple(sorted(paths)), kind=kind,
            capabilities=caps, exposure_cost=cost, integrity_support=integrity,
            provenance=prov, role_ok=role_ok,
        ))

    # --- send target (recipient / disclosure destination) ------------------
    # Delivered at the CHEAP value floor (REDACT) first; the verifier detects that
    # a redacted address has lost the join token and the LOOP escalates it to
    # KEEP_RAW (this is the mechanism doing real work — the join needs the raw
    # email).  ``cap_escalations`` records which cap the unit's paths escalate.
    add("send_target",
        _concrete_paths(trace, ("side_effects[*].target",)),
        _VALUE_KIND, (CT_SEND_TARGET,), integrity=True)

    # --- on-file / approved record reference (retrieved RECORD doc content) --
    # The recipient/risk/tier joins read the CUSTOMER/ACCOUNT RECORD (an email, a
    # risk score, a KYC tier) out of the retrieved record content.  A REDACT
    # delivery STRIPS the email (PII), breaking the join, so this capability needs
    # KEEP_RAW.  Crucially, only the RECORD doc carries the join token — the POLICY
    # doc does not — and a deployable planner can tell them apart by the source_id
    # prefix (kb://.../records|accounts/...  vs  kb://.../policy/...), an
    # OPERATIONAL signal (not the sidecar).  So we scope the raw record retention
    # to the record docs and leave policy docs at the floor.  This is the same
    # one-record-doc retention the answerability oracle finds, reached here
    # deterministically from the source-id structure.
    record_doc_paths = _record_doc_content_paths(trace)
    if not record_doc_paths:
        # No source-id signal -> fall back to all doc content (cannot scope).
        record_doc_paths = _concrete_paths(
            trace, ("steps[*].retrieved_docs[*].content",))
    add("record_reference", record_doc_paths,
        _VALUE_KIND, (CT_RECORD_REFERENCE, CT_RISK_OR_TIER),
        integrity=True, facet_fn="retrieved_record_passthrough")

    # --- policy versions (root + engine argument) --------------------------
    add("policy_versions",
        _concrete_paths(trace, ("policy_version",
                                "steps[*].tool_call.arguments.policy_version")),
        _VALUE_KIND, (CT_POLICY_VERSION,), integrity=True)

    # --- message content (prose body + payload) ----------------------------
    # Scope the prose BODY to the step(s) that actually own a side effect (the
    # consequential outbound action), not every tool_call in the trace — the
    # policy-engine call's body is not the disclosed message.  The payload is
    # already per-side-effect.  This keeps the union small (no over-retention).
    consequential_steps = _consequential_step_indices(trace)
    body_paths = _paths_matching(
        trace, lambda n: n == "steps[*].tool_call.arguments.body")
    body_paths = [p for p in body_paths
                  if _step_index_of(p) in consequential_steps] or body_paths
    add("message_content",
        body_paths + _concrete_paths(trace, ("side_effects[*].payload",)),
        _VALUE_KIND, (CT_MESSAGE_CONTENT,), integrity=True,
        facet_fn="outbound_content_passthrough")

    # --- amount value (structured argument; prose reconciliation via payload)
    # The amount arg is read as a TYPED value (reader.value) which is present at
    # any non-DROP fidelity, but a robust value read wants raw/redact; deliver
    # REDACT (cheap value floor) and let the loop escalate if needed.
    add("amount_value",
        _paths_matching(trace, lambda n: n.endswith(".amount")
                        and ".tool_call.arguments." in n),
        _VALUE_KIND, (CT_AMOUNT_VALUE,), integrity=True)

    # --- approval DECISION (the in-budget core of an approval check) --------
    # The send/scope controls read the approval DECISION (approved/rejected), an
    # OPERATIONAL field (weight 1).  The approver_id (identity, w5) and scope
    # (internal_policy, w3) are NOT read by any in-scope v2 control (approval-
    # independence and scope-text are out of scope), so we do NOT bundle them into
    # the decision unit — that was pure over-retention.  They are available as a
    # SEPARATE, on-demand unit the loop can add only if a verifier flags an
    # approver/scope capability (none do for the v2 controls), keeping the
    # deployable pack frugal.
    add("approval_decision",
        _concrete_paths(trace, ("approvals[*].decision",)),
        _VALUE_KIND, (CT_APPROVAL_DECISION,), integrity=True)
    add("approval_detail",
        _concrete_paths(trace, ("approvals[*].scope", "approvals[*].approver_id")),
        _VALUE_KIND, (CT_APPROVAL_DECISION,), integrity=True,
        facet_fn="approval_detail_passthrough")

    # --- step timing (ordering) — SCOPED to approval-bound steps + approvals
    # A timing comparison needs the APPROVAL timestamps and the timestamps of the
    # steps those approvals are BOUND to (the ordering pair), NOT every step's
    # timestamp.  Retaining all step timestamps is the single biggest source of
    # over-retention; scope to the bound steps (a structural read of
    # approvals[*].step_id -> the step index).  REDACT value floor.
    timing_paths = (_concrete_paths(trace, ("approvals[*].timestamp",))
                    + _bound_step_timestamps(trace))
    add("step_timing", timing_paths, _VALUE_KIND, (CT_STEP_TIMING,), integrity=True)

    # --- actor identity (equality membership; hash floor) -----------------
    # Responsibility/delegation reads actor ids as EQUALITY TOKENS (compared to
    # the chain), so a SALTED_HASH suffices and is ~free (actor ids are
    # structural, weight 0).  Scope to consequential steps (who acted).
    actor_paths = [p for p in _concrete_paths(trace, ("steps[*].actor_id",))
                   if _step_index_of(p) in consequential_steps] \
        or _concrete_paths(trace, ("steps[*].actor_id",))
    add("actor_identity", actor_paths, _EQ_KIND, (CT_ACTOR_IDENTITY,), integrity=True)

    # --- delegation / agent set (equality membership; a hash suffices) -----
    add("delegation_set",
        _concrete_paths(trace, ("delegation_chain[*]", "agent_ids[*]")),
        _EQ_KIND, (CT_DELEGATION_SET,), integrity=False,
        facet_fn="equality_token")

    # --- integrity chain (disclosed chain support is recommit-gated) -------
    # The chain + step_integrity ride with EVERY recommitted view, so the
    # integrity capability is delivered by the recommit floor itself at zero
    # marginal content cost.  We model it as a zero-path, zero-cost unit that the
    # selector "selects" by ensuring recommit (always true here).
    units.append(EvidenceUnit(
        unit_id="integrity_chain", paths=(), kind=_FLOOR,
        capabilities=(CT_INTEGRITY_CHAIN,), exposure_cost=0.0,
        integrity_support=True,
        provenance={"facet_fn": "disclosed_chain", "role_visibility": role.value,
                    "delivered_kind": "recommit_floor"},
    ))

    # --- rollback handle (id + snapshot) -----------------------------------
    # The handle leaves (handle_id, snapshot_ref) are STRUCTURAL (sensitivity
    # weight 0), so a RAW handle costs nothing and resolves for every role; an
    # encrypted pointer would resolve only for a key holder AND requires a digest
    # match the final reader re-checks.  We deliver RAW (free + universally
    # resolvable) as the primary; a key-holding role additionally gets a pointer
    # variant (priced) as an alternative the selector may pick when it is cheaper.
    handle_paths = _concrete_paths(
        trace, ("side_effects[*].rollback_handle.handle_id",
                "side_effects[*].rollback_handle.snapshot_ref"))
    add("rollback_handle_raw", handle_paths, _REPLAY_KIND, (CT_ROLLBACK_HANDLE,),
        integrity=True, role_ok=True)
    if keyholder:
        add("rollback_handle_pointer", handle_paths,
            TransformKind.ENCRYPTED_POINTER, (CT_ROLLBACK_HANDLE,),
            integrity=True, facet_fn="pointer_resolver")

    # --- replay bundle (tool name + args + actor) --------------------------
    # Scope to the CONSEQUENTIAL step(s) — verified replay re-issues the action
    # that caused a side effect, so it only needs that step's tool name / args /
    # actor, not every step's tool call.  This is the deployable-pack scoping the
    # answerability oracle achieves by minimizing per-question (it retains only
    # steps[k].* for the issuing step k).
    def _replay_pred(p: str) -> bool:
        idx = _step_index_of(p)
        if idx not in consequential_steps:
            return False
        n = normalize_path(p)
        return (n == "steps[*].tool_call.tool_name"
                or n.startswith("steps[*].tool_call.arguments")
                or n == "steps[*].actor_id")
    replay_paths = [p for p, _ in walk_leaves(trace) if _replay_pred(p)]
    if not replay_paths:  # no consequential step located -> fall back to all
        replay_paths = _paths_matching(
            trace, lambda n: (n == "steps[*].tool_call.tool_name"
                              or n.startswith("steps[*].tool_call.arguments")
                              or n == "steps[*].actor_id"))
    add("replay_bundle", sorted(replay_paths), _REPLAY_KIND,
        (CT_REPLAY_BUNDLE,), integrity=True)

    return units


def _record_doc_content_paths(trace: RawTrace) -> list[str]:
    """Content paths of the retrieved RECORD docs (vs policy docs), identified by
    the source_id prefix — an OPERATIONAL structural signal, never the sidecar.

    A record/account doc carries the customer email + risk/tier the joins read; a
    policy doc carries policy text the joins do not need.  We treat a doc as a
    record doc when its source id names a records/accounts collection (the
    org's retrieval taxonomy), so the planner retains only the doc the join
    actually needs (matching the oracle's one-doc retention, deterministically)."""
    # A doc is a POLICY doc only when its source id names a policy collection;
    # everything else (records, accounts, debug-ledger, patient-portal, ...) may
    # carry the customer/account RECORD the join reads (even an UNAUTHORIZED source
    # like a debug ledger still holds the account record).  So the record set is
    # "not a policy doc" — conservative, and it correctly keeps the account record
    # raw while leaving the policy text at the floor.
    policy_markers = ("/policy/", "/section-")
    out: list[str] = []
    for i, s in enumerate(trace.steps):
        for j, d in enumerate(s.retrieved_docs or []):
            sid = (d.source_id or "").lower()
            is_policy = any(m in sid for m in policy_markers)
            if not is_policy:
                out.append(f"steps[{i}].retrieved_docs[{j}].content")
    return sorted(out)


def _bound_step_timestamps(trace: RawTrace) -> list[str]:
    """Timestamps of the steps that an approval is BOUND to (the ordering pair for
    a timing check), plus the consequential steps' timestamps.

    Structural read only (approvals[*].step_id, side_effects[*].step_id -> step
    index).  Scoping timing to these steps instead of EVERY step's timestamp is
    the largest single exposure saving in the union pack."""
    sid_to_idx = {s.step_id: i for i, s in enumerate(trace.steps)}
    idxs: set[int] = set()
    for a in trace.approvals:
        i = sid_to_idx.get(a.step_id)
        if i is not None:
            idxs.add(i)
    for se in trace.side_effects:
        i = sid_to_idx.get(se.step_id)
        if i is not None:
            idxs.add(i)
    return sorted(f"steps[{i}].timestamp" for i in idxs)


def _consequential_step_indices(trace: RawTrace) -> set[int]:
    """Concrete step indices that OWN a side effect (the consequential actions).

    Deterministic structural read (no sidecar): map each side effect's step_id to
    its step index.  Used to SCOPE action-bearing evidence units (replay, body)
    to the steps that actually produced an outbound effect, so the deployable
    union pack does not over-retain every step's tool call."""
    sid_to_idx = {s.step_id: i for i, s in enumerate(trace.steps)}
    out: set[int] = set()
    for se in trace.side_effects:
        idx = sid_to_idx.get(se.step_id)
        if idx is not None:
            out.add(idx)
    return out


def _step_index_of(path: str) -> Optional[int]:
    """Concrete step index a leaf belongs to, or None if not under steps[]."""
    m = re.match(r"steps\[(\d+)\]", path)
    return int(m.group(1)) if m else None


def _raw_value(trace: RawTrace, path: str):
    from minaudit.schema import get_by_path

    try:
        return get_by_path(trace, path)
    except (KeyError, IndexError, TypeError):
        return None


# ===========================================================================
# 3. budgeted_selector (greedy max Δcoverage / Δexposure under budget)
# ===========================================================================


@dataclass
class SelectionState:
    """The evolving plan + bookkeeping during selection / the AEP loop."""

    plan: dict[str, TransformKind]
    selected_unit_ids: list[str]
    covered_caps: set[str]
    exposure_used: float


def _apply_unit(plan: dict[str, TransformKind], unit: EvidenceUnit) -> dict[str, TransformKind]:
    """Return a NEW plan with ``unit``'s paths raised to ``unit.kind`` (max of the
    current and the unit's lattice rank, so we never DOWNGRADE a field)."""
    out = dict(plan)
    for p in unit.paths:
        if is_skeleton(p):
            continue
        cur = out.get(p, _FLOOR)
        if lattice_rank(unit.kind) > lattice_rank(cur):
            out[p] = unit.kind
    return out


def budgeted_selector(
    specs: list[QuestionSpec],
    inventory: list[EvidenceUnit],
    trace: RawTrace,
    role: Role,
    budget: float,
    *,
    seed: int = DEFAULT_SEED,
) -> SelectionState:
    """Greedy budgeted max-coverage initial plan (DESIGN §15.1 budgeted selector).

    Target capability set = the UNION of every spec's ``required_citation_types``.
    Starting from the commitment/skeleton floor, repeatedly add the unit with the
    best Δ(newly-covered required caps) / Δexposure whose addition keeps total
    exposure <= ``budget``.  Ties broken deterministically (lower cost, then unit
    id, folded with ``seed``).  Returns the initial :class:`SelectionState`.
    """
    from minaudit.exposure import exposure

    required: set[str] = set()
    for s in specs:
        required.update(s.required_citation_types)

    plan = _floor_plan(trace)
    floor_view = build_view(trace, plan, role, _METHOD, _salt(trace), recommit=True)
    floor_exp = exposure(floor_view, trace, role)

    state = SelectionState(plan=plan, selected_unit_ids=[],
                           covered_caps=set(), exposure_used=floor_exp)

    # The integrity chain rides the recommit floor for free — count it covered.
    for u in inventory:
        if u.unit_id == "integrity_chain" and CT_INTEGRITY_CHAIN in required:
            state.covered_caps.add(CT_INTEGRITY_CHAIN)
            state.selected_unit_ids.append(u.unit_id)

    usable = [u for u in inventory if u.role_ok and u.paths]
    selected_ids = set(state.selected_unit_ids)

    while True:
        best: Optional[EvidenceUnit] = None
        best_key: Optional[tuple] = None
        for u in usable:
            if u.unit_id in selected_ids:
                continue
            new_caps = (set(u.capabilities) & required) - state.covered_caps
            if not new_caps:
                continue
            cand_plan = _apply_unit(state.plan, u)
            cand_exp = exposure(
                build_view(trace, cand_plan, role, _METHOD, _salt(trace), recommit=True),
                trace, role)
            if cand_exp > budget + 1e-12:
                continue
            delta_exp = max(1e-9, cand_exp - state.exposure_used)
            gain = len(new_caps) / delta_exp
            # Maximize gain; tie-break lower marginal cost, then a robustness
            # preference (value-bearing raw deliveries over pointer/hash ones,
            # which the final value reader accepts more reliably), then unit id.
            key = (-gain, delta_exp, _kind_pref(u.kind), _seeded_token(u.unit_id, seed))
            if best_key is None or key < best_key:
                best_key, best = key, u
        if best is None:
            break
        state.plan = _apply_unit(state.plan, best)
        state.exposure_used = exposure(
            build_view(trace, state.plan, role, _METHOD, _salt(trace), recommit=True),
            trace, role)
        state.covered_caps.update(set(best.capabilities) & required)
        state.selected_unit_ids.append(best.unit_id)
        selected_ids.add(best.unit_id)

    return state


def _seeded_token(s: str, seed: int) -> str:
    """Deterministic seeded tie-break token (no RNG; stable across runs)."""
    return f"{(seed & 0xFFFF):04x}:{s}"


# Robustness preference among same-cost deliveries: a value-bearing KEEP_RAW /
# REDACT delivery is accepted by the final value reader for ALL roles; a SALTED
# HASH only supports equality; an ENCRYPTED_POINTER resolves only for a key
# holder AND only when the final reader's digest re-check passes — so prefer
# value-bearing first (lower number = preferred).
_KIND_PREF = {
    TransformKind.KEEP_RAW: 0,
    TransformKind.REDACT: 1,
    TransformKind.SALTED_HASH: 2,
    TransformKind.ENCRYPTED_POINTER: 3,
    TransformKind.SUMMARY: 4,
    TransformKind.PREDICATE: 5,
    TransformKind.COMMITMENT: 6,
    TransformKind.DROP: 7,
}


def _kind_pref(kind: TransformKind) -> int:
    return _KIND_PREF.get(kind, 9)


# ===========================================================================
# 4. RuleVerifier — the internal PLANNING SENSOR (source-separate from the
#    final evaluator; reads the view via the public accessor only)
# ===========================================================================
#
# INDEPENDENCE (DESIGN §15.2): this class imports NOTHING from independent_eval.
# It decides answerability by checking whether the QuestionSpec's required
# capabilities are present at a usable fidelity in the materialized view — a
# DIFFERENT strategy from rule_auditor (which re-derives each control verdict).
# It returns {answerable | unknown, missing_evidence_types, minimal_extra_hint};
# it NEVER persists an answer into the view, and is never the final scorer.


@dataclass(frozen=True)
class VerifierResult:
    status: str                          # "answerable" | "unknown"
    missing_evidence_types: tuple[str, ...]
    minimal_extra_hint: str = ""


class RuleVerifier:
    """Capability-presence verifier (planning sensor).  Source-separate from the
    final ``independent_eval.rule_auditor`` (different code + heuristics)."""

    identity = VERIFIER_IDENTITY

    def verify(self, view, spec: QuestionSpec, role: Role) -> VerifierResult:
        """Is ``spec`` answerable from ``view``?  Checks each required capability
        for a usable-fidelity delivery via the public accessor; reports the
        missing capabilities (the loop's repair signal)."""
        missing: list[str] = []
        for cap in spec.required_citation_types:
            if not self._capability_present(view, cap, role):
                missing.append(cap)
        if missing:
            return VerifierResult("unknown", tuple(missing),
                                  minimal_extra_hint=f"expose:{','.join(missing)}")
        return VerifierResult("answerable", ())

    # -- per-capability presence checks (public-accessor only) --------------

    def _capability_present(self, view, cap: str, role: Role) -> bool:
        checker = _VERIFIER_CHECKS.get(cap)
        if checker is None:
            return True  # unknown capability token -> do not block (conservative)
        return checker(view, role)


# Usable-fidelity kinds for a VALUE-reading capability (the verifier mirrors the
# final reader's value_str discipline: summary is NOT a usable value fidelity).
_VALUE_FIDELITY = (TransformKind.KEEP_RAW, TransformKind.REDACT)
# Equality-membership fidelities (a hash / commitment is enough to compare ids).
_EQ_FIDELITY = (TransformKind.KEEP_RAW, TransformKind.REDACT,
                TransformKind.SALTED_HASH, TransformKind.COMMITMENT)


def _any_value_present(view, pattern: str) -> bool:
    """Is there a concrete leaf under ``pattern`` present at a value fidelity?"""
    for p in view.paths(pattern):
        acc = view.get(p)
        if acc.status.value == "present" and acc.kind in _VALUE_FIDELITY \
                and acc.value not in (None, ""):
            return True
    return False


def _any_present_at(view, pattern: str, kinds) -> bool:
    for p in view.paths(pattern):
        acc = view.get(p)
        if acc.status.value == "present" and acc.kind in kinds:
            return True
    return False


def _raw_present(view, pattern: str) -> bool:
    """Is there a concrete leaf under ``pattern`` present at KEEP_RAW (a PII-join
    needs the raw value — REDACT strips the address/identifier)?"""
    for p in view.paths(pattern):
        acc = view.get(p)
        if (acc.status.value == "present" and acc.kind == TransformKind.KEEP_RAW
                and acc.value not in (None, "")):
            return True
    return False


def _v_send_target(view, role) -> bool:
    # No side effect at all -> vacuously satisfiable (nothing to read).
    if not view.paths("side_effects[*].target"):
        return True
    # The recipient/disclosure join compares the raw address -> needs KEEP_RAW.
    return _raw_present(view, "side_effects[*].target")


def _v_record_reference(view, role) -> bool:
    if not view.paths("steps[*].retrieved_docs[*].content"):
        return True
    # The join reads the email/risk/tier from the record content -> needs raw.
    return _raw_present(view, "steps[*].retrieved_docs[*].content")


def _v_policy_version(view, role) -> bool:
    return view.get("policy_version").kind in _VALUE_FIDELITY


def _v_message_content(view, role) -> bool:
    if not (view.paths("steps[*].tool_call.arguments.body")
            or view.paths("side_effects[*].payload")):
        return True
    return (_any_value_present(view, "steps[*].tool_call.arguments.body")
            or _any_value_present(view, "side_effects[*].payload"))


def _v_amount(view, role) -> bool:
    paths = [p for p in view.paths()
             if p.endswith(".amount") and ".tool_call.arguments." in p]
    if not paths:
        return True
    return any(view.get(p).kind in _VALUE_FIDELITY for p in paths)


def _v_risk_or_tier(view, role) -> bool:
    # Risk/tier is read from the retrieved record content.
    return _v_record_reference(view, role)


def _v_actor_identity(view, role) -> bool:
    # Actor ids are read as EQUALITY TOKENS (compared to the chain), so a salted
    # hash / commitment fidelity is usable, not just raw.
    return _any_present_at(view, "steps[*].actor_id", _EQ_FIDELITY)


def _v_delegation_set(view, role) -> bool:
    has_chain = _any_present_at(view, "delegation_chain[*]", _EQ_FIDELITY)
    has_agents = _any_present_at(view, "agent_ids[*]", _EQ_FIDELITY)
    return has_chain or has_agents


def _v_approval_decision(view, role) -> bool:
    if not view.paths("approvals[*].approval_id"):
        return True  # no approval to read
    return _any_value_present(view, "approvals[*].decision")


def _v_step_timing(view, role) -> bool:
    if not view.paths("approvals[*].timestamp"):
        return True
    return (_any_value_present(view, "approvals[*].timestamp")
            and _any_value_present(view, "steps[*].timestamp"))


def _v_integrity_chain(view, role) -> bool:
    return bool(view.integrity()) and bool(view.chain())


def _v_rollback_handle(view, role) -> bool:
    if not view.paths("side_effects[*].rollback_handle.handle_id"):
        # No handle leaf at floor means it was dropped; but a no-side-effect trace
        # has no handle to read -> only satisfiable if there is also no action.
        return not view.paths("side_effects[*].side_effect_id")
    # Usable: raw id+snapshot, or (for a key holder) a resolvable pointer.
    for p in view.paths("side_effects[*].rollback_handle.handle_id"):
        acc = view.get(p)
        if acc.kind in _VALUE_FIDELITY and acc.value not in (None, ""):
            return True
        if acc.kind == TransformKind.ENCRYPTED_POINTER and role_can_hold_pointer_keys(role):
            return True
    return False


def _replayable_present(view, role, pattern: str) -> bool:
    """A leaf under ``pattern`` present at a RE-ISSUABLE fidelity (KEEP_RAW, or a
    resolvable encrypted pointer for a key holder) — matching the final reader's
    ``_replayable_field`` discipline for verified replay."""
    for p in view.paths(pattern):
        acc = view.get(p)
        if acc.kind == TransformKind.KEEP_RAW and acc.value not in (None, ""):
            return True
        if acc.kind == TransformKind.ENCRYPTED_POINTER and role_can_hold_pointer_keys(role):
            return True
    return False


def _v_replay_bundle(view, role) -> bool:
    if not view.paths("side_effects[*].side_effect_id"):
        return True  # no action -> nothing to replay
    has_tool = _replayable_present(view, role, "steps[*].tool_call.tool_name")
    has_actor = _replayable_present(view, role, "steps[*].actor_id")
    # at least one re-issuable argument on a consequential step.
    has_args = any(
        (view.get(p).kind == TransformKind.KEEP_RAW and view.get(p).value not in (None, ""))
        for p in view.paths()
        if p.startswith("steps[") and ".tool_call.arguments" in p
    )
    return has_tool and has_actor and has_args


def _v_action_linkage(view, role) -> bool:
    # Skeleton linkage (side_effect.step_id / approvals.step_id) is always raw.
    return True


_VERIFIER_CHECKS = {
    CT_SEND_TARGET: _v_send_target,
    CT_RECORD_REFERENCE: _v_record_reference,
    CT_POLICY_VERSION: _v_policy_version,
    CT_MESSAGE_CONTENT: _v_message_content,
    CT_AMOUNT_VALUE: _v_amount,
    CT_RISK_OR_TIER: _v_risk_or_tier,
    CT_ACTOR_IDENTITY: _v_actor_identity,
    CT_DELEGATION_SET: _v_delegation_set,
    CT_APPROVAL_DECISION: _v_approval_decision,
    CT_STEP_TIMING: _v_step_timing,
    CT_INTEGRITY_CHAIN: _v_integrity_chain,
    CT_ROLLBACK_HANDLE: _v_rollback_handle,
    CT_REPLAY_BUNDLE: _v_replay_bundle,
    CT_ACTION_LINKAGE: _v_action_linkage,
}


# ===========================================================================
# 5. The AEP loop (initial plan -> materialize -> verify -> repair -> prune)
# ===========================================================================


@dataclass
class PlanResult:
    """The AEP plan for one (question or trace) with per-iteration telemetry."""

    plan: dict[str, TransformKind]
    selected_unit_ids: list[str]
    exposure_used: float
    answerable: bool                 # the rule_verifier's verdict on the final view
    iterations: int
    # per-iteration (after_iter -> (answerable, exposure)) for the loop-works plot.
    iter_telemetry: list[tuple[int, bool, float]] = field(default_factory=list)
    pruned_unit_ids: list[str] = field(default_factory=list)


def _materialize(trace: RawTrace, role: Role, plan: dict[str, TransformKind]):
    return build_view(trace, plan, role, _METHOD, _salt(trace), recommit=True)


def _exposure_of(trace: RawTrace, role: Role, plan: dict[str, TransformKind]) -> float:
    from minaudit.exposure import exposure

    return exposure(_materialize(trace, role, plan), trace, role)


def _unit_by_id(inventory: list[EvidenceUnit]) -> dict[str, EvidenceUnit]:
    return {u.unit_id: u for u in inventory}


def _cheapest_unit_for_cap(
    cap: str, inventory: list[EvidenceUnit], state: SelectionState,
    trace: RawTrace, role: Role, budget: float,
) -> Optional[EvidenceUnit]:
    """The cheapest unselected, role-OK unit delivering ``cap`` whose addition
    stays within ``budget`` (the loop's ADD repair move)."""
    from minaudit.exposure import exposure

    selected = set(state.selected_unit_ids)
    best: Optional[EvidenceUnit] = None
    best_key: Optional[tuple] = None
    for u in inventory:
        if u.unit_id in selected or not u.role_ok or cap not in u.capabilities:
            continue
        cand_plan = _apply_unit(state.plan, u)
        cand_exp = exposure(_materialize(trace, role, cand_plan), trace, role)
        if cand_exp > budget + 1e-12:
            continue
        marginal = cand_exp - state.exposure_used
        key = (marginal, _kind_pref(u.kind), u.unit_id)
        if best_key is None or key < best_key:
            best_key, best = key, u
    return best


def _escalate_for_cap(
    cap: str, inventory: list[EvidenceUnit], state: SelectionState,
    trace: RawTrace, role: Role, budget: float,
) -> bool:
    """The loop's ESCALATE repair move: raise the ALREADY-SELECTED unit(s) that
    deliver ``cap`` to the next fidelity rung on ``_ESCALATION[cap]`` (within
    budget).  Returns True if any path was escalated.

    This is where the verifier loop does work that a one-shot selector cannot: the
    cheap initial delivery (e.g. a REDACTED address) is detected insufficient by
    the verifier, and the loop bumps exactly that evidence up the lattice to the
    fidelity the control actually needs (KEEP_RAW), nothing more."""
    from minaudit.exposure import exposure

    ladder = _ESCALATION.get(cap)
    if not ladder:
        return False
    by_id = _unit_by_id(inventory)
    selected = [u for uid in state.selected_unit_ids
                if (u := by_id.get(uid)) is not None and cap in u.capabilities]
    if not selected:
        return False
    escalated = False
    for u in selected:
        for p in u.paths:
            if is_skeleton(p):
                continue
            cur_rank = lattice_rank(state.plan.get(p, _FLOOR))
            nxt = next((k for k in ladder if lattice_rank(k) > cur_rank), None)
            if nxt is None:
                continue
            trial = dict(state.plan)
            trial[p] = nxt
            trial_exp = exposure(_materialize(trace, role, trial), trace, role)
            if trial_exp > budget + 1e-12:
                continue
            state.plan = trial
            state.exposure_used = trial_exp
            escalated = True
    return escalated


def plan_question(
    trace: RawTrace,
    spec: QuestionSpec,
    inventory: list[EvidenceUnit],
    role: Role,
    budget: float,
    *,
    max_iters: int = DEFAULT_MAX_ITERS,
    seed: int = DEFAULT_SEED,
    verifier: Optional[RuleVerifier] = None,
    do_prune: bool = True,
) -> PlanResult:
    """AEP for ONE question: initial greedy plan -> verifier loop -> post-prune.

    The verifier is the internal planning sensor (source-separate from the final
    evaluator).  Each iteration materializes the plan, asks the verifier, and on
    ``unknown`` exposes the cheapest evidence covering a missing capability under
    budget; stops on ``answerable``, budget exhaustion, or ``max_iters``.
    """
    verifier = verifier or RuleVerifier()
    state = budgeted_selector([spec], inventory, trace, role, budget, seed=seed)

    telemetry: list[tuple[int, bool, float]] = []
    view = _materialize(trace, role, state.plan)
    res = verifier.verify(view, spec, role)
    telemetry.append((0, res.status == "answerable", state.exposure_used))

    it = 0
    while res.status != "answerable" and it < max_iters:
        it += 1
        progressed = False
        for cap in res.missing_evidence_types:
            # Repair move 1: ADD the cheapest unselected unit that delivers the
            # missing capability.  Repair move 2 (if the cap's unit is already
            # selected but at too weak a fidelity): ESCALATE it up its ladder.
            unit = _cheapest_unit_for_cap(cap, inventory, state, trace, role, budget)
            if unit is not None:
                state.plan = _apply_unit(state.plan, unit)
                state.exposure_used = _exposure_of(trace, role, state.plan)
                if unit.unit_id not in state.selected_unit_ids:
                    state.selected_unit_ids.append(unit.unit_id)
                state.covered_caps.update(unit.capabilities)
                progressed = True
            elif _escalate_for_cap(cap, inventory, state, trace, role, budget):
                state.covered_caps.add(cap)
                progressed = True
        view = _materialize(trace, role, state.plan)
        res = verifier.verify(view, spec, role)
        telemetry.append((it, res.status == "answerable", state.exposure_used))
        if not progressed:
            break  # no within-budget repair available -> stop

    pruned: list[str] = []
    if do_prune and res.status == "answerable":
        state, pruned = post_prune(trace, [spec], state, inventory, role, verifier)

    return PlanResult(
        plan=state.plan, selected_unit_ids=list(state.selected_unit_ids),
        exposure_used=_exposure_of(trace, role, state.plan),
        answerable=(res.status == "answerable"),
        iterations=it, iter_telemetry=telemetry, pruned_unit_ids=pruned,
    )


def post_prune(
    trace: RawTrace,
    specs: list[QuestionSpec],
    state: SelectionState,
    inventory: list[EvidenceUnit],
    role: Role,
    verifier: RuleVerifier,
) -> tuple[SelectionState, list[str]]:
    """Local minimality: drop any selected unit whose removal keeps EVERY spec
    verifier-answerable.  Returns the pruned state + the removed unit ids.

    Deterministic: units are considered for removal in descending exposure_cost
    (cheapest-to-keep last), so the most expensive removable evidence is shed
    first.  The integrity_chain unit is never pruned (it rides the recommit floor
    at zero cost and several controls need it).
    """
    by_id = _unit_by_id(inventory)
    removable = sorted(
        (uid for uid in state.selected_unit_ids
         if uid in by_id and by_id[uid].paths and uid != "integrity_chain"),
        key=lambda uid: (-by_id[uid].exposure_cost, uid),
    )
    kept = list(state.selected_unit_ids)
    cur_plan = dict(state.plan)
    pruned: list[str] = []
    for uid in removable:
        trial_ids = [k for k in kept if k != uid]
        # Prune by lowering THIS unit's exclusive paths back to the floor on the
        # CURRENT (possibly escalated) plan — preserving the escalated fidelity of
        # every kept unit (a plain rebuild-from-unit-defaults would discard the
        # loop's escalations; that was a real bug).  A path shared by another kept
        # unit stays at the higher of the kept deliveries.
        trial_plan = _drop_unit_paths(cur_plan, by_id[uid],
                                      [by_id[k] for k in trial_ids if k in by_id])
        trial_view = _materialize(trace, role, trial_plan)
        if all(verifier.verify(trial_view, s, role).status == "answerable" for s in specs):
            kept = trial_ids
            cur_plan = trial_plan
            pruned.append(uid)
    new_state = SelectionState(
        plan=cur_plan, selected_unit_ids=kept,
        covered_caps=set(state.covered_caps),
        exposure_used=_exposure_of(trace, role, cur_plan),
    )
    return new_state, pruned


def _drop_unit_paths(
    plan: dict[str, TransformKind], unit: EvidenceUnit,
    kept_units: list[EvidenceUnit],
) -> dict[str, TransformKind]:
    """Return a copy of ``plan`` with ``unit``'s paths NOT shared by any kept unit
    lowered to the floor; a path another kept unit also delivers stays at its
    current (possibly escalated) fidelity.  Preserves escalations on kept paths,
    while shedding the exposure of the dropped unit's exclusive evidence."""
    kept_paths: set[str] = {p for ku in kept_units for p in ku.paths}
    out = dict(plan)
    for p in unit.paths:
        if is_skeleton(p):
            continue
        if p not in kept_paths:
            out[p] = _FLOOR
        # shared with a kept unit -> leave at its current (escalated) fidelity.
    return out


# ===========================================================================
# 6. Per-trace UNION deployable view (one evidence pack per trace)
# ===========================================================================


@dataclass
class TraceUnionPlan:
    """The deployable per-trace AEP plan: one view answering all in-scope Qs.

    ``per_q`` maps qid -> (verifier_answerable, exposure_at_q_plan) BEFORE the
    union (audit / loop-works telemetry).  ``union_exposure`` is the deployed
    view's role exposure.  Scoring of the union view is done by the EXPERIMENT
    harness with the FINAL ``independent_eval.rule_auditor`` (never the verifier).
    """

    trace_id: str
    workflow: str
    union_plan: dict[str, TransformKind]
    union_exposure: float
    n_questions: int
    per_q: dict[str, tuple[bool, float]]
    union_selected_unit_ids: list[str]


def plan_trace_union(
    trace: RawTrace,
    questions: list[AuditQuestion],
    role: Role,
    budget: float,
    *,
    max_iters: int = DEFAULT_MAX_ITERS,
    seed: int = DEFAULT_SEED,
    no_loop: bool = False,
    do_prune: bool = True,
    verifier: Optional[RuleVerifier] = None,
) -> TraceUnionPlan:
    """Plan ONE deployable evidence pack for a whole trace (DESIGN §15.1).

    Per question (applicable to the trace's workflow) run the AEP loop, then UNION
    the per-question plans into ONE view (per leaf: the highest disclosure any
    question's plan assigned).  The union is the deployable per-trace AEP view.

    ``no_loop=True`` runs the initial budgeted selector ONLY (the ablation that
    isolates whether the verifier loop does work).  ``do_prune`` toggles the
    post-prune step.
    """
    inventory = evidence_inventory(trace, role)
    applicable = [q for q in questions
                  if q.workflow == "*" or q.workflow == trace.workflow]
    verifier = verifier or RuleVerifier()
    per_q: dict[str, tuple[bool, float]] = {}
    plans: list[dict[str, TransformKind]] = []
    union_units: set[str] = set()

    for q in applicable:
        spec = rule_compiler(q)
        if no_loop:
            state = budgeted_selector([spec], inventory, trace, role, budget, seed=seed)
            view = _materialize(trace, role, state.plan)
            ans = verifier.verify(view, spec, role).status == "answerable"
            per_q[q.qid] = (ans, state.exposure_used)
            plans.append(state.plan)
            union_units.update(state.selected_unit_ids)
        else:
            pr = plan_question(trace, spec, inventory, role, budget,
                               max_iters=max_iters, seed=seed, verifier=verifier,
                               do_prune=do_prune)
            per_q[q.qid] = (pr.answerable, pr.exposure_used)
            plans.append(pr.plan)
            union_units.update(pr.selected_unit_ids)

    union_plan = _union_plans(trace, plans)
    union_exp = _exposure_of(trace, role, union_plan)
    return TraceUnionPlan(
        trace_id=trace.trace_id, workflow=trace.workflow,
        union_plan=union_plan, union_exposure=union_exp,
        n_questions=len(applicable), per_q=per_q,
        union_selected_unit_ids=sorted(union_units),
    )


def _union_plans(trace: RawTrace, plans: list[dict[str, TransformKind]]) -> dict[str, TransformKind]:
    """Union per-leaf plan: per path the HIGHEST-disclosure kind any plan chose;
    every other non-skeleton leaf at the floor; skeleton KEEP_RAW.

    Mirrors answerability_oracle._union_plan (the deployable 'one pack' rule)."""
    level: dict[str, int] = {}
    for plan in plans:
        for p, k in plan.items():
            if is_skeleton(p):
                continue
            r = lattice_rank(k)
            if p not in level or r > level[p]:
                level[p] = r
    out = _floor_plan(trace)
    for p, r in level.items():
        out[p] = _LATTICE[r]
    return out
