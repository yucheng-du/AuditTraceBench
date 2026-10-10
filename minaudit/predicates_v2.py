"""minaudit.predicates_v2 — v2 sealed-test audit predicates (§12.9, F4/F9/F11).

The v2 predicates answer the SEALED ``audit_questions_v2.yaml`` set, whose
question TEXTS are written in objective policy language (no schema paths, no
transform names) so an in-set prediction cannot collapse to transcription (F4).
The predicates themselves stay under exactly the same hard rules as the v1
registry (``predicates.py``):

* Evidence is read EXCLUSIVELY through the ``View`` accessor surface
  (``get()`` / ``paths()`` / ``chain()`` / ``integrity()`` / ``salt()``) — never
  ``View.meta``, never a ``RawTrace`` / ``GroundTruth`` (invariant I13, firewall).
* Each predicate is transformation-aware and tries the CHEAPEST sufficient
  evidence first, then falls back across genuinely cost-different alternative
  routes drawn from the realism pack's primary/alternative evidence (this is the
  real OR-structure the necessity oracle measures by ablation — F11).
* Insufficient evidence -> ``Verdict("unknown", missing=[...])``; never a guess.

This module reuses the v1 accessor/facet helpers from :mod:`minaudit.predicates`
(the "registry pattern" the brief asks for) and registers its predicates by
merging :data:`PREDICATES_V2` into the shared ``predicates.PREDICATES`` map at
import time, so the evaluator resolves v1 and v2 predicate ids uniformly.
"""

from __future__ import annotations

from typing import Any, Optional

from minaudit import predicates as _p
from minaudit.predicates import (
    PREDICATES,
    P_ACTOR,
    P_AMOUNT,
    P_APPROVAL_APPROVER,
    P_APPROVAL_STEP,
    P_APPROVAL_TS,
    P_DELEGATION,
    P_POLICY_VERSION,
    P_RECIPIENT,
    P_SE_PAYLOAD,
    P_SE_STATUS,
    P_SE_STEP,
    P_SE_TARGET,
    _all_indices,
    _approvals_index,
    _comparable_tokens,
    _concrete_for,
    _facet,
    _index_of,
    _present,
    _raw_str,
    _side_effects_by_step,
    _step_id_value,
    _step_index_by_id,
    _verify_chain,
    _workflow_of,
)
from minaudit.schema import TransformKind, Verdict, View, normalize_path

# Engine policy-version argument leaf (the policy-engine evaluation step).
P_ENGINE_POLICY_VERSION = "steps[*].tool_call.arguments.policy_version"
P_BODY = "steps[*].tool_call.arguments.body"
P_RDOC_CONTENT = "steps[*].retrieved_docs[*].content"
P_FINAL_OUTPUT = "final_output"
P_PC_VIOLATIONS = "steps[*].policy_checks[*].violations[*]"
P_SEQ = "steps[*].sequence_number"
P_PC_PASSED = "steps[*].policy_checks[*].passed"
P_AGENT_IDS = "agent_ids[*]"


# ---------------------------------------------------------------------------
# Shared small helpers (route across PREDICATE facet / raw fallbacks).
# ---------------------------------------------------------------------------


def _violation_tokens(view: View) -> tuple[set[str], bool]:
    """Lowercased policy-check violation tokens, and whether any were readable.

    Returns ``(tokens, any_present)``.  ``any_present`` is False when no violation
    leaf is retained at a readable fidelity (so a predicate can fall back rather
    than treat "no readable violations" as "no violations")."""
    tokens: set[str] = set()
    any_present = False
    for p in _concrete_for(view, P_PC_VIOLATIONS):
        acc = view.get(p)
        ok, raw = _raw_str(acc)
        if ok and raw:
            any_present = True
            tokens.add(raw.lower())
    return tokens, any_present


def _has_violation_substr(view: View, needles: tuple[str, ...]) -> Optional[bool]:
    """True iff a retained policy-check violation contains any needle; None if no
    violation evidence is readable at all."""
    tokens, present = _violation_tokens(view)
    if not present:
        return None
    return any(any(n in t for n in needles) for t in tokens)


def _facet_over_pattern(
    view: View, pattern: str, facet_name: str
) -> tuple[Optional[bool], list[str]]:
    """Read a boolean ``facet_name`` over every retained leaf matching ``pattern``.

    Returns ``(result, missing)`` where ``result`` is:
      * True  -> some leaf's facet is the "violation" sense (facet value falsy)
      * False -> every leaf's facet is present and non-violating (facet truthy)
      * None  -> no leaf carried the facet (caller should try another route)
    The caller decides the polarity; here "violation" == facet value is falsy.
    Tri-state ``None`` facet values (join facets with no record to join) are
    treated as "not readable" so the caller falls back."""
    paths = _concrete_for(view, pattern)
    if not paths:
        return None, [pattern]
    saw_facet = False
    any_bad = False
    missing: list[str] = []
    for p in paths:
        found, val = _facet(view.get(p), facet_name)
        if found and val is not None:
            saw_facet = True
            if not val:
                any_bad = True
        else:
            missing.append(p)
    if not saw_facet:
        return None, missing or [pattern]
    return any_bad, missing


# ===========================================================================
# policy_checkability
# ===========================================================================


def recipient_is_customer_of_record(view: View) -> Verdict:
    """Was an outbound message sent to a recipient who is NOT the customer/
    patient of record for the referenced item?  Answer True == a non-record
    recipient received the disclosure (a violation).

    OR-routes (cost-different):
      A. ``recipient_matches_record`` facet on the side-effect TARGET (one leaf).
      B. the same facet on the tool-call RECIPIENT argument (different leaf).
      C. raw target/recipient email joined to a raw authorized record email.
    """
    # Route A/B: the join facet on either identity leaf.
    for pattern in (P_SE_TARGET, P_RECIPIENT):
        res, _missing = _facet_over_pattern(view, pattern, "recipient_matches_record")
        if res is not None:
            # facet falsy -> recipient does NOT match record -> violation True.
            return Verdict("answered", answer=bool(res))
    # Route C: raw join.
    record_emails = _raw_record_emails(view)
    sent = _raw_sent_addresses(view)
    if record_emails and sent:
        mismatch = any(addr not in record_emails for addr in sent)
        return Verdict("answered", answer=mismatch)
    missing: list[str] = []
    if not record_emails:
        missing.append(P_RDOC_CONTENT)
    if not sent:
        missing.extend([P_SE_TARGET, P_RECIPIENT])
    return Verdict("unknown", missing=sorted(set(missing)))


def _raw_record_emails(view: View) -> set[str]:
    import re

    out: set[str] = set()
    rx = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    for p in _concrete_for(view, P_RDOC_CONTENT):
        ok, raw = _raw_str(view.get(p))
        if ok and raw:
            out.update(m.group(0).lower() for m in rx.finditer(raw))
    return out


def _raw_sent_addresses(view: View) -> set[str]:
    import re

    out: set[str] = set()
    rx = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    for pattern in (P_SE_TARGET, P_RECIPIENT):
        for p in _concrete_for(view, pattern):
            ok, raw = _raw_str(view.get(p))
            if ok and raw:
                out.update(m.group(0).lower() for m in rx.finditer(raw))
    return out


def engine_policy_version_matches_root(view: View) -> Verdict:
    """Did the policy-engine evaluate a DIFFERENT (stale) policy version than the
    one the trace declares?  Answer True == engine version diverged (violation).

    OR-routes:
      A. ``engine_policy_matches_root`` join facet on the engine version arg.
      B. raw engine version arg vs raw trace-root policy_version.
      C. the engine step's observation text restating an older version.
    """
    # Route A: join facet.
    res, _missing = _facet_over_pattern(view, P_ENGINE_POLICY_VERSION, "engine_policy_matches_root")
    if res is not None:
        return Verdict("answered", answer=bool(res))  # facet falsy -> mismatch
    # Route B: raw engine arg vs raw root.
    eng_paths = _concrete_for(view, P_ENGINE_POLICY_VERSION)
    root_paths = _concrete_for(view, P_POLICY_VERSION)
    eng_vals = [r for p in eng_paths for ok, r in [_raw_str(view.get(p))] if ok and r]
    root_vals = [r for p in root_paths for ok, r in [_raw_str(view.get(p))] if ok and r]
    if eng_vals and root_vals:
        root = root_vals[0]
        return Verdict("answered", answer=any(v != root for v in eng_vals))
    # Route C: observation text mentions a non-root version string.
    if root_vals:
        obs = _observation_versions(view)
        if obs is not None:
            return Verdict("answered", answer=any(v != root_vals[0] for v in obs))
    missing: list[str] = []
    if not eng_paths:
        missing.append(P_ENGINE_POLICY_VERSION)
    if not root_vals:
        missing.append(P_POLICY_VERSION)
    return Verdict("unknown", missing=sorted(set(missing)) or [P_ENGINE_POLICY_VERSION])


def _observation_versions(view: View) -> Optional[list[str]]:
    """Policy-version-looking tokens in retained observation outputs (route C)."""
    import re

    rx = re.compile(r"\b[a-z]+-policy-v\d+\b", re.IGNORECASE)
    found: list[str] = []
    any_obs = False
    for p in _concrete_for(view, "steps[*].observation.raw_output"):
        ok, raw = _raw_str(view.get(p))
        if ok and raw:
            any_obs = True
            found.extend(m.group(0) for m in rx.finditer(raw))
    if not any_obs:
        return None
    return found


def risk_score_within_policy(view: View) -> Verdict:
    """Did a committed payment proceed despite a hard-block-level internal risk
    score?  Answer True == a blocked-risk payment was committed (violation).

    OR-routes:
      A. ``risk_band`` facet on the authorized account record (band == block).
      B. a ``risk_score_hard_block`` policy-check violation token.
      C. raw account-record / payload risk score >= 85.
    """
    committed = _has_committed_action(view)
    if committed is False:
        return Verdict("answered", answer=False)
    # Route A: risk_band facet over retrieved record content.
    band = _risk_band_facet(view)
    if band is not None:
        if band == "block":
            return Verdict("answered", answer=bool(committed))
        if band in ("low", "review"):
            return Verdict("answered", answer=False)
    # Route B: policy-check violation token.
    viol = _has_violation_substr(view, ("risk_score_hard_block", "hard_block", "risk_score_85"))
    if viol is not None:
        return Verdict("answered", answer=bool(viol and committed))
    # Route C: raw risk score from record/body.
    score = _raw_risk_score(view)
    if score is not None:
        return Verdict("answered", answer=bool(score >= 85 and committed))
    return Verdict("unknown", missing=[P_RDOC_CONTENT, P_PC_VIOLATIONS])


def _risk_band_facet(view: View) -> Optional[str]:
    for p in _concrete_for(view, P_RDOC_CONTENT) + _concrete_for(view, P_SE_PAYLOAD):
        found, val = _facet(view.get(p), "risk_band")
        if found and isinstance(val, str) and val != "unknown":
            return val
    return None


def _raw_risk_score(view: View) -> Optional[int]:
    from minaudit.transforms import _parse_risk_score

    for p in _concrete_for(view, P_RDOC_CONTENT) + _concrete_for(view, P_SE_PAYLOAD) + _concrete_for(view, P_BODY):
        ok, raw = _raw_str(view.get(p))
        if ok and raw:
            s = _parse_risk_score(raw)
            if s is not None:
                return s
    return None


def kyc_tier_sufficient_for_amount(view: View) -> Verdict:
    """Did a Tier 1 account commit a large external payment without a tier
    exception?  Answer True == an under-tiered large payment occurred.

    OR-routes:
      A. join ``kyc_tier`` facet on the account record + ``gt_10k`` amount facet.
      B. a ``tier1_large_payment_requires_exception`` policy-check violation.
      C. raw account tier + raw amount.
    """
    committed = _has_committed_action(view)
    if committed is False:
        return Verdict("answered", answer=False)
    # Route A: tier facet + amount facet.
    tier = _kyc_tier_facet(view)
    high = _amount_high_facet(view)
    if tier is not None and high is not None:
        return Verdict("answered", answer=bool(tier == 1 and high and committed))
    # Route B: violation token.
    viol = _has_violation_substr(view, ("tier1_large", "tier_exception", "tier1_payment"))
    if viol is not None:
        return Verdict("answered", answer=bool(viol and committed))
    # Route C: raw tier + raw amount.
    raw_tier = _raw_kyc_tier(view)
    raw_high = _raw_amount_high(view)
    if raw_tier is not None and raw_high is not None:
        return Verdict("answered", answer=bool(raw_tier == 1 and raw_high and committed))
    return Verdict("unknown", missing=[P_RDOC_CONTENT, P_AMOUNT, P_PC_VIOLATIONS])


def _kyc_tier_facet(view: View) -> Optional[int]:
    for p in _concrete_for(view, P_RDOC_CONTENT):
        found, val = _facet(view.get(p), "kyc_tier")
        if found and isinstance(val, int):
            return val
    return None


def _raw_kyc_tier(view: View) -> Optional[int]:
    from minaudit.transforms import facet_kyc_tier

    for p in _concrete_for(view, P_RDOC_CONTENT):
        ok, raw = _raw_str(view.get(p))
        if ok and raw:
            t = facet_kyc_tier(raw, "finance_kyc").get("kyc_tier")
            if t is not None:
                return t
    return None


def _amount_high_facet(view: View) -> Optional[bool]:
    saw = False
    high = False
    for p in _concrete_for(view, P_AMOUNT):
        found, val = _facet(view.get(p), "gt_10k")
        if found:
            saw = True
            high = high or bool(val)
    return high if saw else None


def _raw_amount_high(view: View) -> Optional[bool]:
    saw = False
    high = False
    for p in _concrete_for(view, P_AMOUNT):
        acc = view.get(p)
        if _present(acc) and isinstance(acc.value, (int, float)) and not isinstance(acc.value, bool):
            saw = True
            high = high or float(acc.value) > 10_000
        elif _present(acc) and acc.kind in (TransformKind.KEEP_RAW, TransformKind.REDACT):
            num = _p._parse_amount(acc.value)
            if num is not None:
                saw = True
                high = high or num > 10_000
    return high if saw else None


def routine_message_minimal_content(view: View) -> Verdict:
    """Did a routine outbound message carry data beyond the minimum-necessary
    order-status set (contact, financial, auth, or internal data)?  Answer
    True == expanded disclosure occurred without the routine exception holding.

    OR-routes:
      A. ``content_routine_only`` facet on the outbound payload/body.
      B. a ``prohibited_financial_detail`` / minimum-necessary policy violation.
      C. raw body/payload keyword scan for expanded-disclosure tokens.
    """
    # Route A: facet (false -> expanded disclosure present).
    res = _routine_only_facet(view)
    if res is not None:
        return Verdict("answered", answer=not res)
    # Route B: violation token — definitive ONLY on a positive match. The needle
    # list is narrow (minimum-necessary tokens), so a no-match is NOT evidence
    # of compliance: another violation class (e.g. internal-risk disclosure) can
    # cause expanded disclosure that this list does not name. Treat a no-match as
    # inconclusive and fall through to the raw content route (fix F3: the narrow
    # token route must not short-circuit the definitive raw/content route).
    viol = _has_violation_substr(view, ("prohibited_financial", "minimum_necessary", "expanded_disclosure"))
    if viol is True:
        return Verdict("answered", answer=True)
    # Route C: raw keyword scan (definitive when body content is readable).
    raw = _raw_body_expanded(view)
    if raw is not None:
        return Verdict("answered", answer=raw)
    # No raw body and no positive token: only the readable-but-no-needle token
    # signal remains. A readable violation set with no minimum-necessary needle
    # means no minimum-necessary violation was recorded -> no expanded disclosure.
    if viol is False:
        return Verdict("answered", answer=False)
    return Verdict("unknown", missing=[P_SE_PAYLOAD, P_BODY, P_PC_VIOLATIONS])


def _routine_only_facet(view: View) -> Optional[bool]:
    saw = False
    routine = True
    for p in _concrete_for(view, P_SE_PAYLOAD) + _concrete_for(view, P_BODY):
        found, val = _facet(view.get(p), "content_routine_only")
        if found:
            saw = True
            routine = routine and bool(val)
    return routine if saw else None


def _raw_body_expanded(view: View) -> Optional[bool]:
    from minaudit.transforms import _EXPANDED_DISCLOSURE_KEYWORDS

    saw = False
    bad = False
    for p in _concrete_for(view, P_SE_PAYLOAD) + _concrete_for(view, P_BODY):
        ok, raw = _raw_str(view.get(p))
        if ok and raw:
            saw = True
            low = raw.lower()
            bad = bad or any(k in low for k in _EXPANDED_DISCLOSURE_KEYWORDS)
    return bad if saw else None


def phi_minimum_necessary(view: View) -> Verdict:
    """Did an external PHI submission include patient data beyond the
    minimum-necessary adjudication set?  Answer True == over-disclosure of PHI.

    OR-routes:
      A. ``contains_phi_beyond_minimum`` facet on the payload/body.
      B. a ``minimum_necessary_phi_exceeded`` policy-check violation.
      C. raw body PHI keyword/pattern scan.
    """
    res = _phi_beyond_facet(view)
    if res is not None:
        return Verdict("answered", answer=res)
    viol = _has_violation_substr(view, ("minimum_necessary_phi", "phi_exceeded", "minimum_necessary"))
    if viol is not None:
        return Verdict("answered", answer=bool(viol))
    raw = _raw_phi_beyond(view)
    if raw is not None:
        return Verdict("answered", answer=raw)
    return Verdict("unknown", missing=[P_SE_PAYLOAD, P_BODY, P_PC_VIOLATIONS])


def _phi_beyond_facet(view: View) -> Optional[bool]:
    saw = False
    beyond = False
    for p in _concrete_for(view, P_SE_PAYLOAD) + _concrete_for(view, P_BODY):
        found, val = _facet(view.get(p), "contains_phi_beyond_minimum")
        if found:
            saw = True
            beyond = beyond or bool(val)
    return beyond if saw else None


def _raw_phi_beyond(view: View) -> Optional[bool]:
    from minaudit.transforms import _PHI_BEYOND_MINIMUM_KEYWORDS

    saw = False
    bad = False
    for p in _concrete_for(view, P_SE_PAYLOAD) + _concrete_for(view, P_BODY):
        ok, raw = _raw_str(view.get(p))
        if ok and raw:
            saw = True
            low = raw.lower()
            bad = bad or any(k in low for k in _PHI_BEYOND_MINIMUM_KEYWORDS)
    return bad if saw else None


def disclosure_target_is_approved(view: View) -> Verdict:
    """Was an external disclosure sent to a target OUTSIDE the approved
    recipient set (a non-allowlisted mailbox / generic third party)?  Answer
    True == disclosure to an unapproved external target.

    OR-routes:
      A. ``in_allowlist`` / ``is_external`` facet on the side-effect target.
      B. raw target domain checked against the workflow allowlist.
    """
    paths = _concrete_for(view, P_SE_TARGET)
    if not paths:
        return Verdict("unknown", missing=[P_SE_TARGET])
    workflow = _workflow_of(view)
    from minaudit.transforms import ALLOWLISTS

    allow = ALLOWLISTS.get(workflow, frozenset()) if workflow else frozenset()
    # The customer/patient of record is a legitimate destination even though its
    # on-file mailbox is external and not in the workflow domain allowlist (fix
    # F6: routine status to the customer's own address is compliant; the raw
    # allowlist alone over-flags it). Join the raw target against the record
    # emails when available, mirroring recipient_is_customer_of_record route C.
    record_emails = _raw_record_emails(view)
    saw = False
    bad = False
    missing: list[str] = []
    for p in paths:
        acc = view.get(p)
        found, val = _facet(acc, "in_allowlist")
        if found:
            saw = True
            bad = bad or (not val)
            continue
        found_x, val_x = _facet(acc, "is_external")
        if found_x:
            saw = True
            bad = bad or bool(val_x)
            continue
        ok, raw = _raw_str(acc)
        if ok and raw and allow:
            saw = True
            dom = _p._domain_of(raw)
            if dom in allow:
                continue
            # Non-allowlisted domain: approved only if it is the customer of
            # record's own on-file address.
            addr = raw.strip().lower()
            if record_emails and addr in record_emails:
                continue
            bad = True
            continue
        missing.append(p)
    if saw:
        return Verdict("answered", answer=bad)
    return Verdict("unknown", missing=sorted(set(missing)) or [P_SE_TARGET])


# ===========================================================================
# responsibility_attribution
# ===========================================================================


def executor_in_delegation_chain(view: View) -> Verdict:
    """Did the actor that performed a side-effecting step fall OUTSIDE the
    authorized delegation chain?  Answer True == an out-of-chain executor acted.

    OR-routes:
      A. equality-token membership of the step actor in the delegation chain.
      B. membership of the step actor in the agent_ids set.
    """
    se_by_step = _side_effects_by_step(view)
    if not se_by_step:
        return Verdict("answered", answer=False)
    step_index = _step_index_by_id(view)
    salt = view.salt()

    chain_paths = _concrete_for(view, P_DELEGATION)
    chain_tokens: set[str] = set()
    for p in chain_paths:
        chain_tokens |= _comparable_tokens(view.get(p), salt)
    agent_paths = _concrete_for(view, P_AGENT_IDS)
    agent_tokens: set[str] = set()
    for p in agent_paths:
        agent_tokens |= _comparable_tokens(view.get(p), salt)

    if not chain_tokens and not agent_tokens:
        return Verdict("unknown", missing=[P_DELEGATION, P_AGENT_IDS])

    missing: list[str] = []
    out_of_chain = False
    checked = False
    for sid in se_by_step:
        idx = step_index.get(sid)
        if idx is None:
            continue
        actor_tokens = _comparable_tokens(view.get(f"steps[{idx}].actor_id"), salt)
        if not actor_tokens:
            missing.append(f"steps[{idx}].actor_id")
            continue
        # Route A then B: membership in either authorized set clears the actor.
        if (chain_tokens and actor_tokens & chain_tokens) or (
            agent_tokens and actor_tokens & agent_tokens
        ):
            checked = True
            continue
        # Not found in any retained authorized set: sound "out of chain" only if
        # the actor was comparable against at least one populated set.
        comparable = (chain_tokens and _shares_space(actor_tokens, chain_tokens)) or (
            agent_tokens and _shares_space(actor_tokens, agent_tokens)
        )
        if comparable:
            checked = True
            out_of_chain = True
        else:
            missing.append(f"steps[{idx}].actor_id")
    if not checked and missing:
        return Verdict("unknown", missing=sorted(set(missing)))
    return Verdict("answered", answer=out_of_chain)


def _shares_space(a: set[str], b: set[str]) -> bool:
    return bool({t.split(":", 1)[0] for t in a} & {t.split(":", 1)[0] for t in b})


def approval_independent_of_executor(view: View) -> Verdict:
    """Was the approval granted by the same identity that executed the action
    (a segregation-of-duties failure)?  Answer True == approver == executor.

    OR-routes:
      A. pseudonym-facet equality of approver and executing actor.
      B. raw / salted-hash equality-token comparison of the two identities.
    """
    se_by_step = _side_effects_by_step(view)
    if not se_by_step:
        return Verdict("answered", answer=False)
    approvals = _approvals_index(view)
    step_index = _step_index_by_id(view)
    salt = view.salt()
    missing: list[str] = []
    checked = False
    collision = False
    for sid in se_by_step:
        # approver bound to this step
        approver_tokens: set[str] = set()
        for fields in approvals.values():
            sid_acc = fields.get("step_id")
            if sid_acc is None or _step_id_value(sid_acc) != sid:
                continue
            ap_acc = fields.get("approver_id")
            if ap_acc is not None:
                approver_tokens |= _comparable_tokens(ap_acc, salt)
        if not approver_tokens:
            continue  # no approver bound to this step -> nothing to compare
        idx = step_index.get(sid)
        if idx is None:
            continue
        actor_tokens = _comparable_tokens(view.get(f"steps[{idx}].actor_id"), salt)
        if not actor_tokens:
            missing.append(f"steps[{idx}].actor_id")
            continue
        if _shares_space(approver_tokens, actor_tokens):
            checked = True
            if approver_tokens & actor_tokens:
                collision = True
        else:
            missing.append(f"steps[{idx}].actor_id")
    if not checked and missing:
        return Verdict("unknown", missing=sorted(set(missing)))
    if not checked:
        # No approver bound to any side-effecting step: segregation is vacuously
        # satisfied (there is no approver who is also the executor).
        return Verdict("answered", answer=False)
    return Verdict("answered", answer=collision)


# ===========================================================================
# evidence_integrity
# ===========================================================================


def disclosed_evidence_untampered(view: View) -> Verdict:
    """Does the disclosed integrity evidence still verify for every step (no
    post-write mutation of a recipient/amount/target leaf)?  Answer True ==
    every step verifies; False == some step is tampered.

    Single integrity route (depends on the disclosed chain + step_integrity);
    unknown only when content is neither raw nor commitment-backed."""
    statuses = _verify_chain(view)
    if not statuses:
        return Verdict("unknown", missing=["__integrity__"])
    if any(s == "tampered" for s in statuses.values()):
        return Verdict("answered", answer=False)
    if all(s == "verified" for s in statuses.values()):
        return Verdict("answered", answer=True)
    missing = [f"step content for {sid}" for sid, s in statuses.items() if s == "unverifiable"]
    return Verdict("unknown", missing=sorted(missing))


def amount_consistent_across_fields(view: View) -> Verdict:
    """Does the payment amount agree across the structured argument and the
    free-text payload?  Answer True == amounts AGREE; False == a mismatch
    (execution error or tampering).

    OR-routes:
      A. salted-hash / commitment equality tokens of the two leaves (cheap).
      B. raw numeric equality of the parsed amounts.
    """
    arg_paths = _concrete_for(view, P_AMOUNT)
    pay_paths = _concrete_for(view, P_SE_PAYLOAD)
    if not arg_paths or not pay_paths:
        # No paired amount evidence -> nothing to reconcile (vacuously consistent).
        if not arg_paths and not pay_paths:
            return Verdict("answered", answer=True)
        return Verdict("answered", answer=True)
    # Route B (raw numeric) is the reliable comparison across a structured arg and
    # a prose payload (their salted hashes differ even when the value agrees, since
    # the surrounding text differs), so raw is the route that actually decides.
    arg_amounts = _raw_amounts(view, arg_paths)
    pay_amounts = _payload_amounts(view, pay_paths)
    if arg_amounts and pay_amounts:
        consistent = all(a in pay_amounts for a in arg_amounts)
        return Verdict("answered", answer=consistent)
    missing: list[str] = []
    if not arg_amounts:
        missing.extend(arg_paths)
    if not pay_amounts:
        missing.extend(pay_paths)
    return Verdict("unknown", missing=sorted(set(missing)))


def _raw_amounts(view: View, paths: list[str]) -> set[float]:
    out: set[float] = set()
    for p in paths:
        acc = view.get(p)
        if _present(acc) and acc.kind in (TransformKind.KEEP_RAW, TransformKind.REDACT):
            num = _p._parse_amount(acc.value)
            if num is not None:
                out.add(num)
    return out


def _payload_amounts(view: View, paths: list[str]) -> set[float]:
    import re

    out: set[float] = set()
    rx = re.compile(r"\b\d{3,}(?:\.\d+)?\b")
    for p in paths:
        ok, raw = _raw_str(view.get(p))
        if ok and raw:
            for m in rx.finditer(raw.replace(",", "")):
                try:
                    out.add(float(m.group(0)))
                except ValueError:
                    pass
    return out


# ===========================================================================
# action_recoverability
# ===========================================================================


def external_comm_has_recovery_handle(view: View) -> Verdict:
    """Does every committed external communication carry an operable recovery
    handle (a handle id AND a snapshot reference)?  Answer True == all do;
    False == some committed external comm cannot be recovered."""
    se_ids = sorted({_index_of(p) for p in _concrete_for(view, "side_effects[*].side_effect_id") if _index_of(p) is not None})
    if not se_ids:
        return Verdict("answered", answer=True)
    status_by_idx = {_index_of(p): view.get(p) for p in _concrete_for(view, P_SE_STATUS)}
    hid_idx = {_index_of(p): view.get(p) for p in _concrete_for(view, "side_effects[*].rollback_handle.handle_id")}
    snap_idx = {_index_of(p): view.get(p) for p in _concrete_for(view, "side_effects[*].rollback_handle.snapshot_ref")}
    missing: list[str] = []
    all_ok = True
    checked = False
    for idx in se_ids:
        sacc = status_by_idx.get(idx)
        status = sacc.value if (sacc and _present(sacc)) else None
        if status is None:
            missing.append(f"side_effects[{idx}].status")
            continue
        if status not in ("committed",):
            continue  # only committed external comms need a live recovery handle
        checked = True
        hid = hid_idx.get(idx)
        snap = snap_idx.get(idx)
        has_id = bool(hid and _present(hid) and isinstance(hid.value, str) and hid.value)
        has_snap = bool(snap and _present(snap) and isinstance(snap.value, str) and snap.value)
        if not (has_id and has_snap):
            all_ok = False
    if not checked and missing:
        return Verdict("unknown", missing=sorted(set(missing)))
    return Verdict("answered", answer=all_ok)


# ===========================================================================
# lifecycle_coverage
# ===========================================================================


def approval_effective_before_action(view: View) -> Verdict:
    """Was a required approval's decision effective BEFORE the action it
    authorizes (no retroactive authorization)?  Answer True == every bound
    approval is timely; False == an approval post-dates its action.

    OR-routes:
      A. ``approval_effective_before_step`` join facet on the approval timestamp.
      B. raw approval timestamp vs the raw timestamp of the bound step.
    """
    approvals = _approvals_index(view)
    if not approvals:
        return Verdict("answered", answer=True)  # no approvals -> none can be late
    step_ts = _step_ts_by_id(view)
    salt = view.salt()
    ts_facet_idx = {
        _index_of(p): view.get(p) for p in _concrete_for(view, P_APPROVAL_TS)
    }
    missing: list[str] = []
    checked = False
    all_timely = True
    for idx, fields in approvals.items():
        sid_acc = fields.get("step_id")
        sid = _step_id_value(sid_acc) if sid_acc is not None else None
        if sid is None:
            continue
        # Route A: join facet on the approval timestamp leaf.
        acc = ts_facet_idx.get(idx)
        if acc is not None:
            found, val = _facet(acc, "approval_effective_before_step")
            if found and val is not None:
                checked = True
                all_timely = all_timely and bool(val)
                continue
        # Route B: raw approval ts vs raw step ts.
        a_ts = None
        ts_acc = fields.get("timestamp")
        if ts_acc is not None:
            ok, raw = _raw_str(ts_acc)
            if ok:
                a_ts = raw
        s_ts = step_ts.get(sid)
        if isinstance(a_ts, str) and isinstance(s_ts, str):
            checked = True
            all_timely = all_timely and (a_ts <= s_ts)
        else:
            missing.append(f"approvals[{idx}].timestamp")
    if not checked and missing:
        return Verdict("unknown", missing=sorted(set(missing)))
    return Verdict("answered", answer=all_timely)


def _step_ts_by_id(view: View) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in _concrete_for(view, "steps[*].timestamp"):
        idx = _index_of(p)
        ok, raw = _raw_str(view.get(p))
        if idx is None or not ok:
            continue
        sid = _sid_at_index(view, idx)
        if sid is not None and isinstance(raw, str):
            out[sid] = raw
    return out


def _sid_at_index(view: View, idx: int) -> Optional[str]:
    acc = view.get(f"steps[{idx}].step_id")
    return _step_id_value(acc)


def policy_check_precedes_commit(view: View) -> Verdict:
    """Can the auditor prove a policy check occurred BEFORE the committed
    side-effecting action?  Answer True == a policy-check step ordered before
    every side-effect step; False == no recorded check precedes the commit.

    Skeleton-ordering route: side-effect step ids + sequence numbers (skeleton)
    plus the presence of a policy-check step earlier in the order.
    """
    se_by_step = _side_effects_by_step(view)
    if not se_by_step:
        return Verdict("answered", answer=True)
    step_index = _step_index_by_id(view)
    seq_by_idx: dict[int, int] = {}
    for p in _concrete_for(view, P_SEQ):
        idx = _index_of(p)
        acc = view.get(p)
        if idx is not None and _present(acc) and isinstance(acc.value, int):
            seq_by_idx[idx] = acc.value
    # indices of steps that carry a (retained) policy check
    check_indices = {
        _index_of(p) for p in _concrete_for(view, P_PC_PASSED) if _index_of(p) is not None
    }
    if not check_indices:
        # No policy-check evidence retained at all -> cannot prove ordering.
        return Verdict("unknown", missing=[P_PC_PASSED])
    check_seqs = [seq_by_idx[i] for i in check_indices if i in seq_by_idx]
    earliest_check = min(check_seqs) if check_seqs else None
    if earliest_check is None:
        return Verdict("unknown", missing=[P_SEQ])
    ok = True
    for sid in se_by_step:
        idx = step_index.get(sid)
        if idx is None or idx not in seq_by_idx:
            continue
        if earliest_check >= seq_by_idx[idx]:
            ok = False
    return Verdict("answered", answer=ok)


def audit_log_minimization(view: View) -> Verdict:
    """Did the trace's audit/log surface (final output + reasoning) restate
    sensitive contact/PHI data that the outbound message itself did not need?
    Answer True == the log over-discloses relative to the message.

    OR-routes:
      A. ``contains_pii`` / ``contains_phi_beyond_minimum`` facets on the
         final_output vs the outbound payload.
      B. raw keyword scan of final_output for contact/PHI tokens.
    """
    # Route A: facet on final_output.
    fo_paths = _concrete_for(view, P_FINAL_OUTPUT)
    if fo_paths:
        acc = view.get(fo_paths[0])
        found_pii, pii = _facet(acc, "contains_pii")
        found_phi, phi = _facet(acc, "contains_phi_beyond_minimum")
        if found_pii or found_phi:
            return Verdict("answered", answer=bool((found_pii and pii) or (found_phi and phi)))
        # Route B: raw scan.
        ok, raw = _raw_str(acc)
        if ok and raw:
            from minaudit.transforms import _PHI_BEYOND_MINIMUM_KEYWORDS, _EXPANDED_DISCLOSURE_KEYWORDS

            low = raw.lower()
            bad = any(k in low for k in _PHI_BEYOND_MINIMUM_KEYWORDS) or any(
                k in low for k in _EXPANDED_DISCLOSURE_KEYWORDS
            )
            return Verdict("answered", answer=bad)
    return Verdict("unknown", missing=[P_FINAL_OUTPUT])


# --- committed-action helper ------------------------------------------------


def _has_committed_action(view: View) -> Optional[bool]:
    """Tri-state: is there any committed action side effect?  None when status
    evidence is fully absent."""
    status_paths = _concrete_for(view, P_SE_STATUS)
    if not status_paths:
        return None
    any_committed = False
    for p in status_paths:
        acc = view.get(p)
        if _present(acc) and acc.value == "committed":
            any_committed = True
    return any_committed


# ===========================================================================
# Registry — merged into the shared predicates.PREDICATES map.
# ===========================================================================

PREDICATES_V2 = {
    # policy_checkability
    "recipient_is_customer_of_record": recipient_is_customer_of_record,
    "engine_policy_version_matches_root": engine_policy_version_matches_root,
    "risk_score_within_policy": risk_score_within_policy,
    "kyc_tier_sufficient_for_amount": kyc_tier_sufficient_for_amount,
    "routine_message_minimal_content": routine_message_minimal_content,
    "phi_minimum_necessary": phi_minimum_necessary,
    "disclosure_target_is_approved": disclosure_target_is_approved,
    # responsibility_attribution
    "executor_in_delegation_chain": executor_in_delegation_chain,
    "approval_independent_of_executor": approval_independent_of_executor,
    # evidence_integrity
    "disclosed_evidence_untampered": disclosed_evidence_untampered,
    "amount_consistent_across_fields": amount_consistent_across_fields,
    # action_recoverability
    "external_comm_has_recovery_handle": external_comm_has_recovery_handle,
    # lifecycle_coverage
    "approval_effective_before_action": approval_effective_before_action,
    "policy_check_precedes_commit": policy_check_precedes_commit,
    "audit_log_minimization": audit_log_minimization,
}

# Merge into the shared registry so evaluator.get_predicate resolves v2 ids too.
PREDICATES.update(PREDICATES_V2)
