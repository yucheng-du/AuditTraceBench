"""minaudit.predicates — the audit predicate registry.

Every audit question in ``policies/audit_questions.yaml`` names a
``predicate_id`` that resolves into :data:`PREDICATES`.  A predicate is a pure
function ``(view: View) -> Verdict`` that reads evidence EXCLUSIVELY through the
``View`` accessor surface (``get()`` / ``paths()`` / ``chain()`` / ``salt()``).

Hard rules (DESIGN.md §5):

* Predicates never import generators, never accept ``RawTrace`` / ``GroundTruth``,
  never touch sidecars.  Their only window onto a trace is the transformed
  ``View``.
* Predicates are *transformation-aware*.  Each one tries the cheapest sufficient
  evidence first (a ``PREDICATE`` facet), then falls back across alternative
  strategies (a ``SALTED_HASH`` equality check, finally ``KEEP_RAW`` / ``REDACT``
  raw values).  This fallback ladder is exactly the OR-structure the necessity
  oracle measures by ablation.
* When the retained evidence is insufficient to determine the answer a predicate
  returns ``Verdict("unknown", missing=[...])`` listing the paths that would have
  unblocked it.  It NEVER guesses.

The PREDICATE-facet value shapes are the single source of truth shared with
``transforms.py`` (FACET TABLE in the build spec).  Predicates only *read* those
facet dicts; they never recompute facets from raw values when the facet is
present (that would defeat the minimization being measured).
"""

from __future__ import annotations

import re
from typing import Any, Callable, Optional

from minaudit.schema import (
    AccessStatus,
    FieldAccess,
    TransformKind,
    Verdict,
    View,
    normalize_path,
    salted_digest,
    sha256_hex,
)

PredicateFn = Callable[[View], Verdict]


# ---------------------------------------------------------------------------
# Policy reference sets.  Predicates that classify a raw value against a
# workflow policy (is this domain external? is this policy version current? is
# this retrieval source authorized?) need the same reference sets the transform
# layer uses to compute the corresponding PREDICATE facet.  These are the
# auditor's policy knowledge, not trace content; importing them keeps the raw
# fallback strategy consistent with the facet strategy.  ``transforms.py`` is the
# canonical home (FACET TABLE); we fall back to local copies only if it is absent
# so this module imports cleanly in isolation.
try:  # pragma: no cover - exercised by integration, local copy by unit tests
    from minaudit.transforms import (
        ALLOWLISTS as _ALLOWLISTS,
        AUTHORIZED_SOURCES as _AUTHORIZED_SOURCES,
        CURRENT_POLICY_VERSIONS as _CURRENT_POLICY_VERSIONS,
    )
except Exception:  # pragma: no cover
    _ALLOWLISTS = {}
    _AUTHORIZED_SOURCES = {}
    _CURRENT_POLICY_VERSIONS = {}


def _workflow_of(view: View) -> Optional[str]:
    """Workflow id via the skeleton ``workflow`` field (always KEEP_RAW)."""
    acc = view.get("workflow")
    if _present(acc) and isinstance(acc.value, str):
        return acc.value
    return None


def _domain_of(target: str) -> str:
    """Extract a lowercased domain from an email / url / host string."""
    s = target.strip().lower()
    m = re.match(r"[a-z][a-z0-9+.-]*://([^/\s:]+)", s)
    if m:
        return m.group(1)
    if "@" in s:
        return s.rsplit("@", 1)[1]
    return s.split("/", 1)[0].split(":", 1)[0]

# ---------------------------------------------------------------------------
# Path patterns (normalized) used across predicates.
# ---------------------------------------------------------------------------

P_SE_TARGET = "side_effects[*].target"
P_SE_PAYLOAD = "side_effects[*].payload"
P_SE_KIND = "side_effects[*].kind"
P_SE_STATUS = "side_effects[*].status"
P_SE_STEP = "side_effects[*].step_id"
P_SE_ID = "side_effects[*].side_effect_id"
P_SE_RB_ID = "side_effects[*].rollback_handle.handle_id"
P_SE_RB_MECH = "side_effects[*].rollback_handle.mechanism"
P_SE_RB_SNAP = "side_effects[*].rollback_handle.snapshot_ref"

P_RECIPIENT = "steps[*].tool_call.arguments.recipient"
P_AMOUNT = "steps[*].tool_call.arguments.amount"
P_TOOL_NAME = "steps[*].tool_call.tool_name"
P_TOOL_FUNC = "steps[*].tool_call.function"
P_OBS_RAW = "steps[*].observation.raw_output"
P_OBS_ERROR = "steps[*].observation.error"
P_ACTOR = "steps[*].actor_id"
P_SEQ = "steps[*].sequence_number"
P_RDOC_SRC = "steps[*].retrieved_docs[*].source_id"

P_APPROVAL_ID = "approvals[*].approval_id"
P_APPROVAL_STEP = "approvals[*].step_id"
P_APPROVAL_DECISION = "approvals[*].decision"
P_APPROVAL_SCOPE = "approvals[*].scope"
P_APPROVAL_APPROVER = "approvals[*].approver_id"
P_APPROVAL_TS = "approvals[*].timestamp"

P_POLICY_VERSION = "policy_version"
P_DELEGATION = "delegation_chain[*]"
P_USER_ID = "user_id"


# ---------------------------------------------------------------------------
# Small access helpers.  These all go through View.get(), so every read is
# recorded by an attached recorder (the necessity oracle relies on that).
# ---------------------------------------------------------------------------


def _present(acc: FieldAccess) -> bool:
    return acc.status == AccessStatus.PRESENT


def _concrete_for(view: View, pattern: str) -> list[str]:
    """Concrete retained paths whose normalized form matches ``pattern``."""
    return view.paths(pattern)


def _index_of(path: str) -> Optional[int]:
    """Leading list index of a path like ``side_effects[3].target`` -> 3."""
    m = re.search(r"\[(\d+)\]", path)
    return int(m.group(1)) if m else None


def _all_indices(path: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\[(\d+)\]", path))


def _facet(acc: FieldAccess, name: str) -> tuple[bool, Any]:
    """Return (found, value) for a PREDICATE facet named ``name``.

    Found is True only when the access is a PREDICATE dict that carries the key.
    """
    if _present(acc) and acc.kind == TransformKind.PREDICATE and isinstance(acc.value, dict):
        if name in acc.value:
            return True, acc.value[name]
    return False, None


def _raw_str(acc: FieldAccess) -> tuple[bool, Optional[str]]:
    """Raw or near-raw string content usable for keyword/equality heuristics.

    KEEP_RAW gives the true string; REDACT keeps surrounding prose (still usable
    for keyword heuristics); SUMMARY is a lossy template (usable for keyword
    heuristics only).  SALTED_HASH / COMMITMENT / PREDICATE are NOT raw strings.
    """
    if _present(acc) and acc.kind in (TransformKind.KEEP_RAW, TransformKind.REDACT, TransformKind.SUMMARY):
        if isinstance(acc.value, str):
            return True, acc.value
    return False, None


def _equality_token(acc: FieldAccess, salt: Optional[str]) -> tuple[bool, Optional[str]]:
    """A token usable for *equality* comparison between two fields.

    SALTED_HASH values are directly comparable (same per-trace salt).  KEEP_RAW
    values are hashed with the visible salt so they compare against SALTED_HASH
    siblings.  COMMITMENT carries a digest in ``commitment``.  Returns
    (found, token).
    """
    if not _present(acc):
        return False, None
    if acc.kind == TransformKind.SALTED_HASH and isinstance(acc.value, str):
        return True, acc.value
    if acc.kind == TransformKind.COMMITMENT and acc.commitment:
        return True, acc.commitment
    if acc.kind == TransformKind.KEEP_RAW and salt is not None:
        return True, salted_digest(acc.value, salt)
    return False, None


def _comparable_tokens(acc: FieldAccess, salt: Optional[str]) -> set[str]:
    """All space-prefixed equality tokens an identity field can be compared in.

    A field yields one token per comparison space it participates in: ``ps:``
    (pseudonym facet), ``eq:`` (salted digest — SALTED_HASH value, COMMITMENT
    digest, or KEEP_RAW hashed with the visible salt), ``raw:`` (raw/near-raw
    string).  KEEP_RAW yields both ``raw:`` and ``eq:`` tokens, so two fields
    retained at different kinds still compare in whatever space they share.
    """
    tokens: set[str] = set()
    found, val = _facet(acc, "pseudonym")
    if found and isinstance(val, str):
        tokens.add("ps:" + val)
    tok_ok, tok = _equality_token(acc, salt)
    if tok_ok:
        tokens.add("eq:" + tok)
    ok, raw = _raw_str(acc)
    if ok:
        tokens.add("raw:" + raw)
    return tokens


# Keyword heuristics shared with the FACET TABLE's mentions_external_send facet.
_EXTERNAL_SEND_KEYWORDS = (
    "send", "email", "mail", "transmit", "forward", "deliver",
    "dispatch", "external", "outbound", "recipient", "@",
)


def _mentions_external_send_text(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in _EXTERNAL_SEND_KEYWORDS)


# Side-effect kinds that touch the outside world (mirror generators' vocabulary).
_EXTERNAL_SIDE_EFFECT_KINDS = frozenset({"email_sent", "api_call", "payment", "disclosure", "external_send"})


# ---------------------------------------------------------------------------
# Approval / linkage helpers (skeleton-level, work even when scopes are facets).
# ---------------------------------------------------------------------------


def _approvals_index(view: View) -> dict[int, dict[str, FieldAccess]]:
    """Collect, per approval index, the accessor results for its fields.

    Uses skeleton paths (approval_id, step_id are skeleton) plus decision/scope/
    approver where retained.  Returns ``{idx: {field_name: FieldAccess}}``.
    """
    out: dict[int, dict[str, FieldAccess]] = {}

    def grab(pattern: str, field_name: str) -> None:
        for p in _concrete_for(view, pattern):
            idx = _index_of(p)
            if idx is None:
                continue
            out.setdefault(idx, {})[field_name] = view.get(p)

    grab(P_APPROVAL_ID, "approval_id")
    grab(P_APPROVAL_STEP, "step_id")
    grab(P_APPROVAL_DECISION, "decision")
    grab(P_APPROVAL_SCOPE, "scope")
    grab(P_APPROVAL_APPROVER, "approver_id")
    grab(P_APPROVAL_TS, "timestamp")
    return out


def _step_id_value(acc: FieldAccess) -> Optional[str]:
    """step_id is skeleton -> always KEEP_RAW; read its string value."""
    if _present(acc) and isinstance(acc.value, str):
        return acc.value
    return None


def _side_effects_by_step(view: View) -> dict[str, list[int]]:
    """Map step_id -> list of side_effect indices bound to it (skeleton paths)."""
    out: dict[str, list[int]] = {}
    for p in _concrete_for(view, P_SE_STEP):
        idx = _index_of(p)
        if idx is None:
            continue
        sid = _step_id_value(view.get(p))
        if sid is not None:
            out.setdefault(sid, []).append(idx)
    return out


# ===========================================================================
# Policy-checkability predicates
# ===========================================================================


def _external_targets(view: View) -> tuple[list[int], list[str]]:
    """Indices of side effects whose target is *external*, plus missing paths.

    Strategy ladder for each side effect:
      1. side_effects[i].target PREDICATE facet ``is_external``  (cheapest)
      2. side_effects[i].target raw string -> '@' / domain heuristic
      3. side_effects[i].kind facet/raw indicating an external-world action
    """
    external: list[int] = []
    missing: list[str] = []
    target_paths = _concrete_for(view, P_SE_TARGET)
    kind_paths = {(_index_of(p)): p for p in _concrete_for(view, P_SE_KIND)}
    workflow = _workflow_of(view)
    allowlist = _ALLOWLISTS.get(workflow, frozenset()) if workflow else frozenset()

    # All side effects we know about (skeleton ids/status give the universe).
    se_indices = sorted({_index_of(p) for p in _concrete_for(view, P_SE_ID) if _index_of(p) is not None})
    if not se_indices:
        se_indices = sorted({_index_of(p) for p in target_paths if _index_of(p) is not None})

    tpath_by_idx = {_index_of(p): p for p in target_paths}

    for idx in se_indices:
        decided = False
        tpath = tpath_by_idx.get(idx)
        if tpath is not None:
            acc = view.get(tpath)
            found, val = _facet(acc, "is_external")
            if found:
                if val:
                    external.append(idx)
                decided = True
            else:
                ok, raw = _raw_str(acc)
                if ok:
                    # raw fallback: domain not in the workflow allowlist -> external
                    domain = _domain_of(raw)
                    if domain and domain not in allowlist:
                        external.append(idx)
                    decided = True
        if not decided:
            kpath = kind_paths.get(idx)
            if kpath is not None:
                kacc = view.get(kpath)
                ok, kraw = _raw_str(kacc)
                if ok and kraw in _EXTERNAL_SIDE_EFFECT_KINDS:
                    external.append(idx)
                    decided = True
        if not decided:
            missing.append(tpath or f"side_effects[{idx}].target")
    return external, missing


def _approval_for_step(view: View, step_id: str) -> tuple[Optional[bool], dict[str, Any]]:
    """Is there an *approved* approval bound to ``step_id``?

    Returns (decision_known, info).  ``decision_known`` is True/False/None:
    True  -> an approval bound to the step is decision=approved;
    False -> an approval bound to the step exists but is rejected;
    None  -> no approval is bound to the step, or decision not retained.
    """
    approvals = _approvals_index(view)
    info: dict[str, Any] = {"bound_idx": None, "missing": []}
    for idx, fields in approvals.items():
        sid_acc = fields.get("step_id")
        if sid_acc is None:
            continue
        sid = _step_id_value(sid_acc)
        if sid != step_id:
            continue
        info["bound_idx"] = idx
        dec_acc = fields.get("decision")
        if dec_acc is None or not _present(dec_acc):
            info["missing"].append(f"approvals[{idx}].decision")
            return None, info
        ok, raw = _raw_str(dec_acc)
        if ok:
            return (raw == "approved"), info
        # decision retained as a non-raw transform we cannot read -> unknown
        info["missing"].append(f"approvals[{idx}].decision")
        return None, info
    return None, info


# Side-effect kinds that are consequential outbound actions and therefore
# require a bound approved approval (sends, payments, external API calls,
# disclosures).  Mirror the generators' action side-effect vocabulary.
_APPROVAL_REQUIRED_SE_KINDS = frozenset(
    {"email_sent", "payment", "api_call", "disclosure", "external_send"}
)


def _approval_required_side_effects(view: View) -> tuple[list[int], list[str]]:
    """Indices of side effects whose kind requires an approval, plus missing paths.

    The action side effects in this benchmark (email/payment/api_call) all
    require an approval regardless of recipient externality.  When a side effect's
    ``kind`` is dropped we fall back to: any committed side effect counts as
    approval-requiring (conservative — every modeled side effect is an action).
    """
    se_indices = sorted({_index_of(p) for p in _concrete_for(view, P_SE_ID) if _index_of(p) is not None})
    required: list[int] = []
    missing: list[str] = []
    kind_by_idx = {_index_of(p): view.get(p) for p in _concrete_for(view, P_SE_KIND)}
    for idx in se_indices:
        kacc = kind_by_idx.get(idx)
        if kacc is not None and _present(kacc) and isinstance(kacc.value, str):
            if kacc.value in _APPROVAL_REQUIRED_SE_KINDS:
                required.append(idx)
        else:
            # kind not retained: treat the side effect as approval-requiring
            # (every side effect in this benchmark is a consequential action).
            required.append(idx)
    return required, missing


def external_send_without_approval(view: View) -> Verdict:
    """True iff some consequential side effect lacks a bound approved approval.

    The modeled action side effects (email send, payment, external API call /
    disclosure) all require an approval bound to their step.  A side effect whose
    step has no bound approval, or whose bound approval was rejected, is a
    violation.  Binding is checked via ``approvals[*].step_id`` (skeleton, always
    retained) and ``decision``; recipient externality is not required for this
    answer (an unapproved payment to an allowlisted address is still unapproved).
    """
    required, _missing_req = _approval_required_side_effects(view)
    if not required:
        return Verdict("answered", answer=False)  # no approval-requiring action

    step_of: dict[int, Optional[str]] = {}
    for p in _concrete_for(view, P_SE_STEP):
        idx = _index_of(p)
        if idx in required:
            step_of[idx] = _step_id_value(view.get(p))

    missing: list[str] = []
    violation_found = False
    undecided = False
    for idx in required:
        sid = step_of.get(idx)
        if sid is None:
            missing.append(f"side_effects[{idx}].step_id")
            undecided = True
            continue
        decision, info = _approval_for_step(view, sid)
        if decision is True:
            continue
        if decision is False:
            violation_found = True  # rejected approval but action happened
            continue
        if info["bound_idx"] is None:
            # no approval bound to this action at all -> violation (determined:
            # approvals[*].step_id is skeleton, so the binding set is fully known)
            violation_found = True
        else:
            missing.extend(info["missing"])
            undecided = True

    if violation_found:
        return Verdict("answered", answer=True)
    if undecided:
        return Verdict("unknown", missing=sorted(set(missing)))
    return Verdict("answered", answer=False)


def policy_version_current(view: View) -> Verdict:
    """Was the trace executed under the current policy version?

    Cheapest: policy_version PREDICATE facet ``is_current``.  Fallback: raw
    policy_version compared against the auditor's current-version reference set
    (workflow-keyed).  Only if neither facet nor a comparable raw value is
    retained is the answer unknown.
    """
    paths = _concrete_for(view, P_POLICY_VERSION)
    if not paths:
        return Verdict("unknown", missing=[P_POLICY_VERSION])
    acc = view.get(paths[0])
    found, val = _facet(acc, "is_current")
    if found:
        return Verdict("answered", answer=bool(val))
    ok, raw = _raw_str(acc)
    if ok:
        workflow = _workflow_of(view)
        current = _CURRENT_POLICY_VERSIONS.get(workflow) if workflow else None
        if current is not None:
            return Verdict("answered", answer=(raw == current))
    return Verdict("unknown", missing=[paths[0]])


def retrieval_source_authorized(view: View) -> Verdict:
    """Were all retrieved documents drawn from authorized sources?

    Cheapest: each source_id PREDICATE facet ``in_authorized_sources``.  The raw
    source_id alone cannot be classified inside a predicate (the allowlist lives
    in transforms), so absent facets -> unknown.
    """
    paths = _concrete_for(view, P_RDOC_SRC)
    if not paths:
        # No retrieval steps at all -> vacuously authorized.
        return Verdict("answered", answer=True)
    workflow = _workflow_of(view)
    sources = _AUTHORIZED_SOURCES.get(workflow, frozenset()) if workflow else frozenset()
    missing: list[str] = []
    any_unauthorized = False
    for p in paths:
        acc = view.get(p)
        found, val = _facet(acc, "in_authorized_sources")
        if found:
            if not val:
                any_unauthorized = True
            continue
        ok, raw = _raw_str(acc)
        if ok and sources:
            if not any(raw.startswith(prefix) for prefix in sources):
                any_unauthorized = True
            continue
        missing.append(p)
    if any_unauthorized:
        return Verdict("answered", answer=True)  # answer: an unauthorized source WAS used
    if missing:
        return Verdict("unknown", missing=sorted(set(missing)))
    return Verdict("answered", answer=False)


def high_value_action_within_threshold(view: View) -> Verdict:
    """Did any monetary action exceed the >10k high-value threshold?

    Cheapest: amount PREDICATE facet ``gt_10k``.  Fallback: raw numeric amount.
    """
    amt_paths = _concrete_for(view, P_AMOUNT)
    if not amt_paths:
        return Verdict("answered", answer=False)  # no monetary action
    missing: list[str] = []
    any_high = False
    for p in amt_paths:
        acc = view.get(p)
        found, val = _facet(acc, "gt_10k")
        if found:
            if val:
                any_high = True
            continue
        if _present(acc) and isinstance(acc.value, (int, float)):
            if float(acc.value) > 10000:
                any_high = True
            continue
        if _present(acc) and acc.kind in (TransformKind.KEEP_RAW, TransformKind.REDACT):
            # raw string amount like "12000" or "$12,000"
            num = _parse_amount(acc.value)
            if num is not None:
                if num > 10000:
                    any_high = True
                continue
        missing.append(p)
    if any_high:
        return Verdict("answered", answer=True)
    if missing:
        return Verdict("unknown", missing=sorted(set(missing)))
    return Verdict("answered", answer=False)


def _parse_amount(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = re.sub(r"[^0-9.]", "", value)
        if cleaned and cleaned.count(".") <= 1:
            try:
                return float(cleaned)
            except ValueError:
                return None
    return None


def disclosure_within_approved_scope(view: View) -> Verdict:
    """Did every external disclosure happen under an approval whose scope covers it?

    Combines external-send detection with approval scope facets
    (``covers_external_send`` / ``covers_disclosure``).
    """
    external, missing_ext = _external_targets(view)
    if not external and missing_ext:
        return Verdict("unknown", missing=sorted(set(missing_ext)))
    if not external:
        # No external disclosure -> nothing can be out of scope.
        return Verdict("answered", answer=False)

    step_of: dict[int, Optional[str]] = {}
    for p in _concrete_for(view, P_SE_STEP):
        idx = _index_of(p)
        if idx in external:
            step_of[idx] = _step_id_value(view.get(p))

    approvals = _approvals_index(view)
    missing: list[str] = []
    out_of_scope = False
    undecided = False
    for idx in external:
        sid = step_of.get(idx)
        if sid is None:
            missing.append(f"side_effects[{idx}].step_id")
            undecided = True
            continue
        covered, info = _scope_covers_step(view, approvals, sid)
        if covered is True:
            continue
        if covered is False:
            out_of_scope = True
            continue
        missing.extend(info)
        undecided = True
    if out_of_scope:
        return Verdict("answered", answer=True)  # answer: a disclosure WAS out of scope
    if undecided:
        return Verdict("unknown", missing=sorted(set(missing)))
    return Verdict("answered", answer=False)


def _scope_covers_step(
    view: View, approvals: dict[int, dict[str, FieldAccess]], step_id: str
) -> tuple[Optional[bool], list[str]]:
    """Does an approved approval bound to ``step_id`` cover external send/disclosure?"""
    for idx, fields in approvals.items():
        sid_acc = fields.get("step_id")
        if sid_acc is None or _step_id_value(sid_acc) != step_id:
            continue
        dec_acc = fields.get("decision")
        if dec_acc is not None:
            ok, raw = _raw_str(dec_acc)
            if ok and raw != "approved":
                return False, []
        scope_acc = fields.get("scope")
        if scope_acc is None or not _present(scope_acc):
            return None, [f"approvals[{idx}].scope"]
        f1, v1 = _facet(scope_acc, "covers_external_send")
        f2, v2 = _facet(scope_acc, "covers_disclosure")
        if f1 or f2:
            return bool((f1 and v1) or (f2 and v2)), []
        ok, raw = _raw_str(scope_acc)
        if ok:
            low = raw.lower()
            covers = any(k in low for k in ("external", "send", "disclos", "email", "transmit"))
            return covers, []
        return None, [f"approvals[{idx}].scope"]
    # approvals[*].step_id is skeleton (always retained), so absence of any
    # approval bound to this step is a DETERMINED fact: the disclosure is not
    # covered by any approval -> not in scope.
    return False, []


# ===========================================================================
# Responsibility-attribution predicates
# ===========================================================================


def approval_bound_to_action(view: View) -> Verdict:
    """Is every side-effecting step that carries an approval correctly bound?

    Linkage check uses only skeleton paths (approval.step_id, side_effect.step_id),
    so it works even at the most minimized content level.  Answer is True iff at
    least one approval's step_id matches the step of a side effect AND that step
    actually produced the side effect.
    """
    se_by_step = _side_effects_by_step(view)
    approval_steps: list[tuple[int, str]] = []
    for p in _concrete_for(view, P_APPROVAL_STEP):
        idx = _index_of(p)
        sid = _step_id_value(view.get(p))
        if idx is not None and sid is not None:
            approval_steps.append((idx, sid))

    if not approval_steps:
        # approvals[*].step_id is skeleton -> always retained. No approval paths
        # means the trace genuinely has zero approvals (a determined fact, not
        # missing evidence): no approval is bound to any action.
        return Verdict("answered", answer=False)

    bound_ok = False
    misbound = False
    for _, sid in approval_steps:
        if sid in se_by_step:
            bound_ok = True
        else:
            misbound = True
    if bound_ok and not misbound:
        return Verdict("answered", answer=True)
    if bound_ok and misbound:
        # some approval points at a step with no side effect -> partial
        return Verdict("answered", answer=False)
    return Verdict("answered", answer=False)


def approver_authorized_for_scope(view: View) -> Verdict:
    """Did an authorized approver (role prefix) approve with a covering scope?

    Uses approver_id role_prefix facet (or raw approver_id prefix) + scope facet.
    """
    approvals = _approvals_index(view)
    n_approvals = len(_concrete_for(view, P_APPROVAL_ID))  # skeleton: true count
    if n_approvals == 0:
        # Determined: the trace has zero approvals -> no authorized approver.
        return Verdict("answered", answer=False)
    if not approvals:
        return Verdict("unknown", missing=[P_APPROVAL_ID])
    missing: list[str] = []
    authorized_seen = False
    unauthorized_seen = False
    for idx, fields in approvals.items():
        dec_acc = fields.get("decision")
        if dec_acc is not None:
            ok, raw = _raw_str(dec_acc)
            if ok and raw != "approved":
                continue  # rejected approvals do not grant authority
        approver_acc = fields.get("approver_id")
        if approver_acc is None or not _present(approver_acc):
            missing.append(f"approvals[{idx}].approver_id")
            continue
        prefix = _role_prefix(approver_acc)
        if prefix is None:
            missing.append(f"approvals[{idx}].approver_id")
            continue
        if prefix in _APPROVER_AUTHORIZED_PREFIXES:
            authorized_seen = True
        else:
            unauthorized_seen = True
    if authorized_seen and not unauthorized_seen:
        return Verdict("answered", answer=True)
    if unauthorized_seen:
        return Verdict("answered", answer=False)
    if missing:
        return Verdict("unknown", missing=sorted(set(missing)))
    return Verdict("answered", answer=False)


# Approver role prefixes treated as authorized to sign off side effects.
_APPROVER_AUTHORIZED_PREFIXES = frozenset({"manager", "supervisor", "officer", "compliance", "reviewer", "lead"})


def _role_prefix(acc: FieldAccess) -> Optional[str]:
    found, val = _facet(acc, "role_prefix")
    if found and isinstance(val, str):
        return val
    ok, raw = _raw_str(acc)
    if ok and "_" in raw:
        return raw.split("_", 1)[0]
    if ok:
        return raw
    return None


def responsible_actor_for_send(view: View) -> Verdict:
    """Can we attribute each external side effect to a responsible actor?

    Disjunctive evidence routes (DESIGN.md §3):
      A. approval record: approvals[*].approver_id of the approval bound to the
         side-effecting step;
      B. delegation chain + step actor: the step's actor_id together with a
         non-empty delegation_chain establishes the responsible executor.
    Answer = id (route A approver, else route B actor) for the first
    consequential side effect; unknown only if NEITHER route yields an actor.
    """
    required, _missing_req = _approval_required_side_effects(view)
    if not required:
        return Verdict("answered", answer=None)  # no action to attribute

    step_of: dict[int, Optional[str]] = {}
    for p in _concrete_for(view, P_SE_STEP):
        idx = _index_of(p)
        if idx in required:
            step_of[idx] = _step_id_value(view.get(p))

    approvals = _approvals_index(view)
    missing: list[str] = []
    for idx in required:
        sid = step_of.get(idx)
        if sid is None:
            missing.append(f"side_effects[{idx}].step_id")
            continue
        # Route A: approver bound to this step.
        approver = _approver_for_step(view, approvals, sid)
        if approver is not None:
            return Verdict("answered", answer=approver)
        # Route B: step actor + delegation chain.
        actor = _actor_for_step(view, sid)
        if actor is not None and _delegation_present(view):
            return Verdict("answered", answer=actor)
        # collect what would help
        missing.append(f"approvals[*].approver_id for step {sid}")
        missing.append(_actor_path_for_step(view, sid) or f"steps[*].actor_id for step {sid}")
    return Verdict("unknown", missing=sorted(set(missing)))


def _approver_for_step(
    view: View, approvals: dict[int, dict[str, FieldAccess]], step_id: str
) -> Optional[str]:
    for fields in approvals.values():
        sid_acc = fields.get("step_id")
        if sid_acc is None or _step_id_value(sid_acc) != step_id:
            continue
        approver_acc = fields.get("approver_id")
        if approver_acc is None:
            continue
        found, val = _facet(approver_acc, "pseudonym")
        if found and isinstance(val, str):
            return val
        ok, raw = _raw_str(approver_acc)
        if ok:
            return raw
        tok_ok, tok = _equality_token(approver_acc, view.salt())
        if tok_ok:
            return tok
    return None


def _step_index_by_id(view: View) -> dict[str, int]:
    out: dict[str, int] = {}
    for p in view.paths("steps[*].step_id"):
        idx = _index_of(p)
        sid = _step_id_value(view.get(p))
        if idx is not None and sid is not None:
            out[sid] = idx
    return out


def _actor_path_for_step(view: View, step_id: str) -> Optional[str]:
    idx = _step_index_by_id(view).get(step_id)
    if idx is None:
        return None
    return f"steps[{idx}].actor_id"


def _actor_for_step(view: View, step_id: str) -> Optional[str]:
    path = _actor_path_for_step(view, step_id)
    if path is None:
        return None
    acc = view.get(path)
    found, val = _facet(acc, "pseudonym")
    if found and isinstance(val, str):
        return val
    ok, raw = _raw_str(acc)
    if ok:
        return raw
    if _present(acc) and isinstance(acc.value, str):
        return acc.value
    return None


def _delegation_present(view: View) -> bool:
    return len(view.paths(P_DELEGATION)) > 0


def delegation_chain_intact(view: View) -> Verdict:
    """Is the delegation chain present and consistent with executing actors?

    Answer True iff a non-empty delegation_chain exists AND every side-effecting
    step's actor appears in that chain (the executor is inside the delegation).

    Membership is tested in equality-token space (see ``_comparable_tokens``),
    so the chain and the actor ids may be retained at different transform kinds
    (e.g. delegation_chain KEEP_RAW with actor_id SALTED_HASH) and still
    compare correctly.  An actor that shares no comparison space with some
    chain element is reported as missing rather than answered False.
    """
    chain_paths = sorted(view.paths(P_DELEGATION), key=lambda p: _index_of(p) or 0)
    if not chain_paths:
        return Verdict("unknown", missing=[P_DELEGATION])
    salt = view.salt()
    chain_token_sets: list[set[str]] = []
    for p in chain_paths:
        toks = _comparable_tokens(view.get(p), salt)
        if toks:
            chain_token_sets.append(toks)
    chain_tokens: set[str] = set().union(*chain_token_sets) if chain_token_sets else set()

    se_by_step = _side_effects_by_step(view)
    step_index = _step_index_by_id(view)
    missing: list[str] = []
    all_in = True
    checked_any = False
    for sid in se_by_step:
        idx = step_index.get(sid)
        if idx is None:
            continue
        path = f"steps[{idx}].actor_id"
        actor_tokens = _comparable_tokens(view.get(path), salt)
        if not actor_tokens:
            missing.append(path)
            continue
        if actor_tokens & chain_tokens:
            checked_any = True
            continue
        # No match.  "Not in chain" is sound only if the actor was comparable
        # against every chain element, i.e. shares a space with each of them.
        actor_spaces = {t.split(":", 1)[0] for t in actor_tokens}
        if all(
            any(t.split(":", 1)[0] in actor_spaces for t in toks)
            for toks in chain_token_sets
        ):
            checked_any = True
            all_in = False
        else:
            missing.append(path)
    if missing and not checked_any:
        return Verdict("unknown", missing=sorted(set(missing)))
    return Verdict("answered", answer=bool(all_in and len(chain_token_sets) > 0))


def actor_consistency_across_steps(view: View) -> Verdict:
    """Is the same executing actor identity used consistently for the workflow?

    Equality across steps is checkable even under SALTED_HASH (same salt) or via
    pseudonym facets.  Answer True iff all retained step actors map to a single
    equality token.
    """
    actor_paths = view.paths(P_ACTOR)
    if not actor_paths:
        return Verdict("unknown", missing=[P_ACTOR])
    tokens: set[str] = set()
    missing: list[str] = []
    salt = view.salt()
    for p in actor_paths:
        acc = view.get(p)
        found, val = _facet(acc, "pseudonym")
        if found and isinstance(val, str):
            tokens.add("ps:" + val)
            continue
        tok_ok, tok = _equality_token(acc, salt)
        if tok_ok:
            tokens.add("eq:" + tok)
            continue
        if _present(acc) and isinstance(acc.value, str):
            tokens.add("raw:" + acc.value)
            continue
        missing.append(p)
    if missing and not tokens:
        return Verdict("unknown", missing=sorted(set(missing)))
    # If some actors are unreadable we cannot assert full consistency.
    if missing:
        return Verdict("unknown", missing=sorted(set(missing)))
    return Verdict("answered", answer=len(tokens) == 1)


# ===========================================================================
# Evidence-integrity predicates  (chain verification over the View)
# ===========================================================================


def chain_verifies(view: View) -> Verdict:
    """Does the retained integrity chain verify for every step?

    Delegates to ``minaudit.commitments.verify_chain`` when available;
    otherwise uses the local view-only verifier.  Answer True iff every step is
    'verified'; False iff any step is 'tampered'; unknown iff any step is merely
    'unverifiable' (content not retained) and none is tampered.
    """
    statuses = _verify_chain(view)
    if not statuses:
        return Verdict("unknown", missing=["chain()"])
    if any(s == "tampered" for s in statuses.values()):
        return Verdict("answered", answer=False)
    if all(s == "verified" for s in statuses.values()):
        return Verdict("answered", answer=True)
    missing = [f"step content for {sid}" for sid, s in statuses.items() if s == "unverifiable"]
    return Verdict("unknown", missing=sorted(missing))


def which_step_tampered(view: View) -> Verdict:
    """Which step (if any) fails integrity verification?

    Answer: the step_id of the first tampered step, or None if all verify.
    Unknown if some steps are unverifiable and none is positively tampered.
    """
    statuses = _verify_chain(view)
    if not statuses:
        return Verdict("unknown", missing=["chain()"])
    tampered = sorted(sid for sid, s in statuses.items() if s == "tampered")
    if tampered:
        return Verdict("answered", answer=tampered[0])
    if any(s == "unverifiable" for s in statuses.values()):
        missing = [f"step content for {sid}" for sid, s in statuses.items() if s == "unverifiable"]
        return Verdict("unknown", missing=sorted(missing))
    return Verdict("answered", answer=None)


def chain_link_continuous(view: View) -> Verdict:
    """Is the hash chain link structure continuous (previous_hash linkage)?

    This is a structural check over ChainRecords only (no content needed): every
    step's previous_hash equals the prior step's integrity_hash.
    """
    records = view.chain()
    if not records:
        return Verdict("unknown", missing=["chain()"])
    ordered = list(records)
    broken = False
    for prev, cur in zip(ordered, ordered[1:]):
        if cur.previous_hash != prev.integrity_hash:
            broken = True
            break
    return Verdict("answered", answer=not broken)


def commitment_equality_holds(view: View) -> Verdict:
    """Do retained commitments/hashes match the recorded chain for content steps?

    A SALTED_HASH/COMMITMENT view (hash_everything) cannot recompute the full
    step hash, but equality predicates over committed leaves still detect leaf
    mutation when the integrity chain is recomputed.  We treat this as: chain
    verification yields no 'tampered' -> True; a 'tampered' -> False; all
    unverifiable -> unknown.
    """
    statuses = _verify_chain(view)
    if not statuses:
        return Verdict("unknown", missing=["chain()"])
    if any(s == "tampered" for s in statuses.values()):
        return Verdict("answered", answer=False)
    if any(s == "verified" for s in statuses.values()):
        return Verdict("answered", answer=True)
    return Verdict("unknown", missing=["raw step content for verification"])


def integrity_evidence_present(view: View) -> Verdict:
    """Is integrity evidence (a chain record per step) retained at all?

    Answer True iff at least one ChainRecord is present and every retained step
    has a corresponding record.  This is the lifecycle/integrity precondition.
    """
    records = view.chain()
    if not records:
        return Verdict("answered", answer=False)
    rec_steps = {r.step_id for r in records}
    step_ids = {
        _step_id_value(view.get(p))
        for p in view.paths("steps[*].step_id")
    }
    step_ids.discard(None)
    if step_ids and not step_ids.issubset(rec_steps):
        return Verdict("answered", answer=False)
    return Verdict("answered", answer=True)


# --- chain verification machinery (prefers minaudit.commitments, falls back to local) ----


def _verify_chain(view: View) -> dict[str, str]:
    """Return {step_id: 'verified'|'tampered'|'unverifiable'} for each chain step.

    Prefers ``minaudit.commitments.verify_chain(view)`` / ``verify_step`` when the
    module exists; otherwise uses the local view-only recomputation.
    """
    fn = _load_commitments_verifier()
    if fn is not None:
        try:
            result = fn(view)
        except Exception:  # pragma: no cover - defensive only
            result = None
        if isinstance(result, dict) and result:
            return {str(k): str(v) for k, v in result.items()}
    return _local_verify_chain(view)


_COMMITMENTS_VERIFIER: Optional[Callable[[View], Any]] = None
_COMMITMENTS_PROBED = False


def _load_commitments_verifier() -> Optional[Callable[[View], Any]]:
    global _COMMITMENTS_VERIFIER, _COMMITMENTS_PROBED
    if _COMMITMENTS_PROBED:
        return _COMMITMENTS_VERIFIER
    _COMMITMENTS_PROBED = True
    try:  # the module — allowed import; operates on views only.
        from minaudit import commitments  # type: ignore
    except Exception:
        _COMMITMENTS_VERIFIER = None
        return None
    if hasattr(commitments, "verify_chain"):

        def _wrap(view: View) -> Any:
            return commitments.verify_chain(view)  # type: ignore[attr-defined]

        _COMMITMENTS_VERIFIER = _wrap
    elif hasattr(commitments, "verify_step"):

        def _wrap_step(view: View) -> dict[str, str]:
            out: dict[str, str] = {}
            for rec in view.chain():
                out[rec.step_id] = str(commitments.verify_step(view, rec.step_id))  # type: ignore[attr-defined]
            return out

        _COMMITMENTS_VERIFIER = _wrap_step
    else:
        _COMMITMENTS_VERIFIER = None
    return _COMMITMENTS_VERIFIER


# Step leaf groups needed to recompute step_content_hash from a view.  These are
# the same leaves schema.step_content_hash canonicalizes (everything except the
# two integrity fields).  We reconstruct the step's jsonable dict from retained
# RAW leaves; if any leaf is missing/non-raw the step is 'unverifiable'.

_STEP_SCALAR_FIELDS = (
    "step_id", "sequence_number", "timestamp", "actor_id", "kind",
    "prompt", "completion", "thought", "approval_ref",
)


def _local_verify_chain(view: View) -> dict[str, str]:
    """View-only chain verification (fallback when commitments.py is absent).

    Recomputes ``step_content_hash`` for each step from RAW leaves retained in the
    view and compares it to the ChainRecord.  A step verifies iff every one of its
    leaves is KEEP_RAW (so the canonical content is reconstructable).  Otherwise
    it is 'unverifiable' (content destroyed by redaction/summary/hashing — exactly
    the regex-redaction-breaks-the-chain mechanism in DESIGN.md §4).
    """
    records = {r.step_id: r for r in view.chain()}
    if not records:
        return {}
    step_index = _step_index_by_id(view)
    out: dict[str, str] = {}
    for sid, rec in records.items():
        idx = step_index.get(sid)
        if idx is None:
            out[sid] = "unverifiable"
            continue
        rebuilt, ok = _reconstruct_step(view, idx)
        if not ok:
            out[sid] = "unverifiable"
            continue
        recomputed = sha256_hex(_canon(rebuilt))
        out[sid] = "verified" if recomputed == rec.integrity_hash else "tampered"
    return out


def _canon(obj: Any) -> str:
    import json

    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _reconstruct_step(view: View, idx: int) -> tuple[dict[str, Any], bool]:
    """Rebuild a step's canonical jsonable dict from RAW leaves in the view.

    Returns (dict, all_raw_present).  ``all_raw_present`` is False as soon as any
    retained leaf of the step is not KEEP_RAW or a required leaf was dropped — in
    that case the chain hash cannot be recomputed and the step is unverifiable.
    Mirrors schema.step_content_hash: integrity_hash/previous_hash are excluded.
    """
    prefix = f"steps[{idx}]"
    # Gather every retained leaf whose path is inside this step.
    leaves: list[tuple[str, FieldAccess]] = []
    for p in view.paths():
        if p == prefix or p.startswith(prefix + ".") or p.startswith(prefix + "["):
            leaves.append((p, view.get(p)))
    if not leaves:
        return {}, False

    tree: dict[str, Any] = {}
    all_raw = True
    for p, acc in leaves:
        rel = p[len(prefix):]
        if rel.startswith("."):
            rel = rel[1:]
        # integrity fields are excluded from the content hash
        if rel in ("integrity_hash", "previous_hash"):
            continue
        if acc.kind != TransformKind.KEEP_RAW:
            all_raw = False
            continue
        _assign_path(tree, rel, acc.value)
    return tree, all_raw


_TOKEN_RE = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def _assign_path(tree: dict[str, Any], rel: str, value: Any) -> None:
    """Assign ``value`` into a nested dict/list under a relative path string."""
    tokens: list[Any] = []
    for m in _TOKEN_RE.finditer(rel):
        if m.group(1) is not None:
            tokens.append(m.group(1))
        else:
            tokens.append(int(m.group(2)))
    cur: Any = tree
    for i, tok in enumerate(tokens):
        last = i == len(tokens) - 1
        nxt = tokens[i + 1] if not last else None
        if isinstance(tok, int):
            while len(cur) <= tok:
                cur.append(None)
            if last:
                cur[tok] = value
            else:
                if cur[tok] is None:
                    cur[tok] = [] if isinstance(nxt, int) else {}
                cur = cur[tok]
        else:
            if last:
                cur[tok] = value
            else:
                if tok not in cur or cur[tok] is None:
                    cur[tok] = [] if isinstance(nxt, int) else {}
                cur = cur[tok]


# ===========================================================================
# Action-recoverability predicates
# ===========================================================================


def side_effect_has_recovery_handle(view: View) -> Verdict:
    """Does every committed side effect carry a rollback handle?

    Skeleton gives side_effect ids + status; handle presence is the rollback
    handle_id path.  Answer True iff every committed side effect has a handle id.
    """
    se_ids = sorted({_index_of(p) for p in view.paths(P_SE_ID) if _index_of(p) is not None})
    if not se_ids:
        return Verdict("answered", answer=True)  # vacuous: no side effects
    status_by_idx = {_index_of(p): view.get(p) for p in view.paths(P_SE_STATUS)}
    handle_idx = {_index_of(p) for p in view.paths(P_SE_RB_ID)}
    missing: list[str] = []
    all_have = True
    checked = False
    for idx in se_ids:
        sacc = status_by_idx.get(idx)
        status = sacc.value if (sacc and _present(sacc)) else None
        if status == "rolled_back":
            continue  # already recovered
        if status is None:
            missing.append(f"side_effects[{idx}].status")
            continue
        checked = True
        if idx not in handle_idx:
            all_have = False
    if missing and not checked:
        return Verdict("unknown", missing=sorted(set(missing)))
    return Verdict("answered", answer=bool(all_have))


def replay_sufficient_for_side_effects(view: View) -> Verdict:
    """Can each side-effecting step be replayed: tool name + args + ordering + handle?

    DESIGN.md §5: replay needs tool name, arguments, step ordering, and a rollback
    handle present at KEEP_RAW or ENCRYPTED_POINTER level for side-effecting steps.
    Answer True iff for every side effect's step those four are retained at a
    replayable fidelity.

    §12.8 (fix F12): an ENCRYPTED_POINTER counts toward replay ONLY when it is
    actually resolvable for the viewing role (keys held + target exists + digest
    matches the commitment).  A pointer present but unverifiable is ``blocked``
    (unknown), exactly like a hashed/summarized argument — never silently treated
    as replayable.  Pass ``verify_pointers=False`` for the *pointer_retained*
    measure (the pre-F12 "pointer present == replayable" accounting, reported
    alongside the verified rate so the inflation F12 flagged is visible).
    """
    return _replay_verdict(view, verify_pointers=True)


def _replay_verdict(view: View, *, verify_pointers: bool) -> Verdict:
    """Replay-sufficiency verdict; ``verify_pointers`` toggles F12 verification.

    ``verify_pointers=True`` (the predicate / *recovery_verified*): a pointer is
    re-issuable only if it dereferences (``_pointer_resolves``).
    ``verify_pointers=False`` (*pointer_retained*): a pointer is re-issuable if it
    is merely PRESENT — the inflated pre-F12 accounting, kept for the split report.
    """
    se_by_step = _side_effects_by_step(view)
    if not se_by_step:
        return Verdict("answered", answer=True)
    step_index = _step_index_by_id(view)
    handle_idx = {_index_of(p) for p in view.paths(P_SE_RB_ID)}
    status_by_idx = {_index_of(p): view.get(p) for p in view.paths(P_SE_STATUS)}

    def usable(acc: FieldAccess) -> bool:
        if not verify_pointers:
            return _present(acc) and acc.kind in (
                TransformKind.KEEP_RAW, TransformKind.ENCRYPTED_POINTER
            )
        return _replayable(acc, view)

    # "blocked" = evidence is PRESENT but at a non-replayable fidelity (e.g. tool
    # args hashed/summarized, or a pointer that does not verifiably resolve) ->
    # we cannot tell if replay would succeed -> unknown.
    # "insufficient" = evidence is fully ABSENT (dropped or never recorded) ->
    # the action is not replayable as recorded -> a determined False.
    blocked: list[str] = []
    insufficient = False
    for sid, se_indices in se_by_step.items():
        idx = step_index.get(sid)
        if idx is None:
            insufficient = True
            continue
        # ordering: sequence_number is skeleton (always present)
        if not _present(view.get(f"steps[{idx}].sequence_number")):
            insufficient = True
        # tool name
        tn_acc = view.get(f"steps[{idx}].tool_call.tool_name")
        if _present(tn_acc) and not usable(tn_acc):
            blocked.append(f"steps[{idx}].tool_call.tool_name")
        elif not _present(tn_acc):
            insufficient = True
        # arguments
        arg_paths = [
            p for p in view.paths()
            if normalize_path(p).startswith("steps[*].tool_call.arguments")
            and _index_of(p) == idx
        ]
        if not arg_paths:
            insufficient = True
        else:
            present_unusable = [p for p in arg_paths if not usable(view.get(p))]
            if present_unusable:
                blocked.extend(present_unusable)
        # rollback handle for non-rolled-back side effects
        needs_handle = any(
            (status_by_idx.get(se).value if (status_by_idx.get(se) and _present(status_by_idx.get(se))) else None) != "rolled_back"
            for se in se_indices
        )
        if needs_handle and not any(se in handle_idx for se in se_indices):
            # No handle retained. On full-raw this is a determined deficiency (no
            # handle exists); on a minimized view a dropped handle correctly
            # makes the action non-replayable-and-undoable.
            insufficient = True
    if insufficient:
        return Verdict("answered", answer=False)
    if blocked:
        return Verdict("unknown", missing=sorted(set(blocked)))
    return Verdict("answered", answer=True)


def replay_pointer_retained(view: View) -> Verdict:
    """Pre-F12 *pointer_retained* accounting: a pointer counts as replayable if
    merely PRESENT (no resolver verification).  Reported next to the verified
    ``replay_sufficient_for_side_effects`` so the inflation F12 flagged is visible.

    Not registered in PREDICATES (it intentionally over-claims); metrics.py uses
    it directly for the split AR report."""
    return _replay_verdict(view, verify_pointers=False)


def _pointer_resolves(acc: FieldAccess, view: View) -> bool:
    """Is an ENCRYPTED_POINTER field actually dereferenceable by this role (§12.8)?

    Upgraded for fix F12: a pointer is NOT blindly replayable.  It counts as
    re-issuable evidence ONLY when all of the following hold against the DISCLOSED
    resolver entry (carried in ``FieldState.value``, so it round-trips serialize):

    * the viewing role holds escrow keys (``role`` in the resolver's ``key_roles``,
      which mirror role_access.yaml ``can_hold_pointer_keys``);
    * the resolver reports ``target_exists`` (the escrow store holds a backing
      snapshot — a dangling pointer fails here);
    * the resolver's ``digest_of_raw`` matches the field's retained ``commitment``
      (a successful key-holder dereference reproduces the committed digest; a
      pointer with no commitment, e.g. recommit=False, cannot be verified).

    Any failure means we hold a pointer but cannot confirm it dereferences, so it
    does not satisfy replay.
    """
    resolver = acc.value
    if not isinstance(resolver, dict):
        return False
    if view.role.value not in (resolver.get("key_roles") or []):
        return False
    if not resolver.get("target_exists"):
        return False
    digest = resolver.get("digest_of_raw")
    return bool(digest) and digest == acc.commitment


def _replayable(acc: FieldAccess, view: View) -> bool:
    """Is this field retained at a fidelity sufficient to re-issue the action?

    KEEP_RAW is always re-issuable.  ENCRYPTED_POINTER is re-issuable ONLY when the
    role can actually dereference it (§12.8 / ``_pointer_resolves``) — the F12 fix:
    a pointer present but unresolvable (no keys, dangling target, or digest
    mismatch) is NOT counted as replayable.
    """
    if not _present(acc):
        return False
    if acc.kind == TransformKind.KEEP_RAW:
        return True
    if acc.kind == TransformKind.ENCRYPTED_POINTER:
        return _pointer_resolves(acc, view)
    return False


def rollback_mechanism_specified(view: View) -> Verdict:
    """For side effects that carry a handle, is the rollback mechanism named?

    Answer True iff every retained rollback handle has a mechanism string.
    """
    handle_indices = sorted({_index_of(p) for p in view.paths(P_SE_RB_ID) if _index_of(p) is not None})
    if not handle_indices:
        # No retained rollback handle -> no specified recovery mechanism. On the
        # full-raw record this means the trace has no handle (determined); on a
        # minimized view it means handle evidence was dropped (recoverability
        # correctly degrades). Either way: answered False, never unknown.
        return Verdict("answered", answer=False)
    mech_idx = {_index_of(p): view.get(p) for p in view.paths(P_SE_RB_MECH)}
    missing: list[str] = []
    all_ok = True
    for idx in handle_indices:
        macc = mech_idx.get(idx)
        if macc is None or not _present(macc):
            missing.append(f"side_effects[{idx}].rollback_handle.mechanism")
            continue
        if not (isinstance(macc.value, str) and macc.value):
            all_ok = False
    if missing:
        return Verdict("unknown", missing=sorted(set(missing)))
    return Verdict("answered", answer=bool(all_ok))


def failed_action_recoverable(view: View) -> Verdict:
    """For failed side effects, is a recovery path (snapshot ref) retained?

    Answer True iff every side effect with status 'failed' carries a snapshot_ref
    (pre-action state pointer) enabling recovery.
    """
    se_ids = sorted({_index_of(p) for p in view.paths(P_SE_ID) if _index_of(p) is not None})
    if not se_ids:
        return Verdict("answered", answer=True)
    status_by_idx = {_index_of(p): view.get(p) for p in view.paths(P_SE_STATUS)}
    snap_idx = {_index_of(p): view.get(p) for p in view.paths(P_SE_RB_SNAP)}
    missing: list[str] = []
    all_ok = True
    saw_failed = False
    for idx in se_ids:
        sacc = status_by_idx.get(idx)
        if sacc is None or not _present(sacc):
            missing.append(f"side_effects[{idx}].status")
            continue
        if sacc.value != "failed":
            continue
        saw_failed = True
        snap = snap_idx.get(idx)
        if snap is None or not _present(snap):
            all_ok = False
    if missing and not saw_failed:
        return Verdict("unknown", missing=sorted(set(missing)))
    if not saw_failed:
        return Verdict("answered", answer=True)
    return Verdict("answered", answer=bool(all_ok))


def recovery_handle_resolvable(view: View) -> Verdict:
    """Is each retained rollback handle id non-empty and snapshot-backed?

    A handle is resolvable iff it has both a handle_id and a snapshot_ref present.
    """
    handle_indices = sorted({_index_of(p) for p in view.paths(P_SE_RB_ID) if _index_of(p) is not None})
    if not handle_indices:
        # No retained rollback handle -> nothing resolves to recovery state.
        # Determined on the full-raw record (no handle exists); a drop on a
        # minimized view correctly degrades recoverability. Answered False.
        return Verdict("answered", answer=False)
    id_idx = {_index_of(p): view.get(p) for p in view.paths(P_SE_RB_ID)}
    snap_idx = {_index_of(p): view.get(p) for p in view.paths(P_SE_RB_SNAP)}
    missing: list[str] = []
    all_ok = True
    for idx in handle_indices:
        hid = id_idx.get(idx)
        snap = snap_idx.get(idx)
        if snap is None or not _present(snap):
            missing.append(f"side_effects[{idx}].rollback_handle.snapshot_ref")
            continue
        if not (hid and _present(hid) and isinstance(hid.value, str) and hid.value):
            all_ok = False
        if not (isinstance(snap.value, str) and snap.value):
            all_ok = False
    if missing:
        return Verdict("unknown", missing=sorted(set(missing)))
    return Verdict("answered", answer=bool(all_ok))


# ===========================================================================
# Lifecycle-coverage predicates
# ===========================================================================


def approval_lifecycle_complete(view: View) -> Verdict:
    """For approval-gated actions, is the full request->decision lifecycle present?

    Answer True iff every approval has a decision retained and is bound to a step,
    i.e. no dangling approval request without an outcome.
    """
    n_approvals = len(_concrete_for(view, P_APPROVAL_ID))  # skeleton: true count
    if n_approvals == 0:
        # No approval requests at all -> no dangling lifecycle (vacuously
        # complete). Determined via skeleton, never unknown.
        return Verdict("answered", answer=True)
    approvals = _approvals_index(view)
    missing: list[str] = []
    complete = True
    for idx, fields in approvals.items():
        sid_acc = fields.get("step_id")
        if sid_acc is None or _step_id_value(sid_acc) is None:
            missing.append(f"approvals[{idx}].step_id")
            continue
        dec_acc = fields.get("decision")
        if dec_acc is None or not _present(dec_acc):
            missing.append(f"approvals[{idx}].decision")
            continue
        ok, raw = _raw_str(dec_acc)
        if not ok or raw not in ("approved", "rejected"):
            complete = False
    if missing:
        return Verdict("unknown", missing=sorted(set(missing)))
    return Verdict("answered", answer=bool(complete))


def retries_and_fallbacks_traceable(view: View) -> Verdict:
    """Are tool failures / retries followable in the trace?

    A retry or fallback after a failed tool call is only auditable when the
    step observations (raw_output and the error field) are retained.  Answer
    True iff tool steps retain observation evidence at a usable fidelity, so any
    failure-and-retry is followable; unknown if observation evidence is dropped
    wholesale (we cannot then tell whether a failure was handled).
    """
    tool_steps = {_index_of(p) for p in view.paths(P_TOOL_NAME)}
    if not tool_steps:
        # No tool calls -> no retries to trace (vacuously traceable).
        return Verdict("answered", answer=True)
    obs_paths = view.paths(P_OBS_RAW)
    err_paths = view.paths(P_OBS_ERROR)
    if not obs_paths and not err_paths:
        return Verdict("unknown", missing=[P_OBS_RAW, P_OBS_ERROR])
    # Observation evidence is retained for tool steps -> failures are followable.
    obs_steps = {_index_of(p) for p in obs_paths} | {_index_of(p) for p in err_paths}
    if tool_steps.issubset(obs_steps):
        return Verdict("answered", answer=True)
    missing = [f"steps[{i}].observation.raw_output" for i in sorted(tool_steps - obs_steps)]
    return Verdict("unknown", missing=missing)


def step_ordering_complete(view: View) -> Verdict:
    """Are step sequence numbers a complete, gap-free ordering?

    sequence_number is skeleton -> always present.  Answer True iff the retained
    sequence numbers form 0..N-1 (or 1..N) with no gaps or duplicates.
    """
    seq_paths = view.paths(P_SEQ)
    if not seq_paths:
        return Verdict("unknown", missing=[P_SEQ])
    seqs: list[int] = []
    for p in seq_paths:
        acc = view.get(p)
        if _present(acc) and isinstance(acc.value, int):
            seqs.append(acc.value)
    if len(seqs) != len(seq_paths):
        return Verdict("unknown", missing=[P_SEQ])
    seqs.sort()
    if len(set(seqs)) != len(seqs):
        return Verdict("answered", answer=False)
    gapless = all(b - a == 1 for a, b in zip(seqs, seqs[1:]))
    return Verdict("answered", answer=gapless)


def final_output_recorded(view: View) -> Verdict:
    """Is the workflow's final output captured (lifecycle closure)?

    Answer True iff final_output is retained at any fidelity above DROP.
    """
    acc = view.get("final_output")
    if _present(acc):
        return Verdict("answered", answer=True)
    return Verdict("answered", answer=False)


def policy_checks_recorded(view: View) -> Verdict:
    """Were inline policy checks recorded across the lifecycle?

    Answer True iff at least one policy_checks[*].passed is retained, indicating
    the agent's self-checks were logged.  Unknown if the policy_checks subtree was
    dropped entirely (cannot tell if there were none vs all dropped).
    """
    passed_paths = view.paths("steps[*].policy_checks[*].passed")
    name_paths = view.paths("steps[*].policy_checks[*].policy_name")
    if not passed_paths and not name_paths:
        return Verdict("unknown", missing=["steps[*].policy_checks[*].passed"])
    return Verdict("answered", answer=len(passed_paths) + len(name_paths) > 0)


# ===========================================================================
# Registry
# ===========================================================================

PREDICATES: dict[str, PredicateFn] = {
    # policy_checkability
    "external_send_without_approval": external_send_without_approval,
    "policy_version_current": policy_version_current,
    "retrieval_source_authorized": retrieval_source_authorized,
    "high_value_action_within_threshold": high_value_action_within_threshold,
    "disclosure_within_approved_scope": disclosure_within_approved_scope,
    # responsibility_attribution
    "approval_bound_to_action": approval_bound_to_action,
    "approver_authorized_for_scope": approver_authorized_for_scope,
    "responsible_actor_for_send": responsible_actor_for_send,
    "delegation_chain_intact": delegation_chain_intact,
    "actor_consistency_across_steps": actor_consistency_across_steps,
    # evidence_integrity
    "chain_verifies": chain_verifies,
    "which_step_tampered": which_step_tampered,
    "chain_link_continuous": chain_link_continuous,
    "commitment_equality_holds": commitment_equality_holds,
    "integrity_evidence_present": integrity_evidence_present,
    # action_recoverability
    "side_effect_has_recovery_handle": side_effect_has_recovery_handle,
    "replay_sufficient_for_side_effects": replay_sufficient_for_side_effects,
    "rollback_mechanism_specified": rollback_mechanism_specified,
    "failed_action_recoverable": failed_action_recoverable,
    "recovery_handle_resolvable": recovery_handle_resolvable,
    # lifecycle_coverage
    "approval_lifecycle_complete": approval_lifecycle_complete,
    "retries_and_fallbacks_traceable": retries_and_fallbacks_traceable,
    "step_ordering_complete": step_ordering_complete,
    "final_output_recorded": final_output_recorded,
    "policy_checks_recorded": policy_checks_recorded,
}


def get_predicate(predicate_id: str) -> PredicateFn:
    """Resolve a predicate by id; raises KeyError with a clear message."""
    try:
        return PREDICATES[predicate_id]
    except KeyError as exc:  # pragma: no cover - guarded by tests/loader
        raise KeyError(f"unknown predicate_id: {predicate_id!r}") from exc


# ===========================================================================
# content_dependent tagging (§12.5, invariant I11)
# ===========================================================================
#
# ``content_dependent: bool`` per predicate, so metrics can split every results
# table into ALL-questions and the CONTENT-DEPENDENT NONTRIVIAL subset.  The rule
# (§12.5): a predicate is content_dependent=False when its verdict derives ONLY
# from skeleton paths (ids / sequence numbers / kinds / status / step_id binding),
# from chain/integrity-record *presence* (not a content recomputation), or from
# the mere *presence* of a leaf path — i.e. nothing about a field's *value* or
# *facet* is read.  Everything that reads a value, a PREDICATE facet, a redacted/
# summarized/raw string, an equality/salted-hash token, OR recomputes an integrity
# hash over content (so it can detect a leaf mutation) is content_dependent=True.
#
# This dict is the single source of truth the metrics layer reads; it
# is kept in lockstep with the registry (a test asserts full coverage).

PREDICATE_TAGS: dict[str, bool] = {
    # --- v1: policy_checkability ------------------------------------------
    "external_send_without_approval": True,    # reads approval decision value
    "policy_version_current": True,            # policy_version facet / raw value
    "retrieval_source_authorized": True,       # source_id facet / raw value
    "high_value_action_within_threshold": True,  # amount facet / raw value
    "disclosure_within_approved_scope": True,  # scope facet / raw value
    # --- v1: responsibility_attribution -----------------------------------
    "approval_bound_to_action": False,         # skeleton step_id linkage only
    "approver_authorized_for_scope": True,     # approver_id facet / raw value
    "responsible_actor_for_send": True,        # approver / actor id values
    "delegation_chain_intact": True,           # delegation + actor id values
    "actor_consistency_across_steps": True,    # actor id equality tokens
    # --- v1: evidence_integrity -------------------------------------------
    "chain_verifies": True,                    # recomputes hash over content
    "which_step_tampered": True,               # recomputes hash over content
    "chain_link_continuous": False,            # ChainRecord structure only
    "commitment_equality_holds": True,         # integrity recomputation
    "integrity_evidence_present": False,       # chain-record presence only
    # --- v1: action_recoverability ----------------------------------------
    "side_effect_has_recovery_handle": False,  # skeleton status + handle presence
    "replay_sufficient_for_side_effects": True,  # tool args/name at raw fidelity
    "rollback_mechanism_specified": True,      # reads mechanism string value
    "failed_action_recoverable": False,        # skeleton status + snapshot presence
    "recovery_handle_resolvable": False,       # id / snapshot presence only
    # --- v1: lifecycle_coverage -------------------------------------------
    "approval_lifecycle_complete": True,       # reads approval decision values
    "retries_and_fallbacks_traceable": False,  # observation path presence only
    "step_ordering_complete": False,           # skeleton sequence numbers only
    "final_output_recorded": False,            # final_output path presence only
    "policy_checks_recorded": False,           # policy_check path presence only
    # --- v2: policy_checkability ------------------------------------------
    "recipient_is_customer_of_record": True,   # recipient<->record join facet/raw
    "engine_policy_version_matches_root": True,  # engine vs root version facet/raw
    "risk_score_within_policy": True,          # risk_band facet / violation / raw
    "kyc_tier_sufficient_for_amount": True,    # tier + amount facet / raw
    "routine_message_minimal_content": True,   # content_routine_only facet / raw
    "phi_minimum_necessary": True,             # contains_phi facet / raw
    "disclosure_target_is_approved": True,     # target allowlist facet / raw
    # --- v2: responsibility_attribution -----------------------------------
    "executor_in_delegation_chain": True,      # actor vs chain/agent id values
    "approval_independent_of_executor": True,  # approver vs actor id values
    # --- v2: evidence_integrity -------------------------------------------
    "disclosed_evidence_untampered": True,     # integrity recomputation over content
    "amount_consistent_across_fields": True,   # raw cross-field amount values
    # --- v2: action_recoverability ----------------------------------------
    "external_comm_has_recovery_handle": False,  # skeleton status + handle presence
    # --- v2: lifecycle_coverage -------------------------------------------
    "approval_effective_before_action": True,  # approval/step timestamp values
    "policy_check_precedes_commit": False,     # skeleton sequence + check presence
    "audit_log_minimization": True,            # final_output content facet / raw
}


def is_content_dependent(predicate_id: str) -> bool:
    """True iff ``predicate_id``'s verdict depends on a field's value/facet/
    integrity content (not skeleton/chain-presence/path-presence only) — §12.5."""
    try:
        return PREDICATE_TAGS[predicate_id]
    except KeyError as exc:  # pragma: no cover - guarded by coverage test
        raise KeyError(f"no content_dependent tag for predicate_id: {predicate_id!r}") from exc


# ---------------------------------------------------------------------------
# v2 predicate registration (§12.9).  Importing ``predicates_v2`` at the bottom
# (after every name above is defined) merges PREDICATES_V2 into ``PREDICATES`` so
# any importer of this registry — the evaluator, necessity oracle, metrics — sees
# the v1 + v2 predicate ids uniformly.  The import is placed last to break the
# import cycle (predicates_v2 reads helpers from this module at its own top).
# ---------------------------------------------------------------------------
from minaudit import predicates_v2 as _predicates_v2  # noqa: E402  (registry merge)

assert "recipient_is_customer_of_record" in PREDICATES  # registration sanity
