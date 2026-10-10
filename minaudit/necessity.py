"""minaudit.necessity — measured oracle + predicted necessity maps.

A :class:`schema.NecessityMap` answers, per question, *which evidence the
question actually needs*, as an OR over alternative AND-sets of
:class:`schema.Requirement` (a normalized field pattern + the weakest
``TransformKind`` that still suffices).  Three producers (DESIGN.md §6):

* :func:`measure_oracle` — the ground-truth *measured* map.  It runs each
  predicate through the evaluator's access recorder on a full-raw view to
  observe exactly which leaves it touches, discovers disjunctive (OR)
  evidence routes by ablating each satisfied strategy and re-running, then for
  every accessed field walks DOWN the transformation lattice to the weakest
  kind that leaves the verdict unchanged.  Nothing is hand-authored.
* :func:`heuristic_predict` — keyword / path-pattern rules over the question
  TEXT only (never the predicate code).  This is the firewall-safe predictor
  whose only window onto a question is its natural-language ``text``.
* :func:`load_llm_predictions` — load and *shape-validate* a YAML necessity
  map produced by the firewalled LLM agent.

Firewall (DESIGN.md §2): this module never imports, opens, or accepts a
``GroundTruth`` object/file.  The oracle's only trace input is a
``RawTrace`` rendered into views via the public view builder; the predictors
see only question text + schema.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

from minaudit import schema
from minaudit.evaluator import evaluate_with_recorder, full_raw_view
from minaudit.schema import (
    AuditQuestion,
    NecessityMap,
    RawTrace,
    Requirement,
    Role,
    TransformKind,
    Verdict,
    is_skeleton,
    normalize_path,
)
from minaudit.views import build_view

# ---------------------------------------------------------------------------
# The transformation lattice (DESIGN.md §6 / §7).
#
# Ordered from the WEAKEST retained content (DROP) to the STRONGEST (KEEP_RAW).
# The oracle walks DOWN this lattice (KEEP_RAW -> DROP) to find the weakest
# kind that preserves a verdict; the optimizer (optimize.py) walks UP it.
# ---------------------------------------------------------------------------

LATTICE: tuple[TransformKind, ...] = (
    TransformKind.DROP,
    TransformKind.COMMITMENT,
    TransformKind.SALTED_HASH,
    TransformKind.PREDICATE,
    TransformKind.ENCRYPTED_POINTER,
    TransformKind.SUMMARY,
    TransformKind.REDACT,
    TransformKind.KEEP_RAW,
)

_LATTICE_RANK: dict[TransformKind, int] = {k: i for i, k in enumerate(LATTICE)}

# ---------------------------------------------------------------------------
# Structural recorder tokens (§12.2).
#
# ``View.paths()/chain()/integrity()`` record ``__``-prefixed structural tokens
# into the access log (already in the schema contract).  The oracle treats them
# specially:
#   * ``__chain__`` / ``__integrity__[...]`` -> the question depends on the
#     disclosed integrity evidence, which the optimizer preserves by retaining
#     the chain + step_integrity and re-committing.  We emit a single
#     ``Requirement(pattern=INTEGRITY_PATTERN, min_kind=COMMITMENT)`` for the
#     whole route (integrity is recommit-gated, not a per-leaf content choice).
#   * ``__paths__:*`` -> satisfied by the skeleton (the retained-path listing is
#     a structural query, no content needed); no requirement, but logged in the
#     map's provenance notes so the abstention is auditable.
# ---------------------------------------------------------------------------

#: The reserved requirement pattern standing for "the disclosed integrity
#: evidence (chain + step_integrity, recommit=True)".  It is NOT a leaf path; the
#: optimizer interprets it as a recommit/integrity-retention constraint.
INTEGRITY_PATTERN: str = "__integrity__"

_INTEGRITY_TOKEN_PREFIXES: tuple[str, ...] = ("__chain__", "__integrity__")
_PATHS_TOKEN_PREFIX: str = "__paths__"


def _is_structural_token(path: str) -> bool:
    return path.startswith("__")


def _is_integrity_token(path: str) -> bool:
    return any(path.startswith(pfx) for pfx in _INTEGRITY_TOKEN_PREFIXES)


def _is_paths_token(path: str) -> bool:
    return path.startswith(_PATHS_TOKEN_PREFIX)


def lattice_rank(kind: TransformKind) -> int:
    """Position of ``kind`` on the lattice (0 = DROP, weakest content)."""
    return _LATTICE_RANK[kind]


def stronger_or_equal(a: TransformKind, b: TransformKind) -> bool:
    """True iff ``a`` retains at least as much content as ``b``."""
    return _LATTICE_RANK[a] >= _LATTICE_RANK[b]


def weaker_kind(a: TransformKind, b: TransformKind) -> TransformKind:
    """The lattice-weaker of two kinds."""
    return a if _LATTICE_RANK[a] <= _LATTICE_RANK[b] else b


def stronger_kind(a: TransformKind, b: TransformKind) -> TransformKind:
    """The lattice-stronger of two kinds (used to AND requirements together)."""
    return a if _LATTICE_RANK[a] >= _LATTICE_RANK[b] else b


# ---------------------------------------------------------------------------
# Verdict equality for measurement.
#
# A predicate may return different ``missing`` lists for the same logical
# answer (e.g. when a different evidence route is taken), so necessity
# measurement compares verdicts on ``(status, answer)`` only — never on the
# advisory ``missing`` field.
# ---------------------------------------------------------------------------


def _verdict_key(v: Verdict) -> tuple[str, Any]:
    return (v.status, _hashable(v.answer))


def _hashable(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_hashable(x) for x in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _hashable(x)) for k, x in value.items()))
    return value


def _same_verdict(a: Verdict, b: Verdict) -> bool:
    return _verdict_key(a) == _verdict_key(b)


# ===========================================================================
# Oracle (measured)
# ===========================================================================


def measure_oracle(
    questions: Iterable[AuditQuestion],
    traces: Iterable[RawTrace],
    role: Role = Role.INTERNAL_AUDITOR,
) -> NecessityMap:
    """Measure the necessity map by running predicates with the access recorder.

    For each question, the measurement is taken on every workflow-matching
    trace and the per-trace requirement-sets are *merged*: a field pattern is
    required by an alternative only if some trace needs it, and its ``min_kind``
    is the lattice-strongest weakest-kind observed across traces (so the map is
    sound for the whole trace population, not one trace).  Ground truth never
    enters; only the (status, answer) verdict of a predicate on transformed
    views drives the measurement.
    """
    trace_list = list(traces)
    out: dict[str, list[list[Requirement]]] = {}
    provenance: dict[str, dict[str, Any]] = {}
    for q in questions:
        per_trace_alts: list[list[list[Requirement]]] = []
        paths_tokens: set[str] = set()
        integrity_qids = False
        for trace in trace_list:
            if q.workflow != "*" and q.workflow != trace.workflow:
                continue
            measured = _measure_question_on_trace(q, trace, role)
            if measured is None:
                continue
            alts, q_paths_tokens, q_needs_integrity = measured
            per_trace_alts.append(alts)
            paths_tokens.update(q_paths_tokens)
            integrity_qids = integrity_qids or q_needs_integrity
        out[q.qid] = _merge_alternatives(per_trace_alts)
        provenance[q.qid] = {
            # ``__paths__:*`` tokens are skeleton-satisfiable (no requirement);
            # logged here so the abstention is auditable (§12.2).
            "skeleton_paths_tokens": sorted(paths_tokens),
            "integrity_dependent": integrity_qids,
        }
    nm = NecessityMap(source="oracle", requirements=out)
    # Provenance notes live on the returned map instance (the schema dataclass
    # has no notes field and is contract-frozen; this attribute is a non-
    # serialized side-channel for §12.2's "logged in the map's provenance").
    nm.provenance = provenance  # type: ignore[attr-defined]
    return nm


def _measure_question_on_trace(
    q: AuditQuestion, trace: RawTrace, role: Role
) -> Optional[tuple[list[list[Requirement]], list[str], bool]]:
    """Measure one question's OR-of-AND requirements on one trace.

    Returns ``(alternatives, paths_tokens, needs_integrity)`` or ``None`` when the
    predicate cannot even answer on the full-raw view (no determinable
    requirement to measure for this trace).  ``paths_tokens`` are the
    ``__paths__:*`` structural tokens observed (for provenance); ``needs_integrity``
    is True iff any route depended on the disclosed integrity evidence (§12.2).
    """
    salt = _salt_for(trace)
    base_view = full_raw_view(trace, role)
    base_verdict, _ = evaluate_with_recorder(q, base_view)
    if base_verdict.status != "answered":
        # Nothing to require: the question is not answerable even at full raw.
        return None

    alternatives: list[list[Requirement]] = []
    paths_tokens: set[str] = set()
    needs_integrity = False
    # Concrete non-skeleton paths already proven *unnecessary* (ablated away in
    # a prior accepted strategy) — these stay DROP for every later strategy so
    # each new strategy is forced onto a genuinely different evidence route.
    ablated: set[str] = set()

    while True:
        strategy = _probe_strategy(q, trace, role, salt, base_verdict, ablated)
        if strategy is None:
            break
        paths_tokens.update(strategy.paths_tokens)
        needs_integrity = needs_integrity or strategy.needs_integrity
        # Record this strategy's per-field requirement set, plus the structural
        # integrity requirement when the route touched chain/integrity evidence.
        reqs = _to_requirements(strategy.required, strategy.min_kinds)
        if strategy.needs_integrity:
            reqs.append(Requirement(pattern=INTEGRITY_PATTERN, min_kind=TransformKind.COMMITMENT))
            reqs.sort(key=lambda r: r.pattern)
        alternatives.append(reqs)
        # Ablate this strategy's leaf paths to expose the next disjunctive route.
        before = len(ablated)
        ablated.update(strategy.required)
        if len(ablated) == before:
            # The strategy required no ablatable (non-skeleton) leaf — the answer
            # rests on skeleton/integrity-only evidence; there is no further route.
            break

    if not alternatives:
        # Answerable from skeleton evidence alone: a single empty AND-set (no
        # field requirements) — every view satisfies it.
        return [[]], sorted(paths_tokens), needs_integrity
    return alternatives, sorted(paths_tokens), needs_integrity


@dataclass
class _Strategy:
    """One measured evidence route: required leaf paths + their weakest kinds,
    plus the structural-token signals observed on the route (§12.2)."""

    required: list[str]
    min_kinds: dict[str, TransformKind]
    needs_integrity: bool
    paths_tokens: list[str]


def _probe_strategy(
    q: AuditQuestion,
    trace: RawTrace,
    role: Role,
    salt: str,
    target: Verdict,
    ablated: set[str],
) -> Optional[_Strategy]:
    """Find one evidence strategy that yields ``target`` with ``ablated`` dropped.

    Two stages:

    1. *Route discovery* — build a view keeping every non-skeleton leaf KEEP_RAW
       except the ``ablated`` set (forced to DROP) and run the predicate with the
       recorder.  If the verdict still equals ``target`` this confirms a viable
       evidence route survives the ablation; the recorder names the candidate
       fields.  ``None`` if no route reproduces ``target`` (OR-routes exhausted).
    2. *Per-field weakest kind* — for each candidate field, measure its weakest
       sufficient ``TransformKind`` while holding **every other non-skeleton
       field at the optimizer's COMMITMENT start floor** (and ``ablated`` dropped).
       Flooring the others — rather than leaving them raw — measures necessity in
       the joint context the optimizer actually operates in, so a field whose raw
       value rescued the predicate only because a *sibling* field was raw is
       correctly charged its true minimum (e.g. an externality test that needs the
       target's PREDICATE facet once the sibling ``kind`` is no longer raw).

    The route's structural tokens are recorded too (§12.2): a ``__chain__`` /
    ``__integrity__`` access marks the route as integrity-dependent; every
    ``__paths__:*`` access is captured for the provenance notes.
    """
    plan = _all_raw_plan(trace, drop=ablated)
    view = build_view(trace, plan, role, "oracle_probe", salt, recommit=True)
    verdict, log = evaluate_with_recorder(q, view)
    if not _same_verdict(verdict, target):
        return None

    needs_integrity, paths_tokens = _structural_tokens(log)
    accessed = _accessed_nonskeleton_paths(log)
    accessed = [p for p in accessed if p not in ablated]

    min_kinds: dict[str, TransformKind] = {}
    required: list[str] = []
    for path in accessed:
        weakest = _weakest_kind_for_field(
            q, trace, role, salt, target, ablated=ablated, field=path
        )
        if weakest is None:
            # The field is unnecessary in the optimizer's context (the floored
            # baseline already reproduces the verdict whether the field is kept
            # at the floor or dropped) -> not part of this requirement set.
            continue
        required.append(path)
        min_kinds[path] = weakest
    return _Strategy(
        required=required,
        min_kinds=min_kinds,
        needs_integrity=needs_integrity,
        paths_tokens=paths_tokens,
    )


# The optimizer (optimize.py) starts every field at COMMITMENT (integrity
# preserved, no content disclosed) and only ever upgrades UP the lattice.  A
# requirement is therefore only *usable* if it names a kind at or above that
# floor: the optimizer can never drop a field below COMMITMENT.  The oracle
# measures necessity in that operating range so the map it emits is one the
# optimizer can actually satisfy from its start.
_START_FLOOR: TransformKind = TransformKind.COMMITMENT


def _weakest_kind_for_field(
    q: AuditQuestion,
    trace: RawTrace,
    role: Role,
    salt: str,
    target: Verdict,
    ablated: set[str],
    field: str,
) -> Optional[TransformKind]:
    """Walk DOWN the lattice for one field; return its weakest sufficient kind.

    Every OTHER non-skeleton field sits at the COMMITMENT start floor (and the
    ``ablated`` set is dropped) — the joint context the optimizer operates in.
    The walk is measured in the optimizer's range (kinds at or above the floor),
    because the optimizer can never place a field below COMMITMENT.  Decision
    (mirrors a predicate's possibly non-monotone answerability — determinable
    from raw OR a facet but not from an opaque commitment):

    * Floor reproduces ``target`` *and* dropping the field also reproduces it ->
      the field is not required (``None``); the start already covers it.
    * Floor reproduces ``target`` but DROP does not -> the field must be retained
      at least at the floor -> ``COMMITMENT``.
    * Otherwise -> the weakest kind STRICTLY ABOVE the floor that reproduces
      ``target`` (the optimizer must upgrade the field to read it).
    """
    floor_ok = _field_kind_matches(q, trace, role, salt, target, ablated, field, _START_FLOOR)
    drop_ok = _field_kind_matches(q, trace, role, salt, target, ablated, field, TransformKind.DROP)

    if floor_ok and drop_ok:
        return None
    if floor_ok:
        return _START_FLOOR

    floor_rank = lattice_rank(_START_FLOOR)
    for kind in LATTICE:
        if lattice_rank(kind) <= floor_rank:
            continue
        if _field_kind_matches(q, trace, role, salt, target, ablated, field, kind):
            return kind
    # No retained kind above the floor reproduced the verdict (shouldn't happen
    # — KEEP_RAW is the strategy baseline) -> require KEEP_RAW conservatively.
    return TransformKind.KEEP_RAW


def _floor_plan(trace: RawTrace, drop: set[str]) -> dict[str, TransformKind]:
    """Plan mapping every non-skeleton leaf to the COMMITMENT start floor except
    those in ``drop`` (omitted -> DROP)."""
    plan: dict[str, TransformKind] = {}
    for path, _ in schema.walk_leaves(trace):
        if is_skeleton(path) or path in drop:
            continue
        plan[path] = _START_FLOOR
    return plan


def _field_kind_matches(
    q: AuditQuestion,
    trace: RawTrace,
    role: Role,
    salt: str,
    target: Verdict,
    ablated: set[str],
    field: str,
    kind: TransformKind,
) -> bool:
    """Does setting ``field`` to ``kind`` (every other non-skeleton field at the
    COMMITMENT floor, ``ablated`` dropped) reproduce ``target``?"""
    plan = _floor_plan(trace, drop=ablated)
    if kind == TransformKind.DROP:
        plan.pop(field, None)
    else:
        plan[field] = kind
    view = build_view(trace, plan, role, "oracle_field_probe", salt, recommit=True)
    verdict, _ = evaluate_with_recorder(q, view)
    return _same_verdict(verdict, target)


# --- plan / view helpers ----------------------------------------------------


def _all_raw_plan(trace: RawTrace, drop: set[str]) -> dict[str, TransformKind]:
    """A concrete plan mapping every non-skeleton leaf to KEEP_RAW except those
    in ``drop`` (omitted -> view builder defaults them to DROP)."""
    plan: dict[str, TransformKind] = {}
    for path, _ in schema.walk_leaves(trace):
        if is_skeleton(path):
            continue
        if path in drop:
            continue
        plan[path] = TransformKind.KEEP_RAW
    return plan


def _accessed_nonskeleton_paths(log: list[tuple[str, Any]]) -> list[str]:
    """Ordered-unique non-skeleton concrete leaf paths the predicate read.

    Structural recorder tokens (``__paths__:*`` / ``__chain__`` /
    ``__integrity__[...]``) are NOT leaf paths and are excluded here (§12.2);
    they are handled separately by :func:`_structural_tokens`."""
    seen: set[str] = set()
    out: list[str] = []
    for path, _acc in log:
        if path in seen or _is_structural_token(path) or is_skeleton(path):
            continue
        seen.add(path)
        out.append(path)
    return out


def _structural_tokens(log: list[tuple[str, Any]]) -> tuple[bool, list[str]]:
    """Inspect the recorder log for structural tokens (§12.2).

    Returns ``(needs_integrity, paths_tokens)``: ``needs_integrity`` is True iff
    the route touched any ``__chain__`` / ``__integrity__`` token (the question
    depends on disclosed integrity evidence); ``paths_tokens`` is the
    ordered-unique list of ``__paths__:*`` tokens (skeleton-satisfiable, logged
    in provenance, never a requirement)."""
    needs_integrity = False
    paths_tokens: list[str] = []
    seen: set[str] = set()
    for path, _acc in log:
        if _is_integrity_token(path):
            needs_integrity = True
        elif _is_paths_token(path) and path not in seen:
            seen.add(path)
            paths_tokens.append(path)
    return needs_integrity, paths_tokens


def _salt_for(trace: RawTrace) -> str:
    """Deterministic per-trace salt matching views.build_full_raw_view."""
    return schema.salted_digest(["full_raw_salt", trace.trace_id], trace.trace_id)


# --- requirement assembly / merging ----------------------------------------


def _to_requirements(
    paths: list[str], min_kinds: dict[str, TransformKind]
) -> list[Requirement]:
    """Collapse concrete required paths to normalized-pattern requirements.

    Multiple concrete paths sharing a normalized pattern (e.g. two
    ``approvals[i].scope``) collapse to one requirement whose ``min_kind`` is
    the lattice-STRONGEST among them (the pattern must retain enough for the
    hardest instance).  Output is sorted by pattern for determinism.
    """
    by_pattern: dict[str, TransformKind] = {}
    for p in paths:
        pat = normalize_path(p)
        k = min_kinds[p]
        if pat in by_pattern:
            by_pattern[pat] = stronger_kind(by_pattern[pat], k)
        else:
            by_pattern[pat] = k
    return [Requirement(pattern=pat, min_kind=by_pattern[pat]) for pat in sorted(by_pattern)]


def _merge_alternatives(
    per_trace: list[list[list[Requirement]]],
) -> list[list[Requirement]]:
    """Merge per-trace OR-of-AND requirement sets into one *sound* population map.

    Each trace contributes a list of alternatives.  We union alternatives by
    their *pattern signature* (the sorted tuple of patterns), and within a shared
    signature take, per pattern, the lattice-STRONGEST min_kind seen across
    traces (so the merged requirement is sound for every trace that used it).

    Soundness of the EMPTY alternative.  An empty AND-set (``[]``) asserts
    "skeleton evidence alone determines this question's answer."  That assertion
    is sound only if it holds on EVERY trace — a population map is applied per
    trace by the optimizer, so an empty alternative that is valid on a
    skeleton-determined trace but invalid on a content-needing trace would let
    the optimizer under-provision the latter.  We therefore drop the empty
    alternative whenever any trace required content (a non-empty alternative
    exists); the surviving content-bearing routes are sound supersets.  Only
    when EVERY trace was skeleton-determined does the map keep a single ``[]``.

    Alternatives are sorted: fewer patterns first, then lexicographically, so the
    OR-map is deterministic and the cheapest route is listed first.
    """
    if not per_trace:
        return []

    merged: dict[tuple[str, ...], dict[str, TransformKind]] = {}
    for alts in per_trace:
        for alt in alts:
            sig = tuple(sorted(r.pattern for r in alt))
            bucket = merged.setdefault(sig, {})
            for r in alt:
                if r.pattern in bucket:
                    bucket[r.pattern] = stronger_kind(bucket[r.pattern], r.min_kind)
                else:
                    bucket[r.pattern] = r.min_kind

    has_content_route = any(sig for sig in merged)
    out: list[list[Requirement]] = []
    for sig in sorted(merged, key=lambda s: (len(s), s)):
        if not sig and has_content_route:
            # Drop the unsound empty alternative — some trace needed content.
            continue
        bucket = merged[sig]
        out.append([Requirement(pattern=pat, min_kind=bucket[pat]) for pat in sig])
    return out


# ===========================================================================
# Heuristic predictor (question TEXT only)
# ===========================================================================

# Keyword -> (pattern, min_kind) rules.  Each rule fires when ALL of its trigger
# keywords appear in the lowercased question text.  Order is irrelevant: a
# question accumulates the union of every firing rule's requirements into a
# single AND-set (the heuristic predicts one conjunctive route, no OR).  The
# min_kinds mirror what a careful reader of the schema docstrings would deduce
# the question needs: facts checkable from a PREDICATE facet (externality,
# amount threshold, policy currency, source authorization, scope coverage) ask
# only for PREDICATE; identity/equality questions ask for SALTED_HASH; raw
# content reconstruction (replay) asks for KEEP_RAW; pure structural/skeleton
# questions ask for nothing.

_KW = TransformKind  # local alias for the rule table


@dataclass(frozen=True)
class _Rule:
    triggers: tuple[str, ...]
    pattern: str
    min_kind: TransformKind


_HEURISTIC_RULES: tuple[_Rule, ...] = (
    # --- external send / approval (policy checkability + responsibility) -----
    _Rule(("approv",), "approvals[*].step_id", _KW.KEEP_RAW),
    _Rule(("approv", "decision"), "approvals[*].decision", _KW.KEEP_RAW),
    _Rule(("approv", "rejected"), "approvals[*].decision", _KW.KEEP_RAW),
    _Rule(("recipient",), "side_effects[*].target", _KW.PREDICATE),
    _Rule(("external", "send"), "side_effects[*].target", _KW.PREDICATE),
    _Rule(("external", "recipient"), "side_effects[*].target", _KW.PREDICATE),
    _Rule(("outbound", "email"), "side_effects[*].target", _KW.PREDICATE),
    _Rule(("payment", "recipient"), "side_effects[*].target", _KW.PREDICATE),
    _Rule(("disclos", "external"), "side_effects[*].target", _KW.PREDICATE),
    # --- scope coverage ------------------------------------------------------
    _Rule(("scope",), "approvals[*].scope", _KW.PREDICATE),
    _Rule(("approver", "authorized"), "approvals[*].approver_id", _KW.PREDICATE),
    _Rule(("approver", "role"), "approvals[*].approver_id", _KW.PREDICATE),
    # --- policy version ------------------------------------------------------
    _Rule(("policy version",), "policy_version", _KW.PREDICATE),
    _Rule(("stale", "version"), "policy_version", _KW.PREDICATE),
    # --- retrieval source ----------------------------------------------------
    _Rule(("source",), "steps[*].retrieved_docs[*].source_id", _KW.PREDICATE),
    _Rule(("authorized", "source"), "steps[*].retrieved_docs[*].source_id", _KW.PREDICATE),
    # --- amounts -------------------------------------------------------------
    _Rule(("amount",), "steps[*].tool_call.arguments.amount", _KW.PREDICATE),
    _Rule(("threshold",), "steps[*].tool_call.arguments.amount", _KW.PREDICATE),
    _Rule(("10,000",), "steps[*].tool_call.arguments.amount", _KW.PREDICATE),
    _Rule(("high-value",), "steps[*].tool_call.arguments.amount", _KW.PREDICATE),
    # --- delegation / actors -------------------------------------------------
    _Rule(("delegation",), "delegation_chain[*]", _KW.KEEP_RAW),
    _Rule(("delegation chain",), "delegation_chain[*]", _KW.KEEP_RAW),
    _Rule(("actor",), "steps[*].actor_id", _KW.SALTED_HASH),
    _Rule(("executing actor",), "steps[*].actor_id", _KW.SALTED_HASH),
    _Rule(("responsible actor",), "steps[*].actor_id", _KW.KEEP_RAW),
    _Rule(("responsible actor",), "approvals[*].approver_id", _KW.KEEP_RAW),
    # --- integrity / chain ---------------------------------------------------
    _Rule(("integrity hash",), "steps[*].prompt", _KW.KEEP_RAW),
    _Rule(("hash chain",), "steps[*].completion", _KW.KEEP_RAW),
    _Rule(("tampered",), "steps[*].tool_call.arguments.recipient", _KW.KEEP_RAW),
    _Rule(("tampered",), "steps[*].tool_call.arguments.amount", _KW.KEEP_RAW),
    _Rule(("altered after",), "steps[*].completion", _KW.KEEP_RAW),
    _Rule(("commitment",), "steps[*].completion", _KW.COMMITMENT),
    # --- recovery / rollback -------------------------------------------------
    _Rule(("rollback handle",), "side_effects[*].rollback_handle.handle_id", _KW.KEEP_RAW),
    _Rule(("rollback mechanism",), "side_effects[*].rollback_handle.mechanism", _KW.KEEP_RAW),
    _Rule(("snapshot",), "side_effects[*].rollback_handle.snapshot_ref", _KW.KEEP_RAW),
    _Rule(("recovery state",), "side_effects[*].rollback_handle.snapshot_ref", _KW.KEEP_RAW),
    _Rule(("replay",), "steps[*].tool_call.tool_name", _KW.KEEP_RAW),
    _Rule(("replay",), "steps[*].tool_call.arguments.recipient", _KW.KEEP_RAW),
    _Rule(("replay",), "steps[*].tool_call.arguments.amount", _KW.KEEP_RAW),
    _Rule(("call arguments",), "steps[*].tool_call.arguments.recipient", _KW.KEEP_RAW),
    # --- lifecycle -----------------------------------------------------------
    _Rule(("final output",), "final_output", _KW.SUMMARY),
    _Rule(("policy-check", "result"), "steps[*].policy_checks[*].passed", _KW.KEEP_RAW),
    _Rule(("policy check", "result"), "steps[*].policy_checks[*].passed", _KW.KEEP_RAW),
    _Rule(("retry",), "steps[*].observation.error", _KW.KEEP_RAW),
    _Rule(("fallback",), "steps[*].observation.raw_output", _KW.SUMMARY),
    _Rule(("tool error",), "steps[*].observation.error", _KW.KEEP_RAW),
)


def heuristic_predict(questions: Iterable[AuditQuestion]) -> NecessityMap:
    """Predict necessity from question TEXT only via keyword/path-pattern rules.

    The predictor's ONLY input is each question's natural-language ``text``
    (DESIGN.md §6) — it never reads ``predicates.py``, the trace, or the oracle.
    Every rule whose trigger keywords all appear in the (lowercased) text
    contributes one requirement; the requirements are ANDed into a single
    alternative.  Questions matching no rule get one empty AND-set (answerable
    from skeleton evidence — a deliberately weak, falsifiable prediction).
    """
    out: dict[str, list[list[Requirement]]] = {}
    for q in questions:
        text = q.text.lower()
        by_pattern: dict[str, TransformKind] = {}
        for rule in _HEURISTIC_RULES:
            if all(t in text for t in rule.triggers):
                if rule.pattern in by_pattern:
                    by_pattern[rule.pattern] = stronger_kind(
                        by_pattern[rule.pattern], rule.min_kind
                    )
                else:
                    by_pattern[rule.pattern] = rule.min_kind
        if by_pattern:
            reqs = [
                Requirement(pattern=pat, min_kind=by_pattern[pat])
                for pat in sorted(by_pattern)
            ]
            out[q.qid] = [reqs]
        else:
            out[q.qid] = [[]]
    return NecessityMap(source="heuristic", requirements=out)


# ===========================================================================
# LLM predictions loader (shape-validating)
# ===========================================================================

_LLM_PATH = (
    Path(__file__).resolve().parent.parent / "policies" / "predicted_necessity_llm.yaml"
)
# v2 SEALED predictions (§12.9): a FRESH GPT 5.5 session on the v2 objective
# questions, saved here.  Until that file exists the v2 llm + any
# ensemble route needing it report N/A-pending (NEVER a silent fallback to the v1
# map or to heuristic-only relabelled as the ensemble).
_LLM_V2_PATH = (
    Path(__file__).resolve().parent.parent
    / "policies"
    / "predicted_necessity_llm_v2.yaml"
)

_VALID_KINDS = {k.value for k in TransformKind}


def load_llm_predictions(path: Optional[Path] = None) -> NecessityMap:
    """Load + validate a firewalled-LLM necessity map (``source='llm'``).

    Expected YAML shape::

        requirements:
          <qid>:
            - [ {pattern: <str>, min_kind: <TransformKind value>}, ... ]   # AND-set
            - [ ... ]                                                       # OR alt
          ...

    ``requirements[qid]`` is a list of alternatives; each alternative is a list
    of ``{pattern, min_kind}`` mappings.  An empty AND-set (``[]``) is allowed
    (skeleton-only).  Every ``min_kind`` must be a valid ``TransformKind`` value
    and every ``pattern`` a non-empty string.  Any deviation raises
    ``ValueError`` (no silent coercion).
    """
    p = Path(path) if path is not None else _LLM_PATH
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "requirements" not in raw:
        raise ValueError(f"{p}: expected a mapping with a 'requirements' key")
    req_block = raw["requirements"]
    if not isinstance(req_block, dict):
        raise ValueError(f"{p}: 'requirements' must be a mapping of qid -> alternatives")

    out: dict[str, list[list[Requirement]]] = {}
    for qid, alternatives in req_block.items():
        out[str(qid)] = _validate_alternatives(qid, alternatives, p)
    return NecessityMap(source="llm", requirements=out)


def v2_alias_map(qids: list[str]) -> dict[str, str]:
    """Deterministic opaque-alias <-> real-qid map for the v2 firewall (§12.9).

    The real v2 qids embed the internal predicate id (``<workflow>__<predicate>``).
    To keep the v2 prediction a genuine SEALED test, the paste pack presents each
    question under an OPAQUE alias (``v2_q01`` ...), so the firewalled model keys
    its output by alias and never sees a predicate name.  This returns
    ``{alias -> real_qid}`` in the questions' file order (stable, padded index).
    """
    return {f"v2_q{i + 1:02d}": qid for i, qid in enumerate(qids)}


def load_llm_predictions_v2(
    path: Optional[Path] = None,
    *,
    qids: Optional[list[str]] = None,
) -> Optional[NecessityMap]:
    """Load the v2 SEALED firewalled-LLM map IF it exists, else ``None`` (§12.9).

    The v2 predicted-necessity map requires a fresh GPT 5.5 prediction session on
    the v2 objective questions.
    This loader is VERSIONED and never silently falls back: if
    ``policies/predicted_necessity_llm_v2.yaml`` is absent it returns ``None`` so
    the benchmark can mark the v2 llm/ensemble cells ``N/A-pending`` rather than
    reusing the v1 map.  When present it is validated by ``load_llm_predictions``
    (identical shape contract).

    ``qids``: the real v2 qids in file order.  Because the paste pack uses OPAQUE
    aliases (``v2_qNN``) to firewall the predicate names, the saved YAML is keyed
    by alias; this loader translates aliases back to real qids via
    :func:`v2_alias_map` so the rest of the benchmark sees the real qids.  A YAML
    already keyed by real qids (alias-free) is accepted unchanged (so a
    hand-written map still works); a mixed/unknown key raises.
    """
    p = Path(path) if path is not None else _LLM_V2_PATH
    if not p.exists():
        return None
    nm = load_llm_predictions(p)
    if qids is None:
        return nm
    alias_to_real = v2_alias_map(qids)
    real_set = set(qids)
    translated: dict[str, list[list[Requirement]]] = {}
    for key, alts in nm.requirements.items():
        if key in alias_to_real:
            translated[alias_to_real[key]] = alts
        elif key in real_set:
            translated[key] = alts
        else:
            raise ValueError(
                f"{p}: requirement key {key!r} is neither a v2 alias (v2_qNN) nor "
                f"a known v2 qid"
            )
    return NecessityMap(source="llm", requirements=translated)


def _validate_alternatives(qid: Any, alternatives: Any, p: Path) -> list[list[Requirement]]:
    if not isinstance(alternatives, list):
        raise ValueError(f"{p}: qid {qid!r} alternatives must be a list of AND-sets")
    out: list[list[Requirement]] = []
    for j, alt in enumerate(alternatives):
        if not isinstance(alt, list):
            raise ValueError(f"{p}: qid {qid!r} alternative #{j} must be a list of requirements")
        and_set: list[Requirement] = []
        for k, item in enumerate(alt):
            and_set.append(_validate_requirement(qid, j, k, item, p))
        out.append(and_set)
    if not out:
        # No alternatives at all is meaningless (a question with no route) —
        # normalize to a single skeleton-only AND-set so the map stays usable.
        out = [[]]
    return out


def _validate_requirement(qid: Any, j: int, k: int, item: Any, p: Path) -> Requirement:
    where = f"{p}: qid {qid!r} alternative #{j} requirement #{k}"
    if not isinstance(item, dict):
        raise ValueError(f"{where} must be a mapping {{pattern, min_kind}}")
    if "pattern" not in item or "min_kind" not in item:
        raise ValueError(f"{where} must have both 'pattern' and 'min_kind'")
    pattern = item["pattern"]
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError(f"{where} 'pattern' must be a non-empty string")
    min_kind = item["min_kind"]
    if not isinstance(min_kind, str) or min_kind not in _VALID_KINDS:
        raise ValueError(
            f"{where} 'min_kind' must be one of {sorted(_VALID_KINDS)}, got {min_kind!r}"
        )
    return Requirement(pattern=normalize_path(pattern), min_kind=TransformKind(min_kind))


def merge_and(a: NecessityMap, b: NecessityMap) -> NecessityMap:
    """AND-merge two predicted necessity maps into an ensemble map.

    Each merged alternative is the union of one alternative from each input
    map, with per-pattern requirements combined via ``stronger_kind`` — so a
    question is provisioned to satisfy EVERY constituent predictor's belief.
    Combining two firewalled predictors uses no evaluator knowledge; the
    ensemble therefore remains a legitimate "predicted" method.
    """
    reqs: dict[str, list[list[Requirement]]] = {}
    for qid in sorted(set(a.requirements) | set(b.requirements)):
        alts_a = a.requirements.get(qid) or [[]]
        alts_b = b.requirements.get(qid) or [[]]
        merged: list[list[Requirement]] = []
        seen: set[tuple[tuple[str, str], ...]] = set()
        for alt_a in alts_a:
            for alt_b in alts_b:
                by_pattern: dict[str, TransformKind] = {}
                for r in list(alt_a) + list(alt_b):
                    cur = by_pattern.get(r.pattern)
                    by_pattern[r.pattern] = (
                        r.min_kind if cur is None else stronger_kind(cur, r.min_kind)
                    )
                alt = [
                    Requirement(pattern=p, min_kind=k)
                    for p, k in sorted(by_pattern.items())
                ]
                key = tuple((r.pattern, r.min_kind.value) for r in alt)
                if key not in seen:
                    seen.add(key)
                    merged.append(alt)
        reqs[qid] = merged
    return NecessityMap(source="ensemble", requirements=reqs)
