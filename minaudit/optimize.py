"""minaudit.optimize — greedy view-plan minimization over necessity maps.

Given a :class:`schema.NecessityMap` (oracle or predicted), a single trace, a
role, and an exposure model, produce the per-field view plan
``{concrete_path -> TransformKind}`` that satisfies every (non-held-out)
question's necessity at the least privacy exposure.  This is the optimizer
behind the ``minaudit_oracle`` / ``minaudit_predicted_*`` methods (DESIGN.md §7
and §8.8).

Algorithm (DESIGN.md §7 — greedy weighted set cover over OR-alternatives):

* A question is *covered* once one of its alternatives (an AND-set of
  ``Requirement``) is met: every required pattern is retained at a kind at
  least as strong as its ``min_kind``.
* The plan starts at all-COMMITMENT (every non-skeleton leaf at COMMITMENT),
  i.e. integrity is preserved (commitments + recomputed chain) but no content
  is disclosed.  ``no_integrity=True`` starts at all-DROP for the
  no-integrity ablation.
* Each round considers, for every still-uncovered question, each of its
  alternatives as a *candidate upgrade set*: the minimal field upgrades that
  would satisfy that alternative from the current plan.  The candidate's score
  is ``weight(newly covered questions) / Δexposure`` (Δexposure measured by the
  injected ``exposure_model`` on the candidate plan's view).  The
  highest-scoring candidate is applied; ties break lexicographically and
  deterministically.  Upgrades only ever move a field UP the lattice and never
  past a requirement's ``min_kind`` for that field (the per-field kind is the
  lattice-strongest min_kind across the chosen alternatives).

Firewall (DESIGN.md §2): never imports/opens/accepts ``GroundTruth``.  Held-out
questions MUST never enter the optimizer — :func:`minimize` asserts this.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional

from minaudit import schema
from minaudit.necessity import INTEGRITY_PATTERN, lattice_rank, stronger_kind
from minaudit.schema import (
    AuditQuestion,
    NecessityMap,
    RawTrace,
    Role,
    TransformKind,
    View,
    is_skeleton,
    normalize_path,
)
from minaudit.views import build_view

# ``exposure_model(view, trace, role) -> float`` — the exposure metric
# (or any drop-in with the same signature).  Injected so the optimizer is
# decoupled from the metric module and testable with a stub.
ExposureModel = Callable[[View, RawTrace, Role], float]

_METHOD = "minaudit"
# A small positive floor so a zero-Δexposure upgrade (e.g. only structural
# leaves, or a leaf whose raw value is empty) still yields a finite, comparable
# score instead of a division by zero.  Candidates with equal benefit and
# ~zero cost are thereby preferred, which is correct (free fidelity).
_EPS = 1e-9


@dataclass(frozen=True)
class _Candidate:
    """One greedy candidate: satisfy ``qid`` via its alternative #``alt_index``.

    ``upgrades`` maps concrete path -> the kind it must be raised to (already
    clamped to be >= current and to the alternative's per-pattern min_kind).
    """

    qid: str
    alt_index: int
    upgrades: tuple[tuple[str, TransformKind], ...]


def minimize(
    necessity_map: NecessityMap,
    questions: Iterable[AuditQuestion],
    trace: RawTrace,
    role: Role,
    exposure_model: ExposureModel,
    *,
    no_integrity: bool = False,
) -> tuple[dict[str, TransformKind], bool]:
    """Greedy weighted set-cover minimization -> ``(plan, recommit)``.

    ``questions`` are the in-set audit questions for this trace's workflow;
    held-out questions are asserted absent (DESIGN.md §7, I8).  ``plan`` maps
    every concrete non-skeleton leaf to a ``TransformKind``; ``recommit`` is
    ``True`` unless ``no_integrity`` is set (the no-integrity ablation drops
    commitments and starts from all-DROP).
    """
    questions = list(questions)
    # Hard invariant (DESIGN.md I8): the optimizer never sees held-out
    # questions.  Checked on the RAW input — before any workflow filtering — so
    # a held-out question is rejected even if it would otherwise be filtered out
    # by workflow, leaving no way for one to slip through.
    held = [q.qid for q in questions if q.held_out]
    assert not held, f"held-out questions must not reach optimize.minimize: {held}"

    q_list = [q for q in questions if (q.workflow == "*" or q.workflow == trace.workflow)]

    salt = _salt_for(trace)
    # §12.2: an ``__integrity__`` requirement means "retain chain + step_integrity
    # and re-commit".  Unless this is the explicit no-integrity ablation, recommit
    # is on (the integrity-preserving plan build_view always emits then satisfies
    # the requirement — chain + step_integrity are always copied into the view).
    recommit = not no_integrity

    leaves = _nonskeleton_leaves(trace)
    start_kind = TransformKind.DROP if no_integrity else TransformKind.COMMITMENT
    plan: dict[str, TransformKind] = {p: start_kind for p in leaves}

    # Pre-resolve each question's alternatives to concrete-path requirement sets
    # for THIS trace.  An alternative whose pattern matches no concrete leaf in
    # the trace is treated as already-satisfiable (no field to upgrade); the
    # reserved ``__integrity__`` pattern (§12.2) is dropped from concrete needs
    # and instead satisfied by ``recommit`` (asserted below).
    resolved: dict[str, list[list[tuple[str, TransformKind]]]] = {}
    for q in q_list:
        resolved[q.qid] = _resolve_alternatives(necessity_map, q.qid, leaves)

    weight_of = {q.qid: float(q.weight) for q in q_list}
    covered: set[str] = set()

    # Questions already covered by the starting plan (e.g. skeleton-only
    # requirements, or PREDICATE/SALTED_HASH facts already met — though the
    # all-COMMITMENT start meets none of those, an empty-requirement question
    # is covered immediately).
    for qid, alts in resolved.items():
        if _question_covered(plan, alts):
            covered.add(qid)

    pending = [qid for qid in (q.qid for q in q_list) if qid not in covered]

    while pending:
        candidate = _best_candidate(
            pending, resolved, plan, trace, role, salt, recommit, exposure_model, weight_of
        )
        if candidate is None:
            # No candidate can make progress (every remaining alternative is
            # unsatisfiable on this trace, e.g. its pattern has no leaf and yet
            # the question stays uncovered — a contradiction we cannot resolve).
            break
        for path, kind in candidate.upgrades:
            plan[path] = stronger_kind(plan.get(path, start_kind), kind)
        # Recompute coverage (an upgrade may incidentally cover other questions).
        newly: list[str] = []
        for qid in pending:
            if _question_covered(plan, resolved[qid]):
                newly.append(qid)
        for qid in newly:
            covered.add(qid)
            pending.remove(qid)

    return plan, recommit


# ---------------------------------------------------------------------------
# Candidate generation + scoring
# ---------------------------------------------------------------------------


def _best_candidate(
    pending: list[str],
    resolved: dict[str, list[list[tuple[str, TransformKind]]]],
    plan: dict[str, TransformKind],
    trace: RawTrace,
    role: Role,
    salt: str,
    recommit: bool,
    exposure_model: ExposureModel,
    weight_of: dict[str, float],
) -> Optional[_Candidate]:
    """Pick the max ``weight(newly covered) / Δexposure`` candidate.

    Deterministic lexicographic tie-break (DESIGN.md §7): prefer higher score,
    then higher benefit, then lower Δexposure, then the lexicographically
    SMALLEST upgrade signature (sorted ``(path, kind-rank)`` tuples), then the
    smallest ``(qid, alt_index)``.  Implemented by ranking each candidate with a
    composite key in which every component is oriented so that a plain ``>``
    comparison expresses "strictly better", avoiding any reversed-order wrapper.
    """
    base_exposure = _plan_exposure(plan, trace, role, salt, recommit, exposure_model)
    candidates = _enumerate_candidates(pending, resolved, plan)

    best_rank: Optional[tuple] = None
    best_cand: Optional[_Candidate] = None
    for cand in candidates:
        new_plan = dict(plan)
        for path, kind in cand.upgrades:
            new_plan[path] = stronger_kind(new_plan.get(path, kind), kind)
        benefit = _benefit(new_plan, resolved, pending, weight_of)
        if benefit <= 0.0:
            continue
        cost = _plan_exposure(new_plan, trace, role, salt, recommit, exposure_model) - base_exposure
        cost = max(cost, 0.0)
        score = benefit / (cost + _EPS)
        sig = _upgrade_signature(cand.upgrades)
        # Components ordered most- to least- significant; every one oriented so
        # LARGER is better: maximize score & benefit; for cost/sig/qid/alt where
        # SMALLER should win we compare via the helper below.
        rank = (score, benefit, cost, sig, cand.qid, cand.alt_index)
        if best_rank is None or _rank_better(rank, best_rank):
            best_rank = rank
            best_cand = cand
    return best_cand


def _rank_better(a: tuple, b: tuple) -> bool:
    """Is candidate rank ``a`` strictly better than ``b`` under §7 tie-breaks?

    ``a = (score, benefit, cost, sig, qid, alt_index)``.  Higher score then
    higher benefit then LOWER cost then SMALLER signature then SMALLER qid then
    SMALLER alt_index.  Returns True iff ``a`` should be selected over ``b``.
    """
    a_score, a_benefit, a_cost, a_sig, a_qid, a_alt = a
    b_score, b_benefit, b_cost, b_sig, b_qid, b_alt = b
    if a_score != b_score:
        return a_score > b_score
    if a_benefit != b_benefit:
        return a_benefit > b_benefit
    if a_cost != b_cost:
        return a_cost < b_cost
    if a_sig != b_sig:
        return a_sig < b_sig
    if a_qid != b_qid:
        return a_qid < b_qid
    return a_alt < b_alt


def _enumerate_candidates(
    pending: list[str],
    resolved: dict[str, list[list[tuple[str, TransformKind]]]],
    plan: dict[str, TransformKind],
) -> list[_Candidate]:
    """Every (question, alternative) -> the minimal upgrade set from ``plan``."""
    out: list[_Candidate] = []
    for qid in pending:
        for j, alt in enumerate(resolved[qid]):
            upgrades = _upgrades_for_alt(alt, plan)
            out.append(_Candidate(qid=qid, alt_index=j, upgrades=tuple(upgrades)))
    return out


def _upgrades_for_alt(
    alt: list[tuple[str, TransformKind]], plan: dict[str, TransformKind]
) -> list[tuple[str, TransformKind]]:
    """Fields in ``alt`` whose current kind is weaker than required -> target."""
    ups: list[tuple[str, TransformKind]] = []
    for path, min_kind in alt:
        cur = plan.get(path, TransformKind.DROP)
        if lattice_rank(cur) < lattice_rank(min_kind):
            ups.append((path, min_kind))
    ups.sort(key=lambda pk: (pk[0], lattice_rank(pk[1])))
    return ups


def _benefit(
    new_plan: dict[str, TransformKind],
    resolved: dict[str, list[list[tuple[str, TransformKind]]]],
    pending: list[str],
    weight_of: dict[str, float],
) -> float:
    """Total weight of pending questions newly covered by ``new_plan``."""
    total = 0.0
    for qid in pending:
        if _question_covered(new_plan, resolved[qid]):
            total += weight_of.get(qid, 1.0)
    return total


def _upgrade_signature(
    upgrades: tuple[tuple[str, TransformKind], ...]
) -> tuple[tuple[str, int], ...]:
    return tuple((p, lattice_rank(k)) for p, k in sorted(upgrades, key=lambda pk: pk[0]))


# ---------------------------------------------------------------------------
# Coverage / resolution
# ---------------------------------------------------------------------------


def _resolve_alternatives(
    nmap: NecessityMap, qid: str, leaves: list[str]
) -> list[list[tuple[str, TransformKind]]]:
    """Expand a question's pattern-level alternatives to concrete-path needs.

    Each ``Requirement(pattern, min_kind)`` expands to *all* concrete leaves of
    this trace matching ``pattern`` (each needing ``min_kind``).  A pattern that
    matches no leaf contributes nothing (the trace has no such evidence, so the
    requirement is vacuously met).  The reserved ``__integrity__`` pattern (§12.2)
    is not a leaf; it is satisfied by the recommit-on / chain-and-step_integrity-
    retained plan, so it contributes no concrete need here.  An alternative with
    no concrete requirements is satisfiable for free.  Questions absent from the
    map get a single skeleton-only (empty) alternative.
    """
    raw_alts = nmap.requirements.get(qid)
    if not raw_alts:
        return [[]]
    by_norm: dict[str, list[str]] = {}
    for p in leaves:
        by_norm.setdefault(normalize_path(p), []).append(p)

    out: list[list[tuple[str, TransformKind]]] = []
    for alt in raw_alts:
        needs: dict[str, TransformKind] = {}
        for req in alt:
            if req.pattern == INTEGRITY_PATTERN:
                # Structural integrity constraint — satisfied by recommit, no
                # concrete leaf to upgrade.
                continue
            for concrete in by_norm.get(req.pattern, ()):
                if concrete in needs:
                    needs[concrete] = stronger_kind(needs[concrete], req.min_kind)
                else:
                    needs[concrete] = req.min_kind
        out.append(sorted(needs.items(), key=lambda pk: pk[0]))
    return out


def _question_covered(
    plan: dict[str, TransformKind], alts: list[list[tuple[str, TransformKind]]]
) -> bool:
    """True iff some alternative's every concrete field meets its min_kind."""
    for alt in alts:
        if all(
            lattice_rank(plan.get(path, TransformKind.DROP)) >= lattice_rank(min_kind)
            for path, min_kind in alt
        ):
            return True
    return False


# ---------------------------------------------------------------------------
# Exposure of a plan
# ---------------------------------------------------------------------------


def _plan_exposure(
    plan: dict[str, TransformKind],
    trace: RawTrace,
    role: Role,
    salt: str,
    recommit: bool,
    exposure_model: ExposureModel,
) -> float:
    """Exposure of the view induced by ``plan`` under the injected model."""
    view = build_view(trace, dict(plan), role, _METHOD, salt, recommit)
    return exposure_model(view, trace, role)


# ---------------------------------------------------------------------------
# Trace introspection
# ---------------------------------------------------------------------------


def _nonskeleton_leaves(trace: RawTrace) -> list[str]:
    return [p for p, _ in schema.walk_leaves(trace) if not is_skeleton(p)]


def _salt_for(trace: RawTrace) -> str:
    """Deterministic per-trace salt matching views.build_full_raw_view."""
    return schema.salted_digest(["full_raw_salt", trace.trace_id], trace.trace_id)
