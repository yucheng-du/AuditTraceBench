"""minaudit.answerability_oracle — the §14.2 ANSWERABILITY ORACLE.

The predicate oracle (``optimize.minimize`` over ``necessity.measure_oracle``)
minimizes a view to preserve a *selection-predicate verdict*.  That target is
WRONG:
preserving a checker verdict is not the same as preserving what an INDEPENDENT
auditor can actually answer, and on objective v2 questions the predicate oracle is
only 0.655.  The GATING question (DESIGN §14.4) is whether that is a real low-budget
ceiling or an artifact of wrong-target minimization.

This module answers it by building the right ceiling: for each
(question, trace, role, budget ``B``), it BEAM-SEARCHES the per-field transform
lattice for the LOWEST-exposure view ``V`` with role-exposure ``E_r(V) <= B`` from
which the HONEST independent ``rule_auditor`` (§14.1, no answer-facet reads) returns
the CORRECT answer (vs the injected sidecar) WITH valid citations.

Why this is an ORACLE (non-deployable): the keep-filter consults the SIDECAR for the
final correctness check (``rule_auditor`` answer == sidecar label).  A deployable
planner cannot do that — it would have to PREDICT the answerable evidence.  So this
is an upper bound on answerability, replacing the predicate oracle as the meaningful
ceiling.  Crucially it is SCORED BY THE HONEST READER, not the selection predicate:
the oracle CANNOT win by stashing an answer-named facet, because ``rule_auditor``
re-derives every answer-carrying property from the underlying value or abstains
(the §13 laundering fix).  ``test_answerability_oracle`` pins this property.

Search (deterministic, seeded, bounded-width beam):

  * Candidate fields = the non-skeleton concrete paths the reader actually PROBES
    on the full-raw view (discovered with a recorder), so the search space is the
    handful of fields that could change the answer, not every leaf.
  * Lattice per field (DESIGN §14.2 order):
        drop -> commitment -> salted_hash -> predicate -> encrypted_pointer
             -> summary -> redact -> keep_raw
    (``necessity.LATTICE``).  A state assigns each candidate a lattice level; all
    other non-skeleton leaves stay at the integrity-preserving COMMITMENT floor
    (so the chain still verifies, exactly like the predicate-oracle plans).
  * Start: every candidate at the COMMITMENT floor (lowest content disclosure).
    Expand a state by raising ONE candidate field by ONE lattice step.  The beam
    keeps the ``width`` lowest-exposure frontier states (deterministic tie-break
    on the plan signature).  Any state that is within budget AND answered
    correctly+cited is recorded; the search returns the lowest-exposure such view.

Determinism: no wall-clock, no RNG draw needed for correctness, but a ``seed`` is
accepted and folded into the deterministic tie-break so the contract (seeded) is
honoured and the frontier order is reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from minaudit import independent_eval
from minaudit.exposure import exposure
from minaudit.necessity import LATTICE, lattice_rank
from minaudit.schema import (
    AuditQuestion,
    GroundTruth,
    RawTrace,
    Role,
    TransformKind,
    View,
    is_skeleton,
    salted_digest,
    walk_leaves,
)
from minaudit.views import build_view

# The transform lattice, low -> high content disclosure (DESIGN §14.2).
_LATTICE: tuple[TransformKind, ...] = tuple(LATTICE)
# The integrity-preserving floor for non-candidate leaves: COMMITMENT keeps the
# chain verifiable at zero content leakage (same floor the predicate-oracle plans
# start from in optimize.minimize).
_FLOOR = TransformKind.COMMITMENT
_METHOD = "answerability_oracle"

# Budgets the gating run sweeps (DESIGN §14.2 / §14.4).
BUDGETS: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.40)
# Beam width: bounded so the search is fast and deterministic; wide enough to find
# the genuine lowest-exposure answerable view across the candidate handful.
DEFAULT_BEAM_WIDTH = 12
DEFAULT_SEED = 7


def _salt(trace: RawTrace) -> str:
    """Per-trace salt matching views.build_full_raw_view / the benchmark."""
    return salted_digest(["full_raw_salt", trace.trace_id], trace.trace_id)


# ---------------------------------------------------------------------------
# Candidate-field discovery (the reader's probe set on full raw)
# ---------------------------------------------------------------------------


def _full_raw_plan(trace: RawTrace) -> dict[str, TransformKind]:
    return {p: TransformKind.KEEP_RAW for p, _ in walk_leaves(trace)}


def candidate_fields(trace: RawTrace, question: AuditQuestion, role: Role) -> list[str]:
    """Non-skeleton concrete paths the honest reader PROBES answering ``question``.

    Built by attaching a recorder to a full-raw view and running ``rule_auditor``:
    every ``view.get(path)`` the reader makes is captured, then filtered to the
    non-skeleton, concrete (``__``-free) leaves.  These are the only fields whose
    fidelity can change the answer, so the beam search varies only them.  Order is
    deterministic (sorted).
    """
    plan = _full_raw_plan(trace)
    view = build_view(trace, plan, role, _METHOD, _salt(trace), recommit=False)
    probed: list[str] = []
    view.set_recorder(lambda p, acc: probed.append(p))
    independent_eval.rule_auditor(view, question, role)
    view.set_recorder(None)
    field_states = view.field_states()
    out: set[str] = set()
    for p in probed:
        if p.startswith("__"):
            continue
        if p not in field_states:
            continue
        if is_skeleton(p):
            continue
        out.add(p)
    return sorted(out)


# ---------------------------------------------------------------------------
# Plan / view construction for a candidate-field assignment
# ---------------------------------------------------------------------------


def _build_plan(
    trace: RawTrace,
    assignment: dict[str, int],
) -> dict[str, TransformKind]:
    """A full per-leaf plan: candidates at their assigned lattice level, every
    other non-skeleton leaf at the COMMITMENT integrity floor.

    Skeleton leaves are forced KEEP_RAW by ``build_view`` regardless, so they need
    no entry; we still emit them at KEEP_RAW for clarity (build_view overrides).
    """
    plan: dict[str, TransformKind] = {}
    for p, _ in walk_leaves(trace):
        if is_skeleton(p):
            plan[p] = TransformKind.KEEP_RAW
        else:
            plan[p] = _FLOOR
    for path, level in assignment.items():
        plan[path] = _LATTICE[level]
    return plan


def _view_for(trace: RawTrace, role: Role, assignment: dict[str, int]) -> View:
    return build_view(trace, _build_plan(trace, assignment), role, _METHOD, _salt(trace),
                      recommit=True)


# ---------------------------------------------------------------------------
# The beam search
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OracleResult:
    """Lowest-exposure answerable view found for one (question, trace, role, B).

    ``answerable`` is True when a within-budget view was found from which the honest
    reader answered correctly + cited.  ``exposure_used`` is that view's role
    exposure (``None`` when not answerable).  ``in_scope`` is False when the sidecar
    does not ground the question on this trace (excluded from accuracy, like the
    headline scorer).
    """

    qid: str
    trace_id: str
    dimension: str
    budget: float
    in_scope: bool
    answerable: bool
    exposure_used: Optional[float]
    note: str = ""


@dataclass(frozen=True)
class MinExposureResult:
    """The GLOBAL lowest-exposure answerable view for one (question, trace, role).

    ``min_exposure`` is the role-exposure of the lowest-exposure view from which the
    honest reader answers correctly + cited (``None`` when no answerable view exists
    at any exposure ≤ the search ceiling).  Answerability at any budget ``B`` is then
    ``min_exposure is not None and min_exposure <= B`` — so one search answers every
    budget (a big speedup over re-searching per budget).  ``in_scope`` mirrors the
    sidecar grounding.
    """

    qid: str
    trace_id: str
    dimension: str
    in_scope: bool
    min_exposure: Optional[float]
    note: str = ""
    # §14.6 fix #2: the WINNING per-leaf transform plan (candidate fields at their
    # chosen lattice levels) of the lowest-exposure answerable view.  None when not
    # answerable / out of scope.  Used to build the per-trace UNION view.
    best_plan: Optional[dict] = None


def _assignment_signature(assignment: dict[str, int], fields: list[str]) -> tuple[int, ...]:
    """Deterministic comparable signature (lattice level per candidate, field order)."""
    return tuple(assignment.get(f, 0) for f in fields)


def search_min_exposure_answerable(
    trace: RawTrace,
    gt: GroundTruth,
    question: AuditQuestion,
    role: Role,
    *,
    ceiling: float = 1.0,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    seed: int = DEFAULT_SEED,
) -> MinExposureResult:
    """Beam-search the lattice for the GLOBAL lowest-exposure answerable+cited view.

    Searches under an exposure ``ceiling`` (default 1.0 == the whole frontier), so
    one search settles answerability at EVERY budget (answerable at B iff
    ``min_exposure <= B``).  Uses the sidecar ONLY for the keep-filter
    (correctness) — that is what makes this an oracle; the ANSWER comes from
    ``independent_eval.rule_auditor`` (the honest reader), never a predicate, so a
    stashed answer-facet cannot win (the reader won't read it).
    """
    label = independent_eval.expected_answer(question, gt, trace)
    dim = question.dimension.value
    if not label.in_scope:
        return MinExposureResult(question.qid, trace.trace_id, dim,
                                 in_scope=False, min_exposure=None,
                                 note="out of scope (sidecar does not ground)")

    fields = candidate_fields(trace, question, role)
    floor_level = lattice_rank(_FLOOR)
    max_level = len(_LATTICE) - 1

    # Per-search memo of (signature -> (exposure, kept_exposure_or_None)) so each
    # distinct assignment is built+scored exactly once (the dominant cost).
    memo: dict[tuple[int, ...], tuple[float, Optional[float]]] = {}

    def _eval(assignment: dict[str, int]) -> tuple[float, Optional[float]]:
        sig = _assignment_signature(assignment, fields)
        hit = memo.get(sig)
        if hit is not None:
            return hit
        view = _view_for(trace, role, assignment)
        exp = exposure(view, trace, role)
        kept: Optional[float] = None
        if exp <= ceiling + 1e-12:
            ans = independent_eval.rule_auditor(view, question, role)
            if (ans.answer != "unknown" and ans.answer == label.value
                    and independent_eval._citation_valid(view, ans.cited_paths)):
                # Anti-cheat (guard the too-good number): a vacuous answer that reads
                # a control as 'holding' because the relevant evidence is ABSENT
                # (e.g. 'no retrieval -> vacuously authorized', citing only the
                # skeleton ``workflow``) is NOT genuine answerability — the answer
                # fell out of a dropped field.  Require at least one cited path that
                # is a NON-skeleton field OR the disclosed integrity evidence, so the
                # view actually DISCLOSES answer-bearing content within budget.
                if any(c == "__integrity__" or (not is_skeleton(c)) for c in ans.cited_paths):
                    kept = exp
        out = (exp, kept)
        memo[sig] = out
        return out

    def _key(assignment: dict[str, int]) -> tuple[float, tuple[int, ...]]:
        exp, _ = _eval(assignment)
        sig = _assignment_signature(assignment, fields)
        # Lower exposure first; deterministic tie-break on the signature, folded
        # with the seed so the contract's seeding is honoured + order reproducible.
        return (exp, tuple(s ^ (seed & 0xFF) for s in sig))

    start: dict[str, int] = {f: floor_level for f in fields}
    best_exposure: Optional[float] = None
    best_assignment: Optional[dict[str, int]] = None

    _, kept = _eval(start)
    if kept is not None:
        best_exposure = kept
        best_assignment = dict(start)

    frontier: list[dict[str, int]] = [dict(start)]
    seen: set[tuple[int, ...]] = {_assignment_signature(start, fields)}
    max_rounds = (max_level - floor_level) * max(1, len(fields)) + 1

    rounds = 0
    while frontier and rounds < max_rounds:
        rounds += 1
        children: list[dict[str, int]] = []
        for state in frontier:
            for f in fields:
                cur = state.get(f, floor_level)
                if cur >= max_level:
                    continue
                child = dict(state)
                child[f] = cur + 1
                sig = _assignment_signature(child, fields)
                if sig in seen:
                    continue
                seen.add(sig)
                # Exposure is NOT monotone in lattice rank for key-holding roles
                # (ENCRYPTED_POINTER leaks 1.0 to a key holder but sits BELOW SUMMARY
                # 0.35 in the lattice), so raising a field can LOWER exposure — do not
                # prune over-ceiling children; the gate lives in ``_eval``.
                _, kept = _eval(child)
                if kept is not None and (best_exposure is None or kept < best_exposure):
                    best_exposure = kept
                    best_assignment = dict(child)
                children.append(child)
        if not children:
            break
        children.sort(key=_key)
        frontier = children[:beam_width]

    note = "answerable" if best_exposure is not None else "no answerable view at any budget"
    best_plan: Optional[dict] = None
    if best_assignment is not None:
        # Record only the candidate-field transform choices (skeleton/floor leaves
        # are reconstructed deterministically when the union plan is built).
        best_plan = {f: _LATTICE[lvl] for f, lvl in best_assignment.items()}
    return MinExposureResult(question.qid, trace.trace_id, dim,
                             in_scope=True, min_exposure=best_exposure, note=note,
                             best_plan=best_plan)


def search_answerable_view(
    trace: RawTrace,
    gt: GroundTruth,
    question: AuditQuestion,
    role: Role,
    budget: float,
    *,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    seed: int = DEFAULT_SEED,
) -> OracleResult:
    """Per-budget convenience wrapper over :func:`search_min_exposure_answerable`.

    Answerable at ``budget`` iff the global lowest-exposure answerable view's
    exposure is ≤ ``budget``.  (Searches under a ceiling == ``budget`` so the work
    is bounded to the budget when called standalone.)
    """
    mer = search_min_exposure_answerable(
        trace, gt, question, role, ceiling=budget, beam_width=beam_width, seed=seed
    )
    if not mer.in_scope:
        return OracleResult(question.qid, trace.trace_id, mer.dimension, budget,
                            in_scope=False, answerable=False, exposure_used=None,
                            note=mer.note)
    answerable = mer.min_exposure is not None and mer.min_exposure <= budget + 1e-12
    return OracleResult(question.qid, trace.trace_id, mer.dimension, budget,
                        in_scope=True, answerable=answerable,
                        exposure_used=(mer.min_exposure if answerable else None),
                        note=mer.note)


# ---------------------------------------------------------------------------
# Aggregation over a (set, role, dimension, budget)
# ---------------------------------------------------------------------------


@dataclass
class AnswerabilityCell:
    """Aggregate answerability-oracle result for one (role, dimension, budget)."""

    role: str
    dimension: str
    budget: float
    n_in_scope: int
    accuracy: float            # answerable / in-scope (within budget, correct+cited)
    mean_exposure_used: float  # mean exposure of the answerable views (0 if none)


def run_answerability_oracle(
    questions: list[AuditQuestion],
    pairs: list[tuple[RawTrace, GroundTruth]],
    role: Role,
    *,
    budgets: tuple[float, ...] = BUDGETS,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    seed: int = DEFAULT_SEED,
    include_held_out: bool = True,
) -> tuple[dict[float, dict[str, AnswerabilityCell]], list[OracleResult]]:
    """Run the answerability oracle over every (question, trace) at each budget.

    Returns ``(cells, results)`` where ``cells[budget][dimension]`` is an
    :class:`AnswerabilityCell` and ``results`` is the flat per-pair list (for the
    CSV / per-pair audit).  Accuracy is ``answerable / in-scope`` at that budget.
    """
    # One min-exposure search per (question, trace) settles every budget (a pair is
    # answerable at B iff its min answerable exposure ≤ B) — a 5x speedup over
    # re-searching per budget, and identical results.
    ceiling = max(budgets)
    results: list[OracleResult] = []
    for q in questions:
        if q.held_out and not include_held_out:
            continue
        for trace, gt in pairs:
            if q.workflow != "*" and q.workflow != trace.workflow:
                continue
            mer = search_min_exposure_answerable(
                trace, gt, q, role, ceiling=ceiling, beam_width=beam_width, seed=seed)
            for b in budgets:
                if not mer.in_scope:
                    results.append(OracleResult(q.qid, trace.trace_id, mer.dimension, b,
                                                in_scope=False, answerable=False,
                                                exposure_used=None, note=mer.note))
                    continue
                answerable = mer.min_exposure is not None and mer.min_exposure <= b + 1e-12
                results.append(OracleResult(
                    q.qid, trace.trace_id, mer.dimension, b, in_scope=True,
                    answerable=answerable,
                    exposure_used=(mer.min_exposure if answerable else None),
                    note=mer.note))

    cells: dict[float, dict[str, AnswerabilityCell]] = {}
    for b in budgets:
        cells[b] = {}
        rows_b = [r for r in results if r.budget == b and r.in_scope]
        dims = sorted({r.dimension for r in rows_b})
        for dim in dims:
            drows = [r for r in rows_b if r.dimension == dim]
            n = len(drows)
            ans = [r for r in drows if r.answerable]
            acc = len(ans) / n if n else 0.0
            mexp = sum(r.exposure_used for r in ans) / len(ans) if ans else 0.0
            cells[b][dim] = AnswerabilityCell(
                role=role.value, dimension=dim, budget=b,
                n_in_scope=n, accuracy=acc, mean_exposure_used=mexp,
            )
        # Pooled "__all__" row across dimensions.
        n_all = len(rows_b)
        ans_all = [r for r in rows_b if r.answerable]
        cells[b]["__all__"] = AnswerabilityCell(
            role=role.value, dimension="__all__", budget=b,
            n_in_scope=n_all,
            accuracy=(len(ans_all) / n_all if n_all else 0.0),
            mean_exposure_used=(sum(r.exposure_used for r in ans_all) / len(ans_all)
                                if ans_all else 0.0),
        )
    return cells, results


# ---------------------------------------------------------------------------
# §14.6 fix #2/#3: per-trace UNION answerability (the FIRST-CLASS gating metric)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TraceUnionResult:
    """One per-trace UNION view: the union of every in-scope question's winning
    evidence, built into a SINGLE view, scored on ALL in-scope questions of the
    trace by the honest reader.

    ``union_exposure`` is that one view's role-exposure (the deployable number — one
    evidence pack answers every question of the trace).  ``n_in_scope`` /
    ``n_correct`` are over the trace's in-scope (sidecar-grounded) questions;
    ``n_all`` / ``n_correct`` give the all-pair lower bound (out-of-scope counted
    unresolved).  ``per_q`` maps qid -> (in_scope, correct) for audit.
    """

    trace_id: str
    workflow: str
    union_exposure: Optional[float]
    n_in_scope: int
    n_correct: int            # correct+cited over in-scope
    n_all: int                # all questions applicable to the trace's workflow
    n_unanswerable_in_scope: int  # in-scope Qs with NO answerable view at any budget
    per_q: dict


def _union_plan(
    trace: RawTrace,
    role: Role,
    plans: list[dict],
) -> dict:
    """Union per-leaf transform plan: for each candidate field, take the HIGHEST
    disclosure (max lattice rank) any question's winning plan assigned it; all other
    non-skeleton leaves sit at the integrity floor; skeleton leaves KEEP_RAW.

    This is the deployable "one evidence pack per trace": retain the union of what
    every in-scope question needs, then a single view answers them all."""
    field_level: dict[str, int] = {}
    for plan in plans:
        for path, kind in plan.items():
            lvl = lattice_rank(kind)
            if path not in field_level or lvl > field_level[path]:
                field_level[path] = lvl
    full: dict = {}
    for p, _ in walk_leaves(trace):
        if is_skeleton(p):
            full[p] = TransformKind.KEEP_RAW
        else:
            full[p] = _FLOOR
    for path, lvl in field_level.items():
        full[path] = _LATTICE[lvl]
    return full


def run_per_trace_union(
    questions: list[AuditQuestion],
    pairs: list[tuple[RawTrace, GroundTruth]],
    role: Role,
    *,
    ceiling: float = 0.30,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    seed: int = DEFAULT_SEED,
    include_held_out: bool = True,
) -> list[TraceUnionResult]:
    """Per-trace UNION answerability (DESIGN §14.6 fix #2/#3).

    For each trace: search each in-scope question's lowest-exposure answerable view
    UNDER ``ceiling`` (the budget the union must live within, default 0.30), union
    the winning plans into ONE view, then score EVERY in-scope question of the trace
    from that single union view with the honest ``rule_auditor``.  A question counts
    correct iff the reader answers it correctly + with valid non-skeleton evidence
    citations from the union view (the same anti-vacuity anti-cheat as the per-query
    oracle).  Returns one :class:`TraceUnionResult` per trace.
    """
    out: list[TraceUnionResult] = []
    for trace, gt in pairs:
        applicable = [q for q in questions
                      if (q.workflow == "*" or q.workflow == trace.workflow)
                      and (include_held_out or not q.held_out)]
        in_scope_qs: list[AuditQuestion] = []
        plans: list[dict] = []
        n_unanswerable = 0
        for q in applicable:
            label = independent_eval.expected_answer(q, gt, trace)
            if not label.in_scope:
                continue
            in_scope_qs.append(q)
            mer = search_min_exposure_answerable(
                trace, gt, q, role, ceiling=ceiling, beam_width=beam_width, seed=seed)
            if mer.best_plan is not None:
                plans.append(mer.best_plan)
            else:
                n_unanswerable += 1
        # Build the union view from the retained evidence (floor when no plan).
        union_plan = _union_plan(trace, role, plans)
        view = build_view(trace, union_plan, role, _METHOD, _salt(trace), recommit=True)
        union_exp = exposure(view, trace, role)
        n_correct = 0
        per_q: dict = {}
        for q in in_scope_qs:
            label = independent_eval.expected_answer(q, gt, trace)
            ans = independent_eval.rule_auditor(view, q, role)
            ok = (ans.answer != "unknown" and ans.answer == label.value
                  and independent_eval._citation_valid(view, ans.cited_paths)
                  and any(c == "__integrity__" or (not is_skeleton(c))
                          for c in ans.cited_paths))
            if ok:
                n_correct += 1
            per_q[q.qid] = (True, ok)
        out.append(TraceUnionResult(
            trace_id=trace.trace_id, workflow=trace.workflow,
            union_exposure=(union_exp if in_scope_qs else None),
            n_in_scope=len(in_scope_qs), n_correct=n_correct,
            n_all=len(applicable),
            n_unanswerable_in_scope=n_unanswerable, per_q=per_q,
        ))
    return out
