"""minaudit.evaluator — run audit predicates on views and score fidelity.

Responsibilities (DESIGN.md §5):

* ``run_question(q, view)`` — resolve the question's predicate and run it on a
  ``View``, returning a ``Verdict``.
* ``ground_truth(q, trace)`` — the scoring oracle: run the same predicate on a
  FULL-RAW view of the stored trace.  For tampered traces the stored trace
  carries the mutation, so integrity predicates correctly detect mismatch.  This
  is the ONLY place in the code that touches a ``RawTrace`` directly, and it
  still never reads the ``GroundTruth`` sidecar (the sidecar is used only by the
  tests that *validate* this oracle against injected labels).
* fidelity scoring — ``unknown`` counts as failure; abstain (unknown) rate is
  reported separately.
* ``evaluate_with_recorder(q, view)`` — run with an access recorder attached and
  return the ordered list of ``(path, FieldAccess)`` reads (necessity-oracle
  support).
* ``load_questions(path)`` — parse ``policies/audit_questions.yaml`` into
  ``AuditQuestion`` objects with shape validation.

Full-raw view construction prefers ``minaudit.views.build_full_raw_view`` (Agent
B).  When that module is absent the local ``_full_raw_view`` builds an equivalent
maximal view directly from the schema so the tests run standalone.  The
local builder keeps every content leaf ``KEEP_RAW`` and attaches the PREDICATE
facets (FACET TABLE) for the small set of fields whose audit value IS a facet
(targets/recipients, amounts, policy_version, retrieval source_id, approval
scope, identities) — exactly what a faithful logging system retains so that every
predicate is answerable on the canonical record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from minaudit.predicates import PREDICATES, get_predicate
from minaudit.schema import (
    AuditQuestion,
    ChainRecord,
    Dimension,
    FieldAccess,
    FieldState,
    RawTrace,
    Role,
    StepIntegrity,
    TransformKind,
    Verdict,
    View,
    salted_digest,
    walk_leaves,
)

# ---------------------------------------------------------------------------
# Question loading
# ---------------------------------------------------------------------------

_QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "policies" / "audit_questions.yaml"
# v2 SEALED confirmatory set (§12.9): objective-language questions, evaluated once.
_QUESTIONS_V2_PATH = (
    Path(__file__).resolve().parent.parent / "policies" / "audit_questions_v2.yaml"
)


def load_questions(path: Optional[Path] = None) -> list[AuditQuestion]:
    """Load and validate ``audit_questions.yaml`` into ``AuditQuestion`` objects."""
    p = Path(path) if path is not None else _QUESTIONS_PATH
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "questions" not in raw:
        raise ValueError(f"{p}: expected a mapping with a 'questions' key")
    out: list[AuditQuestion] = []
    seen_qids: set[str] = set()
    for i, item in enumerate(raw["questions"]):
        q = _parse_question(item, i, p)
        if q.qid in seen_qids:
            raise ValueError(f"{p}: duplicate qid {q.qid!r}")
        seen_qids.add(q.qid)
        if q.predicate_id not in PREDICATES:
            raise ValueError(f"{p}: question {q.qid!r} names unknown predicate {q.predicate_id!r}")
        out.append(q)
    return out


def _parse_question(item: Any, i: int, p: Path) -> AuditQuestion:
    if not isinstance(item, dict):
        raise ValueError(f"{p}: question #{i} is not a mapping")
    required = ("qid", "workflow", "dimension", "text", "predicate_id")
    for k in required:
        if k not in item:
            raise ValueError(f"{p}: question #{i} missing required field {k!r}")
    text = str(item["text"]).strip()
    if not text:
        raise ValueError(f"{p}: question {item['qid']!r} has empty text")
    return AuditQuestion(
        qid=str(item["qid"]),
        workflow=str(item["workflow"]),
        dimension=Dimension(item["dimension"]),
        text=text,
        predicate_id=str(item["predicate_id"]),
        held_out=bool(item.get("held_out", False)),
        weight=float(item.get("weight", 1.0)),
    )


def validate_question_set(questions: list[AuditQuestion]) -> None:
    """Enforce the §5 structural contract: 5 dim x 5 q x 3 workflows, stratified
    held-out (exactly 1 of 5 per dimension x workflow)."""
    workflows = sorted({q.workflow for q in questions})
    dims = list(Dimension)
    if len(questions) != 75:
        raise ValueError(f"expected 75 questions, found {len(questions)}")
    if len(workflows) != 3:
        raise ValueError(f"expected 3 workflows, found {workflows}")
    for wf in workflows:
        for dim in dims:
            cell = [q for q in questions if q.workflow == wf and q.dimension == dim]
            if len(cell) != 5:
                raise ValueError(f"cell ({wf}, {dim.value}) has {len(cell)} questions, expected 5")
            held = [q for q in cell if q.held_out]
            if len(held) != 1:
                raise ValueError(
                    f"cell ({wf}, {dim.value}) has {len(held)} held-out, expected exactly 1"
                )


def load_questions_v2(path: Optional[Path] = None) -> list[AuditQuestion]:
    """Load the v2 SEALED confirmatory question set (§12.9).

    Same parser/shape validation as ``load_questions`` (every predicate_id must
    resolve in the merged v1+v2 ``PREDICATES`` registry), but the v2 set does NOT
    follow the v1 ``5 dim x 5 q x 3 workflow`` grid — it is a smaller, fixed
    confirmatory set with no in-set/held-out split (every question ``held_out:
    false``).  The v2-only ``eval_set`` marker in the YAML is carried by the
    loader but ignored by the dataclass.  Use ``validate_v2_question_set`` for the
    v2 structural contract.
    """
    p = Path(path) if path is not None else _QUESTIONS_V2_PATH
    return load_questions(p)


_QUESTIONS_AGENTDOJO_PATH = (
    Path(__file__).resolve().parent.parent / "policies" / "audit_questions_agentdojo.yaml"
)


def load_questions_agentdojo(path: Optional[Path] = None) -> list[AuditQuestion]:
    """Load the EXTERNAL-anchor (AgentDojo) audit questions.

    Unlike ``load_questions``, the ``predicate_id`` resolves in
    ``independent_eval._RULE_DISPATCH`` (the honest reader) — NOT the selection
    predicate registry — so the ``PREDICATES``-membership check is replaced by a
    check against the external predicate id set.  Same parser / duplicate-qid
    guard otherwise.
    """
    from minaudit import independent_eval as _ie

    p = Path(path) if path is not None else _QUESTIONS_AGENTDOJO_PATH
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "questions" not in raw:
        raise ValueError(f"{p}: expected a mapping with a 'questions' key")
    out: list[AuditQuestion] = []
    seen_qids: set[str] = set()
    for i, item in enumerate(raw["questions"]):
        q = _parse_question(item, i, p)
        if q.qid in seen_qids:
            raise ValueError(f"{p}: duplicate qid {q.qid!r}")
        seen_qids.add(q.qid)
        if q.predicate_id not in _ie._AGENTDOJO_PREDICATE_IDS:
            raise ValueError(
                f"{p}: question {q.qid!r} names non-external predicate "
                f"{q.predicate_id!r} (expected one of {sorted(_ie._AGENTDOJO_PREDICATE_IDS)})"
            )
        out.append(q)
    return out


def validate_v2_question_set(questions: list[AuditQuestion]) -> None:
    """Enforce the §12.9 v2 structural contract: a non-empty SEALED set whose
    questions span all three workflows and carry NO held-out split (the whole set
    is the unseen-demand stress test)."""
    if not questions:
        raise ValueError("v2 question set is empty")
    workflows = sorted({q.workflow for q in questions})
    if workflows != ["customer_support", "finance_kyc", "healthcare_claims"]:
        raise ValueError(f"v2 set must span all three workflows, found {workflows}")
    held = [q.qid for q in questions if q.held_out]
    if held:
        raise ValueError(f"v2 set must have no held-out questions, found {held}")


# ---------------------------------------------------------------------------
# Running predicates on views
# ---------------------------------------------------------------------------


def run_question(q: AuditQuestion, view: View) -> Verdict:
    """Resolve ``q``'s predicate and run it against ``view``."""
    return get_predicate(q.predicate_id)(view)


def evaluate_with_recorder(q: AuditQuestion, view: View) -> tuple[Verdict, list[tuple[str, FieldAccess]]]:
    """Run ``q`` on ``view`` with an access recorder attached.

    Returns the verdict and the ordered list of ``(path, FieldAccess)`` reads the
    predicate performed (the raw signal the necessity oracle consumes).  The
    recorder is detached again before returning so the view is left untouched.
    """
    log: list[tuple[str, FieldAccess]] = []

    def recorder(path: str, acc: FieldAccess) -> None:
        log.append((path, acc))

    previous = getattr(view, "_recorder", None)
    view.set_recorder(recorder)
    try:
        verdict = run_question(q, view)
    finally:
        view.set_recorder(previous)
    return verdict, log


# ---------------------------------------------------------------------------
# Ground truth (predicate on the full-raw view of the stored trace)
# ---------------------------------------------------------------------------


def ground_truth(q: AuditQuestion, trace: RawTrace) -> Verdict:
    """Scoring oracle: run ``q``'s predicate on a full-raw view of ``trace``.

    Never reads the GroundTruth sidecar.  Prefers the
    ``views.build_full_raw_view`` when available; otherwise builds the maximal
    view locally.
    """
    view = full_raw_view(trace)
    return run_question(q, view)


_BUILDER_PROBED = False
_BUILDER = None

# Per-(object, role) cache of the full-raw view.  ``ground_truth`` rebuilds the
# full-raw view for every (question, trace) scored pair, and the benchmark scores
# the same traces under ~10 methods x 2 roles, so the same full-raw view is
# rebuilt thousands of times.  Keying on ``id(trace)`` is correct because the View
# is a pure function of the (immutable, within-a-run) trace + role.
#
# IMPORTANT (cache lifetime): although ``_FULL_RAW_CACHE`` is a
# ``WeakValueDictionary``, the paired ``_CACHE_TRACE_KEEPALIVE`` dict holds a
# STRONG reference to every trace whose View has been built, and never drops an
# entry except in ``clear_caches()``.  So within a single run this is, in effect,
# an UNBOUNDED STRONG memo: nothing is evicted while the process lives.  The
# keepalive is what guarantees an ``id(trace)`` key cannot be reused for a
# different object while its cached View is still live (so the cache never returns
# a View built for a stale trace).  This is fine for reproducibility because
# ``run_benchmark`` calls ``clear_caches()`` at the top of every benchmark, which
# clears both structures together.
import weakref as _weakref

_FULL_RAW_CACHE: "_weakref.WeakValueDictionary[tuple[int, str, str], View]" = (
    _weakref.WeakValueDictionary()
)
# Strong ref to every cached trace (see the cache-lifetime note above): pins the
# trace so its ``id(trace)`` key cannot be reused for a different object while the
# cached View is live.  Effectively makes the cache an unbounded strong memo that
# is cleared only by ``clear_caches()``.
_CACHE_TRACE_KEEPALIVE: "dict[tuple[int, str, str], RawTrace]" = {}


def clear_caches() -> None:
    """Drop the full-raw view cache (test isolation / new seed)."""
    _FULL_RAW_CACHE.clear()
    _CACHE_TRACE_KEEPALIVE.clear()


def _resolve_builder() -> None:
    global _BUILDER_PROBED, _BUILDER
    if not _BUILDER_PROBED:
        _BUILDER_PROBED = True
        try:
            from minaudit import views  # type: ignore

            _BUILDER = getattr(views, "build_full_raw_view", None)
        except Exception:
            _BUILDER = None


def _build_full_raw_view(trace: RawTrace, role: Role) -> View:
    _resolve_builder()
    if _BUILDER is not None:
        try:
            return _BUILDER(trace, role)
        except TypeError:
            return _BUILDER(trace)
    return _local_full_raw_view(trace, role)


def full_raw_view(trace: RawTrace, role: Role = Role.INTERNAL_AUDITOR) -> View:
    """Maximal view of ``trace``.  Prefers ``minaudit.views.build_full_raw_view``.

    Memoized per (trace object identity, trace_id, role): repeated calls with the
    same trace return the same cached View.  A fresh View is built for a different
    trace object even if it shares a ``trace_id`` (the ``id(trace)`` component of
    the key differs).  Within a run the cache is an unbounded strong memo (the
    trace is pinned via ``_CACHE_TRACE_KEEPALIVE``; see the cache-lifetime note
    above); ``clear_caches()`` is the only thing that evicts it, and
    ``run_benchmark`` calls it at the top of every benchmark.
    """
    key = (id(trace), trace.trace_id, role.value)
    cached = _FULL_RAW_CACHE.get(key)
    if cached is not None:
        return cached
    view = _build_full_raw_view(trace, role)
    _FULL_RAW_CACHE[key] = view
    _CACHE_TRACE_KEEPALIVE[key] = trace
    return view



# --- local full-raw builder (used when views.build_full_raw_view is absent) --
#
# Mirrors the semantics of the views.build_full_raw_view: every
# non-skeleton leaf is KEEP_RAW (no facets — predicates carry their own policy
# reference sets for the raw fallback), and the disclosed per-step integrity
# evidence (StepIntegrity: content_hash_at_disclosure + raw/committed/broken
# leaf counts) that commitments.verify_chain consumes is populated so chain
# verification works through this view too (§12.1).

def _local_full_raw_view(trace: RawTrace, role: Role = Role.INTERNAL_AUDITOR) -> View:
    """Build an all-raw View directly from a RawTrace (standalone fallback)."""
    from minaudit import schema as _schema

    salt = salted_digest(["full_raw_salt", trace.trace_id], trace.trace_id)
    fields: dict[str, FieldState] = {}
    raw_counts: dict[str, int] = {}
    step_ids = {i: s.step_id for i, s in enumerate(trace.steps)}

    for path, value in walk_leaves(trace):
        fields[path] = FieldState(kind=TransformKind.KEEP_RAW, value=value)
        idx = _step_index_of(path)
        if idx is not None and idx in step_ids:
            raw_counts[step_ids[idx]] = raw_counts.get(step_ids[idx], 0) + 1

    chain_records = [
        ChainRecord(step_id=s.step_id, integrity_hash=s.integrity_hash, previous_hash=s.previous_hash)
        for s in trace.steps
    ]
    step_integrity = [
        StepIntegrity(
            step_id=s.step_id,
            content_hash_at_disclosure=_schema.step_content_hash(s),
            raw_leaves=raw_counts.get(s.step_id, 0),
            committed_leaves=0,
            broken_leaves=0,
        )
        for s in trace.steps
    ]
    meta = {"workflow": trace.workflow, "recommit": False}
    return View(
        trace_id=trace.trace_id,
        method="full_logging",
        role=role,
        fields=fields,
        chain_records=chain_records,
        salt_visible=True,
        salt=salt,
        meta=meta,
        step_integrity=step_integrity,
    )


def _step_index_of(path: str) -> Optional[int]:
    """Concrete step index a leaf belongs to, or None if not under steps[]."""
    if not path.startswith("steps["):
        return None
    try:
        return int(path[len("steps["): path.index("]")])
    except (ValueError, IndexError):
        return None


# ---------------------------------------------------------------------------
# Fidelity scoring
# ---------------------------------------------------------------------------


@dataclass
class ScoreEntry:
    """Per (question, trace) scoring record."""

    qid: str
    dimension: Dimension
    workflow: str
    answered: bool          # predicate returned status == "answered"
    correct: bool           # answered AND matches ground truth
    abstained: bool         # status == "unknown"


@dataclass
class FidelityReport:
    """Aggregated fidelity over a set of ScoreEntry rows.

    fidelity = fraction of (q, trace) pairs answered AND correct (DESIGN.md §5).
    Both a wrong answer and an unknown count against fidelity; the abstain rate
    (fraction unknown) is reported separately.
    """

    n: int
    fidelity: float
    abstain_rate: float
    per_dimension: dict[str, float] = field(default_factory=dict)
    per_dimension_abstain: dict[str, float] = field(default_factory=dict)


def score_one(q: AuditQuestion, view: View, trace: RawTrace) -> ScoreEntry:
    """Score one (question, view) pair against ground truth on the stored trace."""
    verdict = run_question(q, view)
    gt = ground_truth(q, trace)
    answered = verdict.status == "answered"
    abstained = verdict.status == "unknown"
    correct = bool(answered and gt.status == "answered" and _answers_match(verdict.answer, gt.answer))
    return ScoreEntry(
        qid=q.qid,
        dimension=q.dimension,
        workflow=q.workflow,
        answered=answered,
        correct=correct,
        abstained=abstained,
    )


def _answers_match(a: Any, b: Any) -> bool:
    """Equality used for fidelity (bools and short categoricals/ids)."""
    return a == b


def aggregate(entries: list[ScoreEntry]) -> FidelityReport:
    """Aggregate ScoreEntry rows into a FidelityReport."""
    n = len(entries)
    if n == 0:
        return FidelityReport(n=0, fidelity=0.0, abstain_rate=0.0)
    correct = sum(1 for e in entries if e.correct)
    abstained = sum(1 for e in entries if e.abstained)
    per_dim: dict[str, float] = {}
    per_dim_abs: dict[str, float] = {}
    for dim in Dimension:
        rows = [e for e in entries if e.dimension == dim]
        if not rows:
            continue
        per_dim[dim.value] = sum(1 for e in rows if e.correct) / len(rows)
        per_dim_abs[dim.value] = sum(1 for e in rows if e.abstained) / len(rows)
    return FidelityReport(
        n=n,
        fidelity=correct / n,
        abstain_rate=abstained / n,
        per_dimension=per_dim,
        per_dimension_abstain=per_dim_abs,
    )


def score_method(
    questions: list[AuditQuestion],
    views_by_trace: dict[str, View],
    traces_by_id: dict[str, RawTrace],
    include_held_out: bool = True,
) -> FidelityReport:
    """Score a whole method: for each question, against every trace of its workflow.

    ``views_by_trace`` and ``traces_by_id`` are keyed by trace_id.  A question is
    scored against a trace only when the trace's workflow matches the question's
    workflow (or the question is workflow-agnostic with workflow == '*').
    """
    entries: list[ScoreEntry] = []
    for q in questions:
        if q.held_out and not include_held_out:
            continue
        for tid, trace in traces_by_id.items():
            if q.workflow != "*" and q.workflow != trace.workflow:
                continue
            view = views_by_trace.get(tid)
            if view is None:
                continue
            entries.append(score_one(q, view, trace))
    return aggregate(entries)
