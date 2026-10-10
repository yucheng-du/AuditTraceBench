"""experiments/run_aep.py — the §15-A MECHANISM run (deterministic AEP).

Runs the DETERMINISTIC AEP planner (minaudit.aep) on the v2_diagnostic subset
(and optionally full v2) at the product budget B<=0.30, and asks the
gap-closure question:

  Does the verifier-guided evidence-planning MECHANISM, with a RULE stand-in
  verifier, close >=70% of the gap between metadata_only and the §14 answerability
  ORACLE on the deployable PER-TRACE-UNION view, with wrong<=2% at B<=0.30?

Scoring (HARD independence, DESIGN §15.2): the AEP planner uses its OWN internal
``RuleVerifier`` (a planning SENSOR) to drive the loop, but the FINAL number is
ALWAYS produced by ``independent_eval.rule_auditor`` (the §14.1 honest reader) on
the deployed per-trace-union view — never the rule_verifier.  A rule-verifier vs
rule_auditor pair is a SAME-SOURCE upper bound (labelled as such); the paper's
primary result needs §15-B's source-distinct LLM verifier.

Reference points (all on the SAME per-trace-union deployable framing, scored by
rule_auditor):
  * metadata_only        — the fixed in-budget baseline lower bound;
  * answerability_oracle — the §14 sidecar-using ceiling (per-trace union);
  * rule-AEP             — this planner (deployable, NO sidecar);
  * rule-AEP no-loop     — ablation: initial budgeted selector only (isolates
                           whether the verifier loop does work).

Run:
    .venv/bin/python -m experiments.run_aep              # subset
    .venv/bin/python -m experiments.run_aep --full       # + full v2_diagnostic

Emits reports/results_aep_union.csv + reports/results_aep_loop.csv and prints the
gap-closure verdict.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from minaudit import aep
from minaudit import answerability_oracle as ao
from minaudit import generators_v2, independent_eval
from minaudit.baselines import build_baseline_view
from minaudit.evaluator import load_questions_v2
from minaudit.exposure import exposure
from minaudit.schema import (
    AuditQuestion,
    GroundTruth,
    RawTrace,
    Role,
    View,
    is_skeleton,
    salted_digest,
)
from minaudit.views import build_view

SEED = 7
ROLE = Role.INTERNAL_AUDITOR
BUDGET = 0.30
REPORTS = _REPO_ROOT / "reports"


def _salt(trace: RawTrace) -> str:
    return salted_digest(["full_raw_salt", trace.trace_id], trace.trace_id)


# ---------------------------------------------------------------------------
# FINAL scoring (always by independent_eval.rule_auditor) of one view on a trace
# ---------------------------------------------------------------------------


def _score_view_final(
    view: View,
    trace: RawTrace,
    gt: GroundTruth,
    questions: list[AuditQuestion],
) -> tuple[int, int, int, int]:
    """Score ``view`` on every applicable question of ``trace`` with the FINAL
    ``rule_auditor`` (§14.1).  Returns (n_in_scope, n_correct, n_wrong, n_all).

    A question counts CORRECT iff the honest reader answers correctly + with valid
    NON-skeleton evidence citations (the same anti-vacuity guard the §14 oracle
    uses).  ``n_wrong`` counts a decided-but-incorrect in-scope answer (unknown is
    NOT wrong).  ``n_all`` is the applicable count (all-pair denominator)."""
    applicable = [q for q in questions
                  if q.workflow == "*" or q.workflow == trace.workflow]
    n_in = n_ok = n_wrong = 0
    for q in applicable:
        label = independent_eval.expected_answer(q, gt, trace)
        if not label.in_scope:
            continue
        n_in += 1
        ans = independent_eval.rule_auditor(view, q, ROLE)
        if ans.answer == "unknown":
            continue
        cited_ok = (independent_eval._citation_valid(view, ans.cited_paths)
                    and any(c == "__integrity__" or (not is_skeleton(c))
                            for c in ans.cited_paths))
        if ans.answer == label.value and cited_ok:
            n_ok += 1
        else:
            # A decided answer that is wrong, OR decided-correct but vacuously
            # cited (no real evidence) — both count against the wrong-rate guard
            # only when the answer is the WRONG verdict.  A correct verdict with a
            # weak citation is NOT a wrong answer (it just is not counted correct).
            if ans.answer != label.value:
                n_wrong += 1
    return n_in, n_ok, n_wrong, len(applicable)


# ---------------------------------------------------------------------------
# Per-method per-trace-union scoring
# ---------------------------------------------------------------------------


@dataclass
class UnionRow:
    method: str
    trace_id: str
    workflow: str
    union_exposure: Optional[float]
    n_in_scope: int
    n_correct: int
    n_wrong: int
    n_all: int


def aep_union_rows(
    pairs: list[tuple[RawTrace, GroundTruth]],
    questions: list[AuditQuestion],
    *,
    no_loop: bool = False,
    do_prune: bool = True,
    method_name: str = "rule_aep",
) -> list[UnionRow]:
    """Run the deterministic AEP per-trace-union plan, score the deployed union
    view with the FINAL rule_auditor."""
    rows: list[UnionRow] = []
    for trace, gt in pairs:
        up = aep.plan_trace_union(trace, questions, ROLE, BUDGET,
                                  seed=SEED, no_loop=no_loop, do_prune=do_prune)
        view = build_view(trace, up.union_plan, ROLE, "minaudit_aep",
                          _salt(trace), recommit=True)
        n_in, n_ok, n_wrong, n_all = _score_view_final(view, trace, gt, questions)
        rows.append(UnionRow(method_name, trace.trace_id, trace.workflow,
                             up.union_exposure, n_in, n_ok, n_wrong, n_all))
    return rows


def metadata_union_rows(
    pairs: list[tuple[RawTrace, GroundTruth]],
    questions: list[AuditQuestion],
) -> list[UnionRow]:
    """metadata_only fixed-view lower bound, scored by the FINAL reader."""
    rows: list[UnionRow] = []
    for trace, gt in pairs:
        view = build_baseline_view("metadata_only", trace, ROLE, salt=_salt(trace))
        exp = exposure(view, trace, ROLE)
        n_in, n_ok, n_wrong, n_all = _score_view_final(view, trace, gt, questions)
        rows.append(UnionRow("metadata_only", trace.trace_id, trace.workflow,
                             exp, n_in, n_ok, n_wrong, n_all))
    return rows


def oracle_union_rows(
    pairs: list[tuple[RawTrace, GroundTruth]],
    questions: list[AuditQuestion],
) -> list[UnionRow]:
    """The §14 answerability-oracle per-trace-union (sidecar CEILING), scored by
    the FINAL rule_auditor.  We REBUILD the oracle's union view per trace (union of
    each in-scope question's lowest-exposure answerable plan) and re-score it with
    the same ``_score_view_final`` used for AEP — so the oracle's wrong-rate is
    computed honestly on the identical footing, not asserted to 0."""
    rows: list[UnionRow] = []
    for trace, gt in pairs:
        applicable = [q for q in questions
                      if q.workflow == "*" or q.workflow == trace.workflow]
        plans: list[dict] = []
        for q in applicable:
            label = independent_eval.expected_answer(q, gt, trace)
            if not label.in_scope:
                continue
            mer = ao.search_min_exposure_answerable(
                trace, gt, q, ROLE, ceiling=BUDGET, seed=SEED)
            if mer.best_plan is not None:
                plans.append(mer.best_plan)
        union_plan = ao._union_plan(trace, ROLE, plans)
        view = build_view(trace, union_plan, ROLE, ao._METHOD, _salt(trace),
                          recommit=True)
        union_exp = exposure(view, trace, ROLE)
        n_in, n_ok, n_wrong, n_all = _score_view_final(view, trace, gt, questions)
        rows.append(UnionRow("answerability_oracle", trace.trace_id, trace.workflow,
                             union_exp, n_in, n_ok, n_wrong, n_all))
    return rows


# ---------------------------------------------------------------------------
# Aggregate + gap-closure
# ---------------------------------------------------------------------------


@dataclass
class Agg:
    method: str
    n_in_scope: int
    n_correct: int
    n_wrong: int
    n_all: int
    in_scope_acc: float
    all_pair_acc: float
    wrong_rate: float
    exp_mean: float
    exp_max: float
    pct_le_budget: float


def aggregate(rows: list[UnionRow]) -> Agg:
    tot_in = sum(r.n_in_scope for r in rows)
    tot_ok = sum(r.n_correct for r in rows)
    tot_wrong = sum(r.n_wrong for r in rows)
    tot_all = sum(r.n_all for r in rows)
    exps = [r.union_exposure for r in rows if r.union_exposure is not None]
    n = len(exps)
    le = sum(1 for e in exps if e <= BUDGET + 1e-12)
    return Agg(
        method=rows[0].method if rows else "?",
        n_in_scope=tot_in, n_correct=tot_ok, n_wrong=tot_wrong, n_all=tot_all,
        in_scope_acc=(tot_ok / tot_in if tot_in else 0.0),
        all_pair_acc=(tot_ok / tot_all if tot_all else 0.0),
        wrong_rate=(tot_wrong / tot_in if tot_in else 0.0),
        exp_mean=(statistics.mean(exps) if exps else 0.0),
        exp_max=(max(exps) if exps else 0.0),
        pct_le_budget=(le / n if n else 0.0),
    )


def gap_closure(aep_acc: float, meta_acc: float, oracle_acc: float) -> float:
    denom = oracle_acc - meta_acc
    if abs(denom) < 1e-12:
        return 0.0
    return (aep_acc - meta_acc) / denom


# ---------------------------------------------------------------------------
# Loop-works telemetry: per-iteration answerability (verifier) + exposure
# ---------------------------------------------------------------------------


@dataclass
class LoopRow:
    trace_id: str
    qid: str
    iteration: int
    verifier_answerable: bool
    exposure: float


def loop_telemetry(
    pairs: list[tuple[RawTrace, GroundTruth]],
    questions: list[AuditQuestion],
) -> tuple[list[LoopRow], dict[int, tuple[int, int]]]:
    """Per (trace, question, iteration) verifier-answerability + exposure, plus a
    per-iteration (n_answerable, n_total) summary across all in-scope questions.

    This shows the LOOP DOES WORK: how many questions move from abstain->answerable
    across iterations 0..K (the no-loop ablation is iteration 0 alone)."""
    rows: list[LoopRow] = []
    per_iter: dict[int, list[bool]] = {}
    verifier = aep.RuleVerifier()
    for trace, gt in pairs:
        inventory = aep.evidence_inventory(trace, ROLE)
        applicable = [q for q in questions
                      if q.workflow == "*" or q.workflow == trace.workflow]
        for q in applicable:
            label = independent_eval.expected_answer(q, gt, trace)
            if not label.in_scope:
                continue
            spec = aep.rule_compiler(q)
            pr = aep.plan_question(trace, spec, inventory, ROLE, BUDGET,
                                   seed=SEED, verifier=verifier, do_prune=False)
            for (it, ans, exp) in pr.iter_telemetry:
                rows.append(LoopRow(trace.trace_id, q.qid, it, ans, exp))
                per_iter.setdefault(it, []).append(ans)
    summary = {it: (sum(1 for a in lst if a), len(lst))
               for it, lst in sorted(per_iter.items())}
    return rows, summary


# ---------------------------------------------------------------------------
# CSV emission
# ---------------------------------------------------------------------------


def write_union_csv(set_name: str, all_rows: dict[str, list[UnionRow]], path: Path) -> None:
    hdr = ("set,method,trace_id,workflow,union_exposure,n_in_scope,n_correct,"
           "n_wrong,n_all")
    lines = [hdr]
    for method, rows in all_rows.items():
        for r in rows:
            lines.append(",".join([
                set_name, method, r.trace_id, r.workflow,
                ("" if r.union_exposure is None else f"{r.union_exposure:.6f}"),
                str(r.n_in_scope), str(r.n_correct), str(r.n_wrong), str(r.n_all),
            ]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_loop_csv(set_name: str, rows: list[LoopRow], path: Path) -> None:
    hdr = "set,trace_id,qid,iteration,verifier_answerable,exposure"
    lines = [hdr]
    for r in rows:
        lines.append(",".join([
            set_name, r.trace_id, r.qid, str(r.iteration),
            "1" if r.verifier_answerable else "0", f"{r.exposure:.6f}",
        ]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Run + report one set
# ---------------------------------------------------------------------------


@dataclass
class SetResult:
    set_name: str
    n_traces: int
    aep: Agg
    aep_noloop: Agg
    meta: Agg
    oracle: Agg
    gap: float
    gap_noloop: float
    loop_summary: dict[int, tuple[int, int]]
    union_rows: dict[str, list[UnionRow]]
    loop_rows: list[LoopRow]


def run_set(
    set_name: str,
    pairs: list[tuple[RawTrace, GroundTruth]],
    questions: list[AuditQuestion],
) -> SetResult:
    aep_rows = aep_union_rows(pairs, questions, no_loop=False, method_name="rule_aep")
    noloop_rows = aep_union_rows(pairs, questions, no_loop=True, do_prune=False,
                                 method_name="rule_aep_no_loop")
    meta_rows = metadata_union_rows(pairs, questions)
    oracle_rows = oracle_union_rows(pairs, questions)

    aep_agg = aggregate(aep_rows)
    noloop_agg = aggregate(noloop_rows)
    meta_agg = aggregate(meta_rows)
    oracle_agg = aggregate(oracle_rows)

    gap = gap_closure(aep_agg.in_scope_acc, meta_agg.in_scope_acc, oracle_agg.in_scope_acc)
    gap_nl = gap_closure(noloop_agg.in_scope_acc, meta_agg.in_scope_acc, oracle_agg.in_scope_acc)

    loop_rows, loop_summary = loop_telemetry(pairs, questions)
    union_rows = {
        "rule_aep": aep_rows, "rule_aep_no_loop": noloop_rows,
        "metadata_only": meta_rows, "answerability_oracle": oracle_rows,
    }
    return SetResult(set_name, len(pairs), aep_agg, noloop_agg, meta_agg,
                     oracle_agg, gap, gap_nl, loop_summary, union_rows, loop_rows)


def report(res: SetResult) -> str:
    lines = [
        f"=== §15-A AEP MECHANISM — {res.set_name} "
        f"(role={ROLE.value}, {res.n_traces} traces, B<={BUDGET}, "
        f"PER-TRACE UNION scored by FINAL rule_auditor) ===",
        f"  independence: verifier={aep.VERIFIER_IDENTITY} | "
        f"final_eval={aep.FINAL_EVALUATOR_IDENTITY}",
        f"               class = {aep.INDEPENDENCE_CLASS}",
        "",
        f"  {'method':24} {'in-scope acc':>14} {'all-pair':>10} "
        f"{'wrong':>8} {'exp mean':>9} {'exp max':>8} {'%<=B':>7}",
    ]
    for a in (res.oracle, res.aep, res.aep_noloop, res.meta):
        lines.append(
            f"  {a.method:24} "
            f"{a.n_correct:4d}/{a.n_in_scope:<4d}={a.in_scope_acc:6.4f} "
            f"{a.all_pair_acc:10.4f} {a.wrong_rate:8.4f} "
            f"{a.exp_mean:9.4f} {a.exp_max:8.4f} {a.pct_le_budget:7.3f}")
    lines += [
        "",
        f"  GAP-CLOSURE (rule-AEP)         = "
        f"({res.aep.in_scope_acc:.4f} - {res.meta.in_scope_acc:.4f}) / "
        f"({res.oracle.in_scope_acc:.4f} - {res.meta.in_scope_acc:.4f}) "
        f"= {res.gap:.4f}",
        f"  GAP-CLOSURE (no-loop ablation) = {res.gap_noloop:.4f}",
        "",
        "  --- LOOP DOES WORK: per-iteration verifier-answerable / total ---",
    ]
    base = None
    for it, (a, tot) in res.loop_summary.items():
        frac = a / tot if tot else 0.0
        if base is None:
            base = a
        lines.append(f"    iter {it}: {a}/{tot} = {frac:.4f}"
                     + (f"  (+{a - base} vs iter0)" if it > 0 else "  (no-loop baseline)"))
    # gap-closure criterion
    kill_met = (res.gap >= 0.70 and res.aep.wrong_rate <= 0.02
                and res.aep.exp_max <= BUDGET + 1e-9)
    lines += [
        "",
        f"  GAP-CLOSURE CHECK (gap-closure>=70% AND wrong<=2% at B<=0.30): "
        f"{'MET' if kill_met else 'NOT MET'}",
        f"    gap-closure={res.gap:.4f} (>=0.70? {res.gap >= 0.70}); "
        f"wrong={res.aep.wrong_rate:.4f} (<=0.02? {res.aep.wrong_rate <= 0.02}); "
        f"max union exp={res.aep.exp_max:.4f} (<=0.30? {res.aep.exp_max <= BUDGET + 1e-9})",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    from experiments.run_answerability_gating import stratified_v2_subset

    ap = argparse.ArgumentParser(description="§15-A deterministic AEP mechanism run")
    ap.add_argument("--full", action="store_true", help="also run full v2_diagnostic")
    ap.add_argument("--subset-size", type=int, default=21)
    args = ap.parse_args(argv)

    v2_pairs = generators_v2.build_all(SEED)
    v2_q = load_questions_v2()

    subset = stratified_v2_subset(v2_pairs, target=args.subset_size)
    print(f"[§15-A] stratified v2_diagnostic subset: {len(subset)} traces, "
          f"workflows={sorted({t.workflow for t, _ in subset})}")
    sub = run_set("v2_diagnostic_subset", subset, v2_q)
    print()
    print(report(sub))

    results = [sub]
    if args.full:
        print("\n[--full] running full v2_diagnostic ...")
        full = run_set("v2_diagnostic", v2_pairs, v2_q)
        print()
        print(report(full))
        results.append(full)

    for res in results:
        write_union_csv(res.set_name, res.union_rows,
                        REPORTS / f"results_aep_union_{res.set_name}.csv")
        write_loop_csv(res.set_name, res.loop_rows,
                       REPORTS / f"results_aep_loop_{res.set_name}.csv")
    print(f"\nWrote per-set union + loop CSVs under {REPORTS}/results_aep_*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
