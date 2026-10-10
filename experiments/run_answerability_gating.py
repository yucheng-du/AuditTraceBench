"""experiments/run_answerability_gating.py — the §14.3/§14.4 GATING run.

Produces the DECISIVE table (DESIGN §14.4): the ANSWERABILITY ORACLE
(``minaudit.answerability_oracle``) frontier next to the PREDICATE ORACLE and the
in-budget baselines (metadata_only, hash_everything) and the redaction CEILING
(pii_redaction_recommit), per budget {0.05,0.10,0.20,0.30,0.40}, on a stratified
v2_diagnostic subset (and optionally full v2_diagnostic + v1).

All methods are scored on ONE metric so they are comparable at each budget:

    accuracy@B = (# in-scope (question, trace) pairs the method answers CORRECTLY
                  + with valid EVIDENCE citations from a view whose role-exposure
                  is ≤ B) / (# in-scope pairs)

For the answerability oracle this is the beam-searched lowest-exposure answerable
view (answerable@B iff its min exposure ≤ B).  For the predicate oracle and the
fixed baselines it is: their single view answers correctly+cited AND its exposure
≤ B.  Everything is scored by the HONEST ``rule_auditor`` (§14.1) against the
sidecar — never a selection predicate.

Run:
    .venv/bin/python -m experiments.run_answerability_gating            # subset only
    .venv/bin/python -m experiments.run_answerability_gating --full     # + full v2 + v1

Emits reports/results_answerability_oracle.csv and prints the verdict.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from minaudit import answerability_oracle as ao
from minaudit import generators_v2, independent_eval
from minaudit.baselines import build_baseline_view
from minaudit.evaluator import load_questions, load_questions_v2
from minaudit.exposure import exposure
from minaudit.generators import build_all as build_all_v1
from minaudit.necessity import heuristic_predict, measure_oracle
from minaudit.optimize import minimize
from minaudit.schema import (
    AuditQuestion,
    Dimension,
    GroundTruth,
    RawTrace,
    Role,
    View,
    salted_digest,
)
from minaudit.views import build_view

SEED = 7
ROLE = Role.INTERNAL_AUDITOR
BUDGETS = ao.BUDGETS
# The in-budget competitors + the redaction ceiling (note:
# redaction/full logging are out-of-bounds CEILING references; metadata/hash are
# the real in-budget competitors).
BASELINE_METHODS = ("metadata_only", "hash_everything", "pii_redaction_recommit")
REPORTS = _REPO_ROOT / "reports"


def _salt(trace: RawTrace) -> str:
    return salted_digest(["full_raw_salt", trace.trace_id], trace.trace_id)


# ---------------------------------------------------------------------------
# Stratified v2_diagnostic subset (≈20 traces covering all 5 dimensions)
# ---------------------------------------------------------------------------


def stratified_v2_subset(
    pairs: list[tuple[RawTrace, GroundTruth]],
    *,
    target: int = 21,
) -> list[tuple[RawTrace, GroundTruth]]:
    """Pick ≈``target`` v2 traces covering all distinct scenarios (and thus all 5
    dimensions), deterministically.

    v2 has 36 distinct scenarios across 3 workflows; one trace per scenario already
    spans every dimension and every control flavour (compliant / each violation /
    tamper / recovery).  We take the FIRST instance of each scenario in id order,
    then truncate to ``target`` keeping a round-robin across workflows so all three
    domains stay represented.  Fully deterministic (id-sorted)."""
    by_scenario: dict[str, tuple[RawTrace, GroundTruth]] = {}
    for t, gt in sorted(pairs, key=lambda tg: tg[0].trace_id):
        pref = independent_eval._scenario_prefix(t.trace_id)
        if pref not in by_scenario:
            by_scenario[pref] = (t, gt)
    firsts = list(by_scenario.values())
    # Round-robin across workflows so the truncation keeps all 3 domains.
    by_wf: dict[str, list[tuple[RawTrace, GroundTruth]]] = {}
    for t, gt in firsts:
        by_wf.setdefault(t.workflow, []).append((t, gt))
    for wf in by_wf:
        by_wf[wf].sort(key=lambda tg: tg[0].trace_id)
    out: list[tuple[RawTrace, GroundTruth]] = []
    wfs = sorted(by_wf)
    i = 0
    while len(out) < target and any(by_wf[wf] for wf in wfs):
        wf = wfs[i % len(wfs)]
        if by_wf[wf]:
            out.append(by_wf[wf].pop(0))
        i += 1
    return out


# ---------------------------------------------------------------------------
# Method-view builders (predicate oracle + baselines) on a trace set
# ---------------------------------------------------------------------------


def predicate_oracle_views(
    pairs: list[tuple[RawTrace, GroundTruth]],
    questions: list[AuditQuestion],
    role: Role,
) -> dict[str, View]:
    """The predicate-oracle minimized view per trace (the WRONG-target ceiling)."""
    traces = [t for t, _ in pairs]
    inset = [q for q in questions if not q.held_out]
    nm = measure_oracle(inset, traces, role)
    views: dict[str, View] = {}
    for t in traces:
        plan, recommit = minimize(nm, inset, t, role, exposure)
        views[t.trace_id] = build_view(t, plan, role, "minaudit_oracle", _salt(t), recommit)
    return views


def baseline_views(
    pairs: list[tuple[RawTrace, GroundTruth]],
    method: str,
    role: Role,
) -> dict[str, View]:
    return {t.trace_id: build_baseline_view(method, t, role, salt=_salt(t)) for t, _ in pairs}


# ---------------------------------------------------------------------------
# Comparison cells: accuracy@B for a FIXED-view method (oracle / baseline)
# ---------------------------------------------------------------------------


@dataclass
class FixedCell:
    method: str
    dimension: str
    budget: float
    n_in_scope: int
    accuracy: float          # correct+cited AND exposure ≤ B, over in-scope
    mean_exposure_used: float


def fixed_view_cells(
    method: str,
    views: dict[str, View],
    pairs: list[tuple[RawTrace, GroundTruth]],
    questions: list[AuditQuestion],
    role: Role,
) -> dict[float, dict[str, FixedCell]]:
    """Per (budget, dimension) accuracy for a FIXED-view method.

    A pair counts as answered@B iff the method's single view (a) has exposure ≤ B
    and (b) the honest ``rule_auditor`` answers it correctly + with valid evidence
    citations (same evidence-citation anti-cheat as the answerability oracle).
    """
    # Pre-compute per-pair: (in_scope, exposure, correct_cited) once.
    @dataclass
    class _Row:
        dim: str
        in_scope: bool
        exp: float
        correct_cited: bool

    rows: list[_Row] = []
    for q in questions:
        for trace, gt in pairs:
            if q.workflow != "*" and q.workflow != trace.workflow:
                continue
            view = views.get(trace.trace_id)
            if view is None:
                continue
            label = independent_eval.expected_answer(q, gt, trace)
            if not label.in_scope:
                rows.append(_Row(q.dimension.value, False, 0.0, False))
                continue
            exp = exposure(view, trace, role)
            ans = independent_eval.rule_auditor(view, q, role)
            ok = (ans.answer != "unknown" and ans.answer == label.value
                  and independent_eval._citation_valid(view, ans.cited_paths)
                  and any(c == "__integrity__" or (not _is_skeleton(c)) for c in ans.cited_paths))
            rows.append(_Row(q.dimension.value, True, exp, ok))

    cells: dict[float, dict[str, FixedCell]] = {}
    for b in BUDGETS:
        cells[b] = {}
        in_rows = [r for r in rows if r.in_scope]
        dims = sorted({r.dim for r in in_rows}) + ["__all__"]
        for dim in dims:
            drows = in_rows if dim == "__all__" else [r for r in in_rows if r.dim == dim]
            n = len(drows)
            ans = [r for r in drows if r.correct_cited and r.exp <= b + 1e-12]
            acc = len(ans) / n if n else 0.0
            mexp = sum(r.exp for r in ans) / len(ans) if ans else 0.0
            cells[b][dim] = FixedCell(method, dim, b, n, acc, mexp)
    return cells


def _is_skeleton(path: str) -> bool:
    from minaudit.schema import is_skeleton
    return is_skeleton(path)


# ---------------------------------------------------------------------------
# Run a whole set (answerability oracle + predicate oracle + baselines)
# ---------------------------------------------------------------------------


@dataclass
class SetResult:
    set_name: str
    role: Role
    ans_cells: dict[float, dict[str, ao.AnswerabilityCell]]
    pred_cells: dict[float, dict[str, FixedCell]]
    base_cells: dict[str, dict[float, dict[str, FixedCell]]]  # method -> cells
    n_traces: int
    n_questions: int
    # §14.6 fix #2/#3: per-trace UNION (one evidence pack/trace, scored on all Qs).
    union: list[ao.TraceUnionResult]
    # all-pair denominator (in-scope + out-of-scope) of the per-query oracle @gate.
    n_query_applicable_at_gate: int
    n_query_answerable_at_gate: int


# Per-trace-union ceiling = the build-gate budget (DESIGN §14.6 #5).
UNION_CEILING = 0.30


def run_set(
    set_name: str,
    pairs: list[tuple[RawTrace, GroundTruth]],
    questions: list[AuditQuestion],
    role: Role,
    *,
    beam_width: int = ao.DEFAULT_BEAM_WIDTH,
) -> SetResult:
    ans_cells, ans_results = ao.run_answerability_oracle(
        questions, pairs, role, budgets=BUDGETS, beam_width=beam_width, seed=SEED)
    pred_views = predicate_oracle_views(pairs, questions, role)
    pred_cells = fixed_view_cells("predicate_oracle", pred_views, pairs, questions, role)
    base_cells: dict[str, dict[float, dict[str, FixedCell]]] = {}
    for m in BASELINE_METHODS:
        bv = baseline_views(pairs, m, role)
        base_cells[m] = fixed_view_cells(m, bv, pairs, questions, role)
    union = ao.run_per_trace_union(
        questions, pairs, role, ceiling=UNION_CEILING, beam_width=beam_width, seed=SEED)
    # all-pair lower bound of the per-query oracle at the gate budget.
    at_gate = [r for r in ans_results if abs(r.budget - UNION_CEILING) < 1e-9]
    n_app = len(at_gate)
    n_ans = sum(1 for r in at_gate if r.answerable)
    return SetResult(set_name, role, ans_cells, pred_cells, base_cells,
                     len(pairs), len(questions), union, n_app, n_ans)


# ---------------------------------------------------------------------------
# CSV emission
# ---------------------------------------------------------------------------

_CSV_HEADER = ("set,role,method,dimension,budget,n_in_scope,accuracy,mean_exposure_used")


def _csv_rows_for_set(res: SetResult) -> list[str]:
    lines: list[str] = []

    def emit(method: str, b: float, dim: str, n: int, acc: float, mexp: float) -> None:
        lines.append(",".join([
            res.set_name, res.role.value, method, dim, f"{b:.2f}",
            str(n), f"{acc:.6f}", f"{mexp:.6f}",
        ]))

    for b in BUDGETS:
        # answerability oracle
        for dim, c in sorted(res.ans_cells[b].items()):
            emit("answerability_oracle", b, dim, c.n_in_scope, c.accuracy, c.mean_exposure_used)
        # predicate oracle
        for dim, c in sorted(res.pred_cells[b].items()):
            emit("predicate_oracle", b, dim, c.n_in_scope, c.accuracy, c.mean_exposure_used)
        # baselines + redaction ceiling
        for m in BASELINE_METHODS:
            for dim, c in sorted(res.base_cells[m][b].items()):
                emit(m, b, dim, c.n_in_scope, c.accuracy, c.mean_exposure_used)
    return lines


def write_csv(results: list[SetResult], path: Path) -> None:
    lines = [_CSV_HEADER]
    for res in results:
        lines.extend(_csv_rows_for_set(res))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Decisive table + verdict (DESIGN §14.4)
# ---------------------------------------------------------------------------


def _pooled_acc(cells: dict[float, dict[str, object]], b: float) -> float:
    cell = cells[b].get("__all__")
    return getattr(cell, "accuracy", 0.0) if cell else 0.0


def decisive_table(res: SetResult) -> str:
    """The §14.4 decisive table for one set: pooled accuracy per method per budget."""
    methods = [("answerability_oracle", res.ans_cells),
               ("predicate_oracle", res.pred_cells)]
    for m in BASELINE_METHODS:
        methods.append((m, res.base_cells[m]))
    head = f"{'method':22}" + "".join(f"  B={b:.2f}" for b in BUDGETS)
    lines = [f"=== DECISIVE TABLE — {res.set_name} (role={res.role.value}, "
             f"{res.n_traces} traces, pooled accuracy@budget) ===", head]
    for name, cells in methods:
        row = f"{name:22}" + "".join(f"  {_pooled_acc(cells, b):6.3f}" for b in BUDGETS)
        lines.append(row)
    # exposure-used row for the answerability oracle (mean over answerable pairs).
    exp_row = f"{'ans_oracle exp-used':22}"
    for b in BUDGETS:
        c = res.ans_cells[b].get("__all__")
        exp_row += f"  {(getattr(c, 'mean_exposure_used', 0.0)):6.3f}"
    lines.append(exp_row)
    return "\n".join(lines)


def per_dimension_table(res: SetResult) -> str:
    lines = [f"--- answerability oracle per-dimension accuracy@budget — {res.set_name} ---"]
    dims = [d.value for d in Dimension]
    head = f"{'dimension':28}" + "".join(f"  B={b:.2f}" for b in BUDGETS)
    lines.append(head)
    for dim in dims:
        if not any(dim in res.ans_cells[b] for b in BUDGETS):
            continue
        row = f"{dim:28}"
        for b in BUDGETS:
            c = res.ans_cells[b].get(dim)
            row += f"  {(c.accuracy if c else 0.0):6.3f}"
        lines.append(row)
    return "\n".join(lines)


def verdict(v2_res: SetResult, full_logging_zero_wrong: bool) -> str:
    """The §14.4 GATING verdict from the v2_diagnostic answerability oracle."""
    acc_030 = _pooled_acc(v2_res.ans_cells, 0.30)
    acc_040 = _pooled_acc(v2_res.ans_cells, 0.40)
    if not full_logging_zero_wrong:
        tag = "BUG"
        msg = ("full_logging is NOT 1.000/zero-wrong under the honest reader — "
               "evaluator/lattice bug; fix before any claim.")
    elif acc_030 >= 0.75:
        tag = "GREEN"
        msg = ("answerability oracle ≥0.75 @ B≤0.30 on v2_diagnostic — v2's 0.655 "
               "predicate-oracle was a WRONG-TARGET artifact; proceed to §15 AEP.")
    elif acc_030 >= 0.70:
        tag = "YELLOW"
        msg = ("answerability oracle 0.70–0.75 @ B≤0.30 — salvageable but budget "
               "tight; expand provenance-bearing derived facets and re-test.")
    elif acc_040 <= 0.67:
        tag = "RED"
        msg = ("answerability oracle ~0.65 even at high budget — the low-budget cap "
               "is REAL on the objective regime; reframe to frontier characterization.")
    else:
        tag = "YELLOW/RED boundary"
        msg = (f"answerability @B=0.30={acc_030:.3f}, @B=0.40={acc_040:.3f} — between "
               "thresholds.")
    return (f"GATING VERDICT [{tag}]: {msg}\n"
            f"  answerability-oracle pooled accuracy @ B≤0.30 = {acc_030:.4f} "
            f"(@ B=0.40 = {acc_040:.4f}) on v2_diagnostic ({v2_res.n_traces} traces).")


# ---------------------------------------------------------------------------
# §14.6 per-trace UNION table + build gate
# ---------------------------------------------------------------------------


def union_summary(res: SetResult) -> str:
    import statistics

    u = res.union
    tot_in = sum(x.n_in_scope for x in u)
    tot_ok = sum(x.n_correct for x in u)
    tot_all = sum(x.n_all for x in u)
    exps = sorted(x.union_exposure for x in u if x.union_exposure is not None)
    n = len(exps)
    in_acc = tot_ok / tot_in if tot_in else 0.0
    all_acc = tot_ok / tot_all if tot_all else 0.0
    p90 = exps[int(0.9 * (n - 1))] if n else 0.0
    lines = [
        f"--- PER-TRACE UNION (B<=0.30) — {res.set_name} (DESIGN §14.6 fix #2/#3) ---",
        f"  in-scope accuracy    : {tot_ok}/{tot_in} = {in_acc:.4f}",
        f"  all-pair lower bound : {tot_ok}/{tot_all} = {all_acc:.4f}",
        f"  per-query in-scope @ B=0.30 (compare): "
        f"{res.n_query_answerable_at_gate}/{res.n_query_applicable_at_gate} all-pair = "
        f"{(res.n_query_answerable_at_gate/res.n_query_applicable_at_gate if res.n_query_applicable_at_gate else 0):.4f}",
        f"  union exposure mean={statistics.mean(exps) if exps else 0:.4f} "
        f"median={statistics.median(exps) if exps else 0:.4f} "
        f"p90={p90:.4f} max={max(exps) if exps else 0:.4f}",
    ]
    for b in (0.20, 0.25, 0.30):
        le = sum(1 for v in exps if v <= b + 1e-12)
        lines.append(f"  %traces union-exp<=B={b:.2f}: {(le/n if n else 0):.4f} ({le}/{n})")
    holds = (in_acc >= 0.93 and (max(exps) if exps else 1.0) <= 0.30 + 1e-9)
    lines.append(f"  BUILD GATE (in-scope union acc ~0.951, max exp<=0.30): "
                 f"{'HOLDS (GREEN)' if holds else 'DOES NOT HOLD'}")
    return "\n".join(lines)


def write_union_csv(results: list[SetResult], path: Path) -> None:
    hdr = ("set,role,trace_id,workflow,union_exposure,n_in_scope,n_correct,n_all,"
           "n_unanswerable_in_scope")
    lines = [hdr]
    for res in results:
        for u in res.union:
            lines.append(",".join([
                res.set_name, res.role.value, u.trace_id, u.workflow,
                ("" if u.union_exposure is None else f"{u.union_exposure:.6f}"),
                str(u.n_in_scope), str(u.n_correct), str(u.n_all),
                str(u.n_unanswerable_in_scope),
            ]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# full_logging exit-criterion check (§14.1)
# ---------------------------------------------------------------------------


def full_logging_zero_wrong(
    pairs: list[tuple[RawTrace, GroundTruth]],
    questions: list[AuditQuestion],
    role: Role,
) -> tuple[bool, float, int]:
    """(ok, accuracy, n_wrong): does full_logging score 1.000 with ZERO wrong?"""
    from minaudit.evaluator import full_raw_view
    views = {t.trace_id: full_raw_view(t, role) for t, _ in pairs}
    rep = independent_eval.score_independent(questions, "full_logging", role, views, pairs)
    wrong = 0
    for q in questions:
        for t, gt in pairs:
            if q.workflow != "*" and q.workflow != t.workflow:
                continue
            lbl = independent_eval.expected_answer(q, gt, t)
            if not lbl.in_scope:
                continue
            a = independent_eval.rule_auditor(views[t.trace_id], q, role)
            if a.answer != "unknown" and a.answer != lbl.value:
                wrong += 1
    ok = (abs(rep.accuracy - 1.0) < 1e-9 and rep.unknown_rate == 0.0 and wrong == 0)
    return ok, rep.accuracy, wrong


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="§14.3/§14.4 answerability gating run")
    ap.add_argument("--full", action="store_true",
                    help="also run full v2_diagnostic + v1 (slow)")
    ap.add_argument("--subset-size", type=int, default=21)
    ap.add_argument("--beam-width", type=int, default=ao.DEFAULT_BEAM_WIDTH)
    args = ap.parse_args(argv)

    v2_pairs = generators_v2.build_all(SEED)
    v2_q = load_questions_v2()

    # full_logging exit criterion (§14.1) on full v2.
    fl_ok, fl_acc, fl_wrong = full_logging_zero_wrong(v2_pairs, v2_q, ROLE)
    print(f"[§14.1 exit] full_logging v2: accuracy={fl_acc:.4f} wrong={fl_wrong} "
          f"-> {'PASS' if fl_ok else 'FAIL'}")

    results: list[SetResult] = []

    # Stratified subset first (§14.3).
    subset = stratified_v2_subset(v2_pairs, target=args.subset_size)
    print(f"[§14.3] stratified v2_diagnostic subset: {len(subset)} traces, "
          f"workflows={sorted({t.workflow for t, _ in subset})}")
    sub_res = run_set("v2_diagnostic_subset", subset, v2_q, ROLE, beam_width=args.beam_width)
    results.append(sub_res)
    print()
    print(decisive_table(sub_res))
    print()
    print(per_dimension_table(sub_res))
    print()
    print(union_summary(sub_res))
    print()
    print(verdict(sub_res, fl_ok))

    if args.full:
        print("\n[--full] running full v2_diagnostic ...")
        full_v2 = run_set("v2_diagnostic", v2_pairs, v2_q, ROLE, beam_width=args.beam_width)
        results.append(full_v2)
        print()
        print(decisive_table(full_v2))
        print()
        print(per_dimension_table(full_v2))
        print()
        print(union_summary(full_v2))
        print()
        print(verdict(full_v2, fl_ok))

        print("\n[--full] running v1 ...")
        v1_pairs = build_all_v1(SEED)
        v1_q = load_questions()
        v1_res = run_set("v1", v1_pairs, v1_q, ROLE, beam_width=args.beam_width)
        results.append(v1_res)
        print()
        print(decisive_table(v1_res))

    out = REPORTS / "results_answerability_oracle.csv"
    write_csv(results, out)
    union_out = REPORTS / "results_answerability_union.csv"
    write_union_csv(results, union_out)
    print(f"\nWrote {out}")
    print(f"Wrote {union_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
