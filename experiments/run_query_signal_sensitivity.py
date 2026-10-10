#!/usr/bin/env python3
"""Run the public-atom query-mask and exact-spend sensitivity offline.

Private contexts remain in the specified retained checkout and are used only
by source scorers. Public outputs contain aggregate scores and per-unit public
costs/commitments, never views, claim-level scores, or private witnesses.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import importlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first.aep_bridge_reference import (
    canonical_json, canonical_sha256,
)
from audittracebench.scenario_first.aep_frontier import (
    CAP_KEYS, DEFAULT_RANDOM_SEEDS, FRONTIER_PACKET_POLICY,
    QUERY_AGNOSTIC, QUERY_AWARE, SEEDED_RANDOM, _selection,
    equal_source_cluster_macro, frontier_packet, interpolated_budget,
    matched_selector_frontier_point, select_query_agnostic_view,
    summarize_claim_items,
)
from audittracebench.scenario_first.query_signal_control import (
    BLIND, EXACT, QUERY, PublicAtomPool, paired_selections,
)
from audittracebench.scenario_first.selector_baselines import (
    DEFAULT_LEXICAL_CONFIG, LexicalConfig, select_lexical_view,
)
from audittracebench.scenario_first.statistics import (
    stratified_clustered_mean_interval,
    stratified_paired_cluster_difference_interval,
)
from experiments import run_scenario_first_aep_frontier as original

OUTPUT = ROOT / "artifacts/scenario_first/query_signal_sensitivity_v1"
METRICS = (
    "supported_answer_rate", "public_reference_answerable_rate",
    "answered_correct_credit_rate", "response_rate", "overclaim_rate_all",
)
COSTS = (*CAP_KEYS, "canonical_packet_bytes")
CODE_FILES = (
    "experiments/run_query_signal_sensitivity.py",
    "audittracebench/scenario_first/query_signal_control.py",
    "audittracebench/scenario_first/selector_baselines.py",
    "audittracebench/scenario_first/aep_frontier.py",
    "audittracebench/scenario_first/aep_bridge_reference.py",
    "audittracebench/scenario_first/aep_packet_exposure.py",
    "audittracebench/scenario_first/statistics.py",
    "audittracebench/scenario_first/metrics.py",
    "audittracebench/scenario_first/tau_airline.py",
    "audittracebench/scenario_first/privacylens.py",
    "audittracebench/scenario_first/trail.py",
    "experiments/run_scenario_first_aep_frontier.py",
)


def validate_original_reproduction(result):
    """Bind old-comparator continuity to its published aggregate, not recollection."""
    path = ROOT / "artifacts/scenario_first/selector_baseline_v0.1/frontier.json"
    frozen = json.loads(path.read_text())
    checks = 0
    for budget in frozen["curve"]:
        for method in budget["methods"]:
            actual = next(cell for cell in result["original_frontier_cells"] if
                          cell["budget_fraction"] == budget["budget_fraction"]
                          and cell["method"] == method["method"])
            pairs = []
            for metric in ("supported_answer_rate", "public_reference_answerable_rate",
                           "response_rate", "overclaim_rate_all"):
                old = method["performance"][metric]
                new = actual["metrics"][metric]
                pairs.append((old["estimate"], new["estimate"]))
                pairs.extend((value, new["by_source"][source])
                             for source, value in old["by_source"].items())
            pairs.extend((method["exposure"][metric]["estimate"],
                          actual["costs"][metric]["estimate"]) for metric in CAP_KEYS)
            if any(abs(old - new) > 1e-12 for old, new in pairs):
                raise ValueError("original frontier point estimates failed reproduction")
            checks += len(pairs)
    return {"artifact": str(path.relative_to(ROOT)),
            "artifact_sha256": original._sha256_path(path),
            "point_estimates_verified": checks, "pass": True,
            "intervals": "new bootstrap seed; original point estimands unchanged"}


@contextmanager
def retained_contexts(asset_root: Path):
    """Temporarily route only context paths; import code from this worktree."""
    saved = []
    try:
        for source in original.SOURCES:
            module = importlib.import_module(source.module_name)
            saved.append((module, module.CONTEXTS))
            module.CONTEXTS = asset_root / module.CONTEXTS.relative_to(ROOT)
        yield
    finally:
        for module, context_path in saved:
            module.CONTEXTS = context_path


def load_inputs(asset_root: Path):
    with retained_contexts(asset_root):
        frozen = original.validate_frozen_inputs(
            sample_root=asset_root / original.DEFAULT_SAMPLE_ROOT.relative_to(ROOT),
            aep_root=asset_root / original.DEFAULT_AEP_ROOT.relative_to(ROOT),
        )
    # Keep machine-specific private custody paths out of public provenance.
    frozen.input_lock["sample_root"] = str(original.DEFAULT_SAMPLE_ROOT.relative_to(ROOT))
    frozen.input_lock["aep_root"] = str(original.DEFAULT_AEP_ROOT.relative_to(ROOT))
    return frozen


def evaluate(unit, selection) -> dict[str, float]:
    """Strict fully credited support, plus the frozen-reference diagnostic."""
    packet = frontier_packet(unit.full_packet, selection.view)
    unit.scorer_module.assert_public_packet(packet)
    context = copy.deepcopy(unit.scorer_context)
    context.update(packet_id=packet["packet_id"], policy=FRONTIER_PACKET_POLICY,
                   public_policy=FRONTIER_PACKET_POLICY, public_order="none",
                   public_view=copy.deepcopy(selection.view))
    score = unit.scorer_module.score_packet(
        original._audit_row(unit.scorer_module, packet), context
    )
    if hasattr(score, "valid") and not score.valid:
        raise ValueError("source scorer rejected a sensitivity packet")
    items = original._score_items(score)
    expected = {row["claim_id"] for row in original._claim_contract(unit.full_packet)}
    if {row["claim_id"] for row in items} != expected or len(items) != len(expected):
        raise ValueError("source scorer returned a different claim set")
    metrics = summarize_claim_items(items, utility_alpha=original.UTILITY_ALPHA)
    result = {key: float(metrics[key]) for key in original.PRIVATE_METRICS}
    result["answered_correct_credit_rate"] = sum(
        float(row["accuracy_credit"]) for row in items if row["answered"]
    ) / len(items)
    return result


def convert(unit, selection, method, seed, budget):
    return _selection(
        method=method, seed=seed, full_packet=unit.full_packet,
        view=selection.view, disclosure=selection.disclosure,
        target_budget=budget, cost_match_budget=budget,
        selected_item_count=len(selection.selected_atom_labels),
        candidates_considered=selection.candidates_considered,
    )


def interval(rows, metric, config, *, target=None, reference=None):
    kwargs = dict(source_key="source", cluster_key="cluster_id", value_key=metric,
                  n_resamples=config["n_resamples"], confidence=config["confidence"],
                  seed=config["seed"])
    if target is None:
        result = stratified_clustered_mean_interval(rows, **kwargs).to_dict()
        result["by_source"] = equal_source_cluster_macro(rows, value_key=metric)["by_source"]
    else:
        result = stratified_paired_cluster_difference_interval(
            rows, method_key="method", target_method=target,
            reference_method=reference, **kwargs,
        ).to_dict()
    return result


def summarize(rows, config):
    cells = []
    for (fraction, lex, arm) in sorted({
        (row["budget_fraction"], row["config"], row["method"]) for row in rows
    }):
        subset = [row for row in rows if (
            row["budget_fraction"], row["config"], row["method"]
        ) == (fraction, lex, arm)]
        seeds = sorted({row["seed"] for row in subset}, key=str)
        cells.append({
            "budget_fraction": fraction, "config": lex, "method": arm,
            "metrics": {metric: interval(subset, metric, config["uncertainty"])
                        for metric in METRICS},
            "costs": {key: equal_source_cluster_macro(subset, value_key=key)
                      for key in COSTS},
            "aggregate_by_seed": [{
                "seed": seed,
                **{key: equal_source_cluster_macro(
                    [row for row in subset if row["seed"] == seed], value_key=key
                )["estimate"] for key in (*METRICS, *COSTS)},
            } for seed in seeds],
        })
    return cells


def contrasts(rows, config, pairs):
    out = []
    for fraction, lex in sorted({(row["budget_fraction"], row["config"]) for row in rows}):
        subset = [row for row in rows if (
            row["budget_fraction"], row["config"]
        ) == (fraction, lex)]
        for target, reference in pairs:
            paired = [row for row in subset if row["method"] in (target, reference)]
            if {row["method"] for row in paired} != {target, reference}:
                continue
            out.append({
                "budget_fraction": fraction, "config": lex,
                "target": target, "reference": reference,
                "metrics": {metric: interval(
                    paired, metric, config["uncertainty"], target=target, reference=reference,
                ) for metric in (*METRICS, *COSTS)},
            })
    return out


def build(frozen, config, progress=print):
    rows, old_rows, public_rows, diagnostics = [], [], [], []
    n_frozen_matches = 0
    lexical_configs = [LexicalConfig(**item) for item in config["lexical_configs"]]
    for index, unit in enumerate(frozen.units):
        pool = PublicAtomPool.from_packet(unit.full_packet)
        unit_key = f"{unit.source}/{unit.unit_id}"
        # All selection calls receive only public state. Score cache is private
        # in-memory; it is never consulted by any selector or serialized.
        score_cache = {}

        def append(selection, fraction, lex, collection):
            view_hash = canonical_sha256(selection.view)
            if view_hash not in score_cache:
                score_cache[view_hash] = evaluate(unit, selection)
            row = original._cluster_row(unit, fraction, selection, score_cache[view_hash])
            row["config"] = lex
            collection.append(row)
            public_rows.append({
                "source": unit.source, "unit_id": unit.unit_id,
                "cluster_id": unit.cluster_id, "budget_fraction": fraction,
                "config": lex, "method": selection.method, "seed": selection.seed,
                "budget_contract": "original_realized_cap" if collection is old_rows
                else "query_independent_metadata_cap",
                "target_budget": selection.target_budget,
                "cost_match_budget": selection.cost_match_budget,
                "selected_view_sha256": view_hash,
                **{key: row[key] for key in COSTS},
            })

        for fraction in config["budget_fractions"]:
            budget = interpolated_budget(pool.view, unit.metadata_packet["public_view"], fraction)
            baseline = matched_selector_frontier_point(
                unit.full_packet, unit.metadata_packet, budget_fraction=fraction,
                unit_key=unit_key, random_seeds=DEFAULT_RANDOM_SEEDS,
            )
            query_reference = baseline[0]
            if fraction == 1.0:
                if canonical_json(query_reference.view) != canonical_json(unit.frozen_aep_view):
                    raise ValueError("QueryAwareAEP differs from its frozen view")
                n_frozen_matches += 1
            for selection in baseline:
                append(selection, fraction, "original", old_rows)
            original_lex = select_lexical_view(
                unit.full_packet, query_reference.cost_match_budget,
                config=DEFAULT_LEXICAL_CONFIG,
            )
            original_lex = convert(
                unit, original_lex, "LexicalRetrieval", None,
                query_reference.cost_match_budget,
            )
            append(original_lex, fraction, "original", old_rows)
            roster = convert(unit, select_query_agnostic_view(pool.view, budget),
                             QUERY_AGNOSTIC, None, budget)
            for lex in lexical_configs:
                relevance = pool.relevance(lex)
                append(query_reference, fraction, lex.label(), rows)
                append(roster, fraction, lex.label(), rows)
                for seed in config["seeds"]:
                    selected, diag = paired_selections(
                        pool, budget, seed=seed, unit_key=unit_key,
                        config=lex, relevance=relevance,
                    )
                    converted = {arm: convert(unit, value, arm, seed, budget)
                                 for arm, value in selected.items()}
                    if converted[BLIND].whole_packet_accounting != converted[EXACT].whole_packet_accounting:
                        # Component costs are invariant too; full accounting has no view hash.
                        raise ValueError("exact-cost pair has unequal whole-packet accounting")
                    for selection in converted.values():
                        append(selection, fraction, lex.label(), rows)
                    diagnostics.append({
                        "source": unit.source, "unit_id": unit.unit_id,
                        "cluster_id": unit.cluster_id, "budget_fraction": fraction,
                        "config": lex.label(), "seed": seed,
                        **pool.diagnostics(), **diag,
                    })
        progress(f"selected and scored {index + 1}/30 ({unit.source})", flush=True)
    if n_frozen_matches != 30:
        raise ValueError("frozen QueryAwareAEP reproduction incomplete")
    aggregate_diagnostics = []
    diag_keys = [key for key, value in diagnostics[0].items() if isinstance(value, int)]
    diag_keys = [key for key in diag_keys if key != "seed"]
    for fraction in config["budget_fractions"]:
        for lex in lexical_configs:
            subset = [row for row in diagnostics if row["budget_fraction"] == fraction
                      and row["config"] == lex.label()]
            aggregate_diagnostics.append({
                "budget_fraction": fraction, "config": lex.label(),
                **{key: equal_source_cluster_macro(subset, value_key=key) for key in diag_keys},
                "changed_pair_count": sum(row["exact_pair_replaced_atoms"] > 0 for row in subset),
                "pair_count": len(subset),
            })
    progress("aggregating paired cluster intervals", flush=True)
    current_contrasts = contrasts(rows, config, [
        (EXACT, BLIND), (QUERY, BLIND), (EXACT, QUERY_AWARE),
        (QUERY, QUERY_AWARE), (EXACT, QUERY_AGNOSTIC), (QUERY, QUERY_AGNOSTIC),
    ])
    # Exact comparison to frozen original controls uses the same units/weights,
    # with the budget distinction explicit. Seed counts are averaged per cluster.
    for row in old_rows:
        if row["method"] in (QUERY_AGNOSTIC, SEEDED_RANDOM, "LexicalRetrieval"):
            for lex in lexical_configs:
                rows.append({**row, "config": lex.label(), "method": "Original" + row["method"]})
    original_contrasts = contrasts(rows, config, [
        (target, "Original" + reference) for target in (EXACT, QUERY)
        for reference in (QUERY_AGNOSTIC, SEEDED_RANDOM, "LexicalRetrieval")
    ])
    current_rows = [row for row in rows if not row["method"].startswith("Original")]
    result = {
        "schema_version": config["schema_version"], "status": "complete",
        "config_sha256": canonical_sha256(config), "config": config,
        "input_lock": frozen.input_lock,
        "code_sha256": {path: original._sha256_path(ROOT / path) for path in CODE_FILES},
        "frozen_query_aware_view_matches": n_frozen_matches,
        "cells": summarize(current_rows, config), "contrasts": current_contrasts,
        "original_frontier_cells": summarize(old_rows, config),
        "contrasts_to_original_frontier": original_contrasts,
        "exchange_diagnostics": aggregate_diagnostics,
        "scoring_boundary": {
            "private_contexts_used_for_selection": False,
            "private_context_values_serialized": False,
            "source_auditor_called_llm": False,
            "supported_answer_rate_requires_correctness": True,
            "answered_correct_credit_reported_separately": True,
        },
    }
    public = {"schema_version": config["schema_version"],
              "config_sha256": canonical_sha256(config),
              "selections": public_rows, "exchange_diagnostics": diagnostics}
    result["public_accounting_sha256"] = canonical_sha256(public)
    return result, public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True,
                        help="read-only retained checkout containing exact frozen inputs")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true", help="recompute without writing")
    args = parser.parse_args()
    config = json.loads((args.output_dir / "config.json").read_text())
    if not args.check and any((args.output_dir / name).exists()
                              for name in ("results.json", "public_accounting.json.gz")):
        parser.error("results already exist; use --check or a new versioned output directory")
    frozen = load_inputs(args.asset_root.resolve())
    result, public = build(frozen, config)
    result["original_frontier_reproduction"] = validate_original_reproduction(result)
    for name, value in (("results.json", result), ("public_accounting.json.gz", public)):
        data = original.json_text(value).encode("utf-8")
        if name.endswith(".gz"):
            data = gzip.compress(data, mtime=0)
        target = args.output_dir / name
        if args.check:
            if target.read_bytes() != data:
                raise ValueError(f"reproduction differs: {name}")
        else:
            target.write_bytes(data)
    print("verified deterministic reproduction" if args.check else "completed sensitivity")


if __name__ == "__main__":
    main()
