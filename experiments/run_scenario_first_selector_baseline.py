#!/usr/bin/env python3
"""Offline claim-conditioned lexical-selector frontier over the frozen n30 sample.

No external model is called. The lexical-retrieval selector reads each packet
only through the public firewall (``public_selection_projection``), ranks public
evidence at the same ``evidence_atoms`` granularity as the ``QueryAgnostic`` and
``SeededRandom`` controls, and fills the same per-unit realized QueryAware cost
cap with the shared greedy budget walker. Every baseline (``QueryAwareAEP``,
``QueryAgnosticRosterFirst``, ``SeededRandom``) is produced by the existing
``matched_selector_frontier_point`` and scored on the private rule oracle via the
existing ``_score_selection``; only aggregate private metrics and public
commitments are written.

Two modes:

``frontier`` (default)
    Lexical vs QueryAgnostic vs QueryAware vs SeededRandom across the budget grid.
    The paired ``Lexical - SeededRandom`` contrast isolates claim conditioning at
    a fixed per-atom mechanism; ``Lexical - QueryAgnostic`` is the roadmap-named
    contrast but is confounded by mechanism (see report).

``--transfer``
    Leave-one-source-out: design the lexical config on ``--design-source`` and
    evaluate the frozen config on the held-out sources.
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first.aep_bridge_reference import canonical_json
from audittracebench.scenario_first.aep_frontier import (
    CAP_KEYS,
    DEFAULT_BUDGET_FRACTIONS,
    DEFAULT_RANDOM_SEEDS,
    QUERY_AGNOSTIC,
    QUERY_AWARE,
    SEEDED_RANDOM,
    FrontierContractError,
    FrontierSelection,
    _selection,
    budget_label,
    equal_source_cluster_macro,
    matched_selector_frontier_point,
)
from audittracebench.scenario_first.selector_baselines import (
    BM25,
    DEFAULT_LEXICAL_VARIANT,
    LEXICAL_RETRIEVAL,
    LEXICAL_VARIANTS,
    NGRAM_COSINE,
    LexicalConfig,
    select_lexical_view,
)
from audittracebench.scenario_first.statistics import (
    stratified_clustered_mean_interval,
    stratified_paired_cluster_difference_interval,
)
from experiments.run_scenario_first_aep_frontier import (
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    EXPECTED_SOURCE_COUNTS,
    PERFORMANCE_METRICS,
    FrozenInputs,
    FrozenUnit,
    FrozenInputError,
    _claim_contract,
    _score_selection,
    _sha256_path,
    _repo_path,
    json_text,
    validate_frozen_inputs,
)


SCHEMA_VERSION = "scenario_first_selector_baseline_v0.1"
RUN_DATE = "2026-07-20"
DEFAULT_OUTPUT_DIR = ROOT / "artifacts/scenario_first/selector_baseline_v0.1"

# Curve method order: the reference compiler, the lexical baseline, then the two
# claim-blind controls it is measured against.
CURVE_METHODS = (QUERY_AWARE, LEXICAL_RETRIEVAL, QUERY_AGNOSTIC, SEEDED_RANDOM)
PRIMARY_METRIC = "supported_answer_rate"

# References for paired differences and fraction-recovered. SeededRandom shares
# the lexical per-atom greedy mechanism, so it is the clean conditioning anchor;
# QueryAgnostic is the roadmap-named (mechanism-confounded) structural control.
DIFF_REFERENCES = (QUERY_AGNOSTIC, SEEDED_RANDOM)

DEFAULT_TRANSFER_BUDGETS = (1.0, 0.5)
DEFAULT_TRANSFER_GRID = (
    LexicalConfig(NGRAM_COSINE, 3, 1),
    LexicalConfig(NGRAM_COSINE, 3, 3),
    LexicalConfig(NGRAM_COSINE, 4, 1),
    LexicalConfig(NGRAM_COSINE, 5, 1),
    LexicalConfig(BM25, 3, 1),
    LexicalConfig(BM25, 3, 3),
)

KNOWN_RESULT_FILES = (
    "frontier.json",
    "public_accounting.json",
    "report.md",
    "transfer.json",
    "transfer_report.md",
)


# --------------------------------------------------------------------------- #
# selection helpers                                                           #
# --------------------------------------------------------------------------- #
def _lexical_selection(
    unit: FrozenUnit, query: FrontierSelection, config: LexicalConfig
) -> FrontierSelection:
    """Build a cost-matched lexical FrontierSelection under QueryAware's realized cap."""
    if query.method != QUERY_AWARE:
        raise FrontierContractError("lexical cost match requires the QueryAware reference")
    cap = {key: int(query.cost_match_budget[key]) for key in CAP_KEYS}
    control = select_lexical_view(unit.full_packet, cap, config=config)
    selection = _selection(
        method=LEXICAL_RETRIEVAL,
        seed=None,
        full_packet=unit.full_packet,
        view=control.view,
        disclosure=control.disclosure,
        target_budget=query.target_budget,
        cost_match_budget=cap,
        selected_item_count=len(control.selected_atom_labels),
        candidates_considered=control.candidates_considered,
    )
    query_bytes = query.whole_packet_accounting["total_transmitted_packet"][
        "canonical_packet_bytes"
    ]
    lexical_bytes = selection.whole_packet_accounting["total_transmitted_packet"][
        "canonical_packet_bytes"
    ]
    if lexical_bytes > query_bytes:
        raise FrontierContractError(
            f"lexical selector exceeded QueryAware whole-packet bytes for "
            f"{unit.source}/{unit.unit_id}"
        )
    return selection


def _row(
    unit: FrozenUnit,
    fraction: float,
    selection: FrontierSelection,
    private_metrics: Mapping[str, float],
) -> dict[str, Any]:
    n_claims = len(_claim_contract(unit.full_packet))
    return {
        "source": unit.source,
        "unit_id": unit.unit_id,
        "cluster_id": unit.cluster_id,
        "budget_fraction": fraction,
        "budget_label": budget_label(fraction),
        "method": selection.method,
        "seed": selection.seed,
        "public_reference_answerable_rate": len(
            selection.reference_answerable_claim_ids
        )
        / n_claims,
        **{key: float(private_metrics[key]) for key in private_metrics},
        "canonical_view_bytes": selection.disclosure["canonical_view_bytes"],
        "disclosed_evidence_leaf_count": selection.disclosure[
            "disclosed_evidence_leaf_count"
        ],
    }


def _matched_baselines(
    unit: FrozenUnit, fraction: float, random_seeds: Sequence[int]
) -> tuple[FrontierSelection, FrontierSelection, tuple[FrontierSelection, ...]]:
    selections = matched_selector_frontier_point(
        unit.full_packet,
        unit.metadata_packet,
        budget_fraction=fraction,
        unit_key=f"{unit.source}/{unit.unit_id}",
        random_seeds=random_seeds,
    )
    query, agnostic = selections[0], selections[1]
    randoms = selections[2:]
    if query.method != QUERY_AWARE or agnostic.method != QUERY_AGNOSTIC:
        raise FrontierContractError("matched selector order changed")
    return query, agnostic, randoms


# --------------------------------------------------------------------------- #
# aggregation                                                                 #
# --------------------------------------------------------------------------- #
def _mean_interval(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    macro = equal_source_cluster_macro(rows, value_key=metric)
    interval = stratified_clustered_mean_interval(
        rows,
        source_key="source",
        cluster_key="cluster_id",
        value_key=metric,
        n_resamples=BOOTSTRAP_RESAMPLES,
        confidence=BOOTSTRAP_CONFIDENCE,
        seed=BOOTSTRAP_SEED,
    ).to_dict()
    if abs(float(interval["estimate"]) - float(macro["estimate"])) > 1e-12:
        raise FrontierContractError(f"cluster aggregate drift for {metric}")
    interval["by_source"] = macro["by_source"]
    return interval


def _paired_interval(
    rows: list[dict[str, Any]], metric: str, target: str, reference: str
) -> dict[str, Any]:
    comparison = [row for row in rows if row["method"] in {target, reference}]
    return stratified_paired_cluster_difference_interval(
        comparison,
        source_key="source",
        cluster_key="cluster_id",
        method_key="method",
        value_key=metric,
        target_method=target,
        reference_method=reference,
        n_resamples=BOOTSTRAP_RESAMPLES,
        confidence=BOOTSTRAP_CONFIDENCE,
        seed=BOOTSTRAP_SEED,
    ).to_dict()


def _macro_by_method(
    rows: list[dict[str, Any]], metric: str
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for method in {row["method"] for row in rows}:
        method_rows = [row for row in rows if row["method"] == method]
        out[method] = equal_source_cluster_macro(method_rows, value_key=metric)
    return out


def _fraction_recovered(
    rows: list[dict[str, Any]], metric: str
) -> dict[str, Any]:
    """(Lexical - reference) / (QueryAware - reference) for each reference control."""
    macro = _macro_by_method(rows, metric)
    query = float(macro[QUERY_AWARE]["estimate"])
    lexical = float(macro[LEXICAL_RETRIEVAL]["estimate"])
    out: dict[str, Any] = {
        "metric": metric,
        "query_aware": query,
        "lexical": lexical,
    }
    for reference in DIFF_REFERENCES:
        ref_value = float(macro[reference]["estimate"])
        denom = query - ref_value
        numer = lexical - ref_value
        out[reference] = {
            "reference_value": ref_value,
            "query_aware_advantage": denom,
            "lexical_advantage": numer,
            "lexical_minus_reference_interval": _paired_interval(
                rows, metric, LEXICAL_RETRIEVAL, reference
            ),
            "fraction_recovered": (numer / denom) if abs(denom) > 1e-12 else None,
        }
    return out


def _per_source_supported(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    macro = _macro_by_method(rows, PRIMARY_METRIC)
    return {method: dict(macro[method]["by_source"]) for method in sorted(macro)}


# --------------------------------------------------------------------------- #
# frontier build                                                              #
# --------------------------------------------------------------------------- #
def _build_frontier(
    frozen: FrozenInputs,
    *,
    primary_config: LexicalConfig,
    fractions: Sequence[float],
    random_seeds: Sequence[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    fractions = tuple(float(value) for value in fractions)
    configs = _configs_to_run(primary_config)

    baseline_rows: list[dict[str, Any]] = []
    lex_rows_by_config: dict[str, list[dict[str, Any]]] = {
        config.label(): [] for config in configs
    }
    public_rows: list[dict[str, Any]] = []
    frozen_aep_matches = 0

    for unit in frozen.units:
        for fraction in fractions:
            query, agnostic, randoms = _matched_baselines(unit, fraction, random_seeds)
            if fraction == 1.0:
                if canonical_json(query.view) != canonical_json(unit.frozen_aep_view):
                    raise FrozenInputError(
                        f"full-cap QueryAware view no longer reproduces frozen AEP: "
                        f"{unit.source}/{unit.unit_id}"
                    )
                frozen_aep_matches += 1
            for selection in (query, agnostic, *randoms):
                metrics = _score_selection(unit, selection)
                baseline_rows.append(_row(unit, fraction, selection, metrics))
                public_rows.append(_public_row(unit, fraction, selection))
            for config in configs:
                lex = _lexical_selection(unit, query, config)
                metrics = _score_selection(unit, lex)
                lex_rows_by_config[config.label()].append(
                    _row(unit, fraction, lex, metrics)
                )
                public_rows.append(_public_row(unit, fraction, lex, config))

    if 1.0 in fractions and frozen_aep_matches != len(frozen.units):
        raise FrozenInputError("full-cap QueryAware reproduction did not match all units")

    primary_rows = baseline_rows + lex_rows_by_config[primary_config.label()]
    curve = _curve(primary_rows, fractions)
    paired = _paired_differences(primary_rows, fractions)
    fraction_recovered = _fraction_recovered_curve(primary_rows, fractions)
    variant_sensitivity = _variant_sensitivity(
        baseline_rows, lex_rows_by_config, configs, fractions
    )

    frontier = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "run_date": RUN_DATE,
        "mode": "frontier",
        "input_lock": copy.deepcopy(frozen.input_lock),
        "design": {
            "budget_fractions": list(fractions),
            "random_seeds": list(random_seeds),
            "primary_lexical_config": primary_config.public_record(),
            "lexical_configs_evaluated": [config.public_record() for config in configs],
            "selector_reads_packet_via": "public_selection_projection (firewall-only)",
            "selector_granularity": "evidence_atoms (one top-level node field or one edge)",
            "cost_match": (
                "each selector is capped by QueryAwareAEP's realized per-unit "
                "canonical view bytes and disclosed evidence leaves at that budget"
            ),
            "conditioning_isolation": (
                "Lexical minus SeededRandom shares the per-atom greedy mechanism and "
                "isolates claim conditioning; Lexical minus QueryAgnosticRosterFirst is "
                "the roadmap-named contrast but is confounded by the roster-completion "
                "mechanism the structural control uses"
            ),
            "external_model_called_by_this_script": False,
        },
        "aggregation": {
            "estimand": (
                "average repeats within cluster, whole clusters within source, then "
                "equal weight across sources"
            ),
            "clusters_by_source": EXPECTED_SOURCE_COUNTS,
            "bootstrap": {
                "method": "percentile bootstrap of whole clusters within source",
                "seed": BOOTSTRAP_SEED,
                "n_resamples": BOOTSTRAP_RESAMPLES,
                "confidence": BOOTSTRAP_CONFIDENCE,
            },
        },
        "evaluation_boundary": {
            "label": "NON-DEPLOYABLE SCORER-PRIVATE DETERMINISTIC RULE-ORACLE EVALUATION",
            "deployable_method": False,
            "used_for_selection": False,
            "selectors_received_private_context": False,
            "selectors_received_expected_verdicts": False,
            "private_values_serialized": False,
        },
        "frozen_aep_reproduction": {
            "expected_matches": len(frozen.units),
            "exact_selected_view_matches": frozen_aep_matches,
            "pass": frozen_aep_matches == len(frozen.units),
        },
        "curve": curve,
        "paired_differences": paired,
        "fraction_recovered": fraction_recovered,
        "variant_sensitivity": variant_sensitivity,
        "per_source_supported_full_cap": _per_source_supported(
            [row for row in primary_rows if row["budget_fraction"] == 1.0]
        ),
    }
    public_accounting = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "run_date": RUN_DATE,
        "privacy_boundary": {
            "public_derived_only": True,
            "contains_scorer_private_values": False,
            "selected_views_represented_by_sha256": True,
        },
        "rows": public_rows,
    }
    return frontier, public_accounting


def _configs_to_run(primary_config: LexicalConfig) -> tuple[LexicalConfig, ...]:
    ordered: list[LexicalConfig] = [primary_config]
    seen = {primary_config.label()}
    for variant in LEXICAL_VARIANTS:
        candidate = LexicalConfig(variant=variant)
        if candidate.label() not in seen:
            ordered.append(candidate)
            seen.add(candidate.label())
    return tuple(ordered)


def _public_row(
    unit: FrozenUnit,
    fraction: float,
    selection: FrontierSelection,
    config: LexicalConfig | None = None,
) -> dict[str, Any]:
    record = selection.public_record()
    record.update(
        {
            "source": unit.source,
            "unit_id": unit.unit_id,
            "cluster_id": unit.cluster_id,
            "source_packet_id": unit.full_packet["packet_id"],
            "budget_fraction": fraction,
            "budget_label": budget_label(fraction),
            "claim_count": len(_claim_contract(unit.full_packet)),
        }
    )
    if config is not None:
        record["lexical_config"] = config.public_record()
    return record


def _curve(
    rows: list[dict[str, Any]], fractions: Sequence[float]
) -> list[dict[str, Any]]:
    curve: list[dict[str, Any]] = []
    for fraction in fractions:
        budget_rows = [row for row in rows if row["budget_fraction"] == fraction]
        methods = []
        for method in CURVE_METHODS:
            method_rows = [row for row in budget_rows if row["method"] == method]
            if not method_rows:
                raise FrontierContractError(f"missing rows for method {method}")
            methods.append(
                {
                    "method": method,
                    "selection_rows": len(method_rows),
                    "performance": {
                        metric: _mean_interval(method_rows, metric)
                        for metric in PERFORMANCE_METRICS
                    },
                    "exposure": {
                        "canonical_view_bytes": equal_source_cluster_macro(
                            method_rows, value_key="canonical_view_bytes"
                        ),
                        "disclosed_evidence_leaf_count": equal_source_cluster_macro(
                            method_rows, value_key="disclosed_evidence_leaf_count"
                        ),
                    },
                }
            )
        curve.append(
            {
                "budget_fraction": fraction,
                "budget_label": budget_label(fraction),
                "methods": methods,
            }
        )
    return curve


def _paired_differences(
    rows: list[dict[str, Any]], fractions: Sequence[float]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for fraction in fractions:
        budget_rows = [row for row in rows if row["budget_fraction"] == fraction]
        for target in (QUERY_AWARE, LEXICAL_RETRIEVAL):
            for reference in DIFF_REFERENCES:
                output.append(
                    {
                        "budget_fraction": fraction,
                        "budget_label": budget_label(fraction),
                        "target_method": target,
                        "reference_method": reference,
                        "direction": f"{target} minus {reference}",
                        "metrics": {
                            metric: _paired_interval(
                                budget_rows, metric, target, reference
                            )
                            for metric in PERFORMANCE_METRICS
                        },
                    }
                )
    return output


def _fraction_recovered_curve(
    rows: list[dict[str, Any]], fractions: Sequence[float]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for fraction in fractions:
        budget_rows = [row for row in rows if row["budget_fraction"] == fraction]
        output.append(
            {
                "budget_fraction": fraction,
                "budget_label": budget_label(fraction),
                "metrics": {
                    metric: _fraction_recovered(budget_rows, metric)
                    for metric in (PRIMARY_METRIC, "selective_utility", "public_reference_answerable_rate")
                },
            }
        )
    return output


def _variant_sensitivity(
    baseline_rows: list[dict[str, Any]],
    lex_rows_by_config: dict[str, list[dict[str, Any]]],
    configs: Sequence[LexicalConfig],
    fractions: Sequence[float],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for config in configs:
        lex_rows = lex_rows_by_config[config.label()]
        per_budget = []
        for fraction in fractions:
            combined = [
                row
                for row in baseline_rows + lex_rows
                if row["budget_fraction"] == fraction
            ]
            recovered = _fraction_recovered(combined, PRIMARY_METRIC)
            per_budget.append(
                {
                    "budget_fraction": fraction,
                    "budget_label": budget_label(fraction),
                    "lexical_supported": recovered["lexical"],
                    "query_aware_supported": recovered["query_aware"],
                    "fraction_recovered_vs_seeded_random": recovered[SEEDED_RANDOM][
                        "fraction_recovered"
                    ],
                    "fraction_recovered_vs_query_agnostic": recovered[QUERY_AGNOSTIC][
                        "fraction_recovered"
                    ],
                }
            )
        output.append(
            {"config": config.public_record(), "by_budget": per_budget}
        )
    return output


# --------------------------------------------------------------------------- #
# transfer build (leave-one-source-out)                                       #
# --------------------------------------------------------------------------- #
def _build_transfer(
    frozen: FrozenInputs,
    *,
    design_source: str,
    grid: Sequence[LexicalConfig],
    budgets: Sequence[float],
    random_seeds: Sequence[int],
) -> dict[str, Any]:
    sources = sorted({unit.source for unit in frozen.units})
    if design_source not in sources:
        raise FrozenInputError(
            f"design source {design_source!r} not in frozen sources {sources}"
        )
    held_out = [source for source in sources if source != design_source]
    budgets = tuple(float(value) for value in budgets)

    # Baselines once per (unit, budget); lexical per (config, unit, budget).
    baseline_rows: list[dict[str, Any]] = []
    caps: dict[tuple[str, float], FrontierSelection] = {}
    for unit in frozen.units:
        for fraction in budgets:
            query, agnostic, randoms = _matched_baselines(unit, fraction, random_seeds)
            caps[(unit.unit_id, fraction)] = query
            for selection in (query, agnostic, *randoms):
                baseline_rows.append(
                    _row(unit, fraction, selection, _score_selection(unit, selection))
                )

    lex_rows: dict[str, list[dict[str, Any]]] = {config.label(): [] for config in grid}
    for config in grid:
        for unit in frozen.units:
            for fraction in budgets:
                query = caps[(unit.unit_id, fraction)]
                lex = _lexical_selection(unit, query, config)
                lex_rows[config.label()].append(
                    _row(unit, fraction, lex, _score_selection(unit, lex))
                )

    per_budget: list[dict[str, Any]] = []
    for fraction in budgets:
        per_budget.append(
            _transfer_budget(
                fraction,
                design_source,
                held_out,
                grid,
                baseline_rows,
                lex_rows,
            )
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "run_date": RUN_DATE,
        "mode": "transfer",
        "input_lock": copy.deepcopy(frozen.input_lock),
        "design": {
            "design_source": design_source,
            "held_out_sources": held_out,
            "metric": PRIMARY_METRIC,
            "design_objective": (
                "maximize lexical supported_answer_rate macro on the design source, "
                "then freeze the config and evaluate the held-out sources"
            ),
            "grid": [config.public_record() for config in grid],
            "budgets": list(budgets),
            "external_model_called_by_this_script": False,
        },
        "by_budget": per_budget,
    }


def _source_macro(rows: list[dict[str, Any]], source: str, metric: str) -> float:
    scoped = [row for row in rows if row["source"] == source]
    if not scoped:
        raise FrontierContractError(f"no rows for source {source}")
    return float(equal_source_cluster_macro(scoped, value_key=metric)["estimate"])


def _pooled_macro(
    rows: list[dict[str, Any]], sources: Sequence[str], metric: str
) -> float:
    scoped = [row for row in rows if row["source"] in set(sources)]
    return float(equal_source_cluster_macro(scoped, value_key=metric)["estimate"])


def _transfer_budget(
    fraction: float,
    design_source: str,
    held_out: Sequence[str],
    grid: Sequence[LexicalConfig],
    baseline_rows: list[dict[str, Any]],
    lex_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    base = [row for row in baseline_rows if row["budget_fraction"] == fraction]
    query_rows = [row for row in base if row["method"] == QUERY_AWARE]
    query_by_source = {
        source: _source_macro(query_rows, source, PRIMARY_METRIC)
        for source in {row["source"] for row in query_rows}
    }

    # Design: pick the config maximizing lexical supported on the design source.
    design_scores = []
    for config in grid:
        rows = [
            row
            for row in lex_rows[config.label()]
            if row["budget_fraction"] == fraction
        ]
        design_scores.append(
            (_source_macro(rows, design_source, PRIMARY_METRIC), config)
        )
    best_value, best_config = max(
        design_scores, key=lambda pair: (pair[0], -grid.index(pair[1]))
    )

    def _advantage_table(config: LexicalConfig, source: str) -> dict[str, Any]:
        lex = [
            row
            for row in lex_rows[config.label()]
            if row["budget_fraction"] == fraction
        ]
        lex_value = _source_macro(lex, source, PRIMARY_METRIC)
        agnostic_value = _source_macro(
            [row for row in base if row["method"] == QUERY_AGNOSTIC], source, PRIMARY_METRIC
        )
        random_value = _source_macro(
            [row for row in base if row["method"] == SEEDED_RANDOM], source, PRIMARY_METRIC
        )
        query_value = query_by_source[source]
        return {
            "source": source,
            "lexical": lex_value,
            "query_aware": query_value,
            "query_agnostic": agnostic_value,
            "seeded_random": random_value,
            "lexical_minus_query_agnostic": lex_value - agnostic_value,
            "lexical_minus_seeded_random": lex_value - random_value,
            "fraction_recovered_vs_query_agnostic": (
                (lex_value - agnostic_value) / (query_value - agnostic_value)
                if abs(query_value - agnostic_value) > 1e-12
                else None
            ),
            "fraction_recovered_vs_seeded_random": (
                (lex_value - random_value) / (query_value - random_value)
                if abs(query_value - random_value) > 1e-12
                else None
            ),
        }

    held_out_transfer = [_advantage_table(best_config, source) for source in held_out]

    # Oracle: the locally-best config per held-out source, to bound the transfer gap.
    oracle_gap = []
    for source in held_out:
        local_best_value = max(
            _source_macro(
                [
                    row
                    for row in lex_rows[config.label()]
                    if row["budget_fraction"] == fraction
                ],
                source,
                PRIMARY_METRIC,
            )
            for config in grid
        )
        transferred_value = next(
            row["lexical"] for row in held_out_transfer if row["source"] == source
        )
        oracle_gap.append(
            {
                "source": source,
                "transferred_config_lexical": transferred_value,
                "source_local_best_lexical": local_best_value,
                "transfer_gap": local_best_value - transferred_value,
            }
        )

    pooled_lex = _pooled_macro(
        [
            row
            for row in lex_rows[best_config.label()]
            if row["budget_fraction"] == fraction
        ],
        held_out,
        PRIMARY_METRIC,
    )
    pooled_agnostic = _pooled_macro(
        [row for row in base if row["method"] == QUERY_AGNOSTIC], held_out, PRIMARY_METRIC
    )
    pooled_random = _pooled_macro(
        [row for row in base if row["method"] == SEEDED_RANDOM], held_out, PRIMARY_METRIC
    )
    pooled_query = _pooled_macro(
        [row for row in base if row["method"] == QUERY_AWARE], held_out, PRIMARY_METRIC
    )

    return {
        "budget_fraction": fraction,
        "budget_label": budget_label(fraction),
        "design_source_score": {
            "config": best_config.public_record(),
            "lexical_supported": best_value,
            "design_advantage_vs_query_agnostic": best_value
            - _source_macro(
                [row for row in base if row["method"] == QUERY_AGNOSTIC],
                design_source,
                PRIMARY_METRIC,
            ),
            "design_advantage_vs_seeded_random": best_value
            - _source_macro(
                [row for row in base if row["method"] == SEEDED_RANDOM],
                design_source,
                PRIMARY_METRIC,
            ),
            "all_configs_on_design_source": [
                {"config": config.public_record(), "lexical_supported": value}
                for value, config in design_scores
            ],
        },
        "held_out": held_out_transfer,
        "held_out_pooled": {
            "lexical": pooled_lex,
            "query_aware": pooled_query,
            "query_agnostic": pooled_agnostic,
            "seeded_random": pooled_random,
            "fraction_recovered_vs_query_agnostic": (
                (pooled_lex - pooled_agnostic) / (pooled_query - pooled_agnostic)
                if abs(pooled_query - pooled_agnostic) > 1e-12
                else None
            ),
            "fraction_recovered_vs_seeded_random": (
                (pooled_lex - pooled_random) / (pooled_query - pooled_random)
                if abs(pooled_query - pooled_random) > 1e-12
                else None
            ),
        },
        "transfer_gap": oracle_gap,
    }


# --------------------------------------------------------------------------- #
# reports                                                                     #
# --------------------------------------------------------------------------- #
def _fmt(value: float) -> str:
    return f"{float(value):.3f}"


def _fmt_interval(value: Mapping[str, Any]) -> str:
    return (
        f"{float(value['estimate']):.3f} "
        f"[{float(value['lower']):.3f}, {float(value['upper']):.3f}]"
    )


def _fmt_fraction(value: Any) -> str:
    return "n/a" if value is None else f"{float(value) * 100:.1f}%"


def frontier_report(frontier: Mapping[str, Any]) -> str:
    primary = frontier["design"]["primary_lexical_config"]["label"]
    lines = [
        "# Scenario-First Claim-Conditioned Lexical Selector Frontier",
        "",
        f"Date: {RUN_DATE}",
        "",
        "A deterministic lexical-retrieval selector reads each frozen n30 packet only "
        "through the public firewall, ranks public evidence at the same evidence-atom "
        "granularity as the claim-blind controls, and fills the same realized "
        "QueryAware cost cap. No external model is called.",
        "",
        f"Primary lexical config: `{primary}`.",
        "",
        "## Full-cap supported-answer macro (private rule oracle)",
        "",
        "| Selector | Supported | Selective utility | Public answerable | View bytes | Leaves |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    full = next(row for row in frontier["curve"] if row["budget_fraction"] == 1.0)
    for cell in full["methods"]:
        perf = cell["performance"]
        lines.append(
            "| "
            + " | ".join(
                [
                    cell["method"],
                    _fmt_interval(perf["supported_answer_rate"]),
                    _fmt_interval(perf["selective_utility"]),
                    _fmt_interval(perf["public_reference_answerable_rate"]),
                    _fmt(cell["exposure"]["canonical_view_bytes"]["estimate"]),
                    _fmt(cell["exposure"]["disclosed_evidence_leaf_count"]["estimate"]),
                ]
            )
            + " |"
        )

    recovered_full = next(
        row
        for row in frontier["fraction_recovered"]
        if row["budget_fraction"] == 1.0
    )["metrics"]["supported_answer_rate"]
    lines.extend(
        [
            "",
            "## Fraction of QueryAware advantage recovered (full cap, supported)",
            "",
            "| Reference control | QueryAware advantage | Lexical advantage | Fraction recovered |",
            "|---|---:|---:|---:|",
        ]
    )
    for reference in (SEEDED_RANDOM, QUERY_AGNOSTIC):
        block = recovered_full[reference]
        lines.append(
            "| "
            + " | ".join(
                [
                    reference,
                    _fmt(block["query_aware_advantage"]),
                    _fmt_interval(block["lexical_minus_reference_interval"]),
                    _fmt_fraction(block["fraction_recovered"]),
                ]
            )
            + " |"
        )

    per_source = frontier["per_source_supported_full_cap"]
    lines.extend(
        [
            "",
            "## Per-source supported (full cap) — where conditioning helps vs hurts",
            "",
            "| Source | QueryAware | Lexical | QueryAgnostic | SeededRandom |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    sources = sorted(per_source.get(LEXICAL_RETRIEVAL, {}))
    for source in sources:
        lines.append(
            "| "
            + " | ".join(
                [
                    source,
                    _fmt(per_source[QUERY_AWARE][source]),
                    _fmt(per_source[LEXICAL_RETRIEVAL][source]),
                    _fmt(per_source[QUERY_AGNOSTIC][source]),
                    _fmt(per_source[SEEDED_RANDOM][source]),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `Lexical - SeededRandom` shares the per-atom greedy mechanism and isolates "
            "claim conditioning: it is the clean recovery anchor.",
            "- `Lexical - QueryAgnosticRosterFirst` is the roadmap-named contrast but is "
            "confounded by mechanism. The structural roster prior beats naive lexical on "
            "completeness/absence claims (tau_airline no-write, PrivacyLens membership), "
            "while lexical wins decisively on anchor claims (TRAIL span ids).",
            "- The lexical selector is an automated baseline, not a learned method; it "
            "recovers part of the hand-written QueryAware advantage at coarse granularity, "
            "and the residual is the fine-grained, completeness-aware planning the compiler "
            "adds.",
            "- The scorer-private rule-oracle evaluation is non-deployable and is never used "
            "for selection.",
            "",
        ]
    )
    return "\n".join(lines)


def transfer_report(transfer: Mapping[str, Any]) -> str:
    design_source = transfer["design"]["design_source"]
    held_out = transfer["design"]["held_out_sources"]
    lines = [
        "# Lexical Selector Leave-One-Source-Out Transfer",
        "",
        f"Date: {RUN_DATE}",
        "",
        f"Design source: `{design_source}`. Held-out: {', '.join(held_out)}. The lexical "
        "config is chosen on the design source and frozen before scoring the held-out "
        "sources. Metric: supported_answer_rate (private rule oracle).",
        "",
    ]
    for budget in transfer["by_budget"]:
        chosen = budget["design_source_score"]["config"]["label"]
        lines.extend(
            [
                f"## Budget {budget['budget_label']} (fraction {budget['budget_fraction']})",
                "",
                f"Config selected on `{design_source}`: `{chosen}` "
                f"(lexical supported = {_fmt(budget['design_source_score']['lexical_supported'])}).",
                "",
                "| Held-out source | Lexical | QueryAware | QueryAgnostic | SeededRandom | "
                "recovered vs SeededRandom | recovered vs QueryAgnostic |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in budget["held_out"]:
            lines.append(
                "| "
                + " | ".join(
                    [
                        row["source"],
                        _fmt(row["lexical"]),
                        _fmt(row["query_aware"]),
                        _fmt(row["query_agnostic"]),
                        _fmt(row["seeded_random"]),
                        _fmt_fraction(row["fraction_recovered_vs_seeded_random"]),
                        _fmt_fraction(row["fraction_recovered_vs_query_agnostic"]),
                    ]
                )
                + " |"
            )
        pooled = budget["held_out_pooled"]
        lines.extend(
            [
                "",
                f"Pooled held-out: lexical {_fmt(pooled['lexical'])}, QueryAware "
                f"{_fmt(pooled['query_aware'])}; recovered vs SeededRandom "
                f"{_fmt_fraction(pooled['fraction_recovered_vs_seeded_random'])}, "
                f"vs QueryAgnostic {_fmt_fraction(pooled['fraction_recovered_vs_query_agnostic'])}.",
                "",
                "Transfer gap (source-local best minus transferred config): "
                + ", ".join(
                    f"{row['source']} {_fmt(row['transfer_gap'])}"
                    for row in budget["transfer_gap"]
                ),
                "",
            ]
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# writers                                                                     #
# --------------------------------------------------------------------------- #
def _write_manifest(output_dir: Path, frozen: FrozenInputs, mode: str) -> dict[str, Any]:
    files = []
    for name in KNOWN_RESULT_FILES:
        path = output_dir / name
        if path.exists():
            files.append(
                {
                    "path": name,
                    "bytes": path.stat().st_size,
                    "sha256": _sha256_path(path),
                }
            )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "run_date": RUN_DATE,
        "last_mode_written": mode,
        "files": files,
        "input_lock": copy.deepcopy(frozen.input_lock),
        "counts": {
            "units": len(frozen.units),
            "clusters": len({unit.cluster_id for unit in frozen.units}),
            "by_source": EXPECTED_SOURCE_COUNTS,
        },
        "external_model_called_by_this_script": False,
        "result_files_authorized": [row["path"] for row in files],
    }
    (output_dir / "manifest.json").write_text(json_text(manifest))
    return manifest


def run_frontier(
    *,
    sample_root: Path | str | None = None,
    aep_root: Path | str | None = None,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    config: LexicalConfig = LexicalConfig(),
    fractions: Sequence[float] = DEFAULT_BUDGET_FRACTIONS,
    random_seeds: Sequence[int] = DEFAULT_RANDOM_SEEDS,
) -> dict[str, Any]:
    frozen = _validate(sample_root, aep_root)
    frontier, public_accounting = _build_frontier(
        frozen,
        primary_config=config,
        fractions=fractions,
        random_seeds=random_seeds,
    )
    output_dir = _repo_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "frontier.json").write_text(json_text(frontier))
    (output_dir / "public_accounting.json").write_text(json_text(public_accounting))
    (output_dir / "report.md").write_text(frontier_report(frontier))
    manifest = _write_manifest(output_dir, frozen, "frontier")
    return {"manifest": manifest, "frontier": frontier}


def run_transfer(
    *,
    sample_root: Path | str | None = None,
    aep_root: Path | str | None = None,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    design_source: str = "tau_airline",
    grid: Sequence[LexicalConfig] = DEFAULT_TRANSFER_GRID,
    budgets: Sequence[float] = DEFAULT_TRANSFER_BUDGETS,
    random_seeds: Sequence[int] = DEFAULT_RANDOM_SEEDS,
) -> dict[str, Any]:
    frozen = _validate(sample_root, aep_root)
    transfer = _build_transfer(
        frozen,
        design_source=design_source,
        grid=grid,
        budgets=budgets,
        random_seeds=random_seeds,
    )
    output_dir = _repo_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "transfer.json").write_text(json_text(transfer))
    (output_dir / "transfer_report.md").write_text(transfer_report(transfer))
    manifest = _write_manifest(output_dir, frozen, "transfer")
    return {"manifest": manifest, "transfer": transfer}


def _validate(
    sample_root: Path | str | None, aep_root: Path | str | None
) -> FrozenInputs:
    kwargs: dict[str, Any] = {}
    if sample_root is not None:
        kwargs["sample_root"] = sample_root
    if aep_root is not None:
        kwargs["aep_root"] = aep_root
    return validate_frozen_inputs(**kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-root", type=Path, default=None)
    parser.add_argument("--aep-root", type=Path, default=None)
    parser.add_argument(
        "--variant", choices=LEXICAL_VARIANTS, default=DEFAULT_LEXICAL_VARIANT
    )
    parser.add_argument("--ngram-size", type=int, default=3)
    parser.add_argument("--target-weight", type=int, default=1)
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--design-source", default="tau_airline")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.transfer:
        result = run_transfer(
            sample_root=args.sample_root,
            aep_root=args.aep_root,
            output_dir=args.output_dir,
            design_source=args.design_source,
        )
        payload = result.get("transfer", result["manifest"])
    else:
        config = LexicalConfig(
            variant=args.variant,
            ngram_size=args.ngram_size,
            target_weight=args.target_weight,
        )
        result = run_frontier(
            sample_root=args.sample_root,
            aep_root=args.aep_root,
            output_dir=args.output_dir,
            config=config,
        )
        payload = result.get("frontier", result["manifest"])

    if args.json:
        print(json_text(payload), end="")
    else:
        print(
            f"complete: {result['manifest']['last_mode_written']} -> "
            f"{[row['path'] for row in result['manifest']['files']]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
