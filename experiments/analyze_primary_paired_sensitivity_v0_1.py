#!/usr/bin/env python3
"""Post-hoc cluster-paired sensitivity for the current strict Primary projection.

Reuse accepted responses, or explicitly prove score recovery from frozen family
aggregates and source answerability bounds. Only the within-source cluster draw
is shared across conditions; stochastic replicate IDs remain independent. The
frozen independent-condition primary report is never rewritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import analyze_real_auditor_replicates_v0_2 as primary  # noqa: E402

SCHEMA_VERSION = "minaudit.primary_cluster_paired_sensitivity.v0.1"
ANALYSIS_ROLE = "post_hoc_sensitivity_not_primary"
OUTPUT_ROOT = ROOT / "artifacts/scenario_first/primary_cluster_paired_sensitivity_v0_1"
MODEL_EFFORTS = {"claude-opus-5": "max", "gpt-5.6-sol": "ultra"}
METHODS = ("QueryAwareAEP", "MetadataOnly")
REPLICATES = ("w2r01", "w2r02")


def validate_rows(
    rows: Sequence[primary.ClusterMetricRow], *,
    model_ids: Sequence[str] = tuple(MODEL_EFFORTS),
) -> None:
    """Reject duplicate/missing cells before dictionary aggregation can hide them."""
    if not model_ids or len(set(model_ids)) != len(model_ids) or not set(model_ids) <= set(MODEL_EFFORTS):
        raise ValueError("invalid requested model projection")
    seen = set()
    for row in rows:
        key = (row.model_id, row.method, row.replicate_id, row.source, row.cluster)
        if key in seen:
            raise ValueError("duplicate model/method/replicate/source/cluster cell")
        seen.add(key)
        if row.model_id not in model_ids or row.effort != MODEL_EFFORTS[row.model_id]:
            raise ValueError("unexpected model or effort in current primary projection")
        if row.method not in METHODS or row.source not in primary.SOURCE_CLUSTERS:
            raise ValueError("unexpected condition or source in primary sensitivity")
        expected_ids = (
            tuple(f"aep-{rep}" for rep in REPLICATES)
            if row.method == "QueryAwareAEP" else REPLICATES
        )
        if row.replicate_id not in expected_ids:
            raise ValueError("unexpected condition replicate; selector seeds are not replicates")
        for metric in primary.PRIMARY_METRICS:
            value = getattr(row, metric)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"invalid cluster value for {metric}")
        if abs(row.response_rate - row.supported_answer_rate - row.overclaim_rate_all) > 1e-12:
            raise ValueError("cluster values violate the strict S/O response partition")
    if len(rows) != len(model_ids) * len(METHODS) * len(REPLICATES) * primary.EXPECTED_UNITS:
        raise ValueError("incomplete current primary sensitivity matrix")
    all_universes = []
    for model_id in model_ids:
        model_rows = [row for row in rows if row.model_id == model_id]
        for method in METHODS:
            values, universe = primary._method_replicate_values(
                model_rows, method=method, metric="response_rate"
            )
            if len(values) != len(REPLICATES):
                raise ValueError("incomplete condition replicates")
            all_universes.append(universe)
    if any(universe != all_universes[0] for universe in all_universes):
        raise ValueError("natural source-cluster universes differ across conditions or models")


def paired_interval(
    rows: Sequence[primary.ClusterMetricRow], *, metric: str,
    n_resamples: int = primary.BOOTSTRAP_RESAMPLES,
    confidence: float = primary.BOOTSTRAP_CONFIDENCE,
    seed: int = primary.BOOTSTRAP_SEED,
    label: str,
) -> dict[str, Any]:
    if n_resamples < 1 or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap resamples or confidence")
    target, target_clusters = primary._method_replicate_values(
        rows, method="QueryAwareAEP", metric=metric
    )
    reference, reference_clusters = primary._method_replicate_values(
        rows, method="MetadataOnly", metric=metric
    )
    if target_clusters != reference_clusters:
        raise ValueError("condition cluster universes differ")
    target_ids, reference_ids = sorted(target), sorted(reference)
    labels = ("target_replicates", "reference_replicates", "paired_natural_source_clusters")
    effective_seeds = {name: primary._stable_seed(seed, label, metric, name) for name in labels}
    target_rng, reference_rng, cluster_rng = (
        random.Random(effective_seeds[name]) for name in labels
    )
    draws = []
    for _ in range(n_resamples):
        sampled_target_ids = [target_rng.choice(target_ids) for _ in target_ids]
        sampled_reference_ids = [reference_rng.choice(reference_ids) for _ in reference_ids]
        sampled_clusters = {
            source: [cluster_rng.choice(clusters) for _ in clusters]
            for source, clusters in target_clusters.items()
        }
        draws.append(primary._condition_estimate(
            target, replicate_ids=sampled_target_ids, sampled_clusters=sampled_clusters
        ) - primary._condition_estimate(
            reference, replicate_ids=sampled_reference_ids, sampled_clusters=sampled_clusters
        ))
    draws.sort()
    tail = (1 - confidence) / 2
    target_point = primary._condition_estimate(
        target, replicate_ids=target_ids, sampled_clusters=target_clusters
    )
    reference_point = primary._condition_estimate(
        reference, replicate_ids=reference_ids, sampled_clusters=reference_clusters
    )
    return {
        "estimate": target_point - reference_point,
        "target_estimate": target_point,
        "reference_estimate": reference_point,
        "lower": primary._percentile(draws, tail),
        "upper": primary._percentile(draws, 1 - tail),
        "effective_stream_seeds": effective_seeds,
    }


def interval_direction(lower: float, upper: float) -> str:
    return "positive" if lower > 0 else "negative" if upper < 0 else "includes_zero"


def analyze_rows(
    rows: Sequence[primary.ClusterMetricRow], frozen_report: Mapping[str, Any], *,
    input_provenance: Mapping[str, Any],
    n_resamples: int = primary.BOOTSTRAP_RESAMPLES,
    model_ids: Sequence[str] = tuple(MODEL_EFFORTS),
) -> dict[str, Any]:
    validate_rows(rows, model_ids=model_ids)
    bootstrap = frozen_report["bootstrap"]
    if (bootstrap["seed"], bootstrap["n_resamples"], bootstrap["confidence"]) != (
        primary.BOOTSTRAP_SEED, primary.BOOTSTRAP_RESAMPLES, primary.BOOTSTRAP_CONFIDENCE
    ):
        raise ValueError("frozen primary bootstrap identity changed")
    contrasts = frozen_report["independent_aep_minus_metadata_only"]["across_conditions"]
    frozen = {(row["model_id"], row["metric"]): row for row in contrasts}
    expected = {(model, metric) for model in MODEL_EFFORTS for metric in primary.PRIMARY_METRICS}
    if set(frozen) != expected or len(contrasts) != len(expected):
        raise ValueError("current frozen contrast projection is incomplete or duplicated")
    output = []
    for model_id in model_ids:
        effort = MODEL_EFFORTS[model_id]
        model_rows = [row for row in rows if row.model_id == model_id]
        for metric in primary.PRIMARY_METRICS:
            original = frozen[(model_id, metric)]
            paired = paired_interval(
                model_rows, metric=metric, n_resamples=n_resamples,
                label=f"{model_id}/primary_cluster_paired_sensitivity_v0_1",
            )
            # Replay the unchanged kernel as a data/metric check, using its original seed label.
            independent = primary._independent_condition_difference_interval(
                model_rows, metric=metric, target_method="QueryAwareAEP",
                reference_method="MetadataOnly", n_resamples=primary.BOOTSTRAP_RESAMPLES,
                confidence=primary.BOOTSTRAP_CONFIDENCE, seed=primary.BOOTSTRAP_SEED,
                label=f"{model_id}/independent_conditions",
            )
            for observed, field in (
                (paired["estimate"], "delta_of_condition_means"),
                (paired["target_estimate"], "target_replicate_mean"),
                (paired["reference_estimate"], "reference_replicate_mean"),
                (independent["lower"], "two_stage_ci_lower"),
                (independent["upper"], "two_stage_ci_upper"),
            ):
                if abs(observed - original[field]) > 1e-12:
                    raise ValueError(f"frozen primary replay differs: {model_id}/{metric}/{field}")
            primary_direction = interval_direction(original["two_stage_ci_lower"], original["two_stage_ci_upper"])
            paired_direction = interval_direction(paired["lower"], paired["upper"])
            output.append({
                "model_id": model_id, "effort": effort, "metric": metric,
                "target_method": "QueryAwareAEP", "reference_method": "MetadataOnly",
                "target_estimate": paired["target_estimate"],
                "reference_estimate": paired["reference_estimate"],
                "delta": original["delta_of_condition_means"],
                "primary_ci_lower": original["two_stage_ci_lower"],
                "primary_ci_upper": original["two_stage_ci_upper"],
                "paired_ci_lower": paired["lower"], "paired_ci_upper": paired["upper"],
                "ci_lower_change": paired["lower"] - original["two_stage_ci_lower"],
                "ci_upper_change": paired["upper"] - original["two_stage_ci_upper"],
                "primary_interval_direction": primary_direction,
                "paired_interval_direction": paired_direction,
                "interval_direction_changed": primary_direction != paired_direction,
                "point_estimate_change": paired["estimate"] - original["delta_of_condition_means"],
                "effective_stream_seeds": paired["effective_stream_seeds"],
            })
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "complete" if set(model_ids) == set(MODEL_EFFORTS) else "partial_model_coverage",
        "analysis_role": ANALYSIS_ROLE,
        "coverage": {
            "required_models": list(MODEL_EFFORTS), "completed_models": list(model_ids),
            "pending_models": [model for model in MODEL_EFFORTS if model not in model_ids],
            "pending_reason": None if set(model_ids) == set(MODEL_EFFORTS) else
                "hash-matching retained Opus 5 primary outputs unavailable at analysis time",
        },
        "design": {
            "n_natural_clusters": 30, "n_unique_claims": 125,
            "clusters_by_source": dict(primary.SOURCE_CLUSTERS),
            "models": {model: MODEL_EFFORTS[model] for model in model_ids},
            "condition_replicate_ids": {
                "QueryAwareAEP": [f"aep-{rep}" for rep in REPLICATES],
                "MetadataOnly": list(REPLICATES),
            },
            "weighting": "equal claims within cluster, equal clusters within source, equal sources; mean of condition replicates",
            "score_contract": "current strict S/O; response = supported answer + overclaim, all-claim denominators",
            "selector_seeds_are_replicates": False,
        },
        "bootstrap": {
            "seed": primary.BOOTSTRAP_SEED, "n_resamples": n_resamples,
            "confidence": primary.BOOTSTRAP_CONFIDENCE,
            "interval": "linear-interpolated percentile interval",
            "cluster_pairing": "one source-stratified whole-cluster draw shared across both conditions and their selected replicates",
            "replicate_pairing": "none; condition replicate IDs resampled independently in distinct streams",
            "seed_derivation": "base seed XOR first 8 hex digits of SHA256 of unit-separator-joined label, metric, stream; effective seeds recorded per row",
        },
        "input_provenance": dict(input_provenance),
        "validation": {
            "strict_response_partition": True,
            "frozen_point_estimates_reproduced": True,
            "frozen_independent_condition_intervals_reproduced": True,
            "primary_outputs_rewritten": False,
        },
        "contrasts": output,
        "interpretation": {
            "point_estimates_unchanged": True,
            "any_interval_direction_changed": any(row["interval_direction_changed"] for row in output),
            "scope": "descriptive stability sensitivity with two condition replicates per model; models remain separate",
        },
        "privacy_boundary": {
            "per_claim_rows_serialized": False, "per_cluster_rows_serialized": False,
            "private_witness_values_serialized": False, "external_model_calls": 0,
        },
    }


def documents(report: Mapping[str, Any]) -> dict[str, str]:
    cells = [{key: value for key, value in row.items() if key != "effective_stream_seeds"}
             for row in report["contrasts"]]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(cells[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(cells)
    lines = [
        "# Primary cluster-paired sensitivity v0.1", "",
        "Post-hoc sensitivity of QueryAwareAEP minus MetadataOnly using the current strict S/O projection. "
        "The frozen primary estimates and independent-condition intervals are reproduced and retained.", "",
        ("Coverage: both current models completed." if report["status"] == "complete" else
         "Coverage: GPT-5.6 Sol ultra only. Opus 5 remains pending because its hash-matching "
         "retained primary outputs are unavailable; this is not a completed two-model sensitivity."), "",
        "Two independently resampled condition replicates per model; 30 natural clusters "
        "(12 tau-airline, 9 PrivacyLens, 9 TRAIL), 125 unique claims. Claims are averaged within "
        "cluster, clusters within source, and sources equally. Each bootstrap draw uses one "
        "within-source whole-cluster sample shared across conditions; replicate IDs are sampled "
        "in independent streams. Selector seeds do not add replicates.", "",
        f"{report['bootstrap']['n_resamples']:,} draws, seed 20260712, 95% percentile intervals. "
        "The JSON records the effective RNG seeds. No model calls, primary overwrite, or private row export.", "",
        "| Model | Metric | Delta | Frozen primary 95% interval | Paired sensitivity 95% interval |",
        "|---|---|---:|---:|---:|",
    ]
    recovery = report["input_provenance"].get("opus_score_recovery_proof")
    if recovery:
        lines[8:8] = [
            "Opus 5 score inputs are exactly reconstructed from the closure-bound primary "
            "report's family-by-condition-by-replicate aggregates and the frozen source "
            "answerability contract. Positive-weight endpoint or support-bound equality "
            "uniquely fixes the four score contributions for every claim. The JSON records "
            "all 36 proof cells. Raw responses and citations are not reconstructed. "
            f"All {report['input_provenance']['validation']['primary_condition_point_estimates_matched']} "
            "model/condition/replicate/metric point estimates and all "
            f"{len(report['contrasts'])} frozen independent-condition intervals are reproduced.", "",
        ]
    for row in cells:
        lines.append(f"| {row['model_id']} ({row['effort']}) | {row['metric']} | {row['delta']:.6f} | "
                     f"[{row['primary_ci_lower']:.6f}, {row['primary_ci_upper']:.6f}] | "
                     f"[{row['paired_ci_lower']:.6f}, {row['paired_ci_upper']:.6f}] |")
    lines += ["", "Point estimates are unchanged. " + (
        "At least one interval changes its relation to zero; see the per-contrast JSON fields."
        if report["interpretation"]["any_interval_direction_changed"] else
        "Every computed interval retains its relation to zero; conclusions for the completed model projection(s) are unchanged."
    ), "", "With two replicates per condition these remain descriptive stability summaries. "
    "This analysis does not pool model generations or perform a model-ranking test.", ""]
    command = "python experiments/analyze_primary_paired_sensitivity_v0_1.py"
    if recovery:
        command += " --recover-opus-scores-from-aggregates"
    if report["status"] != "complete":
        command += " --gpt-only"
    lines += ["Recompute and verify the versioned outputs with:", "", "```sh", command + " --check", "```", ""]
    return {"analysis.json": json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            "contrasts.csv": buffer.getvalue(), "analysis.md": "\n".join(lines)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkout", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--opus-private-root", type=Path)
    parser.add_argument(
        "--recover-opus-scores-from-aggregates", action="store_true",
        help="Require a mathematical recovery proof from frozen family aggregates and scorer bounds; does not recover raw responses",
    )
    parser.add_argument("--gpt-only", action="store_true", help="Explicit partial result; Opus 5 remains pending")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--check", action="store_true", help="Recompute and compare; write nothing")
    args = parser.parse_args(argv)
    from experiments import load_primary_paired_sensitivity_v0_1 as loader
    model_ids = ("gpt-5.6-sol",) if args.gpt_only else tuple(MODEL_EFFORTS)
    rows, frozen, provenance = loader.load_primary_rows(
        args.source_checkout, opus_private_root=args.opus_private_root, model_ids=model_ids,
        recover_opus_scores_from_aggregates=args.recover_opus_scores_from_aggregates,
    )
    provenance = {
        **provenance,
        "sensitivity_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sensitivity_loader_code_sha256": hashlib.sha256(Path(loader.__file__).read_bytes()).hexdigest(),
    }
    report = analyze_rows(rows, frozen, input_provenance=provenance, model_ids=model_ids)
    output = documents(report)
    if args.output_dir.resolve() != OUTPUT_ROOT.resolve():
        raise ValueError("v0.1 artifacts must use their separate versioned sensitivity output directory")
    output_dir = args.output_dir / "gpt_only_pending_opus5" if args.gpt_only else args.output_dir
    for name, payload in output.items():
        path = output_dir / name
        if args.check or path.exists():
            if not path.is_file() or path.read_text() != payload:
                raise ValueError(f"sensitivity artifact differs: {path.name}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(payload)
    print(json.dumps({"status": "verified" if args.check else report["status"], "output": str(output_dir),
                      "contrasts": len(report["contrasts"]), "model_calls": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
