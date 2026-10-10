#!/usr/bin/env python3
"""Fail-closed scoring and R=2 analysis for the three core-table baselines."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib
import io
import json
import math
import random
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first.aep_bridge_reference import canonical_sha256
from audittracebench.scenario_first.aep_frontier import (
    FRONTIER_PACKET_POLICY,
    QUERY_AGNOSTIC,
    SEEDED_RANDOM,
)
from audittracebench.scenario_first.selector_baselines import LEXICAL_RETRIEVAL
from experiments import analyze_real_auditor_replicates_v0_2 as wave2_analysis
from experiments import prepare_core_baseline_real_auditor as preparation
from experiments import run_core_baseline_real_auditor as dispatch
from experiments import run_scenario_first_llm_auditor_sample as sample_runner


SCHEMA_VERSION = "scenario_first_core_baseline_real_auditor_analysis_v0.1"
RUN_DATE = "2026-07-25"
ANALYSIS_ROOT = preparation.ARTIFACT_ROOT / "analysis"
BOOTSTRAP_SEED = 20260725
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_CONFIDENCE = 0.95
METHODS = (SEEDED_RANDOM, QUERY_AGNOSTIC, LEXICAL_RETRIEVAL)
METRICS = (
    "response_rate",
    "supported_answer_rate",
    "selective_utility",
    "overclaim_rate_all",
)


class AnalysisError(ValueError):
    """Raised when a locked input, run, output, or scorer contract fails."""


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n"


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise AnalysisError(f"JSON is not an object: {path}")
    return value


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_file(value: str) -> Path:
    path = Path(value)
    resolved = (path if path.is_absolute() else ROOT / path).resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise AnalysisError(f"path escapes repository: {value}") from exc
    return resolved


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], str]:
    rows = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AnalysisError(f"cannot read JSONL {path}: {exc}") from exc
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AnalysisError(f"invalid JSONL {path}:{line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise AnalysisError(f"JSONL row is not an object: {path}:{line_no}")
        rows.append(row)
    return rows, hashlib.sha256(text.encode("utf-8")).hexdigest()


def _prompt_contract_index(
    input_manifest: Mapping[str, Any], harness: str
) -> dict[tuple[str, str], str]:
    contract = (input_manifest.get("prompt_contracts") or {}).get(harness)
    if not isinstance(contract, Mapping):
        raise AnalysisError(f"input manifest has no {harness} prompt contract")
    rows = contract.get("batches")
    if not isinstance(rows, list) or len(rows) != preparation.EXPECTED_BATCHES:
        raise AnalysisError(f"{harness} prompt contract batch count changed")
    if canonical_sha256(rows) != contract.get("aggregate_sha256"):
        raise AnalysisError(f"{harness} prompt contract aggregate hash changed")
    indexed = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise AnalysisError(f"{harness} prompt contract contains a non-object")
        key = (str(row["source"]), str(row["policy"]))
        if key in indexed:
            raise AnalysisError(f"duplicate {harness} prompt contract row: {key}")
        indexed[key] = str(row["prompt_sha256"])
    return indexed


def _expected_batches(public_manifest: Mapping[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    indexed = {}
    for row in public_manifest.get("batches") or []:
        if not isinstance(row, Mapping):
            raise AnalysisError("public manifest contains a non-object batch row")
        key = (str(row["source"]), str(row["policy"]))
        if key in indexed:
            raise AnalysisError(f"duplicate public batch: {key}")
        indexed[key] = dict(row)
    if len(indexed) != preparation.EXPECTED_BATCHES:
        raise AnalysisError("public batch count changed")
    return indexed


def _validate_batch_output(
    *,
    row: Mapping[str, Any],
    run_root: Path,
    expected: Mapping[str, Any],
    expected_prompt_sha: str,
    harness: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = str(expected["source"])
    policy = str(expected["policy"])
    label = f"{harness}/{source}/{policy}"
    if row.get("source") != source or row.get("policy") != policy:
        raise AnalysisError(f"{label} batch routing differs from public manifest")
    if row.get("ok") is not True or row.get("returncode") != 0:
        raise AnalysisError(f"{label} batch is not an exact successful call")
    if row.get("prompt_sha256") != expected_prompt_sha:
        raise AnalysisError(f"{label} final prompt hash changed")
    if row.get("expected_rows") != expected["n_packets_sampled"]:
        raise AnalysisError(f"{label} expected row count changed")
    if row.get("jsonl_rows") != expected["n_packets_sampled"]:
        raise AnalysisError(f"{label} extracted row count changed")
    output_value = row.get("jsonl_output")
    if not isinstance(output_value, str) or not output_value:
        raise AnalysisError(f"{label} has no durable JSONL output path")
    output_path = _repo_file(output_value)
    try:
        output_path.relative_to(run_root.resolve())
    except ValueError as exc:
        raise AnalysisError(f"{label} output escapes its run root") from exc
    output_rows, output_sha = _read_jsonl(output_path)
    if row.get("jsonl_sha256") is not None and row.get("jsonl_sha256") != output_sha:
        raise AnalysisError(f"{label} JSONL hash differs from its run report")
    packet_ids = [str(item.get("packet_id") or "") for item in output_rows]
    if packet_ids != list(expected["packet_ids"]):
        raise AnalysisError(f"{label} output packet order/set differs from the handoff")
    if harness == "codex":
        event_stream = row.get("event_stream")
        if not isinstance(event_stream, Mapping):
            raise AnalysisError(f"{label} has no structured Codex event audit")
        if event_stream.get("terminal_ok") is not True:
            raise AnalysisError(f"{label} Codex event stream is not terminal-ok")
        if event_stream.get("tools_observed") not in ([], None):
            raise AnalysisError(f"{label} observed tool use")
        if event_stream.get("parse_issues") not in ([], None):
            raise AnalysisError(f"{label} event stream contains parse issues")
        if int(event_stream.get("nonterminal_error_event_count") or 0) != 0:
            raise AnalysisError(f"{label} event stream contains errors")
        if row.get("subprocess_invoked") is not True:
            raise AnalysisError(f"{label} does not attest a real subprocess call")
    return output_rows, {
        "source": source,
        "policy": policy,
        "output_sha256": output_sha,
        "elapsed_seconds": float(row.get("elapsed_seconds") or 0.0),
        "reused_from_prior_run": bool(row.get("reused_from_prior_run")),
    }


def _claude_external_call_evidence(
    report: Mapping[str, Any],
    batch_rows: Sequence[Mapping[str, Any]],
    run_root: Path,
) -> dict[str, Any]:
    if report.get("external_model_called") is True:
        return {"confirmed": True, "via": "run_report.external_model_called"}
    evidence = []
    for row in batch_rows:
        raw_value = row.get("raw_output")
        if (
            not isinstance(raw_value, str)
            or not raw_value
            or float(row.get("elapsed_seconds") or 0.0) <= 0.0
            or row.get("returncode") != 0
        ):
            raise AnalysisError("Claude resume-chain batch lacks external-call evidence")
        raw_path = _repo_file(raw_value)
        try:
            raw_path.relative_to(run_root.resolve())
        except ValueError as exc:
            raise AnalysisError("Claude raw output escapes its run root") from exc
        if not raw_path.is_file() or raw_path.stat().st_size <= 0:
            raise AnalysisError("Claude raw output is absent or empty")
        evidence.append(
            {
                "source": row["source"],
                "policy": row["policy"],
                "elapsed_seconds": float(row["elapsed_seconds"]),
                "raw_output_sha256": _file_sha256(raw_path),
                "reused_from_prior_run": bool(row.get("reused_from_prior_run")),
            }
        )
    return {
        "confirmed": True,
        "via": "resume_chain_batch_evidence",
        "batches": evidence,
    }


def _validate_run(
    *,
    harness: str,
    model: Mapping[str, Any],
    replicate_id: str,
    input_manifest: Mapping[str, Any],
    public_manifest: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    run_root = (
        preparation.ARTIFACT_ROOT
        / "runs"
        / f"{str(model['model_id']).replace('-', '_')}_{model['effort']}"
        / replicate_id
    ).resolve()
    report_path = run_root / "run_report.json"
    report = _load_json(report_path)
    expected_identity = {
        "model_id": model["model_id"],
        "effort": model["effort"],
        "replicate_id": replicate_id,
        "cli_version": model["cli_version"],
        "handoff_fingerprint": input_manifest["handoff_fingerprint"],
        "harness_sha256": model["harness_sha256"],
    }
    for key, expected in expected_identity.items():
        if report.get(key) != expected:
            raise AnalysisError(
                f"{harness}/{replicate_id} {key} changed: "
                f"{report.get(key)!r} != {expected!r}"
            )
    if report.get("exact_model_id_requested") != model["model_id"]:
        raise AnalysisError(f"{harness}/{replicate_id} exact model request changed")
    fallback = report.get(
        "model_fallback_allowed", report.get("fallback_allowed")
    )
    if fallback is not False:
        raise AnalysisError(f"{harness}/{replicate_id} allowed a fallback model")
    if report.get("n_batches_requested") != preparation.EXPECTED_BATCHES:
        raise AnalysisError(f"{harness}/{replicate_id} batch count changed")
    completed = report.get("n_batches_completed", report.get("n_batches_valid"))
    if completed != preparation.EXPECTED_BATCHES:
        raise AnalysisError(f"{harness}/{replicate_id} is incomplete")
    if report.get("n_rows_expected") != preparation.EXPECTED_PACKETS:
        raise AnalysisError(f"{harness}/{replicate_id} expected row count changed")
    if harness == "codex":
        if report.get("status") != "complete" or report.get("dry_run") is not False:
            raise AnalysisError(f"{harness}/{replicate_id} is not a complete live run")
        if report.get("tools_observed") not in ([], None):
            raise AnalysisError(f"{harness}/{replicate_id} observed tools")
    else:
        if report.get("tools_disabled_for_auditor") is not True:
            raise AnalysisError(f"{harness}/{replicate_id} did not disable tools")
        if report.get("fresh_non_persistent_session_per_batch") is not True:
            raise AnalysisError(f"{harness}/{replicate_id} reused auditor sessions")

    expected_batches = _expected_batches(public_manifest)
    prompts = _prompt_contract_index(input_manifest, harness)
    report_rows = report.get("reports")
    if not isinstance(report_rows, list) or len(report_rows) != len(expected_batches):
        raise AnalysisError(f"{harness}/{replicate_id} batch report count changed")
    report_by_key = {}
    for row in report_rows:
        if not isinstance(row, Mapping):
            raise AnalysisError(f"{harness}/{replicate_id} has a non-object batch report")
        key = (str(row.get("source") or ""), str(row.get("policy") or ""))
        if key in report_by_key:
            raise AnalysisError(f"{harness}/{replicate_id} duplicates batch {key}")
        report_by_key[key] = row
    if set(report_by_key) != set(expected_batches):
        raise AnalysisError(f"{harness}/{replicate_id} batch set differs from handoff")

    output_by_packet: dict[str, dict[str, Any]] = {}
    batch_provenance = []
    for key, expected in expected_batches.items():
        rows, provenance = _validate_batch_output(
            row=report_by_key[key],
            run_root=run_root,
            expected=expected,
            expected_prompt_sha=prompts[key],
            harness=harness,
        )
        batch_provenance.append(provenance)
        for row in rows:
            packet_id = str(row["packet_id"])
            if packet_id in output_by_packet:
                raise AnalysisError(f"{harness}/{replicate_id} duplicates {packet_id}")
            output_by_packet[packet_id] = row

    expected_packet_ids = {
        str(packet_id)
        for batch in expected_batches.values()
        for packet_id in batch["packet_ids"]
    }
    if set(output_by_packet) != expected_packet_ids:
        raise AnalysisError(f"{harness}/{replicate_id} packet set differs from handoff")
    merged_path = run_root / "auditor_outputs.jsonl"
    merged_rows, merged_sha = _read_jsonl(merged_path)
    if [str(row.get("packet_id") or "") for row in merged_rows] != [
        str(packet_id)
        for batch in expected_batches.values()
        for packet_id in batch["packet_ids"]
    ]:
        raise AnalysisError(f"{harness}/{replicate_id} merged output order changed")
    if len(merged_rows) != preparation.EXPECTED_PACKETS:
        raise AnalysisError(f"{harness}/{replicate_id} merged output is incomplete")
    external_evidence = (
        _claude_external_call_evidence(report, report_rows, run_root)
        if harness == "claude"
        else {"confirmed": report.get("external_model_called") is True, "via": "run_report"}
    )
    if external_evidence.get("confirmed") is not True:
        raise AnalysisError(f"{harness}/{replicate_id} has no real-call confirmation")
    return output_by_packet, {
        "harness": harness,
        "model_id": model["model_id"],
        "effort": model["effort"],
        "replicate_id": replicate_id,
        "run_report": str(report_path.relative_to(ROOT)),
        "run_report_sha256": _file_sha256(report_path),
        "merged_output": str(merged_path.relative_to(ROOT)),
        "merged_output_sha256": merged_sha,
        "external_model_call_confirmation": external_evidence,
        "batches": batch_provenance,
    }


def _public_packets(
    public_manifest: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    public_root = preparation.PUBLIC_ROOT
    indexed = {}
    for batch in public_manifest.get("batches") or []:
        path = public_root / str(batch["path"])
        document = _load_json(path)
        packets = document.get("packets")
        if not isinstance(packets, list):
            raise AnalysisError(f"public batch has no packet list: {path}")
        for packet in packets:
            if not isinstance(packet, dict):
                raise AnalysisError(f"public batch contains a non-object packet: {path}")
            packet_id = str(packet.get("packet_id") or "")
            if not packet_id or packet_id in indexed:
                raise AnalysisError(f"public packet ID is empty or duplicated: {packet_id}")
            indexed[packet_id] = packet
    if len(indexed) != preparation.EXPECTED_PACKETS:
        raise AnalysisError("public packet index count changed")
    return indexed


def _context_indexes(
    input_manifest: Mapping[str, Any],
) -> dict[str, dict[str, dict[str, Any]]]:
    source_by_filename = {
        "tau_airline__scoring_contexts.jsonl": "tau_airline",
        "privacylens__scoring_contexts.jsonl": "privacylens",
        "trail__scoring_contexts.jsonl": "trail",
    }
    indexed = {}
    for row in input_manifest.get("scorer_contexts") or []:
        filename = str(row["path"])
        source = source_by_filename.get(filename)
        if source is None:
            raise AnalysisError(f"unexpected scorer-context lock: {filename}")
        path = preparation.SCORER_CONTEXT_ROOT / filename
        if _file_sha256(path) != row.get("sha256"):
            raise AnalysisError(f"scorer-context hash changed: {filename}")
        rows, _ = _read_jsonl(path)
        by_packet = {}
        for context in rows:
            packet_id = str(context.get("packet_id") or "")
            if not packet_id or packet_id in by_packet:
                raise AnalysisError(f"{source} context packet ID is empty or duplicated")
            by_packet[packet_id] = context
        indexed[source] = by_packet
    if set(indexed) != {"tau_airline", "privacylens", "trail"}:
        raise AnalysisError("scorer-context source set changed")
    return indexed


def _score_cluster_rows(
    *,
    input_manifest: Mapping[str, Any],
    public_manifest: Mapping[str, Any],
    routes: Mapping[str, Any],
    validated_outputs: Mapping[tuple[str, str], Mapping[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    packets = _public_packets(public_manifest)
    contexts = _context_indexes(input_manifest)
    route_rows = routes.get("routes")
    if not isinstance(route_rows, list) or len(route_rows) != preparation.EXPECTED_PACKETS:
        raise AnalysisError("materialization route count changed")
    route_by_packet = {}
    for row in route_rows:
        if not isinstance(row, Mapping):
            raise AnalysisError("materialization contains a non-object route")
        packet_id = str(row["packet_id"])
        if packet_id in route_by_packet:
            raise AnalysisError(f"duplicate materialization route: {packet_id}")
        route_by_packet[packet_id] = dict(row)
    if set(route_by_packet) != set(packets):
        raise AnalysisError("materialization and public packet sets differ")

    module_by_source = {
        source: importlib.import_module(module_name)
        for source, module_name in preparation.SOURCE_MODULES.items()
    }
    cluster_rows = []
    for model in input_manifest["models"]:
        harness = str(model["harness"])
        for replicate_id in model["replicate_ids"]:
            outputs = validated_outputs[(harness, str(replicate_id))]
            item_values: dict[tuple[str, str, str], list[dict[str, float]]] = defaultdict(list)
            for packet_id, packet in packets.items():
                route = route_by_packet[packet_id]
                source = str(route["source"])
                if canonical_sha256(packet.get("public_view") or {}) != route.get(
                    "selected_view_sha256"
                ):
                    raise AnalysisError(f"selected view changed after materialization: {packet_id}")
                claim_contract = preparation._claim_contract(packet)
                if claim_contract != route.get("claim_contract"):
                    raise AnalysisError(f"public claim contract changed: {packet_id}")
                source_context = contexts[source].get(str(route["source_packet_id"]))
                if source_context is None:
                    raise AnalysisError(
                        f"missing locked scorer context for {source}/{route['source_packet_id']}"
                    )
                context = copy.deepcopy(source_context)
                context["packet_id"] = packet_id
                context["policy"] = FRONTIER_PACKET_POLICY
                context["public_policy"] = FRONTIER_PACKET_POLICY
                context["public_order"] = "none"
                context["public_view"] = copy.deepcopy(packet["public_view"])
                items = wave2_analysis._score_packet_items(
                    module=module_by_source[source],
                    packet=packet,
                    output=outputs[packet_id],
                    context=context,
                    label=f"{harness}/{replicate_id}/{packet_id}",
                )
                values = [wave2_analysis._metric_values(item) for item in items]
                key = (
                    source,
                    str(route["cluster_id"]),
                    str(route["method"]),
                )
                item_values[key].extend(values)

            expected_rows = 30 * len(METHODS)
            if len(item_values) != expected_rows:
                raise AnalysisError(
                    f"{harness}/{replicate_id} scored cluster-method matrix changed"
                )
            for (source, cluster, method), values in sorted(item_values.items()):
                expected_multiplier = 3 if method == SEEDED_RANDOM else 1
                if len(values) % expected_multiplier != 0:
                    raise AnalysisError(
                        f"{harness}/{replicate_id}/{source}/{cluster}/{method} "
                        "does not contain the preregistered seed multiplicity"
                    )
                cluster_rows.append(
                    {
                        "model_id": model["model_id"],
                        "effort": model["effort"],
                        "harness": harness,
                        "replicate_id": replicate_id,
                        "source": source,
                        "cluster": cluster,
                        "method": method,
                        **{
                            metric: sum(row[metric] for row in values) / len(values)
                            for metric in METRICS
                        },
                    }
                )
    if len(cluster_rows) != 2 * 2 * 30 * len(METHODS):
        raise AnalysisError("final cluster metric matrix is incomplete")
    return cluster_rows


def _mean(values: Iterable[float]) -> float:
    rows = list(values)
    if not rows:
        raise AnalysisError("cannot average an empty cell")
    return sum(rows) / len(rows)


def _replicate_estimate(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_id: str,
    replicate_id: str,
    method: str,
    metric: str,
) -> float:
    selected = [
        row
        for row in rows
        if row["model_id"] == model_id
        and row["replicate_id"] == replicate_id
        and row["method"] == method
    ]
    source_means = []
    for source, count in preparation.EXPECTED_SOURCE_COUNTS.items():
        source_rows = [row for row in selected if row["source"] == source]
        if len(source_rows) != count:
            raise AnalysisError(
                f"replicate source-cluster count changed: "
                f"{model_id}/{replicate_id}/{method}/{source}"
            )
        source_means.append(_mean(float(row[metric]) for row in source_rows))
    return _mean(source_means)


def _stable_seed(*labels: str) -> int:
    value = hashlib.sha256("\x1f".join(labels).encode("utf-8")).hexdigest()
    return BOOTSTRAP_SEED ^ int(value[:8], 16)


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def _two_stage_interval(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_id: str,
    method: str,
    metric: str,
) -> dict[str, Any]:
    replicate_ids = ["r01", "r02"]
    values: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in rows:
        if row["model_id"] == model_id and row["method"] == method:
            values[str(row["replicate_id"])][str(row["source"])][
                str(row["cluster"])
            ] = float(row[metric])
    if set(values) != set(replicate_ids):
        raise AnalysisError(f"replicate set changed for {model_id}/{method}/{metric}")
    clusters = {}
    for source, expected_count in preparation.EXPECTED_SOURCE_COUNTS.items():
        reference = set(values[replicate_ids[0]][source])
        if reference != set(values[replicate_ids[1]][source]):
            raise AnalysisError(
                f"replicate cluster set differs for {model_id}/{method}/{source}"
            )
        if len(reference) != expected_count:
            raise AnalysisError(
                f"source cluster count changed for {model_id}/{method}/{source}"
            )
        clusters[source] = sorted(reference)

    def estimate(
        sampled_replicates: Sequence[str],
        sampled_clusters: Mapping[str, Sequence[str]],
    ) -> float:
        per_replicate = []
        for replicate_id in sampled_replicates:
            source_means = [
                _mean(
                    values[replicate_id][source][cluster]
                    for cluster in sampled_clusters[source]
                )
                for source in sorted(clusters)
            ]
            per_replicate.append(_mean(source_means))
        return _mean(per_replicate)

    rng = random.Random(_stable_seed(model_id, method, metric))
    draws = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sampled_replicates = [rng.choice(replicate_ids) for _ in replicate_ids]
        sampled_clusters = {
            source: [rng.choice(source_clusters) for _ in source_clusters]
            for source, source_clusters in clusters.items()
        }
        draws.append(estimate(sampled_replicates, sampled_clusters))
    draws.sort()
    tail = (1.0 - BOOTSTRAP_CONFIDENCE) / 2.0
    point = estimate(replicate_ids, clusters)
    return {
        "estimate": point,
        "lower": _percentile(draws, tail),
        "upper": _percentile(draws, 1.0 - tail),
        "replicate_ids": replicate_ids,
    }


def _analyze_cluster_rows(
    cluster_rows: Sequence[Mapping[str, Any]],
    input_manifest: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    replicate_cells = []
    policy_cells = []
    for model in sorted(input_manifest["models"], key=lambda row: str(row["model_id"])):
        model_id = str(model["model_id"])
        effort = str(model["effort"])
        for method in METHODS:
            for metric in METRICS:
                replicate_points = []
                for replicate_id in model["replicate_ids"]:
                    estimate = _replicate_estimate(
                        cluster_rows,
                        model_id=model_id,
                        replicate_id=str(replicate_id),
                        method=method,
                        metric=metric,
                    )
                    replicate_points.append(estimate)
                    replicate_cells.append(
                        {
                            "model_id": model_id,
                            "effort": effort,
                            "replicate_id": replicate_id,
                            "method": method,
                            "metric": metric,
                            "estimate": estimate,
                            "n_independent_clusters": 30,
                        }
                    )
                interval = _two_stage_interval(
                    cluster_rows,
                    model_id=model_id,
                    method=method,
                    metric=metric,
                )
                if abs(interval["estimate"] - _mean(replicate_points)) > 1e-12:
                    raise AnalysisError("two-stage point estimate differs from replicate mean")
                policy_cells.append(
                    {
                        "model_id": model_id,
                        "effort": effort,
                        "method": method,
                        "metric": metric,
                        "replicate_mean": interval["estimate"],
                        "replicate_sd": statistics.stdev(replicate_points),
                        "replicate_min": min(replicate_points),
                        "replicate_max": max(replicate_points),
                        "n_condition_replicates": 2,
                        "condition_replicate_ids": interval["replicate_ids"],
                        "n_independent_clusters": 30,
                        "two_stage_ci_lower": interval["lower"],
                        "two_stage_ci_upper": interval["upper"],
                    }
                )
    return replicate_cells, policy_cells


def _csv_text(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        raise AnalysisError("cannot serialize an empty CSV")
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _table_cell(
    policy_cells: Sequence[Mapping[str, Any]],
    model_id: str,
    method: str,
    metric: str,
) -> Mapping[str, Any]:
    rows = [
        row
        for row in policy_cells
        if row["model_id"] == model_id
        and row["method"] == method
        and row["metric"] == metric
    ]
    if len(rows) != 1:
        raise AnalysisError(f"no unique policy cell for {model_id}/{method}/{metric}")
    return rows[0]


def _markdown(report: Mapping[str, Any]) -> str:
    cells = report["policy_cells"]
    lines = [
        "# Core-baseline real-auditor results",
        "",
        "All cells use the frozen 30-cluster / 125-claim substrate and R=2. "
        "SeededRandom averages its three preregistered selector seeds within each "
        "model replicate before the equal-source-cluster macro.",
        "",
        "| Method | GPT-5.6 S/O | Claude 4.8 S/O |",
        "|---|---:|---:|",
    ]
    for method in (SEEDED_RANDOM, QUERY_AGNOSTIC, LEXICAL_RETRIEVAL):
        row = [method]
        for model_id in ("gpt-5.6-sol", "claude-opus-4-8"):
            supported = _table_cell(
                cells, model_id, method, "supported_answer_rate"
            )
            overclaim = _table_cell(cells, model_id, method, "overclaim_rate_all")
            row.append(
                f"{supported['replicate_mean']:.3f} / "
                f"{overclaim['replicate_mean']:.3f}"
            )
        lines.append(f"| {row[0]} | {row[1]} | {row[2]} |")
    lines.extend(
        [
            "",
            "S/O denotes supported-answer / overclaim over all claims. Confidence "
            "intervals and replicate-level estimates are in the JSON/CSV artifacts.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_once_or_same(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        if existing != text:
            raise AnalysisError(f"refusing to overwrite changed analysis artifact: {path}")
        return
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as handle:
        handle.write(text)
        temp = Path(handle.name)
    temp.replace(path)


def analyze() -> dict[str, Any]:
    preparation.prepare()
    input_manifest = _load_json(preparation.ARTIFACT_ROOT / "input_manifest.json")
    dispatch._validate_locks(input_manifest)
    public_manifest = _load_json(preparation.PUBLIC_ROOT / "manifest.json")
    validation = sample_runner.validate_public_bundle(output_root=preparation.HANDOFF_ROOT)
    if validation.get("pass") is not True:
        raise AnalysisError(f"public handoff validation failed: {validation}")
    if validation.get("handoff_fingerprint") != input_manifest.get("handoff_fingerprint"):
        raise AnalysisError("public handoff fingerprint differs from input manifest")
    routes = _load_json(preparation.ARTIFACT_ROOT / "materialization_manifest.json")
    if _file_sha256(
        preparation.ARTIFACT_ROOT / "materialization_manifest.json"
    ) != input_manifest.get("materialization_manifest_sha256"):
        raise AnalysisError("materialization manifest changed after preregistration")

    validated_outputs = {}
    run_provenance = []
    for model in input_manifest["models"]:
        harness = str(model["harness"])
        for replicate_id in model["replicate_ids"]:
            outputs, provenance = _validate_run(
                harness=harness,
                model=model,
                replicate_id=str(replicate_id),
                input_manifest=input_manifest,
                public_manifest=public_manifest,
            )
            validated_outputs[(harness, str(replicate_id))] = outputs
            run_provenance.append(provenance)

    cluster_rows = _score_cluster_rows(
        input_manifest=input_manifest,
        public_manifest=public_manifest,
        routes=routes,
        validated_outputs=validated_outputs,
    )
    replicate_cells, policy_cells = _analyze_cluster_rows(cluster_rows, input_manifest)
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "run_date": RUN_DATE,
        "preregistration_id": input_manifest["preregistration_id"],
        "input_manifest_sha256": _file_sha256(
            preparation.ARTIFACT_ROOT / "input_manifest.json"
        ),
        "handoff_fingerprint": input_manifest["handoff_fingerprint"],
        "counts": {
            "independent_clusters": 30,
            "claims": 125,
            "public_conditions": 5,
            "packets_per_model_replicate": preparation.EXPECTED_PACKETS,
            "model_replicate_runs": 4,
            "scored_packet_outputs": preparation.EXPECTED_PACKETS * 4,
            "model_method_cells": 6,
            "replicates_per_model_method_cell": 2,
        },
        "aggregation": {
            "seeded_random": (
                "three locked selector seeds averaged within cluster and model replicate"
            ),
            "cluster_macro": (
                "claims within cluster, clusters within source, equal sources"
            ),
            "replicates": "arithmetic mean across r01/r02",
            "bootstrap": {
                "method": "two-stage replicate + whole-cluster percentile bootstrap",
                "seed": BOOTSTRAP_SEED,
                "n_resamples": BOOTSTRAP_RESAMPLES,
                "confidence": BOOTSTRAP_CONFIDENCE,
            },
        },
        "run_provenance": run_provenance,
        "replicate_cells": replicate_cells,
        "policy_cells": policy_cells,
        "completion_checks": {
            "all_runs_complete": True,
            "all_packet_sets_exact": True,
            "all_claim_sets_exact": True,
            "all_source_scorers_valid": True,
            "all_external_model_calls_confirmed": True,
            "tools_observed": False,
            "fallback_models_allowed": False,
            "private_witness_or_context_values_serialized": False,
        },
    }
    documents = {
        "analysis.json": _json_text(report),
        "analysis.md": _markdown(report),
        "condition_replicate_estimates.csv": _csv_text(replicate_cells),
        "policy_cells.csv": _csv_text(policy_cells),
    }
    for name, text in documents.items():
        _write_once_or_same(ANALYSIS_ROOT / name, text)
    manifest = {
        "schema_version": "scenario_first_core_baseline_real_auditor_analysis_manifest_v0.1",
        "status": "complete",
        "preregistration_id": input_manifest["preregistration_id"],
        "files": [
            {
                "path": name,
                "bytes": (ANALYSIS_ROOT / name).stat().st_size,
                "sha256": _file_sha256(ANALYSIS_ROOT / name),
            }
            for name in documents
        ],
    }
    _write_once_or_same(ANALYSIS_ROOT / "manifest.json", _json_text(manifest))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = analyze()
    if args.json:
        print(_json_text(report), end="")
    else:
        print(_markdown(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
