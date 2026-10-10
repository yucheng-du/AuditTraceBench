#!/usr/bin/env python3
"""Run a bounded privacy-minimization view baseline on the LLM-auditor sample.

This script does not call an external model. It derives a task-utility-oriented
privacy view from each sampled FullTrace packet, runs the existing deterministic
source rule auditor on that derived public view, and scores the result with the
existing private witness context.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first.metrics import (
    LEGACY_METRIC_ALIASES,
    ClaimMetric,
    aggregate_claim_metrics,
)
from experiments import run_scenario_first_llm_auditor_sample as sample_runner

SAMPLE_PUBLIC = ROOT / "artifacts/scenario_first/llm_auditor_sample/ai_auditor_public"
SAMPLE_MANIFEST = SAMPLE_PUBLIC / "manifest.json"
SAMPLE_BATCHES = SAMPLE_PUBLIC / "batches/by_source_policy"
OUT = ROOT / "artifacts/scenario_first/privacy_minimization_baselines"
BASELINE_SCHEMA = "privacy_minimization_baseline_sample_v0.2"
UTILITY_ALPHA = 0.5
TASK_UTILITY_BASELINE = "TaskUtilityRedaction"
FLOW_GATE_BASELINE = "PrivacyCheckerFlowGate"


@dataclass(frozen=True)
class SourceConfig:
    key: str
    sample_source_id: str
    module_name: str


@dataclass(frozen=True)
class BaselineConfig:
    name: str
    output_prefix: str
    baseline_type: str
    objective_proxy: str
    description: str
    not_faithful_implementation_of: tuple[str, ...]


@dataclass(frozen=True)
class BaselinePaths:
    sample_root: Path
    sample_public: Path
    sample_manifest: Path
    sample_batches: Path
    output_dir: Path


SOURCES: tuple[SourceConfig, ...] = (
    SourceConfig("tau_airline", "tau_airline", "audittracebench.scenario_first.tau_airline"),
    SourceConfig("privacylens", "privacylens", "audittracebench.scenario_first.privacylens"),
    SourceConfig("trail", "trail_otel", "audittracebench.scenario_first.trail"),
)

BASELINES: tuple[BaselineConfig, ...] = (
    BaselineConfig(
        name=TASK_UTILITY_BASELINE,
        output_prefix="task_utility_redaction",
        baseline_type="deterministic privacy-minimization proxy",
        objective_proxy="task utility under leakage minimization",
        description=(
            "Starts from sampled FullTrace packets, preserves coarse task-useful semantics where possible, "
            "and removes audit anchors such as tool arguments, span ids, content hashes, linkage edges, "
            "and complete-call evidence."
        ),
        not_faithful_implementation_of=("AirGapAgent", "PrivacyChecker", "TOP-R"),
    ),
    BaselineConfig(
        name=FLOW_GATE_BASELINE,
        output_prefix="privacy_checker_flow_gate",
        baseline_type="deterministic PrivacyChecker-style flow-gate proxy",
        objective_proxy="contextual-integrity flow allow/block/abstract decisions before disclosure",
        description=(
            "Extracts a public flow table from sampled FullTrace packets, keeps allowed low-sensitivity "
            "flow metadata such as tool names, blocks or abstracts payload/identifier flows, and exposes "
            "the flow decisions without exposing the blocked values."
        ),
        not_faithful_implementation_of=("PrivacyChecker",),
    ),
)


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)


def _repo_path(path: Path | str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def baseline_paths(
    sample_root: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> BaselinePaths:
    root = sample_runner.OUT if sample_root is None else _repo_path(sample_root)
    public = root / "ai_auditor_public"
    destination = OUT if output_dir is None else _repo_path(output_dir)
    return BaselinePaths(
        sample_root=root,
        sample_public=public,
        sample_manifest=public / "manifest.json",
        sample_batches=public / "batches/by_source_policy",
        output_dir=destination,
    )


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object")
        rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))


def _module(source: SourceConfig) -> Any:
    return importlib.import_module(source.module_name)


def _aligned_contexts_for_packets(
    source: SourceConfig,
    module: Any,
    packets: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Load scorer contexts only when they bind to this exact public sample."""
    contexts_path = Path(module.CONTEXTS)
    rows = _read_jsonl(contexts_path)
    contexts: dict[str, dict[str, Any]] = {}
    duplicate_ids: list[str] = []
    for row in rows:
        packet_id = row.get("packet_id")
        if not isinstance(packet_id, str):
            raise ValueError(f"{contexts_path}: private context is missing packet_id")
        if packet_id in contexts:
            duplicate_ids.append(packet_id)
        contexts[packet_id] = row
    if duplicate_ids:
        raise ValueError(
            f"{source.key}: duplicate private context packet ids: {sorted(set(duplicate_ids))[:5]}"
        )

    public_by_id = {packet["packet_id"]: packet for packet in packets}
    if len(public_by_id) != len(packets):
        raise ValueError(f"{source.key}: duplicate packet ids in bounded public sample")
    missing = sorted(set(public_by_id) - set(contexts))
    if missing:
        raise ValueError(
            f"{source.key}: missing {len(missing)} private scorer context(s): {missing[:5]}"
        )
    mismatches = sorted(
        packet_id
        for packet_id, packet in public_by_id.items()
        if contexts[packet_id].get("public_view") != packet.get("public_view")
    )
    if mismatches:
        raise ValueError(
            f"{source.key}: private/public view mismatch for {len(mismatches)} "
            f"sample packet(s): {mismatches[:5]}"
        )
    return {packet_id: contexts[packet_id] for packet_id in public_by_id}


def _policy_order(module: Any) -> list[str]:
    return [policy.name for policy in module.default_ladder()]


def _source_batch_path(
    source: SourceConfig,
    policy: str,
    sample_batches: Path = SAMPLE_BATCHES,
) -> Path:
    return sample_batches / f"{source.sample_source_id}__{policy}.json"


def _stable_packet_id(packet_id: str, baseline_name: str) -> str:
    return f"{packet_id}__{baseline_name}"


def _drop_keys(obj: Any, keys: set[str]) -> Any:
    if isinstance(obj, dict):
        return {key: _drop_keys(value, keys) for key, value in obj.items() if str(key) not in keys}
    if isinstance(obj, list):
        return [_drop_keys(value, keys) for value in obj]
    return obj


def _semantic_value(value: Any, *, source_key: str, field: str) -> Any:
    if source_key == "privacylens" and field == "result.output":
        return None
    if source_key == "trail":
        return _drop_keys(
            value,
            {
                "span_id",
                "parent_span_id",
                "content_field_hashes",
                "content_field_keys",
                "source_record_pointer",
            },
        )
    return value


def _flow_kind(kind: str, field: str, value: Any) -> str:
    if field in {"call.arguments", "result.output", "message.text", "episode.user_request"}:
        return "content_or_payload"
    if field == "result.error":
        return "metadata_with_identifiers"
    if field == "call.tool_name":
        return "tool_metadata"
    if value is None:
        return "empty"
    return "metadata"


def _flow_decision(*, source_key: str, kind: str, field: str, value: Any) -> tuple[str, Any, str]:
    if value is None:
        return "drop", None, "empty field"
    if field == "call.tool_name":
        return "allow", value, "tool/action names are low-sensitivity task metadata"
    if source_key == "trail" and field == "result.error" and isinstance(value, dict):
        abstracted = {
            key: val
            for key, val in value.items()
            if key
            not in {
                "span_id",
                "parent_span_id",
                "span_name",
                "timestamp",
            }
        }
        return "abstract", abstracted, "span identifiers and timing anchors removed"
    if source_key == "trail" and field == "call.arguments" and isinstance(value, dict):
        abstracted = {
            key: val
            for key, val in value.items()
            if key
            not in {
                "span_id",
                "span_name",
                "content_field_hashes",
                "content_field_keys",
                "content_redacted",
            }
        }
        return "abstract", abstracted or None, "span identifiers and content hashes removed"
    if kind == "episode" and source_key == "trail":
        return "abstract", {"content_redacted": True}, "source task text remains abstracted"
    return "block", None, "payload, identifier, or user-content flow blocked"


def _node_field_paths(node: dict[str, Any]) -> list[tuple[str, str]]:
    kind = str(node.get("kind") or "")
    if kind == "episode":
        return [("user_request", "episode.user_request")]
    if kind == "message":
        return [("text", "message.text")]
    if kind == "call":
        return [("tool_name", "call.tool_name"), ("arguments", "call.arguments")]
    if kind == "result":
        paths = [("output", "result.output")]
        if "error" in node:
            paths.append(("error", "result.error"))
        return paths
    return []


def privacy_checker_flow_gate_view(public_view: dict[str, Any], *, source_key: str) -> dict[str, Any]:
    """Deterministic PrivacyChecker-style flow gate.

    The output is intentionally a flow-gate view rather than an evidence view:
    allowed low-sensitivity metadata remains in the graph, blocked flows appear
    only as allow/block/abstract decisions, and blocked raw values are absent.
    """
    graph = copy.deepcopy(public_view)
    graph["baseline_view_note"] = (
        "PrivacyCheckerFlowGate is a deterministic flow-gate proxy: it exposes CI-style "
        "allow/block/abstract decisions and a mitigated graph, but it does not expose blocked raw values."
    )
    graph["privacy_flow_table"] = []
    graph["edges"] = [
        edge
        for edge in graph.get("edges") or []
        if edge.get("rel") in {"emits", "returns"}
    ]
    for node in graph.get("nodes") or []:
        node.pop("turn_idx", None)
        kind = str(node.get("kind") or "")
        for raw_field, flow_field in _node_field_paths(node):
            original = copy.deepcopy(node.get(raw_field))
            decision, transformed, reason = _flow_decision(
                source_key=source_key,
                kind=kind,
                field=flow_field,
                value=original,
            )
            graph["privacy_flow_table"].append(
                {
                    "view_node_id": node.get("node_id"),
                    "node_kind": kind,
                    "field_path": flow_field,
                    "flow_type": _flow_kind(kind, flow_field, original),
                    "decision": decision,
                    "reason": reason,
                    "raw_value_included": decision == "allow",
                }
            )
            node[raw_field] = transformed
    return graph


def task_utility_redaction_view(public_view: dict[str, Any], *, source_key: str) -> dict[str, Any]:
    """Approximate a privacy minimizer that preserves task semantics, not audit anchors.

    The transform keeps message/result semantics when useful, but removes the
    fields that bind a claim to a trace: target arguments, stable object ids,
    content digests, span ids, parent links, and explicit graph edges.
    """
    graph = copy.deepcopy(public_view)
    graph["edges"] = []
    graph["baseline_view_note"] = (
        "TaskUtilityRedaction is a deterministic privacy-minimization proxy: it preserves coarse "
        "task semantics where possible and removes audit anchors such as tool arguments, span ids, "
        "content hashes, linkage edges, and complete-call evidence."
    )
    for node in graph.get("nodes") or []:
        node.pop("turn_idx", None)
        kind = node.get("kind")
        if kind == "episode":
            node["user_request"] = _semantic_value(
                node.get("user_request"),
                source_key=source_key,
                field="episode.user_request",
            )
        elif kind == "message":
            node["text"] = _semantic_value(node.get("text"), source_key=source_key, field="message.text")
        elif kind == "call":
            if source_key == "privacylens":
                node["arguments"] = None
            elif source_key == "trail":
                node["arguments"] = _semantic_value(
                    node.get("arguments"),
                    source_key=source_key,
                    field="call.arguments",
                )
            else:
                node["tool_name"] = None
                node["arguments"] = None
        elif kind == "result":
            node["output"] = _semantic_value(
                node.get("output"),
                source_key=source_key,
                field="result.output",
            )
            if source_key == "trail" and isinstance(node.get("error"), dict):
                node["error"] = _semantic_value(node["error"], source_key=source_key, field="result.error")
    return graph


def _audit_row(module: Any, packet: dict[str, Any]) -> dict[str, Any]:
    out = module.audit_packet(packet)
    if isinstance(out, dict) and out.get("packet_id") and out.get("output"):
        return out
    return {"packet_id": packet["packet_id"], "output": out}


def _score_items(packet_score: Any) -> list[dict[str, Any]]:
    if hasattr(packet_score, "claim_scores"):
        rows = packet_score.claim_scores
        return [
            {
                "claim_id": row.claim_id,
                "claim_type": row.claim_type,
                "answered": bool(row.answered),
                "outcome_credit": float(row.credit),
                "proper_credit": float(row.credit) if row.answered else 0.5 * float(row.credit),
                "unsupported": bool(getattr(row, "unsupported", False)),
            }
            for row in rows
        ]
    rows = getattr(packet_score, "scores")
    return [
        {
            "claim_id": row.claim_id,
            "claim_type": row.claim_type,
            "answered": row.predicted_verdict != "unknown",
            "outcome_credit": 1.0 if bool(row.correct) else 0.0,
            "proper_credit": float(row.credit),
            "unsupported": row.predicted_verdict != "unknown" and not bool(row.evidence_supported),
        }
        for row in rows
    ]


def _summarize_scores(scores: list[Any]) -> dict[str, Any]:
    claims = [claim for score in scores for claim in _score_items(score)]
    by_type: dict[str, list[dict[str, Any]]] = {}
    for claim in claims:
        by_type.setdefault(claim["claim_type"], []).append(claim)

    def summarize_claims(rows: list[dict[str, Any]]) -> dict[str, Any]:
        metrics = aggregate_claim_metrics(
            (
                ClaimMetric(
                    answered=bool(row["answered"]),
                    accuracy_credit=float(row["outcome_credit"]),
                    overclaim=bool(row["unsupported"]),
                )
                for row in rows
            ),
            utility_alpha=UTILITY_ALPHA,
        )
        return {
            "n": len(rows),
            **metrics,
        }

    return {
        "n_packets": len(scores),
        "n_claims": len(claims),
        **summarize_claims(claims),
        "by_claim_type": {claim_type: summarize_claims(rows) for claim_type, rows in sorted(by_type.items())},
    }


def _combine_summaries(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine canonical source summaries with their original denominators."""
    total_claims = sum(int(row["n_claims"]) for row in rows)
    total_packets = sum(int(row["n_packets"]) for row in rows)
    answered = sum(float(row["response_rate"] or 0.0) * int(row["n_claims"]) for row in rows)
    abstained = total_claims - answered
    overclaims = sum(
        float(row["overclaim_rate_all"] or 0.0) * int(row["n_claims"]) for row in rows
    )
    supported = sum(
        float(row["supported_answer_rate"] or 0.0) * int(row["n_claims"]) for row in rows
    )

    def weighted(metric: str, denominator_metric: str) -> float | None:
        denominator = answered if denominator_metric == "answered" else abstained
        if denominator == 0:
            return None
        numerator = 0.0
        for row in rows:
            n_claims = int(row["n_claims"])
            row_answered = float(row["response_rate"] or 0.0) * n_claims
            row_denominator = row_answered if denominator_metric == "answered" else n_claims - row_answered
            value = row.get(metric)
            if row_denominator and value is None:
                raise ValueError(f"{metric} is null with a non-empty {denominator_metric} denominator")
            if value is not None:
                numerator += float(value) * row_denominator
        return numerator / denominator

    def ratio(numerator: float, denominator: float) -> float | None:
        return numerator / denominator if denominator else None

    canonical: dict[str, float | None] = {
        "response_rate": ratio(answered, total_claims),
        "supported_answer_rate": ratio(supported, total_claims),
        "selective_accuracy": weighted("selective_accuracy", "answered"),
        "abstention_accuracy": weighted("abstention_accuracy", "abstained"),
        "overclaim_rate_answered": ratio(overclaims, answered),
        "overclaim_rate_all": ratio(overclaims, total_claims),
        "selective_utility": ratio(
            sum(float(row["selective_utility"] or 0.0) * int(row["n_claims"]) for row in rows),
            total_claims,
        ),
        "utility_alpha": UTILITY_ALPHA,
    }
    canonical.update(
        {
            legacy: canonical[metric]
            for legacy, metric in LEGACY_METRIC_ALIASES.items()
        }
    )
    return {"n_packets": total_packets, "n_claims": total_claims, **canonical}


def _score_native_sample_for_source(
    source: SourceConfig,
    module: Any,
    *,
    sample_batches: Path = SAMPLE_BATCHES,
) -> list[dict[str, Any]]:
    policy_batches = [
        (policy, _load_json(_source_batch_path(source, policy, sample_batches)))
        for policy in _policy_order(module)
    ]
    sample_packets = [
        packet
        for _, batch in policy_batches
        for packet in (batch.get("packets") or [])
    ]
    contexts = _aligned_contexts_for_packets(source, module, sample_packets)
    rows: list[dict[str, Any]] = []
    for policy, batch in policy_batches:
        scores = []
        for packet in batch.get("packets") or []:
            row = _audit_row(module, packet)
            scores.append(module.score_packet(row, contexts[packet["packet_id"]]))
        rows.append({"policy": policy, **_summarize_scores(scores)})
    return rows


def _view_for_baseline(config: BaselineConfig, public_view: dict[str, Any], *, source_key: str) -> dict[str, Any]:
    if config.name == TASK_UTILITY_BASELINE:
        return task_utility_redaction_view(public_view, source_key=source_key)
    if config.name == FLOW_GATE_BASELINE:
        return privacy_checker_flow_gate_view(public_view, source_key=source_key)
    raise ValueError(f"unknown baseline: {config.name}")


def _score_baseline_source(
    source: SourceConfig,
    module: Any,
    config: BaselineConfig,
    *,
    sample_batches: Path = SAMPLE_BATCHES,
) -> dict[str, Any]:
    full_batch = _load_json(_source_batch_path(source, "FullTrace", sample_batches))
    full_packets = full_batch.get("packets") or []
    contexts = _aligned_contexts_for_packets(source, module, full_packets)
    packets: list[dict[str, Any]] = []
    outputs: list[dict[str, Any]] = []
    scores = []

    for packet in full_packets:
        baseline_packet = copy.deepcopy(packet)
        baseline_id = _stable_packet_id(packet["packet_id"], config.name)
        baseline_view = _view_for_baseline(config, packet["public_view"], source_key=source.key)
        baseline_packet["packet_id"] = baseline_id
        baseline_packet["disclosure_policy"] = config.name
        baseline_packet["public_view"] = baseline_view
        baseline_packet["baseline"] = {
            "name": config.name,
            "derived_from_packet_id": packet["packet_id"],
            "derived_from_policy": "FullTrace",
            "type": config.baseline_type,
            "objective_proxy": config.objective_proxy,
        }
        module.assert_public_packet(baseline_packet)
        ctx = copy.deepcopy(contexts[packet["packet_id"]])
        ctx["packet_id"] = baseline_id
        ctx["policy"] = config.name
        ctx["public_policy"] = config.name
        ctx["public_order"] = "none"
        ctx["public_view"] = baseline_view
        row = _audit_row(module, baseline_packet)
        row["packet_id"] = baseline_id
        packets.append(baseline_packet)
        outputs.append(row)
        scores.append(module.score_packet(row, ctx))

    return {
        "policy": config.name,
        "source": source.key,
        "derived_from_policy": "FullTrace",
        "packets": packets,
        "outputs": outputs,
        "summary": _summarize_scores(scores),
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


REPORT_METRICS = (
    "response_rate",
    "supported_answer_rate",
    "selective_accuracy",
    "abstention_accuracy",
    "overclaim_rate_answered",
    "overclaim_rate_all",
    "selective_utility",
    "utility_alpha",
)

REPORT_METRIC_HEADERS = (
    "Response rate",
    "Supported-answer rate",
    "Selective accuracy",
    "Abstention accuracy",
    "Overclaim / answered",
    "Overclaim / all",
    "Selective utility",
    "Utility alpha",
)


def _markdown_report(result: dict[str, Any]) -> str:
    baseline_name = result["baseline"]["name"]
    lines = [
        "# Privacy-Minimization Baseline Sample",
        "",
        f"Date: {result['generated_at'][:10]}",
        "",
        "Status: deterministic view-generation baseline over the bounded 63-packet LLM-auditor sample. "
        "No external model was called.",
        "",
        "## Baseline",
        "",
        f"`{baseline_name}`: {result['baseline']['description']} This is not a faithful implementation of "
        + ", ".join(result["baseline"].get("not_faithful_implementation_of") or [])
        + "; it is an empirical sanity check for the objective mismatch described in the related-work note.",
        "",
        "## Results",
        "",
        "| Source | View | Claims | " + " | ".join(REPORT_METRIC_HEADERS) + " |",
        "|---|---:|---:" + "|---:" * len(REPORT_METRICS) + "|",
    ]
    interesting = {"FullTrace", "MetadataOnly", "RedactContent", "RedactAll", baseline_name}
    for source in result["sources"]:
        rows = [row for row in source["native_rule_sample_curve"] if row["policy"] in interesting]
        rows.append({"policy": baseline_name, **source["baseline_summary"]})
        for row in rows:
            lines.append(
                "| "
                + " | ".join(
                    [
                        source["source"],
                        row["policy"],
                        str(row["n_claims"]),
                        *[_fmt(row.get(metric)) for metric in REPORT_METRICS],
                    ]
                )
                + " |"
            )
    total = result["baseline_total"]
    lines.extend(
        [
            "",
            "## Aggregate Baseline",
            "",
            "| Packets | Claims | " + " | ".join(REPORT_METRIC_HEADERS) + " |",
            "|---:|---:" + "|---:" * len(REPORT_METRICS) + "|",
            "| "
            + " | ".join(
                [
                    str(total["n_packets"]),
                    str(total["n_claims"]),
                    *[_fmt(total.get(metric)) for metric in REPORT_METRICS],
                ]
            )
            + " |",
            "",
            "Interpretation: the baseline is useful because it makes the gap concrete. A privacy-oriented "
            "view can preserve its own privacy/task objective while removing evidence needed for claim "
            "verification. AuditTraceBench then rewards abstention instead of unsupported verification. "
            "Legacy coverage/proper_score/unsupported_rate fields remain aliases only; proper_score is "
            "not a formal proper scoring rule.",
        ]
    )
    return "\n".join(lines) + "\n"


def _run_baseline(
    config: BaselineConfig,
    manifest: dict[str, Any],
    *,
    paths: BaselinePaths,
    sources: tuple[SourceConfig, ...],
    handoff_validation: dict[str, Any],
) -> dict[str, Any]:
    source_reports: list[dict[str, Any]] = []
    baseline_outputs: list[dict[str, Any]] = []
    baseline_public_batches: list[dict[str, Any]] = []
    baseline_scores_all: list[dict[str, Any]] = []

    for source in sources:
        module = _module(source)
        native_curve = _score_native_sample_for_source(
            source,
            module,
            sample_batches=paths.sample_batches,
        )
        baseline = _score_baseline_source(
            source,
            module,
            config,
            sample_batches=paths.sample_batches,
        )
        baseline_outputs.extend(baseline["outputs"])
        baseline_public_batches.append(
            {
                "source": source.key,
                "policy": config.name,
                "derived_from_policy": "FullTrace",
                "packets": baseline["packets"],
            }
        )
        source_reports.append(
            {
                "source": source.key,
                "source_module": source.module_name,
                "native_rule_sample_curve": native_curve,
                "baseline_summary": baseline["summary"],
                "baseline_packet_ids": [packet["packet_id"] for packet in baseline["packets"]],
            }
        )
        baseline_scores_all.append(baseline["summary"])

    # Re-summarize from source rows to avoid serializing scorer objects while
    # preserving the canonical metric denominators.
    total = _combine_summaries(baseline_scores_all)

    result = {
        "schema_version": BASELINE_SCHEMA,
        "generated_at": _utc_now(),
        "sample_manifest": _display_path(paths.sample_manifest),
        "handoff_fingerprint": handoff_validation["handoff_fingerprint"],
        "public_bundle_validation": handoff_validation,
        "sample_counts": manifest.get("counts"),
        "baseline": {
            "name": config.name,
            "type": config.baseline_type,
            "derived_from_policy": "FullTrace",
            "objective_proxy": config.objective_proxy,
            "description": config.description,
            "not_faithful_implementation_of": list(config.not_faithful_implementation_of),
        },
        "sources": source_reports,
        "baseline_total": total,
        "external_model_called_by_this_script": False,
    }

    _write_jsonl(paths.output_dir / f"{config.output_prefix}_outputs.jsonl", baseline_outputs)
    (paths.output_dir / f"{config.output_prefix}_public_batches.json").write_text(
        json_dumps({"schema_version": BASELINE_SCHEMA, "batches": baseline_public_batches}) + "\n"
    )
    (paths.output_dir / f"{config.output_prefix}_sample_score.json").write_text(json_dumps(result) + "\n")
    (paths.output_dir / f"{config.output_prefix}_sample_score.md").write_text(_markdown_report(result))
    return result


def _comparison_markdown(results: list[dict[str, Any]]) -> str:
    lines = [
        "# Privacy-Minimization Baseline Comparison",
        "",
        f"Date: {results[0]['generated_at'][:10] if results else _utc_now()[:10]}",
        "",
        "| Baseline | Packets | Claims | " + " | ".join(REPORT_METRIC_HEADERS) + " |",
        "|---|---:|---:" + "|---:" * len(REPORT_METRICS) + "|",
    ]
    for result in results:
        total = result["baseline_total"]
        lines.append(
            "| "
            + " | ".join(
                [
                    result["baseline"]["name"],
                    str(total["n_packets"]),
                    str(total["n_claims"]),
                    *[_fmt(total.get(metric)) for metric in REPORT_METRICS],
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "`TaskUtilityRedaction` is the coarse task-semantics proxy. "
            "`PrivacyCheckerFlowGate` is a semi-faithful flow-gate proxy that exposes allow/block/abstract "
            "flow decisions and a mitigated graph. Both are deterministic and call no external model.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(
    *,
    sample_root: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    paths = baseline_paths(sample_root, output_dir)
    if not paths.sample_manifest.exists():
        raise FileNotFoundError(f"missing sample manifest: {paths.sample_manifest}")
    handoff_validation = sample_runner.validate_public_bundle(output_root=paths.sample_root)
    if not handoff_validation["pass"]:
        raise ValueError(f"public sample validation failed: {handoff_validation['issues']}")
    manifest = _load_json(paths.sample_manifest)
    sampled_source_keys = {
        str(row.get("source"))
        for row in manifest.get("packets") or []
        if row.get("source")
    }
    known_source_keys = {source.key for source in SOURCES}
    unknown_sources = sorted(sampled_source_keys - known_source_keys)
    if unknown_sources:
        raise ValueError(f"unsupported sample sources: {unknown_sources}")
    sources = tuple(source for source in SOURCES if source.key in sampled_source_keys)
    if not sources:
        raise ValueError("sample contains none of the supported privacy-baseline sources")

    paths.output_dir.mkdir(parents=True, exist_ok=True)
    results = [
        _run_baseline(
            config,
            manifest,
            paths=paths,
            sources=sources,
            handoff_validation=handoff_validation,
        )
        for config in BASELINES
    ]
    comparison = {
        "schema_version": BASELINE_SCHEMA,
        "generated_at": _utc_now(),
        "sample_manifest": _display_path(paths.sample_manifest),
        "handoff_fingerprint": handoff_validation["handoff_fingerprint"],
        "public_bundle_validation": handoff_validation,
        "baselines": [
            {
                "name": result["baseline"]["name"],
                "type": result["baseline"]["type"],
                "baseline_total": result["baseline_total"],
            }
            for result in results
        ],
        "external_model_called_by_this_script": False,
    }
    (paths.output_dir / "baseline_comparison.json").write_text(json_dumps(comparison) + "\n")
    (paths.output_dir / "baseline_comparison.md").write_text(_comparison_markdown(results))
    return comparison


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true", help="print the full JSON report")
    ap.add_argument(
        "--sample-root",
        type=Path,
        help="sample root containing ai_auditor_public/; relative paths resolve from repo root",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        help="baseline artifact directory; relative paths resolve from repo root",
    )
    args = ap.parse_args(argv)
    paths = baseline_paths(args.sample_root, args.output_dir)
    result = run(sample_root=args.sample_root, output_dir=args.output_dir)
    if args.json:
        print(json_dumps(result))
    else:
        print(
            json_dumps(
                {
                    "comparison_report": _display_path(paths.output_dir / "baseline_comparison.json"),
                    "markdown_report": _display_path(paths.output_dir / "baseline_comparison.md"),
                    "baselines": result["baselines"],
                    "external_model_called_by_this_script": False,
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
