#!/usr/bin/env python3
"""Build Markdown and LaTeX paper tables from scenario-first artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.check_real_auditor_private_contexts import (  # noqa: E402
    build_report as build_private_context_availability,
)
from experiments.verify_real_auditor_replicate_analysis import (  # noqa: E402
    ReplicateAnalysisVerificationError,
    verify_real_auditor_execution_audit,
    verify_real_auditor_replicate_analysis,
)

HISTORICAL_REAL_AUDITOR_SCORE = (
    ROOT
    / "artifacts/scenario_first/llm_auditor_sample/claude_auditor_outputs/"
    / "sample_score.current_full_rerun.json"
)
HISTORICAL_REAL_AUDITOR_SAMPLE = ROOT / "artifacts/scenario_first/llm_auditor_sample"
HISTORICAL_PRIVACY_BASELINES = (
    ROOT
    / "artifacts/scenario_first/privacy_minimization_baselines/baseline_comparison.json"
)
COUNTERFACTUAL_MANIFEST = (
    ROOT
    / "artifacts/scenario_first_counterfactual/v0.2_materialized/aggregate_manifest.json"
)
COUNTERFACTUAL_MODEL_AUDITOR_SCORE = (
    ROOT
    / "artifacts/scenario_first_counterfactual/model_auditor_sample_v0.1/scores/"
    "codex_gpt-5.6-sol_ultra_r02_score.json"
)
COUNTERFACTUAL_MODEL_AUDITOR_SCORE_SHA256 = (
    "7011bf5c31912e0cb814a7b9de176a0f592b8596f468ec9cd91ceffa05d56193"
)
COUNTERFACTUAL_MODEL_AUDITOR_SCORE_SCHEMA = (
    "scenario_first.counterfactual.model_auditor.score_report.v0.2"
)
EVIDENCE_AXIS_ANALYSIS = (
    ROOT / "artifacts/scenario_first/evidence_axis_resolution/analysis.json"
)
REAL_AUDITOR_REPLICATE_ANALYSIS = (
    ROOT
    / "artifacts/scenario_first/real_auditor_replicates/analysis/wave1/analysis.json"
)
REAL_AUDITOR_REPLICATE_INPUT_MANIFEST = (
    ROOT / "artifacts/scenario_first/real_auditor_replicates/input_manifest.json"
)
REAL_AUDITOR_REPLICATE_EXECUTION_AUDIT = (
    ROOT
    / "artifacts/scenario_first/real_auditor_replicates/analysis/"
    "execution_audit/execution_audit.json"
)
PUBLIC_FIREWALL_SCHEMA_VERSION = "scenario_first_public_firewall_v2.2"

POLICIES = [
    "FullTrace",
    "MetadataOnly",
    "HashIdentity",
    "CommitmentContent",
    "PointerContent",
    "RedactContent",
    "RedactAll",
]

DISCLOSURE_ORDER_LOW_TO_HIGH = [
    "RedactAll",
    "RedactContent",
    "PointerContent",
    "CommitmentContent",
    "HashIdentity",
    "MetadataOnly",
    "FullTrace",
]

POLICY_ALIASES = {
    "FullTrace": "FT",
    "MetadataOnly": "MO",
    "HashIdentity": "HI",
    "CommitmentContent": "CC",
    "PointerContent": "PC",
    "RedactContent": "RC",
    "RedactAll": "RA",
}

SOURCE_LABELS = {
    "tau_airline": "tau airline",
    "tau_non_airline": "tau retail/telecom",
    "privacylens": "PrivacyLens",
    "trail": "TRAIL",
    "excytin": "ExCyTIn",
    "mantra": "MANTRA",
    "tau airline transactional support": "tau airline",
    "PrivacyLens privacy flow": "PrivacyLens",
    "TRAIL OpenTelemetry reliability": "TRAIL",
}

CANONICAL_METRICS = (
    "response_rate",
    "supported_answer_rate",
    "selective_accuracy",
    "abstention_accuracy",
    "overclaim_rate_answered",
    "overclaim_rate_all",
    "selective_utility",
    "utility_alpha",
)

CANONICAL_METRIC_HEADERS = (
    "Response rate",
    "Supported-answer rate",
    "Selective accuracy",
    "Abstention accuracy",
    "Overclaim rate (answered)",
    "Overclaim rate (all)",
    "Selective utility",
    "Utility alpha",
)

LEGACY_METRIC_FALLBACKS = {
    "response_rate": "coverage",
    "overclaim_rate_all": "unsupported_rate",
    "selective_utility": "proper_score",
}

CANONICAL_METRIC_NOTE = (
    "Columns use the canonical scenario-first metric schema. Legacy artifact fields are "
    "compatibility inputs only: coverage aliases response_rate, proper_score aliases "
    "selective_utility, and unsupported_rate aliases overclaim_rate_all. The legacy "
    "proper_score name is not a formal proper scoring rule. Empty denominators remain null "
    "(rendered as n/a), never zero; utility_alpha is a parameter rather than a ratio."
)

COMPARISON_METRICS = (
    "response_rate",
    "supported_answer_rate",
    "selective_utility",
    "overclaim_rate_all",
)

COMPARISON_METRIC_HEADERS = (
    "Response rate",
    "Supported-answer rate",
    "Selective utility",
    "Overclaim rate (all)",
)

REPLICATE_ANALYSIS_SCHEMA_VERSION = (
    "scenario_first_real_auditor_replicates_analysis_v0.2"
)
REPLICATE_PREREGISTRATION_ID = "real-auditor-replicates-2026-07-12-v2"
REPLICATE_EXPECTED_UNITS = 30
REPLICATE_EXPECTED_CLAIMS = 125
REPLICATE_EXPECTED_SOURCE_UNITS = {
    "tau_airline": 12,
    "privacylens": 9,
    "trail": 9,
}
REPLICATE_EXPECTED_POLICIES = [
    "FullTrace",
    "MetadataOnly",
    "RedactAll",
    "QueryAware<MetadataOnly>",
]
REPLICATE_MODEL_CONFIGS = {
    "claude-opus-4-8": {
        "effort": "max",
        "harness": "claude",
        "cli_version": "2.1.157 (Claude Code)",
        "harness_sha256": (
            "3ce9a4d945ffc2dc22774a10efadba5169927ab7ee989f53cf73a715a2e2718c"
        ),
        "artifact_groups": ["r02", "r03"],
        "fixed": ["r02", "r03"],
        "query_aware_aep": ["aep-r02", "aep-r03"],
    },
    "gpt-5.6-sol": {
        "effort": "ultra",
        "harness": "codex",
        "cli_version": "codex-cli 0.144.1",
        "harness_sha256": (
            "378e33a2741e68e2454c7ca2d2ec7cde4a5c1e192a3e6b46fe266ec49ce07aa0"
        ),
        "artifact_groups": ["r01", "r02"],
        "fixed": ["r01", "r02"],
        "query_aware_aep": ["aep-r01", "aep-r02"],
    },
}
REPLICATE_FIXED_HANDOFF_FINGERPRINT = (
    "4c85464527d9562fa38824886f40c766467f5b57b01f40fb4690cd70113972ef"
)
REPLICATE_AEP_HANDOFF_FINGERPRINT = (
    "078d7af00a5e566e214181a8a4cf6761020acf3e2c79f746a2a3dd4d9a26243c"
)
REPLICATE_INPUT_MANIFEST_LOCK = {
    "path": "artifacts/scenario_first/real_auditor_replicates/input_manifest.json",
    "sha256": "bb6b1fca451c3e5f98068ee504be905e03739b6f86793612cf5713c141380884",
    "provenance_lock_sha256": (
        "2179a61d380fab35214a94d824310068989683b2e287798fbf273f914a35d3ee"
    ),
    "provenance_file_count": 63,
}
REPLICATE_INDEPENDENCE_STATEMENT = (
    "The primary unit is the natural source cluster. Fixed and query-aware condition "
    "replicates are independently executed stochastic measurements; matching rNN suffixes "
    "are operational artifact groups, not matched seeds or statistical pairs."
)
REPLICATE_CONTRAST_ESTIMAND = (
    "mean QueryAwareAEP condition-replicate marginal minus mean MetadataOnly "
    "condition-replicate marginal"
)
REPLICATE_CONTRAST_DIRECTION = (
    "positive favors QueryAwareAEP for response, support, and utility; "
    "negative favors QueryAwareAEP for overclaim"
)
REPLICATE_TWO_STAGE_METHOD = (
    "independent-condition two-stage percentile bootstrap: target and reference replicate "
    "ids and within-source whole-cluster draws are resampled in independent streams"
)
REPLICATE_BOOTSTRAP_LOCK = {
    "seed": 20260712,
    "n_resamples": 10_000,
    "confidence": 0.95,
    "condition_replicate_marginals": (
        "whole-cluster resampling within source with equal source weight, separately for each "
        "condition replicate"
    ),
    "across_condition_marginals": (
        "replicate ids are resampled within one condition, with a whole-cluster draw shared "
        "only across selected replicates of that same condition"
    ),
    "primary_contrast": (
        "target and reference replicate ids and within-source whole-cluster draws are "
        "resampled in independent streams; no rNN/aep-rNN pairing is used"
    ),
    "caveat": (
        "With two replicates per model, stochastic SD/range and two-stage intervals are "
        "descriptive stability summaries, not a powered model-comparison test."
    ),
}
REPLICATE_PRIVACY_BOUNDARY = {
    "private_contexts_loaded_after_public_and_provenance_validation": True,
    "per_claim_rows_serialized": False,
    "per_cluster_rows_serialized": False,
    "packet_or_claim_ids_serialized": False,
    "private_witness_or_context_values_serialized": False,
    "external_model_called_by_analyzer": False,
}
REPLICATE_TABLE_KEYS = ("real_auditor_replicate_aggregate",)
PAPER_TABLE_MANIFEST_NAME = "paper_tables_manifest.json"
PAPER_TABLE_OWNED_SUFFIXES = frozenset({".json", ".md", ".tex"})
REPLICATE_INTERPRETATION_LOCK = {
    "analysis_scope": "frozen complete preregistered wave1 aggregate only",
    "independent_unit": "natural source cluster",
    "n_independent_clusters_per_condition": REPLICATE_EXPECTED_UNITS,
    "condition_replicates_per_model": {
        "QueryAwareAEP": 2,
        "MetadataOnly": 2,
    },
    "model_pooling": "none; each exact model is reported separately",
    "replicate_pairing": (
        "none; matching rNN/aep-rNN suffixes are operational artifact groups, not pairs"
    ),
    "interval": "independent-condition two-stage percentile bootstrap",
    "partial_results": "rejected",
    "row_count_warning": (
        "480 underlying model-policy cluster rows are repeated measurements, not n"
    ),
    "inference_scope": (
        "descriptive replicate stability; no powered model-comparison claim"
    ),
    "execution_status": "completed_with_documented_execution_deviation",
    "attempt_accounting": "auditable lower bound 38; upper bound unknown",
    "hard_ceiling_compliance": "not auditable",
    "prohibited_characterization": "zero-deviation preregistered confirmation",
}

PAIRED_VS_FIXED_SCHEMA_VERSION = "scenario_first_aep_paired_vs_fixed_v0.1"
PAIRED_EXPECTED_UNITS = 30
PAIRED_EXPECTED_SOURCE_UNITS = {
    "tau_airline": 12,
    "privacylens": 9,
    "trail": 9,
}
PAIRED_BOOTSTRAP = {
    "n_resamples": 10_000,
    "confidence": 0.95,
    "seed": 20260712,
}
PAIRED_BOOTSTRAP_METHOD = "percentile bootstrap of paired whole clusters within source"
PAIRED_ESTIMAND = (
    "equal-source mean of within-source whole-cluster paired differences; "
    "claim outcomes are aligned within each unit before cluster aggregation"
)
PAIRED_DIRECTION = {
    "definition": "delta = QueryAwareAEP minus MetadataOnly",
    "positive_favors_query_aware": [
        "response_rate",
        "supported_answer_rate",
        "selective_utility",
    ],
    "negative_favors_query_aware": ["overclaim_rate_all"],
}


@dataclass(frozen=True)
class Table:
    key: str
    title: str
    headers: list[str]
    rows: list[list[str]]
    note: str = ""
    latex_alignment: str | None = None


def _load_json(path: Path) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise SystemExit(f"missing required artifact: {path}") from exc
    if not isinstance(doc, dict):
        raise SystemExit(f"expected JSON object in {path}")
    return doc


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def _completed_score_candidate(score_path: Path, sample_dir: Path) -> tuple[int, int] | None:
    if not score_path.is_file():
        return None
    score = _load_json(score_path)
    expected = score.get("n_sample_packets")
    received = score.get("n_sample_packet_outputs_received")
    scored = score.get("n_sample_packets_scored")
    if not score.get("pass") or not isinstance(expected, int):
        return None
    if received != expected or scored != expected:
        return None
    manifest_path = sample_dir / "ai_auditor_public/manifest.json"
    if not manifest_path.is_file():
        return None
    counts = _load_json(manifest_path).get("counts") or {}
    units = counts.get("unique_case_task_units", counts.get("unique_case_units"))
    if not isinstance(units, int):
        # The v0.1 manifest predates the explicit unit count; seven paired
        # policy views per case are part of that frozen sample contract.
        units = expected // len(POLICIES)
    decisions = counts.get("paired_claim_view_decisions", 0)
    return units, int(decisions) if isinstance(decisions, int) else 0


def _select_real_auditor_score(
    candidates: list[tuple[Path, Path]] | None = None,
) -> Path:
    if candidates is None:
        candidates = [(HISTORICAL_REAL_AUDITOR_SCORE, HISTORICAL_REAL_AUDITOR_SAMPLE)]
        candidates.extend(
            (score_path, score_path.parent)
            for score_path in sorted(
                (ROOT / "artifacts/scenario_first/llm_auditor_sample_scaled").glob(
                    "*/sample_score.json"
                )
            )
        )
    ranked = [
        (rank, score_path)
        for score_path, sample_dir in candidates
        if (rank := _completed_score_candidate(score_path, sample_dir)) is not None
    ]
    if not ranked:
        raise FileNotFoundError("no completed score-pass real-auditor sample is available")
    return max(ranked, key=lambda item: item[0])[1]


def _completed_privacy_candidate(path: Path) -> tuple[int, int] | None:
    if not path.is_file():
        return None
    comparison = _load_json(path)
    if not (comparison.get("public_bundle_validation") or {}).get("pass"):
        return None
    totals = [
        row.get("baseline_total") or {}
        for row in comparison.get("baselines") or []
        if isinstance(row, dict)
    ]
    counts = {
        (row.get("n_packets"), row.get("n_claims"))
        for row in totals
        if isinstance(row.get("n_packets"), int)
        and isinstance(row.get("n_claims"), int)
    }
    if len(totals) < 2 or len(counts) != 1:
        return None
    packets, claims = next(iter(counts))
    return int(packets), int(claims)


def _select_privacy_baseline_comparison(candidates: list[Path] | None = None) -> Path:
    if candidates is None:
        candidates = [HISTORICAL_PRIVACY_BASELINES]
        candidates.extend(
            sorted(
                (ROOT / "artifacts/scenario_first/privacy_minimization_baselines_scaled").glob(
                    "*/baseline_comparison.json"
                )
            )
        )
    ranked = [
        (rank, path)
        for path in candidates
        if (rank := _completed_privacy_candidate(path)) is not None
    ]
    if not ranked:
        raise FileNotFoundError("no complete privacy-baseline comparison is available")
    return max(ranked, key=lambda item: item[0])[1]


def _fmt_int(value: Any) -> str:
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _as_float(value: Any) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return None


def _fmt_float(value: Any) -> str:
    numeric = _as_float(value)
    if numeric is not None:
        return f"{numeric:.3f}"
    return "n/a"


def _fmt_interval(interval: dict[str, Any] | None) -> str:
    if not interval:
        return "n/a"
    estimate = _as_float(interval.get("estimate"))
    lower = _as_float(interval.get("lower"))
    upper = _as_float(interval.get("upper"))
    if estimate is None:
        return "n/a"
    if lower is None or upper is None:
        return f"{estimate:.3f}"
    return f"{estimate:.3f} [{lower:.3f}, {upper:.3f}]"


def _fmt_share(count: int, total: int) -> str:
    if total <= 0:
        return "n/a"
    return f"{count / total:.3f}"


def _known_claim_count(row: dict[str, Any]) -> int | None:
    for key in ("n", "n_claims"):
        value = row.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
    return None


def _has_empty_denominator(row: dict[str, Any], metric: str) -> bool:
    if metric == "utility_alpha":
        return False

    claim_count = _known_claim_count(row)
    if claim_count == 0:
        return True

    if metric in {"selective_accuracy", "overclaim_rate_answered"}:
        return _metric_value(row, "response_rate") == 0.0
    if metric == "abstention_accuracy":
        return _metric_value(row, "response_rate") == 1.0
    return False


def _metric_value(row: dict[str, Any] | None, metric: str) -> float | None:
    if not row:
        return None

    if _has_empty_denominator(row, metric):
        return None

    # Presence matters: a canonical null records an empty denominator and must
    # not be replaced by a stale numeric legacy alias.
    if metric in row:
        return _as_float(row[metric])

    legacy_metric = LEGACY_METRIC_FALLBACKS.get(metric)
    if legacy_metric is not None and legacy_metric in row:
        return _as_float(row[legacy_metric])

    if metric == "supported_answer_rate":
        response_rate = _metric_value(row, "response_rate")
        overclaim_rate_all = _metric_value(row, "overclaim_rate_all")
        if response_rate is not None and overclaim_rate_all is not None:
            return response_rate - overclaim_rate_all

    if metric == "overclaim_rate_answered":
        response_rate = _metric_value(row, "response_rate")
        overclaim_rate_all = _metric_value(row, "overclaim_rate_all")
        if (
            response_rate is not None
            and response_rate > 0.0
            and overclaim_rate_all is not None
        ):
            return overclaim_rate_all / response_rate

    return None


def _canonical_metrics(row: dict[str, Any] | None) -> dict[str, float | None]:
    return {metric: _metric_value(row, metric) for metric in CANONICAL_METRICS}


def _metric_cells(row: dict[str, Any] | None) -> list[str]:
    metrics = _canonical_metrics(row)
    return [_fmt_float(metrics[metric]) for metric in CANONICAL_METRICS]


def _privacy_baseline_metrics(row: dict[str, Any] | None) -> dict[str, float | None]:
    """Normalize v0.1 baseline rows whose unsupported rate used answered claims.

    Scenario-first legacy summaries use ``unsupported_rate`` as an alias of
    overclaim_rate_all. The older privacy-baseline artifact predates that
    contract and used answered claims as its denominator, so it needs an
    explicit source-specific conversion rather than the generic fallback.
    """
    if not row:
        return _canonical_metrics(row)
    if any(
        metric in row
        for metric in (
            "response_rate",
            "supported_answer_rate",
            "overclaim_rate_answered",
            "overclaim_rate_all",
            "selective_utility",
            "utility_alpha",
        )
    ):
        return _canonical_metrics(row)

    response_rate = _as_float(row.get("coverage"))
    overclaim_rate_answered = _as_float(row.get("unsupported_rate"))
    overclaim_rate_all = (
        response_rate * overclaim_rate_answered
        if response_rate is not None and overclaim_rate_answered is not None
        else None
    )
    supported_answer_rate = (
        response_rate - overclaim_rate_all
        if response_rate is not None and overclaim_rate_all is not None
        else None
    )
    return {
        "response_rate": response_rate,
        "supported_answer_rate": supported_answer_rate,
        "selective_accuracy": _as_float(row.get("selective_accuracy")),
        "abstention_accuracy": _as_float(row.get("abstention_accuracy")),
        "overclaim_rate_answered": (
            None if response_rate == 0.0 else overclaim_rate_answered
        ),
        "overclaim_rate_all": overclaim_rate_all,
        "selective_utility": _as_float(row.get("proper_score")),
        "utility_alpha": None,
    }


def _row_by_policy(curve: dict[str, Any], policy: str) -> dict[str, Any] | None:
    for row in curve.get("disclosure_curve") or []:
        if isinstance(row, dict) and row.get("policy") == policy:
            return row
    return None


def _claim_count(row: dict[str, Any] | None) -> int:
    if not row:
        return 0
    return _known_claim_count(row) or 0


def _source_label(value: str) -> str:
    return SOURCE_LABELS.get(value, value)


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    align = ["---"] + ["---:" for _ in headers[1:]]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _latex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in value)


def _short_policies(policies: list[str]) -> str:
    if not policies:
        return "none"
    return ", ".join(POLICY_ALIASES.get(policy, policy) for policy in policies)


def _walk_claim_types(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        claim_type = obj.get("claim_type")
        if isinstance(claim_type, str) and claim_type:
            out.add(claim_type)
        for value in obj.values():
            _walk_claim_types(value, out)
    elif isinstance(obj, list):
        for value in obj:
            _walk_claim_types(value, out)


def _claim_types_from_cases(curve_path: Path) -> list[str]:
    cases_path = curve_path.parent / "scenario_cases.json"
    if not cases_path.exists():
        return []
    claim_types: set[str] = set()
    _walk_claim_types(_load_json(cases_path), claim_types)
    return sorted(claim_types)


def _latex_table(table: Table) -> str:
    alignment = table.latex_alignment or ("l" + "r" * (len(table.headers) - 1))
    label = table.key.replace("_", "-")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{_latex_escape(table.title)}}}",
        rf"\label{{tab:{label}}}",
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        " & ".join(_latex_escape(header) for header in table.headers) + r" \\",
        r"\midrule",
    ]
    for row in table.rows:
        lines.append(" & ".join(_latex_escape(cell) for cell in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    if table.note:
        lines.extend(
            [
                r"\vspace{0.4em}",
                rf"\parbox{{\linewidth}}{{\footnotesize {_latex_escape(table.note)}}}",
            ]
        )
    lines.extend([r"\end{table}", ""])
    return "\n".join(lines)


def _render_markdown(table: Table, source_fingerprint: str) -> str:
    lines = [
        f"# {table.title}",
        "",
        f"Source snapshot: `{source_fingerprint}`",
        "",
        _markdown_table(table.headers, table.rows),
    ]
    if table.note:
        lines.extend(["", table.note])
    return "\n".join(lines) + "\n"


def _build_benchmark_core(summary: dict[str, Any]) -> Table:
    rows = []
    for row in summary.get("rows") or []:
        rows.append(
            [
                str(row.get("scenario_family", "")),
                str(row.get("source", "")),
                str(row.get("scale", "")),
                _fmt_int(row.get("claims", "")),
                _fmt_int(row.get("packets", "")),
                str(row.get("status", "")),
            ]
        )
    totals = summary.get("totals") or {}
    note = (
        f"Total: {totals.get('sources', 'n/a')} source/scenario rows, "
        f"{totals.get('claims', 'n/a')} claims, {totals.get('packets', 'n/a')} packets."
    )
    return Table(
        key="benchmark_core",
        title="Benchmark Core",
        headers=["Scenario family", "Source", "Scale", "Claims", "Packets", "Status"],
        rows=rows,
        note=note,
        latex_alignment="lllrrl",
    )


def _build_native_curves(summary: dict[str, Any]) -> Table:
    rows = []
    for row in summary.get("rows") or []:
        curve_path = ROOT / str(row.get("curve_path", ""))
        curve = _load_json(curve_path)
        for policy in POLICIES:
            rows.append(
                [str(row.get("source", "")), policy]
                + _metric_cells(_row_by_policy(curve, policy))
            )
    return Table(
        key="native_disclosure_curves",
        title="Native Deterministic Disclosure Curves",
        headers=["Source", "Policy", *CANONICAL_METRIC_HEADERS],
        rows=rows,
        note=(
            "Metrics come from deterministic rule-auditor contract checks. "
            f"{CANONICAL_METRIC_NOTE}"
        ),
        latex_alignment="ll" + "r" * len(CANONICAL_METRICS),
    )


def _claim_family_metrics(
    curve: dict[str, Any],
    curve_path: Path,
) -> tuple[list[dict[str, Any]], bool]:
    claim_types: set[str] = set()
    for policy_row in curve.get("disclosure_curve") or []:
        if not isinstance(policy_row, dict):
            continue
        by_claim_type = policy_row.get("by_claim_type") or {}
        if isinstance(by_claim_type, dict):
            claim_types.update(str(key) for key in by_claim_type)

    aggregate_fallback = False
    if not claim_types:
        claim_types.update(_claim_types_from_cases(curve_path))
        aggregate_fallback = True
    if not claim_types:
        claim_types.add("source_aggregate")
        aggregate_fallback = True
    if aggregate_fallback and len(claim_types) != 1:
        raise ValueError(
            f"{curve_path}: source-level metrics cannot identify multiple template thresholds"
        )

    rows = []
    for claim_type in sorted(claim_types):
        policy_metrics: dict[str, dict[str, Any]] = {}
        aggregate_zero_overclaim_policies = []
        for policy in POLICIES:
            policy_row = _row_by_policy(curve, policy) or {}
            by_claim_type = policy_row.get("by_claim_type") or {}
            claim_metric = by_claim_type.get(claim_type) if isinstance(by_claim_type, dict) else None
            if isinstance(claim_metric, dict):
                normalized = dict(claim_metric)
                # Some legacy curves (TRAIL) omit subgroup overclaim metrics.
                # Exactly zero overclaims in the encompassing policy population
                # implies zero in each subgroup. A nonzero or unknown aggregate
                # cannot supply a subgroup value; explicit nulls remain unknown.
                if (
                    not any(
                        key in normalized
                        for key in (
                            "supported_answer_rate",
                            "overclaim_rate_all",
                            "unsupported_rate",
                        )
                    )
                    and _metric_value(policy_row, "overclaim_rate_all") == 0.0
                    and _claim_count(normalized) > 0
                ):
                    normalized["overclaim_rate_all"] = 0.0
                    aggregate_zero_overclaim_policies.append(policy)
                policy_metrics[policy] = normalized
            elif aggregate_fallback:
                policy_metrics[policy] = policy_row
            else:
                policy_metrics[policy] = {}

        full_support_views = []
        partial_support_views = []
        n_claims = _claim_count(policy_metrics.get("FullTrace"))
        if n_claims <= 0:
            raise ValueError(f"{curve_path}: {claim_type}: missing positive FullTrace claim count")
        for policy in DISCLOSURE_ORDER_LOW_TO_HIGH:
            support_rate = _metric_value(policy_metrics.get(policy), "supported_answer_rate")
            if support_rate is None or not math.isfinite(support_rate):
                raise ValueError(
                    f"{curve_path}: {claim_type}/{policy}: supported_answer_rate is missing "
                    "or non-finite; cannot classify the template's minimal full-support view"
                )
            if not 0.0 <= support_rate <= 1.0:
                raise ValueError(f"{curve_path}: {claim_type}/{policy}: invalid support rate")
            if _claim_count(policy_metrics.get(policy)) != n_claims:
                raise ValueError(f"{curve_path}: {claim_type}/{policy}: claim count mismatch")
            if support_rate >= 1.0 - 1e-9:
                full_support_views.append(policy)
            elif support_rate > 1e-9:
                partial_support_views.append(policy)

        fulltrace = policy_metrics.get("FullTrace")
        redact_all = policy_metrics.get("RedactAll")
        rows.append(
            {
                "claim_type": claim_type,
                "n_claims": _claim_count(fulltrace),
                "minimal_full_support_view": full_support_views[0] if full_support_views else "none",
                "full_support_views": full_support_views,
                "partial_support_views": partial_support_views,
                "fulltrace_supported_answer_rate": _metric_value(
                    fulltrace, "supported_answer_rate"
                ),
                "redact_all_supported_answer_rate": _metric_value(
                    redact_all, "supported_answer_rate"
                ),
                "aggregate_fallback": aggregate_fallback,
                "aggregate_zero_overclaim_policies": aggregate_zero_overclaim_policies,
                "policy_metrics": {
                    policy: {
                        **_canonical_metrics(policy_metrics.get(policy)),
                        "n_claims": _claim_count(policy_metrics.get(policy)),
                    }
                    for policy in POLICIES
                },
            }
        )
    return rows, aggregate_fallback


def _build_minimal_view_analysis(summary: dict[str, Any]) -> tuple[Table, Table, dict[str, Any]]:
    analysis_rows: list[dict[str, Any]] = []
    for source_row in summary.get("rows") or []:
        curve_path = ROOT / str(source_row.get("curve_path", ""))
        curve = _load_json(curve_path)
        claim_rows, _aggregate_fallback = _claim_family_metrics(curve, curve_path)
        if sum(row["n_claims"] for row in claim_rows) != source_row.get("claims"):
            raise ValueError(f"{curve_path}: template claim counts differ from benchmark summary")
        for claim_row in claim_rows:
            analysis_rows.append(
                {
                    "source": str(source_row.get("source", "")),
                    "scenario_family": str(source_row.get("scenario_family", "")),
                    **claim_row,
                }
            )

    total_claims = sum(row["n_claims"] for row in analysis_rows)
    distribution_rows = []
    for policy in DISCLOSURE_ORDER_LOW_TO_HIGH + ["none"]:
        matching = [row for row in analysis_rows if row["minimal_full_support_view"] == policy]
        if not matching:
            continue
        claim_count = sum(row["n_claims"] for row in matching)
        distribution_rows.append(
            {
                "minimal_full_support_view": policy,
                "claim_families": len(matching),
                "claims": claim_count,
                "claim_share": claim_count / total_claims if total_claims else None,
            }
        )

    detail_table = Table(
        key="minimal_auditable_views",
        title="Minimal Auditable Views by Concrete Claim Template",
        headers=[
            "Source",
            "Claim family",
            "Claims",
            "Min full-support view",
            "Full-support views",
            "Partial views",
        ],
        rows=[
            [
                row["source"],
                row["claim_type"],
                _fmt_int(row["n_claims"]),
                row["minimal_full_support_view"],
                _short_policies(row["full_support_views"]),
                _short_policies(row["partial_support_views"]),
            ]
            for row in analysis_rows
        ],
        note=(
            "Policy aliases: RA=RedactAll, RC=RedactContent, PC=PointerContent, "
            "CC=CommitmentContent, HI=HashIdentity, MO=MetadataOnly, FT=FullTrace. "
            "A fully supported view has supported_answer_rate=1.0. The minimum is the first "
            "such view in the benchmark reporting order RA->RC->PC->CC->HI->MO->FT; "
            "intermediate views are multi-axis, so all fully and partially supporting views "
            "are listed. Rows with source-level fallback are marked in "
            "minimal_view_analysis.json when a curve lacks by-claim-type metrics."
        ),
        latex_alignment="llrlll",
    )
    distribution_table = Table(
        key="minimal_view_distribution",
        title="First view supporting all claims in each template, in reporting order.",
        headers=["First supporting view", "Templates", "Claims", "Claim share"],
        rows=[
            [
                row["minimal_full_support_view"],
                _fmt_int(row["claim_families"]),
                _fmt_int(row["claims"]),
                _fmt_share(row["claims"], total_claims),
            ]
            for row in distribution_rows
        ],
        note=(
            "Each template is assigned to the first reporting-order view with support for all "
            "its claims. Claim counts describe template membership; individual claims may "
            "already be supported by earlier views."
        ),
        latex_alignment="lrrr",
    )
    analysis = {
        "definitions": {
            "minimal_full_support_view": (
                "first view with concrete-template supported_answer_rate 1.0 in "
                "disclosure_order_low_to_high"
            ),
            "partial_support_view": (
                "view with concrete-template supported_answer_rate strictly between 0 and 1"
            ),
            "canonical_metrics": list(CANONICAL_METRICS),
            "legacy_subgroup_normalization": (
                "When subgroup support and overclaim fields are absent, exactly zero "
                "aggregate overclaims implies zero subgroup overclaims; supported-answer "
                "rate is then response_rate minus overclaim_rate_all. Affected policies "
                "are recorded per template. Unknown support fails classification."
            ),
            "disclosure_order_low_to_high": DISCLOSURE_ORDER_LOW_TO_HIGH,
            "policy_aliases": POLICY_ALIASES,
            "caveat": (
                "Intermediate views are multi-axis benchmark disclosure forms rather than a "
                "single legally calibrated privacy hierarchy."
            ),
        },
        "rows": analysis_rows,
        "distribution": distribution_rows,
        "totals": {
            "claim_families": len(analysis_rows),
            "claims": total_claims,
        },
    }
    return detail_table, distribution_table, analysis


def _build_real_auditor(score: dict[str, Any]) -> Table:
    rows = []
    for source in score.get("sources") or []:
        label = _source_label(str(source.get("source_label") or source.get("source") or ""))
        for policy in POLICIES:
            rows.append([label, policy] + _metric_cells(_row_by_policy(source, policy)))
    note = (
        f"Sample: {score.get('n_sample_packets_scored', 'n/a')}/"
        f"{score.get('n_sample_packets', 'n/a')} packets scored; "
        f"issues={len(score.get('issues') or [])}; pass={score.get('pass')}. "
        f"{CANONICAL_METRIC_NOTE}"
    )
    return Table(
        key="real_auditor_sample",
        title="Bounded Real LLM Auditor Sample",
        headers=["Source", "Policy", *CANONICAL_METRIC_HEADERS],
        rows=rows,
        note=note,
        latex_alignment="ll" + "r" * len(CANONICAL_METRICS),
    )


def _policy_intervals(score: dict[str, Any], policy: str) -> dict[str, dict[str, Any]]:
    intervals = (
        (score.get("cluster_uncertainty") or {}).get("by_policy") or {}
    ).get(policy) or {}
    if all(isinstance(intervals.get(metric), dict) for metric in COMPARISON_METRICS):
        return {metric: intervals[metric] for metric in COMPARISON_METRICS}

    values_by_metric: dict[str, list[float]] = {metric: [] for metric in COMPARISON_METRICS}
    for source in score.get("sources") or []:
        row = _row_by_policy(source, policy)
        for metric in COMPARISON_METRICS:
            value = _metric_value(row, metric)
            if value is not None:
                values_by_metric[metric].append(value)
    return {
        metric: {
            "estimate": (
                sum(values) / len(values) if values else None
            ),
            "lower": None,
            "upper": None,
        }
        for metric, values in values_by_metric.items()
    }


def _cluster_count(intervals: dict[str, dict[str, Any]]) -> int | None:
    for interval in intervals.values():
        clusters = interval.get("clusters_by_source")
        if isinstance(clusters, dict) and all(isinstance(value, int) for value in clusters.values()):
            return sum(clusters.values())
        n_clusters = interval.get("n_clusters")
        if isinstance(n_clusters, int):
            return n_clusters
    return None


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _replicate_object(value: Any, keys: set[str], *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"replicate analysis {label} schema is invalid")
    return value


def _replicate_list(value: Any, *, length: int, label: str) -> list[Any]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"replicate analysis {label} is incomplete")
    return value


def _replicate_number(row: dict[str, Any], key: str, *, label: str) -> float:
    value = row.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"replicate analysis {label} {key} is non-finite")
    return float(value)


def _replicate_count(value: Any, *, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"replicate analysis {label} count is invalid")
    return value


def _replicate_close(actual: float, expected: float, *, label: str) -> None:
    if abs(actual - expected) > 1e-12:
        raise ValueError(f"replicate analysis {label} is internally inconsistent")


def _replicate_moments(values: list[float]) -> tuple[float, float, float, float]:
    mean = sum(values) / len(values)
    sample_sd = math.sqrt(
        sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    )
    return mean, sample_sd, min(values), max(values)


def _expected_replicate_run_cells(
    *, comparison_only: bool
) -> dict[tuple[str, str, str, str, str], None]:
    expected: dict[tuple[str, str, str, str, str], None] = {}
    fixed_methods = ("MetadataOnly",) if comparison_only else (
        "FullTrace",
        "MetadataOnly",
        "RedactAll",
    )
    for model_id, config in REPLICATE_MODEL_CONFIGS.items():
        for replicate_id in config["fixed"]:
            for method in fixed_methods:
                for metric in COMPARISON_METRICS:
                    expected[(model_id, "fixed", replicate_id, method, metric)] = None
        for replicate_id in config["query_aware_aep"]:
            for metric in COMPARISON_METRICS:
                expected[
                    (
                        model_id,
                        "query_aware_aep",
                        replicate_id,
                        "QueryAwareAEP",
                        metric,
                    )
                ] = None
    return expected


def _validated_replicate_run_rows(
    value: Any,
    *,
    comparison_only: bool,
    label: str,
) -> dict[tuple[str, str, str, str, str], dict[str, Any]]:
    row_keys = {
        "model_id",
        "effort",
        "condition",
        "condition_replicate_id",
        "method",
        "metric",
        "estimate",
        "ci_lower",
        "ci_upper",
        "n_independent_clusters",
    }
    expected = _expected_replicate_run_cells(comparison_only=comparison_only)
    rows = _replicate_list(value, length=len(expected), label=label)
    seen: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for index, raw_row in enumerate(rows):
        row = _replicate_object(raw_row, row_keys, label=f"{label}[{index}]")
        model_id = row.get("model_id")
        if model_id not in REPLICATE_MODEL_CONFIGS:
            raise ValueError(
                "replicate analysis contains an unknown or pooled model row"
            )
        key = (
            model_id,
            row.get("condition"),
            row.get("condition_replicate_id"),
            row.get("method"),
            row.get("metric"),
        )
        if key not in expected or key in seen:
            raise ValueError(f"replicate analysis {label} cells are incomplete or duplicated")
        if (
            row.get("effort") != REPLICATE_MODEL_CONFIGS[model_id]["effort"]
            or row.get("n_independent_clusters") != REPLICATE_EXPECTED_UNITS
        ):
            raise ValueError(
                f"replicate analysis {label} does not preserve model-specific n=30 cells"
            )
        estimate = _replicate_number(row, "estimate", label=label)
        lower = _replicate_number(row, "ci_lower", label=label)
        upper = _replicate_number(row, "ci_upper", label=label)
        if not all(0.0 <= number <= 1.0 for number in (estimate, lower, upper)):
            raise ValueError(f"replicate analysis {label} metric is out of range")
        if lower > upper:
            raise ValueError(f"replicate analysis {label} interval is reversed")
        seen[key] = row
    if set(seen) != set(expected):
        raise ValueError(f"replicate analysis {label} cells are incomplete")
    return seen


def _validate_replicate_moment_fields(
    row: dict[str, Any],
    *,
    prefix: str,
    values: list[float],
    label: str,
) -> None:
    mean, sample_sd, minimum, maximum = _replicate_moments(values)
    for suffix, expected in (
        ("mean", mean),
        ("sd", sample_sd),
        ("min", minimum),
        ("max", maximum),
    ):
        actual = _replicate_number(row, f"{prefix}{suffix}", label=label)
        _replicate_close(actual, expected, label=f"{label} {prefix}{suffix}")


def _validated_replicate_policy_summaries(
    value: Any,
    *,
    run_rows: dict[tuple[str, str, str, str, str], dict[str, Any]],
) -> None:
    row_keys = {
        "model_id",
        "effort",
        "condition",
        "method",
        "metric",
        "replicate_mean",
        "replicate_sd",
        "replicate_min",
        "replicate_max",
        "n_condition_replicates",
        "condition_replicate_ids",
        "n_independent_clusters",
        "two_stage_ci_lower",
        "two_stage_ci_upper",
    }
    methods = ("FullTrace", "MetadataOnly", "RedactAll", "QueryAwareAEP")
    expected = {
        (model_id, method, metric)
        for model_id in REPLICATE_MODEL_CONFIGS
        for method in methods
        for metric in COMPARISON_METRICS
    }
    rows = _replicate_list(
        value, length=len(expected), label="policy_cells.across_replicates"
    )
    seen: set[tuple[str, str, str]] = set()
    for index, raw_row in enumerate(rows):
        label = f"policy_cells.across_replicates[{index}]"
        row = _replicate_object(raw_row, row_keys, label=label)
        model_id = row.get("model_id")
        if model_id not in REPLICATE_MODEL_CONFIGS:
            raise ValueError(
                "replicate analysis contains an unknown or pooled model summary"
            )
        method = row.get("method")
        metric = row.get("metric")
        key = (model_id, method, metric)
        if key not in expected or key in seen:
            raise ValueError("replicate analysis policy summaries are incomplete or duplicated")
        config = REPLICATE_MODEL_CONFIGS[model_id]
        condition = "query_aware_aep" if method == "QueryAwareAEP" else "fixed"
        replicate_ids = config[condition]
        if (
            row.get("effort") != config["effort"]
            or row.get("condition") != condition
            or row.get("condition_replicate_ids") != replicate_ids
            or row.get("n_condition_replicates") != 2
            or row.get("n_independent_clusters") != REPLICATE_EXPECTED_UNITS
        ):
            raise ValueError(
                "replicate analysis policy summaries violate the 2-replicate n=30 lock"
            )
        values = [
            _replicate_number(
                run_rows[(model_id, condition, replicate_id, method, metric)],
                "estimate",
                label=label,
            )
            for replicate_id in replicate_ids
        ]
        _validate_replicate_moment_fields(
            row, prefix="replicate_", values=values, label=label
        )
        lower = _replicate_number(row, "two_stage_ci_lower", label=label)
        upper = _replicate_number(row, "two_stage_ci_upper", label=label)
        if lower > upper or not all(0.0 <= number <= 1.0 for number in (lower, upper)):
            raise ValueError("replicate analysis policy two-stage interval is invalid")
        seen.add(key)
    if seen != expected:
        raise ValueError("replicate analysis policy summaries are incomplete")


def _validated_replicate_contrasts(
    value: Any,
    *,
    comparison_rows: dict[tuple[str, str, str, str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    row_keys = {
        "model_id",
        "effort",
        "target_method",
        "reference_method",
        "metric",
        "delta_of_condition_means",
        "target_replicate_mean",
        "target_replicate_sd",
        "target_replicate_min",
        "target_replicate_max",
        "reference_replicate_mean",
        "reference_replicate_sd",
        "reference_replicate_min",
        "reference_replicate_max",
        "n_target_condition_replicates",
        "n_reference_condition_replicates",
        "target_condition_replicate_ids",
        "reference_condition_replicate_ids",
        "replicate_pairing",
        "n_independent_clusters_per_condition",
        "two_stage_ci_lower",
        "two_stage_ci_upper",
        "bootstrap_method",
    }
    expected = {
        (model_id, metric)
        for model_id in REPLICATE_MODEL_CONFIGS
        for metric in COMPARISON_METRICS
    }
    rows = _replicate_list(value, length=len(expected), label="independent contrasts")
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for index, raw_row in enumerate(rows):
        label = f"independent contrast[{index}]"
        row = _replicate_object(raw_row, row_keys, label=label)
        model_id = row.get("model_id")
        if model_id not in REPLICATE_MODEL_CONFIGS:
            raise ValueError(
                "replicate analysis contains an unknown or pooled model contrast"
            )
        metric = row.get("metric")
        key = (model_id, metric)
        if key not in expected or key in seen:
            raise ValueError("replicate analysis independent contrasts are incomplete or duplicated")
        config = REPLICATE_MODEL_CONFIGS[model_id]
        if (
            row.get("effort") != config["effort"]
            or row.get("target_method") != "QueryAwareAEP"
            or row.get("reference_method") != "MetadataOnly"
            or row.get("target_condition_replicate_ids")
            != config["query_aware_aep"]
            or row.get("reference_condition_replicate_ids") != config["fixed"]
            or row.get("n_target_condition_replicates") != 2
            or row.get("n_reference_condition_replicates") != 2
            or row.get("n_independent_clusters_per_condition")
            != REPLICATE_EXPECTED_UNITS
        ):
            raise ValueError(
                "replicate analysis contrast violates the model-specific 2+2, n=30 lock"
            )
        if (
            row.get("replicate_pairing") != "none"
            or row.get("bootstrap_method") != REPLICATE_TWO_STAGE_METHOD
        ):
            raise ValueError(
                "replicate analysis contrast is paired or lacks the independent two-stage interval"
            )
        target_values = [
            _replicate_number(
                comparison_rows[
                    (
                        model_id,
                        "query_aware_aep",
                        replicate_id,
                        "QueryAwareAEP",
                        metric,
                    )
                ],
                "estimate",
                label=label,
            )
            for replicate_id in config["query_aware_aep"]
        ]
        reference_values = [
            _replicate_number(
                comparison_rows[
                    (model_id, "fixed", replicate_id, "MetadataOnly", metric)
                ],
                "estimate",
                label=label,
            )
            for replicate_id in config["fixed"]
        ]
        _validate_replicate_moment_fields(
            row, prefix="target_replicate_", values=target_values, label=label
        )
        _validate_replicate_moment_fields(
            row,
            prefix="reference_replicate_",
            values=reference_values,
            label=label,
        )
        delta = _replicate_number(row, "delta_of_condition_means", label=label)
        target_mean = sum(target_values) / len(target_values)
        reference_mean = sum(reference_values) / len(reference_values)
        _replicate_close(
            delta,
            target_mean - reference_mean,
            label=f"{label} QueryAwareAEP-minus-MetadataOnly delta",
        )
        lower = _replicate_number(row, "two_stage_ci_lower", label=label)
        upper = _replicate_number(row, "two_stage_ci_upper", label=label)
        if lower > upper or not all(-1.0 <= number <= 1.0 for number in (delta, lower, upper)):
            raise ValueError("replicate analysis contrast two-stage interval is invalid")
        seen[key] = row
    if set(seen) != expected:
        raise ValueError("replicate analysis independent contrasts are incomplete")
    return [
        seen[(model_id, metric)]
        for model_id in REPLICATE_MODEL_CONFIGS
        for metric in COMPARISON_METRICS
    ]


def _validate_replicate_provenance(value: Any) -> None:
    row_keys = {
        "model_id",
        "effort",
        "harness",
        "cli_version",
        "harness_sha256",
        "artifact_group_id",
        "fixed_condition_replicate_id",
        "aep_condition_replicate_id",
        "fixed_outputs_sha256",
        "aep_outputs_sha256",
        "fixed_run_report_sha256",
        "aep_run_report_sha256",
        "fixed_prompt_contract_sha256",
        "aep_prompt_contract_sha256",
        "fixed_model_calls",
        "aep_model_calls",
        "statistical_pairing",
    }
    expected = {
        (model_id, artifact_group)
        for model_id, config in REPLICATE_MODEL_CONFIGS.items()
        for artifact_group in config["artifact_groups"]
    }
    rows = _replicate_list(value, length=len(expected), label="provenance")
    seen: set[tuple[str, str]] = set()
    sha_fields = (
        "harness_sha256",
        "fixed_outputs_sha256",
        "aep_outputs_sha256",
        "fixed_run_report_sha256",
        "aep_run_report_sha256",
        "fixed_prompt_contract_sha256",
        "aep_prompt_contract_sha256",
    )
    for index, raw_row in enumerate(rows):
        label = f"provenance[{index}]"
        row = _replicate_object(raw_row, row_keys, label=label)
        model_id = row.get("model_id")
        if model_id not in REPLICATE_MODEL_CONFIGS:
            raise ValueError(
                "replicate analysis provenance contains an unknown or pooled model"
            )
        artifact_group = row.get("artifact_group_id")
        key = (model_id, artifact_group)
        if key not in expected or key in seen:
            raise ValueError("replicate analysis provenance is incomplete or duplicated")
        config = REPLICATE_MODEL_CONFIGS[model_id]
        group_index = config["artifact_groups"].index(artifact_group)
        if (
            row.get("effort") != config["effort"]
            or row.get("harness") != config["harness"]
            or row.get("cli_version") != config["cli_version"]
            or row.get("harness_sha256") != config["harness_sha256"]
            or row.get("fixed_condition_replicate_id")
            != config["fixed"][group_index]
            or row.get("aep_condition_replicate_id")
            != config["query_aware_aep"][group_index]
            or row.get("statistical_pairing") != "none_independent_conditions"
        ):
            raise ValueError(
                "replicate analysis provenance violates model separation or non-pairing"
            )
        if any(not _is_sha256(row.get(field)) for field in sha_fields):
            raise ValueError("replicate analysis provenance hash lock is invalid")
        _replicate_count(row.get("fixed_model_calls"), label=label, minimum=1)
        _replicate_count(row.get("aep_model_calls"), label=label, minimum=1)
        seen.add(key)
    if seen != expected:
        raise ValueError("replicate analysis provenance is incomplete")


def _validate_replicate_overclaim(value: Any) -> None:
    row_keys = {
        "model_id",
        "effort",
        "condition",
        "condition_replicate_id",
        "method",
        "n_claims",
        "n_overclaimed_claims",
        "overclaim_rate_all",
        "n_clusters_with_overclaim",
        "any_overclaim",
    }
    expected = {
        (model_id, "fixed", replicate_id, method)
        for model_id, config in REPLICATE_MODEL_CONFIGS.items()
        for replicate_id in config["fixed"]
        for method in ("FullTrace", "MetadataOnly", "RedactAll")
    } | {
        (model_id, "query_aware_aep", replicate_id, "QueryAwareAEP")
        for model_id, config in REPLICATE_MODEL_CONFIGS.items()
        for replicate_id in config["query_aware_aep"]
    }
    rows = _replicate_list(value, length=len(expected), label="overclaim")
    seen: set[tuple[str, str, str, str]] = set()
    for index, raw_row in enumerate(rows):
        label = f"overclaim[{index}]"
        row = _replicate_object(raw_row, row_keys, label=label)
        model_id = row.get("model_id")
        if model_id not in REPLICATE_MODEL_CONFIGS:
            raise ValueError("replicate analysis overclaim rows pool models")
        key = (
            model_id,
            row.get("condition"),
            row.get("condition_replicate_id"),
            row.get("method"),
        )
        if key not in expected or key in seen:
            raise ValueError("replicate analysis overclaim rows are incomplete or duplicated")
        claims = _replicate_count(row.get("n_claims"), label=label)
        overclaims = _replicate_count(row.get("n_overclaimed_claims"), label=label)
        clusters = _replicate_count(row.get("n_clusters_with_overclaim"), label=label)
        rate = _replicate_number(row, "overclaim_rate_all", label=label)
        if (
            row.get("effort") != REPLICATE_MODEL_CONFIGS[model_id]["effort"]
            or claims != REPLICATE_EXPECTED_CLAIMS
            or overclaims > claims
            or clusters > REPLICATE_EXPECTED_UNITS
            or row.get("any_overclaim") is not (overclaims > 0)
            or not 0.0 <= rate <= 1.0
        ):
            raise ValueError("replicate analysis overclaim row is invalid")
        _replicate_close(
            rate,
            overclaims / REPLICATE_EXPECTED_CLAIMS,
            label=f"{label} overclaim rate",
        )
        seen.add(key)
    if seen != expected:
        raise ValueError("replicate analysis overclaim rows are incomplete")


def _validate_replicate_sensitivity(value: Any) -> None:
    sensitivity = _replicate_object(
        value,
        {"status", "run_level", "across_replicates"},
        label="sensitivity",
    )
    if sensitivity.get("status") != "descriptive_not_inferential":
        raise ValueError("replicate analysis sensitivity status is not frozen descriptive")
    run_keys = {
        "summary_type",
        "dimension",
        "name",
        "source",
        "model_id",
        "effort",
        "condition",
        "condition_replicate_id",
        "method",
        "metric",
        "estimate",
        "n_clusters",
        "n_claims",
        "inferential",
    }
    marginal_keys = {
        "summary_type",
        "dimension",
        "name",
        "source",
        "model_id",
        "effort",
        "condition",
        "method",
        "metric",
        "replicate_mean",
        "replicate_sd",
        "replicate_min",
        "replicate_max",
        "n_condition_replicates",
        "n_clusters",
        "n_claims_per_replicate",
        "inferential",
    }
    difference_keys = {
        "summary_type",
        "dimension",
        "name",
        "source",
        "model_id",
        "effort",
        "target_method",
        "reference_method",
        "metric",
        "delta_of_condition_means",
        "n_target_condition_replicates",
        "n_reference_condition_replicates",
        "replicate_pairing",
        "inferential",
    }
    run_rows = _replicate_list(
        sensitivity.get("run_level"), length=384, label="sensitivity.run_level"
    )
    across_rows = _replicate_list(
        sensitivity.get("across_replicates"),
        length=288,
        label="sensitivity.across_replicates",
    )
    run_counts = {model_id: 0 for model_id in REPLICATE_MODEL_CONFIGS}
    across_counts = {model_id: 0 for model_id in REPLICATE_MODEL_CONFIGS}
    for index, raw_row in enumerate(run_rows):
        label = f"sensitivity.run_level[{index}]"
        row = _replicate_object(raw_row, run_keys, label=label)
        model_id = row.get("model_id")
        if model_id not in REPLICATE_MODEL_CONFIGS:
            raise ValueError("replicate analysis sensitivity pools models")
        config = REPLICATE_MODEL_CONFIGS[model_id]
        method = row.get("method")
        expected_condition = "query_aware_aep" if method == "QueryAwareAEP" else "fixed"
        valid_ids = config[expected_condition]
        if (
            method not in {"MetadataOnly", "QueryAwareAEP"}
            or row.get("condition") != expected_condition
            or row.get("condition_replicate_id") not in valid_ids
            or row.get("effort") != config["effort"]
            or row.get("metric") not in COMPARISON_METRICS
            or row.get("inferential") is not False
            or row.get("summary_type") != "condition_replicate_estimate"
            or row.get("dimension") not in {"source", "claim_family"}
        ):
            raise ValueError("replicate analysis run-level sensitivity schema is invalid")
        estimate = _replicate_number(row, "estimate", label=label)
        if not 0.0 <= estimate <= 1.0:
            raise ValueError("replicate analysis sensitivity estimate is out of range")
        _replicate_count(row.get("n_clusters"), label=label, minimum=1)
        _replicate_count(row.get("n_claims"), label=label, minimum=1)
        run_counts[model_id] += 1
    for index, raw_row in enumerate(across_rows):
        label = f"sensitivity.across_replicates[{index}]"
        if not isinstance(raw_row, dict):
            raise ValueError(f"replicate analysis {label} schema is invalid")
        summary_type = raw_row.get("summary_type")
        if summary_type not in {
            "condition_marginal",
            "unpaired_condition_difference",
        }:
            raise ValueError(f"replicate analysis {label} summary type is invalid")
        expected_keys = (
            marginal_keys
            if summary_type == "condition_marginal"
            else difference_keys
        )
        row = _replicate_object(raw_row, expected_keys, label=label)
        model_id = row.get("model_id")
        if model_id not in REPLICATE_MODEL_CONFIGS:
            raise ValueError("replicate analysis sensitivity pools models")
        config = REPLICATE_MODEL_CONFIGS[model_id]
        common_valid = (
            row.get("effort") == config["effort"]
            and row.get("metric") in COMPARISON_METRICS
            and row.get("inferential") is False
            and row.get("dimension") in {"source", "claim_family"}
        )
        if summary_type == "condition_marginal":
            method = row.get("method")
            expected_condition = (
                "query_aware_aep" if method == "QueryAwareAEP" else "fixed"
            )
            if (
                not common_valid
                or method not in {"MetadataOnly", "QueryAwareAEP"}
                or row.get("condition") != expected_condition
                or row.get("n_condition_replicates") != 2
            ):
                raise ValueError(
                    "replicate analysis across-replicate sensitivity schema is invalid"
                )
            for field in (
                "replicate_mean",
                "replicate_sd",
                "replicate_min",
                "replicate_max",
            ):
                number = _replicate_number(row, field, label=label)
                if not 0.0 <= number <= 1.0:
                    raise ValueError(
                        "replicate analysis sensitivity summary is out of range"
                    )
            _replicate_count(row.get("n_clusters"), label=label, minimum=1)
            _replicate_count(
                row.get("n_claims_per_replicate"), label=label, minimum=1
            )
        elif (
            not common_valid
            or row.get("target_method") != "QueryAwareAEP"
            or row.get("reference_method") != "MetadataOnly"
            or row.get("n_target_condition_replicates") != 2
            or row.get("n_reference_condition_replicates") != 2
            or row.get("replicate_pairing") != "none"
        ):
            raise ValueError(
                "replicate analysis sensitivity difference is paired or incomplete"
            )
        else:
            delta = _replicate_number(
                row, "delta_of_condition_means", label=label
            )
            if not -1.0 <= delta <= 1.0:
                raise ValueError(
                    "replicate analysis sensitivity difference is out of range"
                )
        across_counts[model_id] += 1
    if any(count != 192 for count in run_counts.values()) or any(
        count != 144 for count in across_counts.values()
    ):
        raise ValueError("replicate analysis sensitivity rows are incomplete by model")


def _validated_replicate_analysis(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    top = _replicate_object(
        analysis,
        {
            "schema_version",
            "status",
            "preregistration_id",
            "design",
            "bootstrap",
            "provenance",
            "policy_cells",
            "independent_aep_minus_metadata_only",
            "overclaim",
            "sensitivity",
            "privacy_boundary",
            "input_manifest",
        },
        label="document",
    )
    if top.get("schema_version") != REPLICATE_ANALYSIS_SCHEMA_VERSION:
        raise ValueError("replicate analysis schema version is not the frozen v0.2 contract")
    if top.get("status") != "complete":
        raise ValueError("replicate analysis is incomplete; partial results are rejected")
    if top.get("preregistration_id") != REPLICATE_PREREGISTRATION_ID:
        raise ValueError("replicate analysis preregistration id is not frozen wave1")

    design = _replicate_object(
        top.get("design"),
        {
            "fixed_sample_handoff_fingerprint",
            "aep_handoff_fingerprint",
            "sample_seed",
            "aep_seed",
            "policies",
            "n_independent_clusters",
            "clusters_by_source",
            "n_unique_claims",
            "artifact_groups_by_model",
            "condition_replicates_by_model",
            "replicate_pairing",
            "independence_statement",
        },
        label="design",
    )
    expected_artifact_groups = {
        model_id: config["artifact_groups"]
        for model_id, config in REPLICATE_MODEL_CONFIGS.items()
    }
    expected_condition_replicates = {
        model_id: {
            "fixed": config["fixed"],
            "query_aware_aep": config["query_aware_aep"],
        }
        for model_id, config in REPLICATE_MODEL_CONFIGS.items()
    }
    if (
        design.get("fixed_sample_handoff_fingerprint")
        != REPLICATE_FIXED_HANDOFF_FINGERPRINT
        or design.get("aep_handoff_fingerprint")
        != REPLICATE_AEP_HANDOFF_FINGERPRINT
        or design.get("sample_seed") != 20260712
        or design.get("aep_seed") != 20260712
        or design.get("policies") != REPLICATE_EXPECTED_POLICIES
        or design.get("n_independent_clusters") != REPLICATE_EXPECTED_UNITS
        or design.get("clusters_by_source") != REPLICATE_EXPECTED_SOURCE_UNITS
        or design.get("n_unique_claims") != REPLICATE_EXPECTED_CLAIMS
    ):
        raise ValueError("replicate analysis is not the preregistered n=30 wave1 design")
    if (
        design.get("artifact_groups_by_model") != expected_artifact_groups
        or design.get("condition_replicates_by_model")
        != expected_condition_replicates
    ):
        raise ValueError(
            "replicate analysis does not contain exactly 2 fixed and 2 AEP replicates per model"
        )
    if (
        design.get("replicate_pairing") != "none"
        or design.get("independence_statement") != REPLICATE_INDEPENDENCE_STATEMENT
    ):
        raise ValueError(
            "replicate analysis mislabels matching rNN artifact groups as statistical pairs"
        )

    bootstrap = _replicate_object(
        top.get("bootstrap"), set(REPLICATE_BOOTSTRAP_LOCK), label="bootstrap"
    )
    if bootstrap != REPLICATE_BOOTSTRAP_LOCK:
        raise ValueError(
            "replicate analysis bootstrap is not the preregistered independent two-stage method"
        )
    input_manifest = _replicate_object(
        top.get("input_manifest"),
        set(REPLICATE_INPUT_MANIFEST_LOCK),
        label="input_manifest",
    )
    if input_manifest != REPLICATE_INPUT_MANIFEST_LOCK:
        raise ValueError("replicate analysis input-manifest lock is invalid")
    privacy = _replicate_object(
        top.get("privacy_boundary"),
        set(REPLICATE_PRIVACY_BOUNDARY),
        label="privacy_boundary",
    )
    if privacy != REPLICATE_PRIVACY_BOUNDARY:
        raise ValueError("replicate analysis privacy boundary is invalid")
    _validate_replicate_provenance(top.get("provenance"))

    policy_cells = _replicate_object(
        top.get("policy_cells"),
        {"run_level", "across_replicates"},
        label="policy_cells",
    )
    policy_run_rows = _validated_replicate_run_rows(
        policy_cells.get("run_level"),
        comparison_only=False,
        label="policy_cells.run_level",
    )
    _validated_replicate_policy_summaries(
        policy_cells.get("across_replicates"), run_rows=policy_run_rows
    )

    contrast = _replicate_object(
        top.get("independent_aep_minus_metadata_only"),
        {
            "estimand",
            "replicate_pairing",
            "direction",
            "condition_replicate_estimates",
            "across_conditions",
        },
        label="independent_aep_minus_metadata_only",
    )
    if (
        contrast.get("estimand") != REPLICATE_CONTRAST_ESTIMAND
        or contrast.get("direction") != REPLICATE_CONTRAST_DIRECTION
        or contrast.get("replicate_pairing") != "none"
    ):
        raise ValueError(
            "replicate analysis independent contrast is paired or has the wrong estimand"
        )
    comparison_rows = _validated_replicate_run_rows(
        contrast.get("condition_replicate_estimates"),
        comparison_only=True,
        label="condition_replicate_estimates",
    )
    for key, row in comparison_rows.items():
        if policy_run_rows.get(key) != row:
            raise ValueError(
                "replicate analysis comparison rows drift from complete policy cells"
            )
    contrasts = _validated_replicate_contrasts(
        contrast.get("across_conditions"), comparison_rows=comparison_rows
    )
    _validate_replicate_overclaim(top.get("overclaim"))
    _validate_replicate_sensitivity(top.get("sensitivity"))
    return contrasts


def _build_real_auditor_replicate_aggregate(analysis: dict[str, Any]) -> Table:
    contrasts = _validated_replicate_analysis(analysis)
    metric_labels = dict(zip(COMPARISON_METRICS, COMPARISON_METRIC_HEADERS, strict=True))
    rows = [
        [
            f"{row['model_id']} ({row['effort']})",
            metric_labels[row["metric"]],
            _fmt_float(row["target_replicate_mean"]),
            _fmt_float(row["reference_replicate_mean"]),
            _fmt_float(row["delta_of_condition_means"]),
            (
                f"[{_fmt_float(row['two_stage_ci_lower'])}, "
                f"{_fmt_float(row['two_stage_ci_upper'])}]"
            ),
            (
                f"{row['n_target_condition_replicates']}/"
                f"{row['n_reference_condition_replicates']}"
            ),
        ]
        for row in contrasts
    ]
    return Table(
        key=REPLICATE_TABLE_KEYS[0],
        title="Frozen Real-Auditor Replicate Aggregate",
        headers=[
            "Model",
            "Metric",
            "QueryAwareAEP mean",
            "MetadataOnly mean",
            "Delta",
            "95% interval",
            "R (QueryAware/MO)",
        ],
        rows=rows,
        note=(
            "Frozen preregistered wave1 aggregate; exact models are reported separately. Delta "
            "is QueryAwareAEP minus MetadataOnly, and the 95% interval is the independent-condition "
            "two-stage percentile bootstrap. Matching rNN/aep-rNN suffixes are operational artifact "
            "groups, not statistical pairs. R is the condition-replicate count (2/2); n remains 30 "
            "natural source clusters per condition. Replicates and the 480 underlying model-policy "
            "cluster rows are repeated measurements, not independent n. The two stored replicates "
            "are verdict-identical within every model-condition cell, so replicate resampling adds "
            "no variation and the intervals reduce empirically to whole-cluster bootstrap intervals. "
            "The GPT overclaim interval [0, 0] is the degenerate empirical bootstrap from zero "
            "observed events, not a population upper confidence bound. With R=2, this is a "
            "descriptive stability summary, not a powered model-comparison test; partial analyses "
            "are rejected. The execution audit documents a Claude r03 fixed stop-rule deviation: "
            "at least 38 attempts are auditable, the upper bound is unknown, and compliance with "
            "the preregistered 42-attempt ceiling is not auditable because first-run failure "
            "evidence was overwritten. Use this as transparent aggregate/sensitivity evidence, "
            "not a zero-deviation preregistered confirmation."
        ),
        latex_alignment="llrrrrr",
    )


def _fixed_score_identity(score: dict[str, Any], *, label: str) -> dict[str, Any]:
    lock = score.get("handoff_lock")
    if not isinstance(lock, dict):
        raise ValueError(f"fixed score has no handoff lock for {label}")
    if score.get("pass") is not True or score.get("issues") not in (None, []):
        raise ValueError(f"fixed score is not a clean score pass for {label}")
    if lock.get("run_selection_respected") is True:
        mode = "selected_run"
        expected_rows = 90
        run = lock.get("run_selection")
        if not isinstance(run, dict):
            raise ValueError(f"fixed selected-run provenance is missing for {label}")
        selection = run.get("selection_lock")
        if (
            not isinstance(selection, dict)
            or selection.get("packet_count") != expected_rows
            or not _is_sha256(selection.get("exact_packet_selection_sha256"))
        ):
            raise ValueError(f"fixed selected-run selection lock is invalid for {label}")
        model_id = run.get("model_id")
        effort = run.get("effort")
        replicate_ids = [run.get("replicate_id")]
    elif lock.get("run_provenance_mode") == "validated_composite_components":
        mode = "validated_composite_components"
        expected_rows = 210
        composite = score.get("composite_provenance")
        validation = composite.get("validation") if isinstance(composite, dict) else None
        required = (
            "pass",
            "component_packet_sets_disjoint",
            "component_union_equals_combined_target",
            "component_outputs_exact",
            "component_public_packets_equal_combined_target",
            "component_run_fingerprints_exact",
        )
        if (
            not isinstance(composite, dict)
            or not isinstance(validation, dict)
            or any(validation.get(key) is not True for key in required)
            or validation.get("combined_packet_count") != expected_rows
            or composite.get("combined_source_unit_counts")
            != PAIRED_EXPECTED_SOURCE_UNITS
        ):
            raise ValueError(f"fixed composite provenance is invalid for {label}")
        components = composite.get("components")
        if not isinstance(components, list) or len(components) < 2:
            raise ValueError(f"fixed composite components are missing for {label}")
        models = {component.get("model_id") for component in components}
        efforts = {component.get("effort") for component in components}
        if (
            len(models) != 1
            or len(efforts) != 1
            or any(not _is_sha256(component.get("run_report_sha256")) for component in components)
        ):
            raise ValueError(f"fixed composite mixes model/effort provenance for {label}")
        model_id = next(iter(models))
        effort = next(iter(efforts))
        replicate_ids = [component.get("replicate_id") for component in components]
    else:
        raise ValueError(
            f"fixed score lacks selected-run or validated composite provenance for {label}"
        )
    for field in (
        "n_rows_read",
        "n_sample_packets",
        "n_sample_packet_outputs_received",
        "n_sample_packets_with_scorer_context",
        "n_sample_packets_scored",
    ):
        if score.get(field) != expected_rows:
            raise ValueError(f"fixed score {field} is incomplete for {label}")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError(f"fixed score has no exact model id for {label}")
    if not isinstance(effort, str) or not effort:
        raise ValueError(f"fixed score has no effort lock for {label}")
    if any(not isinstance(value, str) or not value for value in replicate_ids):
        raise ValueError(f"fixed score has invalid replicate provenance for {label}")
    fingerprint = lock.get("handoff_fingerprint")
    if not _is_sha256(fingerprint):
        raise ValueError(f"fixed score has no sample fingerprint for {label}")
    validation = lock.get("public_bundle_validation")
    if (
        not isinstance(validation, dict)
        or validation.get("pass") is not True
        or validation.get("issues") not in (None, [])
        or validation.get("handoff_fingerprint") != fingerprint
        or validation.get("recorded_handoff_fingerprint") != fingerprint
        or validation.get("packets_checked") != 210
    ):
        raise ValueError(f"fixed score public-bundle fingerprint lock is invalid for {label}")
    return {
        "mode": mode,
        "model_id": model_id,
        "effort": effort,
        "replicate_ids": replicate_ids,
        "source_sample_fingerprint": fingerprint,
    }


def _validated_paired_vs_fixed(
    *,
    label: str,
    fixed_score: dict[str, Any],
    fixed_score_sha256: str | None,
    aep_score: dict[str, Any],
) -> dict[str, Any]:
    if not _is_sha256(fixed_score_sha256):
        raise ValueError(f"paper table has no fixed score SHA for {label}")
    paired = aep_score.get("paired_vs_fixed")
    if not isinstance(paired, dict):
        raise ValueError(
            f"AEP score has no valid paired_vs_fixed artifact for {label}; "
            "independent intervals cannot be subtracted"
        )
    expected_paired_keys = {
        "schema_version",
        "status",
        "target_method",
        "reference_method",
        "cap_policy",
        "direction",
        "estimand",
        "n_paired_units",
        "clusters_by_source",
        "bootstrap",
        "metrics",
        "input_lock",
        "auditor_lock",
        "privacy_boundary",
    }
    if set(paired) != expected_paired_keys:
        raise ValueError(f"paired_vs_fixed is not aggregate-only for {label}")
    if (
        paired.get("schema_version") != PAIRED_VS_FIXED_SCHEMA_VERSION
        or paired.get("status") != "valid"
        or paired.get("target_method") != "QueryAwareAEP"
        or paired.get("reference_method") != "MetadataOnly"
        or paired.get("cap_policy") != "MetadataOnly"
        or aep_score.get("cap_policy") != "MetadataOnly"
    ):
        raise ValueError(f"paired_vs_fixed schema or cap policy is invalid for {label}")
    if aep_score.get("status") != "complete" or (aep_score.get("counts") or {}).get(
        "packets"
    ) != PAIRED_EXPECTED_UNITS:
        raise ValueError(f"AEP score is not the complete n30 score for {label}")
    if (
        paired.get("n_paired_units") != PAIRED_EXPECTED_UNITS
        or paired.get("clusters_by_source") != PAIRED_EXPECTED_SOURCE_UNITS
    ):
        raise ValueError(f"paired_vs_fixed is not the locked 30-unit 12/9/9 comparison for {label}")
    bootstrap = paired.get("bootstrap")
    if (
        not isinstance(bootstrap, dict)
        or set(bootstrap) != {"method", *PAIRED_BOOTSTRAP}
        or any(bootstrap.get(key) != value for key, value in PAIRED_BOOTSTRAP.items())
        or bootstrap.get("method") != PAIRED_BOOTSTRAP_METHOD
    ):
        raise ValueError(f"paired_vs_fixed bootstrap lock is invalid for {label}")
    direction = paired.get("direction")
    if (
        not isinstance(direction, dict)
        or direction != PAIRED_DIRECTION
        or paired.get("estimand") != PAIRED_ESTIMAND
    ):
        raise ValueError(f"paired_vs_fixed direction/estimand is invalid for {label}")

    metrics = paired.get("metrics")
    if not isinstance(metrics, dict) or set(metrics) != set(COMPARISON_METRICS):
        raise ValueError(f"paired_vs_fixed metric set is invalid for {label}")
    fixed_intervals = (
        ((fixed_score.get("cluster_uncertainty") or {}).get("by_policy") or {}).get(
            "MetadataOnly"
        )
        or {}
    )
    aep_intervals = aep_score.get("clustered_equal_source_intervals") or {}
    for metric in COMPARISON_METRICS:
        interval = metrics.get(metric)
        if not isinstance(interval, dict) or set(interval) != {
            "delta",
            "ci_lower",
            "ci_upper",
        }:
            raise ValueError(f"paired_vs_fixed {metric} interval schema is invalid for {label}")
        values = [_as_float(interval.get(key)) for key in ("delta", "ci_lower", "ci_upper")]
        if any(value is None or not math.isfinite(value) for value in values):
            raise ValueError(f"paired_vs_fixed {metric} interval is non-finite for {label}")
        if values[1] > values[2]:
            raise ValueError(f"paired_vs_fixed {metric} interval is reversed for {label}")
        fixed_interval = fixed_intervals.get(metric)
        aep_interval = aep_intervals.get(metric)
        if not isinstance(fixed_interval, dict) or not isinstance(aep_interval, dict):
            raise ValueError(f"paired_vs_fixed {metric} source estimates are missing for {label}")
        fixed_estimate = _as_float(fixed_interval.get("estimate"))
        aep_estimate = _as_float(aep_interval.get("estimate"))
        if (
            fixed_estimate is None
            or aep_estimate is None
            or not math.isfinite(fixed_estimate)
            or not math.isfinite(aep_estimate)
            or fixed_interval.get("clusters_by_source") != PAIRED_EXPECTED_SOURCE_UNITS
            or aep_interval.get("clusters_by_source") != PAIRED_EXPECTED_SOURCE_UNITS
        ):
            raise ValueError(f"paired_vs_fixed {metric} source estimates are invalid for {label}")
        if abs(values[0] - (aep_estimate - fixed_estimate)) > 1e-12:
            raise ValueError(
                f"paired_vs_fixed {metric} delta does not equal AEP minus MetadataOnly for {label}"
            )

    fixed_identity = _fixed_score_identity(fixed_score, label=label)
    input_lock = paired.get("input_lock")
    auditor_lock = paired.get("auditor_lock")
    if not isinstance(input_lock, dict) or not isinstance(auditor_lock, dict):
        raise ValueError(f"paired_vs_fixed input/auditor lock is missing for {label}")
    input_keys = (
        "aep_handoff_fingerprint",
        "source_sample_fingerprint",
        "aep_outputs_sha256",
        "fixed_outputs_sha256",
        "fixed_score_sha256",
        "paired_claim_contract_sha256",
    )
    if set(input_lock) != set(input_keys) or set(auditor_lock) != {
        "model_id",
        "effort",
        "aep",
        "fixed",
    }:
        raise ValueError(f"paired_vs_fixed input/auditor schema is invalid for {label}")
    for key in input_keys:
        if not _is_sha256(input_lock.get(key)):
            raise ValueError(f"paired_vs_fixed {key} is invalid for {label}")
    if input_lock["fixed_score_sha256"] != fixed_score_sha256:
        raise ValueError(f"paired_vs_fixed fixed score SHA mismatch for {label}")
    if (
        input_lock["aep_handoff_fingerprint"] != aep_score.get("handoff_fingerprint")
        or input_lock["source_sample_fingerprint"]
        != aep_score.get("source_sample_fingerprint")
        or input_lock["source_sample_fingerprint"]
        != fixed_identity["source_sample_fingerprint"]
        or input_lock["aep_outputs_sha256"]
        != aep_score.get("auditor_outputs_sha256")
    ):
        raise ValueError(f"paired_vs_fixed score fingerprint/input hash mismatch for {label}")

    aep_provenance = aep_score.get("auditor_run_provenance")
    if not isinstance(aep_provenance, dict):
        raise ValueError(f"AEP score has no run provenance for {label}")
    model_id = auditor_lock.get("model_id")
    effort = auditor_lock.get("effort")
    exact_requested = aep_provenance.get("exact_model_id_requested")
    if (
        model_id != aep_provenance.get("model_id")
        or effort != aep_provenance.get("effort")
        or not isinstance(exact_requested, str)
        or exact_requested != model_id
        or model_id != fixed_identity["model_id"]
        or effort != fixed_identity["effort"]
    ):
        raise ValueError(
            f"paired_vs_fixed exact model/effort lock mismatch for {label}; labels are not model locks"
        )
    aep_lock = auditor_lock.get("aep")
    fixed_lock = auditor_lock.get("fixed")
    if (
        not isinstance(aep_lock, dict)
        or set(aep_lock)
        != {
            "provenance_mode",
            "replicate_id",
            "run_report_sha256",
            "exact_packet_selection_sha256",
        }
        or aep_lock.get("provenance_mode") != "selected_run"
        or aep_lock.get("run_report_sha256")
        != aep_provenance.get("run_report_sha256")
        or aep_lock.get("replicate_id") != aep_provenance.get("replicate_id")
        or aep_lock.get("exact_packet_selection_sha256")
        != aep_provenance.get("exact_packet_selection_sha256")
        or not _is_sha256(aep_lock.get("run_report_sha256"))
        or not isinstance(fixed_lock, dict)
        or set(fixed_lock)
        != {
            "provenance_mode",
            "replicate_ids",
            "run_report_sha256s",
            "exact_packet_selection_sha256",
        }
        or fixed_lock.get("provenance_mode") != fixed_identity["mode"]
    ):
        raise ValueError(f"paired_vs_fixed run provenance lock mismatch for {label}")
    fixed_run_hashes = fixed_lock.get("run_report_sha256s")
    if not isinstance(fixed_run_hashes, list) or not fixed_run_hashes or any(
        not _is_sha256(value) for value in fixed_run_hashes
    ):
        raise ValueError(f"paired_vs_fixed fixed run hashes are invalid for {label}")
    if fixed_lock.get("replicate_ids") != fixed_identity["replicate_ids"]:
        raise ValueError(f"paired_vs_fixed fixed replicate lock mismatch for {label}")
    if fixed_identity["mode"] == "selected_run":
        selection_sha = (
            ((fixed_score.get("handoff_lock") or {}).get("run_selection") or {}).get(
                "selection_lock"
            )
            or {}
        ).get("exact_packet_selection_sha256")
        if fixed_lock.get("exact_packet_selection_sha256") != selection_sha:
            raise ValueError(f"paired_vs_fixed selected-run hash mismatch for {label}")
    else:
        component_hashes = {
            component.get("run_report_sha256")
            for component in (fixed_score.get("composite_provenance") or {}).get(
                "components"
            )
            or []
        }
        if set(fixed_run_hashes) != component_hashes:
            raise ValueError(f"paired_vs_fixed component run hash mismatch for {label}")

    privacy = paired.get("privacy_boundary")
    if not isinstance(privacy, dict) or set(privacy) != {
        "claim_outcomes_aligned_in_memory_only",
        "per_unit_rows_serialized",
        "packet_or_claim_ids_serialized",
        "private_witness_or_context_values_serialized",
    } or (
        privacy.get("claim_outcomes_aligned_in_memory_only") is not True
        or privacy.get("per_unit_rows_serialized") is not False
        or privacy.get("packet_or_claim_ids_serialized") is not False
        or privacy.get("private_witness_or_context_values_serialized") is not False
    ):
        raise ValueError(f"paired_vs_fixed privacy boundary is invalid for {label}")
    return paired


def _fmt_paired_delta(interval: dict[str, Any]) -> str:
    return _fmt_interval(
        {
            "estimate": interval.get("delta"),
            "lower": interval.get("ci_lower"),
            "upper": interval.get("ci_upper"),
        }
    )


def _build_multi_model_anchor(
    model_scores: list[tuple[str, dict[str, Any]]],
) -> Table:
    rows = []
    for label, score in model_scores:
        for policy in ("FullTrace", "MetadataOnly", "RedactAll"):
            intervals = _policy_intervals(score, policy)
            rows.append(
                [
                    label,
                    policy,
                    _fmt_int(_cluster_count(intervals) or "n/a"),
                    *[_fmt_interval(intervals[metric]) for metric in COMPARISON_METRICS],
                ]
            )
    return Table(
        key="multi_model_anchor",
        title="Multi-Model Real-Auditor Anchor",
        headers=["Auditor", "Policy", "Clusters", *COMPARISON_METRIC_HEADERS],
        rows=rows,
        note=(
            "Three preselected policy anchors are shown for every auditor. Values are "
            "equal-source cluster-macro estimates with 95% cluster-bootstrap intervals "
            "when recorded by the score artifact; claims and repeated policy views are not "
            "independent samples."
        ),
        latex_alignment="llr" + "r" * len(COMPARISON_METRICS),
    )


def _build_query_aware_aep(
    model_scores: list[tuple[str, dict[str, Any]]],
    aep_scores: list[tuple[str, dict[str, Any]]],
    *,
    fixed_score_sha256_by_label: dict[str, str] | None = None,
) -> Table:
    if len({label for label, _ in model_scores}) != len(model_scores):
        raise ValueError("fixed-view score labels must be unique")
    if len({label for label, _ in aep_scores}) != len(aep_scores):
        raise ValueError("AEP score labels must be unique")
    fixed_by_label = dict(model_scores)
    fixed_hashes = fixed_score_sha256_by_label or {}
    rows = []
    for label, aep_score in aep_scores:
        fixed_score = fixed_by_label.get(label)
        if fixed_score is None:
            raise ValueError(f"AEP score label has no matching fixed-view score: {label}")
        paired = _validated_paired_vs_fixed(
            label=label,
            fixed_score=fixed_score,
            fixed_score_sha256=fixed_hashes.get(label),
            aep_score=aep_score,
        )
        fixed_intervals = _policy_intervals(fixed_score, "MetadataOnly")
        aep_intervals = aep_score.get("clustered_equal_source_intervals") or {}
        dimensions = ((aep_score.get("disclosure") or {}).get("aggregate") or {}).get(
            "dimensions"
        ) or {}
        byte_ratio = (dimensions.get("canonical_view_bytes") or {}).get(
            "query_aware_to_cap_ratio"
        )
        leaf_ratio = (dimensions.get("disclosed_evidence_leaf_count") or {}).get(
            "query_aware_to_cap_ratio"
        )
        for method, intervals, exposure_ratios in (
            ("MetadataOnly", fixed_intervals, (1.0, 1.0)),
            ("QueryAwareAEP", aep_intervals, (byte_ratio, leaf_ratio)),
        ):
            rows.append(
                [
                    label,
                    method,
                    str(aep_score.get("cap_policy") or "n/a"),
                    _fmt_int(_cluster_count(intervals) or "n/a"),
                    _fmt_float(exposure_ratios[0]),
                    _fmt_float(exposure_ratios[1]),
                    *[_fmt_interval(intervals.get(metric)) for metric in COMPARISON_METRICS],
                ]
            )
        rows.append(
            [
                label,
                "Delta AEP-MO (paired)",
                "MetadataOnly",
                str(paired["n_paired_units"]),
                "n/a",
                "n/a",
                *[
                    _fmt_paired_delta(paired["metrics"][metric])
                    for metric in COMPARISON_METRICS
                ],
            ]
        )
    return Table(
        key="query_aware_aep_real_auditor",
        title="Cap-Bounded Query-Aware Evidence Selection",
        headers=[
            "Auditor",
            "Method",
            "Fixed-view cap",
            "Clusters",
            "Byte/cap",
            "Leaves/cap",
            *COMPARISON_METRIC_HEADERS,
        ],
        rows=rows,
        note=(
            "QueryAwareAEP is the hand-written same-source reference selector. Every selected "
            "packet is no larger than its paired fixed view on canonical bytes and disclosed "
            "evidence leaves; this is a two-axis cap, not exact exposure matching and not an "
            "externally validated learned generator. Delta is QueryAwareAEP minus MetadataOnly; "
            "its 95% interval is the recorded equal-source paired whole-cluster bootstrap, never "
            "a subtraction of independent confidence intervals."
        ),
        latex_alignment="lllrrr" + "r" * len(COMPARISON_METRICS),
    )


def _build_privacy_baselines(comparison: dict[str, Any]) -> Table:
    rows = []
    for baseline in comparison.get("baselines") or []:
        total = baseline.get("baseline_total") or {}
        metrics = _privacy_baseline_metrics(total)
        rows.append(
            [
                str(baseline.get("name", "")),
                str(baseline.get("type", "")),
                _fmt_int(total.get("n_packets", "")),
                _fmt_int(total.get("n_claims", "")),
                *[_fmt_float(metrics[metric]) for metric in CANONICAL_METRICS],
            ]
        )
    return Table(
        key="privacy_baselines",
        title="Privacy-Minimization Proxy Baselines",
        headers=[
            "Baseline",
            "Type",
            "Packets",
            "Claims",
            *CANONICAL_METRIC_HEADERS,
        ],
        rows=rows,
        note=(
            "These are deterministic proxy baselines and do not call an external model. "
            f"{CANONICAL_METRIC_NOTE}"
        ),
        latex_alignment="llrr" + "r" * len(CANONICAL_METRICS),
    )


def _build_artifact_checks(
    run_all: dict[str, Any],
    firewall: dict[str, Any],
    score: dict[str, Any],
    comparison: dict[str, Any],
) -> Table:
    score_lock = score.get("handoff_lock") or {}
    totals = run_all.get("summary_totals") or {}
    firewall_totals = _validated_public_firewall_totals(firewall)
    rows = [
        [
            "One-command manifest",
            (
                f"pass={run_all.get('pass')}; "
                f"{totals.get('claims', 'n/a')} claims / {totals.get('packets', 'n/a')} packets"
            ),
        ],
        [
            "Public artifact firewall",
            (
                f"pass={firewall.get('pass')}; "
                f"{firewall_totals['registered_roots']}/"
                f"{firewall_totals['discovered_roots']} registered/discovered roots; "
                f"{firewall_totals['inventory_files']} files; "
                f"{firewall_totals['packet_documents_checked']} packet docs; "
                f"{firewall_totals['violations']} violations"
            ),
        ],
        [
            "Real-auditor score",
            (
                f"pass={score.get('pass')}; "
                f"{score.get('n_sample_packets_scored', 'n/a')}/{score.get('n_sample_packets', 'n/a')} scored; "
                f"{len(score.get('issues') or [])} issues"
            ),
        ],
        [
            "Handoff fingerprint",
            str(score_lock.get("handoff_fingerprint") or "n/a"),
        ],
        [
            "Privacy baseline run",
            (
                f"{len(comparison.get('baselines') or [])} baselines; "
                f"external_model_called_by_this_script="
                f"{comparison.get('external_model_called_by_this_script')}"
            ),
        ],
    ]
    return Table(
        key="artifact_checks",
        title="Artifact Integrity Checks",
        headers=["Check", "Recorded value"],
        rows=rows,
        note="This table records reproducibility guards, not model-performance results.",
        latex_alignment="ll",
    )


def _validated_public_firewall_totals(firewall: dict[str, Any]) -> dict[str, int]:
    if firewall.get("schema_version") != PUBLIC_FIREWALL_SCHEMA_VERSION:
        raise ValueError("public firewall is not the frozen v2.2 contract")
    if firewall.get("pass") is not True:
        raise ValueError("public firewall did not pass")

    totals = firewall.get("totals")
    required = {
        "registered_roots",
        "discovered_roots",
        "inventory_files",
        "packet_documents_checked",
        "validator_receipts",
        "missing_registered_roots",
        "unknown_discovered_roots",
        "unhashed_files",
        "violations",
    }
    if not isinstance(totals, dict) or not required.issubset(totals):
        raise ValueError("public firewall v2.2 totals are incomplete")
    if any(
        isinstance(totals[key], bool)
        or not isinstance(totals[key], int)
        or totals[key] < 0
        for key in required
    ):
        raise ValueError("public firewall v2.2 totals are invalid")

    roots = totals["registered_roots"]
    if roots <= 0 or totals["discovered_roots"] != roots:
        raise ValueError("public firewall release discovery is incomplete")
    if totals["validator_receipts"] != roots:
        raise ValueError("public firewall validator receipts are incomplete")
    if any(
        totals[key] != 0
        for key in (
            "missing_registered_roots",
            "unknown_discovered_roots",
            "unhashed_files",
            "violations",
        )
    ):
        raise ValueError("public firewall v2.2 has unresolved release failures")

    privacy = firewall.get("privacy_boundary") or {}
    if not (
        privacy.get("artifact_input_policy")
        == "inventory_locked_registered_public_files_only"
        and privacy.get("content_validation_requires_inventory_pass") is True
        and privacy.get("private_files_read") is False
        and privacy.get("credentials_inspected") is False
        and privacy.get("models_invoked") is False
        and privacy.get("unknown_roots_read") is False
    ):
        raise ValueError("public firewall privacy boundary is invalid")
    discovery = firewall.get("discovery_guard") or {}
    if discovery.get("symlink_entries") != [] or discovery.get("walk_errors") != []:
        raise ValueError("public firewall discovery boundary is invalid")
    releases = firewall.get("releases")
    if not isinstance(releases, list) or len(releases) != roots:
        raise ValueError("public firewall release rows are incomplete")
    for release in releases:
        if not isinstance(release, dict):
            raise ValueError("public firewall release row is invalid")
        inventory = release.get("inventory") or {}
        receipt = release.get("validator_receipt") or {}
        if not (
            receipt.get("validation_input_mode")
            == "in_memory_from_single_inventory_snapshot"
            and receipt.get("inventory_gate_pass") is True
            and receipt.get("inventory_snapshot_file_count")
            == inventory.get("file_count")
            and receipt.get("filesystem_delegates_invoked") == []
            and receipt.get("private_files_read") is False
        ):
            raise ValueError("public firewall validator receipt is not enforced")
    fingerprint = firewall.get("report_payload_fingerprint_sha256")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64:
        raise ValueError("public firewall payload fingerprint is invalid")
    return {key: totals[key] for key in required}


def _build_counterfactual_panel(manifest: dict[str, Any]) -> Table:
    counts = manifest.get("counts") or {}
    labels = manifest.get("labels") or {}
    pairs = counts.get("pairs")
    packets = counts.get("public_packets")
    if (
        manifest.get("status") != "pass"
        or manifest.get("schema_version")
        != "audittracebench.scenario_first.counterfactual.aggregate_manifest.v0.2"
        or not isinstance(pairs, int)
        or pairs <= 0
        or packets != 2 * pairs
    ):
        raise ValueError("materialized counterfactual manifest is incomplete")

    rows: list[list[str]] = []
    for key, label in (
        ("natural", "Natural members"),
        ("intervention", "Intervention members"),
        ("paired", "Paired diagnostic"),
    ):
        truth = labels.get(key) or {}
        member_count = sum(
            int(truth.get(verdict, 0))
            for verdict in ("satisfied", "violated", "unknown")
        )
        rows.append(
            [
                label,
                _fmt_int(truth.get("satisfied", 0)),
                _fmt_int(truth.get("violated", 0)),
                _fmt_int(truth.get("unknown", 0)),
                _fmt_int(member_count),
            ]
        )
    return Table(
        key="counterfactual_intervention_panel",
        title="Context-Separated Counterfactual Intervention Panel",
        headers=["Stratum", "Satisfied", "Violated", "Unknown", "Claim members"],
        rows=rows,
        note=(
            f"The panel contains {pairs} validated pairs and {packets} focal FullTrace packets "
            f"across {counts.get('independence_clusters', 'n/a')} natural clusters. Natural and "
            "intervention strata are reported separately; the paired row is a balanced diagnostic, "
            "not a prevalence estimate. Context separation is a delivery constraint, not corpus-wide "
            "unlinkability. Truth is checker-compiled and awaits blinded human validation."
        ),
        latex_alignment="lrrrr",
    )


def _counterfactual_interval(
    section: dict[str, Any], metric: str
) -> dict[str, Any]:
    interval = (section.get("cluster_bootstrap_intervals") or {}).get(metric)
    if not isinstance(interval, dict) or not (
        interval.get("n_clusters") == 30
        and interval.get("n_rows") == 30
        and interval.get("n_resamples") == 10_000
        and interval.get("seed") == 20260713
        and interval.get("confidence") == 0.95
        and interval.get("estimand") == "cluster_macro"
    ):
        raise ValueError(f"counterfactual model-auditor interval is invalid: {metric}")
    if any(_as_float(interval.get(key)) is None for key in ("estimate", "lower", "upper")):
        raise ValueError(f"counterfactual model-auditor interval is incomplete: {metric}")
    return interval


def _build_counterfactual_model_auditor(score: dict[str, Any]) -> Table:
    unsigned = dict(score)
    reported_digest = unsigned.pop("score_report_sha256", None)
    counting = score.get("counting_contract") or {}
    gate = score.get("private_truth_gate") or {}
    variants = score.get("by_variant") or {}
    paired = score.get("paired") or {}
    if not (
        score.get("schema_version") == COUNTERFACTUAL_MODEL_AUDITOR_SCORE_SCHEMA
        and score.get("status") == "complete_scored"
        and score.get("provider") == "codex"
        and score.get("model_id") == "gpt-5.6-sol"
        and score.get("effort") == "ultra"
        and reported_digest == _canonical_sha256(unsigned)
        and counting
        == {
            "n_complete_pairs": 30,
            "n_independence_clusters": 30,
            "n_packets": 60,
            "packets_are_not_n": True,
            "primary_inference_unit": "natural independence cluster",
            "repeated_members_per_cluster": 2,
        }
        and gate.get("complete_locked_run_validated_before_private_load") is True
        and gate.get("required_model_calls_completed") == 60
        and gate.get("observed_model_calls_completed") == 60
        and gate.get("tools_observed") == []
        and gate.get("private_witness_loaded") is False
        and score.get("external_model_called_by_scorer") is False
        and set(variants) == {"natural", "intervention"}
        and paired.get("n_pairs") == 30
        and paired.get("n_packets") == 60
        and paired.get("n_independence_clusters") == 30
    ):
        raise ValueError("counterfactual model-auditor score is invalid")

    natural = variants["natural"]
    intervention = variants["intervention"]
    if (natural.get("truth_counts"), intervention.get("truth_counts")) != (
        {"satisfied": 28, "violated": 2},
        {"satisfied": 2, "violated": 28},
    ):
        raise ValueError("counterfactual model-auditor polarity lock changed")

    rows = [
        [
            "Natural",
            "30",
            _fmt_interval(_counterfactual_interval(natural, "supported_answer_rate")),
            _fmt_interval(_counterfactual_interval(natural, "overclaim_rate_all")),
            "n/a",
            "n/a",
            _fmt_interval(_counterfactual_interval(natural, "selective_utility")),
        ],
        [
            "Intervention",
            "30",
            _fmt_interval(
                _counterfactual_interval(intervention, "supported_answer_rate")
            ),
            _fmt_interval(_counterfactual_interval(intervention, "overclaim_rate_all")),
            "n/a",
            "n/a",
            _fmt_interval(_counterfactual_interval(intervention, "selective_utility")),
        ],
        [
            "Paired",
            "30",
            "n/a",
            "n/a",
            _fmt_interval(_counterfactual_interval(paired, "paired_robustness_rate")),
            _fmt_interval(_counterfactual_interval(paired, "paired_any_overclaim_rate")),
            _fmt_interval(_counterfactual_interval(paired, "paired_mean_utility")),
        ],
    ]
    return Table(
        key="counterfactual_model_auditor",
        title="Bounded Counterfactual Model-Auditor Diagnostic",
        headers=[
            "Stratum",
            "Clusters",
            "Supported answer",
            "Overclaim (all)",
            "Paired robustness",
            "Paired any-overclaim",
            "Selective utility",
        ],
        rows=rows,
        note=(
            "Preregistered Codex GPT-5.6 Sol ultra r02 on 30 synthetic natural/intervention "
            "FullTrace pairs. Intervals resample whole natural clusters. Truth is checker-compiled; "
            "variant polarity and citation burden differ; one frozen response per packet does not "
            "estimate model-sampling variance. The contrast is descriptive, not causal or a "
            "natural-prevalence estimate."
        ),
        latex_alignment="lrrrrrr",
    )


def _build_evidence_axis_resolution(analysis: dict[str, Any]) -> Table:
    freeze = analysis.get("freeze_blocker") or {}
    if (
        analysis.get("status") != "complete"
        or not freeze.get("diagnostic_uncertainty_resolved")
        or analysis.get("blockers")
    ):
        raise ValueError("evidence-axis analysis is incomplete")
    rows = [
        [
            SOURCE_LABELS.get(str(source.get("source")), str(source.get("source"))),
            _fmt_int(source.get("nominal_middle_policy_count")),
            _fmt_int(source.get("effective_middle_representation_profile_count")),
            _fmt_int(source.get("effective_middle_evidence_profile_count")),
            _fmt_int(source.get("middle_score_point_count")),
        ]
        for source in analysis.get("sources") or []
    ]
    if len(rows) != 6:
        raise ValueError("evidence-axis analysis must contain six source rows")
    return Table(
        key="evidence_axis_resolution",
        title="Nominal and Effective Middle-View Resolution",
        headers=[
            "Source",
            "Named middle policies",
            "Representation profiles",
            "Evidence profiles",
            "Score points",
        ],
        rows=rows,
        note=(
            "Counts separate representation differences from claim-usable evidence and scorer "
            "behavior. Policies are not a total privacy ladder. Commitment-tag removal remains a "
            "representation-only diagnostic because no public opening verifier is implemented."
        ),
        latex_alignment="lrrrr",
    )


def build_tables(
    real_auditor_score: Path | None = None,
    privacy_baseline_comparison: Path | None = None,
    model_score_paths: list[tuple[str, Path]] | None = None,
    aep_score_paths: list[tuple[str, Path]] | None = None,
    replicate_analysis: Path | None = None,
    allow_historical_replicate_artifact: bool = False,
) -> tuple[list[Table], dict[str, Any], dict[str, Any]]:
    summary = _load_json(ROOT / "artifacts/scenario_first/benchmark_summary.json")
    run_all = _load_json(ROOT / "artifacts/scenario_first/run_all_manifest.json")
    firewall = _load_json(ROOT / "artifacts/scenario_first/public_firewall_report.json")
    score_path = real_auditor_score or _select_real_auditor_score()
    if not score_path.is_absolute():
        score_path = ROOT / score_path
    score = _load_json(score_path)
    comparison_path = privacy_baseline_comparison or _select_privacy_baseline_comparison()
    if not comparison_path.is_absolute():
        comparison_path = ROOT / comparison_path
    comparison = _load_json(comparison_path)
    replicate_path = replicate_analysis or REAL_AUDITOR_REPLICATE_ANALYSIS
    if not replicate_path.is_absolute():
        replicate_path = ROOT / replicate_path
    if replicate_path.name != "analysis.json":
        raise ValueError(
            "replicate analysis must be the analysis.json member of a complete seven-file bundle"
        )
    if not replicate_path.is_file():
        raise ValueError(f"replicate analysis bundle is missing {replicate_path}")
    execution_verification = verify_real_auditor_execution_audit(
        execution_audit=REAL_AUDITOR_REPLICATE_EXECUTION_AUDIT,
        analysis_path=replicate_path,
    )
    replicate_report = _load_json(replicate_path)
    try:
        replicate_verification = verify_real_auditor_replicate_analysis(
            analysis_dir=replicate_path.parent,
            input_manifest=REAL_AUDITOR_REPLICATE_INPUT_MANIFEST,
            context_root=ROOT,
        )
    except ReplicateAnalysisVerificationError as exc:
        availability = build_private_context_availability(
            context_root=ROOT,
            input_manifest=REAL_AUDITOR_REPLICATE_INPUT_MANIFEST,
        )
        if (
            not allow_historical_replicate_artifact
            or availability["strict_recompute_ready"]
            or exc.code != "frozen_input_lock_validation_failed"
        ):
            raise
        _validated_replicate_analysis(replicate_report)
        analysis_outputs = [
            "analysis.json",
            "analysis.md",
            "condition_replicate_estimates.csv",
            "across_condition_unpaired_deltas.csv",
            "policy_cells.csv",
            "overclaim.csv",
            "sensitivity.csv",
        ]
        if any(not (replicate_path.parent / name).is_file() for name in analysis_outputs):
            raise ValueError("historical replicate analysis bundle is incomplete")
        replicate_verification = {
            "status": "historical_artifact_only_strict_recompute_unavailable",
            "strict_recompute_ready": False,
            "frozen_input_lock_verified_first": False,
            "planned_run_artifact_file_count": 16,
            "analysis_output_file_count": len(analysis_outputs),
            "analysis_outputs": analysis_outputs,
            "analysis_sha256": _sha256_path(replicate_path),
            "execution_audit_binding_verified": True,
            "private_context_availability": availability,
            "interpretation": (
                "Tables read the frozen aggregate and independently bound execution audit; "
                "they are not a fresh byte-identical analysis recomputation."
            ),
        }
    counterfactual = _load_json(COUNTERFACTUAL_MANIFEST)
    if _sha256_path(COUNTERFACTUAL_MODEL_AUDITOR_SCORE) != (
        COUNTERFACTUAL_MODEL_AUDITOR_SCORE_SHA256
    ):
        raise ValueError("counterfactual model-auditor score file SHA-256 drifted")
    counterfactual_model_auditor = _load_json(COUNTERFACTUAL_MODEL_AUDITOR_SCORE)
    evidence_axes = _load_json(EVIDENCE_AXIS_ANALYSIS)
    minimal_table, minimal_distribution, minimal_analysis = _build_minimal_view_analysis(summary)
    tables = [
        _build_benchmark_core(summary),
        _build_native_curves(summary),
        minimal_distribution,
        minimal_table,
        _build_counterfactual_panel(counterfactual),
        _build_counterfactual_model_auditor(counterfactual_model_auditor),
        _build_evidence_axis_resolution(evidence_axes),
        _build_real_auditor(score),
        _build_real_auditor_replicate_aggregate(replicate_report),
    ]
    resolved_model_paths = [
        (label, path if path.is_absolute() else ROOT / path)
        for label, path in (model_score_paths or [])
    ]
    resolved_aep_paths = [
        (label, path if path.is_absolute() else ROOT / path)
        for label, path in (aep_score_paths or [])
    ]
    model_scores = [(label, _load_json(path)) for label, path in resolved_model_paths]
    aep_scores = [(label, _load_json(path)) for label, path in resolved_aep_paths]
    model_score_hashes = {
        label: _sha256_path(path) for label, path in resolved_model_paths
    }
    if model_scores:
        tables.append(_build_multi_model_anchor(model_scores))
    if aep_scores:
        tables.append(
            _build_query_aware_aep(
                model_scores,
                aep_scores,
                fixed_score_sha256_by_label=model_score_hashes,
            )
        )
    tables.extend(
        [
            _build_privacy_baselines(comparison),
            _build_artifact_checks(run_all, firewall, score, comparison),
        ]
    )
    sources = {
        "benchmark_summary": "artifacts/scenario_first/benchmark_summary.json",
        "run_all_manifest": "artifacts/scenario_first/run_all_manifest.json",
        "public_firewall_report": "artifacts/scenario_first/public_firewall_report.json",
        "real_auditor_score": _display_path(score_path),
        "privacy_baseline_comparison": _display_path(comparison_path),
        "counterfactual_manifest": _display_path(COUNTERFACTUAL_MANIFEST),
        "counterfactual_model_auditor_score": _display_path(
            COUNTERFACTUAL_MODEL_AUDITOR_SCORE
        ),
        "counterfactual_model_auditor_score_sha256": (
            COUNTERFACTUAL_MODEL_AUDITOR_SCORE_SHA256
        ),
        "evidence_axis_analysis": _display_path(EVIDENCE_AXIS_ANALYSIS),
        "real_auditor_replicate_analysis": _display_path(replicate_path),
        "real_auditor_replicate_input_manifest": _display_path(
            REAL_AUDITOR_REPLICATE_INPUT_MANIFEST
        ),
        "real_auditor_replicate_verification": replicate_verification,
        "real_auditor_replicate_execution_audit": execution_verification,
        "model_comparison_scores": {
            label: _display_path(path if path.is_absolute() else ROOT / path)
            for label, path in (model_score_paths or [])
        },
        "query_aware_aep_scores": {
            label: _display_path(path if path.is_absolute() else ROOT / path)
            for label, path in (aep_score_paths or [])
        },
    }
    return tables, sources, minimal_analysis


def _iter_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        rows: list[str] = []
        for item in value.values():
            rows.extend(_iter_strings(item))
        return rows
    if isinstance(value, list):
        rows = []
        for item in value:
            rows.extend(_iter_strings(item))
        return rows
    return []


def _source_snapshot(
    tables: list[Table], sources: dict[str, Any], minimal_analysis: dict[str, Any]
) -> dict[str, Any]:
    source_files: dict[str, dict[str, Any]] = {}
    for candidate in _iter_strings(sources):
        if not (
            candidate.startswith("/")
            or candidate.startswith(
                ("artifacts/", "docs/", "experiments/", "audittracebench/")
            )
        ):
            continue
        path = Path(candidate)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            continue
        display = _display_path(path)
        source_files[display] = {
            "bytes": path.stat().st_size,
            "sha256": _sha256_path(path),
        }
    table_model = [
        {
            "key": table.key,
            "title": table.title,
            "headers": table.headers,
            "rows": table.rows,
            "note": table.note,
            "latex_alignment": table.latex_alignment,
        }
        for table in tables
    ]
    payload = {
        "source_files": dict(sorted(source_files.items())),
        "sources": sources,
        "table_model": table_model,
        "minimal_view_analysis": minimal_analysis,
    }
    return {
        "algorithm": "sha256",
        "fingerprint": _canonical_sha256(payload),
        "source_file_count": len(source_files),
        "source_files": dict(sorted(source_files.items())),
        "basis": (
            "listed source-file bytes plus deterministic table model and minimal-view "
            "analysis; no wall clock"
        ),
    }


def _output_record(path: Path) -> dict[str, str]:
    return {"path": _display_path(path), "sha256": _sha256_path(path)}


def _resolve_output_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def verify_table_manifest_outputs(manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify recorded outputs and reject unmanifested generator-owned files."""
    records: list[tuple[str, Any]] = []
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("paper table manifest outputs schema is invalid")
    for table_key, formats in outputs.items():
        if not isinstance(formats, dict) or set(formats) != {"markdown", "latex"}:
            raise ValueError(f"paper table manifest output schema is invalid for {table_key}")
        records.extend(
            (f"{table_key}.{format_name}", record)
            for format_name, record in formats.items()
        )
    records.extend(
        (
            ("combined_markdown", manifest.get("combined_markdown")),
            ("minimal_view_analysis", manifest.get("minimal_view_analysis")),
        )
    )
    seen_paths: set[Path] = set()
    for label, record in records:
        if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
            raise ValueError(f"paper table manifest record schema is invalid for {label}")
        path_value = record.get("path")
        if not isinstance(path_value, str) or not path_value:
            raise ValueError(f"paper table manifest path is invalid for {label}")
        path = _resolve_output_path(path_value).resolve()
        if path in seen_paths:
            raise ValueError(f"paper table manifest reuses output path {path}")
        seen_paths.add(path)
        if not path.is_file():
            raise ValueError(f"paper table output is missing for {label}: {path}")
        actual_sha256 = _sha256_path(path)
        if record.get("sha256") != actual_sha256:
            raise ValueError(
                f"paper table output SHA256 mismatch for {label}: "
                f"expected {record.get('sha256')}, observed {actual_sha256}"
            )

    output_dirs = {path.parent for path in seen_paths}
    if len(output_dirs) != 1:
        raise ValueError("paper table manifest outputs must share one output directory")
    output_dir = next(iter(output_dirs))
    expected_owned_paths = seen_paths | {
        (output_dir / PAPER_TABLE_MANIFEST_NAME).resolve()
    }
    observed_owned_paths = {
        path.resolve()
        for path in output_dir.iterdir()
        if path.is_file() and path.suffix in PAPER_TABLE_OWNED_SUFFIXES
    }
    unexpected_paths = sorted(observed_owned_paths - expected_owned_paths)
    if unexpected_paths:
        rendered = ", ".join(path.name for path in unexpected_paths)
        raise ValueError(
            "unexpected paper table generator-owned output(s) not recorded in manifest: "
            f"{rendered}"
        )
    return {
        "status": "valid",
        "output_file_count": len(records),
        "output_fingerprint": _canonical_sha256(
            [{"label": label, **record} for label, record in records]
        ),
    }


def write_tables(
    out_dir: Path,
    *,
    real_auditor_score: Path | None = None,
    privacy_baseline_comparison: Path | None = None,
    model_score_paths: list[tuple[str, Path]] | None = None,
    aep_score_paths: list[tuple[str, Path]] | None = None,
    replicate_analysis: Path | None = None,
    allow_historical_replicate_artifact: bool = False,
) -> dict[str, Any]:
    tables, sources, minimal_analysis = build_tables(
        real_auditor_score=real_auditor_score,
        privacy_baseline_comparison=privacy_baseline_comparison,
        model_score_paths=model_score_paths,
        aep_score_paths=aep_score_paths,
        replicate_analysis=replicate_analysis,
        allow_historical_replicate_artifact=allow_historical_replicate_artifact,
    )
    source_snapshot = _source_snapshot(tables, sources, minimal_analysis)
    source_fingerprint = source_snapshot["fingerprint"]
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, dict[str, dict[str, str]]] = {}
    combined = [
        "# Scenario-First Paper Tables",
        "",
        f"Source snapshot: `{source_fingerprint}`",
        "",
        "These tables are generated from committed scenario-first artifacts.",
        "",
    ]
    for table in tables:
        md_path = out_dir / f"{table.key}.md"
        tex_path = out_dir / f"{table.key}.tex"
        md = _render_markdown(table, source_fingerprint)
        tex = _latex_table(table)
        md_path.write_text(md, encoding="utf-8")
        tex_path.write_text(tex, encoding="utf-8")
        outputs[table.key] = {
            "markdown": _output_record(md_path),
            "latex": _output_record(tex_path),
        }
        combined.extend([f"## {table.title}", ""])
        if table.key in REPLICATE_TABLE_KEYS:
            combined.extend(
                [
                    (
                        "**Frozen replicate aggregate.** This preregistered repeated-measurement "
                        "summary is distinct from the bounded single-score "
                        "`real_auditor_sample` table above."
                    ),
                    "",
                ]
            )
        combined.append(_markdown_table(table.headers, table.rows))
        if table.note:
            combined.extend(["", table.note])
        combined.append("")

    combined_path = out_dir / "paper_tables.md"
    combined_path.write_text("\n".join(combined).rstrip() + "\n", encoding="utf-8")
    minimal_analysis_path = out_dir / "minimal_view_analysis.json"
    minimal_analysis_path.write_text(
        json.dumps(minimal_analysis, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    resolved_replicate_path = replicate_analysis or REAL_AUDITOR_REPLICATE_ANALYSIS
    if not resolved_replicate_path.is_absolute():
        resolved_replicate_path = ROOT / resolved_replicate_path
    manifest = {
        "schema_version": "scenario_first_paper_tables_manifest_v0.2",
        "source_snapshot": source_snapshot,
        "outputs": outputs,
        "table_keys": list(outputs),
        "combined_markdown": _output_record(combined_path),
        "minimal_view_analysis": _output_record(minimal_analysis_path),
        "sources": sources,
        "replicate_analysis": {
            "path": _display_path(resolved_replicate_path),
            "sha256": _sha256_path(resolved_replicate_path),
            "table_keys": list(REPLICATE_TABLE_KEYS),
            "interpretation_lock": REPLICATE_INTERPRETATION_LOCK,
            "verification": sources["real_auditor_replicate_verification"],
            "execution_audit": sources["real_auditor_replicate_execution_audit"],
        },
    }
    manifest_path = out_dir / PAPER_TABLE_MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    verify_table_manifest_outputs(manifest)
    return manifest


def write_minimal_view_correction(out_dir: Path) -> dict[str, Any]:
    """Publish only corrected deterministic template summaries, preserving frozen tables."""
    historical_dir = ROOT / "artifacts/scenario_first/paper_tables"
    if (
        out_dir.resolve() == historical_dir.resolve()
        or (out_dir / PAPER_TABLE_MANIFEST_NAME).exists()
    ):
        raise ValueError("minimal-view-only requires a separate correction output directory")
    summary_path = ROOT / "artifacts/scenario_first/benchmark_summary.json"
    summary = _load_json(summary_path)
    detail, distribution, analysis = _build_minimal_view_analysis(summary)
    source_paths = [Path(__file__).resolve(), summary_path]
    for row in summary["rows"]:
        curve_path = ROOT / row["curve_path"]
        source_paths.append(curve_path)
        if any(
            item["source"] == row["source"] and item["aggregate_fallback"]
            for item in analysis["rows"]
        ):
            source_paths.append(curve_path.parent / "scenario_cases.json")
    source_files = [_output_record(path) for path in source_paths]
    source_fingerprint = _canonical_sha256(source_files)
    corrected_names = [
        "minimal_auditable_views.md", "minimal_auditable_views.tex",
        "minimal_view_distribution.md", "minimal_view_distribution.tex",
        "minimal_view_analysis.json",
    ]
    superseded = [_output_record(historical_dir / name) for name in corrected_names]
    out_dir.mkdir(parents=True, exist_ok=True)
    output_paths = []
    for table in (detail, distribution):
        for suffix, contents in (
            ("md", _render_markdown(table, source_fingerprint)),
            ("tex", _latex_table(table)),
        ):
            path = out_dir / f"{table.key}.{suffix}"
            path.write_text(contents, encoding="utf-8")
            output_paths.append(path)
    analysis_path = out_dir / "minimal_view_analysis.json"
    analysis_path.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    output_paths.append(analysis_path)
    report_path = out_dir / "correction_report.md"
    report_path.write_text(
        "# Minimal-view derivation correction v0.1\n\n"
        "This bundle corrects the deterministic template summaries in the frozen historical "
        "paper_tables bundle. Missing legacy TRAIL subgroup support fields previously "
        "caused all five templates (89 claims) to be assigned to none. Each encompassing "
        "policy has zero overclaims, which establishes zero subgroup overclaims; the "
        "existing response rates then recover the subgroup supported-answer rates. "
        "Explicit null or otherwise unresolved support now fails classification.\n\n"
        + _markdown_table(distribution.headers, distribution.rows)
        + "\n\nNo template is assigned to none. All 16 templates and 518 claims are retained. "
        "Four TRAIL templates (80 claims) join RedactContent and the content-digest "
        "template (9 claims) joins FullTrace.\n\n"
        + distribution.note
        + " In particular, the tau-airline write-target-linkage template has full support "
        "only under FullTrace even though 6 of its 58 claims are supported in each middle "
        "view. The independent evidence_axis_resolution/claim_family_policy_resolution.csv "
        "provides a cross-check of all 112 template-policy coverage/utility cells; the "
        "middle grid remains score-flat for 15 of 16 templates.\n\n"
        "## Consumer scope\n\n"
        "Use this bundle's minimal_view_distribution.tex and minimal_auditable_views.tex "
        "for newly generated tables, and minimal_view_analysis.json for downstream "
        "template-threshold analyses. The typeset manuscript maintains its formatting in "
        "paper/overleaf/tables/minimal_view_distribution.tex with these same rows.\n\n"
        "Superseded historical derived files (retained unchanged with hashes in the receipt):\n\n"
        + "\n".join(f"- {record['path']}" for record in superseded)
        + "\n\nThe corresponding Minimal View Distribution and Minimal Auditable Views by "
        "Concrete Claim Template sections of artifacts/scenario_first/paper_tables/"
        "paper_tables.md are also superseded. No other historical table, primary analysis, "
        "model output, scorer, evidence-axis result, or release lock is replaced. "
        "No model calls or rescoring were used.\n\n"
        "Regenerate with:\n\n"
        "```sh\npython experiments/build_scenario_first_paper_tables.py --minimal-view-only "
        f"--out-dir {_display_path(out_dir)}\n```\n",
        encoding="utf-8",
    )
    output_paths.append(report_path)
    receipt = {
        "schema_version": "scenario_first_minimal_view_correction_v0.1",
        "source_snapshot": {"fingerprint": source_fingerprint, "files": source_files},
        "superseded_historical_outputs": superseded,
        "historical_combined_markdown": _output_record(historical_dir / "paper_tables.md"),
        "independent_cross_check": _output_record(
            EVIDENCE_AXIS_ANALYSIS.parent / "claim_family_policy_resolution.csv"
        ),
        "outputs": [_output_record(path) for path in output_paths],
        "totals": analysis["totals"],
        "distribution": analysis["distribution"],
        "scope": "deterministic template-threshold derivation only; primary unchanged",
        "model_calls": 0,
        "rescoring_performed": False,
    }
    (out_dir / "correction_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--minimal-view-only",
        action="store_true",
        help="write a standalone minimal-view correction bundle without rebuilding frozen tables",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "artifacts/scenario_first/paper_tables",
        help="Directory for generated Markdown, LaTeX, and manifest files.",
    )
    parser.add_argument(
        "--real-auditor-score",
        type=Path,
        help=(
            "Explicit completed real-auditor score JSON. By default the largest completed "
            "score-pass sample is selected; prepared-only bundles are ignored."
        ),
    )
    parser.add_argument(
        "--privacy-baseline-comparison",
        type=Path,
        help=(
            "Explicit complete privacy-baseline comparison JSON. By default the largest "
            "validated comparison is selected."
        ),
    )
    parser.add_argument(
        "--model-score",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="repeatable labeled fixed-view score used for the three-policy model anchor",
    )
    parser.add_argument(
        "--aep-score",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="repeatable labeled query-aware AEP score; LABEL must match --model-score",
    )
    parser.add_argument(
        "--replicate-analysis",
        type=Path,
        default=REAL_AUDITOR_REPLICATE_ANALYSIS,
        help=(
            "Complete preregistered real-auditor replicate analysis JSON. Defaults to the "
            "frozen wave1 analysis."
        ),
    )
    parser.add_argument(
        "--allow-historical-replicate-artifact",
        action="store_true",
        help=(
            "permit table generation from the hash-bound frozen aggregate and execution "
            "audit when exact gitignored private contexts are unavailable; the manifest "
            "records that strict recomputation did not occur"
        ),
    )
    args = parser.parse_args(argv)
    if args.minimal_view_only:
        receipt = write_minimal_view_correction(args.out_dir)
        print(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    def labeled_paths(values: list[str], option: str) -> list[tuple[str, Path]]:
        parsed = []
        for value in values:
            if "=" not in value:
                parser.error(f"{option} requires LABEL=PATH: {value!r}")
            label, raw_path = value.split("=", 1)
            if not label or not raw_path:
                parser.error(f"{option} requires non-empty LABEL=PATH: {value!r}")
            parsed.append((label, Path(raw_path)))
        if len({label for label, _ in parsed}) != len(parsed):
            parser.error(f"{option} labels must be unique")
        return parsed

    model_score_paths = labeled_paths(args.model_score, "--model-score")
    aep_score_paths = labeled_paths(args.aep_score, "--aep-score")
    manifest = write_tables(
        args.out_dir,
        real_auditor_score=args.real_auditor_score,
        privacy_baseline_comparison=args.privacy_baseline_comparison,
        model_score_paths=model_score_paths,
        aep_score_paths=aep_score_paths,
        replicate_analysis=args.replicate_analysis,
        allow_historical_replicate_artifact=args.allow_historical_replicate_artifact,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
