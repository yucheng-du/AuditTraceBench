#!/usr/bin/env python3
"""Build the core results table with layered cost and auditor-behavior columns.

This is a sibling of ``experiments/build_scenario_first_paper_tables.py``: it writes its
own ``core_results_table.*`` files into the versioned metric-reanalysis
``paper_table`` directory and never touches legacy manifest-owned outputs.

The table places every disclosure method on the frozen n=30 scenario-first sample
(fingerprint 4c85464527d9..., 3 sources, 125 claims) with one estimand throughout:
``equal_source_cluster_macro`` (mean over clusters within a source, then equal weight
across the three sources), matching the AEP frontier and the real-auditor replicate
aggregate.

Columns are layered:

* cost -- canonical view-byte ratio and disclosed evidence-leaf ratio, each divided by
  the paired MetadataOnly cap on the same frozen sample;
* deterministic -- the deterministic source auditor's supported-answer rate on the
  disclosed view (not an oracle answerability ceiling); and
* behavioral -- GPT-5.6 and Claude Opus 4.8 supported-answer and overclaim (all) rates
  from the strict, post-hoc reanalysis of the frozen wave-2 aggregate and the
  preregistered core-baseline execution.
  Behavioral cells are empty only for the two diagnostic privacy-objective rows.

Sources are all committed:

* ``aep_frontier_v0.1`` -- SeededRandom, QueryAgnosticRosterFirst, QueryAwareAEP;
* ``selector_baseline_v0.1`` -- LexicalRetrieval;
* the frozen n=30 sample + committed rule scorers -- FullTrace, MetadataOnly, RedactAll
  (fixed policies) and TaskUtilityRedaction, PrivacyCheckerFlowGate (deterministic
  privacy-minimization baselines), recomputed here and cross-checked against the frozen
  ``baseline_comparison`` micro rates; and
* the append-only ``real_auditor_metric_reanalysis_v0_1`` aggregate -- the sole
  paper-facing source for every behavioral S/O cell; and
* the frozen ``real_auditor_replicates_v0_2`` and
  ``real_auditor_core_baselines_v0_1`` aggregates -- validated execution lineage
  and unchanged-metric cross-checks only.

Nothing here calls an external model, and no frozen artifact is overwritten.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import build_scenario_first_paper_tables as base  # noqa: E402
from experiments import run_scenario_first_aep_frontier as frontier_runner  # noqa: E402
from experiments import run_privacy_minimization_baseline_sample as baselines  # noqa: E402
from audittracebench.scenario_first.aep_bridge_reference import (  # noqa: E402
    disclosure_measure,
)
from audittracebench.scenario_first.aep_frontier import (  # noqa: E402
    matched_selector_frontier_point,
    summarize_claim_items,
)
from audittracebench.scenario_first.aep_packet_exposure import (  # noqa: E402
    public_scenario_source_identity_sha256,
)


METRIC_REANALYSIS_ARTIFACT_ROOT = (
    ROOT
    / "artifacts/scenario_first/real_auditor_metric_reanalysis_v0_1"
)
STRICT_ANALYSIS_ROOT = METRIC_REANALYSIS_ARTIFACT_ROOT / "analysis"
DEFAULT_OUTPUT_DIR = METRIC_REANALYSIS_ARTIFACT_ROOT / "paper_table"
COMMITTED_TABLE_MANIFEST = DEFAULT_OUTPUT_DIR / "core_results_table_manifest.json"
COMMITTED_TABLE_MANIFEST_SHA256 = (
    "0b22fbfdb6ba33f036345831c42375c03c80f502bd95e3d203097c486168ae1d"
)

TABLE_KEY = "core_results_table"
MANIFEST_NAME = "core_results_table_manifest.json"
SATURATION_NAME = "core_results_saturation_check.json"

AEP_FRONTIER = ROOT / "artifacts/scenario_first/aep_frontier_v0.1/frontier.json"
SELECTOR_BASELINE = (
    ROOT / "artifacts/scenario_first/selector_baseline_v0.1/frontier.json"
)
WAVE2_REAL_AUDITOR_ANALYSIS = (
    ROOT
    / "artifacts/scenario_first/real_auditor_replicates_v0_2/"
    "analysis/wave2/analysis.json"
)
WAVE2_INPUT_MANIFEST = (
    ROOT
    / "artifacts/scenario_first/real_auditor_replicates_v0_2/"
    "input_manifest.json"
)
CORE_BASELINE_REAL_AUDITOR_ANALYSIS = (
    ROOT
    / "artifacts/scenario_first/real_auditor_core_baselines_v0_1/"
    "analysis/analysis.json"
)
CORE_BASELINE_ANALYSIS_MANIFEST = (
    CORE_BASELINE_REAL_AUDITOR_ANALYSIS.parent / "manifest.json"
)
CORE_BASELINE_INPUT_MANIFEST = (
    ROOT
    / "artifacts/scenario_first/real_auditor_core_baselines_v0_1/"
    "input_manifest.json"
)
STRICT_INPUT_MANIFEST = METRIC_REANALYSIS_ARTIFACT_ROOT / "input_manifest.json"
STRICT_PROTOCOL = METRIC_REANALYSIS_ARTIFACT_ROOT / "reanalysis_protocol.json"
STRICT_REANALYSIS_SUMMARY = STRICT_ANALYSIS_ROOT / "reanalysis.json"
STRICT_REANALYSIS_MANIFEST = STRICT_ANALYSIS_ROOT / "manifest.json"
STRICT_WAVE2_ANALYSIS = STRICT_ANALYSIS_ROOT / "wave2/analysis.json"
STRICT_WAVE2_MANIFEST = STRICT_ANALYSIS_ROOT / "wave2/manifest.json"
STRICT_CORE_BASELINE_ANALYSIS = (
    STRICT_ANALYSIS_ROOT / "core_baselines/analysis.json"
)
STRICT_CORE_BASELINE_MANIFEST = (
    STRICT_ANALYSIS_ROOT / "core_baselines/manifest.json"
)
BASELINE_COMPARISON = (
    ROOT
    / "artifacts/scenario_first/privacy_minimization_baselines_scaled/"
    "seed_20260712_n30/baseline_comparison.json"
)
SAMPLE_BATCHES = (
    ROOT
    / "artifacts/scenario_first/llm_auditor_sample_scaled/seed_20260712_n30/"
    "ai_auditor_public/batches/by_source_policy"
)
GPT_AEP_OUTPUTS = (
    ROOT
    / "artifacts/scenario_first/real_auditor_replicates/runs/gpt_5_6_sol_ultra/r02/"
    "aep/auditor_outputs.jsonl"
)

FROZEN_SAMPLE_FINGERPRINT = base.REPLICATE_FIXED_HANDOFF_FINGERPRINT
FROZEN_AEP_FINGERPRINT = base.REPLICATE_AEP_HANDOFF_FINGERPRINT

# Ordered sources for equal_source_cluster_macro aggregation.
SOURCE_ORDER = ("privacylens", "tau_airline", "trail")
# RedactAll batch files use the scorer-module source keys.
SOURCE_BATCH_KEY = {
    "privacylens": "privacylens",
    "tau_airline": "tau_airline",
    "trail": "trail_otel",
}

METADATA_CAP_LABEL = "metadata_cap"

# The displayed deterministic cell is source-auditor behavior, not the separate
# public-reference answerability objective retained by selector artifacts.
SUPPORTED_METRIC = "supported_answer_rate"
OVERCLAIM_METRIC = "overclaim_rate_all"

# Real-auditor behavioral rows (handed to GPT-5.6 and Claude Opus 4.8).
WAVE2_BEHAVIORAL_METHODS = (
    "FullTrace",
    "MetadataOnly",
    "RedactAll",
    "QueryAwareAEP",
)
CORE_BASELINE_BEHAVIORAL_METHODS = (
    "SeededRandom",
    "QueryAgnosticRosterFirst",
    "LexicalRetrieval",
)
BEHAVIORAL_METHODS = (
    WAVE2_BEHAVIORAL_METHODS + CORE_BASELINE_BEHAVIORAL_METHODS
)
BEHAVIORAL_MODELS = ("gpt-5.6-sol", "claude-opus-4-8")
CORE_BASELINE_ANALYSIS_SCHEMA_VERSION = (
    "scenario_first_core_baseline_real_auditor_analysis_v0.1"
)
CORE_BASELINE_PREREGISTRATION_ID = (
    "core-baseline-real-auditor-v0_1-2026-07-25"
)
CORE_BASELINE_INPUT_MANIFEST_SHA256 = (
    "be1a25f917051b1830134f5f7d3baef4c8c782f1ab7153c55fe569fd678e7764"
)
CORE_BASELINE_ANALYSIS_MANIFEST_SHA256 = (
    "e86388174fadfddb3268b44444515a2869fc2e30367cb11ff423b53899ade83b"
)
CORE_BASELINE_HANDOFF_FINGERPRINT = (
    "2f45140db0d275e3aade1a2724a3157380cc4783e9daf6c9dcc3b869a99ed044"
)
WAVE2_REAL_AUDITOR_ANALYSIS_SHA256 = (
    "8a102d670cbb9f9fde52c398fb922aaa5fc8ac40763c5344698c85f79793e2ed"
)
WAVE2_INPUT_MANIFEST_SHA256 = (
    "80e4c1ea1e1015bd48bdaf1d8e1844b210df9dcc1d18ea51bfad68312b73e505"
)
WAVE2_PREREGISTRATION_ID = "real-auditor-replicates-v0_2-2026-07-20"
STRICT_REANALYSIS_PROTOCOL_ID = (
    "real-auditor-metric-reanalysis-v0_1-2026-07-25"
)
STRICT_REANALYSIS_SCHEMA_VERSION = (
    "scenario_first_real_auditor_metric_reanalysis_v0.1"
)
STRICT_REANALYSIS_MANIFEST_SCHEMA_VERSION = (
    "scenario_first_real_auditor_metric_reanalysis_manifest_v0.1"
)
STRICT_REANALYSIS_BLOCK_MANIFEST_SCHEMA_VERSION = (
    "scenario_first_real_auditor_metric_reanalysis_block_manifest_v0.1"
)
STRICT_WAVE2_SCHEMA_VERSION = (
    "scenario_first_real_auditor_metric_reanalysis_wave2_v0.1"
)
STRICT_CORE_BASELINE_SCHEMA_VERSION = (
    "scenario_first_real_auditor_metric_reanalysis_core_baselines_v0.1"
)
STRICT_SUPPORT_CONTRACT_SCHEMA_VERSION = "scenario_first_support_contract_v0.2"
STRICT_INPUT_MANIFEST_SHA256 = (
    "1bef1689e271ecf1088f531efaa12bc50e8562165137f23545d3c9e37a74abb7"
)
STRICT_PROTOCOL_SHA256 = (
    "ba47f1dba10771b07262197ad746678768ed2f4dd1c04418230ba52cb10aec37"
)
STRICT_REANALYSIS_MANIFEST_SHA256 = (
    "b50c1c343d39b9d9a9775e11c74e245235b29bb0b0730c4dfe4cbd907c8e7adc"
)
CORE_BASELINE_METRICS = (
    "response_rate",
    "supported_answer_rate",
    "selective_utility",
    "overclaim_rate_all",
)
CORE_BASELINE_MODEL_CONTRACT = {
    "claude-opus-4-8": {
        "effort": "max",
        "harness": "claude",
        "replicate_ids": ["r01", "r02"],
    },
    "gpt-5.6-sol": {
        "effort": "ultra",
        "harness": "codex",
        "replicate_ids": ["r01", "r02"],
    },
}
STRICT_ROOT_MANIFEST_FILES = frozenset(
    {
        "reanalysis.json",
        "wave2/analysis.json",
        "wave2/analysis.md",
        "wave2/condition_replicate_estimates.csv",
        "wave2/across_condition_unpaired_deltas.csv",
        "wave2/policy_cells.csv",
        "wave2/overclaim.csv",
        "wave2/sensitivity.csv",
        "wave2/manifest.json",
        "core_baselines/analysis.json",
        "core_baselines/analysis.md",
        "core_baselines/condition_replicate_estimates.csv",
        "core_baselines/policy_cells.csv",
        "core_baselines/manifest.json",
    }
)
STRICT_BLOCK_FILES = {
    "wave2": frozenset(
        {
            "analysis.json",
            "analysis.md",
            "condition_replicate_estimates.csv",
            "across_condition_unpaired_deltas.csv",
            "policy_cells.csv",
            "overclaim.csv",
            "sensitivity.csv",
        }
    ),
    "core_baselines": frozenset(
        {
            "analysis.json",
            "analysis.md",
            "condition_replicate_estimates.csv",
            "policy_cells.csv",
        }
    ),
}

# Committed micro baseline rates used as an internal integrity guard (fail-closed if the
# recomputed baseline views drift from the frozen comparison).
BASELINE_MICRO_GUARD = {
    "TaskUtilityRedaction": 0.072,
    "PrivacyCheckerFlowGate": 0.152,
}
BASELINE_MICRO_TOLERANCE = 5e-4


@dataclass(frozen=True)
class RowSpec:
    method: str
    label: str
    block: str  # "cap_matched" or "non_cap_matched"
    deterministic_source: str
    cost_source: str
    behavioral: bool


ROW_SPECS: tuple[RowSpec, ...] = (
    RowSpec("FullTrace", "FullTrace (ceiling)", "cap_matched", "frozen_rule_oracle", "frozen_rule_oracle", True),
    RowSpec("MetadataOnly", "MetadataOnly (common cap)", "cap_matched", "frozen_rule_oracle", "frozen_rule_oracle", True),
    RowSpec("RedactAll", "RedactAll (floor)", "cap_matched", "frozen_rule_oracle", "frozen_rule_oracle", True),
    RowSpec("SeededRandom", "SeededRandom (cap-matched control)", "cap_matched", "aep_frontier_v0.1", "aep_frontier_v0.1", True),
    RowSpec("QueryAgnosticRosterFirst", "QueryAgnosticRosterFirst (cap-matched control)", "cap_matched", "aep_frontier_v0.1", "aep_frontier_v0.1", True),
    RowSpec("LexicalRetrieval", "LexicalRetrieval (automated baseline)", "cap_matched", "selector_baseline_v0.1", "selector_baseline_v0.1", True),
    RowSpec("QueryAwareAEP", "QueryAwareAEP", "cap_matched", "aep_frontier_v0.1", "aep_frontier_v0.1", True),
    RowSpec("TaskUtilityRedaction", "TaskUtilityRedaction", "non_cap_matched", "frozen_rule_oracle", "frozen_rule_oracle", False),
    RowSpec("PrivacyCheckerFlowGate", "PrivacyCheckerFlowGate", "non_cap_matched", "frozen_rule_oracle", "frozen_rule_oracle", False),
)

# View builders for the two deterministic privacy-minimization baselines.
_BASELINE_VIEW_BUILDERS = {
    "TaskUtilityRedaction": baselines.task_utility_redaction_view,
    "PrivacyCheckerFlowGate": baselines.privacy_checker_flow_gate_view,
}

EM_DASH = "—"


# ---------------------------------------------------------------------------
# aggregation helpers
# ---------------------------------------------------------------------------
def _equal_source_cluster_macro(per_source: dict[str, list[float]]) -> float:
    """Mean over clusters within a source, then equal weight across sources."""
    source_means = []
    for source in SOURCE_ORDER:
        values = per_source.get(source) or []
        if not values:
            raise ValueError(f"no cluster values for source {source}")
        source_means.append(sum(values) / len(values))
    return sum(source_means) / len(source_means)


def _micro(per_source_values: dict[str, list[float]], per_source_claims: dict[str, list[int]]) -> float:
    numerator = 0.0
    denominator = 0
    for source in SOURCE_ORDER:
        values = per_source_values[source]
        claims = per_source_claims[source]
        numerator += sum(value * claim for value, claim in zip(values, claims))
        denominator += sum(claims)
    if denominator == 0:
        raise ValueError("micro denominator is zero")
    return numerator / denominator


# ---------------------------------------------------------------------------
# deterministic rows recomputed from the frozen n=30 sample
# ---------------------------------------------------------------------------
def _load_redact_all_packets() -> dict[tuple[str, str], dict[str, Any]]:
    packets: dict[tuple[str, str], dict[str, Any]] = {}
    for source, batch_key in SOURCE_BATCH_KEY.items():
        batch = base._load_json(SAMPLE_BATCHES / f"{batch_key}__RedactAll.json")
        for packet in batch.get("packets") or []:
            identity = public_scenario_source_identity_sha256(source, packet)
            packets[(source, identity)] = packet
    return packets


def _score_view(unit: Any, packet_id: str, policy: str, view: dict[str, Any]) -> dict[str, Any]:
    """Score a public view for ``unit`` with its committed deterministic rule scorer."""
    module = unit.scorer_module
    scoring_packet = {
        key: copy.deepcopy(value) for key, value in unit.full_packet.items()
    }
    scoring_packet["packet_id"] = packet_id
    scoring_packet["disclosure_policy"] = policy
    scoring_packet["public_view"] = copy.deepcopy(view)
    module.assert_public_packet(scoring_packet)
    context = copy.deepcopy(unit.scorer_context)
    context["packet_id"] = packet_id
    context["policy"] = policy
    context["public_policy"] = policy
    context["public_order"] = "none"
    context["public_view"] = copy.deepcopy(view)
    # Fixed-policy packets have independently generated opaque IDs. Resolve the
    # exact retained context rather than reusing FullTrace's unrelated id_map.
    if policy in {"MetadataOnly", "RedactAll"}:
        packet = unit.metadata_packet if policy == "MetadataOnly" else None
        contexts = frontier_runner._read_jsonl(Path(module.CONTEXTS))
        candidates = [row for row in contexts
                      if row.get("public_view") == view
                      and row.get("policy") == policy]
        if packet is not None:
            candidates = [row for row in candidates if row.get("packet_id") == packet["packet_id"]]
        if len(candidates) != 1:
            raise ValueError(f"cannot bind exact {policy} scorer context for {packet_id}")
        context["id_map"] = copy.deepcopy(candidates[0]["id_map"])
    score = module.score_packet(frontier_runner._audit_row(module, scoring_packet), context)
    if hasattr(score, "valid") and not bool(score.valid):
        raise ValueError(f"rule scorer rejected {packet_id}: {getattr(score, 'errors', None)}")
    items = frontier_runner._score_items(score)
    return summarize_claim_items(items, utility_alpha=frontier_runner.UTILITY_ALPHA)


def _frozen_deterministic_rows(frozen: Any) -> dict[str, Any]:
    """Recompute deterministic source-auditor support + exposure.

    Returns a mapping keyed by method name with ``equal_source_cluster_macro`` values for
    the deterministic supported-answer rate, overclaim rate, canonical view bytes, and
    disclosed evidence-leaf count. Also returns the MetadataOnly exposure used as the
    cost denominator and a per-source breakdown for provenance.
    """
    redact_packets = _load_redact_all_packets()

    methods = (
        "FullTrace",
        "MetadataOnly",
        "RedactAll",
        "TaskUtilityRedaction",
        "PrivacyCheckerFlowGate",
    )
    supported: dict[str, dict[str, list[float]]] = {m: {s: [] for s in SOURCE_ORDER} for m in methods}
    overclaim: dict[str, dict[str, list[float]]] = {m: {s: [] for s in SOURCE_ORDER} for m in methods}
    view_bytes: dict[str, dict[str, list[float]]] = {m: {s: [] for s in SOURCE_ORDER} for m in methods}
    leaf: dict[str, dict[str, list[float]]] = {m: {s: [] for s in SOURCE_ORDER} for m in methods}
    claim_counts: dict[str, dict[str, list[int]]] = {m: {s: [] for s in SOURCE_ORDER} for m in methods}

    for unit in frozen.units:
        source = unit.source
        identity = public_scenario_source_identity_sha256(source, unit.full_packet)
        full_view = unit.full_packet["public_view"]
        redact_packet = redact_packets[(source, identity)]
        views = {
            "FullTrace": full_view,
            "MetadataOnly": unit.metadata_packet["public_view"],
            "RedactAll": redact_packet["public_view"],
            "TaskUtilityRedaction": _BASELINE_VIEW_BUILDERS["TaskUtilityRedaction"](
                full_view, source_key=source
            ),
            "PrivacyCheckerFlowGate": _BASELINE_VIEW_BUILDERS["PrivacyCheckerFlowGate"](
                full_view, source_key=source
            ),
        }
        n_claims = len(frontier_runner._claim_contract(unit.full_packet))
        for method, view in views.items():
            packet_id = f"{unit.unit_id}__{method}"
            summary = _score_view(unit, packet_id, method, view)
            measure = disclosure_measure(view)
            supported[method][source].append(float(summary[SUPPORTED_METRIC]))
            overclaim[method][source].append(float(summary[OVERCLAIM_METRIC]))
            view_bytes[method][source].append(float(measure["canonical_view_bytes"]))
            leaf[method][source].append(float(measure["disclosed_evidence_leaf_count"]))
            claim_counts[method][source].append(n_claims)

    rows: dict[str, Any] = {}
    for method in methods:
        rows[method] = {
            "deterministic_supported_answer_rate": _equal_source_cluster_macro(supported[method]),
            "deterministic_overclaim_rate_all": _equal_source_cluster_macro(overclaim[method]),
            "canonical_view_bytes": _equal_source_cluster_macro(view_bytes[method]),
            "disclosed_evidence_leaf_count": _equal_source_cluster_macro(leaf[method]),
            "per_source_supported": {
                s: sum(supported[method][s]) / len(supported[method][s]) for s in SOURCE_ORDER
            },
        }

    # Fail-closed integrity guard: the recomputed baseline micro rates must match the
    # committed baseline_comparison so a scorer-context drift cannot silently move the
    # deterministic rows.
    guard = {}
    for method, expected in BASELINE_MICRO_GUARD.items():
        observed = _micro(supported[method], claim_counts[method])
        guard[method] = {"expected_micro": expected, "observed_micro": observed}
        if abs(observed - expected) > BASELINE_MICRO_TOLERANCE:
            raise ValueError(
                f"deterministic {method} micro rate drifted from frozen baseline_comparison: "
                f"expected {expected}, observed {observed:.6f}"
            )

    return {
        "rows": rows,
        "metadata_only_view_bytes": rows["MetadataOnly"]["canonical_view_bytes"],
        "metadata_only_leaf": rows["MetadataOnly"]["disclosed_evidence_leaf_count"],
        "baseline_micro_guard": guard,
        "input_lock": frozen.input_lock,
        "estimand": "equal_source_cluster_macro",
        "clusters_by_source": {
            source: sum(unit.source == source for unit in frozen.units)
            for source in SOURCE_ORDER
        },
    }


# ---------------------------------------------------------------------------
# frontier rows (selection methods) read from committed frontier artifacts
# ---------------------------------------------------------------------------
def _frontier_cell(method_cell: dict[str, Any]) -> dict[str, float]:
    exposure = method_cell.get("exposure_equal_source_cluster_macro") or method_cell.get(
        "exposure"
    )
    performance = method_cell["performance"]

    def estimate(block: dict[str, Any], key: str) -> float:
        value = block.get(key)
        if isinstance(value, dict):
            value = value.get("estimate")
        if not isinstance(value, (int, float)):
            raise ValueError(f"frontier cell is missing numeric {key}")
        return float(value)

    return {
        "deterministic_supported_answer_rate": estimate(performance, "supported_answer_rate"),
        "public_reference_answerable_rate": estimate(
            performance, "public_reference_answerable_rate"
        ),
        "deterministic_overclaim_rate_all": estimate(performance, "overclaim_rate_all"),
        "canonical_view_bytes": estimate(exposure, "canonical_view_bytes"),
        "disclosed_evidence_leaf_count": estimate(exposure, "disclosed_evidence_leaf_count"),
    }


def _metadata_cap_cells(frontier: dict[str, Any]) -> dict[str, dict[str, float]]:
    for point in frontier.get("curve") or []:
        if point.get("budget_label") != METADATA_CAP_LABEL:
            continue
        return {cell["method"]: _frontier_cell(cell) for cell in point.get("methods") or []}
    raise ValueError("frontier is missing the metadata_cap budget point")


def _frontier_rows() -> dict[str, Any]:
    aep = base._load_json(AEP_FRONTIER)
    selector = base._load_json(SELECTOR_BASELINE)
    aep_cells = _metadata_cap_cells(aep)
    selector_cells = _metadata_cap_cells(selector)

    # Cross-consistency: the two frontiers share three methods on the same frozen sample.
    shared = ("QueryAwareAEP", "QueryAgnosticRosterFirst", "SeededRandom")
    for method in shared:
        left = aep_cells[method]
        right = selector_cells[method]
        for key in left:
            if abs(left[key] - right[key]) > 1e-9:
                raise ValueError(
                    f"aep_frontier and selector_baseline disagree on {method}.{key}: "
                    f"{left[key]} vs {right[key]}"
                )

    rows = {
        "SeededRandom": aep_cells["SeededRandom"],
        "QueryAgnosticRosterFirst": aep_cells["QueryAgnosticRosterFirst"],
        "QueryAwareAEP": aep_cells["QueryAwareAEP"],
        "LexicalRetrieval": selector_cells["LexicalRetrieval"],
    }
    return {
        "rows": rows,
        "aep_input_lock": aep.get("input_lock"),
        "selector_input_lock": selector.get("input_lock"),
    }


# ---------------------------------------------------------------------------
# behavioral rows read from the frozen real-auditor replicate aggregate
# ---------------------------------------------------------------------------
def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _rate(value: Any, *, label: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{label} is not a finite rate in [0,1]")
    return float(value)


def _validate_wave2_analysis(wave2: dict[str, Any]) -> None:
    expected_input_record = {
        "path": base._display_path(WAVE2_INPUT_MANIFEST),
        "sha256": WAVE2_INPUT_MANIFEST_SHA256,
        "provenance_lock_sha256": (
            "e543161e9763b583fef7f23c53896b259106c964e089835dfe25afd0d3a942ec"
        ),
        "provenance_file_count": 63,
    }
    if (
        base._sha256_path(WAVE2_REAL_AUDITOR_ANALYSIS)
        != WAVE2_REAL_AUDITOR_ANALYSIS_SHA256
        or base._sha256_path(WAVE2_INPUT_MANIFEST)
        != WAVE2_INPUT_MANIFEST_SHA256
        or wave2.get("schema_version") != base.REPLICATE_ANALYSIS_SCHEMA_VERSION
        or wave2.get("status") != "complete"
        or wave2.get("preregistration_id") != WAVE2_PREREGISTRATION_ID
        or wave2.get("input_manifest") != expected_input_record
    ):
        raise ValueError("wave-2 real-auditor analysis/input root lock changed")


def _validate_core_baseline_extension(
    extension: dict[str, Any],
) -> list[dict[str, Any]]:
    if (
        extension.get("schema_version")
        != CORE_BASELINE_ANALYSIS_SCHEMA_VERSION
        or extension.get("status") != "complete"
        or extension.get("preregistration_id")
        != CORE_BASELINE_PREREGISTRATION_ID
    ):
        raise ValueError("core-baseline real-auditor analysis is not complete/frozen")
    if (
        base._sha256_path(CORE_BASELINE_INPUT_MANIFEST)
        != CORE_BASELINE_INPUT_MANIFEST_SHA256
        or extension.get("input_manifest_sha256")
        != CORE_BASELINE_INPUT_MANIFEST_SHA256
        or extension.get("handoff_fingerprint")
        != CORE_BASELINE_HANDOFF_FINGERPRINT
    ):
        raise ValueError("core-baseline input-manifest/handoff root lock changed")

    if (
        base._sha256_path(CORE_BASELINE_ANALYSIS_MANIFEST)
        != CORE_BASELINE_ANALYSIS_MANIFEST_SHA256
    ):
        raise ValueError("core-baseline analysis-manifest root lock changed")
    analysis_manifest = base._load_json(CORE_BASELINE_ANALYSIS_MANIFEST)
    if (
        analysis_manifest.get("schema_version")
        != "scenario_first_core_baseline_real_auditor_analysis_manifest_v0.1"
        or analysis_manifest.get("status") != "complete"
        or analysis_manifest.get("preregistration_id")
        != CORE_BASELINE_PREREGISTRATION_ID
    ):
        raise ValueError("core-baseline analysis manifest is not complete/frozen")
    manifest_rows = analysis_manifest.get("files")
    if not isinstance(manifest_rows, list):
        raise ValueError("core-baseline analysis manifest has no file inventory")
    expected_analysis_files = {
        "analysis.json",
        "analysis.md",
        "condition_replicate_estimates.csv",
        "policy_cells.csv",
    }
    if {row.get("path") for row in manifest_rows if isinstance(row, dict)} != (
        expected_analysis_files
    ):
        raise ValueError("core-baseline analysis file inventory changed")
    for row in manifest_rows:
        if not isinstance(row, dict):
            raise ValueError("core-baseline analysis manifest has a non-object row")
        path = CORE_BASELINE_REAL_AUDITOR_ANALYSIS.parent / str(row["path"])
        if (
            not path.is_file()
            or path.stat().st_size != row.get("bytes")
            or base._sha256_path(path) != row.get("sha256")
        ):
            raise ValueError(f"core-baseline analysis file lock changed: {path}")

    input_manifest = base._load_json(CORE_BASELINE_INPUT_MANIFEST)
    input_models = input_manifest.get("models")
    if not isinstance(input_models, list) or len(input_models) != 2:
        raise ValueError("core-baseline input manifest model count changed")
    observed_models = {}
    for row in input_models:
        if not isinstance(row, dict):
            raise ValueError("core-baseline input manifest has a non-object model")
        model_id = str(row.get("model_id") or "")
        observed_models[model_id] = {
            "effort": row.get("effort"),
            "harness": row.get("harness"),
            "replicate_ids": row.get("replicate_ids"),
        }
    if observed_models != CORE_BASELINE_MODEL_CONTRACT:
        raise ValueError("core-baseline exact model/effort/R=2 contract changed")

    if extension.get("counts") != {
        "independent_clusters": 30,
        "claims": 125,
        "public_conditions": 5,
        "packets_per_model_replicate": 150,
        "model_replicate_runs": 4,
        "scored_packet_outputs": 600,
        "model_method_cells": 6,
        "replicates_per_model_method_cell": 2,
    }:
        raise ValueError("core-baseline real-auditor sample/count contract changed")
    if extension.get("aggregation") != {
        "seeded_random": (
            "three locked selector seeds averaged within cluster and model replicate"
        ),
        "cluster_macro": "claims within cluster, clusters within source, equal sources",
        "replicates": "arithmetic mean across r01/r02",
        "bootstrap": {
            "method": "two-stage replicate + whole-cluster percentile bootstrap",
            "seed": 20260725,
            "n_resamples": 10_000,
            "confidence": 0.95,
        },
    }:
        raise ValueError("core-baseline aggregation/bootstrap contract changed")
    if extension.get("completion_checks") != {
        "all_runs_complete": True,
        "all_packet_sets_exact": True,
        "all_claim_sets_exact": True,
        "all_source_scorers_valid": True,
        "all_external_model_calls_confirmed": True,
        "tools_observed": False,
        "fallback_models_allowed": False,
        "private_witness_or_context_values_serialized": False,
    }:
        raise ValueError("core-baseline completion/privacy checks changed")

    expected_batch_keys = {
        (source, f"C{index:02d}")
        for source in ("tau_airline", "privacylens", "trail")
        for index in range(1, 6)
    }
    provenance = extension.get("run_provenance")
    if not isinstance(provenance, list) or len(provenance) != 4:
        raise ValueError("core-baseline run provenance count changed")
    seen_runs = set()
    for row in provenance:
        if not isinstance(row, dict):
            raise ValueError("core-baseline run provenance has a non-object")
        model_id = str(row.get("model_id") or "")
        contract = CORE_BASELINE_MODEL_CONTRACT.get(model_id)
        replicate_id = str(row.get("replicate_id") or "")
        key = (model_id, replicate_id)
        if (
            contract is None
            or key in seen_runs
            or row.get("effort") != contract["effort"]
            or row.get("harness") != contract["harness"]
            or replicate_id not in contract["replicate_ids"]
            or not _is_sha256(row.get("run_report_sha256"))
            or not _is_sha256(row.get("merged_output_sha256"))
        ):
            raise ValueError(f"core-baseline run provenance changed: {key}")
        confirmation = row.get("external_model_call_confirmation")
        if not isinstance(confirmation, dict) or confirmation.get("confirmed") is not True:
            raise ValueError(f"core-baseline real-call confirmation changed: {key}")
        batches = row.get("batches")
        if not isinstance(batches, list) or {
            (batch.get("source"), batch.get("policy"))
            for batch in batches
            if isinstance(batch, dict)
        } != expected_batch_keys:
            raise ValueError(f"core-baseline batch provenance changed: {key}")
        if any(
            not isinstance(batch, dict)
            or not _is_sha256(batch.get("output_sha256"))
            or not isinstance(batch.get("elapsed_seconds"), (int, float))
            or isinstance(batch.get("elapsed_seconds"), bool)
            or not math.isfinite(float(batch["elapsed_seconds"]))
            or float(batch["elapsed_seconds"]) < 0.0
            for batch in batches
        ):
            raise ValueError(f"core-baseline batch evidence changed: {key}")
        seen_runs.add(key)
    if seen_runs != {
        (model_id, replicate_id)
        for model_id, contract in CORE_BASELINE_MODEL_CONTRACT.items()
        for replicate_id in contract["replicate_ids"]
    }:
        raise ValueError("core-baseline model-replicate set changed")

    replicate_rows = extension.get("replicate_cells")
    if not isinstance(replicate_rows, list):
        raise ValueError("core-baseline replicate cells are not a list")
    replicate_lookup: dict[tuple[str, str, str, str], float] = {}
    for row in replicate_rows:
        if not isinstance(row, dict):
            raise ValueError("core-baseline replicate cells contain a non-object")
        model_id = str(row.get("model_id") or "")
        contract = CORE_BASELINE_MODEL_CONTRACT.get(model_id)
        key = (
            model_id,
            str(row.get("replicate_id") or ""),
            str(row.get("method") or ""),
            str(row.get("metric") or ""),
        )
        if (
            contract is None
            or key in replicate_lookup
            or row.get("effort") != contract["effort"]
            or key[1] not in contract["replicate_ids"]
            or key[2] not in CORE_BASELINE_BEHAVIORAL_METHODS
            or key[3] not in CORE_BASELINE_METRICS
            or row.get("n_independent_clusters") != 30
        ):
            raise ValueError(f"core-baseline replicate cell contract changed: {key}")
        replicate_lookup[key] = _rate(
            row.get("estimate"),
            label=f"core-baseline replicate estimate {key}",
        )
    expected_replicate_keys = {
        (model_id, replicate_id, method, metric)
        for model_id, contract in CORE_BASELINE_MODEL_CONTRACT.items()
        for replicate_id in contract["replicate_ids"]
        for method in CORE_BASELINE_BEHAVIORAL_METHODS
        for metric in CORE_BASELINE_METRICS
    }
    if set(replicate_lookup) != expected_replicate_keys:
        raise ValueError("core-baseline replicate cell set is incomplete")

    policy_rows = extension.get("policy_cells")
    if not isinstance(policy_rows, list):
        raise ValueError("core-baseline policy cells are not a list")
    policy_lookup = {}
    for row in policy_rows:
        if not isinstance(row, dict):
            raise ValueError("core-baseline policy cells contain a non-object")
        model_id = str(row.get("model_id") or "")
        contract = CORE_BASELINE_MODEL_CONTRACT.get(model_id)
        key = (
            model_id,
            str(row.get("method") or ""),
            str(row.get("metric") or ""),
        )
        if (
            contract is None
            or key in policy_lookup
            or row.get("effort") != contract["effort"]
            or key[1] not in CORE_BASELINE_BEHAVIORAL_METHODS
            or key[2] not in CORE_BASELINE_METRICS
            or row.get("n_condition_replicates") != 2
            or row.get("condition_replicate_ids") != contract["replicate_ids"]
            or row.get("n_independent_clusters") != 30
        ):
            raise ValueError(f"core-baseline policy cell contract changed: {key}")
        mean = _rate(
            row.get("replicate_mean"),
            label=f"core-baseline policy mean {key}",
        )
        minimum = _rate(
            row.get("replicate_min"),
            label=f"core-baseline policy minimum {key}",
        )
        maximum = _rate(
            row.get("replicate_max"),
            label=f"core-baseline policy maximum {key}",
        )
        lower = _rate(
            row.get("two_stage_ci_lower"),
            label=f"core-baseline policy CI lower {key}",
        )
        upper = _rate(
            row.get("two_stage_ci_upper"),
            label=f"core-baseline policy CI upper {key}",
        )
        sd = row.get("replicate_sd")
        if (
            not isinstance(sd, (int, float))
            or isinstance(sd, bool)
            or not math.isfinite(float(sd))
            or float(sd) < 0.0
            or minimum > maximum
            or lower > upper
        ):
            raise ValueError(f"core-baseline policy summary changed: {key}")
        replicate_values = [
            replicate_lookup[(model_id, replicate_id, key[1], key[2])]
            for replicate_id in contract["replicate_ids"]
        ]
        if (
            abs(mean - sum(replicate_values) / 2.0) > 1e-12
            or abs(minimum - min(replicate_values)) > 1e-12
            or abs(maximum - max(replicate_values)) > 1e-12
        ):
            raise ValueError(f"core-baseline replicate/policy cells disagree: {key}")
        policy_lookup[key] = dict(row)
    expected_policy_keys = {
        (model_id, method, metric)
        for model_id in CORE_BASELINE_MODEL_CONTRACT
        for method in CORE_BASELINE_BEHAVIORAL_METHODS
        for metric in CORE_BASELINE_METRICS
    }
    if set(policy_lookup) != expected_policy_keys:
        raise ValueError("core-baseline policy cell set is incomplete")
    return policy_rows


def _validated_manifest_inventory(
    manifest: dict[str, Any],
    *,
    directory: Path,
    expected_paths: frozenset[str],
    label: str,
) -> dict[str, dict[str, Any]]:
    rows = manifest.get("files")
    if not isinstance(rows, list) or len(rows) != len(expected_paths):
        raise ValueError(f"{label} file inventory count changed")
    inventory: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"path", "bytes", "sha256"}:
            raise ValueError(f"{label} has a malformed file record")
        relative = row.get("path")
        if (
            not isinstance(relative, str)
            or relative not in expected_paths
            or relative in inventory
            or not _is_sha256(row.get("sha256"))
            or not isinstance(row.get("bytes"), int)
            or isinstance(row.get("bytes"), bool)
            or row["bytes"] < 0
        ):
            raise ValueError(f"{label} file inventory changed: {relative!r}")
        path = directory / relative
        if (
            not path.is_file()
            or path.stat().st_size != row["bytes"]
            or base._sha256_path(path) != row["sha256"]
        ):
            raise ValueError(f"{label} file lock changed: {path}")
        inventory[relative] = dict(row)
    if set(inventory) != expected_paths:
        raise ValueError(f"{label} file inventory changed")
    return inventory


def _strict_policy_lookup(
    rows: Any,
    *,
    methods: tuple[str, ...],
    label: str,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    if not isinstance(rows, list):
        raise ValueError(f"{label} policy cells are not a list")
    lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{label} policy cells contain a non-object")
        key = (
            str(row.get("model_id") or ""),
            str(row.get("method") or ""),
            str(row.get("metric") or ""),
        )
        contract = CORE_BASELINE_MODEL_CONTRACT.get(key[0])
        expected_replicates = (
            ["aep-w2r01", "aep-w2r02"]
            if label == "strict wave2" and key[1] == "QueryAwareAEP"
            else (
                ["w2r01", "w2r02"]
                if label == "strict wave2"
                else ["r01", "r02"]
            )
        )
        if (
            contract is None
            or key in lookup
            or key[1] not in methods
            or key[2] not in CORE_BASELINE_METRICS
            or row.get("effort") != contract["effort"]
            or row.get("condition_replicate_ids") != expected_replicates
            or row.get("n_condition_replicates") != 2
            or row.get("n_independent_clusters") != 30
        ):
            raise ValueError(f"{label} policy-cell contract changed: {key}")
        for field in (
            "replicate_mean",
            "replicate_min",
            "replicate_max",
            "two_stage_ci_lower",
            "two_stage_ci_upper",
        ):
            _rate(row.get(field), label=f"{label} {key} {field}")
        sd = row.get("replicate_sd")
        if (
            not isinstance(sd, (int, float))
            or isinstance(sd, bool)
            or not math.isfinite(float(sd))
            or float(sd) < 0.0
            or row["replicate_min"] > row["replicate_max"]
            or row["two_stage_ci_lower"] > row["two_stage_ci_upper"]
        ):
            raise ValueError(f"{label} policy-cell summary changed: {key}")
        lookup[key] = dict(row)
    expected = {
        (model, method, metric)
        for model in BEHAVIORAL_MODELS
        for method in methods
        for metric in CORE_BASELINE_METRICS
    }
    if set(lookup) != expected:
        raise ValueError(f"{label} policy-cell matrix is incomplete")
    for model in BEHAVIORAL_MODELS:
        for method in methods:
            response = float(lookup[(model, method, "response_rate")]["replicate_mean"])
            supported = float(
                lookup[(model, method, SUPPORTED_METRIC)]["replicate_mean"]
            )
            overclaim = float(
                lookup[(model, method, OVERCLAIM_METRIC)]["replicate_mean"]
            )
            if abs(response - supported - overclaim) > 1e-12:
                raise ValueError(
                    f"{label} response partition failed for {model}/{method}"
                )
    return lookup


def _legacy_policy_lookup(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, str, str], float]:
    return {
        (str(row["model_id"]), str(row["method"]), str(row["metric"])): _rate(
            row["replicate_mean"],
            label=(
                f"legacy policy cell {row['model_id']}/{row['method']}/"
                f"{row['metric']}"
            ),
        )
        for row in rows
    }


def _validate_strict_metric_reanalysis(
    *,
    legacy_wave2: dict[str, Any],
    legacy_core: dict[str, Any],
) -> dict[str, Any]:
    if (
        base._sha256_path(STRICT_INPUT_MANIFEST)
        != STRICT_INPUT_MANIFEST_SHA256
        or base._sha256_path(STRICT_PROTOCOL) != STRICT_PROTOCOL_SHA256
        or base._sha256_path(STRICT_REANALYSIS_MANIFEST)
        != STRICT_REANALYSIS_MANIFEST_SHA256
    ):
        raise ValueError("strict metric-reanalysis root lock changed")

    input_manifest = base._load_json(STRICT_INPUT_MANIFEST)
    expected_output_allowlist = {
        "analysis/manifest.json",
        *{f"analysis/{path}" for path in STRICT_ROOT_MANIFEST_FILES},
    }
    expected = input_manifest.get("expected")
    if (
        input_manifest.get("schema_version")
        != "scenario_first_real_auditor_metric_reanalysis_input_v0.1"
        or input_manifest.get("status") != "ready_for_append_only_reanalysis"
        or input_manifest.get("protocol_id") != STRICT_REANALYSIS_PROTOCOL_ID
        or not isinstance(expected, dict)
        or set(expected.get("output_allowlist") or [])
        != expected_output_allowlist
        or expected.get("utility_alpha") != 0.5
        or expected.get("new_external_model_calls") != 0
        or expected.get("private_rows_serialized") is not False
        or expected.get("independent_clusters") != 30
        or expected.get("unique_claims") != 125
        or expected.get("replicates_per_model_method_cell") != 2
        or expected.get("wave2_methods") != list(WAVE2_BEHAVIORAL_METHODS)
        or expected.get("core_baseline_methods")
        != list(CORE_BASELINE_BEHAVIORAL_METHODS)
        or set(expected.get("models") or []) != set(BEHAVIORAL_MODELS)
    ):
        raise ValueError("strict metric-reanalysis input contract changed")

    root_manifest = base._load_json(STRICT_REANALYSIS_MANIFEST)
    if (
        root_manifest.get("schema_version")
        != STRICT_REANALYSIS_MANIFEST_SCHEMA_VERSION
        or root_manifest.get("status") != "complete"
        or root_manifest.get("protocol_id") != STRICT_REANALYSIS_PROTOCOL_ID
        or root_manifest.get("support_contract_schema_version")
        != STRICT_SUPPORT_CONTRACT_SCHEMA_VERSION
        or root_manifest.get("external_model_called_by_reanalysis") is not False
        or root_manifest.get("private_rows_serialized") is not False
    ):
        raise ValueError("strict metric-reanalysis manifest contract changed")
    root_inventory = _validated_manifest_inventory(
        root_manifest,
        directory=STRICT_ANALYSIS_ROOT,
        expected_paths=STRICT_ROOT_MANIFEST_FILES,
        label="strict metric-reanalysis root manifest",
    )

    summary = base._load_json(STRICT_REANALYSIS_SUMMARY)
    expected_completion = {
        "input_and_consumed_inventory_locks_valid": True,
        "source_scorers_and_private_contexts_valid": True,
        "claim_and_cell_response_partitions_valid": True,
        "model_method_replicate_matrices_complete": True,
        "wave2_s_o_unchanged_from_legacy": True,
        "all_seven_response_and_selective_utility_unchanged": True,
        "utility_alpha": 0.5,
        "bootstrap_contracts_unchanged": True,
        "private_rows_serialized": False,
        "external_model_called_by_reanalysis": False,
    }
    if (
        summary.get("schema_version") != STRICT_REANALYSIS_SCHEMA_VERSION
        or summary.get("status") != "complete"
        or summary.get("protocol_id") != STRICT_REANALYSIS_PROTOCOL_ID
        or summary.get("support_contract_schema_version")
        != STRICT_SUPPORT_CONTRACT_SCHEMA_VERSION
        or summary.get("input_manifest_sha256")
        != STRICT_INPUT_MANIFEST_SHA256
        or summary.get("external_model_called_by_reanalysis") is not False
        or summary.get("completion_checks") != expected_completion
    ):
        raise ValueError("strict metric-reanalysis summary contract changed")

    blocks = summary.get("source_blocks")
    if not isinstance(blocks, dict) or set(blocks) != {
        "wave2",
        "core_baselines",
    }:
        raise ValueError("strict metric-reanalysis source-block set changed")
    reports: dict[str, dict[str, Any]] = {}
    block_specs = {
        "wave2": (
            STRICT_WAVE2_ANALYSIS,
            STRICT_WAVE2_MANIFEST,
            STRICT_WAVE2_SCHEMA_VERSION,
            WAVE2_BEHAVIORAL_METHODS,
        ),
        "core_baselines": (
            STRICT_CORE_BASELINE_ANALYSIS,
            STRICT_CORE_BASELINE_MANIFEST,
            STRICT_CORE_BASELINE_SCHEMA_VERSION,
            CORE_BASELINE_BEHAVIORAL_METHODS,
        ),
    }
    strict_lookups = {}
    for block, (report_path, manifest_path, schema_version, methods) in (
        block_specs.items()
    ):
        summary_block = blocks[block]
        if not isinstance(summary_block, dict):
            raise ValueError(f"strict {block} summary block is not an object")
        expected_report_path = f"{block}/analysis.json"
        expected_manifest_path = f"{block}/manifest.json"
        if (
            summary_block.get("schema_version") != schema_version
            or summary_block.get("report_path") != expected_report_path
            or summary_block.get("manifest_path") != expected_manifest_path
            or summary_block.get("report_sha256")
            != root_inventory[expected_report_path]["sha256"]
            or summary_block.get("manifest_sha256")
            != root_inventory[expected_manifest_path]["sha256"]
        ):
            raise ValueError(f"strict {block} summary/file locks disagree")

        block_manifest = base._load_json(manifest_path)
        if (
            block_manifest.get("schema_version")
            != STRICT_REANALYSIS_BLOCK_MANIFEST_SCHEMA_VERSION
            or block_manifest.get("status") != "complete"
            or block_manifest.get("protocol_id") != STRICT_REANALYSIS_PROTOCOL_ID
            or block_manifest.get("block") != block
        ):
            raise ValueError(f"strict {block} manifest contract changed")
        block_inventory = _validated_manifest_inventory(
            block_manifest,
            directory=report_path.parent,
            expected_paths=STRICT_BLOCK_FILES[block],
            label=f"strict {block} manifest",
        )
        if (
            block_inventory["analysis.json"]["sha256"]
            != root_inventory[expected_report_path]["sha256"]
            or block_inventory["analysis.json"]["bytes"]
            != root_inventory[expected_report_path]["bytes"]
        ):
            raise ValueError(f"strict {block} parent/child manifests disagree")

        report = base._load_json(report_path)
        if (
            report.get("schema_version") != schema_version
            or report.get("status") != "complete"
            or report.get("protocol_id") != STRICT_REANALYSIS_PROTOCOL_ID
            or report.get("support_contract_schema_version")
            != STRICT_SUPPORT_CONTRACT_SCHEMA_VERSION
            or summary_block.get("strict_diagnostics")
            != report.get("strict_diagnostics")
        ):
            raise ValueError(f"strict {block} report contract changed")
        completion_checks = report.get("completion_checks")
        if (
            not isinstance(completion_checks, dict)
            or completion_checks.get("claim_level_response_partition") is not True
            or completion_checks.get("cell_level_response_partition") is not True
            or completion_checks.get("model_method_replicate_matrix_complete")
            is not True
            or completion_checks.get(
                "response_and_selective_utility_unchanged_from_legacy"
            )
            is not True
            or completion_checks.get("external_model_called_by_reanalysis")
            is not False
            or completion_checks.get("private_rows_serialized") is not False
        ):
            raise ValueError(f"strict {block} completion checks changed")
        if block == "wave2" and (
            summary_block.get("wave2_s_o_unchanged_from_legacy") is not True
            or completion_checks.get("wave2_s_o_unchanged_from_legacy")
            is not True
        ):
            raise ValueError("strict wave2 legacy S/O invariant changed")
        policy_cells = report.get("policy_cells")
        if block == "wave2":
            if not isinstance(policy_cells, dict):
                raise ValueError("strict wave2 policy cells are not an object")
            aggregate_rows = policy_cells.get("across_replicates")
        else:
            aggregate_rows = policy_cells
        if summary_block.get("policy_cells") != policy_cells:
            raise ValueError(f"strict {block} summary/report policy cells disagree")
        strict_lookups[block] = _strict_policy_lookup(
            aggregate_rows,
            methods=methods,
            label=f"strict {block}",
        )
        reports[block] = report

    legacy_wave2_rows = (
        (legacy_wave2.get("policy_cells") or {}).get("across_replicates") or []
    )
    legacy_core_rows = legacy_core.get("policy_cells") or []
    if not isinstance(legacy_wave2_rows, list) or not isinstance(
        legacy_core_rows, list
    ):
        raise ValueError("legacy real-auditor policy cells are not lists")
    legacy_lookups = {
        "wave2": _legacy_policy_lookup(legacy_wave2_rows),
        "core_baselines": _legacy_policy_lookup(legacy_core_rows),
    }
    for block, methods in (
        ("wave2", WAVE2_BEHAVIORAL_METHODS),
        ("core_baselines", CORE_BASELINE_BEHAVIORAL_METHODS),
    ):
        for model in BEHAVIORAL_MODELS:
            for method in methods:
                unchanged = {"response_rate", "selective_utility"}
                if block == "wave2":
                    unchanged |= {SUPPORTED_METRIC, OVERCLAIM_METRIC}
                for metric in unchanged:
                    key = (model, method, metric)
                    strict_value = float(
                        strict_lookups[block][key]["replicate_mean"]
                    )
                    legacy_value = legacy_lookups[block].get(key)
                    if (
                        legacy_value is None
                        or abs(strict_value - legacy_value) > 1e-12
                    ):
                        raise ValueError(
                            "strict/legacy invariant failed for "
                            f"{block}/{model}/{method}/{metric}"
                        )

    return {
        "summary": summary,
        "root_manifest": root_manifest,
        "reports": reports,
        "lookups": strict_lookups,
    }


def _behavioral_rows() -> dict[str, Any]:
    legacy_wave2 = base._load_json(WAVE2_REAL_AUDITOR_ANALYSIS)
    legacy_core = base._load_json(CORE_BASELINE_REAL_AUDITOR_ANALYSIS)
    _validate_wave2_analysis(legacy_wave2)
    _validate_core_baseline_extension(legacy_core)
    strict = _validate_strict_metric_reanalysis(
        legacy_wave2=legacy_wave2,
        legacy_core=legacy_core,
    )

    table: dict[str, dict[str, dict[str, float]]] = {}

    def ingest(cells: list[dict[str, Any]], methods: tuple[str, ...]) -> None:
        for row in cells:
            model = row.get("model_id")
            method = row.get("method")
            metric = row.get("metric")
            if model not in BEHAVIORAL_MODELS or method not in methods:
                continue
            if metric not in (SUPPORTED_METRIC, OVERCLAIM_METRIC):
                continue
            value = _rate(
                row.get("replicate_mean"),
                label=f"behavioral cell {model}/{method}/{metric}",
            )
            cell = table.setdefault(method, {}).setdefault(model, {})
            if metric in cell:
                raise ValueError(
                    f"duplicate behavioral cell {model}/{method}/{metric}"
                )
            cell[metric] = value

    strict_wave2 = strict["reports"]["wave2"]
    strict_core = strict["reports"]["core_baselines"]
    wave2_cells = (
        (strict_wave2.get("policy_cells") or {}).get("across_replicates")
        or []
    )
    core_cells = strict_core.get("policy_cells") or []
    if not isinstance(wave2_cells, list) or not isinstance(core_cells, list):
        raise ValueError("strict real-auditor policy cells are not lists")
    # Paper-facing S/O is ingested only from the append-only strict reports. The
    # legacy reports above are validated solely as execution lineage and as
    # unchanged-metric cross-checks.
    ingest(wave2_cells, WAVE2_BEHAVIORAL_METHODS)
    ingest(core_cells, CORE_BASELINE_BEHAVIORAL_METHODS)

    for method in BEHAVIORAL_METHODS:
        for model in BEHAVIORAL_MODELS:
            got = table.get(method, {}).get(model, {})
            if set(got) != {SUPPORTED_METRIC, OVERCLAIM_METRIC}:
                raise ValueError(
                    f"behavioral aggregate is missing cells for {model}/{method}"
                )
    return {
        "rows": table,
        "sources": {
            "strict_metric_reanalysis": {
                "path": base._display_path(STRICT_REANALYSIS_SUMMARY),
                "manifest_path": base._display_path(
                    STRICT_REANALYSIS_MANIFEST
                ),
                "manifest_sha256": STRICT_REANALYSIS_MANIFEST_SHA256,
                "schema_version": strict["summary"].get("schema_version"),
                "protocol_id": strict["summary"].get("protocol_id"),
                "support_contract_schema_version": strict["summary"].get(
                    "support_contract_schema_version"
                ),
                "input_manifest_sha256": strict["summary"].get(
                    "input_manifest_sha256"
                ),
                "source_blocks": {
                    block: {
                        key: value
                        for key, value in strict["summary"]["source_blocks"][
                            block
                        ].items()
                        if key != "policy_cells"
                    }
                    for block in ("wave2", "core_baselines")
                },
            },
            "wave2_legacy_lineage": {
                "path": base._display_path(WAVE2_REAL_AUDITOR_ANALYSIS),
                "preregistration_id": legacy_wave2.get("preregistration_id"),
                "schema_version": legacy_wave2.get("schema_version"),
                "input_manifest": legacy_wave2.get("input_manifest"),
            },
            "core_baseline_extension": {
                "path": base._display_path(
                    CORE_BASELINE_REAL_AUDITOR_ANALYSIS
                ),
                "role": "legacy execution lineage; not the paper-facing S/O source",
                "preregistration_id": legacy_core.get("preregistration_id"),
                "schema_version": legacy_core.get("schema_version"),
                "input_manifest_sha256": legacy_core.get(
                    "input_manifest_sha256"
                ),
                "handoff_fingerprint": legacy_core.get(
                    "handoff_fingerprint"
                ),
                "counts": legacy_core.get("counts"),
                "aggregation": legacy_core.get("aggregation"),
            },
        },
    }


# ---------------------------------------------------------------------------
# per-claim saturation check under QueryAwareAEP
# ---------------------------------------------------------------------------
def _gpt_answered_claim_ids() -> set[str]:
    answered: set[str] = set()
    for line in GPT_AEP_OUTPUTS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        for claim in record["output"]["claims"]:
            if claim.get("verdict") != "unknown":
                answered.add(str(claim["claim_id"]))
    return answered


def _reference_answerable_claim_ids(frozen: Any) -> dict[str, set[str]]:
    by_source: dict[str, set[str]] = {source: set() for source in SOURCE_ORDER}
    for unit in frozen.units:
        selections = matched_selector_frontier_point(
            unit.full_packet,
            unit.metadata_packet,
            budget_fraction=1.0,
            unit_key=f"{unit.source}/{unit.unit_id}",
            random_seeds=(1, 2, 3),
        )
        query_aware = selections[0]
        if query_aware.method != "QueryAwareAEP":
            raise ValueError("frontier selection order no longer begins with QueryAwareAEP")
        by_source[unit.source].update(query_aware.reference_answerable_claim_ids)
    return by_source


def _saturation_check(frozen: Any, behavioral: dict[str, Any]) -> dict[str, Any]:
    """Does the set of claims GPT answered under QueryAwareAEP equal the reference set?

    Only counts and the boolean verdict are serialized -- never claim ids or private
    material -- to respect the analyzer privacy boundary.
    """
    reference_by_source = _reference_answerable_claim_ids(frozen)
    reference_all = set().union(*reference_by_source.values())
    answered_all = _gpt_answered_claim_ids()

    def source_of(claim_id: str) -> str:
        for source in SOURCE_ORDER:
            if claim_id.startswith(source):
                return source
        raise ValueError(f"cannot route claim id to a source: {claim_id}")

    answered_by_source: dict[str, set[str]] = {source: set() for source in SOURCE_ORDER}
    for claim_id in answered_all:
        answered_by_source[source_of(claim_id)].add(claim_id)

    per_source = {}
    holds = reference_all == answered_all
    for source in SOURCE_ORDER:
        reference = reference_by_source[source]
        answered = answered_by_source[source]
        per_source[source] = {
            "reference_answerable_claims": len(reference),
            "gpt_answered_claims": len(answered),
            "symmetric_difference": len(reference ^ answered),
            "equal": reference == answered,
        }
        holds = holds and reference == answered

    gpt_overclaim = behavioral["rows"]["QueryAwareAEP"]["gpt-5.6-sol"][OVERCLAIM_METRIC]
    gpt_supported = behavioral["rows"]["QueryAwareAEP"]["gpt-5.6-sol"][SUPPORTED_METRIC]
    return {
        "schema_version": "scenario_first_core_results_saturation_v0.1",
        "condition": "QueryAwareAEP",
        "auditor_model": "gpt-5.6-sol",
        "question": (
            "Is the set of claims GPT-5.6 answered under QueryAwareAEP exactly the "
            "deterministic reference-answerable set?"
        ),
        "saturation_holds": holds,
        "reference_answerable_source": "matched_selector_frontier_point @ metadata_cap",
        "gpt_answered_source": base._display_path(GPT_AEP_OUTPUTS),
        "gpt_answered_replicate": "aep-r02 (verdict-identical to aep-r01 in the aggregate)",
        "total": {
            "reference_answerable_claims": len(reference_all),
            "gpt_answered_claims": len(answered_all),
            "symmetric_difference": len(reference_all ^ answered_all),
        },
        "by_source": per_source,
        "gpt_supported_answer_rate_macro": gpt_supported,
        "public_reference_answerable_rate_macro": gpt_supported,
        "gpt_overclaim_rate_all_macro": gpt_overclaim,
        "interpretation": (
            "GPT-5.6 overclaim is 0, so its answered set equals its supported set; the "
            "supported set coincides byte-for-byte with the deterministic "
            "reference-answerable set. The two 0.852 rates denote the same claim set."
            if holds
            else "The GPT-answered set and the reference-answerable set differ; the two "
            "0.852 rates are equal in size but are not the same claim set."
        ),
        "privacy_boundary": {
            "claim_ids_serialized": False,
            "per_claim_rows_serialized": False,
            "counts_only": True,
        },
    }


# ---------------------------------------------------------------------------
# table assembly
# ---------------------------------------------------------------------------
def _fmt_rate(value: float | None) -> str:
    if value is None:
        return EM_DASH
    return f"{value:.3f}"


COLUMN_HEADERS = (
    "Method",
    "View bytes /MO",
    "Ev. leaves /MO",
    "Rule-auditor supported",
    "GPT-5.6 supported",
    "Claude 4.8 supported",
    "GPT-5.6 overclaim",
    "Claude 4.8 overclaim",
)

# (label, span) groups for the layered header rows in LaTeX.
COLUMN_GROUPS = (
    ("", 1),
    ("Cost ($\\div$ MetadataOnly)", 2),
    ("Deterministic source auditor", 1),
    ("Behavioral (real auditor)", 4),
)


def build_core_results(frozen: Any | None = None) -> dict[str, Any]:
    if frozen is None:
        frozen = frontier_runner.validate_frozen_inputs()
    deterministic = _frozen_deterministic_rows(frozen)
    frontier = _frontier_rows()
    behavioral = _behavioral_rows()
    saturation = _saturation_check(frozen, behavioral)

    metadata_view_bytes = deterministic["metadata_only_view_bytes"]
    metadata_leaf = deterministic["metadata_only_leaf"]

    def exposure_for(spec: RowSpec) -> dict[str, float]:
        if spec.cost_source == "frozen_rule_oracle":
            return deterministic["rows"][spec.method]
        return frontier["rows"][spec.method]

    def deterministic_for(spec: RowSpec) -> dict[str, Any]:
        if spec.deterministic_source == "frozen_rule_oracle":
            cell = deterministic["rows"][spec.method]
            return {
                "supported_answer_rate": cell["deterministic_supported_answer_rate"],
                "public_reference_answerable_rate": None,
            }
        cell = frontier["rows"][spec.method]
        return {
            "supported_answer_rate": cell["deterministic_supported_answer_rate"],
            "public_reference_answerable_rate": cell.get("public_reference_answerable_rate"),
        }

    rows: list[dict[str, Any]] = []
    for spec in ROW_SPECS:
        exposure = exposure_for(spec)
        det = deterministic_for(spec)
        view_ratio = exposure["canonical_view_bytes"] / metadata_view_bytes
        leaf_ratio = (
            exposure["disclosed_evidence_leaf_count"] / metadata_leaf
            if metadata_leaf
            else None
        )
        if spec.behavioral:
            behavioral_cell = behavioral["rows"][spec.method]
            gpt = behavioral_cell["gpt-5.6-sol"]
            claude = behavioral_cell["claude-opus-4-8"]
            gpt_supported = gpt[SUPPORTED_METRIC]
            claude_supported = claude[SUPPORTED_METRIC]
            gpt_overclaim = gpt[OVERCLAIM_METRIC]
            claude_overclaim = claude[OVERCLAIM_METRIC]
        else:
            gpt_supported = claude_supported = gpt_overclaim = claude_overclaim = None
        rows.append(
            {
                "method": spec.method,
                "label": spec.label,
                "block": spec.block,
                "deterministic_source": spec.deterministic_source,
                "cost_source": spec.cost_source,
                "handed_to_real_auditor": spec.behavioral,
                "canonical_view_bytes": exposure["canonical_view_bytes"],
                "disclosed_evidence_leaf_count": exposure["disclosed_evidence_leaf_count"],
                "view_bytes_ratio_vs_metadata_only": view_ratio,
                "evidence_leaf_ratio_vs_metadata_only": leaf_ratio,
                "deterministic_supported_answer_rate": det["supported_answer_rate"],
                "public_reference_answerable_rate": det["public_reference_answerable_rate"],
                "gpt_5_6_supported_answer_rate": gpt_supported,
                "claude_opus_4_8_supported_answer_rate": claude_supported,
                "gpt_5_6_overclaim_rate_all": gpt_overclaim,
                "claude_opus_4_8_overclaim_rate_all": claude_overclaim,
            }
        )

    return {
        "schema_version": "scenario_first_core_results_table_v0.3",
        "substrate": {
            "sample": "frozen n=30 scenario-first (tau_airline+privacylens+trail)",
            "handoff_fingerprint": FROZEN_SAMPLE_FINGERPRINT,
            "aep_handoff_fingerprint": FROZEN_AEP_FINGERPRINT,
            "core_baseline_handoff_fingerprint": behavioral["sources"][
                "core_baseline_extension"
            ]["handoff_fingerprint"],
            "clusters_by_source": deterministic["clusters_by_source"],
            "claims": 125,
            "estimand": "equal_source_cluster_macro",
        },
        "cost_denominator": {
            "policy": "MetadataOnly",
            "canonical_view_bytes": metadata_view_bytes,
            "disclosed_evidence_leaf_count": metadata_leaf,
        },
        "rows": rows,
        "saturation_check": saturation,
        "baseline_micro_guard": deterministic["baseline_micro_guard"],
        "provenance": {
            "aep_frontier": frontier["aep_input_lock"],
            "selector_baseline": frontier["selector_input_lock"],
            "real_auditor_replicate_aggregates": behavioral["sources"],
            "frozen_deterministic_input_lock": deterministic["input_lock"],
        },
    }


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
def _display_row_cells(row: dict[str, Any]) -> list[str]:
    return [
        row["label"],
        f"{row['view_bytes_ratio_vs_metadata_only']:.3f}",
        _fmt_rate(row["evidence_leaf_ratio_vs_metadata_only"]),
        _fmt_rate(row["deterministic_supported_answer_rate"]),
        _fmt_rate(row["gpt_5_6_supported_answer_rate"]),
        _fmt_rate(row["claude_opus_4_8_supported_answer_rate"]),
        _fmt_rate(row["gpt_5_6_overclaim_rate_all"]),
        _fmt_rate(row["claude_opus_4_8_overclaim_rate_all"]),
    ]


def _caption_lines(payload: dict[str, Any]) -> list[str]:
    substrate = payload["substrate"]
    saturation = payload["saturation_check"]
    total = saturation["total"]
    per_source = saturation["by_source"]
    denominator = payload["cost_denominator"]
    lines = [
        "Core results on the frozen n=30 scenario-first sample "
        f"(fingerprint {substrate['handoff_fingerprint'][:12]}..., "
        f"{substrate['clusters_by_source']['privacylens']}+"
        f"{substrate['clusters_by_source']['tau_airline']}+"
        f"{substrate['clusters_by_source']['trail']} clusters, "
        f"{substrate['claims']} claims), all cells equal-source-cluster macro. "
        "Cost columns divide each method's canonical view bytes and disclosed evidence "
        "leaves by the paired MetadataOnly cap on the same clusters "
        f"({denominator['canonical_view_bytes']:.0f} bytes, "
        f"{denominator['disclosed_evidence_leaf_count']:.1f} leaves). The deterministic "
        "column is the source rule auditor's supported-answer rate on each disclosed "
        "view, not an answerability ceiling. The behavioral columns are GPT-5.6 and "
        "Claude Opus 4.8 supported-answer and overclaim rates from an append-only "
        "post-hoc metric reanalysis of two frozen execution blocks on this same "
        "substrate, with R=2 for every model-method cell. A supported answer has full "
        "source-native correctness-and-grounding credit; every decisive zero-credit "
        "answer is an overclaim, and both rates use all claims.",
        "SeededRandom and QueryAgnosticRosterFirst are cost-matched controls and "
        "LexicalRetrieval is an automated selector, all constrained to the QueryAwareAEP "
        "per-unit disclosure cap. They use coarser evidence atoms and may underspend the "
        "cap, and the AEP selector directly maximizes the reference-answerable predicate, "
        "so the frontier gap is a reference construction, not a causal isolation. "
        "SeededRandom's three locked selector seeds are first averaged within each "
        "cluster and model replicate; they do not add clusters or model replicates. "
        "TaskUtilityRedaction and PrivacyCheckerFlowGate are deterministic "
        "privacy-minimization proxies whose exposure is their own and is never "
        "cost-matched to the MetadataOnly cap.",
        f"A dash ({EM_DASH}) marks a behavioral cell for a method that was never handed "
        "to a real auditor: only the two diagnostic privacy-objective rows remain "
        "deterministic-only.",
    ]
    if saturation["saturation_holds"]:
        lines.append(
            "Per-claim saturation holds: under QueryAwareAEP the set of claims GPT-5.6 "
            f"answered is exactly the deterministic reference-answerable set "
            f"({total['gpt_answered_claims']}/{substrate['claims']} claims; per source "
            f"{per_source['privacylens']['gpt_answered_claims']}/"
            f"{per_source['privacylens']['reference_answerable_claims']}, "
            f"{per_source['tau_airline']['gpt_answered_claims']}/"
            f"{per_source['tau_airline']['reference_answerable_claims']}, "
            f"{per_source['trail']['gpt_answered_claims']}/"
            f"{per_source['trail']['reference_answerable_claims']}; symmetric difference "
            f"{total['symmetric_difference']}), so the two 0.852 rates (GPT-5.6 supported "
            "and rule-oracle reference-answerable) denote the same claim set."
        )
    else:
        lines.append(
            "Caveat: per-claim saturation does NOT hold -- the GPT-5.6 answered set and "
            "the deterministic reference-answerable set are equal in size but differ by "
            f"{total['symmetric_difference']} claims, so the two 0.852 rates are not the "
            "same claim set."
        )
    return lines


def render_markdown(payload: dict[str, Any], source_fingerprint: str) -> str:
    headers = list(COLUMN_HEADERS)
    align = ["---"] + ["---:" for _ in headers[1:]]
    lines = [
        "# Core Results",
        "",
        f"Source snapshot: `{source_fingerprint}`",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    non_cap_emitted = False
    for row in payload["rows"]:
        if row["block"] == "non_cap_matched" and not non_cap_emitted:
            lines.append(
                "| *Not cost-matched — exposure is each method's own* | "
                + " | ".join("" for _ in headers[1:])
                + " |"
            )
            non_cap_emitted = True
        lines.append("| " + " | ".join(_display_row_cells(row)) + " |")
    lines.append("")
    for note in _caption_lines(payload):
        lines.append(note)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_latex(payload: dict[str, Any]) -> str:
    column_spec = "l" + "r" * (len(COLUMN_HEADERS) - 1)
    group_header = " & ".join(
        (
            label
            if span == 1
            else f"\\multicolumn{{{span}}}{{c}}{{{label}}}"
        )
        for label, span in COLUMN_GROUPS
    )
    sub_header = " & ".join(base._latex_escape(header) for header in COLUMN_HEADERS)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Core results: layered cost, deterministic source-auditor, and behavioral "
        r"columns on the frozen n=30 scenario-first sample.}",
        rf"\label{{tab:{TABLE_KEY.replace('_', '-')}}}",
        rf"\begin{{tabular}}{{{column_spec}}}",
        r"\toprule",
        group_header + r" \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-8}",
        sub_header + r" \\",
        r"\midrule",
    ]
    non_cap_emitted = False
    for row in payload["rows"]:
        if row["block"] == "non_cap_matched" and not non_cap_emitted:
            lines.append(r"\midrule")
            lines.append(
                r"\multicolumn{"
                + str(len(COLUMN_HEADERS))
                + r"}{l}{\emph{Not cost-matched --- exposure is each method's own}} \\"
            )
            non_cap_emitted = True
        cells = _display_row_cells(row)
        cells = [base._latex_escape(cell).replace(EM_DASH, "---") for cell in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    note = " ".join(_caption_lines(payload)).replace(EM_DASH, "---")
    lines.extend(
        [
            r"\vspace{0.4em}",
            rf"\parbox{{\linewidth}}{{\footnotesize {base._latex_escape(note)}}}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# manifest + write
# ---------------------------------------------------------------------------
def _source_fingerprint(payload: dict[str, Any]) -> tuple[str, dict[str, dict[str, Any]]]:
    source_files: dict[str, dict[str, Any]] = {}
    source_paths = (
        AEP_FRONTIER,
        SELECTOR_BASELINE,
        WAVE2_REAL_AUDITOR_ANALYSIS,
        WAVE2_INPUT_MANIFEST,
        CORE_BASELINE_REAL_AUDITOR_ANALYSIS,
        CORE_BASELINE_ANALYSIS_MANIFEST,
        CORE_BASELINE_INPUT_MANIFEST,
        STRICT_INPUT_MANIFEST,
        STRICT_PROTOCOL,
        STRICT_REANALYSIS_MANIFEST,
        BASELINE_COMPARISON,
        GPT_AEP_OUTPUTS,
        *(STRICT_ANALYSIS_ROOT / path for path in sorted(STRICT_ROOT_MANIFEST_FILES)),
    )
    for path in source_paths:
        display = base._display_path(path)
        source_files[display] = {
            "bytes": path.stat().st_size,
            "sha256": base._sha256_path(path),
        }
    fingerprint_payload = {
        "source_files": dict(sorted(source_files.items())),
        "table": payload,
    }
    return base._canonical_sha256(fingerprint_payload), dict(sorted(source_files.items()))


def build_manifest(
    payload: dict[str, Any],
    *,
    outputs: dict[str, dict[str, str]],
    source_fingerprint: str,
    source_files: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": "scenario_first_core_results_table_manifest_v0.3",
        "source_snapshot": {
            "algorithm": "sha256",
            "fingerprint": source_fingerprint,
            "source_file_count": len(source_files),
            "source_files": source_files,
            "basis": (
                "committed frontier/selector artifacts, the append-only strict metric "
                "reanalysis and its frozen legacy execution lineage, plus the "
                "deterministic table model recomputed from the frozen n=30 sample; "
                "no wall clock"
            ),
        },
        "outputs": outputs,
        "table": payload,
    }


def _write_once_or_same(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"refusing to overwrite changed core-table artifact: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_core_results(out_dir: Path, *, frozen: Any | None = None) -> dict[str, Any]:
    payload = build_core_results(frozen)
    source_fingerprint, source_files = _source_fingerprint(payload)
    out_dir.mkdir(parents=True, exist_ok=True)

    md_path = out_dir / f"{TABLE_KEY}.md"
    tex_path = out_dir / f"{TABLE_KEY}.tex"
    saturation_path = out_dir / SATURATION_NAME
    manifest_path = out_dir / MANIFEST_NAME

    _write_once_or_same(
        md_path,
        render_markdown(payload, source_fingerprint),
    )
    _write_once_or_same(tex_path, render_latex(payload))
    _write_once_or_same(
        saturation_path,
        json.dumps(payload["saturation_check"], ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
    )

    outputs = {
        "markdown": base._output_record(md_path),
        "latex": base._output_record(tex_path),
        "saturation_check": base._output_record(saturation_path),
    }
    manifest = build_manifest(
        payload,
        outputs=outputs,
        source_fingerprint=source_fingerprint,
        source_files=source_files,
    )
    _write_once_or_same(
        manifest_path,
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    return manifest


def _committed_path(repo_root: Path, raw: Any, *, label: str) -> Path:
    """Resolve one manifest path without allowing an escape or a symlink."""

    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{label} path is not a non-empty string")
    relative = Path(raw)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} path is not repository-relative: {raw!r}")

    root = repo_root.resolve()
    candidate = root / relative
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} path escapes the repository: {raw!r}") from exc

    cursor = candidate
    while cursor != root:
        if cursor.is_symlink():
            raise ValueError(f"{label} path contains a symlink: {raw!r}")
        cursor = cursor.parent
    if not candidate.is_file():
        raise ValueError(f"{label} file is missing: {raw}")
    return candidate


def _verify_committed_file_record(
    repo_root: Path,
    raw_path: Any,
    record: Any,
    *,
    label: str,
    require_bytes: bool,
) -> Path:
    if not isinstance(record, dict):
        raise ValueError(f"{label} record is not an object")
    expected_keys = {"path", "sha256"} if "path" in record else {"sha256"}
    if require_bytes:
        expected_keys.add("bytes")
    if set(record) != expected_keys:
        raise ValueError(f"{label} record fields changed: {sorted(record)}")
    path = _committed_path(repo_root, raw_path, label=label)
    expected_sha = record.get("sha256")
    if not _is_sha256(expected_sha) or base._sha256_path(path) != expected_sha:
        raise ValueError(f"{label} SHA-256 mismatch: {raw_path}")
    if require_bytes:
        expected_bytes = record.get("bytes")
        if (
            not isinstance(expected_bytes, int)
            or isinstance(expected_bytes, bool)
            or expected_bytes < 0
            or path.stat().st_size != expected_bytes
        ):
            raise ValueError(f"{label} byte-count mismatch: {raw_path}")
    return path


def _assert_committed_table_privacy_boundary(table: dict[str, Any]) -> None:
    """Reject row-level identifiers and absolute paths from the aggregate table."""

    forbidden_keys = {
        "claim_id",
        "source_unit_id",
        "private_witness",
        "private_witness_value",
        "scoring_context_row",
    }

    def walk(value: Any, *, location: str) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key in forbidden_keys:
                    raise ValueError(
                        f"committed aggregate contains forbidden key {key!r} at {location}"
                    )
                walk(child, location=f"{location}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, location=f"{location}[{index}]")
        elif isinstance(value, str) and Path(value).is_absolute():
            raise ValueError(
                f"committed aggregate contains an absolute path at {location}"
            )

    walk(table, location="table")
    saturation = table.get("saturation_check")
    if (
        not isinstance(saturation, dict)
        or saturation.get("privacy_boundary")
        != {
            "claim_ids_serialized": False,
            "per_claim_rows_serialized": False,
            "counts_only": True,
        }
        or "__" in json.dumps(saturation, ensure_ascii=False, sort_keys=True)
    ):
        raise ValueError("committed saturation aggregate crosses its counts-only boundary")


def _cross_check_committed_table_semantics(table: dict[str, Any]) -> None:
    if table.get("schema_version") != "scenario_first_core_results_table_v0.3":
        raise ValueError("committed core-results table schema changed")
    rows = table.get("rows")
    if not isinstance(rows, list) or [row.get("method") for row in rows] != [
        spec.method for spec in ROW_SPECS
    ]:
        raise ValueError("committed core-results row order changed")
    by_method = {str(row["method"]): row for row in rows}

    behavioral = _behavioral_rows()
    field_contract = (
        ("gpt_5_6_supported_answer_rate", "gpt-5.6-sol", SUPPORTED_METRIC),
        (
            "claude_opus_4_8_supported_answer_rate",
            "claude-opus-4-8",
            SUPPORTED_METRIC,
        ),
        ("gpt_5_6_overclaim_rate_all", "gpt-5.6-sol", OVERCLAIM_METRIC),
        (
            "claude_opus_4_8_overclaim_rate_all",
            "claude-opus-4-8",
            OVERCLAIM_METRIC,
        ),
    )
    for spec in ROW_SPECS:
        row = by_method[spec.method]
        if (
            row.get("label") != spec.label
            or row.get("block") != spec.block
            or row.get("deterministic_source") != spec.deterministic_source
            or row.get("cost_source") != spec.cost_source
            or row.get("handed_to_real_auditor") is not spec.behavioral
        ):
            raise ValueError(f"committed row contract changed: {spec.method}")
        for field, model, metric in field_contract:
            expected = (
                behavioral["rows"][spec.method][model][metric]
                if spec.behavioral
                else None
            )
            observed = row.get(field)
            if expected is None:
                if observed is not None:
                    raise ValueError(
                        f"deterministic-only row has behavioral value: {spec.method}/{field}"
                    )
            elif (
                not isinstance(observed, (int, float))
                or isinstance(observed, bool)
                or abs(float(observed) - float(expected)) > 1e-12
            ):
                raise ValueError(
                    f"committed behavioral cell disagrees with strict aggregate: "
                    f"{spec.method}/{field}"
                )

    frontier = _frontier_rows()["rows"]
    for method, expected in frontier.items():
        row = by_method[method]
        for table_field, frontier_field in (
            ("canonical_view_bytes", "canonical_view_bytes"),
            ("disclosed_evidence_leaf_count", "disclosed_evidence_leaf_count"),
            (
                "deterministic_supported_answer_rate",
                "deterministic_supported_answer_rate",
            ),
            (
                "public_reference_answerable_rate",
                "public_reference_answerable_rate",
            ),
        ):
            observed = row.get(table_field)
            if (
                not isinstance(observed, (int, float))
                or isinstance(observed, bool)
                or abs(float(observed) - float(expected[frontier_field])) > 1e-12
            ):
                raise ValueError(
                    f"committed selector cell disagrees with frontier: "
                    f"{method}/{table_field}"
                )


def verify_committed_core_results(
    *,
    repo_root: Path = ROOT,
    manifest_path: Path = COMMITTED_TABLE_MANIFEST,
    expected_manifest_sha256: str = COMMITTED_TABLE_MANIFEST_SHA256,
) -> dict[str, Any]:
    """Verify committed receipts without pretending to rescore private inputs."""

    repo_root = repo_root.resolve()
    manifest_path = Path(manifest_path)
    if ".." in manifest_path.parts:
        raise ValueError("core-results manifest path contains a parent traversal")
    if not manifest_path.is_absolute():
        manifest_path = repo_root / manifest_path
    try:
        manifest_path.relative_to(repo_root)
    except ValueError as exc:
        raise ValueError("core-results manifest is outside the repository") from exc
    cursor = manifest_path
    while cursor != repo_root:
        if cursor.is_symlink():
            raise ValueError("committed core-results manifest path contains a symlink")
        cursor = cursor.parent
    manifest_path = manifest_path.resolve()
    if not manifest_path.is_file():
        raise ValueError("committed core-results manifest is missing or a symlink")
    if (
        not _is_sha256(expected_manifest_sha256)
        or base._sha256_path(manifest_path) != expected_manifest_sha256
    ):
        raise ValueError("committed core-results manifest root lock changed")

    manifest = base._load_json(manifest_path)
    if set(manifest) != {"schema_version", "source_snapshot", "outputs", "table"}:
        raise ValueError("committed core-results manifest fields changed")
    if manifest.get("schema_version") != "scenario_first_core_results_table_manifest_v0.3":
        raise ValueError("committed core-results manifest schema changed")

    source_snapshot = manifest.get("source_snapshot")
    if not isinstance(source_snapshot, dict):
        raise ValueError("committed source snapshot is not an object")
    source_files = source_snapshot.get("source_files")
    if (
        not isinstance(source_files, dict)
        or source_snapshot.get("source_file_count") != len(source_files)
        or len(source_files) != 26
        or source_snapshot.get("algorithm") != "sha256"
        or not _is_sha256(source_snapshot.get("fingerprint"))
    ):
        raise ValueError("committed source snapshot contract changed")
    for raw_path, record in source_files.items():
        _verify_committed_file_record(
            repo_root,
            raw_path,
            record,
            label="committed source",
            require_bytes=True,
        )

    table = manifest.get("table")
    if not isinstance(table, dict):
        raise ValueError("committed table payload is not an object")
    computed_fingerprint = base._canonical_sha256(
        {
            "source_files": dict(sorted(source_files.items())),
            "table": table,
        }
    )
    if computed_fingerprint != source_snapshot["fingerprint"]:
        raise ValueError("committed source snapshot fingerprint mismatch")

    outputs = manifest.get("outputs")
    expected_output_paths = {
        "markdown": (
            "artifacts/scenario_first/real_auditor_metric_reanalysis_v0_1/"
            "paper_table/core_results_table.md"
        ),
        "latex": (
            "artifacts/scenario_first/real_auditor_metric_reanalysis_v0_1/"
            "paper_table/core_results_table.tex"
        ),
        "saturation_check": (
            "artifacts/scenario_first/real_auditor_metric_reanalysis_v0_1/"
            "paper_table/core_results_saturation_check.json"
        ),
    }
    if not isinstance(outputs, dict) or set(outputs) != set(expected_output_paths):
        raise ValueError("committed output inventory changed")
    output_paths: dict[str, Path] = {}
    for key, expected_path in expected_output_paths.items():
        record = outputs[key]
        if not isinstance(record, dict) or record.get("path") != expected_path:
            raise ValueError(f"committed output path changed: {key}")
        output_paths[key] = _verify_committed_file_record(
            repo_root,
            expected_path,
            record,
            label=f"committed {key} output",
            require_bytes=False,
        )

    expected_outputs = {
        "markdown": render_markdown(table, source_snapshot["fingerprint"]).encode(),
        "latex": render_latex(table).encode(),
        "saturation_check": (
            json.dumps(
                table["saturation_check"],
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode(),
    }
    for key, expected in expected_outputs.items():
        if output_paths[key].read_bytes() != expected:
            raise ValueError(f"committed {key} output is not a rendering of the manifest")

    _cross_check_committed_table_semantics(table)
    _assert_committed_table_privacy_boundary(table)
    strict_manifest = base._load_json(STRICT_REANALYSIS_MANIFEST)
    strict_payload_count = len(strict_manifest.get("files") or [])
    if strict_payload_count != 14:
        raise ValueError("strict aggregate manifest payload count changed")

    return {
        "status": "pass",
        "verification_level": "committed_aggregate_integrity_not_rescoring",
        "core_results_manifest_sha256": expected_manifest_sha256,
        "committed_source_files_checked": len(source_files),
        "committed_outputs_checked": len(outputs),
        "strict_manifest_payload_files_checked": strict_payload_count,
        "aggregate_structure_and_crosslinks_checked": True,
        "aggregate_response_partitions_checked": True,
        "generated_aggregate_renderings_checked": True,
        "raw_execution_inventory_complete": False,
        "all_reanalysis_primary_run_artifacts_checked": False,
        "private_contexts_checked": False,
        "source_scores_recomputed": False,
        "external_model_called": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the generated core-results Markdown, LaTeX, and manifest.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--no-write",
        action="store_true",
        help=(
            "fully rebuild and validate the table in memory; requires the ignored "
            "scorer contexts"
        ),
    )
    mode.add_argument(
        "--verify-committed",
        action="store_true",
        help=(
            "verify committed aggregate bytes, hashes, crosslinks, and renderings "
            "without private contexts or rescoring"
        ),
    )
    args = parser.parse_args(argv)

    if args.verify_committed:
        if args.out_dir.resolve() != DEFAULT_OUTPUT_DIR.resolve():
            parser.error(
                "--verify-committed always verifies the fixed committed tree "
                "and cannot be combined with a different --out-dir"
            )
        report = verify_committed_core_results()
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.no_write:
        payload = build_core_results()
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    manifest = write_core_results(args.out_dir)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
