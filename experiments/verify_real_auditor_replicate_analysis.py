#!/usr/bin/env python3
"""Recompute and authenticate the frozen real-auditor replicate analysis.

The verifier delegates all input, provenance, run-report, output, and scoring
contracts to the frozen analyzer. It writes the deterministic seven-file
analysis bundle to a fresh temporary directory and compares every byte with the
paper-facing wave1 bundle. No external model or network access is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import analyze_real_auditor_replicates as frozen_analyzer  # noqa: E402


DEFAULT_INPUT_MANIFEST = (
    ROOT / "artifacts/scenario_first/real_auditor_replicates/input_manifest.json"
)
DEFAULT_ANALYSIS_DIR = (
    ROOT / "artifacts/scenario_first/real_auditor_replicates/analysis/wave1"
)
DEFAULT_EXECUTION_AUDIT = (
    ROOT
    / "artifacts/scenario_first/real_auditor_replicates/analysis/"
    "execution_audit/execution_audit.json"
)
ANALYSIS_OUTPUT_NAMES = (
    "analysis.json",
    "condition_replicate_estimates.csv",
    "across_condition_unpaired_deltas.csv",
    "policy_cells.csv",
    "overclaim.csv",
    "sensitivity.csv",
    "analysis.md",
)

ANALYSIS_TOP_LEVEL_KEYS = frozenset(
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
    }
)
ANALYSIS_SECTION_KEYS: dict[str, frozenset[str]] = {
    "design": frozenset(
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
        }
    ),
    "bootstrap": frozenset(
        {
            "seed",
            "n_resamples",
            "confidence",
            "condition_replicate_marginals",
            "across_condition_marginals",
            "primary_contrast",
            "caveat",
        }
    ),
    "input_manifest": frozenset(
        {"path", "sha256", "provenance_lock_sha256", "provenance_file_count"}
    ),
    "policy_cells": frozenset({"run_level", "across_replicates"}),
    "independent_aep_minus_metadata_only": frozenset(
        {
            "estimand",
            "replicate_pairing",
            "direction",
            "condition_replicate_estimates",
            "across_conditions",
        }
    ),
    "sensitivity": frozenset({"status", "run_level", "across_replicates"}),
    "privacy_boundary": frozenset(
        {
            "private_contexts_loaded_after_public_and_provenance_validation",
            "per_claim_rows_serialized",
            "per_cluster_rows_serialized",
            "packet_or_claim_ids_serialized",
            "private_witness_or_context_values_serialized",
            "external_model_called_by_analyzer",
        }
    ),
}

PROVENANCE_ROW_KEYS = frozenset(
    {
        "model_id",
        "effort",
        "artifact_group_id",
        "fixed_condition_replicate_id",
        "aep_condition_replicate_id",
        "statistical_pairing",
        "harness",
        "cli_version",
        "harness_sha256",
        "fixed_prompt_contract_sha256",
        "aep_prompt_contract_sha256",
        "fixed_run_report_sha256",
        "fixed_outputs_sha256",
        "aep_run_report_sha256",
        "aep_outputs_sha256",
        "fixed_model_calls",
        "aep_model_calls",
    }
)
RUN_LEVEL_ROW_KEYS = frozenset(
    {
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
)
POLICY_ACROSS_ROW_KEYS = frozenset(
    {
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
)
CONTRAST_ROW_KEYS = frozenset(
    {
        "model_id",
        "effort",
        "metric",
        "target_method",
        "reference_method",
        "target_replicate_mean",
        "target_replicate_sd",
        "target_replicate_min",
        "target_replicate_max",
        "reference_replicate_mean",
        "reference_replicate_sd",
        "reference_replicate_min",
        "reference_replicate_max",
        "delta_of_condition_means",
        "two_stage_ci_lower",
        "two_stage_ci_upper",
        "target_condition_replicate_ids",
        "reference_condition_replicate_ids",
        "n_target_condition_replicates",
        "n_reference_condition_replicates",
        "n_independent_clusters_per_condition",
        "replicate_pairing",
        "bootstrap_method",
    }
)
OVERCLAIM_ROW_KEYS = frozenset(
    {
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
)
SENSITIVITY_RUN_ROW_KEYS = frozenset(
    {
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
)
SENSITIVITY_ACROSS_ROW_SCHEMAS = (
    frozenset(
        {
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
    ),
    frozenset(
        {
            "summary_type",
            "dimension",
            "name",
            "source",
            "model_id",
            "effort",
            "metric",
            "target_method",
            "reference_method",
            "delta_of_condition_means",
            "n_target_condition_replicates",
            "n_reference_condition_replicates",
            "replicate_pairing",
            "inferential",
        }
    ),
)

PRIVATE_TOP_LEVEL_MARKERS = (
    "private",
    "witness",
    "claim_row",
    "cluster_row",
    "packet_id",
    "claim_id",
    "unit_id",
    "context",
)
EXECUTION_AUDIT_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "status",
        "audit_date",
        "audit_mode",
        "preregistration",
        "execution_protocol",
        "call_accounting",
        "scored_artifact_integrity",
        "findings",
        "result_use_recommendation",
        "sources",
        "fingerprint",
    }
)

# The cache contains only bundles already produced by the frozen analyzer in a
# fresh temporary directory. Its key covers the validated provenance lock,
# input-manifest bytes, and all 16 planned run/output file bytes. Every verifier
# call still reruns both frozen load_plan phases before consulting this cache.
_RECOMPUTED_BUNDLE_CACHE: dict[str, dict[str, bytes]] = {}


class ReplicateAnalysisVerificationError(ValueError):
    """Fail-closed verifier error with a stable readiness code."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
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


def _load_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReplicateAnalysisVerificationError(
            "analysis_bundle_unreadable",
            f"{label} is not readable JSON: {type(exc).__name__}",
        ) from exc
    if not isinstance(value, dict):
        raise ReplicateAnalysisVerificationError(
            "analysis_document_invalid", f"{label} must be a JSON object"
        )
    return value


def _schema_error(code: str, detail: str) -> dict[str, str]:
    return {"code": code, "detail": detail}


def _check_object_keys(
    value: Any,
    *,
    expected: frozenset[str],
    label: str,
    errors: list[dict[str, str]],
) -> None:
    if not isinstance(value, dict):
        errors.append(
            _schema_error(
                "analysis_section_schema_invalid", f"{label} must be an object"
            )
        )
        return
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        errors.append(
            _schema_error(
                "analysis_section_schema_invalid",
                f"{label} keys are not exact; missing={missing}, unknown={unknown}",
            )
        )


def _check_row_list(
    value: Any,
    *,
    expected_length: int,
    schemas: tuple[frozenset[str], ...],
    label: str,
    errors: list[dict[str, str]],
) -> None:
    if not isinstance(value, list):
        errors.append(
            _schema_error(
                "analysis_section_schema_invalid", f"{label} must be a list"
            )
        )
        return
    if len(value) != expected_length:
        errors.append(
            _schema_error(
                "analysis_section_schema_invalid",
                f"{label} must contain exactly {expected_length} rows, found {len(value)}",
            )
        )
    invalid = [
        index
        for index, row in enumerate(value)
        if not isinstance(row, dict) or frozenset(row) not in schemas
    ]
    if invalid:
        errors.append(
            _schema_error(
                "analysis_section_schema_invalid",
                f"{label} has non-object or non-exact row schemas at indexes {invalid}",
            )
        )


def analysis_schema_errors(value: Any) -> list[dict[str, str]]:
    """Return exact top-level, section, and aggregate-row schema errors."""
    if not isinstance(value, dict):
        return [
            _schema_error(
                "analysis_document_invalid", "replicate analysis must be a JSON object"
            )
        ]

    errors: list[dict[str, str]] = []
    actual_top = set(value)
    missing = sorted(ANALYSIS_TOP_LEVEL_KEYS - actual_top)
    unknown = sorted(actual_top - ANALYSIS_TOP_LEVEL_KEYS)
    private_unknown = [
        key
        for key in unknown
        if any(marker in key.lower() for marker in PRIVATE_TOP_LEVEL_MARKERS)
    ]
    if private_unknown:
        errors.append(
            _schema_error(
                "analysis_private_top_level_forbidden",
                "potentially private top-level fields are forbidden: "
                + ", ".join(private_unknown),
            )
        )
    if missing or unknown:
        errors.append(
            _schema_error(
                "analysis_top_level_schema_invalid",
                f"analysis keys are not exact; missing={missing}, unknown={unknown}",
            )
        )

    for section, keys in ANALYSIS_SECTION_KEYS.items():
        if section in value:
            _check_object_keys(
                value[section], expected=keys, label=section, errors=errors
            )

    _check_row_list(
        value.get("provenance"),
        expected_length=4,
        schemas=(PROVENANCE_ROW_KEYS,),
        label="provenance",
        errors=errors,
    )
    policy = value.get("policy_cells")
    if isinstance(policy, dict):
        _check_row_list(
            policy.get("run_level"),
            expected_length=64,
            schemas=(RUN_LEVEL_ROW_KEYS,),
            label="policy_cells.run_level",
            errors=errors,
        )
        _check_row_list(
            policy.get("across_replicates"),
            expected_length=32,
            schemas=(POLICY_ACROSS_ROW_KEYS,),
            label="policy_cells.across_replicates",
            errors=errors,
        )
    contrast = value.get("independent_aep_minus_metadata_only")
    if isinstance(contrast, dict):
        _check_row_list(
            contrast.get("condition_replicate_estimates"),
            expected_length=32,
            schemas=(RUN_LEVEL_ROW_KEYS,),
            label="independent_aep_minus_metadata_only.condition_replicate_estimates",
            errors=errors,
        )
        _check_row_list(
            contrast.get("across_conditions"),
            expected_length=8,
            schemas=(CONTRAST_ROW_KEYS,),
            label="independent_aep_minus_metadata_only.across_conditions",
            errors=errors,
        )
    _check_row_list(
        value.get("overclaim"),
        expected_length=16,
        schemas=(OVERCLAIM_ROW_KEYS,),
        label="overclaim",
        errors=errors,
    )
    sensitivity = value.get("sensitivity")
    if isinstance(sensitivity, dict):
        _check_row_list(
            sensitivity.get("run_level"),
            expected_length=384,
            schemas=(SENSITIVITY_RUN_ROW_KEYS,),
            label="sensitivity.run_level",
            errors=errors,
        )
        _check_row_list(
            sensitivity.get("across_replicates"),
            expected_length=288,
            schemas=SENSITIVITY_ACROSS_ROW_SCHEMAS,
            label="sensitivity.across_replicates",
            errors=errors,
        )
    return errors


def _verify_analysis_manifest_declaration(
    analysis: Mapping[str, Any],
    *,
    plan: Any,
    input_manifest: Path,
) -> None:
    declared = analysis.get("input_manifest")
    expected = {
        "path": _display_path(input_manifest),
        "sha256": _file_sha256(input_manifest),
        "provenance_lock_sha256": _canonical_sha256(plan.provenance_lock),
        "provenance_file_count": len(plan.provenance_lock["files"]),
    }
    if declared != expected:
        raise ReplicateAnalysisVerificationError(
            "input_manifest_declaration_mismatch",
            "analysis input_manifest does not match the validated manifest bytes and provenance lock",
        )


def _verify_planned_run_artifacts(
    analysis: Mapping[str, Any], *, plan: Any
) -> list[dict[str, str]]:
    provenance = analysis.get("provenance")
    if not isinstance(provenance, list):
        raise ReplicateAnalysisVerificationError(
            "analysis_provenance_invalid", "analysis provenance is not a list"
        )
    declared = {
        (row.get("model_id"), row.get("artifact_group_id")): row
        for row in provenance
        if isinstance(row, dict)
    }
    if len(declared) != 4:
        raise ReplicateAnalysisVerificationError(
            "analysis_provenance_invalid",
            "analysis provenance does not contain four unique artifact groups",
        )

    records: list[dict[str, str]] = []
    seen_paths: set[Path] = set()
    for model in plan.models:
        for artifacts in model.replicates:
            key = (model.model_id, artifacts.replicate_id)
            row = declared.get(key)
            if row is None:
                raise ReplicateAnalysisVerificationError(
                    "analysis_provenance_schedule_mismatch",
                    f"analysis provenance is missing locked artifact group {key}",
                )
            files = (
                (
                    "fixed_run_report",
                    artifacts.fixed_run_report,
                    "fixed_run_report_sha256",
                ),
                ("fixed_outputs", artifacts.fixed_outputs, "fixed_outputs_sha256"),
                ("aep_run_report", artifacts.aep_run_report, "aep_run_report_sha256"),
                ("aep_outputs", artifacts.aep_outputs, "aep_outputs_sha256"),
            )
            for role, path, hash_field in files:
                resolved = path.resolve()
                if resolved in seen_paths:
                    raise ReplicateAnalysisVerificationError(
                        "locked_run_artifact_path_reused",
                        f"locked plan reuses a run artifact path: {_display_path(resolved)}",
                    )
                seen_paths.add(resolved)
                actual_sha256 = _file_sha256(resolved)
                if row.get(hash_field) != actual_sha256:
                    raise ReplicateAnalysisVerificationError(
                        "run_artifact_sha256_mismatch",
                        f"{key} {role} bytes do not match analysis provenance",
                    )
                records.append(
                    {
                        "model_id": model.model_id,
                        "artifact_group_id": artifacts.replicate_id,
                        "role": role,
                        "path": _display_path(resolved),
                        "sha256": actual_sha256,
                    }
                )
    if len(records) != 16 or len(seen_paths) != 16:
        raise ReplicateAnalysisVerificationError(
            "locked_run_artifact_count_mismatch",
            f"expected 16 unique planned run/output files, found {len(seen_paths)}",
        )
    return records


def verify_real_auditor_execution_audit(
    *,
    execution_audit: Path = DEFAULT_EXECUTION_AUDIT,
    analysis_path: Path | None = None,
) -> dict[str, Any]:
    """Validate and sanitize the conservative wave1 execution-audit caveat."""
    execution_audit = execution_audit.resolve()
    analysis_path = (analysis_path or (DEFAULT_ANALYSIS_DIR / "analysis.json")).resolve()
    if not execution_audit.is_file():
        raise ReplicateAnalysisVerificationError(
            "execution_audit_missing", f"execution audit is missing: {execution_audit}"
        )
    if not analysis_path.is_file():
        raise ReplicateAnalysisVerificationError(
            "analysis_missing", f"execution audit analysis target is missing: {analysis_path}"
        )
    document = _load_json_object(execution_audit, label="wave1 execution audit")
    if set(document) != EXECUTION_AUDIT_TOP_LEVEL_KEYS:
        raise ReplicateAnalysisVerificationError(
            "execution_audit_schema_invalid",
            "execution audit top-level keys do not match the public aggregate schema",
        )
    if (
        document.get("schema_version")
        != "scenario_first_real_auditor_wave1_execution_audit_v0.2"
        or document.get("status")
        != "completed_with_documented_execution_deviation"
    ):
        raise ReplicateAnalysisVerificationError(
            "execution_audit_status_invalid",
            "execution audit must retain the documented-deviation status",
        )

    audit_mode = document.get("audit_mode")
    if not isinstance(audit_mode, dict) or not bool(
        audit_mode.get("external_model_calls") == 0
        and audit_mode.get("network_access") is False
        and audit_mode.get("read_only_sources") is True
    ):
        raise ReplicateAnalysisVerificationError(
            "execution_audit_mode_invalid",
            "execution audit must be read-only with zero network/model calls",
        )

    accounting = document.get("call_accounting")
    attempt_count = accounting.get("attempt_count") if isinstance(accounting, dict) else None
    kind = attempt_count.get("kind") if isinstance(attempt_count, dict) else None
    if not bool(
        isinstance(attempt_count, dict)
        and set(attempt_count)
        == {"kind", "lower_bound", "scope", "upper_bound", "upper_bound_status"}
        and kind == "lower_bound"
        and attempt_count.get("lower_bound") == 38
        and attempt_count.get("scope")
        == "all wave execution, including any overwritten prehistory"
        and attempt_count.get("upper_bound") is None
        and attempt_count.get("upper_bound_status") == "unknown"
        and accounting.get("preregistered_hard_ceiling") == 42
        and accounting.get("within_hard_ceiling") == "not_auditable"
        and accounting.get("unretained_prehistory_excluded") is False
    ):
        raise ReplicateAnalysisVerificationError(
            "execution_attempt_accounting_not_conservative",
            "execution audit must record an auditable lower bound of 38, unknown upper bound, "
            "and not_auditable hard-ceiling compliance",
        )

    protocol = document.get("execution_protocol")
    if not isinstance(protocol, dict) or not bool(
        protocol.get("status") == "deviation"
        and protocol.get("first_attempt_evidence_complete") is False
    ):
        raise ReplicateAnalysisVerificationError(
            "execution_protocol_caveat_missing",
            "execution audit must retain the stop-rule deviation and incomplete first-attempt evidence",
        )

    recommendation = document.get("result_use_recommendation")
    required_disclosure = (
        recommendation.get("required_disclosure")
        if isinstance(recommendation, dict)
        else None
    )
    disclosure_lower = (
        required_disclosure.lower() if isinstance(required_disclosure, str) else ""
    )
    if not isinstance(recommendation, dict) or not bool(
        recommendation.get("confirmatory_status")
        == "completed_with_documented_execution_deviation"
        and recommendation.get("prohibited_characterization")
        == "zero-deviation preregistered confirmation"
        and set(recommendation.get("permitted_uses") or [])
        == {"transparent_aggregate", "transparent_sensitivity_analysis"}
        and isinstance(required_disclosure, str)
        and required_disclosure
        and ("lower bound" in disclosure_lower or "at least 38" in disclosure_lower)
        and (
            "not auditable" in disclosure_lower
            or "non-auditable" in disclosure_lower
        )
        and "exact 38" not in disclosure_lower
    ):
        raise ReplicateAnalysisVerificationError(
            "execution_result_use_boundary_invalid",
            "execution audit must prohibit zero-deviation confirmation and require disclosure",
        )

    findings_value = document.get("findings")
    findings = {
        row.get("id"): row
        for row in findings_value or []
        if isinstance(row, dict) and isinstance(row.get("id"), str)
    }
    stop_rule = findings.get("claude_r03_fixed_stop_rule_deviation") or {}
    retention = findings.get("first_report_and_failure_payloads_overwritten") or {}
    upper_bound = findings.get("execution_attempt_upper_bound_not_auditable") or {}
    downgrade = findings.get("confirmatory_status_downgrade") or {}
    if not bool(
        stop_rule.get("status") == "deviation"
        and retention.get("status") == "not_fully_auditable"
        and retention.get("first_report_retained") is False
        and retention.get("first_failure_payloads_retained") is False
        and upper_bound.get("status") == "not_auditable"
        and upper_bound.get("attempt_lower_bound") == 38
        and upper_bound.get("attempt_upper_bound") is None
        and upper_bound.get("within_hard_ceiling") == "not_auditable"
        and downgrade.get("status")
        == "completed_with_documented_execution_deviation"
    ):
        raise ReplicateAnalysisVerificationError(
            "execution_findings_incomplete",
            "execution audit must retain stop-rule, overwritten-evidence, and downgrade findings",
        )

    integrity = document.get("scored_artifact_integrity")
    analyzer = integrity.get("analyzer") if isinstance(integrity, dict) else None
    if not bool(
        isinstance(analyzer, dict)
        and integrity.get("all_report_and_output_sha256_match_analysis_provenance") is True
        and analyzer.get("analysis_sha256") == _file_sha256(analysis_path)
        and analyzer.get("status") == "complete"
        and analyzer.get("external_model_called") is False
    ):
        raise ReplicateAnalysisVerificationError(
            "execution_analysis_binding_invalid",
            "execution audit is not bound to the authenticated wave1 analysis bytes",
        )

    fingerprint = document.get("fingerprint")
    payload = {key: value for key, value in document.items() if key != "fingerprint"}
    if not isinstance(fingerprint, dict) or not bool(
        fingerprint.get("algorithm") == "sha256"
        and fingerprint.get("sha256") == _canonical_sha256(payload)
    ):
        raise ReplicateAnalysisVerificationError(
            "execution_audit_fingerprint_invalid",
            "execution audit canonical fingerprint does not match its content",
        )

    return {
        "path": _display_path(execution_audit),
        "sha256": _file_sha256(execution_audit),
        "schema_version": document["schema_version"],
        "status": document["status"],
        "fingerprint_sha256": fingerprint["sha256"],
        "attempt_accounting": {
            "kind": kind,
            "lower_bound": 38,
            "upper_bound": None,
            "preregistered_hard_ceiling": 42,
            "within_hard_ceiling": "not_auditable",
        },
        "first_attempt_evidence_complete": False,
        "initial_run_report_retained": False,
        "failed_cell_payloads_retained": False,
        "permitted_uses": recommendation["permitted_uses"],
        "prohibited_characterization": recommendation["prohibited_characterization"],
        "required_disclosure": required_disclosure,
    }


def verify_real_auditor_replicate_analysis(
    *,
    analysis_dir: Path = DEFAULT_ANALYSIS_DIR,
    input_manifest: Path = DEFAULT_INPUT_MANIFEST,
    context_root: Path = ROOT,
) -> dict[str, Any]:
    """Validate inputs and deterministically reproduce the seven output files."""
    analysis_dir = analysis_dir.resolve()
    input_manifest = input_manifest.resolve()
    context_root = context_root.resolve()
    analysis_path = analysis_dir / "analysis.json"
    if not analysis_path.is_file():
        raise ReplicateAnalysisVerificationError(
            "analysis_missing", f"analysis bundle is missing {analysis_path}"
        )
    if not input_manifest.is_file():
        raise ReplicateAnalysisVerificationError(
            "input_manifest_missing", f"input manifest is missing: {input_manifest}"
        )

    # Required first phase: validate every frozen input/provenance lock before
    # any planned run artifact or scorer-private context is opened.
    try:
        preflight_plan = frozen_analyzer.load_plan(
            input_manifest,
            context_root=context_root,
            require_run_artifacts=False,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ReplicateAnalysisVerificationError(
            "frozen_input_lock_validation_failed",
            f"frozen analyzer input-lock preflight failed: {exc}",
        ) from exc

    analysis = _load_json_object(analysis_path, label="replicate analysis")
    schema_errors = analysis_schema_errors(analysis)
    if schema_errors:
        first = schema_errors[0]
        raise ReplicateAnalysisVerificationError(first["code"], first["detail"])
    _verify_analysis_manifest_declaration(
        analysis, plan=preflight_plan, input_manifest=input_manifest
    )

    try:
        plan = frozen_analyzer.load_plan(
            input_manifest,
            context_root=context_root,
            require_run_artifacts=True,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ReplicateAnalysisVerificationError(
            "planned_run_validation_failed",
            f"frozen analyzer rejected a planned run/output/attestation file: {exc}",
        ) from exc
    run_records = _verify_planned_run_artifacts(analysis, plan=plan)

    official_names = {
        path.name for path in analysis_dir.iterdir() if path.is_file()
    }
    if official_names != set(ANALYSIS_OUTPUT_NAMES):
        missing = sorted(set(ANALYSIS_OUTPUT_NAMES) - official_names)
        unknown = sorted(official_names - set(ANALYSIS_OUTPUT_NAMES))
        raise ReplicateAnalysisVerificationError(
            "analysis_output_set_mismatch",
            f"wave1 output set is not exactly seven files; missing={missing}, unknown={unknown}",
        )

    authenticated_input_key = _canonical_sha256(
        {
            "input_manifest_sha256": _file_sha256(input_manifest),
            "provenance_lock_sha256": _canonical_sha256(plan.provenance_lock),
            "run_artifacts": run_records,
        }
    )
    recomputed_bundle = _RECOMPUTED_BUNDLE_CACHE.get(authenticated_input_key)
    if recomputed_bundle is None:
        try:
            recomputed_report = frozen_analyzer.analyze_plan(
                plan, context_root=context_root
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise ReplicateAnalysisVerificationError(
                "analysis_recomputation_failed",
                f"frozen analyzer deterministic recomputation failed: {exc}",
            ) from exc
        with tempfile.TemporaryDirectory(prefix="real-auditor-analysis-verify-") as tmp:
            fresh_dir = Path(tmp) / "wave1"
            try:
                frozen_analyzer.write_outputs(recomputed_report, fresh_dir)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                raise ReplicateAnalysisVerificationError(
                    "analysis_recomputed_output_write_failed",
                    f"could not write recomputed analysis bundle: {exc}",
                ) from exc
            recomputed_bundle = {
                name: (fresh_dir / name).read_bytes() for name in ANALYSIS_OUTPUT_NAMES
            }
        _RECOMPUTED_BUNDLE_CACHE[authenticated_input_key] = recomputed_bundle

    output_records: dict[str, dict[str, str]] = {}
    for name in ANALYSIS_OUTPUT_NAMES:
        official = analysis_dir / name
        official_bytes = official.read_bytes()
        recomputed_bytes = recomputed_bundle[name]
        official_sha256 = hashlib.sha256(official_bytes).hexdigest()
        recomputed_sha256 = hashlib.sha256(recomputed_bytes).hexdigest()
        if official_bytes != recomputed_bytes or official_sha256 != recomputed_sha256:
            raise ReplicateAnalysisVerificationError(
                "analysis_output_recomputation_mismatch",
                f"{name} differs from the fresh frozen-analyzer recomputation "
                f"(official={official_sha256}, recomputed={recomputed_sha256})",
            )
        output_records[name] = {
            "path": _display_path(official),
            "sha256": official_sha256,
        }

    return {
        "status": "verified_recomputed_byte_identical",
        "frozen_input_lock_verified_first": True,
        "external_model_called": False,
        "recomputation_basis": "fresh_temporary_seven_file_bundle",
        "input_manifest": {
            "path": _display_path(input_manifest),
            "sha256": _file_sha256(input_manifest),
            "provenance_lock_sha256": _canonical_sha256(plan.provenance_lock),
            "provenance_file_count": len(plan.provenance_lock["files"]),
        },
        "planned_run_artifact_file_count": len(run_records),
        "planned_run_artifact_fingerprint": _canonical_sha256(run_records),
        "analysis_output_file_count": len(output_records),
        "analysis_outputs": output_records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--input-manifest", type=Path, default=DEFAULT_INPUT_MANIFEST)
    parser.add_argument("--private-context-root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        result = verify_real_auditor_replicate_analysis(
            analysis_dir=args.analysis_dir,
            input_manifest=args.input_manifest,
            context_root=args.private_context_root,
        )
    except ReplicateAnalysisVerificationError as exc:
        print(f"FATAL [{exc.code}]: {exc.detail}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
