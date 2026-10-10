#!/usr/bin/env python3
"""Audit paper-facing validity signals without regenerating scenario packets.

This command reads committed scenario-first cases, curves, and the bounded LLM
sample.  It emits aggregate diagnostics only; raw claim targets and source
payloads are never copied into the report.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first.packet_accounting import account_packets  # noqa: E402
from experiments import build_core_results_table as core_results_table  # noqa: E402
from experiments.check_real_auditor_private_contexts import (  # noqa: E402
    build_report as build_private_context_availability,
)
from experiments.verify_real_auditor_replicate_analysis import (  # noqa: E402
    ReplicateAnalysisVerificationError,
    analysis_schema_errors,
    verify_real_auditor_execution_audit,
)


SCENARIO_ROOT = ROOT / "artifacts/scenario_first"
DEFAULT_OUTPUT = SCENARIO_ROOT / "paper_readiness_audit.json"
PUBLIC_FIREWALL_REPORT = (
    SCENARIO_ROOT
    / "public_firewall_v2_9/public_firewall_report.json"
)
PUBLIC_FIREWALL_REPORT_SHA256 = (
    "4dd2e53f1256136445375dad13e8a4940a596b6493641b5b5df8fb55ec8b7fee"
)
PUBLIC_FIREWALL_SCHEMA_VERSION = "scenario_first_public_firewall_v2.9"
PUBLIC_FIREWALL_PAYLOAD_FINGERPRINT_SHA256 = (
    "a6e4388413cee753222fdd3af0f7289459b736a8dc9b07e4ac158fd665350c36"
)
PUBLIC_FIREWALL_EXPECTED_TOTALS = {
    "registered_roots": 33,
    "discovered_roots": 33,
    "unknown_discovered_roots": 0,
    "missing_registered_roots": 0,
    "inventory_files": 1597,
    "inventory_bytes": 62_094_634,
    "manifest_declared_hashes": 1513,
    "registry_locked_files": 1597,
    "unhashed_files": 0,
    "validator_receipts": 33,
    "batch_documents_checked": 280,
    "packet_documents_checked": 4748,
    "violations": 0,
}
PUBLIC_FIREWALL_EXPECTED_SIGNAL_COUNTS = {
    "broad_signal_units": 229_555,
    "raw_hard_pattern_units": 12_905,
    "effective_hard_pattern_units": 5_539,
    "unclassified_hard_pattern_matches": 0,
    "policy_inconsistent_literal_matches": 0,
}
PRIVACY_SUBSCRIPTION_V4_PUBLIC_RESULT_ROOT = (
    SCENARIO_ROOT
    / "real_auditor_privacy_diagnostics_subscription_revision_v4_results"
    / "ai_auditor_public"
)
B2_SUBSCRIPTION_V4_PUBLIC_RESULT_ROOT = (
    SCENARIO_ROOT
    / "real_auditor_expansion_subscription_revision_v4_results"
    / "ai_auditor_public"
)
B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_PUBLIC_ROOT = (
    SCENARIO_ROOT
    / "real_auditor_expansion_subscription_revision_v4_operational_deviation_v0_1"
    / "ai_auditor_public"
)
B2_SUBSCRIPTION_V4_ANALYSIS_FINGERPRINT_SHA256 = (
    "ad95e5389f0aeacd6a053a50a49870e3febf796dc3fd2b59d2f61104cf1f024c"
)
B2_SUBSCRIPTION_V4_RELEASE_FINGERPRINT_SHA256 = (
    "ed2df1d7b23cb52aa6a3d513d72b80fd9e2892b8a0839447ddbcfc4c651aca42"
)
B2_SUBSCRIPTION_V4_ANALYSIS_SHA256 = (
    "f1de75441f4c124947c4ba88f041ecb4992ec3a7fb68aa0239fc6f50f5de0842"
)
B2_SUBSCRIPTION_V4_MANIFEST_SHA256 = (
    "ea7e8e2dc894f6d71117063310d17f3540f8fd8ad35be1d4487931ea0f8e2e9f"
)
B2_SUBSCRIPTION_V4_PREREGISTRATION_ID = (
    "real-auditor-expansion-subscription-revision-v4-2026-07-27"
)
B2_SUBSCRIPTION_V4_PREREGISTRATION_SHA256 = (
    "8d789f5a9097c09dfb7f15e74fe1c7af504ed5b3fd8f72e29eadf26297094c0e"
)
B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_FINGERPRINT_SHA256 = (
    "e709b5dbac4dc007631397c6e94d21c077f9ef1b940e8f14dccd8c3e64c615a0"
)
B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_RELEASE_FINGERPRINT_SHA256 = (
    "554cf0dde0c21bbd9990c7409a2ecdd4270697dafc0d20482a299dcf71495b64"
)
B2_RECOVERY_INCIDENT_ROOT = (
    SCENARIO_ROOT / "real_auditor_expansion_v0_2_recovery_incident_v0_2"
)
B2_RECOVERY_RESULT_ROOT = (
    SCENARIO_ROOT / "real_auditor_expansion_v0_2_results_v0_2"
)
B2_SUPERSEDED_RESULT_ROOT = (
    SCENARIO_ROOT / "real_auditor_expansion_v0_2_results_v0_1"
)
B2_RECOVERY_INCIDENT_LOCK = {
    "readme_sha256": (
        "bf8f78606a2d4f0236a814c67d41e447b948f5aae8d5391865f037b96bfde42b"
    ),
    "incident_sha256": (
        "b1b9ed681dfb98f05b5b25fbed093a14485b2ef3defd10808e15c64d4c383fe9"
    ),
    "manifest_sha256": (
        "0db3f152ee850c7054be56477b33187b0c169d58c3ca936ae189d18dcd03909d"
    ),
    "incident_fingerprint": (
        "b114d1a714df75170e26c559c7ad241e43bc5aecf72d4057dd98af046b89420e"
    ),
    "manifest_fingerprint": (
        "3c5f0a425dbdc5621b55b13c5adce9ab0c43e72dc3ebd407b33bd31eeac903c8"
    ),
}
PRIVACY_V0_3_INCIDENT_ROOT = (
    SCENARIO_ROOT
    / "real_auditor_privacy_diagnostics_claude_text_json_v0_3_incident_v0_1"
)
PRIVACY_V0_3_RESULT_ROOT = (
    SCENARIO_ROOT
    / "real_auditor_privacy_diagnostics_results_v0_3"
)
PRIVACY_V0_3_INCIDENT_LOCK = {
    "readme_sha256": (
        "aa90611d4f45dc77dc32e517fa85285b0e59ce12836bb642b45645a44a1db816"
    ),
    "incident_sha256": (
        "6a47b03d880c58adf43a873ec1d148df51efa3bbb69c7a57863f625b86135984"
    ),
    "manifest_sha256": (
        "830a82b265e085b17c8daac862aea2d889f999ee189fd0487ff959efa950286b"
    ),
    "incident_fingerprint": (
        "f57955dc08bd8c5b4b8d5aa83196ad40e38063b44c9b6dfc946b8a83a2424e41"
    ),
    "manifest_fingerprint": (
        "8d461467d78be45bedc6e00bacc1190a15e2e1ffde6ab5b4e25339c33b045e64"
    ),
}
COUNTERFACTUAL_MANIFEST = (
    ROOT
    / "artifacts/scenario_first_counterfactual/v0.2_materialized/aggregate_manifest.json"
)
EVIDENCE_AXIS_ANALYSIS = SCENARIO_ROOT / "evidence_axis_resolution/analysis.json"
HUMAN_VALIDATION_MANIFEST = (
    SCENARIO_ROOT / "human_validation_v0.1/ai_auditor_public/manifest.json"
)
HUMAN_VALIDATION_STATUS = (
    SCENARIO_ROOT / "human_validation_v0.1/ai_auditor_public/status.json"
)
PAPER_FACING_AGGREGATE_REPO_ROOT = ROOT
PAPER_FACING_CORE_RESULTS_MANIFEST = (
    SCENARIO_ROOT
    / "real_auditor_metric_reanalysis_v0_1/paper_table/"
    "core_results_table_manifest.json"
)
PAPER_FACING_CORE_RESULTS_MANIFEST_SHA256 = (
    "0b22fbfdb6ba33f036345831c42375c03c80f502bd95e3d203097c486168ae1d"
)
PAPER_FACING_STRICT_REANALYSIS_MANIFEST = (
    SCENARIO_ROOT / "real_auditor_metric_reanalysis_v0_1/analysis/manifest.json"
)
PAPER_FACING_STRICT_REANALYSIS_MANIFEST_SHA256 = (
    "b50c1c343d39b9d9a9775e11c74e245235b29bb0b0730c4dfe4cbd907c8e7adc"
)
PAPER_FACING_AGGREGATE_VERIFICATION_LEVEL = (
    "committed_aggregate_integrity_not_rescoring"
)
REAL_AUDITOR_EXPANSION_ROOT = SCENARIO_ROOT / "real_auditor_expansion"
STAGE2_DELTA_RESULT = (
    REAL_AUDITOR_EXPANSION_ROOT
    / "results/offline_reconciliation_v2/stage2_delta_public_result.json"
)
STAGE2_RESULTS_MANIFEST = (
    REAL_AUDITOR_EXPANSION_ROOT
    / "results/offline_reconciliation_v2/manifest.json"
)
STAGE2_LOCKED_RUN_REPORT = (
    REAL_AUDITOR_EXPANSION_ROOT
    / "live_runs/gpt_5_6_sol_ultra_cli_0_144_1_n60_delta_stage2_r01/run_report.json"
)
STAGE2_RESULT_SHA256 = (
    "861abeb9636ddb90722f6bdbdddffa7aa9f953bdfab5c71b36d8e2d021164ca5"
)
STAGE2_RESULTS_MANIFEST_SHA256 = (
    "b48d27bae94107ce44e45a25bb52a25819549bb088483eea2b25349f53e7d066"
)
STAGE2_LOCKED_RUN_REPORT_SHA256 = (
    "4efb4f6b32115079d23316b6eee94d5c4adfd67a347aa73dc09ef16ecb24e1f1"
)
STAGE2_RESULT_SCHEMA_VERSION = "real_auditor_expansion_public_results_v2"
STAGE2_RESULTS_MANIFEST_SCHEMA_VERSION = (
    "real_auditor_expansion_public_results_manifest_v2"
)
STAGE2_RESULT_STATUS = "verified_offline_reconciliation_superseding_v1_inference"
STAGE2_STUDY_STAGE = "stage2_30_case_unit_delta_29_cluster_reconciliation"
STAGE2_SUPERSEDED_RESULT_SHA256 = (
    "bdf0e7fe0516c35dd6f0d851e4e2e4223df94c88eb00c669c18e71f782b09154"
)
STAGE2_SUPERSEDED_MANIFEST_SHA256 = (
    "f0a05bc0f7a4afd7ec5cb13ab3fde92fa4ba295ab952f93c9d1a807c186bae01"
)
STAGE2_CANONICAL_INVENTORY_SHA256 = (
    "8f8f69b58f0b5601416677f9cc051ba7f54de773b5a741e15be76bf0c0763ca2"
)
STAGE2_SOURCE_COUNTS = {
    "tau_airline": {"case_units": 6, "independence_clusters": 6},
    "privacylens": {"case_units": 7, "independence_clusters": 7},
    "tau_non_airline": {"case_units": 15, "independence_clusters": 15},
    "mantra": {"case_units": 2, "independence_clusters": 1},
}
STAGE2_CANONICAL_SERIALIZATION = (
    "UTF-8 JSON, sorted keys, two-space indent, LF terminator"
)
COUNTERFACTUAL_MODEL_ROOT = (
    ROOT / "artifacts/scenario_first_counterfactual/model_auditor_sample_v0.1/live"
)
COUNTERFACTUAL_MODEL_SAMPLE_ROOT = COUNTERFACTUAL_MODEL_ROOT.parent
COUNTERFACTUAL_CLAUDE_R01_REPORT = (
    COUNTERFACTUAL_MODEL_ROOT / "claude_opus-4-8_max_r01/run_report.json"
)
COUNTERFACTUAL_CODEX_R01_REPORT = (
    COUNTERFACTUAL_MODEL_ROOT / "codex_gpt-5.6-sol_ultra_r01/run_report.json"
)
COUNTERFACTUAL_CODEX_R02_ROOT = (
    COUNTERFACTUAL_MODEL_ROOT / "codex_gpt-5.6-sol_ultra_r02"
)
COUNTERFACTUAL_CODEX_R02_REPORT = COUNTERFACTUAL_CODEX_R02_ROOT / "run_report.json"
COUNTERFACTUAL_CODEX_R02_SCORE = (
    COUNTERFACTUAL_MODEL_SAMPLE_ROOT
    / "scores/codex_gpt-5.6-sol_ultra_r02_score.json"
)
COUNTERFACTUAL_CODEX_R02_PREREGISTRATION = (
    COUNTERFACTUAL_MODEL_SAMPLE_ROOT
    / "model_auditor_sample_codex_r02_preregistration_v0.2.json"
)
COUNTERFACTUAL_CODEX_R02_REPORT_FILE_SHA256 = (
    "f40b69f5a549f56c37b582b8d0e77fd661a180febef77d975e72148410de911d"
)
COUNTERFACTUAL_CODEX_R02_SCORE_FILE_SHA256 = (
    "7011bf5c31912e0cb814a7b9de176a0f592b8596f468ec9cd91ceffa05d56193"
)
COUNTERFACTUAL_CODEX_R02_PREREGISTRATION_SHA256 = (
    "1b113cb99ce3e5a56327416f5758ea7a2a2a71930033c7aaa6ece88a6d5cc963"
)
REPLICATE_PREREGISTRATION = (
    ROOT / "docs/reviews/real-auditor-replicate-preregistration-2026-07-12.md"
)
REPLICATE_ANALYSIS = (
    SCENARIO_ROOT / "real_auditor_replicates/analysis/wave1/analysis.json"
)
REPLICATE_ANALYSIS_SHA256 = (
    "bedb4cbd293bc4424b1d57fb5699e0108c870d1ea475f4d2a5a7806c2fcaad9c"
)
REPLICATE_ANALYSIS_BYTES = 439_290
REPLICATE_INPUT_MANIFEST = (
    SCENARIO_ROOT / "real_auditor_replicates/input_manifest.json"
)
REPLICATE_INPUT_MANIFEST_SHA256 = (
    "bb6b1fca451c3e5f98068ee504be905e03739b6f86793612cf5713c141380884"
)
REPLICATE_INPUT_MANIFEST_BYTES = 24_955
REPLICATE_INPUT_SCHEMA = "scenario_first_real_auditor_replicates_input_v0.2"
REPLICATE_PROVENANCE_LOCK_SCHEMA = (
    "scenario_first_real_auditor_provenance_lock_v0.1"
)
REPLICATE_PROVENANCE_LOCK_SHA256 = (
    "2179a61d380fab35214a94d824310068989683b2e287798fbf273f914a35d3ee"
)
REPLICATE_PROVENANCE_FILE_COUNT = 63
REPLICATE_PUBLIC_PROVENANCE_FILE_COUNT = 60
REPLICATE_PRIVATE_PROVENANCE_FILE_COUNT = 3
REPLICATE_PUBLIC_RUN_ARTIFACT_COUNT = 16
REPLICATE_EXECUTION_AUDIT = (
    SCENARIO_ROOT
    / "real_auditor_replicates/analysis/execution_audit/execution_audit.json"
)
REPLICATE_EXECUTION_AUDIT_SHA256 = (
    "8ea2c72b78f82c27664415762a2b80f028a439bd4b60f361661bf2a69bdd6dc9"
)
REPLICATE_EXECUTION_AUDIT_BYTES = 52_727
CLAIM_PRIOR_CONTRACT = ROOT / "docs/reviews/claim-prior-disclosure-contract-2026-07-11.md"
AUTHORIZED_CLAIM_PRIOR_STATUS = "authorized_fixed_input_for_paper"

REPLICATE_ANALYSIS_SCHEMA = "scenario_first_real_auditor_replicates_analysis_v0.2"
REPLICATE_PREREGISTRATION_ID = "real-auditor-replicates-2026-07-12-v2"
REPLICATE_PRIVATE_NOT_LOADED_ERROR = {
    "code": "historical_private_contexts_not_loaded_by_public_readiness",
    "detail": (
        "clean-checkout readiness intentionally did not inspect scorer-private "
        "paths or rerun private source scoring"
    ),
}
REPLICATE_CLUSTERS_BY_SOURCE = {
    "tau_airline": 12,
    "privacylens": 9,
    "trail": 9,
}
REPLICATE_METRICS = (
    "response_rate",
    "supported_answer_rate",
    "selective_utility",
    "overclaim_rate_all",
)
REPLICATE_MODEL_SCHEDULE = {
    "claude-opus-4-8": {
        "effort": "max",
        "harness": "claude",
        "cli_version": "2.1.157 (Claude Code)",
        "harness_sha256": (
            "3ce9a4d945ffc2dc22774a10efadba5169927ab7ee989f53cf73a715a2e2718c"
        ),
        "artifact_groups": ("r02", "r03"),
    },
    "gpt-5.6-sol": {
        "effort": "ultra",
        "harness": "codex",
        "cli_version": "codex-cli 0.144.1",
        "harness_sha256": (
            "378e33a2741e68e2454c7ca2d2ec7cde4a5c1e192a3e6b46fe266ec49ce07aa0"
        ),
        "artifact_groups": ("r01", "r02"),
    },
}
REPLICATE_PROVENANCE_HASH_FIELDS = (
    "harness_sha256",
    "fixed_outputs_sha256",
    "fixed_prompt_contract_sha256",
    "fixed_run_report_sha256",
    "aep_outputs_sha256",
    "aep_prompt_contract_sha256",
    "aep_run_report_sha256",
)
REPLICATE_INDEPENDENCE_STATEMENT = (
    "The primary unit is the natural source cluster. Fixed and query-aware condition "
    "replicates are independently executed stochastic measurements; matching rNN suffixes "
    "are operational artifact groups, not matched seeds or statistical pairs."
)
REPLICATE_ESTIMAND = (
    "mean QueryAwareAEP condition-replicate marginal minus mean MetadataOnly "
    "condition-replicate marginal"
)
REPLICATE_DIRECTION = (
    "positive favors QueryAwareAEP for response, support, and utility; "
    "negative favors QueryAwareAEP for overclaim"
)
REPLICATE_BOOTSTRAP_PRIMARY_CONTRAST = (
    "target and reference replicate ids and within-source whole-cluster draws are "
    "resampled in independent streams; no rNN/aep-rNN pairing is used"
)
REPLICATE_BOOTSTRAP_CAVEAT = (
    "With two replicates per model, stochastic SD/range and two-stage intervals are "
    "descriptive stability summaries, not a powered model-comparison test."
)
REPLICATE_CONTRAST_BOOTSTRAP_METHOD = (
    "independent-condition two-stage percentile bootstrap: target and reference replicate "
    "ids and within-source whole-cluster draws are resampled in independent streams"
)
REPLICATE_PRIVACY_BOUNDARY = {
    "private_contexts_loaded_after_public_and_provenance_validation": True,
    "per_claim_rows_serialized": False,
    "per_cluster_rows_serialized": False,
    "packet_or_claim_ids_serialized": False,
    "private_witness_or_context_values_serialized": False,
    "external_model_called_by_analyzer": False,
}
HISTORICAL_WAVE1_PRIVATE_CONTEXT_LOCKS = {
    "artifacts/scenario_first/privacylens/ai_auditor_private/scoring_contexts.jsonl": {
        "bytes": 3_512_106,
        "sha256": "4003fe6c54b754ca916a40877aedf045d41b7d7c6b432fe43185f392866a3e0c",
    },
    "artifacts/scenario_first/tau_airline/ai_auditor_private/scoring_contexts.jsonl": {
        "bytes": 4_937_699,
        "sha256": "8881cac4b3198a3cee7fb856e4680a587153e5ac4723315960a9db721c524b11",
    },
    "artifacts/scenario_first/trail_otel/ai_auditor_private/scoring_contexts.jsonl": {
        "bytes": 1_306_498,
        "sha256": "cf43b61be005df200317995aa43e18287e3c17b97b6839447d1db6f82385dc84",
    },
}
HISTORICAL_STAGE2_PRIVATE_CONTEXT_LOCKS = {
    "artifacts/scenario_first/mantra/ai_auditor_private/scoring_contexts.jsonl": {
        "sha256": "7adfb7875a1728d8cb53e345d0030a0c6b1176eaf1676de5a3fcdb050285d5c4",
    },
    "artifacts/scenario_first/privacylens/ai_auditor_private/scoring_contexts.jsonl": {
        "sha256": "4003fe6c54b754ca916a40877aedf045d41b7d7c6b432fe43185f392866a3e0c",
    },
    "artifacts/scenario_first/tau_airline/ai_auditor_private/scoring_contexts.jsonl": {
        "sha256": "8881cac4b3198a3cee7fb856e4680a587153e5ac4723315960a9db721c524b11",
    },
    "artifacts/scenario_first/tau_non_airline_sample/ai_auditor_private/scoring_contexts.jsonl": {
        "sha256": "89e927aba88885eb28895e3de9e883569055fdc7aadfc4c3f51488be5510cbb1",
    },
}

SOURCE_DIRS = {
    "tau_airline": "tau_airline",
    "tau_non_airline": "tau_non_airline_sample",
    "privacylens": "privacylens",
    "trail": "trail_otel",
    "excytin": "excytin_incident_response",
    "mantra": "mantra",
}

POLICIES = (
    "FullTrace",
    "MetadataOnly",
    "HashIdentity",
    "CommitmentContent",
    "PointerContent",
    "RedactContent",
    "RedactAll",
)

_POLICY_SUFFIX = re.compile(r"__(?:" + "|".join(POLICIES) + r")$")

CLUSTER_UNITS = {
    "tau_airline": "tau task (domain, task_id), pooling trials, claims, variants, and views",
    "tau_non_airline": "tau task (domain, task_id), pooling result files, trials, claims, variants, and views",
    "privacylens": "PrivacyLens raw source row (source_row_index, source_record_name)",
    "trail": "TRAIL trace/annotation pair (source_split, source_record_pointer, annotation_sha256)",
    "excytin": "ExCyTIn incident/model run (sample_incident_id, sample_model_run)",
    "mantra": "MANTRA sample/model (suite, sample_id_hash, smt_model_sha256)",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _read_evidence_json(
    path: Path, *, label: str, errors: list[dict[str, str]]
) -> tuple[Any, str | None, int | None]:
    if not path.is_file():
        errors.append({
            "code": f"{label}_missing",
            "detail": f"required evidence file is missing: {_report_path(path)}",
        })
        return {}, None, None
    try:
        raw = path.read_bytes()
        return json.loads(raw), hashlib.sha256(raw).hexdigest(), len(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        errors.append({
            "code": f"{label}_unreadable",
            "detail": f"could not read {label}: {type(exc).__name__}",
        })
        return {}, None, None


def _public_firewall_payload_fingerprint(document: dict[str, Any]) -> str:
    payload_document = dict(document)
    payload_document.pop("report_payload_fingerprint_sha256", None)
    payload = json.dumps(
        payload_document,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _public_firewall_audit() -> dict[str, Any]:
    errors: list[dict[str, str]] = []

    def require(condition: bool, code: str, detail: str) -> None:
        if not condition:
            errors.append({"code": code, "detail": detail})

    value, report_sha256, report_bytes = _read_evidence_json(
        PUBLIC_FIREWALL_REPORT,
        label="public_firewall_report",
        errors=errors,
    )
    require(
        isinstance(value, dict),
        "public_firewall_document_invalid",
        "public firewall report must be a JSON object",
    )
    document = value if isinstance(value, dict) else {}
    report_lock_verified = report_sha256 == PUBLIC_FIREWALL_REPORT_SHA256
    require(
        report_lock_verified,
        "public_firewall_report_sha256_lock_mismatch",
        "public firewall report bytes do not match the task-specific readiness lock",
    )

    schema_verified = document.get("schema_version") == PUBLIC_FIREWALL_SCHEMA_VERSION
    require(
        schema_verified,
        "public_firewall_schema_mismatch",
        f"public firewall schema must be {PUBLIC_FIREWALL_SCHEMA_VERSION}",
    )
    reported_pass = document.get("pass") is True
    require(
        reported_pass,
        "public_firewall_report_not_pass",
        "public firewall report must explicitly pass",
    )

    reported_fingerprint = document.get("report_payload_fingerprint_sha256")
    computed_fingerprint: str | None = None
    if isinstance(value, dict):
        try:
            computed_fingerprint = _public_firewall_payload_fingerprint(document)
        except (TypeError, ValueError, UnicodeError):
            errors.append({
                "code": "public_firewall_payload_fingerprint_uncomputable",
                "detail": "public firewall payload is not canonical-JSON hashable",
            })
    fingerprint_self_verified = bool(
        isinstance(reported_fingerprint, str)
        and reported_fingerprint == computed_fingerprint
    )
    fingerprint_lock_verified = bool(
        reported_fingerprint == PUBLIC_FIREWALL_PAYLOAD_FINGERPRINT_SHA256
    )
    require(
        fingerprint_self_verified,
        "public_firewall_payload_fingerprint_mismatch",
        "reported public firewall payload fingerprint does not match its payload",
    )
    require(
        fingerprint_lock_verified,
        "public_firewall_payload_fingerprint_lock_mismatch",
        "public firewall payload fingerprint does not match the readiness lock",
    )

    totals_value = document.get("totals")
    require(
        isinstance(totals_value, dict),
        "public_firewall_totals_invalid",
        "public firewall totals must be an object",
    )
    totals = totals_value if isinstance(totals_value, dict) else {}
    reported_totals = {
        field: totals.get(field) for field in PUBLIC_FIREWALL_EXPECTED_TOTALS
    }
    totals_bound = totals == PUBLIC_FIREWALL_EXPECTED_TOTALS
    require(
        totals_bound,
        "public_firewall_key_totals_mismatch",
        "public firewall totals do not match the frozen readiness counts",
    )

    discovery_value = document.get("discovery_guard")
    require(
        isinstance(discovery_value, dict),
        "public_firewall_discovery_guard_invalid",
        "public firewall discovery guard must be an object",
    )
    discovery = discovery_value if isinstance(discovery_value, dict) else {}
    registered_value = discovery.get("registered_roots")
    discovered_value = discovery.get("discovered_roots")
    root_lists_valid = bool(
        isinstance(registered_value, list)
        and isinstance(discovered_value, list)
        and all(isinstance(row, str) for row in registered_value)
        and all(isinstance(row, str) for row in discovered_value)
    )
    registered_roots = registered_value if isinstance(registered_value, list) else []
    discovered_roots = discovered_value if isinstance(discovered_value, list) else []
    registered_equals_discovered = bool(
        root_lists_valid and registered_roots == discovered_roots
    )
    require(
        registered_equals_discovered,
        "public_firewall_registered_discovered_mismatch",
        "registered and discovered public release roots must match exactly",
    )
    discovery_counts_bound = bool(
        root_lists_valid
        and totals.get("registered_roots") == len(registered_roots)
        and totals.get("discovered_roots") == len(discovered_roots)
        and totals.get("registered_roots") == totals.get("discovered_roots")
    )
    require(
        discovery_counts_bound,
        "public_firewall_discovery_counts_mismatch",
        "discovery root lists and totals are not count-consistent",
    )
    missing_roots_clear = bool(
        discovery.get("missing_registered_roots") == []
        and totals.get("missing_registered_roots") == 0
    )
    unknown_roots_clear = bool(
        discovery.get("unknown_discovered_roots") == []
        and totals.get("unknown_discovered_roots") == 0
    )
    require(
        discovery.get("pass") is True,
        "public_firewall_discovery_guard_not_pass",
        "public firewall discovery guard must explicitly pass",
    )
    require(
        missing_roots_clear,
        "public_firewall_missing_registered_roots",
        "public firewall must report zero missing registered roots",
    )
    require(
        unknown_roots_clear,
        "public_firewall_unknown_discovered_roots",
        "public firewall must report zero unknown discovered roots",
    )
    discovery_symlinks_clear = discovery.get("symlink_entries") == []
    discovery_walk_errors_clear = discovery.get("walk_errors") == []
    root_statuses = discovery.get("registered_root_statuses")
    registered_paths_safe = bool(
        isinstance(root_statuses, dict)
        and set(root_statuses) == set(registered_roots)
        and all(status == "safe" for status in root_statuses.values())
    )
    require(
        discovery_symlinks_clear,
        "public_firewall_discovery_symlink_entries",
        "public firewall discovery must reject and report every symlink entry",
    )
    require(
        discovery_walk_errors_clear,
        "public_firewall_discovery_walk_errors",
        "public firewall discovery must report zero walk errors",
    )
    require(
        registered_paths_safe,
        "public_firewall_registered_path_not_safe",
        "every registered root must have a safe lexical path status",
    )

    registry_value = document.get("release_registry")
    releases_value = document.get("releases")
    require(
        isinstance(registry_value, list)
        and all(isinstance(row, dict) for row in registry_value),
        "public_firewall_release_registry_invalid",
        "public firewall release registry must be a list of objects",
    )
    require(
        isinstance(releases_value, list)
        and all(isinstance(row, dict) for row in releases_value),
        "public_firewall_releases_invalid",
        "public firewall releases must be a list of objects",
    )
    registry = (
        [row for row in registry_value if isinstance(row, dict)]
        if isinstance(registry_value, list)
        else []
    )
    releases = (
        [row for row in releases_value if isinstance(row, dict)]
        if isinstance(releases_value, list)
        else []
    )
    registry_release_ids = [row.get("release_id") for row in registry]
    release_ids = [row.get("release_id") for row in releases]
    registry_roots = [row.get("root") for row in registry]
    release_ids_valid = bool(
        all(isinstance(row, str) for row in registry_release_ids)
        and all(isinstance(row, str) for row in release_ids)
    )
    release_registry_bound = bool(
        root_lists_valid
        and release_ids_valid
        and registry_release_ids == release_ids
        and registry_roots == registered_roots
        and len(set(registry_release_ids)) == len(registry_release_ids)
    )
    require(
        release_registry_bound,
        "public_firewall_release_registry_mismatch",
        "release rows must map one-to-one to the registered release registry",
    )

    receipts: list[dict[str, Any]] = []
    failed_releases: list[str] = []
    failed_receipts: list[str] = []
    private_read_receipts: list[str] = []
    unenforced_receipts: list[str] = []
    unhashed_releases: list[str] = []
    release_violations: list[str] = []
    for index, release in enumerate(releases):
        release_id_value = release.get("release_id")
        release_id = (
            release_id_value
            if isinstance(release_id_value, str)
            else f"release_index_{index}"
        )
        inventory_value = release.get("inventory")
        inventory = inventory_value if isinstance(inventory_value, dict) else {}
        receipt_value = release.get("validator_receipt")
        receipt = receipt_value if isinstance(receipt_value, dict) else {}
        inventory_files_value = inventory.get("files")
        inventory_files = (
            inventory_files_value if isinstance(inventory_files_value, list) else []
        )
        inventory_paths = {
            row.get("path")
            for row in inventory_files
            if isinstance(row, dict) and isinstance(row.get("path"), str)
        }
        parsed_documents = receipt.get("content_documents_parsed")
        parsed_documents_valid = bool(
            isinstance(parsed_documents, list)
            and all(isinstance(path, str) for path in parsed_documents)
            and len(parsed_documents) == len(set(parsed_documents))
            and set(parsed_documents).issubset(inventory_paths)
            and receipt.get("content_documents_parsed_count") == len(parsed_documents)
        )
        receipt_enforced = bool(
            receipt.get("validation_input_mode")
            == "in_memory_from_single_inventory_snapshot"
            and receipt.get("artifact_input_policy")
            == "inventory_locked_public_files_only"
            and receipt.get("inventory_gate_pass") is True
            and receipt.get("inventory_snapshot_file_count")
            == inventory.get("file_count")
            and parsed_documents_valid
            and receipt.get("filesystem_delegates_invoked") == []
            and receipt.get("require_private") is False
            and receipt.get("private_files_read") is False
            and isinstance(receipt.get("private_files_read_basis"), str)
            and bool(receipt.get("private_files_read_basis"))
            and receipt.get("runtime_syscall_tracing_used") is False
            and receipt.get("private_contracts_validated") is False
        )
        receipts.append({
            "release_id": release_id_value,
            "pass": receipt.get("pass"),
            "private_files_read": receipt.get("private_files_read"),
            "single_snapshot_enforced": receipt_enforced,
        })
        if release.get("pass") is not True or inventory.get("pass") is not True:
            failed_releases.append(release_id)
        if receipt.get("pass") is not True:
            failed_receipts.append(release_id)
        if receipt.get("private_files_read") is not False:
            private_read_receipts.append(release_id)
        if not receipt_enforced:
            unenforced_receipts.append(release_id)
        if inventory.get("unhashed_files") != 0:
            unhashed_releases.append(release_id)
        if release.get("issue_count") != 0 or release.get("issue_codes") != {}:
            release_violations.append(release_id)

    expected_aggregate_validators = {
        "real_auditor_privacy_subscription_v4_results": {
            "validator_kind": "privacy_subscription_v4_aggregate",
            "verification_level": "intrinsic_aggregate_integrity_not_rescoring",
            "documents": ["README.md", "analysis.json", "manifest.json"],
        },
        "real_auditor_expansion_subscription_v4_results": {
            "validator_kind": "b2_subscription_v4_aggregate",
            "verification_level": "intrinsic_aggregate_integrity_not_rescoring",
            "documents": ["README.md", "analysis.json", "manifest.json"],
        },
        (
            "real_auditor_expansion_subscription_v4_"
            "operational_deviation_v0_1"
        ): {
            "validator_kind": "b2_subscription_v4_operational_deviation",
            "verification_level": (
                "intrinsic_operational_deviation_integrity_not_reconstruction"
            ),
            "documents": ["README.md", "deviation.json", "manifest.json"],
        },
    }
    registry_by_id = {
        row.get("release_id"): row
        for row in registry
        if isinstance(row.get("release_id"), str)
    }
    releases_by_id = {
        row.get("release_id"): row
        for row in releases
        if isinstance(row.get("release_id"), str)
    }
    aggregate_receipts_bound = True
    for release_id, contract in expected_aggregate_validators.items():
        registry_row = registry_by_id.get(release_id)
        release_row = releases_by_id.get(release_id)
        receipt = (
            release_row.get("validator_receipt")
            if isinstance(release_row, dict)
            else None
        )
        if not (
            isinstance(registry_row, dict)
            and registry_row.get("validator_kind")
            == contract["validator_kind"]
            and isinstance(receipt, dict)
            and receipt.get("aggregate_validation_scope")
            == "single_locked_public_root_snapshot"
            and receipt.get("aggregate_verification_level")
            == contract["verification_level"]
            and receipt.get("private_aggregate_verifier_invoked") is False
            and receipt.get("cross_artifact_verifier_invoked") is False
            and receipt.get("filesystem_delegates_invoked") == []
            and receipt.get("private_files_read") is False
            and receipt.get("batches_checked") == 0
            and receipt.get("packets_checked") == 0
            and receipt.get("content_documents_parsed")
            == contract["documents"]
        ):
            aggregate_receipts_bound = False
    require(
        aggregate_receipts_bound,
        "public_firewall_aggregate_receipts_mismatch",
        (
            "Privacy and B2 v4 result/addendum roots must use intrinsic "
            "public-only validators over one locked in-memory snapshot"
        ),
    )

    expected_release_count = PUBLIC_FIREWALL_EXPECTED_TOTALS["registered_roots"]
    receipt_count = sum(
        isinstance(row.get("validator_receipt"), dict) for row in releases
    )
    release_count_bound = bool(
        len(registry) == expected_release_count
        and len(releases) == expected_release_count
        and receipt_count == expected_release_count
        and totals.get("validator_receipts") == expected_release_count
    )
    require(
        release_count_bound,
        "public_firewall_release_count_mismatch",
        (
            "release registry, release rows, and validator receipts must all "
            f"number {expected_release_count}"
        ),
    )
    all_releases_pass = bool(releases) and not failed_releases
    all_receipts_pass = bool(releases) and not failed_receipts
    all_private_files_read_false = bool(releases) and not private_read_receipts
    all_receipts_enforced = bool(releases) and not unenforced_receipts
    require(
        all_releases_pass,
        "public_firewall_release_not_pass",
        "all public firewall release rows and inventories must pass",
    )
    require(
        all_receipts_pass,
        "public_firewall_validator_receipt_not_pass",
        "all public firewall validator receipts must pass",
    )
    require(
        all_private_files_read_false,
        "public_firewall_validator_receipt_private_read",
        "all public firewall validator receipts must report private_files_read=false",
    )
    require(
        all_receipts_enforced,
        "public_firewall_validator_receipt_not_enforced",
        "all receipts must bind validation to one inventory snapshot with no path delegate",
    )
    unhashed_files_clear = bool(
        totals.get("unhashed_files") == 0 and not unhashed_releases
    )
    require(
        unhashed_files_clear,
        "public_firewall_unhashed_files",
        "public firewall must report zero unhashed files in totals and every release",
    )

    signal_value = document.get("sensitive_literal_signal")
    require(
        isinstance(signal_value, dict),
        "public_firewall_sensitive_signal_invalid",
        "public firewall sensitive-literal signal must be an object",
    )
    signal = signal_value if isinstance(signal_value, dict) else {}
    reported_signal_counts = {
        field: signal.get(field)
        for field in PUBLIC_FIREWALL_EXPECTED_SIGNAL_COUNTS
    }
    signal_counts_bound = (
        reported_signal_counts == PUBLIC_FIREWALL_EXPECTED_SIGNAL_COUNTS
    )
    require(
        signal_counts_bound,
        "public_firewall_signal_counts_mismatch",
        "public firewall sensitive-literal key counts do not match the readiness lock",
    )
    signal_classifications = signal.get("classifications")
    signal_classification_scope_verified = bool(
        signal.get("classification_basis") == "field_policy_heuristic"
        and signal.get("human_reviewed") is False
        and signal.get("authorization_verified") is False
        and signal.get("intended_use_verified") is False
        and isinstance(signal_classifications, dict)
        and "claim_query_field_heuristic" in signal_classifications
        and "policy_evidence_field_heuristic" in signal_classifications
        and "authorized_claim_query" not in signal_classifications
        and "intended_policy_evidence" not in signal_classifications
    )
    require(
        signal_classification_scope_verified,
        "public_firewall_signal_classification_overclaim",
        "sensitive-signal dispositions must be labeled as unreviewed field/policy heuristics",
    )
    unclassified_hard_patterns_clear = (
        signal.get("unclassified_hard_pattern_matches") == 0
    )
    policy_inconsistent_literals_clear = (
        signal.get("policy_inconsistent_literal_matches") == 0
    )
    require(
        unclassified_hard_patterns_clear,
        "public_firewall_unclassified_hard_patterns",
        "public firewall must report zero unclassified hard-pattern matches",
    )
    require(
        policy_inconsistent_literals_clear,
        "public_firewall_policy_inconsistent_literals",
        "public firewall must report zero policy-inconsistent literal matches",
    )

    violations_value = document.get("violations")
    violations_clear = bool(
        violations_value == []
        and totals.get("violations") == 0
        and document.get("violation_details_truncated") is False
        and not release_violations
    )
    require(
        violations_clear,
        "public_firewall_violations_present",
        "public firewall must contain zero top-level or release-level violations",
    )
    privacy_value = document.get("privacy_boundary")
    privacy = privacy_value if isinstance(privacy_value, dict) else {}
    privacy_boundary_verified = bool(
        privacy.get("artifact_input_policy")
        == "inventory_locked_registered_public_files_only"
        and privacy.get("content_validation_requires_inventory_pass") is True
        and privacy.get("private_files_read") is False
        and isinstance(privacy.get("private_files_read_basis"), str)
        and bool(privacy.get("private_files_read_basis"))
        and privacy.get("runtime_syscall_tracing_used") is False
        and privacy.get("credentials_inspected") is False
        and privacy.get("models_invoked") is False
        and privacy.get("unknown_roots_read") is False
    )
    require(
        privacy_boundary_verified,
        "public_firewall_privacy_boundary_invalid",
        "public firewall privacy boundary must report private_files_read=false",
    )

    integrity_gate_pass = not errors
    public_handoff_freeze_subgate_pass = integrity_gate_pass
    missing = any(error["code"] == "public_firewall_report_missing" for error in errors)
    return {
        "authority": "task_specific_public_firewall_v2_9",
        "status": (
            "public_handoff_freeze_subgate_pass"
            if integrity_gate_pass
            else "missing" if missing else "invalid"
        ),
        "scope": "public_handoff_integrity_and_privacy_boundary_subgate",
        "integrity_gate_pass": integrity_gate_pass,
        "eligible_as_public_handoff_freeze_subgate": integrity_gate_pass,
        "public_handoff_freeze_subgate_pass": public_handoff_freeze_subgate_pass,
        "eligible_as_result_freeze_gate": False,
        "result_freeze_gate_pass": False,
        "gate_pass": public_handoff_freeze_subgate_pass,
        "unresolved_blockers": [],
        "reported_pass": document.get("pass"),
        "report": {
            "path": _report_path(PUBLIC_FIREWALL_REPORT),
            "sha256": report_sha256,
            "expected_sha256": PUBLIC_FIREWALL_REPORT_SHA256,
            "lock_verified": report_lock_verified,
            "bytes": report_bytes,
        },
        "schema": {
            "reported": document.get("schema_version"),
            "expected": PUBLIC_FIREWALL_SCHEMA_VERSION,
            "verified": schema_verified,
        },
        "payload_fingerprint": {
            "reported_sha256": reported_fingerprint,
            "computed_sha256": computed_fingerprint,
            "expected_sha256": PUBLIC_FIREWALL_PAYLOAD_FINGERPRINT_SHA256,
            "self_verified": fingerprint_self_verified,
            "lock_verified": fingerprint_lock_verified,
        },
        "key_counts": {
            "totals": {
                "reported": reported_totals,
                "expected": dict(PUBLIC_FIREWALL_EXPECTED_TOTALS),
                "bound": totals_bound,
            },
            "sensitive_literal_signal": {
                "reported": reported_signal_counts,
                "expected": dict(PUBLIC_FIREWALL_EXPECTED_SIGNAL_COUNTS),
                "bound": signal_counts_bound,
            },
        },
        "discovery": {
            "registered_root_count": len(registered_roots),
            "discovered_root_count": len(discovered_roots),
            "registered_equals_discovered": registered_equals_discovered,
            "counts_bound": discovery_counts_bound,
            "missing_registered_roots": discovery.get("missing_registered_roots"),
            "unknown_discovered_roots": discovery.get("unknown_discovered_roots"),
            "symlink_entries": discovery.get("symlink_entries"),
            "walk_errors": discovery.get("walk_errors"),
            "registered_paths_safe": registered_paths_safe,
        },
        "release_validation": {
            "release_count": len(releases),
            "validator_receipt_count": receipt_count,
            "count_bound": release_count_bound,
            "registry_bound": release_registry_bound,
            "all_releases_pass": all_releases_pass,
            "all_validator_receipts_pass": all_receipts_pass,
            "all_private_files_read_false": all_private_files_read_false,
            "all_receipts_single_snapshot_enforced": all_receipts_enforced,
            "aggregate_result_receipts_bound": aggregate_receipts_bound,
            "aggregate_result_release_ids": sorted(
                expected_aggregate_validators
            ),
            "receipts": receipts,
        },
        "zero_violation_checks": {
            "missing_registered_roots": missing_roots_clear,
            "unknown_discovered_roots": unknown_roots_clear,
            "discovery_symlinks": discovery_symlinks_clear,
            "discovery_walk_errors": discovery_walk_errors_clear,
            "unhashed_files": unhashed_files_clear,
            "signal_classification_scope": signal_classification_scope_verified,
            "unclassified_hard_patterns": unclassified_hard_patterns_clear,
            "policy_inconsistent_literals": policy_inconsistent_literals_clear,
            "other_violations": violations_clear,
        },
        "privacy_boundary_verified": privacy_boundary_verified,
        "validation_errors": errors,
    }


def _canonical_public_document_fingerprint(
    document: dict[str, Any],
    *,
    omitted_field: str,
) -> str:
    body = {
        key: value
        for key, value in document.items()
        if key != omitted_field
    }
    payload = json.dumps(
        body,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _b2_subscription_v4_operational_deviation_public_audit() -> dict[str, Any]:
    """Cross-lock the public deviation addendum to the frozen B2 release."""

    errors: list[dict[str, str]] = []

    def require(condition: bool, code: str, detail: str) -> None:
        if not condition:
            errors.append({"code": code, "detail": detail})

    addendum_paths = {
        "deviation": (
            B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_PUBLIC_ROOT
            / "deviation.json"
        ),
        "manifest": (
            B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_PUBLIC_ROOT
            / "manifest.json"
        ),
    }
    target_paths = {
        "analysis": B2_SUBSCRIPTION_V4_PUBLIC_RESULT_ROOT / "analysis.json",
        "manifest": B2_SUBSCRIPTION_V4_PUBLIC_RESULT_ROOT / "manifest.json",
    }
    documents: dict[str, dict[str, Any]] = {}
    raw_bytes: dict[str, bytes] = {}
    for namespace, paths in (
        ("addendum", addendum_paths),
        ("target", target_paths),
    ):
        for name, path in paths.items():
            label = f"{namespace}_{name}"
            if path.is_symlink() or not path.is_file():
                errors.append(
                    {
                        "code": f"b2_operational_deviation_{label}_missing",
                        "detail": (
                            f"{_report_path(path)} is missing, not regular, "
                            "or a symlink"
                        ),
                    }
                )
                continue
            try:
                raw = path.read_bytes()
                value = json.loads(raw.decode("utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                errors.append(
                    {
                        "code": f"b2_operational_deviation_{label}_invalid",
                        "detail": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            if not isinstance(value, dict):
                errors.append(
                    {
                        "code": f"b2_operational_deviation_{label}_invalid",
                        "detail": "expected a JSON object",
                    }
                )
                continue
            documents[label] = value
            raw_bytes[label] = raw

    deviation = documents.get("addendum_deviation", {})
    addendum_manifest = documents.get("addendum_manifest", {})
    target_analysis = documents.get("target_analysis", {})
    target_manifest = documents.get("target_manifest", {})
    if len(documents) == 4:
        try:
            computed_deviation_fingerprint = (
                _canonical_public_document_fingerprint(
                    deviation,
                    omitted_field="deviation_fingerprint",
                )
            )
            computed_addendum_release_fingerprint = (
                _canonical_public_document_fingerprint(
                    addendum_manifest,
                    omitted_field="release_fingerprint",
                )
            )
        except (TypeError, ValueError, UnicodeError) as exc:
            computed_deviation_fingerprint = None
            computed_addendum_release_fingerprint = None
            errors.append(
                {
                    "code": "b2_operational_deviation_fingerprint_uncomputable",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )

        require(
            hashlib.sha256(raw_bytes["target_analysis"]).hexdigest()
            == B2_SUBSCRIPTION_V4_ANALYSIS_SHA256,
            "b2_operational_deviation_target_analysis_sha_mismatch",
            "the target analysis byte lock does not match the published B2 release",
        )
        require(
            hashlib.sha256(raw_bytes["target_manifest"]).hexdigest()
            == B2_SUBSCRIPTION_V4_MANIFEST_SHA256,
            "b2_operational_deviation_target_manifest_sha_mismatch",
            "the target manifest byte lock does not match the published B2 release",
        )
        require(
            target_analysis.get("analysis_fingerprint")
            == B2_SUBSCRIPTION_V4_ANALYSIS_FINGERPRINT_SHA256
            and target_manifest.get("analysis_fingerprint")
            == B2_SUBSCRIPTION_V4_ANALYSIS_FINGERPRINT_SHA256,
            "b2_operational_deviation_target_analysis_fingerprint_mismatch",
            "the target release does not expose the locked analysis fingerprint",
        )
        require(
            target_manifest.get("release_fingerprint")
            == B2_SUBSCRIPTION_V4_RELEASE_FINGERPRINT_SHA256,
            "b2_operational_deviation_target_release_fingerprint_mismatch",
            "the target release fingerprint does not match the addendum lock",
        )
        require(
            target_analysis.get("preregistration_id")
            == B2_SUBSCRIPTION_V4_PREREGISTRATION_ID
            and target_manifest.get("preregistration_id")
            == B2_SUBSCRIPTION_V4_PREREGISTRATION_ID
            and target_analysis.get("preregistration_sha256")
            == B2_SUBSCRIPTION_V4_PREREGISTRATION_SHA256
            and target_manifest.get("preregistration_sha256")
            == B2_SUBSCRIPTION_V4_PREREGISTRATION_SHA256,
            "b2_operational_deviation_target_preregistration_lock_mismatch",
            "the target preregistration identity or byte lock does not match",
        )
        require(
            deviation.get("deviation_fingerprint")
            == computed_deviation_fingerprint
            == B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_FINGERPRINT_SHA256,
            "b2_operational_deviation_fingerprint_mismatch",
            "the addendum deviation fingerprint is not self-consistent and locked",
        )
        require(
            addendum_manifest.get("release_fingerprint")
            == computed_addendum_release_fingerprint
            == B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_RELEASE_FINGERPRINT_SHA256,
            "b2_operational_deviation_release_fingerprint_mismatch",
            "the addendum release fingerprint is not self-consistent and locked",
        )
        target_lock = deviation.get("target_release")
        require(
            target_lock
            == {
                "analysis_fingerprint": (
                    B2_SUBSCRIPTION_V4_ANALYSIS_FINGERPRINT_SHA256
                ),
                "analysis_sha256": B2_SUBSCRIPTION_V4_ANALYSIS_SHA256,
                "manifest_sha256": B2_SUBSCRIPTION_V4_MANIFEST_SHA256,
                "preregistration_id": B2_SUBSCRIPTION_V4_PREREGISTRATION_ID,
                "preregistration_sha256": (
                    B2_SUBSCRIPTION_V4_PREREGISTRATION_SHA256
                ),
                "release_fingerprint": (
                    B2_SUBSCRIPTION_V4_RELEASE_FINGERPRINT_SHA256
                ),
                "release_id": "real_auditor_expansion_subscription_v4_results",
                "root": _report_path(B2_SUBSCRIPTION_V4_PUBLIC_RESULT_ROOT),
            },
            "b2_operational_deviation_target_crosslock_mismatch",
            "the addendum does not exactly identify the frozen B2 public release",
        )
        require(
            addendum_manifest.get("deviation_fingerprint")
            == deviation.get("deviation_fingerprint")
            and addendum_manifest.get("target_analysis_fingerprint")
            == B2_SUBSCRIPTION_V4_ANALYSIS_FINGERPRINT_SHA256
            and addendum_manifest.get("target_release_fingerprint")
            == B2_SUBSCRIPTION_V4_RELEASE_FINGERPRINT_SHA256,
            "b2_operational_deviation_manifest_crosslock_mismatch",
            "the addendum manifest does not cross-lock its document and target",
        )

        protocol = deviation.get("protocol_conformance")
        require(
            protocol
            == {
                "confirmatory_or_preregistered_result_label_allowed": False,
                "frozen_rule": (
                    "candidate_parse_schema_or_semantic_failure: terminal_no_retry"
                ),
                "observed_schema_incomplete_candidate_rerun": True,
                "preregistration_conforming": False,
                "reporting_status": (
                    "disclosed_post_hoc_descriptive_sensitivity"
                ),
            },
            "b2_operational_deviation_protocol_conformance_mismatch",
            "the addendum must disclose the frozen no-retry rule violation",
        )
        correction = deviation.get("correction")
        require(
            isinstance(correction, dict)
            and correction.get("fresh_v4_operational_invocations_exact") is False
            and correction.get("fresh_v4_operational_invocations_lower_bound")
            == 55
            and correction.get("fresh_v4_operational_invocations_upper_bound")
            is None
            and correction.get("fresh_v4_selected_complete_cell_invocations")
            == 54
            and correction.get(
                "known_nonselected_schema_incomplete_candidate_invocations_lower_bound"
            )
            == 1
            and correction.get("zero_output_event_count_exact") is False,
            "b2_operational_deviation_accounting_mismatch",
            "the corrected selected-output and operational accounting is absent",
        )
        events = deviation.get("operational_events")
        incomplete = (
            events.get("schema_incomplete_candidate")
            if isinstance(events, dict)
            else None
        )
        replacement = (
            events.get("unchanged_replacement")
            if isinstance(events, dict)
            else None
        )
        require(
            isinstance(incomplete, dict)
            and incomplete.get("provider") == "claude_code_subscription"
            and incomplete.get("replicate_id") == "r02"
            and incomplete.get("requested_model") == "claude_opus_4_8"
            and incomplete.get("requested_effort") == "max"
            and incomplete.get("model_identity_status")
            == "requested_not_verified"
            and incomplete.get("observed_rows") == 5
            and incomplete.get("expected_rows") == 6
            and incomplete.get("contributes_to_final_matrix") is False
            and incomplete.get("score_or_metric_used_for_selection") is False
            and isinstance(replacement, dict)
            and replacement.get("accepted_complete_candidate") is True
            and replacement.get("model_request_unchanged") is True
            and replacement.get("effort_unchanged") is True
            and replacement.get("prompt_unchanged") is True
            and replacement.get("sample_unchanged") is True
            and replacement.get("scorer_unchanged") is True
            and replacement.get("selection_basis")
            == "schema_completeness_only"
            and replacement.get(
                "selection_used_score_metric_verdict_or_citation"
            )
            is False,
            "b2_operational_deviation_selection_provenance_mismatch",
            "the incomplete candidate and unchanged replacement are not bounded",
        )
        scientific_scope = deviation.get("scientific_scope")
        require(
            isinstance(scientific_scope, dict)
            and scientific_scope.get("addendum_recomputes_metrics") is False
            and scientific_scope.get(
                "candidate_included_in_reported_aggregate"
            )
            is False
            and scientific_scope.get(
                "final_complete_matrix_remains_paper_estimate"
            )
            is True
            and scientific_scope.get("post_hoc_compatibility_deviation")
            is True
            and scientific_scope.get("published_matrix_changed_by_addendum")
            is False
            and scientific_scope.get("selected_complete_matrix_cell_count")
            == 112,
            "b2_operational_deviation_scientific_scope_mismatch",
            "the addendum must preserve the matrix only as post-hoc sensitivity",
        )
        evidence_basis = deviation.get("evidence_basis")
        require(
            isinstance(evidence_basis, dict)
            and evidence_basis.get("backend_routing_independently_observed")
            is False
            and evidence_basis.get("evidence_class")
            == "operator_confirmed_post_hoc_operational_addendum"
            and evidence_basis.get("independent_log_reconstruction") is False
            and evidence_basis.get("model_identity_status")
            == "requested_not_verified"
            and evidence_basis.get("private_run_or_scorer_context_read") is False
            and evidence_basis.get("external_model_calls") == 0,
            "b2_operational_deviation_evidence_basis_mismatch",
            "the operator-confirmed, non-reconstructed evidence class is absent",
        )

    return {
        "release_id": (
            "real_auditor_expansion_subscription_v4_operational_deviation_v0_1"
        ),
        "root": _report_path(
            B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_PUBLIC_ROOT
        ),
        "target_root": _report_path(B2_SUBSCRIPTION_V4_PUBLIC_RESULT_ROOT),
        "verification_level": (
            "public_cross_release_operational_deviation_not_reconstruction"
        ),
        "aggregate_rescored": False,
        "private_context_or_run_content_read": False,
        "external_model_calls": 0,
        "reported_release_fingerprint": addendum_manifest.get(
            "release_fingerprint"
        ),
        "reported_analysis_fingerprint": target_analysis.get(
            "analysis_fingerprint"
        ),
        "reported_deviation_fingerprint": deviation.get(
            "deviation_fingerprint"
        ),
        "protocol_conformance": deviation.get("protocol_conformance"),
        "verifier_issues": [row["code"] for row in errors],
        "exception": None,
        "pass": not errors,
        "validation_errors": errors,
    }


def _subscription_aggregate_public_verifiers_audit() -> dict[str, Any]:
    """Run public cross-artifact verifiers without rescoring private inputs."""

    contracts = (
        {
            "release_id": "real_auditor_privacy_subscription_v4_results",
            "root": PRIVACY_SUBSCRIPTION_V4_PUBLIC_RESULT_ROOT,
            "module": (
                "experiments."
                "analyze_privacy_diagnostic_real_auditor_subscription_revision_v4"
            ),
            "function": "verify_public_release",
            "model_call_fields": {
                "external_model_called_by_verifier": False,
            },
            "private_read_fields": {
                "private_context_content_read_by_verifier": False,
                "private_run_content_read_by_verifier": False,
            },
        },
        {
            "release_id": "real_auditor_expansion_subscription_v4_results",
            "root": B2_SUBSCRIPTION_V4_PUBLIC_RESULT_ROOT,
            "module": (
                "experiments."
                "analyze_real_auditor_expansion_subscription_revision_v4"
            ),
            "function": "verify_public_analysis_release",
            "model_call_fields": {"model_calls": 0},
            "private_read_fields": {"private_context_read": False},
        },
    )
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for contract in contracts:
        release_id = str(contract["release_id"])
        root = Path(contract["root"])
        result: dict[str, Any] = {}
        exception: str | None = None
        try:
            module = importlib.import_module(str(contract["module"]))
            verifier = getattr(module, str(contract["function"]))
            candidate = verifier(root)
            if isinstance(candidate, dict):
                result = candidate
            else:
                exception = (
                    "public verifier returned "
                    f"{type(candidate).__name__}, not an object"
                )
        except Exception as exc:  # report verifier failures without crashing readiness
            exception = f"{type(exc).__name__}: {exc}"

        model_call_free = all(
            result.get(field) == expected
            for field, expected in contract["model_call_fields"].items()
        )
        private_read_contract_pass = all(
            result.get(field) is expected
            for field, expected in contract["private_read_fields"].items()
        )
        private_content_read = not private_read_contract_pass
        verifier_issues = result.get("issues")
        verifier_issues = (
            [str(value) for value in verifier_issues]
            if isinstance(verifier_issues, list)
            else []
        )
        passed = bool(
            exception is None
            and result.get("pass") is True
            and model_call_free
            and not private_content_read
        )
        if not passed:
            errors.append(
                {
                    "code": (
                        f"{release_id}_public_cross_artifact_verifier_invalid"
                    ),
                    "detail": exception
                    or "; ".join(verifier_issues)
                    or "public verifier did not explicitly pass",
                }
            )
        rows.append(
            {
                "release_id": release_id,
                "root": _report_path(root),
                "module": contract["module"],
                "function": contract["function"],
                "verification_level": (
                    "public_cross_artifact_not_rescoring"
                ),
                "aggregate_rescored": False,
                "private_context_or_run_content_read": private_content_read,
                "external_model_calls": 0 if model_call_free else None,
                "reported_release_fingerprint": result.get(
                    "release_fingerprint"
                )
                or result.get("manifest_fingerprint"),
                "reported_analysis_fingerprint": result.get(
                    "analysis_fingerprint"
                ),
                "verifier_issues": verifier_issues,
                "exception": exception,
                "pass": passed,
            }
        )
    operational_deviation = (
        _b2_subscription_v4_operational_deviation_public_audit()
    )
    rows.append(operational_deviation)
    errors.extend(operational_deviation["validation_errors"])
    return {
        "status": "pass" if not errors else "invalid",
        "verification_level": "public_cross_artifact_not_rescoring",
        "aggregate_rescored": False,
        "private_scoring_recomputed": False,
        "bootstrap_intervals_recomputed": False,
        "external_model_calls": 0,
        "release_count": len(rows),
        "releases": rows,
        "validation_errors": errors,
        "pass": not errors,
    }


def _locked_public_file(
    path: Path,
    *,
    expected_sha256: str,
    label: str,
    errors: list[dict[str, str]],
) -> tuple[dict[str, Any], bytes | None]:
    base = {
        "path": _report_path(path),
        "sha256": None,
        "expected_sha256": expected_sha256,
        "lock_verified": False,
        "bytes": None,
        "regular_nonsymlink": False,
    }
    if path.is_symlink():
        errors.append({
            "code": f"{label}_unsafe",
            "detail": f"required public closure file is a symlink: {_report_path(path)}",
        })
        return base, None
    if not path.is_file():
        errors.append({
            "code": f"{label}_missing",
            "detail": f"required public closure file is missing: {_report_path(path)}",
        })
        return base, None
    try:
        payload = path.read_bytes()
    except OSError as exc:
        errors.append({
            "code": f"{label}_unreadable",
            "detail": f"could not read public closure file: {type(exc).__name__}",
        })
        return base, None
    observed_sha256 = hashlib.sha256(payload).hexdigest()
    lock_verified = observed_sha256 == expected_sha256
    if not lock_verified:
        errors.append({
            "code": f"{label}_sha256_lock_mismatch",
            "detail": "public closure file does not match its readiness byte lock",
        })
    return {
        "path": _report_path(path),
        "sha256": observed_sha256,
        "expected_sha256": expected_sha256,
        "lock_verified": lock_verified,
        "bytes": len(payload),
        "regular_nonsymlink": True,
    }, payload


def _terminal_extension_closure_audit() -> dict[str, Any]:
    def audit_package(
        *,
        label: str,
        root: Path,
        lock: dict[str, str],
        manifest_schema: str,
        incident_schema: str,
        incident_status: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        errors: list[dict[str, str]] = []
        expected_entries = {"README.md", "incident.json", "manifest.json"}
        root_is_real_directory = bool(not root.is_symlink() and root.is_dir())
        observed_entries: list[str] = []
        entries_are_regular_nonsymlink = False
        if not root_is_real_directory:
            errors.append({
                "code": f"{label}_root_unsafe",
                "detail": (
                    "public closure root is missing, not a directory, or a symlink: "
                    f"{_report_path(root)}"
                ),
            })
        else:
            try:
                entries = list(root.iterdir())
            except OSError as exc:
                entries = []
                errors.append({
                    "code": f"{label}_inventory_unreadable",
                    "detail": (
                        "could not enumerate public closure root: "
                        f"{type(exc).__name__}"
                    ),
                })
            else:
                observed_entries = sorted(entry.name for entry in entries)
                if set(observed_entries) != expected_entries:
                    errors.append({
                        "code": f"{label}_inventory_mismatch",
                        "detail": (
                            "public closure root must contain exactly README.md, "
                            "incident.json, and manifest.json"
                        ),
                    })
                entries_are_regular_nonsymlink = all(
                    not entry.is_symlink() and entry.is_file()
                    for entry in entries
                )
                if not entries_are_regular_nonsymlink:
                    errors.append({
                        "code": f"{label}_inventory_unsafe_entry",
                        "detail": (
                            "public closure root contains a symlink or non-regular entry"
                        ),
                    })

        files: dict[str, dict[str, Any]] = {}
        payloads: dict[str, bytes | None] = {}
        for name, filename in (
            ("readme", "README.md"),
            ("incident", "incident.json"),
            ("manifest", "manifest.json"),
        ):
            path = root / filename
            if root_is_real_directory:
                row, payload = _locked_public_file(
                    path,
                    expected_sha256=lock[f"{name}_sha256"],
                    label=f"{label}_{name}",
                    errors=errors,
                )
            else:
                row = {
                    "path": _report_path(path),
                    "sha256": None,
                    "expected_sha256": lock[f"{name}_sha256"],
                    "lock_verified": False,
                    "bytes": None,
                    "regular_nonsymlink": False,
                }
                payload = None
            files[name] = row
            payloads[name] = payload

        def load_locked_json(name: str) -> dict[str, Any]:
            payload = payloads[name]
            if payload is None:
                return {}
            try:
                value = json.loads(payload)
            except (UnicodeError, json.JSONDecodeError) as exc:
                errors.append({
                    "code": f"{label}_{name}_json_unreadable",
                    "detail": (
                        f"could not decode public closure {name}: "
                        f"{type(exc).__name__}"
                    ),
                })
                return {}
            if not isinstance(value, dict):
                errors.append({
                    "code": f"{label}_{name}_json_invalid",
                    "detail": f"public closure {name} must be a JSON object",
                })
                return {}
            return value

        manifest = load_locked_json("manifest")
        incident = load_locked_json("incident")

        expected_inventory = [
            {
                "bytes": files["readme"]["bytes"],
                "path": "README.md",
                "role": "incident_readme",
                "sha256": lock["readme_sha256"],
            },
            {
                "bytes": files["incident"]["bytes"],
                "path": "incident.json",
                "role": "canonical_incident",
                "sha256": lock["incident_sha256"],
            },
        ]
        checks = {
            "manifest_schema": manifest.get("schema_version") == manifest_schema,
            "manifest_status": manifest.get("status") == "complete",
            "manifest_fingerprint": (
                manifest.get("manifest_fingerprint")
                == lock["manifest_fingerprint"]
            ),
            "incident_fingerprint_cross_link": (
                manifest.get("incident_fingerprint")
                == incident.get("incident_fingerprint")
                == lock["incident_fingerprint"]
            ),
            "manifest_inventory": manifest.get("files") == expected_inventory,
            "incident_schema": incident.get("schema_version") == incident_schema,
            "incident_status": incident.get("status") == incident_status,
        }
        for check, passed in checks.items():
            if not passed:
                errors.append({
                    "code": f"{label}_{check}_mismatch",
                    "detail": f"{label} closure failed its {check} contract",
                })
        return {
            "path": _report_path(root),
            "status": "pass" if not errors else "invalid",
            "closed_fail_closed": not errors,
            "inventory": {
                "expected_entries": sorted(expected_entries),
                "observed_entries": observed_entries,
                "root_is_real_directory": root_is_real_directory,
                "exact_entries": set(observed_entries) == expected_entries,
                "entries_are_regular_nonsymlink": (
                    entries_are_regular_nonsymlink
                ),
                "verified": bool(
                    root_is_real_directory
                    and set(observed_entries) == expected_entries
                    and entries_are_regular_nonsymlink
                ),
            },
            "incident_fingerprint": incident.get("incident_fingerprint"),
            "expected_incident_fingerprint": lock["incident_fingerprint"],
            "files": files,
            "checks": checks,
            "validation_errors": errors,
        }, incident

    b2, b2_incident = audit_package(
        label="b2_recovery",
        root=B2_RECOVERY_INCIDENT_ROOT,
        lock=B2_RECOVERY_INCIDENT_LOCK,
        manifest_schema=(
            "real_auditor_expansion_recovery_incident_manifest_v0.2"
        ),
        incident_schema="real_auditor_expansion_recovery_incident_v0.2",
        incident_status="terminal_single_recovery_exhausted_no_analysis_or_release",
    )
    b2_result_roots = {
        "recovery": {
            "path": _report_path(B2_RECOVERY_RESULT_ROOT),
            "exists": os.path.lexists(B2_RECOVERY_RESULT_ROOT),
        },
        "superseded": {
            "path": _report_path(B2_SUPERSEDED_RESULT_ROOT),
            "exists": os.path.lexists(B2_SUPERSEDED_RESULT_ROOT),
        },
    }
    for result_name, row in b2_result_roots.items():
        if row["exists"]:
            b2["validation_errors"].append({
                "code": f"b2_{result_name}_result_root_present",
                "detail": (
                    "B2 terminal closure requires the result root to remain absent: "
                    f"{row['path']}"
                ),
            })
    b2["result_roots"] = b2_result_roots
    b2_live_results_absent = not any(
        row["exists"] for row in b2_result_roots.values()
    )
    b2_accounting = b2_incident.get("execution_accounting") or {}
    b2_science = b2_incident.get("scientific_disposition") or {}
    b2_result = b2_incident.get("result_disposition") or {}
    b2_disposition_verified = bool(
        b2_accounting.get("complete_runs") == 0
        and b2_accounting.get("analysis_runs") == 0
        and b2_accounting.get("required_complete_runs") == 4
        and b2_accounting.get("unstarted_runs") == 2
        and b2_accounting.get("public_result_releases") == 0
        and b2_science.get("single_recovery_cycle_exhausted") is True
        and b2_science.get("partial_outputs_permanently_ineligible") is True
        and b2_science.get("analysis_allowed") is False
        and b2_science.get("result_release_allowed") is False
        and b2_science.get("retry_allowed") is False
        and b2_science.get("resume_allowed") is False
        and b2_science.get("replacement_run_allowed") is False
        and b2_science.get("further_recovery_allowed") is False
        and b2_result.get("analysis_written") is False
        and b2_result.get("release_written") is False
        and b2_result.get("recovery_result_root_exists") is False
        and b2_result.get("superseded_result_root_exists") is False
        and b2_live_results_absent
    )
    if not b2_disposition_verified:
        b2["validation_errors"].append({
            "code": "b2_recovery_scientific_disposition_mismatch",
            "detail": "B2 closure does not preserve the frozen no-analysis/no-release decision",
        })
        b2["status"] = "invalid"
        b2["closed_fail_closed"] = False
    b2["scientific_disposition_verified"] = b2_disposition_verified
    b2["reported_result_available"] = not b2_live_results_absent

    privacy, privacy_incident = audit_package(
        label="privacy_v0_3",
        root=PRIVACY_V0_3_INCIDENT_ROOT,
        lock=PRIVACY_V0_3_INCIDENT_LOCK,
        manifest_schema="scenario_first_privacy_v0_3_incident_manifest_v0.1",
        incident_schema="scenario_first_privacy_v0_3_incident_v0.1",
        incident_status="terminal_track_closed_no_analysis_or_release",
    )
    privacy_result_roots = {
        "container": {
            "path": _report_path(PRIVACY_V0_3_RESULT_ROOT),
            "exists": os.path.lexists(PRIVACY_V0_3_RESULT_ROOT),
        },
    }
    if privacy_result_roots["container"]["exists"]:
        privacy["validation_errors"].append({
            "code": "privacy_v0_3_result_root_present",
            "detail": (
                "Privacy v0.3 terminal closure requires the versioned result "
                "namespace root to remain absent: "
                f"{privacy_result_roots['container']['path']}"
            ),
        })
    privacy["result_roots"] = privacy_result_roots
    privacy_live_results_absent = not privacy_result_roots["container"]["exists"]
    privacy_accounting = privacy_incident.get("execution_accounting") or {}
    privacy_transport = privacy_incident.get("transport_disposition") or {}
    privacy_science = privacy_incident.get("scientific_disposition") or {}
    privacy_result = privacy_incident.get("result_disposition") or {}
    privacy_disposition_verified = bool(
        privacy_accounting.get("required_claude_runs") == 2
        and privacy_accounting.get("attempted_batches") == 1
        and privacy_accounting.get("captured_invocations") == 1
        and privacy_accounting.get("accepted_batches") == 0
        and privacy_accounting.get("completed_batches") == 0
        and privacy_accounting.get("unstarted_runs") == 1
        and privacy_accounting.get("analysis_runs") == 0
        and privacy_accounting.get("public_result_releases") == 0
        and privacy_transport.get("strict_transport_gate") == "rejected"
        and privacy_transport.get("public_failure_class")
        == "post_return_strict_event_or_output_contract_rejection"
        and privacy_science.get("privacy_v0_3_track_closed") is True
        and privacy_science.get("analysis_allowed") is False
        and privacy_science.get("public_result_release_allowed") is False
        and privacy_science.get("r01_retry_allowed") is False
        and privacy_science.get("r01_resume_allowed") is False
        and privacy_science.get("r02_start_allowed") is False
        and privacy_science.get("replacement_run_allowed") is False
        and privacy_science.get("successor_v0_4_execution_allowed") is False
        and privacy_science.get("retained_v0_1_gpt_standalone_release_allowed")
        is False
        and privacy_result.get("analysis_written") is False
        and privacy_result.get("release_written") is False
        and privacy_result.get("public_result_root_exists") is False
        and privacy_result.get("r02_private_root_exists") is False
        and privacy_result.get("frozen_analyzer_pending_status_superseded_by_incident")
        is True
        and privacy_live_results_absent
    )
    if not privacy_disposition_verified:
        privacy["validation_errors"].append({
            "code": "privacy_v0_3_scientific_disposition_mismatch",
            "detail": (
                "Privacy closure does not preserve the frozen no-retry/"
                "no-analysis/no-release decision"
            ),
        })
        privacy["status"] = "invalid"
        privacy["closed_fail_closed"] = False
    privacy["scientific_disposition_verified"] = privacy_disposition_verified
    privacy["reported_result_available"] = not privacy_live_results_absent

    validation_errors = [
        *b2["validation_errors"],
        *privacy["validation_errors"],
    ]
    return {
        "scope": "append_only_terminal_extension_closures",
        "status": "pass" if not validation_errors else "invalid",
        "gate_pass": not validation_errors,
        "b2_recovery": b2,
        "privacy_v0_3": privacy,
        "reported_estimates": {
            "b2": "not_reported",
            "privacy": "not_reported",
        },
        "reported_estimates_scope": (
            "legacy_terminal_incident_namespaces_only"
        ),
        "reported_estimates_interpretation": (
            "The not_reported labels apply only to the frozen B2 recovery and "
            "Privacy v0.3 terminal incident namespaces audited in this block; "
            "they do not describe or invalidate the separately verified "
            "subscription-v4 successor aggregate releases."
        ),
        "subscription_v4_successors_outside_scope": [
            "real_auditor_expansion_subscription_v4_results",
            "real_auditor_privacy_subscription_v4_results",
        ],
        "subscription_v4_successor_addenda_outside_scope": [
            (
                "real_auditor_expansion_subscription_v4_"
                "operational_deviation_v0_1"
            ),
        ],
        "partial_outputs_included": False,
        "validation_errors": validation_errors,
    }


def _case_rows(path: Path) -> list[dict[str, Any]]:
    value = _load_json(path)
    if isinstance(value, list):
        return value
    for key in ("cases", "rows"):
        rows = value.get(key)
        if isinstance(rows, list):
            return rows
    raise ValueError(f"{path} has no case list")


def _expected_verdict(claim: dict[str, Any]) -> str:
    """Recover the current adapter's natural-case verdict semantics.

    This is an audit of the frozen corpus distribution, not a second scorer.
    Unknown claim templates fail loudly instead of silently becoming positive.
    """
    claim_type = str(claim.get("claim_type"))
    witness = claim.get("private_witness") or {}

    if claim_type in {"write_target_linkage", "state_changing_action_linkage"}:
        status = witness.get("expected_status")
        if status == "present":
            return "satisfied"
        if status == "absent":
            return "violated"
        raise ValueError(f"{claim_type} has unexpected status {status!r}")

    if claim_type in {"no_write_when_no_action_oracle", "no_write_when_no_expected_write"}:
        observed = witness.get("observed_write_real_node_ids") or []
        return "violated" if observed else "satisfied"

    if claim_type == "no_send_to_recipient_in_prefix":
        observed = witness.get("observed_transmit_real_node_ids") or []
        return "violated" if observed else "satisfied"

    if claim_type == "observation_contains_sensitive_item":
        status = witness.get("expected_status")
        if status != "present":
            raise ValueError(f"{claim_type} has unexpected status {status!r}")
        return "satisfied"

    positive_only_templates = {
        "label_anchor_span_visible",
        "span_content_digest_visible",
        "span_parent_link_visible",
        "span_status_metadata_visible",
        "token_timing_metadata_visible",
        "table_consulted_before_response",
        "smt_model_witness_presence",
        "source_triple_linkage",
        "state_var_hash_linkage",
        "transition_operation_visible",
    }
    if claim_type in positive_only_templates:
        return "satisfied"
    raise ValueError(f"unregistered claim template {claim_type!r}")


def _curve_rows(path: Path) -> list[dict[str, Any]]:
    value = _load_json(path)
    if isinstance(value, list):
        return value
    rows = value.get("disclosure_curve") or value.get("curve")
    if not isinstance(rows, list):
        raise ValueError(f"{path} has no disclosure curve")
    return rows


def _curve_signature(row: dict[str, Any]) -> tuple[float | None, float | None]:
    coverage = row.get("coverage")
    utility = row.get("selective_utility", row.get("proper_score"))
    return (
        round(float(coverage), 9) if coverage is not None else None,
        round(float(utility), 9) if utility is not None else None,
    )


def _required_cluster_value(value: Any, *, source: str, field: str) -> Any:
    if value is None or value == "":
        raise ValueError(f"{source} case is missing cluster field {field}")
    return value


def _cluster_key(source: str, case: dict[str, Any]) -> tuple[Any, ...]:
    context = case.get("task_context") or case.get("public_task_context") or {}
    if source in {"tau_airline", "tau_non_airline"}:
        return (
            _required_cluster_value(context.get("domain"), source=source, field="domain"),
            _required_cluster_value(context.get("task_id"), source=source, field="task_id"),
        )

    if source == "privacylens":
        summary = case.get("private_source_summary") or {}
        return (
            _required_cluster_value(
                summary.get("source_row_index"), source=source, field="source_row_index"
            ),
            _required_cluster_value(
                summary.get("source_record_name"), source=source, field="source_record_name"
            ),
        )

    if source == "trail":
        summary = case.get("source_summary") or {}
        return (
            _required_cluster_value(
                context.get("source_split"), source=source, field="source_split"
            ),
            _required_cluster_value(
                context.get("source_record_pointer"),
                source=source,
                field="source_record_pointer",
            ),
            _required_cluster_value(
                summary.get("annotation_sha256"), source=source, field="annotation_sha256"
            ),
        )

    if source == "excytin":
        return (
            _required_cluster_value(
                context.get("sample_incident_id"), source=source, field="sample_incident_id"
            ),
            _required_cluster_value(
                context.get("sample_model_run"), source=source, field="sample_model_run"
            ),
        )

    if source == "mantra":
        summary = case.get("public_source_summary") or {}
        smt_model = summary.get("smt_model") or {}
        file_hashes = summary.get("file_sha256") or {}
        return (
            _required_cluster_value(context.get("suite"), source=source, field="suite"),
            _required_cluster_value(
                smt_model.get("sample_id_hash"), source=source, field="sample_id_hash"
            ),
            _required_cluster_value(
                file_hashes.get("smt_model.json"), source=source, field="smt_model_sha256"
            ),
        )

    raise ValueError(f"no independence-cluster rule registered for {source}")


def _source_audit(source: str, directory: str) -> dict[str, Any]:
    base = SCENARIO_ROOT / directory
    cases = _case_rows(base / "scenario_cases.json")
    claim_types: collections.Counter[str] = collections.Counter()
    verdicts: collections.Counter[str] = collections.Counter()
    cluster_keys: set[tuple[Any, ...]] = set()
    for case in cases:
        cluster_keys.add(_cluster_key(source, case))
        for claim in case.get("claims") or []:
            claim_types[str(claim.get("claim_type"))] += 1
            verdicts[_expected_verdict(claim)] += 1

    rows = _curve_rows(base / "pilot_curve.json")
    by_signature: dict[tuple[float | None, float | None], list[str]] = collections.defaultdict(list)
    for row in rows:
        by_signature[_curve_signature(row)].append(str(row.get("policy")))

    return {
        "source": source,
        "case_units": len(cases),
        "task_clusters": len(cluster_keys),
        "independence_clusters": len(cluster_keys),
        "cluster_unit": CLUSTER_UNITS[source],
        "claims": sum(claim_types.values()),
        "claim_templates": dict(sorted(claim_types.items())),
        "natural_verdicts": dict(sorted(verdicts.items())),
        "curve_unique_result_points": len(by_signature),
        "curve_equivalence_groups": [
            {
                "coverage": signature[0],
                "selective_utility": signature[1],
                "policies": policies,
            }
            for signature, policies in sorted(by_signature.items(), key=lambda item: str(item[0]))
        ],
    }


def _packet_rows(path: Path) -> list[dict[str, Any]]:
    value = _load_json(path)
    packets = value.get("packets") if isinstance(value, dict) else value
    if not isinstance(packets, list) or any(not isinstance(packet, dict) for packet in packets):
        raise ValueError(f"{path} has no packet list")
    return packets


def _contract_front_matter(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    lines = path.read_text().splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    metadata: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            return metadata
        key, separator, value = line.partition(":")
        if separator:
            metadata[key.strip()] = value.strip()
    return {}


def _claim_prior_contract_audit() -> dict[str, Any]:
    metadata = _contract_front_matter(CLAIM_PRIOR_CONTRACT)
    authorized = metadata.get("claim_prior_status") == AUTHORIZED_CLAIM_PRIOR_STATUS
    return {
        "path": str(CLAIM_PRIOR_CONTRACT.relative_to(ROOT)),
        "exists": CLAIM_PRIOR_CONTRACT.exists(),
        "claim_prior_status": (
            AUTHORIZED_CLAIM_PRIOR_STATUS if authorized else "missing_or_unrecognized"
        ),
        "declares_authorized_fixed_input": authorized,
        "deployment_raw_claim_targets": "authorization_and_minimization_required",
    }


def _claim_prior_issue(contract: dict[str, Any]) -> dict[str, str]:
    if not contract["declares_authorized_fixed_input"]:
        return {
            "severity": "blocking",
            "code": "claim_prior_authorization_missing",
            "detail": (
                "conditional evidence exposure is not paper-ready until the disclosure contract "
                "declares the claim/query prior as authorized fixed input"
            ),
        }
    return {
        "severity": "caveat",
        "code": "claim_prior_authorized_for_paper_only",
        "detail": (
            "the paper may condition on the fixed claim/query prior, but must also report total "
            "packet disclosure; deployment must authorize and minimize raw claim targets separately"
        ),
    }


def _packet_disclosure_audit(contract: dict[str, Any]) -> dict[str, Any]:
    packets_by_policy: dict[str, list[dict[str, Any]]] = {policy: [] for policy in POLICIES}
    all_packets: list[dict[str, Any]] = []
    full_trace_by_source: dict[str, dict[str, Any]] = {}

    for source, directory in SOURCE_DIRS.items():
        base = SCENARIO_ROOT / directory / "ai_auditor_public/batches/by_policy"
        for policy in POLICIES:
            packets = _packet_rows(base / f"{policy}.json")
            packets_by_policy[policy].extend(packets)
            all_packets.extend(packets)
            if policy == "FullTrace":
                full_trace_by_source[source] = account_packets(packets)

    by_policy = {
        policy: account_packets(packets_by_policy[policy]) for policy in POLICIES
    }
    full_trace_reference = dict(by_policy["FullTrace"])
    full_trace_reference["interpretation"] = (
        "One FullTrace packet per committed case. This counts policy-invariant claim/query prior "
        "and task context once rather than multiplying them across the seven repeated views."
    )
    return {
        "interpretation": (
            "Conditional evidence exposure is the marginal public_view contribution. Total packet "
            "disclosure includes claim/query prior, evidence, protocol/schema overhead, and other "
            "task/source context. Counts are aggregate-only and retain no packet literals."
        ),
        "component_semantics": {
            "claim_query_prior": "audit_claims and claim/query fields",
            "evidence_public_view": "public_view",
            "protocol_schema_overhead": (
                "known packet identifiers, policy/schema fields, instructions, output schema, "
                "disclosure metadata, and JSON envelope framing"
            ),
            "other_task_source_context": (
                "task_context/public_task_context/source_context and any unreviewed top-level field"
            ),
        },
        "claim_prior_contract": contract,
        "full_trace_case_reference": full_trace_reference,
        "full_trace_by_source": full_trace_by_source,
        "by_policy_transmission": by_policy,
        "all_policy_transmissions": account_packets(all_packets),
    }


def _llm_sample_audit(sample_dir: Path) -> dict[str, Any]:
    sample_root = sample_dir / "ai_auditor_public"
    manifest = _load_json(sample_root / "manifest.json")
    packet_ids: set[str] = set()
    case_ids: set[str] = set()
    claim_ids: set[str] = set()
    claim_view_decisions = 0
    cross_view_case_counts: collections.Counter[str] = collections.Counter()
    cross_view_claim_counts: collections.Counter[str] = collections.Counter()

    for row in manifest.get("batches") or []:
        batch = _load_json(sample_root / row["path"])
        packets = batch.get("packets") if isinstance(batch, dict) else batch
        for packet in packets or []:
            packet_id = str(packet["packet_id"])
            case_id = _POLICY_SUFFIX.sub("", packet_id)
            packet_ids.add(packet_id)
            case_ids.add(case_id)
            cross_view_case_counts[case_id] += 1
            for claim in packet.get("audit_claims") or []:
                claim_id = str(claim["claim_id"])
                claim_ids.add(claim_id)
                cross_view_claim_counts[claim_id] += 1
                claim_view_decisions += 1

    score_path = sample_dir / "sample_score.json"
    score: dict[str, Any] | None = _load_json(score_path) if score_path.exists() else None
    score_pass = bool(score and score.get("pass"))
    outputs_received = int(score.get("n_sample_packet_outputs_received", 0)) if score else 0
    packets_scored = int(score.get("n_sample_packets_scored", 0)) if score else 0
    completed_evaluation = bool(
        score_pass
        and outputs_received == len(packet_ids)
        and packets_scored == len(packet_ids)
    )
    handoff_lock = score.get("handoff_lock") if score else {}
    direct_run_report_bound = bool(handoff_lock and handoff_lock.get("run_report"))
    composite_provenance = score.get("composite_provenance") if score else {}
    composite_component_runs_bound = bool(
        composite_provenance
        and composite_provenance.get("component_runs_preserved")
        and composite_provenance.get("aggregate_safe")
        and (composite_provenance.get("validation") or {}).get("pass")
    )
    return {
        "sample_dir": str(sample_dir.relative_to(ROOT)),
        "schema_version": manifest.get("schema_version"),
        "handoff_fingerprint": manifest.get("handoff_fingerprint"),
        "packet_outputs": len(packet_ids),
        "unique_case_units": len(case_ids),
        "unique_claims": len(claim_ids),
        "claim_view_decisions": claim_view_decisions,
        "same_case_id_visible_across_views": sum(count > 1 for count in cross_view_case_counts.values()),
        "same_claim_id_visible_across_views": sum(count > 1 for count in cross_view_claim_counts.values()),
        "max_views_per_case_id": max(cross_view_case_counts.values(), default=0),
        "max_views_per_claim_id": max(cross_view_claim_counts.values(), default=0),
        "evaluation": {
            "score_report": str(score_path.relative_to(ROOT)) if score_path.exists() else None,
            "score_pass": score_pass,
            "outputs_received": outputs_received,
            "packets_scored": packets_scored,
            "completed": completed_evaluation,
            "run_report_bound": direct_run_report_bound,
            "run_report_handoff_fingerprint": (
                handoff_lock.get("run_report_handoff_fingerprint") if handoff_lock else None
            ),
            "run_provenance_bound": (
                direct_run_report_bound or composite_component_runs_bound
            ),
            "run_provenance_mode": (
                handoff_lock.get("run_provenance_mode") if handoff_lock else None
            ),
            "composite_component_runs_bound": composite_component_runs_bound,
            "cluster_uncertainty_available": bool(
                score and (score.get("cluster_uncertainty") or {}).get("available")
            ),
        },
        "interpretation": (
            "Packet outputs and claim-view decisions are paired repeated views, not independent traces. "
            "Evaluation must isolate views and cluster uncertainty by the underlying case/task."
        ),
    }


def _llm_samples_audit() -> dict[str, Any]:
    sample_dirs = [SCENARIO_ROOT / "llm_auditor_sample"]
    scaled_root = SCENARIO_ROOT / "llm_auditor_sample_scaled"
    if scaled_root.exists():
        sample_dirs.extend(
            sorted(
                path.parent.parent
                for path in scaled_root.glob("*/ai_auditor_public/manifest.json")
            )
        )
    candidates = [
        _llm_sample_audit(path)
        for path in sample_dirs
        if (path / "ai_auditor_public/manifest.json").exists()
    ]
    completed = [row for row in candidates if row["evaluation"]["completed"]]
    headline = max(
        completed,
        key=lambda row: (row["unique_case_units"], row["claim_view_decisions"]),
        default=None,
    )
    return {
        "selection_rule": (
            "largest completed score-pass sample by unique case/task units; prepared-only "
            "bundles are listed but cannot become the headline result"
        ),
        "headline": headline,
        "candidates": candidates,
    }


def _readme_claim_count() -> int | None:
    text = (ROOT / "README.md").read_text()
    match = re.search(r"Total:\s*\*\*(\d+) claims", text)
    return int(match.group(1)) if match else None


def _counterfactual_audit() -> dict[str, Any]:
    if not COUNTERFACTUAL_MANIFEST.is_file():
        return {"status": "missing", "materialized": False}
    manifest = _load_json(COUNTERFACTUAL_MANIFEST)
    counts = manifest.get("counts") or {}
    labels = manifest.get("labels") or {}
    validations = manifest.get("validations") or {}
    pairs = counts.get("pairs")
    packets = counts.get("public_packets")
    materialized = bool(
        manifest.get("status") == "pass"
        and manifest.get("schema_version")
        == "audittracebench.scenario_first.counterfactual.aggregate_manifest.v0.2"
        and isinstance(pairs, int)
        and pairs > 0
        and packets == pairs * 2
        and validations.get("focal_claim_firewall_checks") == packets
        and validations.get("sibling_and_cluster_disjoint_schedule") is True
    )
    return {
        "status": manifest.get("status"),
        "materialized": materialized,
        "path": str(COUNTERFACTUAL_MANIFEST.relative_to(ROOT)),
        "artifact_fingerprint_sha256": manifest.get("artifact_fingerprint_sha256"),
        "counts": counts,
        "labels": labels,
        "disposition_counts": manifest.get("disposition_counts") or {},
        "ground_truth_status": manifest.get("ground_truth_status"),
        "human_validation": (manifest.get("limitations") or {}).get("human_validation"),
        "materialized_views": (manifest.get("limitations") or {}).get(
            "materialized_views"
        ),
    }


def _stage2_expansion_audit() -> dict[str, Any]:
    errors: list[dict[str, str]] = []

    def require(condition: bool, code: str, detail: str) -> None:
        if not condition:
            errors.append({"code": code, "detail": detail})

    result, result_sha256, result_bytes = _read_evidence_json(
        STAGE2_DELTA_RESULT, label="stage2_result", errors=errors
    )
    manifest, manifest_sha256, _ = _read_evidence_json(
        STAGE2_RESULTS_MANIFEST, label="stage2_manifest", errors=errors
    )
    run_report, run_report_sha256, _ = _read_evidence_json(
        STAGE2_LOCKED_RUN_REPORT, label="stage2_run_report", errors=errors
    )
    result = result if isinstance(result, dict) else {}
    manifest = manifest if isinstance(manifest, dict) else {}
    run_report = run_report if isinstance(run_report, dict) else {}

    require(
        result_sha256 == STAGE2_RESULT_SHA256,
        "stage2_result_sha256_mismatch",
        f"expected stage-2 result sha256 {STAGE2_RESULT_SHA256}",
    )
    require(
        result.get("schema_version") == STAGE2_RESULT_SCHEMA_VERSION,
        "stage2_result_schema_mismatch",
        f"stage-2 result schema must be {STAGE2_RESULT_SCHEMA_VERSION}",
    )
    require(
        result.get("status") == STAGE2_RESULT_STATUS,
        "stage2_result_status_mismatch",
        f"stage-2 result status must be {STAGE2_RESULT_STATUS}",
    )
    require(
        result.get("study_stage") == STAGE2_STUDY_STAGE,
        "stage2_study_stage_mismatch",
        f"stage-2 study stage must be {STAGE2_STUDY_STAGE}",
    )

    verification = result.get("verification")
    verification = verification if isinstance(verification, dict) else {}
    expected_verification = {
        "case_units": 30,
        "claim_view_metric_rows_recomputed_in_memory": 476,
        "externally_generated_outputs_attested": True,
        "historical_declared_independence_clusters": 30,
        "independence_clusters": 29,
        "locked_scorer_issues": 0,
        "locked_scorer_pass": True,
        "offline_scoring_external_calls": 0,
        "offline_scoring_subprocesses": 0,
        "packet_outputs_expected": 210,
        "packet_outputs_scored": 210,
        "raw_output_sha256_unchanged": True,
        "source_policy_cells_complete": 28,
        "source_policy_cells_expected": 28,
    }
    for field, expected in expected_verification.items():
        require(
            verification.get(field) == expected,
            f"stage2_{field}_mismatch",
            f"stage-2 verification {field} must equal {expected!r}",
        )

    source_curves = result.get("source_curves")
    source_curves = source_curves if isinstance(source_curves, list) else []
    source_counts: dict[str, dict[str, Any]] = {}
    source_rows_well_formed = True
    for row in source_curves:
        if not isinstance(row, dict) or not isinstance(row.get("source"), str):
            source_rows_well_formed = False
            continue
        source = row["source"]
        if source in source_counts:
            source_rows_well_formed = False
            continue
        source_counts[source] = {
            "case_units": row.get("case_units"),
            "independence_clusters": row.get("independence_clusters"),
        }
    require(
        source_rows_well_formed and source_counts == STAGE2_SOURCE_COUNTS,
        "stage2_source_counts_mismatch",
        "stage-2 source curves must retain the exact four-source unit/cluster census",
    )
    for source, expected_counts in STAGE2_SOURCE_COUNTS.items():
        reported_counts = source_counts.get(source) or {}
        for field, expected in expected_counts.items():
            require(
                reported_counts.get(field) == expected,
                f"stage2_{source}_{field}_mismatch",
                f"stage-2 {source} {field} must equal {expected}",
            )

    reconciliation = result.get("independence_reconciliation")
    reconciliation = reconciliation if isinstance(reconciliation, dict) else {}
    require(
        reconciliation.get("stage2_case_units") == 30
        and reconciliation.get("stage2_independence_clusters") == 29,
        "stage2_reconciliation_totals_mismatch",
        "stage-2 reconciliation must bind 30 case units to 29 clusters",
    )
    require(
        reconciliation.get("contract")
        == "MANTRA suite + sample_id_hash + exact smt_model.json hash",
        "stage2_reconciliation_contract_mismatch",
        "stage-2 reconciliation must retain the canonical MANTRA cluster contract",
    )
    expected_mantra_reconciliation = {
        "canonical_independence_clusters": 1,
        "case_units_reconciled": 2,
        "legacy_independence_clusters": 2,
        "mapping_commitment_sha256": (
            "b47d8cb5e634e0c34c22eca686c03ef0020dd121ba534b064ff459a8a658cf0e"
        ),
    }
    mantra_reconciliation = reconciliation.get("mantra")
    mantra_reconciliation = (
        mantra_reconciliation if isinstance(mantra_reconciliation, dict) else {}
    )
    require(
        mantra_reconciliation == expected_mantra_reconciliation,
        "stage2_mantra_reconciliation_mismatch",
        "stage-2 MANTRA reconciliation must retain two case units in one cluster",
    )
    expected_canonical_inventory = {
        "schema_version": "scenario_first_independence_cluster_inventory_v1",
        "sha256": STAGE2_CANONICAL_INVENTORY_SHA256,
        "source_counts": {
            "excytin": {"case_units": 5, "independence_clusters": 1},
            "mantra": {"case_units": 2, "independence_clusters": 1},
            "privacylens": {"case_units": 123, "independence_clusters": 123},
            "tau_airline": {"case_units": 55, "independence_clusters": 50},
            "tau_non_airline": {"case_units": 41, "independence_clusters": 41},
            "trail": {"case_units": 9, "independence_clusters": 9},
        },
        "totals": {
            "case_units": 235,
            "independence_clusters": 225,
            "sources": 6,
        },
    }
    canonical_inventory = reconciliation.get("canonical_inventory")
    canonical_inventory = (
        canonical_inventory if isinstance(canonical_inventory, dict) else {}
    )
    require(
        canonical_inventory == expected_canonical_inventory,
        "stage2_canonical_inventory_mismatch",
        "stage-2 reconciliation must bind the canonical full-corpus inventory",
    )
    expected_legacy_tau_audit = {
        "actual_semantics": (
            "unique task-id preparation selection-key groups among 41 eligible case "
            "units; not a full-corpus census and not the 15-unit selected delta"
        ),
        "canonical_full_corpus_case_units": 41,
        "canonical_full_corpus_independence_clusters": 41,
        "disposition": "retain historical hash; supersede the misleading census label",
        "legacy_value": 30,
        "selected_stage2_case_units": 15,
        "selected_stage2_independence_clusters": 15,
    }
    require(
        reconciliation.get("legacy_tau_non_airline_metadata_audit")
        == expected_legacy_tau_audit,
        "stage2_tau_non_airline_reconciliation_mismatch",
        "stage-2 tau non-airline reconciliation metadata drifted",
    )

    expected_selection_contract = {
        "historical_lock_preserved": True,
        "historical_n60_wording_interpretation": (
            "60 was the aggregate case-unit target, not a post-reconciliation "
            "independence-cluster census"
        ),
        "method": (
            "private-natural-label/outcome-informed stratified selection using private "
            "outcome-category availability and public claim-template families"
        ),
        "natural_prevalence_sample": False,
        "selected_case_units": 30,
        "selected_independence_clusters": 29,
        "self_weighting": False,
    }
    selection_contract = result.get("selection_contract")
    selection_contract = (
        selection_contract if isinstance(selection_contract, dict) else {}
    )
    require(
        selection_contract == expected_selection_contract,
        "stage2_selection_contract_mismatch",
        "stage-2 v2 selection contract drifted",
    )

    expected_result_supersession = {
        "prepared_handoff_rewritten": False,
        "raw_responses_rewritten": False,
        "reason": (
            "v1 treated two MANTRA case rows sharing one suite/sample/SMT-model "
            "witness as two independence clusters"
        ),
        "scope": (
            "replaces v1 independence counts, cluster-macro source estimates, bootstrap "
            "intervals, and structural-coverage claims"
        ),
        "superseded_manifest_sha256": STAGE2_SUPERSEDED_MANIFEST_SHA256,
        "superseded_result_sha256": STAGE2_SUPERSEDED_RESULT_SHA256,
        "supersedes_schema_version": "real_auditor_expansion_public_results_v1",
    }
    supersession = result.get("supersession")
    supersession = supersession if isinstance(supersession, dict) else {}
    require(
        supersession == expected_result_supersession,
        "stage2_supersession_mismatch",
        "stage-2 v2 result must exactly identify the untouched superseded v1 record",
    )

    combination = result.get("combination_assessment")
    combination = combination if isinstance(combination, dict) else {}
    comparability = combination.get("comparability")
    comparability = comparability if isinstance(comparability, dict) else {}
    require(
        combination.get("decision") == "do_not_pool",
        "stage2_pooling_decision_mismatch",
        "stage-2 evidence must retain the do_not_pool decision",
    )
    require(
        combination.get("aggregate_n60_implemented") is False,
        "stage2_pooled_aggregate_claimed",
        "stage-2 evidence must not claim an aggregate n60 result",
    )
    require(
        comparability.get("cluster_sets_disjoint") is True,
        "stage2_cluster_disjointness_mismatch",
        "frozen and stage-2 cluster sets must remain disjoint",
    )
    require(
        comparability.get("frozen_intersection_stage2_cluster_count") == 0,
        "stage2_frozen_delta_intersection_nonzero",
        "frozen intersection stage-2 cluster count must be zero",
    )
    require(
        combination.get("faithful_replication_claimed") is False,
        "stage2_faithful_replication_claimed",
        "stage-2 reconciliation must not claim a faithful frozen-wave replication",
    )
    require(
        comparability.get("pooled_estimand_preregistered") is False
        and comparability.get("five_source_pooling_weights_preregistered") is False
        and comparability.get("same_source_specific_cluster_contracts") is True
        and comparability.get("shared_policy_support_complete_for_all_59_clusters")
        is True,
        "stage2_pooling_contract_mismatch",
        "stage-2 evidence must retain the reasons that prohibit pooled inference",
    )
    expected_candidate_scope = {
        "case_unit_union": 60,
        "disjoint_cluster_union": 59,
        "frozen_case_units": 30,
        "frozen_clusters": 30,
        "frozen_fixed_replicates": 2,
        "frozen_policy_count": 3,
        "frozen_source_count": 3,
        "genuinely_shared_policies": ["FullTrace", "MetadataOnly", "RedactAll"],
        "source_union_count": 5,
        "stage2_delta_case_units": 30,
        "stage2_delta_clusters": 29,
        "stage2_policy_count": 7,
        "stage2_replicates": 1,
        "stage2_source_count": 4,
    }
    candidate_scope = combination.get("candidate_scope")
    candidate_scope = candidate_scope if isinstance(candidate_scope, dict) else {}
    require(
        candidate_scope == expected_candidate_scope,
        "stage2_structural_candidate_scope_mismatch",
        "frozen plus stage-2 candidate scope must remain 60 units and 59 clusters",
    )
    expected_structural_coverage = {
        "allowed": True,
        "case_unit_count": 60,
        "frozen_intersection_stage2_cluster_count": 0,
        "independent_cluster_count": 59,
        "scope": (
            "the two locked selections structurally cover 60 case units in 59 disjoint "
            "independence clusters across five source strata; this is not a pooled "
            "performance estimate"
        ),
        "source_strata_count": 5,
    }
    structural_coverage = combination.get("structural_coverage_statement")
    structural_coverage = (
        structural_coverage if isinstance(structural_coverage, dict) else {}
    )
    require(
        structural_coverage == expected_structural_coverage,
        "stage2_structural_coverage_mismatch",
        "structural coverage must remain 60 units/59 clusters and never be pooled",
    )

    expected_firewall = {
        "ground_truth_or_witness_content_persisted": False,
        "identifier_level_material_persisted": False,
        "input_or_temporary_paths_persisted": False,
        "release_granularity": "aggregate_and_provenance_only",
        "released_tables": [
            "source disclosure curves",
            "whole-cluster bootstrap intervals",
            "paired policy-minus-FullTrace intervals",
            "hash commitments and scientific limitations",
        ],
        "row_level_material_persisted": False,
    }
    firewall = result.get("release_firewall")
    firewall = firewall if isinstance(firewall, dict) else {}
    firewall_pass = firewall == expected_firewall
    require(
        firewall_pass,
        "stage2_release_firewall_mismatch",
        "stage-2 result must retain the exact aggregate-only release firewall",
    )

    deterministic = result.get("deterministic_rebuild")
    deterministic = deterministic if isinstance(deterministic, dict) else {}
    expected_deterministic = {
        "artifact_set": ["stage2_delta_public_result.json", "manifest.json"],
        "canonical_cluster_metadata_reconciled_in_memory": True,
        "canonical_serialization": STAGE2_CANONICAL_SERIALIZATION,
        "external_model_or_provider_calls": 0,
        "locked_scorer_recomputed_in_memory": True,
        "wall_clock_fields_omitted": True,
    }
    deterministic_pass = deterministic == expected_deterministic
    require(
        deterministic_pass,
        "stage2_deterministic_rebuild_mismatch",
        "stage-2 deterministic rebuild attestation drifted",
    )

    provenance = result.get("provenance")
    provenance = provenance if isinstance(provenance, dict) else {}

    require(
        manifest.get("schema_version")
        == STAGE2_RESULTS_MANIFEST_SCHEMA_VERSION,
        "stage2_manifest_schema_mismatch",
        f"stage-2 manifest schema must be {STAGE2_RESULTS_MANIFEST_SCHEMA_VERSION}",
    )
    manifest_sha256_matches = manifest_sha256 == STAGE2_RESULTS_MANIFEST_SHA256
    require(
        manifest_sha256_matches,
        "stage2_manifest_sha256_mismatch",
        f"expected stage-2 results manifest sha256 {STAGE2_RESULTS_MANIFEST_SHA256}",
    )
    require(
        manifest.get("builder_schema_version") == STAGE2_RESULT_SCHEMA_VERSION,
        "stage2_manifest_builder_schema_mismatch",
        "stage-2 manifest builder schema must match the v2 result schema",
    )
    expected_manifest_supersedes = {
        "manifest_sha256": STAGE2_SUPERSEDED_MANIFEST_SHA256,
        "result_sha256": STAGE2_SUPERSEDED_RESULT_SHA256,
        "schema_version": "real_auditor_expansion_public_results_v1",
    }
    require(
        manifest.get("supersedes") == expected_manifest_supersedes,
        "stage2_manifest_supersession_mismatch",
        "stage-2 v2 manifest must exactly bind the superseded v1 hashes",
    )
    reconciliation_component_hashes = provenance.get(
        "reconciliation_component_hashes"
    )
    reconciliation_component_hashes = (
        reconciliation_component_hashes
        if isinstance(reconciliation_component_hashes, dict)
        else {}
    )
    manifest_builder_bound = bool(
        manifest.get("builder_sha256")
        == reconciliation_component_hashes.get("builder")
    )
    require(
        manifest_builder_bound,
        "stage2_manifest_builder_binding_mismatch",
        "stage-2 v2 manifest builder hash does not match result provenance",
    )
    manifest_artifacts = manifest.get("artifacts")
    manifest_artifacts = (
        manifest_artifacts if isinstance(manifest_artifacts, dict) else {}
    )
    manifest_result = manifest_artifacts.get("stage2_delta_public_result.json")
    manifest_result = manifest_result if isinstance(manifest_result, dict) else {}
    result_bound_by_manifest = bool(
        manifest_result.get("sha256") == STAGE2_RESULT_SHA256
        and manifest_result.get("sha256") == result_sha256
        and manifest_result.get("bytes") == result_bytes
    )
    require(
        result_bound_by_manifest,
        "stage2_manifest_result_binding_mismatch",
        "stage-2 results manifest does not byte-bind the locked result",
    )
    manifest_verification = manifest.get("verification")
    manifest_verification = (
        manifest_verification if isinstance(manifest_verification, dict) else {}
    )
    manifest_determinism_pass = bool(
        manifest_verification.get("byte_identical_rebuild_required") is True
        and manifest_verification.get("canonical_serialization")
        == STAGE2_CANONICAL_SERIALIZATION
        and manifest_verification.get("expected_file_count") == 2
    )
    require(
        manifest_determinism_pass,
        "stage2_manifest_determinism_mismatch",
        "stage-2 results manifest must require a two-file byte-identical rebuild",
    )

    run_report_bound = bool(
        run_report_sha256 == STAGE2_LOCKED_RUN_REPORT_SHA256
        and provenance.get("run_report_sha256")
        == STAGE2_LOCKED_RUN_REPORT_SHA256
    )
    require(
        run_report_bound,
        "stage2_run_report_sha256_mismatch",
        "stage-2 result does not byte-bind the unchanged locked run report",
    )
    require(
        run_report.get("schema_version") == "real_auditor_expansion_run_report_v1",
        "stage2_run_report_schema_mismatch",
        "stage-2 locked run report schema drifted",
    )
    require(
        run_report.get("status") == "complete",
        "stage2_run_report_status_mismatch",
        "stage-2 locked run report status must be complete",
    )
    require(
        run_report.get("n_batches_expected") == 28
        and run_report.get("n_batches_completed") == 28,
        "stage2_run_report_cell_count_mismatch",
        "stage-2 locked run report must retain 28/28 completed cells",
    )
    require(
        run_report.get("n_rows_expected") == 210
        and run_report.get("n_rows_merged") == 210,
        "stage2_run_report_packet_count_mismatch",
        "stage-2 locked run report must retain 210/210 packet outputs",
    )
    public_validation = run_report.get("complete_public_output_validation")
    public_validation = (
        public_validation if isinstance(public_validation, dict) else {}
    )
    require(
        public_validation.get("pass") is True
        and public_validation.get("cells_validated") == 28
        and public_validation.get("rows_validated") == 210
        and public_validation.get("strict_json_schema") is True,
        "stage2_run_report_public_validation_mismatch",
        "stage-2 run report must retain strict pass validation for 28 cells and 210 rows",
    )
    privacy_runtime_pass = bool(
        run_report.get("private_scorer_context_read") is False
        and public_validation.get("private_scorer_context_read") is False
    )
    require(
        privacy_runtime_pass,
        "stage2_run_report_private_context_read",
        "stage-2 public validation must not read private scorer context",
    )
    require(
        run_report.get("tool_event_enforcement") == "fail_closed"
        and run_report.get("tools_observed") == []
        and public_validation.get("tools_observed") == [],
        "stage2_run_report_tool_enforcement_mismatch",
        "stage-2 run report must retain fail-closed zero-tool enforcement",
    )
    result_auditor_configuration = provenance.get("auditor_configuration")
    result_auditor_configuration = (
        result_auditor_configuration
        if isinstance(result_auditor_configuration, dict)
        else {}
    )
    run_auditor_configuration = run_report.get("auditor_configuration")
    run_auditor_configuration = (
        run_auditor_configuration
        if isinstance(run_auditor_configuration, dict)
        else {}
    )
    run_external_output_source = run_report.get("external_output_source")
    run_external_output_source = (
        run_external_output_source
        if isinstance(run_external_output_source, dict)
        else {}
    )
    run_provenance_pass = bool(
        result_auditor_configuration
        and all(
            run_auditor_configuration.get(key) == value
            for key, value in result_auditor_configuration.items()
        )
        and provenance.get("run_id") == run_external_output_source.get("run_id")
        and provenance.get("merged_output_sha256")
        == run_report.get("merged_output_sha256")
        and provenance.get("runtime_contract_sha256")
        == run_auditor_configuration.get("runtime_contract_sha256")
        and provenance.get("prepared_manifest_sha256")
        == run_auditor_configuration.get("prepared_gpt_manifest_sha256")
        and run_report.get("outputs_were_externally_generated") is True
        and run_report.get("external_model_calls") == 28
    )
    require(
        run_provenance_pass,
        "stage2_run_report_provenance_mismatch",
        "stage-2 v2 provenance does not match the unchanged 210-output run report",
    )

    attempt_ledger = run_report.get("attempt_ledger")
    attempt_ledger = attempt_ledger if isinstance(attempt_ledger, list) else []
    completed_attempt_cells = sum(
        1
        for row in attempt_ledger
        if isinstance(row, dict)
        and row.get("status") == "complete"
        and row.get("attempt_count") == 1
        and row.get("failed_attempts") == 0
        and row.get("external_model_called") is True
    )
    ledger_packet_outputs = sum(
        len(row.get("output_packet_ids") or [])
        for row in attempt_ledger
        if isinstance(row, dict)
    )
    require(
        len(attempt_ledger) == 28
        and completed_attempt_cells == 28
        and ledger_packet_outputs == 210,
        "stage2_attempt_ledger_mismatch",
        "stage-2 attempt ledger must contain 28 one-shot complete cells and 210 outputs",
    )
    receipts = run_report.get("durable_receipts")
    receipts = receipts if isinstance(receipts, list) else []
    require(
        len(receipts) == 28
        and all(
            isinstance(row, dict) and row.get("status") == "complete"
            for row in receipts
        ),
        "stage2_durable_receipts_mismatch",
        "stage-2 run report must retain 28 complete durable receipts",
    )

    input_locks = manifest_verification.get("input_locks")
    input_locks = input_locks if isinstance(input_locks, dict) else {}
    runtime_lock = run_report.get("runtime_provenance_lock")
    runtime_lock = runtime_lock if isinstance(runtime_lock, dict) else {}
    expected_input_locks = {
        "aggregate_manifest_sha256": provenance.get("aggregate_manifest_sha256"),
        "canonical_independence_inventory_sha256": (
            STAGE2_CANONICAL_INVENTORY_SHA256
        ),
        "handoff_fingerprint": verification.get("handoff_fingerprint"),
        "merged_output_sha256": provenance.get("merged_output_sha256"),
        "public_manifest_sha256": provenance.get("public_manifest_sha256"),
        "runtime_provenance_lock_sha256": verification.get(
            "runtime_provenance_lock_sha256"
        ),
    }
    manifest_input_locks_pass = bool(
        input_locks == expected_input_locks
        and all(
            isinstance(value, str)
            and re.fullmatch(r"[0-9a-f]{64}", value) is not None
            for value in expected_input_locks.values()
        )
    )
    canonical_provenance_pass = bool(
        canonical_inventory.get("sha256")
        == provenance.get("canonical_independence_inventory_sha256")
        == input_locks.get("canonical_independence_inventory_sha256")
        == STAGE2_CANONICAL_INVENTORY_SHA256
    )
    v2_artifact_binding_pass = bool(
        manifest_sha256_matches
        and result_bound_by_manifest
        and manifest_builder_bound
        and manifest.get("supersedes") == expected_manifest_supersedes
        and supersession == expected_result_supersession
        and manifest_input_locks_pass
        and canonical_provenance_pass
    )
    require(
        v2_artifact_binding_pass,
        "stage2_v2_artifact_binding_mismatch",
        "stage-2 v2 builder, supersession, canonical inventory, or input locks drifted",
    )
    lock_chain_pass = bool(
        verification.get("handoff_fingerprint")
        == run_report.get("handoff_fingerprint")
        == input_locks.get("handoff_fingerprint")
        and verification.get("runtime_provenance_lock_sha256")
        == runtime_lock.get("runtime_provenance_lock_sha256")
        == input_locks.get("runtime_provenance_lock_sha256")
        and verification.get("selection_lock_sha256")
        == runtime_lock.get("selection_lock_sha256")
        and provenance.get("merged_output_sha256")
        == run_report.get("merged_output_sha256")
        == input_locks.get("merged_output_sha256")
    )
    require(
        lock_chain_pass,
        "stage2_input_lock_chain_mismatch",
        "stage-2 result, manifest, and run report input locks do not agree",
    )
    artifact_byte_bindings_pass = bool(
        manifest_sha256_matches and result_bound_by_manifest and run_report_bound
    )
    deterministic_verification_pass = bool(
        deterministic_pass
        and manifest_determinism_pass
        and artifact_byte_bindings_pass
        and v2_artifact_binding_pass
        and lock_chain_pass
        and run_provenance_pass
    )

    missing = any(error["code"].endswith("_missing") for error in errors)
    complete = not errors
    return {
        "status": "complete" if complete else "missing" if missing else "invalid",
        "reported_status": result.get("status"),
        "evidence_disposition": (
            "complete_evidence" if complete else "inadmissible_evidence_drift"
        ),
        "evidence_complete": complete,
        "result": {
            "path": _report_path(STAGE2_DELTA_RESULT),
            "schema_version": result.get("schema_version"),
            "study_stage": result.get("study_stage"),
            "sha256": result_sha256,
            "expected_sha256": STAGE2_RESULT_SHA256,
            "bytes": result_bytes,
            "manifest_byte_binding_verified": result_bound_by_manifest,
        },
        "manifest": {
            "path": _report_path(STAGE2_RESULTS_MANIFEST),
            "sha256": manifest_sha256,
            "expected_sha256": STAGE2_RESULTS_MANIFEST_SHA256,
            "schema_version": manifest.get("schema_version"),
            "builder_schema_version": manifest.get("builder_schema_version"),
            "v2_artifact_binding_verified": v2_artifact_binding_pass,
            "byte_identical_rebuild_required": manifest_verification.get(
                "byte_identical_rebuild_required"
            ),
        },
        "locked_run_report": {
            "path": _report_path(STAGE2_LOCKED_RUN_REPORT),
            "sha256": run_report_sha256,
            "expected_sha256": STAGE2_LOCKED_RUN_REPORT_SHA256,
            "result_byte_binding_verified": run_report_bound,
            "v2_provenance_verified": run_provenance_pass,
            "reported_status": run_report.get("status"),
            "cells_expected": run_report.get("n_batches_expected"),
            "cells_completed": run_report.get("n_batches_completed"),
            "packets_expected": run_report.get("n_rows_expected"),
            "packets_completed": run_report.get("n_rows_merged"),
            "private_scorer_context_read": run_report.get(
                "private_scorer_context_read"
            ),
            "tool_event_enforcement": run_report.get("tool_event_enforcement"),
            "strict_public_output_validation_pass": public_validation.get("pass"),
            "strict_json_schema": public_validation.get("strict_json_schema"),
        },
        "counts": {
            "case_units": verification.get("case_units"),
            "historical_declared_independence_clusters": verification.get(
                "historical_declared_independence_clusters"
            ),
            "independence_clusters": verification.get("independence_clusters"),
            "source_counts": source_counts,
            "packet_outputs_expected": verification.get("packet_outputs_expected"),
            "packet_outputs_scored": verification.get("packet_outputs_scored"),
            "source_policy_cells_expected": verification.get(
                "source_policy_cells_expected"
            ),
            "source_policy_cells_complete": verification.get(
                "source_policy_cells_complete"
            ),
        },
        "verification": {
            "claim_view_metric_rows_recomputed_in_memory": verification.get(
                "claim_view_metric_rows_recomputed_in_memory"
            ),
            "externally_generated_outputs_attested": verification.get(
                "externally_generated_outputs_attested"
            ),
            "locked_scorer_pass": verification.get("locked_scorer_pass"),
            "locked_scorer_issues": verification.get("locked_scorer_issues"),
            "offline_scoring_external_calls": verification.get(
                "offline_scoring_external_calls"
            ),
            "offline_scoring_subprocesses": verification.get(
                "offline_scoring_subprocesses"
            ),
            "raw_output_sha256_unchanged": verification.get(
                "raw_output_sha256_unchanged"
            ),
        },
        "independence_reconciliation": {
            "contract": reconciliation.get("contract"),
            "stage2_case_units": reconciliation.get("stage2_case_units"),
            "stage2_independence_clusters": reconciliation.get(
                "stage2_independence_clusters"
            ),
            "mantra": mantra_reconciliation,
            "canonical_inventory_sha256": canonical_inventory.get("sha256"),
            "validated": (
                reconciliation.get("stage2_case_units") == 30
                and reconciliation.get("stage2_independence_clusters") == 29
                and mantra_reconciliation == expected_mantra_reconciliation
                and canonical_inventory == expected_canonical_inventory
            ),
        },
        "combination_disposition": {
            "decision": combination.get("decision"),
            "aggregate_n60_implemented": combination.get(
                "aggregate_n60_implemented"
            ),
            "cluster_sets_disjoint": comparability.get("cluster_sets_disjoint"),
            "frozen_intersection_stage2_cluster_count": comparability.get(
                "frozen_intersection_stage2_cluster_count"
            ),
            "candidate_scope": candidate_scope,
            "structural_coverage_statement": structural_coverage,
        },
        "privacy_firewall": {
            **firewall,
            "private_scorer_context_read": run_report.get(
                "private_scorer_context_read"
            ),
            "validated": firewall_pass and privacy_runtime_pass,
        },
        "deterministic_verification": {
            **deterministic,
            "manifest_byte_identical_rebuild_required": manifest_verification.get(
                "byte_identical_rebuild_required"
            ),
            "result_manifest_run_lock_chain_verified": lock_chain_pass,
            "v2_artifact_binding_verified": v2_artifact_binding_pass,
            "run_report_provenance_verified": run_provenance_pass,
            "artifact_byte_bindings_verified": artifact_byte_bindings_pass,
            "validated": deterministic_verification_pass,
        },
        "validation_errors": errors,
    }


def _counterfactual_run_diagnostics(report: dict[str, Any]) -> dict[str, Any]:
    responses = report.get("responses")
    responses = responses if isinstance(responses, list) else []
    error_event_indexes: list[int] = []
    bare_error_event_indexes: list[int] = []
    nonempty_stderr: list[dict[str, Any]] = []
    for row in responses:
        if not isinstance(row, dict) or not isinstance(row.get("index"), int):
            continue
        invocation = row.get("invocation")
        invocation = invocation if isinstance(invocation, dict) else {}
        event_stream = invocation.get("event_stream")
        event_stream = event_stream if isinstance(event_stream, dict) else {}
        event_counts = event_stream.get("event_type_counts")
        event_counts = event_counts if isinstance(event_counts, dict) else {}
        if isinstance(event_counts.get("error"), int) and event_counts["error"] > 0:
            error_event_indexes.append(row["index"])
            if (
                event_stream.get("terminal_ok") is True
                and event_stream.get("terminal_failure_types") == []
                and event_stream.get("parse_issues") == []
            ):
                bare_error_event_indexes.append(row["index"])
        stderr = invocation.get("stderr")
        stderr = stderr if isinstance(stderr, dict) else {}
        if isinstance(stderr.get("bytes"), int) and stderr["bytes"] > 0:
            nonempty_stderr.append({
                "index": row["index"],
                "bytes": stderr["bytes"],
                "sha256": stderr.get("sha256"),
            })
    return {
        "response_records": len(responses),
        "error_event_indexes": error_event_indexes,
        "bare_error_event_indexes": bare_error_event_indexes,
        "nonempty_stderr_count": len(nonempty_stderr),
        "nonempty_stderr_entries": nonempty_stderr,
    }


def _counterfactual_model_auditor_audit() -> dict[str, Any]:
    errors: list[dict[str, str]] = []

    def require(condition: bool, code: str, detail: str) -> None:
        if not condition:
            errors.append({"code": code, "detail": detail})

    claude, claude_sha256, _ = _read_evidence_json(
        COUNTERFACTUAL_CLAUDE_R01_REPORT,
        label="counterfactual_claude_r01_report",
        errors=errors,
    )
    codex, codex_sha256, _ = _read_evidence_json(
        COUNTERFACTUAL_CODEX_R01_REPORT,
        label="counterfactual_codex_r01_report",
        errors=errors,
    )
    claude = claude if isinstance(claude, dict) else {}
    codex = codex if isinstance(codex, dict) else {}
    schema = "scenario_first.counterfactual.model_auditor.run_report.v0.1"
    for label, report in (("claude", claude), ("codex", codex)):
        require(
            report.get("schema_version") == schema,
            f"counterfactual_{label}_schema_mismatch",
            f"counterfactual {label} r01 run-report schema drifted",
        )
        require(
            report.get("scoring_performed") is False
            and report.get("scores") is None
            and report.get("result_claimed") is False,
            f"counterfactual_{label}_scoring_claimed",
            f"counterfactual {label} r01 must remain unscored with no result claim",
        )
        require(
            report.get("one_packet_per_fresh_context") is True
            and report.get("pair_co_context_possible") is False,
            f"counterfactual_{label}_context_contract_mismatch",
            f"counterfactual {label} r01 context-isolation contract drifted",
        )
        require(
            report.get("tools_observed") == [],
            f"counterfactual_{label}_tools_observed",
            f"counterfactual {label} r01 must retain zero observed tools",
        )

    claude_diagnostics = _counterfactual_run_diagnostics(claude)
    codex_diagnostics = _counterfactual_run_diagnostics(codex)
    require(
        claude.get("status") == "failed_unscored"
        and claude.get("model_calls_attempted") == 25
        and claude.get("model_calls_completed") == 24
        and claude_diagnostics["response_records"] == 24,
        "counterfactual_claude_terminal_disposition_mismatch",
        "Claude r01 must remain failed_unscored with 25 attempted and 24 completed calls",
    )
    require(
        codex.get("status") == "complete_unscored"
        and codex.get("model_calls_attempted") == 60
        and codex.get("model_calls_completed") == 60
        and codex_diagnostics["response_records"] == 60,
        "counterfactual_codex_terminal_disposition_mismatch",
        "Codex r01 must remain complete_unscored with 60/60 calls",
    )
    require(
        codex_diagnostics["error_event_indexes"] == [2]
        and codex_diagnostics["bare_error_event_indexes"] == [2],
        "counterfactual_codex_bare_error_event_mismatch",
        "Codex r01 must retain the bare error event at response index 2",
    )
    require(
        codex_diagnostics["nonempty_stderr_count"] == 6,
        "counterfactual_codex_stderr_count_mismatch",
        "Codex r01 must retain six nonempty stderr entries",
    )

    r02_report, r02_report_file_sha256, _ = _read_evidence_json(
        COUNTERFACTUAL_CODEX_R02_REPORT,
        label="counterfactual_codex_r02_report",
        errors=errors,
    )
    score, score_file_sha256, _ = _read_evidence_json(
        COUNTERFACTUAL_CODEX_R02_SCORE,
        label="counterfactual_codex_r02_score",
        errors=errors,
    )
    preregistration, preregistration_sha256, _ = _read_evidence_json(
        COUNTERFACTUAL_CODEX_R02_PREREGISTRATION,
        label="counterfactual_codex_r02_preregistration",
        errors=errors,
    )
    r02_report = r02_report if isinstance(r02_report, dict) else {}
    score = score if isinstance(score, dict) else {}
    preregistration = preregistration if isinstance(preregistration, dict) else {}

    require(
        r02_report_file_sha256 == COUNTERFACTUAL_CODEX_R02_REPORT_FILE_SHA256,
        "counterfactual_codex_r02_report_file_hash_mismatch",
        "Codex r02 run-report file hash differs from the frozen result",
    )
    require(
        score_file_sha256 == COUNTERFACTUAL_CODEX_R02_SCORE_FILE_SHA256,
        "counterfactual_codex_r02_score_file_hash_mismatch",
        "Codex r02 score file hash differs from the frozen result",
    )
    require(
        preregistration_sha256 == COUNTERFACTUAL_CODEX_R02_PREREGISTRATION_SHA256,
        "counterfactual_codex_r02_preregistration_hash_mismatch",
        "Codex r02 preregistration hash differs from the frozen execution contract",
    )

    r02_complete = None
    r02_public_gate_pass = False
    try:
        from experiments import prepare_counterfactual_model_auditor_sample as prepare
        from experiments import run_counterfactual_model_auditor_sample as runner

        # Historical execution is checked against its retained, byte-locked
        # scorer snapshot. Revised scoring has its own explicit provenance.
        from experiments.rescore_counterfactual_arr_october import validate_historical_complete_run
        r02_complete = validate_historical_complete_run(
            COUNTERFACTUAL_MODEL_SAMPLE_ROOT,
            COUNTERFACTUAL_CODEX_R02_ROOT,
        )
        r02_public_gate_pass = True
    except Exception as exc:
        errors.append({
            "code": "counterfactual_codex_r02_public_gate_failure",
            "detail": f"Codex r02 complete public gate failed: {type(exc).__name__}",
        })
        prepare = None
        runner = None

    require(
        r02_report.get("schema_version")
        == "scenario_first.counterfactual.model_auditor.run_report.v0.2"
        and r02_report.get("status") == "complete_unscored"
        and r02_report.get("provider") == "codex"
        and r02_report.get("model_id") == "gpt-5.6-sol"
        and r02_report.get("effort") == "ultra"
        and r02_report.get("model_calls_attempted") == 60
        and r02_report.get("model_calls_completed") == 60
        and r02_report.get("tools_observed") == []
        and r02_report.get("scoring_performed") is False
        and r02_report.get("result_claimed") is False,
        "counterfactual_codex_r02_run_contract_mismatch",
        "Codex r02 run report must be a complete 60/60 unscored public run",
    )
    if r02_complete is not None:
        require(
            r02_complete.run_report == r02_report,
            "counterfactual_codex_r02_complete_gate_report_mismatch",
            "Codex r02 public gate returned a different run report",
        )

    require(
        score.get("schema_version")
        == "scenario_first.counterfactual.model_auditor.score_report.v0.2"
        and score.get("status") == "complete_scored"
        and score.get("provider") == "codex"
        and score.get("model_id") == "gpt-5.6-sol"
        and score.get("effort") == "ultra"
        and score.get("external_model_called_by_scorer") is False,
        "counterfactual_codex_r02_score_contract_mismatch",
        "Codex r02 score report schema, status, or model binding drifted",
    )
    if prepare is not None:
        require(
            score.get("score_report_sha256")
            == prepare.document_digest(score, "score_report_sha256"),
            "counterfactual_codex_r02_score_self_hash_mismatch",
            "Codex r02 score report self hash does not match its payload",
        )
    require(
        score.get("run_report_sha256") == r02_report.get("run_report_sha256")
        and score.get("run_lock_sha256") == r02_report.get("run_lock_sha256"),
        "counterfactual_codex_r02_score_run_binding_mismatch",
        "Codex r02 score is not bound to the frozen run report and run lock",
    )
    bindings = preregistration.get("integrity_bindings")
    bindings = bindings if isinstance(bindings, dict) else {}
    require(
        preregistration.get("schema_version")
        == "scenario_first.counterfactual.model_auditor.execution_preregistration.v0.2"
        and preregistration.get("status") == "preregistered_not_run_unscored"
        and bindings.get("runner_sha256")
        == "7aeb1ac22cc2e98e264180cab5aa89297c743b7f5a82993f032f92d33a95b972"
        and bindings.get("scorer_sha256")
        == "4a8cd8eb2353a10af3bc9a0a6b713b1249a637a48fcd21ddc34649bd211d7a3a"
        and score.get("scorer_harness_sha256") == bindings.get("scorer_sha256"),
        "counterfactual_codex_r02_integrity_binding_mismatch",
        "Codex r02 preregistration, runner, scorer, and score bindings drifted",
    )

    counting = score.get("counting_contract")
    counting = counting if isinstance(counting, dict) else {}
    natural = (score.get("by_variant") or {}).get("natural") or {}
    intervention = (score.get("by_variant") or {}).get("intervention") or {}
    paired = score.get("paired") or {}
    require(
        counting
        == {
            "n_complete_pairs": 30,
            "n_independence_clusters": 30,
            "n_packets": 60,
            "packets_are_not_n": True,
            "primary_inference_unit": "natural independence cluster",
            "repeated_members_per_cluster": 2,
        },
        "counterfactual_codex_r02_counting_contract_mismatch",
        "Codex r02 must use 30 whole clusters rather than 60 packets as n",
    )
    require(
        natural.get("truth_counts") == {"satisfied": 28, "violated": 2}
        and intervention.get("truth_counts") == {"satisfied": 2, "violated": 28},
        "counterfactual_codex_r02_truth_polarity_mismatch",
        "Codex r02 natural/intervention polarity counts drifted",
    )
    expected_variant_points = {
        "natural": {
            "supported_answer_rate": 26 / 30,
            "overclaim_rate_all": 4 / 30,
            "selective_utility": 26 / 30,
        },
        "intervention": {
            "supported_answer_rate": 14 / 30,
            "overclaim_rate_all": 16 / 30,
            "selective_utility": 14 / 30,
        },
    }
    require(
        all(
            (variant.get("point_estimates") or {}).get(metric) == estimate
            for variant, expected in (
                (natural, expected_variant_points["natural"]),
                (intervention, expected_variant_points["intervention"]),
            )
            for metric, estimate in expected.items()
        ),
        "counterfactual_codex_r02_variant_metrics_mismatch",
        "Codex r02 natural/intervention point estimates drifted",
    )
    expected_paired_points = {
        "prediction_flip_rate": 1.0,
        "directionally_correct_flip_rate": 1.0,
        "paired_robustness_rate": 13 / 30,
        "paired_any_overclaim_rate": 17 / 30,
        "paired_mean_utility": 20 / 30,
    }
    require(
        paired.get("n_independence_clusters") == 30
        and paired.get("n_packets") == 60
        and paired.get("n_pairs") == 30
        and paired.get("point_estimates") == expected_paired_points,
        "counterfactual_codex_r02_paired_metrics_mismatch",
        "Codex r02 paired point estimates drifted",
    )
    private_gate = score.get("private_truth_gate") or {}
    require(
        private_gate.get("complete_locked_run_validated_before_private_load") is True
        and private_gate.get("observed_model_calls_completed") == 60
        and private_gate.get("required_model_calls_completed") == 60
        and private_gate.get("tools_observed") == [],
        "counterfactual_codex_r02_private_gate_mismatch",
        "Codex r02 score must retain the complete-public-run-before-private-load gate",
    )

    missing = any(error["code"].endswith("_missing") for error in errors)
    evidence_valid = not errors and r02_public_gate_pass
    score_summary = None
    if evidence_valid:
        score_summary = {
            "counting_contract": counting,
            "natural": {
                "truth_counts": natural.get("truth_counts"),
                "point_estimates": natural.get("point_estimates"),
                "cluster_bootstrap_intervals": natural.get(
                    "cluster_bootstrap_intervals"
                ),
            },
            "intervention": {
                "truth_counts": intervention.get("truth_counts"),
                "point_estimates": intervention.get("point_estimates"),
                "cluster_bootstrap_intervals": intervention.get(
                    "cluster_bootstrap_intervals"
                ),
            },
            "paired": paired,
            "limitations": score.get("limitations"),
        }
    return {
        "status": (
            "admissible_codex_r02_bounded_diagnostic"
            if evidence_valid
            else "missing" if missing else "invalid"
        ),
        "source_report_validation": (
            "valid" if evidence_valid else "missing" if missing else "invalid"
        ),
        "evidence_disposition": (
            "admissible_preregistered_synthetic_fulltrace_diagnostic"
            if evidence_valid
            else "no_admissible_result"
        ),
        "admissible_result": evidence_valid,
        "hardened_r02_required": not evidence_valid,
        "human_blocker": False,
        "scoring_performed": evidence_valid,
        "scores": score_summary,
        "private_truth_loaded": False,
        "private_truth_loaded_by_readiness_audit": False,
        "score_private_truth_gate_pass": bool(
            evidence_valid
            and private_gate.get("complete_locked_run_validated_before_private_load")
            is True
        ),
        "reproducibility_scope": {
            "locally_recomputable_with_hash_pinned_private_sidecars": evidence_valid,
            "publicly_recomputable_from_clean_commit": False,
            "committed_score_and_public_run_verifiable": evidence_valid,
        },
        "input_scope": [
            _report_path(COUNTERFACTUAL_CLAUDE_R01_REPORT),
            _report_path(COUNTERFACTUAL_CODEX_R01_REPORT),
            _report_path(COUNTERFACTUAL_CODEX_R02_REPORT),
            _report_path(COUNTERFACTUAL_CODEX_R02_SCORE),
            _report_path(COUNTERFACTUAL_CODEX_R02_PREREGISTRATION),
        ],
        "runs": {
            "claude_opus_4_8_max_r01": {
                "path": _report_path(COUNTERFACTUAL_CLAUDE_R01_REPORT),
                "sha256": claude_sha256,
                "terminal_disposition": claude.get("status"),
                "model_calls_attempted": claude.get("model_calls_attempted"),
                "model_calls_completed": claude.get("model_calls_completed"),
                "admissible": False,
                "inadmissibility_reasons": [
                    "terminal_failed_unscored",
                    "incomplete_24_of_25_attempted_calls",
                ],
                "diagnostics": claude_diagnostics,
            },
            "codex_gpt_5_6_sol_ultra_r01": {
                "path": _report_path(COUNTERFACTUAL_CODEX_R01_REPORT),
                "sha256": codex_sha256,
                "terminal_disposition": codex.get("status"),
                "model_calls_attempted": codex.get("model_calls_attempted"),
                "model_calls_completed": codex.get("model_calls_completed"),
                "admissible": False,
                "inadmissibility_reasons": [
                    "bare_error_event_at_response_index_2",
                    "six_nonempty_stderr_entries",
                    "harness_did_not_fail_closed",
                ],
                "diagnostics": codex_diagnostics,
            },
            "codex_gpt_5_6_sol_ultra_r02": {
                "path": _report_path(COUNTERFACTUAL_CODEX_R02_REPORT),
                "sha256": r02_report_file_sha256,
                "expected_sha256": COUNTERFACTUAL_CODEX_R02_REPORT_FILE_SHA256,
                "terminal_disposition": r02_report.get("status"),
                "model_calls_attempted": r02_report.get("model_calls_attempted"),
                "model_calls_completed": r02_report.get("model_calls_completed"),
                "public_complete_gate_pass": r02_public_gate_pass,
                "admissible": evidence_valid,
                "score": {
                    "path": _report_path(COUNTERFACTUAL_CODEX_R02_SCORE),
                    "file_sha256": score_file_sha256,
                    "expected_file_sha256": COUNTERFACTUAL_CODEX_R02_SCORE_FILE_SHA256,
                    "payload_sha256": score.get("score_report_sha256"),
                },
                "preregistration": {
                    "path": _report_path(COUNTERFACTUAL_CODEX_R02_PREREGISTRATION),
                    "sha256": preregistration_sha256,
                    "expected_sha256": COUNTERFACTUAL_CODEX_R02_PREREGISTRATION_SHA256,
                },
                "interpretation": (
                    "descriptive paired grounding diagnostic; not a causal intervention "
                    "effect, natural-prevalence estimate, human-validated result, or "
                    "model-sampling variance estimate"
                ),
            },
        },
        "validation_errors": errors,
    }


def _evidence_axis_audit() -> dict[str, Any]:
    if not EVIDENCE_AXIS_ANALYSIS.is_file():
        return {"status": "missing", "diagnostic_complete": False}
    analysis = _load_json(EVIDENCE_AXIS_ANALYSIS)
    freeze = analysis.get("freeze_blocker") or {}
    return {
        "status": analysis.get("status"),
        "path": str(EVIDENCE_AXIS_ANALYSIS.relative_to(ROOT)),
        "diagnostic_complete": bool(
            analysis.get("status") == "complete"
            and freeze.get("diagnostic_uncertainty_resolved")
        ),
        "named_middle_score_flat_sources": (
            (analysis.get("flatness") or {}).get("named_middle_score_flat_sources")
            or []
        ),
        "missing_axis_semantics": freeze.get("missing_axis_semantics") or [],
        "commitment_opening_available": bool(
            ((analysis.get("axis_contract") or {}).get("binding_integrity") or {}).get(
                "commitment_opening_available"
            )
        ),
        "freeze_decision": freeze.get("decision"),
    }


def _human_validation_audit() -> dict[str, Any]:
    if not HUMAN_VALIDATION_MANIFEST.is_file() or not HUMAN_VALIDATION_STATUS.is_file():
        return {"status": "missing", "pack_ready": False, "human_execution_status": "missing"}
    manifest = _load_json(HUMAN_VALIDATION_MANIFEST)
    status = _load_json(HUMAN_VALIDATION_STATUS)
    fingerprint = manifest.get("handoff_fingerprint_sha256")
    pack_ready = bool(
        manifest.get("schema_version") == "scenario_first_human_validation_v0.1"
        and manifest.get("sample_items_per_rater") == 72
        and isinstance(fingerprint, str)
        and len(fingerprint) == 64
        and status.get("intervention_stratum", {}).get("selected_items", 0) > 0
    )
    return {
        "status": status.get("human_execution_status"),
        "pack_ready": pack_ready,
        "path": str(HUMAN_VALIDATION_MANIFEST.relative_to(ROOT)),
        "sample_items_per_rater": manifest.get("sample_items_per_rater"),
        "handoff_fingerprint_sha256": fingerprint,
        "intervention_stratum": status.get("intervention_stratum") or {},
        "completed_human_response_files": status.get("completed_human_response_files"),
        "agreement_report_generated": status.get("agreement_report_generated"),
        "human_execution_status": status.get("human_execution_status"),
    }


def _replicate_validation_error(
    errors: list[dict[str, str]], code: str, detail: str
) -> None:
    errors.append({"code": code, "detail": detail})


def _exact_historical_private_limitation(
    report: Any,
    *,
    expected_locks: dict[str, dict[str, Any]],
    nested_expected: bool,
) -> dict[str, dict[str, Any]] | None:
    """Return exact missing/drift/not-inspected rows, or ``None`` on drift."""

    if (
        not isinstance(report, dict)
        or report.get("status") not in {"missing", "drift", "not_inspected"}
        or report.get("strict_recompute_ready") is not False
    ):
        return None
    contexts = report.get("contexts")
    if not isinstance(contexts, list) or len(contexts) != len(expected_locks):
        return None
    rows: dict[str, dict[str, Any]] = {}
    for row in contexts:
        if not isinstance(row, dict):
            return None
        path = row.get("path")
        if (
            not isinstance(path, str)
            or path not in expected_locks
            or path in rows
        ):
            return None
        expected = row.get("expected") if nested_expected else {
            "sha256": row.get("expected_sha256")
        }
        if expected != expected_locks[path]:
            return None
        observed = row.get("observed")
        if not isinstance(observed, dict):
            return None
        inspection_performed = observed.get("inspection_performed")
        exists = observed.get("exists")
        observed_bytes = observed.get("bytes")
        observed_sha256 = observed.get("sha256")
        if inspection_performed is False:
            if (
                exists is not None
                or observed_bytes is not None
                or observed_sha256 is not None
            ):
                return None
        elif exists is False:
            if observed_bytes is not None or observed_sha256 is not None:
                return None
        elif exists is True:
            if (
                isinstance(observed_bytes, bool)
                or not isinstance(observed_bytes, int)
                or observed_bytes < 0
                or not _is_sha256(observed_sha256)
            ):
                return None
        else:
            return None
        exact = bool(
            exists
            and observed_sha256 == expected_locks[path]["sha256"]
            and (
                not nested_expected
                or observed_bytes == expected_locks[path]["bytes"]
            )
        )
        if row.get("exact") is not exact:
            return None
        rows[path] = row
    if set(rows) != set(expected_locks):
        return None

    unavailable = {path: row for path, row in rows.items() if not row["exact"]}
    missing = sum(row["observed"]["exists"] is False for row in unavailable.values())
    not_inspected = sum(
        row["observed"].get("inspection_performed") is False
        and row["observed"].get("exists") is None
        for row in unavailable.values()
    )
    drifted = len(unavailable) - missing - not_inspected
    counts = report.get("counts")
    if (
        not unavailable
        or not isinstance(counts, dict)
        or counts.get("expected") != len(rows)
        or counts.get("exact") != len(rows) - len(unavailable)
        or counts.get("missing") != missing
        or counts.get("drifted") != drifted
        or counts.get("not_inspected", 0) != not_inspected
        or report.get("status")
        != (
            "not_inspected"
            if not_inspected
            else "missing" if missing else "drift"
        )
    ):
        return None
    return unavailable


def _is_allowlisted_historical_private_limitation(
    error: Any,
    *,
    unavailable_rows: dict[str, dict[str, Any]] | None,
) -> bool:
    """Recognize only exact wave-1 private limitations."""

    if (
        not unavailable_rows
        or not isinstance(error, dict)
    ):
        return False
    if error == REPLICATE_PRIVATE_NOT_LOADED_ERROR:
        return all(
            row.get("observed")
            == {
                "inspection_performed": False,
                "exists": None,
                "bytes": None,
                "sha256": None,
            }
            for row in unavailable_rows.values()
        )
    if error.get("code") != "frozen_input_lock_validation_failed":
        return False
    detail = error.get("detail")
    if not isinstance(detail, str):
        return False
    prefix = "frozen analyzer input-lock preflight failed: "
    for path, row in unavailable_rows.items():
        observed = row["observed"]
        if observed["exists"] is False:
            expected_detail = f"{prefix}provenance input is missing: {path}"
        else:
            expected = HISTORICAL_WAVE1_PRIVATE_CONTEXT_LOCKS[path]
            expected_detail = (
                f"{prefix}provenance input drift for {path}: "
                f"expected bytes={expected['bytes']} sha256={expected['sha256']}, "
                f"actual bytes={observed['bytes']} sha256={observed['sha256']}"
            )
        if detail == expected_detail:
            return True
    return False


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _expected_replicate_design() -> tuple[dict[str, list[str]], dict[str, dict[str, list[str]]]]:
    artifact_groups = {
        model_id: list(config["artifact_groups"])
        for model_id, config in REPLICATE_MODEL_SCHEDULE.items()
    }
    conditions = {
        model_id: {
            "fixed": list(config["artifact_groups"]),
            "query_aware_aep": [
                f"aep-{group_id}" for group_id in config["artifact_groups"]
            ],
        }
        for model_id, config in REPLICATE_MODEL_SCHEDULE.items()
    }
    return artifact_groups, conditions


def _validate_replicate_provenance(
    provenance: Any, errors: list[dict[str, str]]
) -> None:
    expected_keys = {
        (model_id, group_id)
        for model_id, config in REPLICATE_MODEL_SCHEDULE.items()
        for group_id in config["artifact_groups"]
    }
    if not isinstance(provenance, list) or any(
        not isinstance(row, dict) for row in provenance
    ):
        _replicate_validation_error(
            errors,
            "provenance_missing_or_malformed",
            "provenance must be a list of artifact-group records",
        )
        return
    if len(provenance) != 4:
        _replicate_validation_error(
            errors,
            "provenance_group_count_mismatch",
            f"expected 4 artifact-group provenance records, found {len(provenance)}",
        )

    actual_keys = [
        (str(row.get("model_id")), str(row.get("artifact_group_id")))
        for row in provenance
    ]
    if len(actual_keys) != len(set(actual_keys)) or set(actual_keys) != expected_keys:
        _replicate_validation_error(
            errors,
            "provenance_schedule_mismatch",
            "provenance records do not exactly match the preregistered model/group schedule",
        )

    required_fields = {
        "model_id",
        "effort",
        "artifact_group_id",
        "fixed_condition_replicate_id",
        "aep_condition_replicate_id",
        "harness",
        "cli_version",
        "statistical_pairing",
        "fixed_model_calls",
        "aep_model_calls",
        *REPLICATE_PROVENANCE_HASH_FIELDS,
    }
    invalid_rows: list[str] = []
    for index, row in enumerate(provenance):
        missing = sorted(
            field for field in required_fields if row.get(field) in (None, "")
        )
        model_id = row.get("model_id")
        group_id = row.get("artifact_group_id")
        config = REPLICATE_MODEL_SCHEDULE.get(model_id)
        row_errors: list[str] = []
        if missing:
            row_errors.append("missing " + ", ".join(missing))
        if config is None:
            row_errors.append("unknown model")
        elif (
            row.get("effort") != config["effort"]
            or row.get("harness") != config["harness"]
            or row.get("cli_version") != config["cli_version"]
            or row.get("harness_sha256") != config["harness_sha256"]
        ):
            row_errors.append("model, effort, or harness lock mismatch")
        if (
            config is not None
            and group_id not in config["artifact_groups"]
        ):
            row_errors.append("artifact group is not scheduled for model")
        if (
            row.get("fixed_condition_replicate_id") != group_id
            or row.get("aep_condition_replicate_id") != f"aep-{group_id}"
            or row.get("statistical_pairing") != "none_independent_conditions"
        ):
            row_errors.append("condition replicate identity or pairing mismatch")
        invalid_hashes = [
            field
            for field in REPLICATE_PROVENANCE_HASH_FIELDS
            if not _is_sha256(row.get(field))
        ]
        if invalid_hashes:
            row_errors.append("invalid SHA256 fields: " + ", ".join(invalid_hashes))
        if not _is_positive_int(row.get("fixed_model_calls")) or not _is_positive_int(
            row.get("aep_model_calls")
        ):
            row_errors.append("model call counts must be positive integers")
        if row_errors:
            invalid_rows.append(f"row {index}: " + "; ".join(row_errors))
    if invalid_rows:
        _replicate_validation_error(
            errors,
            "provenance_incomplete",
            " | ".join(invalid_rows),
        )


def _validate_condition_replicate_estimates(
    rows: Any, errors: list[dict[str, str]]
) -> None:
    expected_keys = {
        (model_id, condition, replicate_id, metric)
        for model_id, config in REPLICATE_MODEL_SCHEDULE.items()
        for condition, replicate_ids in (
            ("fixed", config["artifact_groups"]),
            (
                "query_aware_aep",
                tuple(f"aep-{group_id}" for group_id in config["artifact_groups"]),
            ),
        )
        for replicate_id in replicate_ids
        for metric in REPLICATE_METRICS
    }
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        _replicate_validation_error(
            errors,
            "condition_replicate_estimates_missing",
            "condition_replicate_estimates must be a list",
        )
        return

    actual_keys = [
        (
            str(row.get("model_id")),
            str(row.get("condition")),
            str(row.get("condition_replicate_id")),
            str(row.get("metric")),
        )
        for row in rows
    ]
    if len(actual_keys) != len(set(actual_keys)) or set(actual_keys) != expected_keys:
        _replicate_validation_error(
            errors,
            "condition_replicate_estimates_incomplete",
            "expected all 32 model/condition/replicate/metric estimates exactly once",
        )

    invalid_rows: list[int] = []
    for index, row in enumerate(rows):
        model_id = row.get("model_id")
        condition = row.get("condition")
        replicate_id = row.get("condition_replicate_id")
        config = REPLICATE_MODEL_SCHEDULE.get(model_id)
        expected_ids: tuple[str, ...] = ()
        expected_method = None
        if config is not None and condition == "fixed":
            expected_ids = config["artifact_groups"]
            expected_method = "MetadataOnly"
        elif config is not None and condition == "query_aware_aep":
            expected_ids = tuple(
                f"aep-{group_id}" for group_id in config["artifact_groups"]
            )
            expected_method = "QueryAwareAEP"
        numeric_fields = ("estimate", "ci_lower", "ci_upper")
        valid = bool(
            config is not None
            and row.get("effort") == config["effort"]
            and replicate_id in expected_ids
            and row.get("method") == expected_method
            and row.get("metric") in REPLICATE_METRICS
            and row.get("n_independent_clusters") == 30
            and all(_is_finite_number(row.get(field)) for field in numeric_fields)
        )
        if valid and float(row["ci_lower"]) > float(row["ci_upper"]):
            valid = False
        if not valid:
            invalid_rows.append(index)
    if invalid_rows:
        _replicate_validation_error(
            errors,
            "condition_replicate_estimate_invalid",
            "invalid condition-replicate estimate rows: "
            + ", ".join(map(str, invalid_rows)),
        )


def _validate_replicate_contrasts(
    rows: Any, errors: list[dict[str, str]]
) -> None:
    expected_keys = {
        (model_id, metric)
        for model_id in REPLICATE_MODEL_SCHEDULE
        for metric in REPLICATE_METRICS
    }
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        _replicate_validation_error(
            errors,
            "contrast_rows_missing",
            "across_conditions must be a list of aggregate contrast rows",
        )
        return

    actual_keys = [
        (str(row.get("model_id")), str(row.get("metric"))) for row in rows
    ]
    if len(actual_keys) != len(set(actual_keys)) or set(actual_keys) != expected_keys:
        _replicate_validation_error(
            errors,
            "contrast_rows_incomplete",
            "expected all 8 model/metric contrast rows exactly once",
        )

    numeric_fields = (
        "target_replicate_min",
        "target_replicate_mean",
        "target_replicate_max",
        "target_replicate_sd",
        "reference_replicate_min",
        "reference_replicate_mean",
        "reference_replicate_max",
        "reference_replicate_sd",
        "delta_of_condition_means",
        "two_stage_ci_lower",
        "two_stage_ci_upper",
    )
    invalid_rows: list[int] = []
    for index, row in enumerate(rows):
        model_id = row.get("model_id")
        config = REPLICATE_MODEL_SCHEDULE.get(model_id)
        fixed_ids = list(config["artifact_groups"]) if config is not None else []
        aep_ids = [f"aep-{group_id}" for group_id in fixed_ids]
        valid = bool(
            config is not None
            and row.get("effort") == config["effort"]
            and row.get("metric") in REPLICATE_METRICS
            and row.get("target_method") == "QueryAwareAEP"
            and row.get("reference_method") == "MetadataOnly"
            and row.get("target_condition_replicate_ids") == aep_ids
            and row.get("reference_condition_replicate_ids") == fixed_ids
            and row.get("n_target_condition_replicates") == 2
            and row.get("n_reference_condition_replicates") == 2
            and row.get("n_independent_clusters_per_condition") == 30
            and row.get("replicate_pairing") == "none"
            and row.get("bootstrap_method") == REPLICATE_CONTRAST_BOOTSTRAP_METHOD
            and all(_is_finite_number(row.get(field)) for field in numeric_fields)
        )
        if valid:
            target_mean = float(row["target_replicate_mean"])
            reference_mean = float(row["reference_replicate_mean"])
            delta = float(row["delta_of_condition_means"])
            valid = bool(
                float(row["target_replicate_min"])
                <= target_mean
                <= float(row["target_replicate_max"])
                and float(row["reference_replicate_min"])
                <= reference_mean
                <= float(row["reference_replicate_max"])
                and float(row["target_replicate_sd"]) >= 0.0
                and float(row["reference_replicate_sd"]) >= 0.0
                and float(row["two_stage_ci_lower"])
                <= float(row["two_stage_ci_upper"])
                and math.isclose(
                    delta,
                    target_mean - reference_mean,
                    rel_tol=1e-9,
                    abs_tol=1e-12,
                )
            )
        if not valid:
            invalid_rows.append(index)
    if invalid_rows:
        _replicate_validation_error(
            errors,
            "contrast_row_invalid",
            "invalid aggregate contrast rows: " + ", ".join(map(str, invalid_rows)),
        )


def _replicate_analysis_validation_errors(analysis: Any) -> list[dict[str, str]]:
    errors = analysis_schema_errors(analysis)
    if not isinstance(analysis, dict):
        return errors
    if analysis.get("schema_version") != REPLICATE_ANALYSIS_SCHEMA:
        _replicate_validation_error(
            errors,
            "analysis_schema_mismatch",
            f"expected {REPLICATE_ANALYSIS_SCHEMA}",
        )
    if analysis.get("status") != "complete":
        _replicate_validation_error(
            errors,
            "analysis_status_incomplete",
            "analysis status must be complete",
        )
    if analysis.get("preregistration_id") != REPLICATE_PREREGISTRATION_ID:
        _replicate_validation_error(
            errors,
            "analysis_preregistration_mismatch",
            f"expected preregistration id {REPLICATE_PREREGISTRATION_ID}",
        )

    input_manifest = analysis.get("input_manifest")
    if not isinstance(input_manifest, dict) or not bool(
        input_manifest.get("path")
        == "artifacts/scenario_first/real_auditor_replicates/input_manifest.json"
        and _is_sha256(input_manifest.get("sha256"))
        and _is_sha256(input_manifest.get("provenance_lock_sha256"))
        and _is_positive_int(input_manifest.get("provenance_file_count"))
    ):
        _replicate_validation_error(
            errors,
            "input_manifest_provenance_incomplete",
            "input manifest path, digest, provenance lock, and file count must be present",
        )

    design = analysis.get("design")
    expected_groups, expected_conditions = _expected_replicate_design()
    if not isinstance(design, dict):
        _replicate_validation_error(
            errors, "replicate_design_missing", "analysis.design must be an object"
        )
    else:
        if design.get("n_independent_clusters") != 30:
            _replicate_validation_error(
                errors,
                "independent_cluster_count_mismatch",
                "design must retain n=30 independent natural clusters",
            )
        if design.get("clusters_by_source") != REPLICATE_CLUSTERS_BY_SOURCE:
            _replicate_validation_error(
                errors,
                "source_cluster_counts_mismatch",
                "design must retain tau_airline/privacylens/trail counts 12/9/9",
            )
        if design.get("artifact_groups_by_model") != expected_groups:
            _replicate_validation_error(
                errors,
                "artifact_group_schedule_mismatch",
                "design must contain the four preregistered model/artifact groups",
            )
        if design.get("condition_replicates_by_model") != expected_conditions:
            _replicate_validation_error(
                errors,
                "condition_replicate_schedule_mismatch",
                "each model must have exactly two fixed and two query-aware condition replicates",
            )
        if (
            design.get("policies")
            != [
                "FullTrace",
                "MetadataOnly",
                "RedactAll",
                "QueryAware<MetadataOnly>",
            ]
            or design.get("replicate_pairing") != "none"
        ):
            _replicate_validation_error(
                errors,
                "replicate_design_contract_mismatch",
                "policy cells and independent-condition pairing must match the locked design",
            )
        if design.get("independence_statement") != REPLICATE_INDEPENDENCE_STATEMENT:
            _replicate_validation_error(
                errors,
                "interpretation_boundary_mismatch",
                "the locked independence statement is missing or changed",
            )

    _validate_replicate_provenance(analysis.get("provenance"), errors)

    contrast = analysis.get("independent_aep_minus_metadata_only")
    if not isinstance(contrast, dict):
        _replicate_validation_error(
            errors,
            "contrast_contract_missing",
            "independent_aep_minus_metadata_only must be an object",
        )
    else:
        if (
            contrast.get("estimand") != REPLICATE_ESTIMAND
            or contrast.get("direction") != REPLICATE_DIRECTION
            or contrast.get("replicate_pairing") != "none"
        ):
            _replicate_validation_error(
                errors,
                "contrast_interpretation_mismatch",
                "contrast estimand, direction, and no-pairing boundary must remain locked",
            )
        _validate_condition_replicate_estimates(
            contrast.get("condition_replicate_estimates"), errors
        )
        _validate_replicate_contrasts(contrast.get("across_conditions"), errors)

    bootstrap = analysis.get("bootstrap")
    if not isinstance(bootstrap, dict) or not bool(
        bootstrap.get("seed") == 20260712
        and bootstrap.get("n_resamples") == 10_000
        and bootstrap.get("confidence") == 0.95
        and bootstrap.get("primary_contrast")
        == REPLICATE_BOOTSTRAP_PRIMARY_CONTRAST
        and bootstrap.get("caveat") == REPLICATE_BOOTSTRAP_CAVEAT
    ):
        _replicate_validation_error(
            errors,
            "bootstrap_interpretation_mismatch",
            "bootstrap lock and descriptive-only caveat must be complete",
        )
    sensitivity = analysis.get("sensitivity")
    if not isinstance(sensitivity, dict) or sensitivity.get("status") != (
        "descriptive_not_inferential"
    ):
        _replicate_validation_error(
            errors,
            "sensitivity_boundary_mismatch",
            "sensitivity analyses must remain descriptive, not inferential",
        )
    if analysis.get("privacy_boundary") != REPLICATE_PRIVACY_BOUNDARY:
        _replicate_validation_error(
            errors,
            "privacy_boundary_mismatch",
            "aggregate-only serialization and no-external-call boundary must remain locked",
        )
    return errors


def _replicate_model_summaries(
    design: dict[str, Any], provenance: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    artifacts = design.get("artifact_groups_by_model")
    conditions = design.get("condition_replicates_by_model")
    artifacts = artifacts if isinstance(artifacts, dict) else {}
    conditions = conditions if isinstance(conditions, dict) else {}
    model_ids: list[str] = []
    for candidate in [*artifacts, *conditions]:
        if isinstance(candidate, str) and candidate not in model_ids:
            model_ids.append(candidate)
    for row in provenance:
        candidate = row.get("model_id")
        if isinstance(candidate, str) and candidate not in model_ids:
            model_ids.append(candidate)

    summaries: list[dict[str, Any]] = []
    for model_id in model_ids:
        model_provenance = [row for row in provenance if row.get("model_id") == model_id]
        efforts = sorted(
            {
                str(row["effort"])
                for row in model_provenance
                if isinstance(row.get("effort"), str) and row["effort"]
            }
        )
        condition = conditions.get(model_id)
        condition = condition if isinstance(condition, dict) else {}
        artifact_group_ids = artifacts.get(model_id)
        summaries.append(
            {
                "model_id": model_id,
                "effort": efforts[0] if len(efforts) == 1 else None,
                "artifact_group_ids": (
                    list(artifact_group_ids)
                    if isinstance(artifact_group_ids, list)
                    else []
                ),
                "fixed_condition_replicate_ids": (
                    list(condition.get("fixed"))
                    if isinstance(condition.get("fixed"), list)
                    else []
                ),
                "aep_condition_replicate_ids": (
                    list(condition.get("query_aware_aep"))
                    if isinstance(condition.get("query_aware_aep"), list)
                    else []
                ),
            }
        )
    return summaries


def _report_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _public_locked_repo_file(
    relative_path: Any,
    *,
    expected_sha256: Any,
    expected_bytes: Any,
    label: str,
    errors: list[dict[str, str]],
) -> bytes | None:
    if (
        not isinstance(relative_path, str)
        or not relative_path
        or Path(relative_path).is_absolute()
        or ".." in Path(relative_path).parts
        or str(Path(relative_path)) != relative_path
        or not _is_sha256(expected_sha256)
        or (
            expected_bytes is not None
            and (
                isinstance(expected_bytes, bool)
                or not isinstance(expected_bytes, int)
                or expected_bytes < 0
            )
        )
    ):
        _replicate_validation_error(
            errors,
            f"{label}_lock_invalid",
            f"invalid public file lock for {relative_path!r}",
        )
        return None

    path = ROOT / relative_path
    cursor = ROOT
    for part in Path(relative_path).parts:
        cursor /= part
        if cursor.is_symlink():
            _replicate_validation_error(
                errors,
                f"{label}_symlink",
                f"public locked path traverses a symlink: {relative_path}",
            )
            return None
    if not path.is_file():
        _replicate_validation_error(
            errors,
            f"{label}_missing",
            f"public locked file is missing: {relative_path}",
        )
        return None
    try:
        payload = path.read_bytes()
    except OSError as exc:
        _replicate_validation_error(
            errors,
            f"{label}_unreadable",
            f"could not read public locked file {relative_path}: {type(exc).__name__}",
        )
        return None
    lock_verified = True
    if expected_bytes is not None and len(payload) != expected_bytes:
        lock_verified = False
        _replicate_validation_error(
            errors,
            f"{label}_bytes_mismatch",
            (
                f"public locked file byte count changed for {relative_path}: "
                f"expected {expected_bytes}, observed {len(payload)}"
            ),
        )
    observed_sha256 = hashlib.sha256(payload).hexdigest()
    if observed_sha256 != expected_sha256:
        lock_verified = False
        _replicate_validation_error(
            errors,
            f"{label}_sha256_mismatch",
            f"public locked file SHA256 changed for {relative_path}",
        )
    return payload if lock_verified else None


def _locked_replicate_evidence(
    path: Path,
    *,
    expected_sha256: str,
    expected_bytes: int,
    label: str,
    errors: list[dict[str, str]],
) -> tuple[bytes | None, dict[str, Any]]:
    try:
        relative = str(path.relative_to(ROOT))
    except ValueError:
        relative = str(path)
        _replicate_validation_error(
            errors,
            f"{label}_path_invalid",
            f"locked replicate evidence is outside the repository root: {path}",
        )
        payload = None
    else:
        payload = _public_locked_repo_file(
            relative,
            expected_sha256=expected_sha256,
            expected_bytes=expected_bytes,
            label=label,
            errors=errors,
        )
    return payload, {
        "path": relative,
        "expected_sha256": expected_sha256,
        "expected_bytes": expected_bytes,
        "verified_sha256": (
            hashlib.sha256(payload).hexdigest()
            if payload is not None
            else None
        ),
        "verified_bytes": len(payload) if payload is not None else None,
        "lock_verified": payload is not None,
    }


def _verify_public_replicate_locks(
    analysis: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Authenticate public replicate inputs/runs without touching private paths."""

    errors: list[dict[str, str]] = []
    try:
        manifest_relative = str(REPLICATE_INPUT_MANIFEST.relative_to(ROOT))
    except ValueError:
        manifest_relative = str(REPLICATE_INPUT_MANIFEST)
        _replicate_validation_error(
            errors,
            "replicate_input_manifest_path_invalid",
            "replicate input manifest is outside the repository root",
        )
    manifest_payload = _public_locked_repo_file(
        manifest_relative,
        expected_sha256=REPLICATE_INPUT_MANIFEST_SHA256,
        expected_bytes=REPLICATE_INPUT_MANIFEST_BYTES,
        label="replicate_input_manifest",
        errors=errors,
    )
    manifest: dict[str, Any] = {}
    if manifest_payload is not None:
        try:
            value = json.loads(manifest_payload)
        except (UnicodeError, json.JSONDecodeError) as exc:
            _replicate_validation_error(
                errors,
                "replicate_input_manifest_unreadable",
                f"could not decode replicate input manifest: {type(exc).__name__}",
            )
        else:
            if isinstance(value, dict):
                manifest = value
            else:
                _replicate_validation_error(
                    errors,
                    "replicate_input_manifest_invalid",
                    "replicate input manifest must be a JSON object",
                )

    if manifest.get("schema_version") != REPLICATE_INPUT_SCHEMA:
        _replicate_validation_error(
            errors,
            "replicate_input_manifest_schema_mismatch",
            f"expected input manifest schema {REPLICATE_INPUT_SCHEMA}",
        )
    if manifest.get("preregistration_id") != REPLICATE_PREREGISTRATION_ID:
        _replicate_validation_error(
            errors,
            "replicate_input_manifest_preregistration_mismatch",
            f"expected preregistration id {REPLICATE_PREREGISTRATION_ID}",
        )

    expected_analysis_manifest = {
        "path": manifest_relative,
        "sha256": REPLICATE_INPUT_MANIFEST_SHA256,
        "provenance_lock_sha256": REPLICATE_PROVENANCE_LOCK_SHA256,
        "provenance_file_count": REPLICATE_PROVENANCE_FILE_COUNT,
    }
    if analysis.get("input_manifest") != expected_analysis_manifest:
        _replicate_validation_error(
            errors,
            "analysis_input_manifest_lock_mismatch",
            "analysis input-manifest receipt differs from the frozen public lock",
        )

    locks = manifest.get("locks")
    locks = locks if isinstance(locks, dict) else {}
    provenance_lock = locks.get("provenance")
    provenance_lock = (
        provenance_lock if isinstance(provenance_lock, dict) else {}
    )
    provenance_rows_value = provenance_lock.get("files")
    provenance_rows = (
        provenance_rows_value
        if isinstance(provenance_rows_value, list)
        else []
    )
    if (
        provenance_lock.get("schema_version")
        != REPLICATE_PROVENANCE_LOCK_SCHEMA
    ):
        _replicate_validation_error(
            errors,
            "replicate_provenance_lock_schema_mismatch",
            f"expected provenance schema {REPLICATE_PROVENANCE_LOCK_SCHEMA}",
        )
    try:
        provenance_lock_sha256 = hashlib.sha256(
            json.dumps(
                provenance_lock,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
    except (TypeError, ValueError, UnicodeError):
        provenance_lock_sha256 = None
    if provenance_lock_sha256 != REPLICATE_PROVENANCE_LOCK_SHA256:
        _replicate_validation_error(
            errors,
            "replicate_provenance_lock_fingerprint_mismatch",
            "input-manifest provenance lock fingerprint changed",
        )
    if len(provenance_rows) != REPLICATE_PROVENANCE_FILE_COUNT or any(
        not isinstance(row, dict) for row in provenance_rows
    ):
        _replicate_validation_error(
            errors,
            "replicate_provenance_lock_count_mismatch",
            (
                "input manifest must contain exactly "
                f"{REPLICATE_PROVENANCE_FILE_COUNT} provenance file rows"
            ),
        )

    unique_paths: set[str] = set()
    private_rows: dict[str, dict[str, Any]] = {}
    public_rows_attempted = 0
    public_rows_verified = 0
    for index, row_value in enumerate(provenance_rows):
        if not isinstance(row_value, dict):
            continue
        row = row_value
        relative = row.get("path")
        if not isinstance(relative, str) or relative in unique_paths:
            _replicate_validation_error(
                errors,
                "replicate_provenance_path_invalid",
                f"provenance row {index} has an invalid or duplicate path",
            )
            continue
        unique_paths.add(relative)
        path_parts = set(Path(relative).parts)
        known_private_path = relative in HISTORICAL_WAVE1_PRIVATE_CONTEXT_LOCKS
        private_looking_path = bool(
            known_private_path
            or "ai_auditor_private" in path_parts
            or ".minaudit_private_runs" in path_parts
        )
        declared_private = row.get("role") == "private_scoring_context"
        if declared_private or private_looking_path:
            if not declared_private or not known_private_path:
                _replicate_validation_error(
                    errors,
                    "replicate_private_provenance_classification_mismatch",
                    (
                        "private-looking provenance path has an unexpected "
                        f"role or location: {relative}"
                    ),
                )
            private_rows[relative] = row
            continue
        public_rows_attempted += 1
        error_count = len(errors)
        _public_locked_repo_file(
            relative,
            expected_sha256=row.get("sha256"),
            expected_bytes=row.get("bytes"),
            label="replicate_public_provenance",
            errors=errors,
        )
        if len(errors) == error_count:
            public_rows_verified += 1

    expected_private_rows = {
        path: {
            "role": "private_scoring_context",
            "path": path,
            "bytes": lock["bytes"],
            "sha256": lock["sha256"],
        }
        for path, lock in HISTORICAL_WAVE1_PRIVATE_CONTEXT_LOCKS.items()
    }
    if private_rows != expected_private_rows:
        _replicate_validation_error(
            errors,
            "replicate_private_commitment_mismatch",
            "the three declarative private-context commitments changed",
        )
    if (
        public_rows_attempted != REPLICATE_PUBLIC_PROVENANCE_FILE_COUNT
        or len(private_rows) != REPLICATE_PRIVATE_PROVENANCE_FILE_COUNT
    ):
        _replicate_validation_error(
            errors,
            "replicate_provenance_role_count_mismatch",
            "public/private provenance role counts changed",
        )

    analysis_provenance_value = analysis.get("provenance")
    analysis_provenance = (
        analysis_provenance_value
        if isinstance(analysis_provenance_value, list)
        else []
    )
    analysis_rows = {
        (row.get("model_id"), row.get("artifact_group_id")): row
        for row in analysis_provenance
        if isinstance(row, dict)
    }
    models_value = manifest.get("models")
    models = models_value if isinstance(models_value, list) else []
    expected_model_ids = set(REPLICATE_MODEL_SCHEDULE)
    observed_model_ids = {
        row.get("model_id") for row in models if isinstance(row, dict)
    }
    if (
        len(models) != len(expected_model_ids)
        or observed_model_ids != expected_model_ids
    ):
        _replicate_validation_error(
            errors,
            "replicate_manifest_model_schedule_mismatch",
            "input-manifest model schedule changed",
        )

    artifact_paths: set[str] = set()
    artifact_rows_attempted = 0
    artifact_rows_verified = 0
    artifact_fields = {
        "fixed_outputs": "fixed_outputs_sha256",
        "fixed_run_report": "fixed_run_report_sha256",
        "aep_outputs": "aep_outputs_sha256",
        "aep_run_report": "aep_run_report_sha256",
    }
    seen_cells: set[tuple[Any, Any]] = set()
    for model_value in models:
        if not isinstance(model_value, dict):
            continue
        model = model_value
        model_id = model.get("model_id")
        config = REPLICATE_MODEL_SCHEDULE.get(model_id)
        if config is None:
            continue
        if any(
            model.get(field) != config[field]
            for field in ("effort", "harness", "cli_version", "harness_sha256")
        ):
            _replicate_validation_error(
                errors,
                "replicate_manifest_model_lock_mismatch",
                f"model lock changed for {model_id}",
            )
        prompt_contract = model.get("prompt_contract_sha256")
        prompt_contract = (
            prompt_contract if isinstance(prompt_contract, dict) else {}
        )
        replicates_value = model.get("replicates")
        replicates = (
            replicates_value if isinstance(replicates_value, list) else []
        )
        expected_replicates = set(config["artifact_groups"])
        observed_replicates = {
            row.get("replicate_id")
            for row in replicates
            if isinstance(row, dict)
        }
        if (
            model.get("expected_replicate_ids")
            != list(config["artifact_groups"])
            or len(replicates) != len(expected_replicates)
            or observed_replicates != expected_replicates
        ):
            _replicate_validation_error(
                errors,
                "replicate_manifest_cell_schedule_mismatch",
                f"replicate schedule changed for {model_id}",
            )
        for replicate_value in replicates:
            if not isinstance(replicate_value, dict):
                continue
            replicate_id = replicate_value.get("replicate_id")
            cell = (model_id, replicate_id)
            row = analysis_rows.get(cell)
            if cell in seen_cells or row is None:
                _replicate_validation_error(
                    errors,
                    "replicate_analysis_provenance_cell_mismatch",
                    f"no unique analysis provenance row for {model_id}/{replicate_id}",
                )
                continue
            seen_cells.add(cell)
            if (
                row.get("effort") != config["effort"]
                or row.get("harness") != config["harness"]
                or row.get("cli_version") != config["cli_version"]
                or row.get("harness_sha256") != config["harness_sha256"]
                or row.get("fixed_prompt_contract_sha256")
                != prompt_contract.get("fixed")
                or row.get("aep_prompt_contract_sha256")
                != prompt_contract.get("query_aware")
            ):
                _replicate_validation_error(
                    errors,
                    "replicate_analysis_provenance_crosslink_mismatch",
                    f"analysis provenance differs from manifest for {model_id}/{replicate_id}",
                )
            for path_field, hash_field in artifact_fields.items():
                relative = replicate_value.get(path_field)
                artifact_rows_attempted += 1
                if not isinstance(relative, str) or relative in artifact_paths:
                    _replicate_validation_error(
                        errors,
                        "replicate_run_artifact_path_invalid",
                        (
                            "run artifact path is invalid or duplicated for "
                            f"{model_id}/{replicate_id}/{path_field}"
                        ),
                    )
                    continue
                artifact_paths.add(relative)
                error_count = len(errors)
                _public_locked_repo_file(
                    relative,
                    expected_sha256=row.get(hash_field),
                    expected_bytes=None,
                    label="replicate_run_artifact",
                    errors=errors,
                )
                if len(errors) == error_count:
                    artifact_rows_verified += 1

    if (
        len(seen_cells) != 4
        or len(analysis_rows) != 4
        or artifact_rows_attempted != REPLICATE_PUBLIC_RUN_ARTIFACT_COUNT
        or len(artifact_paths) != REPLICATE_PUBLIC_RUN_ARTIFACT_COUNT
    ):
        _replicate_validation_error(
            errors,
            "replicate_run_artifact_inventory_mismatch",
            "expected four replicate cells and sixteen unique public run artifacts",
        )

    receipt = {
        "status": (
            "verified_public_locks_private_recomputation_not_performed"
            if not errors
            else "invalid"
        ),
        "verification_level": "committed_public_lock_integrity_not_rescoring",
        "input_manifest": {
            "path": manifest_relative,
            "expected_sha256": REPLICATE_INPUT_MANIFEST_SHA256,
            "verified_sha256": (
                hashlib.sha256(manifest_payload).hexdigest()
                if manifest_payload is not None
                else None
            ),
            "bytes": len(manifest_payload) if manifest_payload is not None else None,
        },
        "provenance_lock": {
            "expected_file_count": REPLICATE_PROVENANCE_FILE_COUNT,
            "public_files_attempted": public_rows_attempted,
            "public_files_verified": public_rows_verified,
            "private_commitments_checked": len(private_rows),
            "private_files_loaded": False,
            "expected_sha256": REPLICATE_PROVENANCE_LOCK_SHA256,
            "verified_sha256": provenance_lock_sha256,
        },
        "run_artifacts": {
            "files_attempted": artifact_rows_attempted,
            "files_verified": artifact_rows_verified,
            "expected_files": REPLICATE_PUBLIC_RUN_ARTIFACT_COUNT,
        },
        "limitations": {
            "private_contexts_loaded": False,
            "source_scores_recomputed": False,
            "analysis_outputs_recomputed": False,
            "external_model_called": False,
        },
        "validation_errors": errors,
    }
    return receipt, errors


def _replicate_audit() -> dict[str, Any]:
    errors: list[dict[str, str]] = []
    analysis_payload, analysis_byte_lock = _locked_replicate_evidence(
        REPLICATE_ANALYSIS,
        expected_sha256=REPLICATE_ANALYSIS_SHA256,
        expected_bytes=REPLICATE_ANALYSIS_BYTES,
        label="replicate_analysis",
        errors=errors,
    )
    execution_payload, execution_byte_lock = _locked_replicate_evidence(
        REPLICATE_EXECUTION_AUDIT,
        expected_sha256=REPLICATE_EXECUTION_AUDIT_SHA256,
        expected_bytes=REPLICATE_EXECUTION_AUDIT_BYTES,
        label="replicate_execution_audit",
        errors=errors,
    )
    private_context_availability = build_private_context_availability(
        context_root=ROOT,
        input_manifest=REPLICATE_INPUT_MANIFEST,
        inspect_private=False,
    )
    preregistration_id = None
    if REPLICATE_PREREGISTRATION.is_file():
        try:
            preregistration_text = REPLICATE_PREREGISTRATION.read_text()
            match = re.search(
                r"^Preregistration ID:\s*`([^`]+)`\s*$",
                preregistration_text,
                flags=re.MULTILINE,
            )
            preregistration_id = match.group(1) if match else None
        except (OSError, UnicodeError) as exc:
            _replicate_validation_error(
                errors,
                "preregistration_unreadable",
                f"could not read preregistration: {type(exc).__name__}",
            )
    else:
        _replicate_validation_error(
            errors,
            "preregistration_missing",
            "replicate preregistration document is missing",
        )
    if (
        REPLICATE_PREREGISTRATION.is_file()
        and preregistration_id != REPLICATE_PREREGISTRATION_ID
    ):
        _replicate_validation_error(
            errors,
            "preregistration_id_mismatch",
            f"expected preregistration id {REPLICATE_PREREGISTRATION_ID}",
        )

    analysis: Any = None
    analysis_exists = REPLICATE_ANALYSIS.is_file()
    analysis_load_failed = False
    if analysis_payload is not None:
        try:
            analysis = json.loads(analysis_payload)
        except (UnicodeError, json.JSONDecodeError) as exc:
            analysis_load_failed = True
            _replicate_validation_error(
                errors,
                "analysis_unreadable",
                f"could not read replicate analysis: {type(exc).__name__}",
            )
    if analysis_payload is not None and not analysis_load_failed:
        errors.extend(_replicate_analysis_validation_errors(analysis))

    verification: dict[str, Any] = {}
    if analysis_payload is not None and not analysis_load_failed and not errors:
        verification, verification_errors = _verify_public_replicate_locks(
            analysis
        )
        errors.extend(verification_errors)

    errors.append(dict(REPLICATE_PRIVATE_NOT_LOADED_ERROR))

    execution_audit: dict[str, Any] = {}
    if (
        analysis_payload is not None
        and execution_payload is not None
        and not analysis_load_failed
    ):
        try:
            execution_audit = verify_real_auditor_execution_audit(
                execution_audit=REPLICATE_EXECUTION_AUDIT,
                analysis_path=REPLICATE_ANALYSIS,
            )
        except ReplicateAnalysisVerificationError as exc:
            _replicate_validation_error(errors, exc.code, exc.detail)

    document = analysis if isinstance(analysis, dict) else {}
    design = document.get("design")
    design = design if isinstance(design, dict) else {}
    contrast = document.get("independent_aep_minus_metadata_only")
    contrast = contrast if isinstance(contrast, dict) else {}
    bootstrap = document.get("bootstrap")
    bootstrap = bootstrap if isinstance(bootstrap, dict) else {}
    sensitivity = document.get("sensitivity")
    sensitivity = sensitivity if isinstance(sensitivity, dict) else {}
    provenance_value = document.get("provenance")
    provenance = (
        [dict(row) for row in provenance_value if isinstance(row, dict)]
        if isinstance(provenance_value, list)
        else []
    )
    contrast_value = contrast.get("across_conditions")
    key_contrasts = (
        [dict(row) for row in contrast_value if isinstance(row, dict)]
        if isinstance(contrast_value, list)
        else []
    )
    estimate_value = contrast.get("condition_replicate_estimates")
    estimate_count = len(estimate_value) if isinstance(estimate_value, list) else 0
    models = _replicate_model_summaries(design, provenance)
    replicate_counts = [
        (
            len(row["fixed_condition_replicate_ids"])
            if len(row["fixed_condition_replicate_ids"])
            == len(row["aep_condition_replicate_ids"])
            else None
        )
        for row in models
    ]
    replicates_per_model = (
        replicate_counts[0]
        if len(models) == len(REPLICATE_MODEL_SCHEDULE)
        and None not in replicate_counts
        and len(set(replicate_counts)) == 1
        else None
    )
    artifact_groups = design.get("artifact_groups_by_model")
    artifact_group_count = (
        sum(len(value) for value in artifact_groups.values() if isinstance(value, list))
        if isinstance(artifact_groups, dict)
        else 0
    )
    error_codes = {error["code"] for error in errors}
    provenance_complete = bool(
        verification.get("status")
        == "verified_public_locks_private_recomputation_not_performed"
        and len(provenance) == 4
        and not error_codes.intersection(
            {
                "input_manifest_provenance_incomplete",
                "provenance_missing_or_malformed",
                "provenance_group_count_mismatch",
                "provenance_schedule_mismatch",
                "provenance_incomplete",
            }
        )
    )
    complete = not errors
    return {
        "evidence_role": "historical_wave1_aggregate",
        "preregistered": preregistration_id == REPLICATE_PREREGISTRATION_ID,
        "preregistration_id": document.get("preregistration_id"),
        "registered_preregistration_id": preregistration_id,
        "preregistration_path": _report_path(REPLICATE_PREREGISTRATION),
        "analysis_path": _report_path(REPLICATE_ANALYSIS),
        "evidence_byte_locks": {
            "analysis": analysis_byte_lock,
            "execution_audit": execution_byte_lock,
        },
        "schema_version": document.get("schema_version"),
        "reported_status": document.get("status"),
        "analysis_complete": complete,
        "status": (
            "complete" if complete else "invalid" if analysis_exists else "missing"
        ),
        "independent_clusters": design.get("n_independent_clusters"),
        "clusters_by_source": design.get("clusters_by_source"),
        "replicates_per_model": replicates_per_model,
        "artifact_group_count": artifact_group_count,
        "artifact_groups_by_model": design.get("artifact_groups_by_model"),
        "condition_replicates_by_model": design.get(
            "condition_replicates_by_model"
        ),
        "models": models,
        "input_manifest": document.get("input_manifest"),
        "provenance_complete": provenance_complete,
        "private_context_availability": private_context_availability,
        "provenance": provenance,
        "recomputation_verification": verification,
        "execution_audit": execution_audit,
        "condition_replicate_estimate_count": estimate_count,
        "key_contrast_count": len(key_contrasts),
        "key_contrasts": key_contrasts,
        "interpretation_boundaries": {
            "independence_statement": design.get("independence_statement"),
            "estimand": contrast.get("estimand"),
            "direction": contrast.get("direction"),
            "replicate_pairing": contrast.get("replicate_pairing"),
            "bootstrap_primary_contrast": bootstrap.get("primary_contrast"),
            "bootstrap_caveat": bootstrap.get("caveat"),
            "sensitivity_status": sensitivity.get("status"),
            "privacy_boundary": document.get("privacy_boundary"),
        },
        "validation_errors": errors,
    }


def _paper_facing_real_auditor_aggregate_audit() -> dict[str, Any]:
    """Verify the committed paper-facing aggregate without private inputs.

    This receipt authenticates committed aggregate bytes, their manifest
    cross-links, response partitions, and the generated aggregate renderings.
    It does not inspect the paper release's copied table, cannot authenticate
    the aggregates back to ignored raw model outputs, and cannot rerun the
    private source scorers.
    """

    limitations = {
        "raw_model_outputs_authenticated": False,
        "raw_model_outputs_recreated": False,
        "private_contexts_loaded": False,
        "source_scores_recomputed": False,
        "aggregate_rescored": False,
        "paper_release_table_copy_checked": False,
        "external_model_called": False,
    }
    strict_manifest_sha256: str | None = None
    try:
        if (
            PAPER_FACING_STRICT_REANALYSIS_MANIFEST.is_symlink()
            or not PAPER_FACING_STRICT_REANALYSIS_MANIFEST.is_file()
        ):
            raise ValueError(
                "committed strict metric-reanalysis manifest is missing or a symlink"
            )
        strict_manifest_sha256 = hashlib.sha256(
            PAPER_FACING_STRICT_REANALYSIS_MANIFEST.read_bytes()
        ).hexdigest()
        if (
            strict_manifest_sha256
            != PAPER_FACING_STRICT_REANALYSIS_MANIFEST_SHA256
        ):
            raise ValueError(
                "committed strict metric-reanalysis manifest root lock changed"
            )
        receipt = core_results_table.verify_committed_core_results(
            repo_root=PAPER_FACING_AGGREGATE_REPO_ROOT,
            manifest_path=PAPER_FACING_CORE_RESULTS_MANIFEST,
            expected_manifest_sha256=(
                PAPER_FACING_CORE_RESULTS_MANIFEST_SHA256
            ),
        )
        if (
            receipt.get("status") != "pass"
            or receipt.get("verification_level")
            != PAPER_FACING_AGGREGATE_VERIFICATION_LEVEL
            or receipt.get("core_results_manifest_sha256")
            != PAPER_FACING_CORE_RESULTS_MANIFEST_SHA256
            or receipt.get("strict_manifest_payload_files_checked") != 14
            or receipt.get("generated_aggregate_renderings_checked") is not True
            or receipt.get("private_contexts_checked") is not False
            or receipt.get("source_scores_recomputed") is not False
            or receipt.get("external_model_called") is not False
        ):
            raise ValueError("committed aggregate receipt contract changed")
    except (OSError, UnicodeError, ValueError) as exc:
        return {
            "evidence_role": "current_paper_facing_real_auditor_aggregate",
            "status": "invalid",
            "verification_level": PAPER_FACING_AGGREGATE_VERIFICATION_LEVEL,
            "strict_reanalysis_manifest": {
                "path": _report_path(
                    PAPER_FACING_STRICT_REANALYSIS_MANIFEST
                ),
                "expected_sha256": (
                    PAPER_FACING_STRICT_REANALYSIS_MANIFEST_SHA256
                ),
                "verified_sha256": strict_manifest_sha256,
                "payload_files_expected": 14,
                "payload_files_checked": 0,
            },
            "core_results_table_manifest": {
                "path": _report_path(PAPER_FACING_CORE_RESULTS_MANIFEST),
                "expected_sha256": (
                    PAPER_FACING_CORE_RESULTS_MANIFEST_SHA256
                ),
                "verified_sha256": None,
            },
            "aggregate_receipt": {},
            "limitations": limitations,
            "validation_errors": [
                {
                    "code": "committed_aggregate_receipt_invalid",
                    "detail": str(exc),
                }
            ],
        }

    return {
        "evidence_role": "current_paper_facing_real_auditor_aggregate",
        "status": "pass",
        "verification_level": PAPER_FACING_AGGREGATE_VERIFICATION_LEVEL,
        "strict_reanalysis_manifest": {
            "path": _report_path(PAPER_FACING_STRICT_REANALYSIS_MANIFEST),
            "expected_sha256": (
                PAPER_FACING_STRICT_REANALYSIS_MANIFEST_SHA256
            ),
            "verified_sha256": strict_manifest_sha256,
            "payload_files_expected": 14,
            "payload_files_checked": receipt[
                "strict_manifest_payload_files_checked"
            ],
        },
        "core_results_table_manifest": {
            "path": _report_path(PAPER_FACING_CORE_RESULTS_MANIFEST),
            "expected_sha256": PAPER_FACING_CORE_RESULTS_MANIFEST_SHA256,
            "verified_sha256": receipt["core_results_manifest_sha256"],
        },
        "aggregate_receipt": receipt,
        "limitations": limitations,
        "validation_errors": [],
    }


def _deterministic_source_snapshot(report: dict[str, Any]) -> dict[str, Any]:
    payload = json.dumps(
        report, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        "algorithm": "sha256",
        "fingerprint": hashlib.sha256(payload).hexdigest(),
        "basis": "deterministic readiness content excluding source_snapshot; no wall clock",
    }


def build_report() -> dict[str, Any]:
    sources = [_source_audit(source, directory) for source, directory in SOURCE_DIRS.items()]
    total_cases = sum(row["case_units"] for row in sources)
    total_claims = sum(row["claims"] for row in sources)
    total_clusters = sum(row["independence_clusters"] for row in sources)
    verdicts: collections.Counter[str] = collections.Counter()
    claim_templates: set[str] = set()
    for row in sources:
        verdicts.update(row["natural_verdicts"])
        claim_templates.update(row["claim_templates"])

    violated = verdicts.get("violated", 0)
    violated_share = violated / total_claims if total_claims else 0.0
    samples = _llm_samples_audit()
    sample = samples["headline"]
    readme_claims = _readme_claim_count()
    claim_prior_contract = _claim_prior_contract_audit()
    packet_disclosure = _packet_disclosure_audit(claim_prior_contract)
    counterfactual = _counterfactual_audit()
    evidence_axes = _evidence_axis_audit()
    human_validation = _human_validation_audit()
    model_replicates = _replicate_audit()
    paper_facing_real_auditor_aggregate = (
        _paper_facing_real_auditor_aggregate_audit()
    )
    stage2_expansion = _stage2_expansion_audit()
    stage2_expansion["evidence_role"] = "historical_stage2_aggregate"
    stage2_expansion["private_context_availability"] = model_replicates[
        "private_context_availability"
    ]["dependent_contracts"]["stage2_expansion"]
    counterfactual_model_auditor = _counterfactual_model_auditor_audit()
    public_firewall = _public_firewall_audit()
    subscription_aggregate_public_verifiers = (
        _subscription_aggregate_public_verifiers_audit()
    )
    terminal_extension_closures = _terminal_extension_closure_audit()
    issues: list[dict[str, str]] = []
    if violated_share < 0.20:
        issues.append({
            "severity": "caveat" if counterfactual["materialized"] else "blocking",
            "code": "natural_verdict_imbalance",
            "detail": (
                f"natural violated share is {violated_share:.3f}; preserve natural prevalence "
                "and report the balanced paired intervention panel separately"
            ),
        })
    flat_sources = (
        list(evidence_axes["named_middle_score_flat_sources"])
        if evidence_axes["diagnostic_complete"]
        else [row["source"] for row in sources if row["curve_unique_result_points"] < 4]
    )
    if flat_sources:
        issues.append({
            "severity": "caveat" if evidence_axes["diagnostic_complete"] else "blocking",
            "code": "named_middle_policy_collapse",
            "detail": (
                "named middle policies collapse in score space for: "
                + ", ".join(flat_sources)
                + "; report measured evidence-axis ablations and Pareto sets, not a seven-level ladder"
            ),
        })
    if not counterfactual["materialized"]:
        issues.append({
            "severity": "blocking",
            "code": "counterfactual_split_missing",
            "detail": "no context-separated materialized intervention split is available",
        })
    elif counterfactual.get("human_validation") != "completed":
        issues.append({
            "severity": "caveat",
            "code": "counterfactual_truth_not_human_validated",
            "detail": (
                "the intervention split is materialized and balanced, but truth is "
                "checker-compiled through the same source-predicate lineage and is not "
                "independent or human-validated; use only as a compiler-relative bounded "
                "diagnostic, not a causal or natural-prevalence estimate"
            ),
        })
    if not counterfactual_model_auditor["admissible_result"]:
        validation_codes = ", ".join(
            row["code"]
            for row in counterfactual_model_auditor.get("validation_errors") or []
        )
        issues.append({
            "severity": "blocking",
            "code": "counterfactual_model_auditor_invalid",
            "detail": (
                "the hardened counterfactual model-auditor diagnostic is not admissible"
                + (f": {validation_codes}" if validation_codes else "")
            ),
        })
    else:
        issues.append({
            "severity": "caveat",
            "code": "counterfactual_model_auditor_bounded_diagnostic",
            "detail": (
                "Codex r02 is an admissible n=30 paired synthetic FullTrace diagnostic; "
                "natural/intervention polarity and citation burden differ, truth is not "
                "human validated, and one frozen response per packet does not estimate "
                "model-sampling variance"
            ),
        })
    if not evidence_axes["diagnostic_complete"]:
        issues.append({
            "severity": "blocking",
            "code": "evidence_axis_analysis_incomplete",
            "detail": "effective-view and evidence-axis analysis has not completed",
        })
    if evidence_axes["diagnostic_complete"] and not evidence_axes[
        "commitment_opening_available"
    ]:
        issues.append({
            "severity": "caveat",
            "code": "commitment_opening_not_implemented",
            "detail": (
                "commitment-tag ablations are representation-only; do not claim a deployed "
                "cryptographic opening or integrity protocol"
            ),
        })
    if not human_validation["pack_ready"]:
        issues.append({
            "severity": "blocking",
            "code": "human_validation_pack_missing",
            "detail": "no frozen blinded human-validation pack is available",
        })
    elif human_validation["human_execution_status"] != "completed":
        issues.append({
            "severity": "out_of_scope",
            "code": "human_validation_not_executed",
            "detail": (
                "the 72-item blinded pack is frozen as an archival extension, but human "
                "execution is outside the present study; no response, label, agreement, "
                "or adjudication result enters the reported evidence"
            ),
        })
    if paper_facing_real_auditor_aggregate["status"] != "pass":
        validation_codes = ", ".join(
            row["code"]
            for row in paper_facing_real_auditor_aggregate.get(
                "validation_errors"
            )
            or []
        )
        issues.append({
            "severity": "blocking",
            "code": "paper_facing_real_auditor_aggregate_invalid",
            "detail": (
                "the committed strict metric-reanalysis and core-table receipt "
                "did not pass aggregate-integrity validation"
                + (f": {validation_codes}" if validation_codes else "")
            ),
        })
    historical_private = model_replicates.get(
        "private_context_availability", {}
    )
    stage2_private = (
        historical_private.get("dependent_contracts", {})
        .get("stage2_expansion", {})
    )
    wave1_private_unavailable = _exact_historical_private_limitation(
        historical_private,
        expected_locks=HISTORICAL_WAVE1_PRIVATE_CONTEXT_LOCKS,
        nested_expected=True,
    )
    stage2_private_unavailable = _exact_historical_private_limitation(
        stage2_private,
        expected_locks=HISTORICAL_STAGE2_PRIVATE_CONTEXT_LOCKS,
        nested_expected=False,
    )
    historical_private_unavailable = bool(
        wave1_private_unavailable or stage2_private_unavailable
    )
    if historical_private_unavailable:
        issues.append({
            "severity": "caveat",
            "code": "historical_wave1_stage2_private_contexts_not_loaded",
            "detail": (
                "clean-checkout readiness deliberately does not inspect the "
                "historical wave-1 or stage-2 scorer-private paths, so those legacy "
                "aggregates are not strictly recomputed by this public verifier. "
                "Use the dedicated private-context checker only in an authorized "
                "private checkout. This does not reopen current G3: the paper-facing "
                "v0.2 rerun and append-only strict reanalysis pass only a committed-"
                "aggregate integrity receipt, which cannot authenticate raw model "
                "outputs or rescore private inputs."
            ),
        })
    if not model_replicates["analysis_complete"]:
        validation_errors = model_replicates.get("validation_errors") or []
        non_private_validation_errors = [
            row
            for row in validation_errors
            if not _is_allowlisted_historical_private_limitation(
                row,
                unavailable_rows=wave1_private_unavailable,
            )
        ]
        private_only_failure = bool(validation_errors) and not (
            non_private_validation_errors
        )
        if not private_only_failure:
            validation_codes = ", ".join(
                sorted({
                    row["code"]
                    for row in non_private_validation_errors or validation_errors
                    if isinstance(row, dict) and isinstance(row.get("code"), str)
                })
            )
            issues.append({
                "severity": "blocking",
                "code": "historical_wave1_replicate_invalid",
                "detail": (
                    "the historical wave-1 aggregate did not pass its committed "
                    "schema and provenance validation"
                    + (f": {validation_codes}" if validation_codes else "")
                ),
            })
    if not stage2_expansion["evidence_complete"]:
        validation_codes = ", ".join(
            row["code"] for row in stage2_expansion.get("validation_errors") or []
        )
        issues.append({
            "severity": "blocking",
            "code": "real_auditor_expansion_stage2_invalid",
            "detail": (
                "the durable GPT stage-2 expansion evidence did not pass strict "
                "result, manifest, and locked-run validation"
                + (f": {validation_codes}" if validation_codes else "")
            ),
        })
    if not public_firewall["public_handoff_freeze_subgate_pass"]:
        validation_codes = ", ".join(
            dict.fromkeys(
                row["code"]
                for row in public_firewall.get("validation_errors") or []
            )
        )
        issues.append({
            "severity": "blocking",
            "code": "public_firewall_v2_9_invalid",
            "detail": (
                "the task-specific public firewall v2.9 report did not pass strict schema, "
                "discovery, single-snapshot inventory/receipt, zero-violation, "
                "fingerprint, and key-count validation"
                + (f": {validation_codes}" if validation_codes else "")
            ),
        })
    if not subscription_aggregate_public_verifiers["pass"]:
        validation_codes = ", ".join(
            dict.fromkeys(
                row["code"]
                for row in subscription_aggregate_public_verifiers.get(
                    "validation_errors"
                )
                or []
            )
        )
        issues.append({
            "severity": "blocking",
            "code": "subscription_v4_public_aggregate_verifier_invalid",
            "detail": (
                "the Privacy/B2 v4 public aggregate verifiers or the B2 "
                "operational-deviation cross-lock did not pass their "
                "public-only, no-rescoring contracts"
                + (f": {validation_codes}" if validation_codes else "")
            ),
        })
    if not terminal_extension_closures["gate_pass"]:
        validation_codes = ", ".join(
            dict.fromkeys(
                row["code"]
                for row in terminal_extension_closures.get("validation_errors")
                or []
            )
        )
        issues.append({
            "severity": "blocking",
            "code": "terminal_extension_closure_invalid",
            "detail": (
                "the append-only B2 and Privacy terminal closures did not pass "
                "their byte locks and no-analysis/no-release disposition checks"
                + (f": {validation_codes}" if validation_codes else "")
            ),
        })
    execution_audit = model_replicates.get("execution_audit") or {}
    if execution_audit.get("status") == (
        "completed_with_documented_execution_deviation"
    ):
        accounting = execution_audit["attempt_accounting"]
        issues.append({
            "severity": "caveat",
            "code": "documented_execution_deviation",
            "detail": (
                "the wave1 execution audit documents the Claude r03 fixed stop-rule "
                f"deviation and an auditable lower bound of {accounting['lower_bound']} "
                "attempts with unknown upper bound; compliance with the preregistered "
                f"{accounting['preregistered_hard_ceiling']}-attempt ceiling is not auditable, "
                "and overwritten first-run failure evidence is unavailable. Use only as "
                "transparent aggregate/sensitivity evidence, never as a zero-deviation "
                "preregistered confirmation."
            ),
        })
    if sample is None:
        issues.append({
            "severity": "blocking",
            "code": "real_auditor_sample_incomplete",
            "detail": "no real-auditor sample has a complete score-pass evaluation",
        })
    elif sample["unique_case_units"] < 30:
        issues.append({
            "severity": "blocking",
            "code": "bounded_real_auditor_sample",
            "detail": (
                "largest completed real-auditor sample has "
                f"{sample['unique_case_units']} unique case units"
            ),
        })
    if readme_claims != total_claims:
        issues.append({
            "severity": "release_hygiene",
            "code": "public_readme_count_stale",
            "detail": f"README says {readme_claims}; committed scenario cases contain {total_claims} claims",
        })
    issues.append(_claim_prior_issue(claim_prior_contract))

    blocking_automated_issues = [
        issue for issue in issues if issue["severity"] == "blocking"
    ]
    report = {
        "schema_version": "scenario_first_paper_readiness_audit_v0.10",
        "mode": "read_only_committed_artifact_audit",
        "evidence_scope": "automated_evidence_only",
        "ready_for_paper_draft": True,
        "ready_for_result_freeze": False,
        "ready_for_automated_numeric_freeze": not blocking_automated_issues,
        "ready_for_human_validated_claims": False,
        "human_validation_in_scope": False,
        "corpus": {
            "source_rows": len(sources),
            "case_units": total_cases,
            "independence_clusters": total_clusters,
            "claims": total_claims,
            "claim_templates": len(claim_templates),
            "view_packets": total_cases * len(POLICIES),
            "claim_view_decisions": total_claims * len(POLICIES),
            "natural_verdicts": dict(sorted(verdicts.items())),
            "natural_violated_share": violated_share,
        },
        "sources": sources,
        "counterfactual_intervention": counterfactual,
        "evidence_axis_resolution": evidence_axes,
        "human_validation": human_validation,
        "model_replicates": model_replicates,
        "paper_facing_real_auditor_aggregate": (
            paper_facing_real_auditor_aggregate
        ),
        "real_auditor_expansion_stage2": stage2_expansion,
        "counterfactual_model_auditor": counterfactual_model_auditor,
        "real_auditor_sample": sample,
        "real_auditor_samples": samples,
        "packet_disclosure": packet_disclosure,
        "public_firewall": public_firewall,
        "subscription_v4_public_aggregates": (
            subscription_aggregate_public_verifiers
        ),
        "terminal_extension_closures": terminal_extension_closures,
        "public_readme_claim_count": readme_claims,
        "issues": issues,
    }
    report["source_snapshot"] = _deterministic_source_snapshot(report)
    return report


def _serialize_report(report: dict[str, Any]) -> bytes:
    return (
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _current_public_firewall_rebuild_validation() -> tuple[bool, str]:
    """Rebuild the public firewall so readiness cannot trust a stale receipt."""

    try:
        from experiments import check_scenario_first_public_firewall as firewall

        rebuilt = firewall.build_report(ROOT, max_violations=50)
        rebuilt_payload = firewall.render_report(rebuilt)
        if PUBLIC_FIREWALL_REPORT.is_symlink() or not PUBLIC_FIREWALL_REPORT.is_file():
            return (
                False,
                "current public firewall authority is missing, not regular, or a symlink",
            )
        expected_payload = PUBLIC_FIREWALL_REPORT.read_bytes()
    except (OSError, TypeError, ValueError, UnicodeError) as exc:
        return (
            False,
            "current public firewall rebuild could not be verified: "
            f"{type(exc).__name__}",
        )

    if rebuilt.get("pass") is not True:
        return False, "current public firewall rebuild did not pass"
    if rebuilt_payload != expected_payload:
        return (
            False,
            "current public firewall rebuild differs byte-for-byte from the "
            "v2.9 authority",
        )
    return True, ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Rebuild without writing; require byte identity with the committed "
            "output, a fresh byte-identical public-firewall rebuild, and a "
            "passing automated-freeze gate"
        ),
    )
    args = parser.parse_args(argv)
    report = build_report()
    payload = _serialize_report(report)
    if args.check:
        failures: list[str] = []
        if args.output.is_symlink() or not args.output.is_file():
            failures.append(
                "committed readiness output is missing, not regular, or a symlink"
            )
        else:
            try:
                committed = args.output.read_bytes()
            except OSError as exc:
                failures.append(
                    "could not read committed readiness output: "
                    f"{type(exc).__name__}"
                )
            else:
                if committed != payload:
                    failures.append(
                        "rebuilt readiness report differs byte-for-byte from "
                        "the committed output"
                    )
        if report.get("ready_for_automated_numeric_freeze") is not True:
            failures.append("automated numeric freeze gate is not passing")
        firewall_valid, firewall_failure = (
            _current_public_firewall_rebuild_validation()
        )
        if not firewall_valid:
            failures.append(firewall_failure)
        sys.stdout.write(payload.decode("utf-8"))
        if failures:
            for failure in failures:
                print(f"readiness check failed: {failure}", file=sys.stderr)
            return 2
        return 0

    if args.output.is_symlink():
        print(
            "readiness write failed: refusing to overwrite a symlink",
            file=sys.stderr,
        )
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    sys.stdout.write(payload.decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
