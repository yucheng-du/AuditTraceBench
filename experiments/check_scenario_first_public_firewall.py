#!/usr/bin/env python3
"""Fail-closed release firewall for scenario-first public handoffs.

Version 2 audits an explicit release registry.  It discovers public handoff
roots without descending into private directories, rejects unknown or missing
roots, reconciles every file against an exact or manifested inventory, and
runs artifact validators only over the resulting in-memory public snapshot.

The sensitive-literal pass is value-free.  It classifies the existing broad,
conservative signal; it never reports matched values and never equates signal
presence with leakage.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import re
import stat
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first import packet_accounting as packet_accounting


REPORT_SCHEMA_VERSION = "scenario_first_public_firewall_v2.9"
REGISTRY_VERSION = "scenario_first_public_release_registry_2026-10-08_v2.9"
AUDIT_DATE = "2026-10-08"
DEFAULT_REPORT_RELATIVE = Path(
    "artifacts/scenario_first/public_firewall_v2_9/public_firewall_report.json"
)
DEFAULT_REPORT = ROOT / DEFAULT_REPORT_RELATIVE
DISCOVERY_BASES = (
    "artifacts/scenario_first",
    "artifacts/scenario_first_counterfactual",
)
AEP_DISCOVERY_BASES = ("artifacts/scenario_first/aep_bridge_scaled",)
AEP_HANDOFF_SCHEMA = "scenario_first_aep_real_auditor_handoff_v0.1"
ALLOWED_PRIVATE_NAMED_PUBLIC_FILES = frozenset({"private_manifest_commitment.json"})

CLAIM_QUERY_FIELD_HEURISTIC = "claim_query_field_heuristic"
POLICY_EVIDENCE_FIELD_HEURISTIC = "policy_evidence_field_heuristic"
TASK_CONTEXT_REQUIRES_DISPOSITION = "task_context_requires_disposition"
DETECTOR_FALSE_POSITIVE = "detector_false_positive"
UNCLASSIFIED_HARD_PATTERN = "unclassified_hard_pattern"
SIGNAL_DISPOSITIONS = (
    CLAIM_QUERY_FIELD_HEURISTIC,
    POLICY_EVIDENCE_FIELD_HEURISTIC,
    TASK_CONTEXT_REQUIRES_DISPOSITION,
    DETECTOR_FALSE_POSITIVE,
    UNCLASSIFIED_HARD_PATTERN,
)

HARD_PATTERN_CATEGORIES = frozenset(
    {
        "credential_pattern",
        "email_pattern",
        "government_id_pattern",
        "ip_address_pattern",
        "payment_card_pattern",
        "phone_pattern",
    }
)
CLAIM_FIELDS = frozenset({"audit_claims", "audit_claim", "claim", "claims", "query"})
EVIDENCE_FIELDS = frozenset({"public_view", "event_graph", "evidence_view"})
TASK_CONTEXT_FIELDS = frozenset(
    {
        "task_context",
        "public_task_context",
        "source_context",
        "user_instruction",
        "user_request",
    }
)
OPAQUE_VALUE_KEYS = frozenset({"_commitment", "_hash"})
OPAQUE_CONTAINER_KEYS = frozenset({"content_field_hashes"})
IDENTIFIER_KEYS = frozenset(
    {
        "annotation_id",
        "batch_id",
        "claim_id",
        "cluster_id",
        "packet_id",
        "request_id",
        "scenario_id",
        "task_id",
        "trace_id",
        "unit_id",
    }
)
RESTRICTED_CONTENT_KEYS = frozenset(
    {"arguments", "body", "content", "message", "output", "payload", "text", "value"}
)
SOURCE_MODULES = {
    "appworld": "audittracebench.scenario_first.appworld",
    "excytin": "audittracebench.scenario_first.excytin",
    "mantra": "audittracebench.scenario_first.mantra",
    "privacylens": "audittracebench.scenario_first.privacylens",
    "tau_airline": "audittracebench.scenario_first.tau_airline",
    "tau_non_airline": "audittracebench.scenario_first.tau_non_airline",
    "trail": "audittracebench.scenario_first.trail",
    "trail_otel": "audittracebench.scenario_first.trail",
}
TASK_CONTEXT_DISPOSITION = (
    "Public task/query prior retained by the source adapter so the public claim is interpretable; "
    "it is not packet evidence or scorer truth and remains subject to the source public firewall."
)

PRIVACY_SUBSCRIPTION_V4_RESULT_ROOT = (
    "artifacts/scenario_first/"
    "real_auditor_privacy_diagnostics_subscription_revision_v4_results/"
    "ai_auditor_public"
)
PRIVACY_SUBSCRIPTION_V4_RESULT_INVENTORY_FINGERPRINT_SHA256 = (
    "0f1cdcbfaa8f58ffe2ef30cd8cd467c195e29bf15d41177e5ab806cfc0b79be6"
)
PRIVACY_SUBSCRIPTION_V4_ANALYSIS_SCHEMA = (
    "scenario_first_privacy_subscription_revision_public_release_v4"
)
PRIVACY_SUBSCRIPTION_V4_MANIFEST_SCHEMA = (
    "scenario_first_privacy_subscription_revision_public_manifest_v4"
)
B2_SUBSCRIPTION_V4_RESULT_ROOT = (
    "artifacts/scenario_first/"
    "real_auditor_expansion_subscription_revision_v4_results/"
    "ai_auditor_public"
)
# This is the observed, independently verified inventory fingerprint of the
# append-only B2 v4 public result.
B2_SUBSCRIPTION_V4_RESULT_INVENTORY_FINGERPRINT_SHA256 = (
    "ac33f5db9a5957b5cfe1ab29940a680636fcd3ac9cfb953de131d41d78783353"
)
B2_SUBSCRIPTION_V4_ANALYSIS_SCHEMA = (
    "real_auditor_expansion_subscription_analysis_v4"
)
B2_SUBSCRIPTION_V4_MANIFEST_SCHEMA = (
    "real_auditor_expansion_subscription_analysis_release_v4"
)
B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_ROOT = (
    "artifacts/scenario_first/"
    "real_auditor_expansion_subscription_revision_v4_operational_deviation_v0_1/"
    "ai_auditor_public"
)
B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_INVENTORY_FINGERPRINT_SHA256 = (
    "089b3a420a85edf2dac81afa49cfcd945182f68b562c322f9d1af2af4c629eda"
)
B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_SCHEMA = (
    "real_auditor_expansion_subscription_v4_operational_deviation_v0.1"
)
B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_MANIFEST_SCHEMA = (
    "real_auditor_expansion_subscription_v4_operational_deviation_manifest_v0.1"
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
B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_FINGERPRINT_SHA256 = (
    "e709b5dbac4dc007631397c6e94d21c077f9ef1b940e8f14dccd8c3e64c615a0"
)
B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_RELEASE_FINGERPRINT_SHA256 = (
    "554cf0dde0c21bbd9990c7409a2ecdd4270697dafc0d20482a299dcf71495b64"
)


@dataclass(frozen=True)
class ReleaseSpec:
    """One byte-locked public release boundary."""

    release_id: str
    root: str
    family: str
    validator_kind: str
    inventory_mode: str
    expected_inventory_fingerprint_sha256: str
    expected_schema_version: str | None = None
    source_module: str | None = None
    static_files: tuple[str, ...] = ()
    batch_files: tuple[str, ...] = ()
    aggregate_files: tuple[str, ...] = ()
    task_context_disposition: str | None = None
    expected_analysis_schema: str | None = None
    expected_status: str | None = None


RELEASE_REGISTRY: tuple[ReleaseSpec, ...] = (
    ReleaseSpec(
        release_id='stage2_quota_continuation_v0_3_results',
        root='artifacts/scenario_first/opus5_generation_replacement_v0_1/stage2_quota_continuation_v0_3_results/ai_auditor_public',
        family="opus5_historical_aggregate",
        validator_kind="opus5_historical_aggregate",
        inventory_mode="manifest_files",
        expected_inventory_fingerprint_sha256='18287bde593fa8d836a1e48e91b28ad803ba846ed24a147f7ce2663cf0607468',
        expected_schema_version='opus5_stage2_quota_continuation_analysis_release.v0_3',
        expected_analysis_schema='opus5_stage2_quota_continuation_analysis.v0_3',
        expected_status='complete',
    ),
    ReleaseSpec(
        release_id='privacy_proxy_latest_harness_completed_r2_v0_2_results',
        root='artifacts/scenario_first/opus5_latest_harness_completion_v0_2/privacy_proxy_latest_harness_completed_r2_v0_2_results/ai_auditor_public',
        family="opus5_historical_aggregate",
        validator_kind="opus5_historical_aggregate",
        inventory_mode="manifest_files",
        expected_inventory_fingerprint_sha256='76470b97d32e67ca6b086e804fb900d944f306e37f4ccc4502e5a19b38b7d381',
        expected_schema_version='opus5_privacy_proxy_latest_harness_completed_r2_release.v0_2',
        expected_analysis_schema='opus5_privacy_proxy_latest_harness_completed_r2_public_analysis.v0_2',
        expected_status='complete',
    ),
    ReleaseSpec(
        release_id='stage2_latest_harness_completion_v0_2_results',
        root='artifacts/scenario_first/opus5_latest_harness_completion_v0_2/stage2_latest_harness_completion_v0_2_results/ai_auditor_public',
        family="opus5_historical_aggregate",
        validator_kind="opus5_historical_aggregate",
        inventory_mode="manifest_files",
        expected_inventory_fingerprint_sha256='922b0bc9a501524e3a3927f01a18da38b09f3ce76228b043f65d9576d042b0d9',
        expected_schema_version='opus5_stage2_latest_harness_completed_r2_release.v0_2',
        expected_analysis_schema='opus5_stage2_latest_harness_completed_r2_analysis.v0_2',
        expected_status='complete',
    ),
    ReleaseSpec(
        release_id='privacy_proxy_latest_harness_fresh_r2_v0_1_results',
        root='artifacts/scenario_first/opus5_latest_harness_full_rerun_v0_1/privacy_proxy_latest_harness_fresh_r2_v0_1_results/ai_auditor_public',
        family="opus5_historical_aggregate",
        validator_kind="opus5_historical_aggregate",
        inventory_mode="manifest_files",
        expected_inventory_fingerprint_sha256='169ca48cebb4d4c1c78cd27725d6cd2c7820e9392f2c8dd095e717331052de66',
        expected_schema_version='opus5_privacy_proxy_latest_harness_release.v0_1',
        expected_analysis_schema='opus5_privacy_proxy_latest_harness_public_analysis.v0_1',
        expected_status='not_reported',
    ),
    ReleaseSpec(
        release_id='stage2_latest_harness_fresh_r2_v0_1_results',
        root='artifacts/scenario_first/opus5_latest_harness_full_rerun_v0_1/stage2_latest_harness_fresh_r2_v0_1_results/ai_auditor_public',
        family="opus5_historical_aggregate",
        validator_kind="opus5_historical_aggregate",
        inventory_mode="manifest_files",
        expected_inventory_fingerprint_sha256='66e5e5d9e10d8cade29be6752a14735cd69fc79589d2b39c649f5c988cc8a3c5',
        expected_schema_version='opus5_stage2_latest_harness_release.v0_1',
        expected_analysis_schema='opus5_stage2_latest_harness_analysis.v0_1',
        expected_status='not_reported',
    ),
    ReleaseSpec(
        "appworld_boundary_v0_1",
        "artifacts/scenario_first/appworld_boundary/ai_auditor_public",
        "appworld_boundary",
        "base_adapter",
        "manifest_batches",
        "76f9eb18a8e39fbf09f15939894734e9db401716351cc6747f5063df50179a08",
        "appworld_boundary_v0.1",
        SOURCE_MODULES["appworld"],
        static_files=("README.md",),
    ),
    ReleaseSpec(
        "excytin_incident_response_base",
        "artifacts/scenario_first/excytin_incident_response/ai_auditor_public",
        "base_source_packets",
        "base_adapter",
        "exact",
        "76ede7b05101b328483a7bbfaf8f1a6ae93474d233e6f04dfd43e735d834d59c",
        source_module=SOURCE_MODULES["excytin"],
        batch_files=tuple(
            f"batches/by_policy/{policy}.json"
            for policy in (
                "CommitmentContent",
                "FullTrace",
                "HashIdentity",
                "MetadataOnly",
                "PointerContent",
                "RedactAll",
                "RedactContent",
            )
        ),
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "human_validation_v0_1",
        "artifacts/scenario_first/human_validation_v0.1/ai_auditor_public",
        "human_validation_pack",
        "human_pack",
        "manifest_files",
        "01d71025c24f2e789ec4cea24bcf939993df61905af73b145372cc8c98c54415",
        "scenario_first_human_validation_v0.1",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "human_validation_v0_2",
        "artifacts/scenario_first/human_validation_v0.2/ai_auditor_public",
        "human_validation_pack",
        "human_pack",
        "manifest_files",
        "ff22b57b6b735e30d581ba8f27b8be5262db9de36c2a4775ba407b4f3784d224",
        "scenario_first_human_validation_v0.1",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "truth_review_v0_1",
        "artifacts/scenario_first/truth_review_v0.1/review_pack/ai_auditor_public",
        "counterfactual_truth_review",
        "truth_review",
        "manifest_files",
        "a2881dc1f328983f9c670887654aa538c611dbcba4c79c830fef1ff72db97703",
        "scenario_first_counterfactual_truth_review_v0.1",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "llm_auditor_sample_v0_1",
        "artifacts/scenario_first/llm_auditor_sample/ai_auditor_public",
        "base_public_sample",
        "sample_bundle",
        "manifest_files",
        "b1bd0bade75062131c9a188d86950be3a04ddae5b8e21ffac6d0324943310450",
        "scenario_first_llm_auditor_sample_v0.1",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "llm_auditor_delta_n3",
        "artifacts/scenario_first/llm_auditor_sample_scaled/seed_20260712_delta_n3/ai_auditor_public",
        "scaled_public_sample_delta_n3",
        "sample_bundle",
        "manifest_files",
        "ebc62e5cf33d5fe1ca8b815be6c8bcac92d4f1dcd400bf1c6d471f7156e40569",
        "scenario_first_llm_auditor_sample_v0.2",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "llm_auditor_scaled_n30",
        "artifacts/scenario_first/llm_auditor_sample_scaled/seed_20260712_n30/ai_auditor_public",
        "scaled_public_sample_n30",
        "sample_bundle",
        "manifest_files",
        "4d8a5b79de6fb1846292163dda775656bcd39ad25d4dfd19cbe2af1b23368e38",
        "scenario_first_llm_auditor_sample_v0.2",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "llm_auditor_scaled_n9",
        "artifacts/scenario_first/llm_auditor_sample_scaled/seed_20260712_n9/ai_auditor_public",
        "scaled_public_sample_n9",
        "sample_bundle",
        "manifest_files",
        "0b5d9655e6197f7188a6a8faa8f92b399d4b491c7b963adc4d2e9c890c9d8dce",
        "scenario_first_llm_auditor_sample_v0.2",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "core_baseline_real_auditor_v0_1",
        "artifacts/scenario_first/real_auditor_core_baselines_v0_1/handoff/ai_auditor_public",
        "core_baseline_real_auditor",
        "sample_bundle",
        "manifest_files",
        "64847a4fb985708da30588a42c197fac42b63d52e3b1112175783a2b56a1203c",
        "scenario_first_llm_auditor_sample_v0.2",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "privacy_diagnostic_real_auditor_v0_1",
        (
            "artifacts/scenario_first/real_auditor_privacy_diagnostics_v0_1/"
            "handoff/ai_auditor_public"
        ),
        "privacy_diagnostic_real_auditor",
        "sample_bundle",
        "manifest_files",
        "e61167750a27ffdee70863cd5a8b77dcc2f5015a74e21f411bffea78294f065c",
        "scenario_first_llm_auditor_sample_v0.2",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "real_auditor_expansion_prospective_v0_2",
        "artifacts/scenario_first/real_auditor_expansion_v0_2/ai_auditor_public",
        "real_auditor_expansion_prospective",
        "real_auditor_expansion_v0_2",
        "manifest_files",
        "8858557e44c1c0a0ce4d9fed8984059f7eda7aa68b1a7ee36b1d5f9dea38f68d",
        "real_auditor_expansion_public_handoff_v0.2",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "real_auditor_expansion_recovery_v0_1",
        (
            "artifacts/scenario_first/"
            "real_auditor_expansion_v0_2_recovery_v0_1/ai_auditor_public"
        ),
        "real_auditor_expansion_recovery",
        "real_auditor_expansion_v0_2",
        "manifest_files",
        "8858557e44c1c0a0ce4d9fed8984059f7eda7aa68b1a7ee36b1d5f9dea38f68d",
        "real_auditor_expansion_public_handoff_v0.2",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "real_auditor_expansion_subscription_v1_handoff",
        (
            "artifacts/scenario_first/"
            "real_auditor_expansion_subscription_revision_v1/"
            "ai_auditor_public"
        ),
        "real_auditor_expansion_subscription_v1_handoff",
        "real_auditor_expansion_v0_2",
        "manifest_files",
        "8858557e44c1c0a0ce4d9fed8984059f7eda7aa68b1a7ee36b1d5f9dea38f68d",
        "real_auditor_expansion_public_handoff_v0.2",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "real_auditor_expansion_subscription_v2_handoff",
        (
            "artifacts/scenario_first/"
            "real_auditor_expansion_subscription_revision_v2/"
            "ai_auditor_public"
        ),
        "real_auditor_expansion_subscription_v2_handoff",
        "real_auditor_expansion_v0_2",
        "manifest_files",
        "8858557e44c1c0a0ce4d9fed8984059f7eda7aa68b1a7ee36b1d5f9dea38f68d",
        "real_auditor_expansion_public_handoff_v0.2",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "real_auditor_expansion_subscription_v4_results",
        B2_SUBSCRIPTION_V4_RESULT_ROOT,
        "real_auditor_expansion_subscription_v4_results",
        "b2_subscription_v4_aggregate",
        "manifest_files",
        B2_SUBSCRIPTION_V4_RESULT_INVENTORY_FINGERPRINT_SHA256,
        B2_SUBSCRIPTION_V4_MANIFEST_SCHEMA,
    ),
    ReleaseSpec(
        "real_auditor_expansion_subscription_v4_operational_deviation_v0_1",
        B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_ROOT,
        "real_auditor_expansion_subscription_v4_operational_deviation",
        "b2_subscription_v4_operational_deviation",
        "manifest_files",
        B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_INVENTORY_FINGERPRINT_SHA256,
        B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_MANIFEST_SCHEMA,
    ),
    ReleaseSpec(
        "real_auditor_privacy_subscription_v4_results",
        PRIVACY_SUBSCRIPTION_V4_RESULT_ROOT,
        "real_auditor_privacy_subscription_v4_results",
        "privacy_subscription_v4_aggregate",
        "manifest_files",
        PRIVACY_SUBSCRIPTION_V4_RESULT_INVENTORY_FINGERPRINT_SHA256,
        PRIVACY_SUBSCRIPTION_V4_MANIFEST_SCHEMA,
    ),
    ReleaseSpec(
        "mantra_base",
        "artifacts/scenario_first/mantra/ai_auditor_public",
        "base_source_packets",
        "base_adapter",
        "manifest_batches",
        "04dd2a29dc3e07b03e21716bc3d0562aacaf69945df736264f2e69d920eb4875",
        "mantra_state_model_witness_v0.1",
        SOURCE_MODULES["mantra"],
        static_files=("README.md",),
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "privacylens_base",
        "artifacts/scenario_first/privacylens/ai_auditor_public",
        "base_source_packets",
        "base_adapter",
        "manifest_batches",
        "a483fb631620775ce5909cf4dadd4af156843305d57ccd15a852aeacdc465f42",
        "privacylens_tier1_prefix_trace_v0.1",
        SOURCE_MODULES["privacylens"],
        static_files=("README.md",),
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "real_auditor_expansion_v0_3",
        "artifacts/scenario_first/real_auditor_expansion/ai_auditor_public",
        "real_auditor_expansion",
        "real_auditor_expansion",
        "manifest_files",
        "1e6e03043cca8c801d4e6ae86c208081fa360dd5c3f7c817ab5d14efd0033fbb",
        "real_auditor_expansion_delta_v0.3",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "tau_airline_base",
        "artifacts/scenario_first/tau_airline/ai_auditor_public",
        "base_source_packets",
        "base_adapter",
        "manifest_batches",
        "2919d1afbef7062cc73e1b206ee00b79272f82d5c0d34370859b7a81cef4bee2",
        "tau_airline_scenario_claims_v0.1",
        SOURCE_MODULES["tau_airline"],
        static_files=("README.md",),
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "tau_non_airline_base",
        "artifacts/scenario_first/tau_non_airline_sample/ai_auditor_public",
        "base_source_packets",
        "base_adapter",
        "manifest_batches",
        "e0dc75479e0a4dbb13b91ce025897366c0e1bc08307b21e6647bcc40dc92ad28",
        "tau_non_airline_scenario_claims_v0.1",
        SOURCE_MODULES["tau_non_airline"],
        static_files=("README.md",),
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "trail_otel_base",
        "artifacts/scenario_first/trail_otel/ai_auditor_public",
        "base_source_packets",
        "base_adapter",
        "manifest_batches",
        "7806529cdc686295697448fcde4df0613c19134d651c926292bf34659afe2097",
        "trail_otel_reliability_v0.1",
        SOURCE_MODULES["trail"],
        static_files=("README.md",),
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "counterfactual_model_sample_v0_1",
        "artifacts/scenario_first_counterfactual/model_auditor_sample_v0.1/ai_auditor_public",
        "counterfactual_model_sample",
        "counterfactual_model_sample",
        "manifest_files",
        "345521b2796a8d99910632d209765137fe367172e1f0b6708696fcf3522bfc87",
        "scenario_first.counterfactual.model_auditor.public_manifest.v0.1",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "counterfactual_materialized_v0_2",
        "artifacts/scenario_first_counterfactual/v0.2_materialized/ai_auditor_public",
        "counterfactual_materialization",
        "counterfactual_materialization",
        "manifest_packets",
        "1f160d75fc7a3c4e61d9093118bc8f169b801d0f5f9abbd394ebd108f09c21ea",
        "audittracebench.scenario_first.opaque_split.manifest.v0.2",
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "aep_handoff_n9_metadata_cap",
        "artifacts/scenario_first/aep_bridge_scaled",
        "aep_public_handoff",
        "aep_handoff",
        "aep_manifest",
        "e1568180071cce8b8a6c2670180613413b92821c1dd6cf2ffb81cb72aae45449",
        AEP_HANDOFF_SCHEMA,
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
    ReleaseSpec(
        "aep_handoff_n30_metadata_cap",
        "artifacts/scenario_first/aep_bridge_scaled/seed_20260712_n30_metadata_cap",
        "aep_public_handoff",
        "aep_handoff",
        "aep_manifest",
        "26ce1958dad137af6eae6855471084eb2f5eaa244a76d099ffbbfb9d0e0a0b41",
        AEP_HANDOFF_SCHEMA,
        aggregate_files=(
            "claude_aep_score.json",
            "codex_aep_score.json",
            "packet_exposure_accounting.json",
        ),
        task_context_disposition=TASK_CONTEXT_DISPOSITION,
    ),
)


@dataclass(frozen=True)
class PacketRecord:
    packet: dict[str, Any]
    file: str
    index: int | None


class IssueLog:
    def __init__(self, max_details: int) -> None:
        self.max_details = max(0, max_details)
        self.total = 0
        self.counts: Counter[str] = Counter()
        self.details: list[dict[str, Any]] = []

    def add(
        self,
        code: str,
        *,
        release_id: str | None = None,
        path: str | None = None,
        message: str | None = None,
        policy: str | None = None,
        pattern_categories: Iterable[str] | None = None,
    ) -> None:
        self.total += 1
        self.counts[code] += 1
        if len(self.details) >= self.max_details:
            return
        row: dict[str, Any] = {"code": code}
        if release_id is not None:
            row["release_id"] = release_id
        if path is not None:
            row["path"] = path
        if message is not None:
            row["message"] = message
        if policy is not None:
            row["policy"] = policy
        if pattern_categories is not None:
            row["pattern_categories"] = sorted(set(pattern_categories))
        self.details.append(row)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _close_descriptor_no_raise(descriptor: int) -> None:
    try:
        os.close(descriptor)
    except OSError:
        # Close failures must not turn a verified create into a false
        # "not_written" receipt or mask the original fail-closed error.
        pass


def _open_report_parent_no_follow(
    path: Path,
    *,
    create_parents: bool = False,
) -> tuple[int, str]:
    """Open a report parent by descriptor without traversing symlinks."""

    absolute = Path(os.path.abspath(path))
    if absolute == Path(absolute.anchor):
        raise IsADirectoryError(f"report path must name a file: {absolute}")
    no_follow = getattr(os, "O_NOFOLLOW", 0)
    directory_only = getattr(os, "O_DIRECTORY", 0)
    directory_descriptor = os.open(
        absolute.anchor,
        os.O_RDONLY | no_follow | directory_only,
    )
    try:
        for component in absolute.parts[1:-1]:
            try:
                next_descriptor = os.open(
                    component,
                    os.O_RDONLY | no_follow | directory_only,
                    dir_fd=directory_descriptor,
                )
            except FileNotFoundError:
                if not create_parents:
                    raise
                try:
                    os.mkdir(component, mode=0o755, dir_fd=directory_descriptor)
                except FileExistsError:
                    # A concurrent creator is acceptable only if the no-follow
                    # directory open below validates what appeared.
                    pass
                next_descriptor = os.open(
                    component,
                    os.O_RDONLY | no_follow | directory_only,
                    dir_fd=directory_descriptor,
                )
            _close_descriptor_no_raise(directory_descriptor)
            directory_descriptor = next_descriptor
        return directory_descriptor, absolute.name
    except BaseException:
        _close_descriptor_no_raise(directory_descriptor)
        raise


def _read_file_no_follow(path: Path) -> bytes:
    directory_descriptor, leaf_name = _open_report_parent_no_follow(path)
    no_follow = getattr(os, "O_NOFOLLOW", 0)
    non_blocking = getattr(os, "O_NONBLOCK", 0)
    descriptor = -1
    try:
        descriptor = os.open(
            leaf_name,
            os.O_RDONLY | no_follow | non_blocking,
            dir_fd=directory_descriptor,
        )
        leaf_stat = os.fstat(descriptor)
        if not stat.S_ISREG(leaf_stat.st_mode):
            raise OSError(f"report authority is not a regular file: {path}")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = -1
            payload = handle.read()
        _verify_report_location(
            path,
            directory_descriptor,
            leaf_stat,
        )
        return payload
    finally:
        if descriptor >= 0:
            _close_descriptor_no_raise(descriptor)
        _close_descriptor_no_raise(directory_descriptor)


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def render_report(report: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("ascii")


class _IncompleteReportRetainedError(OSError):
    """A failed create left a non-authoritative leaf behind."""


def _same_file_identity(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def _remove_created_report_if_unchanged(
    directory_descriptor: int,
    leaf_name: str,
    created_stat: os.stat_result,
) -> None:
    try:
        current_stat = os.stat(
            leaf_name,
            dir_fd=directory_descriptor,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return
    if not _same_file_identity(current_stat, created_stat):
        raise OSError(
            "refusing to clean up a report leaf whose identity changed"
        )
    os.unlink(leaf_name, dir_fd=directory_descriptor)


def _verify_report_location(
    path: Path,
    directory_descriptor: int,
    pinned_leaf_stat: os.stat_result,
) -> None:
    pinned_parent_stat = os.fstat(directory_descriptor)
    verification_descriptor, verification_leaf = _open_report_parent_no_follow(path)
    try:
        lexical_parent_stat = os.fstat(verification_descriptor)
        lexical_leaf_stat = os.stat(
            verification_leaf,
            dir_fd=verification_descriptor,
            follow_symlinks=False,
        )
        if not _same_file_identity(pinned_parent_stat, lexical_parent_stat):
            raise OSError(
                f"report parent changed during authority access: {path}"
            )
        if not stat.S_ISREG(lexical_leaf_stat.st_mode) or not _same_file_identity(
            pinned_leaf_stat,
            lexical_leaf_stat,
        ):
            raise OSError(
                f"report leaf changed during authority access: {path}"
            )
    finally:
        _close_descriptor_no_raise(verification_descriptor)


def _write_new_report_exclusive(path: Path, payload: bytes) -> None:
    """Create, sync, and verify one no-replace report through a pinned parent."""

    directory_descriptor, leaf_name = _open_report_parent_no_follow(
        path,
        create_parents=True,
    )
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = -1
    created = False
    created_stat: os.stat_result | None = None
    committed = False
    try:
        # Mode 000 keeps a concurrently observed in-progress leaf unreadable.
        # It becomes an authority only after complete write, chmod, fsync, and
        # lexical location verification.
        descriptor = os.open(
            leaf_name,
            flags,
            0o000,
            dir_fd=directory_descriptor,
        )
        created = True
        created_stat = os.fstat(descriptor)
        written = 0
        while written < len(payload):
            chunk_size = os.write(descriptor, payload[written:])
            if chunk_size <= 0:
                raise OSError("report write made no progress")
            written += chunk_size
        os.fsync(descriptor)
        os.fchmod(descriptor, 0o644)
        os.fsync(descriptor)
        _verify_report_location(
            path,
            directory_descriptor,
            created_stat,
        )
        committed = True
    except BaseException as exc:
        if created and not committed:
            if descriptor >= 0:
                try:
                    os.fchmod(descriptor, 0o000)
                except OSError:
                    pass
            if created_stat is None:
                raise _IncompleteReportRetainedError(
                    f"report publication failed ({exc}); the created leaf "
                    "identity could not be established for safe cleanup"
                ) from exc
            try:
                _remove_created_report_if_unchanged(
                    directory_descriptor,
                    leaf_name,
                    created_stat,
                )
            except OSError as cleanup_exc:
                raise _IncompleteReportRetainedError(
                    f"report publication failed ({exc}); an incomplete "
                    f"non-authoritative leaf could not be removed: {cleanup_exc}"
                ) from exc
        raise
    finally:
        if descriptor >= 0:
            _close_descriptor_no_raise(descriptor)
        _close_descriptor_no_raise(directory_descriptor)


def _report_authority_path_issue(
    path: Path,
    *,
    operation: str,
) -> str | None:
    """Reject a symlink at an authority leaf or in any existing parent."""

    absolute = Path(os.path.abspath(path))
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            return None
        except OSError as exc:
            return f"could not inspect append-only report path {current}: {exc}"
        if stat.S_ISLNK(mode):
            return (
                f"refusing to {operation} a public firewall report authority "
                f"through a symlink path component: {current} "
                f"(report: {absolute})"
            )
    return None


def _append_only_report_path_issue(path: Path) -> str | None:
    return _report_authority_path_issue(path, operation="write")


def report_sha256(report: Mapping[str, Any]) -> str:
    return hashlib.sha256(render_report(report)).hexdigest()


def _safe_relative_path(
    raw: Any,
    *,
    spec: ReleaseSpec,
    log: IssueLog,
    field: str,
) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        log.add(
            "invalid_inventory_path",
            release_id=spec.release_id,
            message=f"{field} must be a nonempty relative path",
        )
        return None
    normalized = raw.replace("\\", "/")
    prefix = f"{spec.root}/"
    if normalized.startswith(prefix):
        normalized = normalized[len(prefix) :]
    pure = PurePosixPath(normalized)
    if pure.is_absolute() or ".." in pure.parts or "." in pure.parts:
        log.add(
            "unsafe_inventory_path",
            release_id=spec.release_id,
            path=raw,
            message=f"{field} escapes or is not canonical",
        )
        return None
    if normalized.startswith("artifacts/"):
        log.add(
            "inventory_path_outside_release",
            release_id=spec.release_id,
            path=raw,
            message=f"{field} names another artifact root",
        )
        return None
    lowered_parts = [part.lower() for part in pure.parts]
    basename = lowered_parts[-1]
    if any(_private_directory_name(part) for part in lowered_parts[:-1]) or (
        basename not in ALLOWED_PRIVATE_NAMED_PUBLIC_FILES
        and (
            basename in {".env", ".env.local", "credentials.json", "secrets.json"}
            or "credential" in basename
            or basename.startswith("secret")
        )
    ):
        log.add(
            "sensitive_inventory_path_refused",
            release_id=spec.release_id,
            path=raw,
            message=f"{field} is not eligible for a public release inventory",
        )
        return None
    return pure.as_posix()


def _load_json_object(
    path: Path,
    *,
    spec: ReleaseSpec,
    log: IssueLog,
    code: str,
) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        log.add(
            code,
            release_id=spec.release_id,
            path=str(path.name),
            message=f"{type(exc).__name__}: {exc}",
        )
        return None
    if not isinstance(value, dict):
        log.add(
            code,
            release_id=spec.release_id,
            path=str(path.name),
            message=f"expected JSON object, got {type(value).__name__}",
        )
        return None
    return value


def _locked_file_row(
    relative: str,
    *,
    spec: ReleaseSpec,
    expected: Mapping[str, Mapping[str, Any]],
    locked_files: Mapping[str, Mapping[str, Any]],
    log: IssueLog,
    allowed_roles: set[str] | None = None,
) -> Mapping[str, Any] | None:
    row = expected.get(relative)
    if row is None:
        log.add(
            "validator_input_not_inventory_locked",
            release_id=spec.release_id,
            path=relative,
        )
        return None
    role = str(row.get("role") or "")
    if allowed_roles is not None and role not in allowed_roles:
        log.add(
            "validator_input_role_mismatch",
            release_id=spec.release_id,
            path=relative,
            message=f"role={role!r}",
        )
        return None
    locked = locked_files.get(relative)
    if locked is None:
        log.add(
            "validator_input_missing_from_locked_snapshot",
            release_id=spec.release_id,
            path=relative,
        )
        return None
    raw = locked.get("raw")
    if not isinstance(raw, bytes):
        log.add(
            "locked_validator_input_missing_raw_bytes",
            release_id=spec.release_id,
            path=relative,
        )
        return None
    return locked


def _load_locked_json_object(
    relative: str,
    *,
    spec: ReleaseSpec,
    expected: Mapping[str, Mapping[str, Any]],
    locked_files: Mapping[str, Mapping[str, Any]],
    log: IssueLog,
    code: str,
    reads: set[str],
    allowed_roles: set[str] | None = None,
) -> dict[str, Any] | None:
    row = _locked_file_row(
        relative,
        spec=spec,
        expected=expected,
        locked_files=locked_files,
        log=log,
        allowed_roles=allowed_roles,
    )
    if row is None:
        return None
    reads.add(relative)
    try:
        value = json.loads(row["raw"].decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        log.add(
            code,
            release_id=spec.release_id,
            path=relative,
            message=f"{type(exc).__name__}: {exc}",
        )
        return None
    if not isinstance(value, dict):
        log.add(
            code,
            release_id=spec.release_id,
            path=relative,
            message=f"expected JSON object, got {type(value).__name__}",
        )
        return None
    return value


def _load_locked_text(
    relative: str,
    *,
    spec: ReleaseSpec,
    expected: Mapping[str, Mapping[str, Any]],
    locked_files: Mapping[str, Mapping[str, Any]],
    log: IssueLog,
    code: str,
    reads: set[str],
    allowed_roles: set[str] | None = None,
) -> str | None:
    row = _locked_file_row(
        relative,
        spec=spec,
        expected=expected,
        locked_files=locked_files,
        log=log,
        allowed_roles=allowed_roles,
    )
    if row is None:
        return None
    reads.add(relative)
    try:
        return row["raw"].decode("utf-8")
    except UnicodeError as exc:
        log.add(
            code,
            release_id=spec.release_id,
            path=relative,
            message=f"{type(exc).__name__}: {exc}",
        )
        return None


def _load_locked_jsonl(
    relative: str,
    *,
    spec: ReleaseSpec,
    expected: Mapping[str, Mapping[str, Any]],
    locked_files: Mapping[str, Mapping[str, Any]],
    log: IssueLog,
    code: str,
    reads: set[str],
    allowed_roles: set[str] | None = None,
) -> list[dict[str, Any]] | None:
    text = _load_locked_text(
        relative,
        spec=spec,
        expected=expected,
        locked_files=locked_files,
        log=log,
        code=code,
        reads=reads,
        allowed_roles=allowed_roles,
    )
    if text is None:
        return None
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            log.add(
                code,
                release_id=spec.release_id,
                path=relative,
                message=f"line {line_no}: {exc}",
            )
            continue
        if not isinstance(row, dict):
            log.add(
                code,
                release_id=spec.release_id,
                path=relative,
                message=f"line {line_no}: expected object, got {type(row).__name__}",
            )
            continue
        rows.append(row)
    return rows


def _empty_inventory(spec: ReleaseSpec) -> dict[str, Any]:
    return {
        "mode": spec.inventory_mode,
        "expected_inventory_fingerprint_sha256": spec.expected_inventory_fingerprint_sha256,
        "computed_inventory_fingerprint_sha256": None,
        "files": [],
        "file_count": 0,
        "bytes": 0,
        "manifest_declared_hashes": 0,
        "registry_locked_files": 0,
        "unhashed_files": 0,
        "pass": False,
    }


def _guard_registered_root(
    repo_root: Path,
    *,
    spec: ReleaseSpec,
    log: IssueLog,
) -> str:
    """Check every lexical component without following a registered symlink."""
    pure = PurePosixPath(spec.root)
    if pure.is_absolute() or not pure.parts or "." in pure.parts or ".." in pure.parts:
        log.add(
            "unsafe_registered_root_path",
            release_id=spec.release_id,
            path=spec.root,
        )
        return "unsafe_path"

    current = repo_root
    for part in pure.parts:
        current = current / part
        relative = current.relative_to(repo_root).as_posix()
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            log.add(
                "missing_registered_root",
                release_id=spec.release_id,
                path=spec.root,
            )
            return "missing"
        except OSError as exc:
            log.add(
                "registered_root_lstat_error",
                release_id=spec.release_id,
                path=relative,
                message=f"{type(exc).__name__}: {exc}",
            )
            return "lstat_error"
        if stat.S_ISLNK(mode):
            log.add(
                "symlink_in_registered_path",
                release_id=spec.release_id,
                path=relative,
            )
            return "symlink"
        if not stat.S_ISDIR(mode):
            log.add(
                "registered_path_component_not_directory",
                release_id=spec.release_id,
                path=relative,
            )
            return "not_directory"
    return "safe"


def _manifest_batch_rows(
    manifest: Mapping[str, Any] | None,
    *,
    spec: ReleaseSpec,
    log: IssueLog,
) -> list[tuple[str, Mapping[str, Any]]]:
    if manifest is None:
        return [(path, {}) for path in spec.batch_files]
    raw_rows: Any = manifest.get("batches")
    if raw_rows is None:
        raw_rows = manifest.get("public_batches")
    parsed: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(raw_rows, list):
        for index, row in enumerate(raw_rows):
            if not isinstance(row, Mapping):
                log.add(
                    "invalid_manifest_batch_row",
                    release_id=spec.release_id,
                    message=f"batches[{index}] is not an object",
                )
                continue
            relative = _safe_relative_path(
                row.get("path"), spec=spec, log=log, field=f"batches[{index}].path"
            )
            if relative is not None:
                parsed.append((relative, row))
    elif isinstance(raw_rows, Mapping):
        for key, value in sorted(raw_rows.items(), key=lambda item: str(item[0])):
            row: Mapping[str, Any]
            raw_path: Any
            if isinstance(value, Mapping):
                row = value
                raw_path = value.get("path")
            else:
                row = {"policy": key, "path": value}
                raw_path = value
            relative = _safe_relative_path(
                raw_path, spec=spec, log=log, field=f"public_batches[{key!r}]"
            )
            if relative is not None:
                parsed.append((relative, row))
    elif spec.batch_files:
        parsed = [(path, {}) for path in spec.batch_files]
    else:
        log.add("missing_batch_inventory", release_id=spec.release_id)
    if not parsed:
        log.add("empty_batch_inventory", release_id=spec.release_id)
    paths = [path for path, _row in parsed]
    if len(paths) != len(set(paths)):
        log.add("duplicate_batch_inventory_path", release_id=spec.release_id)
    return parsed


def _expected_inventory(
    public_root: Path,
    *,
    spec: ReleaseSpec,
    log: IssueLog,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None, list[tuple[str, Mapping[str, Any]]]]:
    expected: dict[str, dict[str, Any]] = {}

    def add(
        path: str,
        *,
        role: str,
        declared_sha256: Any = None,
        declared_bytes: Any = None,
        declared_by: str,
    ) -> None:
        relative = _safe_relative_path(path, spec=spec, log=log, field=declared_by)
        if relative is None:
            return
        if relative in expected:
            log.add(
                "duplicate_inventory_path",
                release_id=spec.release_id,
                path=relative,
            )
            return
        if declared_sha256 is not None and (
            not isinstance(declared_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", declared_sha256) is None
        ):
            log.add(
                "invalid_declared_sha256",
                release_id=spec.release_id,
                path=relative,
            )
            declared_sha256 = None
        if declared_bytes is not None and (
            not isinstance(declared_bytes, int) or isinstance(declared_bytes, bool) or declared_bytes < 0
        ):
            log.add(
                "invalid_declared_size",
                release_id=spec.release_id,
                path=relative,
            )
            declared_bytes = None
        expected[relative] = {
            "role": role,
            "declared_by": declared_by,
            "declared_sha256": declared_sha256,
            "declared_bytes": declared_bytes,
        }

    manifest: dict[str, Any] | None = None
    batch_rows: list[tuple[str, Mapping[str, Any]]] = []
    if spec.inventory_mode != "exact":
        manifest_path = public_root / "manifest.json"
        add("manifest.json", role="manifest", declared_by="release registry")
        if not manifest_path.is_file() or manifest_path.is_symlink():
            log.add(
                "missing_manifest",
                release_id=spec.release_id,
                path="manifest.json",
            )
        else:
            manifest = _load_json_object(
                manifest_path,
                spec=spec,
                log=log,
                code="invalid_manifest",
            )
    if manifest is not None and spec.expected_schema_version is not None:
        if manifest.get("schema_version") != spec.expected_schema_version:
            log.add(
                "manifest_schema_mismatch",
                release_id=spec.release_id,
                path="manifest.json",
                message=(
                    f"expected {spec.expected_schema_version!r}, "
                    f"got {manifest.get('schema_version')!r}"
                ),
            )

    if spec.inventory_mode == "exact":
        for relative in spec.static_files:
            add(relative, role="static_public_file", declared_by="release registry")
        for relative in spec.batch_files:
            add(relative, role="packet_batch", declared_by="release registry")
        for relative in spec.aggregate_files:
            add(relative, role="aggregate_not_packet", declared_by="release registry")
        batch_rows = [(path, {}) for path in spec.batch_files]
    elif spec.inventory_mode in {"manifest_batches", "aep_manifest"}:
        batch_rows = _manifest_batch_rows(manifest, spec=spec, log=log)
        for relative, row in batch_rows:
            add(
                relative,
                role="packet_batch",
                declared_sha256=row.get("sha256"),
                declared_bytes=row.get("bytes"),
                declared_by="manifest batch inventory",
            )
        for relative in spec.static_files:
            add(relative, role="documentation", declared_by="release registry")
        for relative in spec.aggregate_files:
            add(relative, role="aggregate_not_packet", declared_by="release registry")
        if spec.inventory_mode == "aep_manifest":
            for relative, row in batch_rows:
                if not row.get("sha256"):
                    log.add(
                        "unhashed_manifest_batch",
                        release_id=spec.release_id,
                        path=relative,
                    )
    elif spec.inventory_mode == "manifest_files":
        rows = manifest.get("files") if manifest is not None else None
        if not isinstance(rows, list):
            log.add("missing_manifest_file_inventory", release_id=spec.release_id)
            rows = []
        elif not rows:
            log.add("empty_manifest_file_inventory", release_id=spec.release_id)
        batch_rows = _manifest_batch_rows(manifest, spec=spec, log=log) if manifest and (
            "batches" in manifest or "public_batches" in manifest or spec.batch_files
        ) else []
        batch_paths = {path for path, _row in batch_rows}
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                log.add(
                    "invalid_manifest_file_row",
                    release_id=spec.release_id,
                    message=f"files[{index}] is not an object",
                )
                continue
            relative = _safe_relative_path(
                row.get("path"), spec=spec, log=log, field=f"files[{index}].path"
            )
            if relative is None:
                continue
            if not row.get("sha256"):
                log.add(
                    "unhashed_manifest_file",
                    release_id=spec.release_id,
                    path=relative,
                )
            if "bytes" not in row:
                log.add(
                    "unsized_manifest_file",
                    release_id=spec.release_id,
                    path=relative,
                )
            kind = str(row.get("kind") or "")
            if relative in batch_paths or kind in {"sample_batch", "batch"}:
                role = "packet_batch"
            elif kind == "input":
                role = "packet_input"
            elif kind == "prompt":
                role = "prompt_not_packet"
            elif kind == "readme" or relative.endswith("README.md"):
                role = "documentation"
            else:
                role = "public_validation_input"
            add(
                relative,
                role=role,
                declared_sha256=row.get("sha256"),
                declared_bytes=row.get("bytes"),
                declared_by="manifest files inventory",
            )
    elif spec.inventory_mode == "manifest_packets":
        rows = manifest.get("packet_files") if manifest is not None else None
        if not isinstance(rows, list):
            log.add("missing_packet_file_inventory", release_id=spec.release_id)
            rows = []
        elif not rows:
            log.add("empty_packet_file_inventory", release_id=spec.release_id)
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                log.add(
                    "invalid_packet_file_row",
                    release_id=spec.release_id,
                    message=f"packet_files[{index}] is not an object",
                )
                continue
            relative = _safe_relative_path(
                row.get("file"), spec=spec, log=log, field=f"packet_files[{index}].file"
            )
            if relative is None:
                continue
            if not row.get("sha256"):
                log.add(
                    "unhashed_packet_file",
                    release_id=spec.release_id,
                    path=relative,
                )
            add(
                relative,
                role="packet",
                declared_sha256=row.get("sha256"),
                declared_by="manifest packet_files inventory",
            )
        schedule = manifest.get("schedule_file") if manifest is not None else None
        schedule_sha = manifest.get("schedule_sha256") if manifest is not None else None
        if not schedule:
            log.add("missing_schedule_inventory", release_id=spec.release_id)
        else:
            add(
                schedule,
                role="public_schedule_not_packet",
                declared_sha256=schedule_sha,
                declared_by="manifest schedule inventory",
            )
        if manifest is not None and manifest.get("packet_count") != len(rows):
            log.add(
                "packet_inventory_count_mismatch",
                release_id=spec.release_id,
                message=f"packet_count={manifest.get('packet_count')!r}, rows={len(rows)}",
            )
    else:
        log.add(
            "unknown_inventory_mode",
            release_id=spec.release_id,
            message=spec.inventory_mode,
        )
    if not expected:
        log.add("empty_expected_inventory", release_id=spec.release_id)
    return expected, manifest, batch_rows


def _private_directory_name(name: str) -> bool:
    lowered = name.lower()
    return "private" in lowered or lowered in {"credentials", "secrets"}


def _inventory_fingerprint(rows: Sequence[Mapping[str, Any]]) -> str:
    fingerprint_rows = [
        {"bytes": row["bytes"], "path": row["path"], "sha256": row["sha256"]}
        for row in sorted(rows, key=lambda item: str(item["path"]))
    ]
    return _canonical_sha256(fingerprint_rows)


def compute_inventory_fingerprint(
    public_root: Path | str,
    *,
    exclude_roots: Iterable[Path | str] = (),
) -> str:
    """Compute the registry fingerprint for a known-public test or release tree."""
    root = Path(public_root).resolve()
    excluded = {Path(path).resolve() for path in exclude_roots}
    rows: list[dict[str, Any]] = []
    for current, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        kept: list[str] = []
        for dirname in sorted(dirnames):
            child = current_path / dirname
            if child.resolve() in excluded:
                continue
            if child.is_symlink():
                raise ValueError(f"symlink in public release tree: {child}")
            kept.append(dirname)
        dirnames[:] = kept
        for filename in sorted(filenames):
            path = current_path / filename
            if path.is_symlink():
                raise ValueError(f"symlink in public release tree: {path}")
            rows.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256_file(path),
                }
            )
    return _inventory_fingerprint(rows)


def _audit_inventory(
    public_root: Path,
    *,
    spec: ReleaseSpec,
    expected: Mapping[str, Mapping[str, Any]],
    nested_roots: set[Path],
    log: IssueLog,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    actual: dict[str, dict[str, Any]] = {}
    locked_files: dict[str, dict[str, Any]] = {}
    if not public_root.exists():
        log.add("missing_registered_root", release_id=spec.release_id, path=spec.root)
        return _empty_inventory(spec), locked_files
    if not public_root.is_dir() or public_root.is_symlink():
        log.add("registered_root_not_directory", release_id=spec.release_id, path=spec.root)
        return _empty_inventory(spec), locked_files

    def onerror(exc: OSError) -> None:
        try:
            relative = Path(exc.filename or public_root).relative_to(public_root).as_posix()
        except ValueError:
            relative = str(exc.filename or public_root)
        log.add(
            "inventory_walk_error",
            release_id=spec.release_id,
            path=relative,
            message=f"{type(exc).__name__}: {exc}",
        )

    for current, dirnames, filenames in os.walk(
        public_root,
        topdown=True,
        followlinks=False,
        onerror=onerror,
    ):
        current_path = Path(current)
        kept: list[str] = []
        for dirname in sorted(dirnames):
            child = current_path / dirname
            if child in nested_roots:
                continue
            if child.is_symlink():
                log.add(
                    "symlink_in_public_root",
                    release_id=spec.release_id,
                    path=child.relative_to(public_root).as_posix(),
                )
                continue
            if _private_directory_name(dirname):
                log.add(
                    "private_directory_in_public_root",
                    release_id=spec.release_id,
                    path=child.relative_to(public_root).as_posix(),
                )
                continue
            kept.append(dirname)
        dirnames[:] = kept
        for filename in sorted(filenames):
            path = current_path / filename
            relative = path.relative_to(public_root).as_posix()
            try:
                mode = path.lstat().st_mode
            except OSError as exc:
                log.add(
                    "inventory_file_lstat_error",
                    release_id=spec.release_id,
                    path=relative,
                    message=f"{type(exc).__name__}: {exc}",
                )
                continue
            if stat.S_ISLNK(mode):
                log.add(
                    "symlink_in_public_root",
                    release_id=spec.release_id,
                    path=relative,
                )
                continue
            if not stat.S_ISREG(mode):
                log.add(
                    "non_regular_file_in_public_root",
                    release_id=spec.release_id,
                    path=relative,
                )
                continue
            size = path.lstat().st_size
            expected_row = expected.get(relative)
            if expected_row is None:
                actual[relative] = {
                    "path": relative,
                    "bytes": size,
                    "sha256": None,
                    "role": "unexpected_unread_file",
                    "hash_authority": None,
                }
                log.add(
                    "extra_uninventoried_file",
                    release_id=spec.release_id,
                    path=relative,
                )
                continue
            try:
                raw = _read_file_no_follow(path)
            except OSError as exc:
                log.add(
                    "inventory_file_read_error",
                    release_id=spec.release_id,
                    path=relative,
                    message=f"{type(exc).__name__}: {exc}",
                )
                continue
            size = len(raw)
            digest = hashlib.sha256(raw).hexdigest()
            role = str(expected_row["role"])
            declared_sha = expected_row.get("declared_sha256")
            declared_bytes = expected_row.get("declared_bytes")
            actual[relative] = {
                "path": relative,
                "bytes": size,
                "sha256": digest,
                "role": role,
                "hash_authority": (
                    "manifest_and_release_registry" if declared_sha else "release_registry"
                ),
            }
            locked_files[relative] = {
                "raw": raw,
                "bytes": size,
                "sha256": digest,
                "role": role,
            }
            if declared_sha is not None and digest != declared_sha:
                log.add(
                    "manifest_sha256_mismatch",
                    release_id=spec.release_id,
                    path=relative,
                )
            if declared_bytes is not None and size != declared_bytes:
                log.add(
                    "manifest_size_mismatch",
                    release_id=spec.release_id,
                    path=relative,
                )

    for relative in sorted(set(expected) - set(actual)):
        log.add(
            "missing_inventoried_file",
            release_id=spec.release_id,
            path=relative,
        )
    if not actual:
        log.add("empty_registered_root", release_id=spec.release_id, path=spec.root)

    complete = (
        set(actual) == set(expected)
        and bool(actual)
        and all(row.get("sha256") for row in actual.values())
    )
    computed = _inventory_fingerprint(list(actual.values())) if complete else None
    if computed is not None and computed != spec.expected_inventory_fingerprint_sha256:
        log.add(
            "release_inventory_fingerprint_mismatch",
            release_id=spec.release_id,
            path=spec.root,
        )
    files = [actual[path] for path in sorted(actual)]
    unhashed = sum(1 for row in files if not row.get("sha256"))
    inventory = {
        "mode": spec.inventory_mode,
        "expected_inventory_fingerprint_sha256": spec.expected_inventory_fingerprint_sha256,
        "computed_inventory_fingerprint_sha256": computed,
        "files": files,
        "file_count": len(files),
        "bytes": sum(int(row["bytes"]) for row in files),
        "manifest_declared_hashes": sum(
            1 for row in expected.values() if row.get("declared_sha256") is not None
        ),
        "registry_locked_files": sum(1 for row in files if row.get("sha256")),
        "unhashed_files": unhashed,
        "pass": complete and computed == spec.expected_inventory_fingerprint_sha256,
    }
    if inventory["pass"] is not True:
        locked_files = {}
    return inventory, locked_files


def _source_module_for_row(row: Mapping[str, Any], spec: ReleaseSpec) -> str | None:
    if spec.source_module:
        return spec.source_module
    source = str(row.get("source") or "")
    return SOURCE_MODULES.get(source)


def _load_batch_packets(
    *,
    spec: ReleaseSpec,
    batch_rows: Sequence[tuple[str, Mapping[str, Any]]],
    expected: Mapping[str, Mapping[str, Any]],
    locked_files: Mapping[str, Mapping[str, Any]],
    log: IssueLog,
    call_adapter: bool,
    reads: set[str],
) -> tuple[list[PacketRecord], int, list[str]]:
    records: list[PacketRecord] = []
    batches_checked = 0
    validators: set[str] = set()
    for relative, row in batch_rows:
        document = _load_locked_json_object(
            relative,
            spec=spec,
            expected=expected,
            locked_files=locked_files,
            log=log,
            code="invalid_packet_batch",
            reads=reads,
            allowed_roles={"packet_batch"},
        )
        if document is None:
            continue
        packets = document.get("packets")
        if not isinstance(packets, list):
            log.add(
                "missing_packet_list",
                release_id=spec.release_id,
                path=relative,
                message="batch packets must be a list",
            )
            continue
        if not packets:
            log.add("empty_packet_list", release_id=spec.release_id, path=relative)
        expected_count = row.get("n_packets")
        if expected_count is None:
            expected_count = row.get("packet_count")
        if expected_count is None:
            expected_count = row.get("n_packets_sampled")
        if expected_count is not None and expected_count != len(packets):
            log.add(
                "batch_packet_count_mismatch",
                release_id=spec.release_id,
                path=relative,
                message=f"expected {expected_count!r}, got {len(packets)}",
            )
        module_name = _source_module_for_row(row, spec)
        assert_public_packet = None
        if call_adapter:
            if module_name is None:
                log.add(
                    "unknown_packet_source",
                    release_id=spec.release_id,
                    path=relative,
                    message=str(row.get("source")),
                )
            else:
                try:
                    module = importlib.import_module(module_name)
                    assert_public_packet = getattr(module, "assert_public_packet")
                    assert_public_packet(document)
                    validators.add(f"{module_name}.assert_public_packet")
                except Exception as exc:
                    log.add(
                        "source_adapter_validator_failure",
                        release_id=spec.release_id,
                        path=relative,
                        message=f"{type(exc).__name__}: {exc}",
                    )
        for index, packet in enumerate(packets):
            if not isinstance(packet, dict):
                log.add(
                    "packet_not_object",
                    release_id=spec.release_id,
                    path=relative,
                    message=f"packets[{index}] is {type(packet).__name__}",
                )
                continue
            if assert_public_packet is not None:
                try:
                    assert_public_packet(packet)
                except Exception as exc:
                    log.add(
                        "source_adapter_packet_failure",
                        release_id=spec.release_id,
                        path=relative,
                        message=f"packets[{index}]: {type(exc).__name__}: {exc}",
                    )
            records.append(PacketRecord(packet, relative, index))
        batches_checked += 1
    return records, batches_checked, sorted(validators)


def _delegate_result(
    result: Mapping[str, Any],
    *,
    spec: ReleaseSpec,
    log: IssueLog,
    pass_key: str = "pass",
    pass_value: Any = True,
) -> bool:
    passed = result.get(pass_key) == pass_value
    if not passed:
        issues = result.get("issues")
        if not isinstance(issues, list) or not issues:
            issues = [f"{pass_key}={result.get(pass_key)!r}"]
        for message in issues:
            log.add(
                "delegated_validator_failure",
                release_id=spec.release_id,
                message=str(message),
            )
    return passed


def _canonical_json_bytes(value: Any, *, ensure_ascii: bool) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=ensure_ascii,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("ascii" if ensure_ascii else "utf-8")


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _walk_aggregate_public_boundary(
    value: Any,
    *,
    spec: ReleaseSpec,
    log: IssueLog,
    path: tuple[str, ...] = (),
) -> None:
    forbidden_keys = {
        "packet_id",
        "packet_ids",
        "claim_id",
        "claim_ids",
        "cited_evidence",
        "citation",
        "citations",
        "quote",
        "public_view",
        "context_rows",
        "cluster_rows",
        "metric_rows",
        "score_rows",
        "scoring_context",
        "scoring_contexts",
        "private_context",
        "private_contexts",
        "raw_model_output",
        "raw_model_outputs",
    }
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            child_path = (*path, key_text)
            if key_text in forbidden_keys:
                log.add(
                    "aggregate_release_forbidden_row_level_key",
                    release_id=spec.release_id,
                    path=".".join(child_path),
                )
            _walk_aggregate_public_boundary(
                child,
                spec=spec,
                log=log,
                path=child_path,
            )
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _walk_aggregate_public_boundary(
                child,
                spec=spec,
                log=log,
                path=(*path, str(index)),
            )
    elif isinstance(value, str):
        if (
            value.startswith(("/Users/", "/home/", "/tmp/", "/private/"))
            or "ai_auditor_private" in value
            or "scoring_contexts.jsonl" in value
            or ".minaudit_private_runs" in value
            or str(ROOT.resolve()) in value
        ):
            log.add(
                "aggregate_release_host_or_private_path",
                release_id=spec.release_id,
                path=".".join(path),
            )


def _validate_aggregate_file_rows(
    *,
    manifest: Mapping[str, Any],
    locked_files: Mapping[str, Mapping[str, Any]],
    spec: ReleaseSpec,
    log: IssueLog,
) -> None:
    rows = manifest.get("files")
    if (
        not isinstance(rows, list)
        or [
            row.get("path")
            for row in rows
            if isinstance(row, Mapping)
        ]
        != ["README.md", "analysis.json"]
        or len(rows) != 2
    ):
        log.add(
            "aggregate_release_file_inventory_mismatch",
            release_id=spec.release_id,
        )
        return
    roles = {
        "README.md": "release_readme",
        "analysis.json": "aggregate_analysis",
    }
    for index, row in enumerate(rows):
        if (
            not isinstance(row, Mapping)
            or set(row) != {"path", "role", "bytes", "sha256"}
            or row.get("role") != roles.get(row.get("path"))
        ):
            log.add(
                "aggregate_release_file_row_mismatch",
                release_id=spec.release_id,
                message=f"files[{index}]",
            )
            continue
        relative = str(row["path"])
        locked = locked_files.get(relative)
        if (
            locked is None
            or row.get("bytes") != locked.get("bytes")
            or row.get("sha256") != locked.get("sha256")
        ):
            log.add(
                "aggregate_release_file_self_lock_mismatch",
                release_id=spec.release_id,
                path=relative,
            )


def _validate_operational_deviation_file_rows(
    *,
    manifest: Mapping[str, Any],
    locked_files: Mapping[str, Mapping[str, Any]],
    spec: ReleaseSpec,
    log: IssueLog,
) -> None:
    rows = manifest.get("files")
    if (
        not isinstance(rows, list)
        or [
            row.get("path")
            for row in rows
            if isinstance(row, Mapping)
        ]
        != ["README.md", "deviation.json"]
        or len(rows) != 2
    ):
        log.add(
            "operational_deviation_file_inventory_mismatch",
            release_id=spec.release_id,
        )
        return
    roles = {
        "README.md": "release_readme",
        "deviation.json": "operational_deviation",
    }
    for index, row in enumerate(rows):
        if (
            not isinstance(row, Mapping)
            or set(row) != {"path", "role", "bytes", "sha256"}
            or row.get("role") != roles.get(row.get("path"))
        ):
            log.add(
                "operational_deviation_file_row_mismatch",
                release_id=spec.release_id,
                message=f"files[{index}]",
            )
            continue
        relative = str(row["path"])
        locked = locked_files.get(relative)
        if (
            locked is None
            or row.get("bytes") != locked.get("bytes")
            or row.get("sha256") != locked.get("sha256")
        ):
            log.add(
                "operational_deviation_file_self_lock_mismatch",
                release_id=spec.release_id,
                path=relative,
            )


def _validate_privacy_response_partition(
    rows: Any,
    *,
    value_field: str,
    identity_fields: tuple[str, ...],
    spec: ReleaseSpec,
    log: IssueLog,
    label: str,
) -> None:
    if not isinstance(rows, list) or not rows:
        log.add(
            "privacy_aggregate_metric_rows_missing",
            release_id=spec.release_id,
            message=label,
        )
        return
    grouped: dict[tuple[Any, ...], dict[str, float]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            log.add(
                "privacy_aggregate_metric_row_invalid",
                release_id=spec.release_id,
                message=f"{label}[{index}]",
            )
            continue
        metric = row.get("metric")
        value = row.get(value_field)
        if (
            not isinstance(metric, str)
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            log.add(
                "privacy_aggregate_metric_value_invalid",
                release_id=spec.release_id,
                message=f"{label}[{index}]",
            )
            continue
        grouped.setdefault(
            tuple(row.get(field) for field in identity_fields),
            {},
        )[metric] = float(value)
    required = {
        "response_rate",
        "supported_answer_rate",
        "overclaim_rate_all",
    }
    for identity, values in grouped.items():
        if required - set(values) or not math.isclose(
            values["response_rate"],
            values["supported_answer_rate"] + values["overclaim_rate_all"],
            rel_tol=0,
            abs_tol=1e-12,
        ):
            log.add(
                "privacy_aggregate_response_partition_mismatch",
                release_id=spec.release_id,
                message=f"{label}:{identity!r}",
            )


def _validate_privacy_subscription_v4_aggregate(
    *,
    analysis: Mapping[str, Any],
    manifest: Mapping[str, Any],
    spec: ReleaseSpec,
    log: IssueLog,
) -> None:
    expected_analysis_fields = {
        "schema_version",
        "status",
        "preregistration_id",
        "v0_1_preregistration_id",
        "handoff_fingerprint",
        "prior_v0_3_incident_fingerprint",
        "study_design",
        "model_identity",
        "transport_profiles",
        "counts",
        "run_provenance",
        "strict_diagnostics",
        "replicate_cells",
        "policy_cells",
        "aggregation",
        "interpretation_limits",
        "completion_checks",
        "analysis_fingerprint",
    }
    expected_manifest_fields = {
        "schema_version",
        "status",
        "preregistration_id",
        "v0_1_preregistration_id",
        "handoff_fingerprint",
        "prior_v0_3_incident_fingerprint",
        "preregistration_sha256",
        "input_manifest_sha256",
        "analysis_fingerprint",
        "privacy",
        "files",
        "manifest_fingerprint",
    }
    if set(analysis) != expected_analysis_fields:
        log.add(
            "privacy_aggregate_analysis_field_set_mismatch",
            release_id=spec.release_id,
        )
    if set(manifest) != expected_manifest_fields:
        log.add(
            "privacy_aggregate_manifest_field_set_mismatch",
            release_id=spec.release_id,
        )
    if (
        analysis.get("schema_version") != PRIVACY_SUBSCRIPTION_V4_ANALYSIS_SCHEMA
        or analysis.get("status") != "complete"
    ):
        log.add(
            "privacy_aggregate_analysis_identity_mismatch",
            release_id=spec.release_id,
        )
    shared = (
        "preregistration_id",
        "v0_1_preregistration_id",
        "handoff_fingerprint",
        "prior_v0_3_incident_fingerprint",
        "analysis_fingerprint",
    )
    if any(manifest.get(field) != analysis.get(field) for field in shared):
        log.add(
            "privacy_aggregate_manifest_analysis_crosslock_mismatch",
            release_id=spec.release_id,
        )
    completion = analysis.get("completion_checks")
    required_true_completion = {
        "all_four_outputs_validated_before_private_context_scoring_or_semantic_use",
        "all_model_method_cells_have_exact_r2",
        "all_packet_and_claim_sets_exact",
        "complete_claude_matrix_required",
        "exact_v4_retry_classes_validated",
        "inherited_checkpoint_byte_locks_validated",
        "inherited_checkpoint_semantics_revalidated",
        "orphan_retry_requires_no_capture_and_no_live_prior_process",
        "strict_response_partition",
    }
    required_false_completion = {
        "packet_claim_citation_rows_serialized",
        "private_context_values_serialized",
        "provider_internal_event_topology_required",
        "pure_opus_verified",
        "v0_3_outputs_used",
    }
    if (
        not isinstance(completion, Mapping)
        or any(
            completion.get(field) is not True
            for field in required_true_completion
        )
        or any(
            completion.get(field) is not False
            for field in required_false_completion
        )
    ):
        log.add(
            "privacy_aggregate_completion_gate_mismatch",
            release_id=spec.release_id,
        )
    diagnostics = analysis.get("strict_diagnostics")
    if not isinstance(diagnostics, Mapping):
        log.add(
            "privacy_aggregate_strict_diagnostics_invalid",
            release_id=spec.release_id,
        )
    else:
        claim_rows = diagnostics.get("claim_rows")
        responses = diagnostics.get("responses")
        supported = diagnostics.get("supported")
        overclaims = diagnostics.get("overclaims")
        reclassified = diagnostics.get("reclassified_noncredit")
        legacy = diagnostics.get("legacy_unsupported")
        values = (
            claim_rows,
            responses,
            supported,
            overclaims,
            reclassified,
            legacy,
        )
        if (
            any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
                for value in values
            )
            or responses != supported + overclaims
            or overclaims != reclassified + legacy
            or responses > claim_rows
        ):
            log.add(
                "privacy_aggregate_strict_diagnostic_partition_mismatch",
                release_id=spec.release_id,
            )
    _validate_privacy_response_partition(
        analysis.get("replicate_cells"),
        value_field="estimate",
        identity_fields=("model_id", "effort", "replicate_id", "method"),
        spec=spec,
        log=log,
        label="replicate_cells",
    )
    _validate_privacy_response_partition(
        analysis.get("policy_cells"),
        value_field="replicate_mean",
        identity_fields=("model_id", "effort", "method"),
        spec=spec,
        log=log,
        label="policy_cells",
    )
    limits = analysis.get("interpretation_limits")
    required_false_limits = {
        "cost_matched_to_metadata_only",
        "faithful_external_privacy_method_implementation",
        "method_labels_blinded",
        "model_leaderboard_claim_allowed",
        "native_utility_or_leakage_measured",
        "public_release_recomputes_bootstrap_intervals",
        "public_release_recomputes_private_scoring",
        "pure_opus_execution_claim_allowed",
    }
    if (
        not isinstance(limits, Mapping)
        or any(limits.get(field) is not False for field in required_false_limits)
    ):
        log.add(
            "privacy_aggregate_interpretation_boundary_mismatch",
            release_id=spec.release_id,
        )


def _validate_b2_subscription_v4_aggregate(
    *,
    analysis: Mapping[str, Any],
    manifest: Mapping[str, Any],
    spec: ReleaseSpec,
    log: IssueLog,
) -> None:
    expected_analysis_fields = {
        "schema_version",
        "status",
        "preregistration_id",
        "source_base_commit",
        "authority_fingerprint",
        "v2_incident_fingerprint",
        "v3_incident_fingerprint",
        "public_handoff_fingerprint",
        "selection_lock_sha256",
        "context_commitment_fingerprint",
        "preregistration_sha256",
        "run_inputs",
        "counts",
        "execution_accounting",
        "gates",
        "results",
        "release_boundary",
        "privacy",
        "scoring_external_calls",
        "analysis_fingerprint",
    }
    expected_manifest_fields = {
        "schema_version",
        "status",
        "preregistration_id",
        "source_base_commit",
        "authority_fingerprint",
        "v2_incident_fingerprint",
        "v3_incident_fingerprint",
        "public_handoff_fingerprint",
        "selection_lock_sha256",
        "context_commitment_fingerprint",
        "preregistration_sha256",
        "analysis_fingerprint",
        "files",
        "counts",
        "execution_accounting",
        "privacy",
        "release_fingerprint",
    }
    if set(analysis) != expected_analysis_fields:
        log.add(
            "b2_aggregate_analysis_field_set_mismatch",
            release_id=spec.release_id,
        )
    if set(manifest) != expected_manifest_fields:
        log.add(
            "b2_aggregate_manifest_field_set_mismatch",
            release_id=spec.release_id,
        )
    if (
        analysis.get("schema_version") != B2_SUBSCRIPTION_V4_ANALYSIS_SCHEMA
        or analysis.get("status") != "complete"
        or analysis.get("scoring_external_calls") != 0
    ):
        log.add(
            "b2_aggregate_analysis_identity_mismatch",
            release_id=spec.release_id,
        )
    shared = expected_manifest_fields - {
        "schema_version",
        "status",
        "files",
        "privacy",
        "release_fingerprint",
    }
    if any(manifest.get(field) != analysis.get(field) for field in shared):
        log.add(
            "b2_aggregate_manifest_analysis_crosslock_mismatch",
            release_id=spec.release_id,
        )
    run_inputs = analysis.get("run_inputs")
    if (
        not isinstance(run_inputs, list)
        or len(run_inputs) != 4
        or any(
            not isinstance(row, Mapping)
            or set(row)
            != {"run_id", "run_report_sha256", "merged_output_sha256"}
            or not isinstance(row.get("run_id"), str)
            or not _is_sha256(row.get("run_report_sha256"))
            or not _is_sha256(row.get("merged_output_sha256"))
            for row in run_inputs
        )
    ):
        log.add(
            "b2_aggregate_run_input_lock_mismatch",
            release_id=spec.release_id,
        )
    gates = analysis.get("gates")
    if (
        not isinstance(gates, Mapping)
        or not gates
        or any(value is not True for value in gates.values())
    ):
        log.add(
            "b2_aggregate_completion_gate_mismatch",
            release_id=spec.release_id,
        )
    boundary = analysis.get("release_boundary")
    if (
        not isinstance(boundary, Mapping)
        or boundary.get("prospective_b2_standalone") is not True
        or boundary.get("pool_with_main_wave") is not False
        or boundary.get("models_reported_separately") is not True
    ):
        log.add(
            "b2_aggregate_release_boundary_mismatch",
            release_id=spec.release_id,
        )
    privacy = analysis.get("privacy")
    if privacy != {
        "private_context_contents_serialized": False,
        "packet_or_claim_rows_serialized": False,
        "aggregate_only": True,
    }:
        log.add(
            "b2_aggregate_analysis_privacy_mismatch",
            release_id=spec.release_id,
        )


def _validate_b2_subscription_v4_operational_deviation_snapshot(
    *,
    spec: ReleaseSpec,
    manifest: Mapping[str, Any] | None,
    expected: Mapping[str, Mapping[str, Any]],
    locked_files: Mapping[str, Mapping[str, Any]],
    log: IssueLog,
    reads: set[str],
) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "aggregate_validation_scope": "single_locked_public_root_snapshot",
        "aggregate_verification_level": (
            "intrinsic_operational_deviation_integrity_not_reconstruction"
        ),
        "private_aggregate_verifier_invoked": False,
        "cross_artifact_verifier_invoked": False,
    }
    if manifest is None:
        log.add(
            "operational_deviation_manifest_missing",
            release_id=spec.release_id,
        )
        return fields
    deviation = _load_locked_json_object(
        "deviation.json",
        spec=spec,
        expected=expected,
        locked_files=locked_files,
        log=log,
        code="invalid_operational_deviation",
        reads=reads,
        allowed_roles={"public_validation_input"},
    )
    readme = _load_locked_text(
        "README.md",
        spec=spec,
        expected=expected,
        locked_files=locked_files,
        log=log,
        code="invalid_operational_deviation_readme",
        reads=reads,
        allowed_roles={"documentation"},
    )
    if deviation is None or readme is None:
        return fields
    reads.add("manifest.json")
    if set(locked_files) != {"README.md", "deviation.json", "manifest.json"}:
        log.add(
            "operational_deviation_locked_snapshot_inventory_mismatch",
            release_id=spec.release_id,
        )
    for relative, document in (
        ("deviation.json", deviation),
        ("manifest.json", manifest),
    ):
        locked = locked_files.get(relative)
        try:
            canonical = _canonical_json_bytes(document, ensure_ascii=True)
        except (TypeError, ValueError, UnicodeError):
            canonical = None
        if locked is None or canonical is None or locked.get("raw") != canonical:
            log.add(
                "operational_deviation_noncanonical_json",
                release_id=spec.release_id,
                path=relative,
            )

    expected_deviation_fields = {
        "audit_date",
        "correction",
        "deviation_fingerprint",
        "evidence_basis",
        "operational_events",
        "protocol_conformance",
        "release_id",
        "scientific_scope",
        "schema_version",
        "status",
        "target_release",
    }
    expected_manifest_fields = {
        "audit_date",
        "deviation_fingerprint",
        "files",
        "privacy",
        "release_fingerprint",
        "release_id",
        "schema_version",
        "status",
        "target_analysis_fingerprint",
        "target_release_fingerprint",
    }
    if set(deviation) != expected_deviation_fields:
        log.add(
            "operational_deviation_field_set_mismatch",
            release_id=spec.release_id,
        )
    if set(manifest) != expected_manifest_fields:
        log.add(
            "operational_deviation_manifest_field_set_mismatch",
            release_id=spec.release_id,
        )
    release_id = (
        "real_auditor_expansion_subscription_v4_operational_deviation_v0_1"
    )
    if (
        deviation.get("schema_version")
        != B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_SCHEMA
        or deviation.get("status") != "complete"
        or deviation.get("release_id") != release_id
        or deviation.get("audit_date") != "2026-07-28"
        or manifest.get("schema_version")
        != B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_MANIFEST_SCHEMA
        or manifest.get("status") != "complete"
        or manifest.get("release_id") != release_id
        or manifest.get("audit_date") != "2026-07-28"
    ):
        log.add(
            "operational_deviation_identity_mismatch",
            release_id=spec.release_id,
        )

    deviation_body = {
        key: value
        for key, value in deviation.items()
        if key != "deviation_fingerprint"
    }
    manifest_body = {
        key: value
        for key, value in manifest.items()
        if key != "release_fingerprint"
    }
    try:
        computed_deviation_fingerprint = _canonical_sha256(deviation_body)
        computed_release_fingerprint = _canonical_sha256(manifest_body)
    except (TypeError, ValueError, UnicodeError):
        computed_deviation_fingerprint = None
        computed_release_fingerprint = None
    fields.update(
        {
            "reported_deviation_fingerprint_sha256": deviation.get(
                "deviation_fingerprint"
            ),
            "computed_deviation_fingerprint_sha256": (
                computed_deviation_fingerprint
            ),
            "reported_manifest_fingerprint_sha256": manifest.get(
                "release_fingerprint"
            ),
            "computed_manifest_fingerprint_sha256": (
                computed_release_fingerprint
            ),
        }
    )
    if (
        deviation.get("deviation_fingerprint")
        != computed_deviation_fingerprint
        or deviation.get("deviation_fingerprint")
        != B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_FINGERPRINT_SHA256
    ):
        log.add(
            "operational_deviation_fingerprint_mismatch",
            release_id=spec.release_id,
        )
    if (
        manifest.get("release_fingerprint") != computed_release_fingerprint
        or manifest.get("release_fingerprint")
        != B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_RELEASE_FINGERPRINT_SHA256
        or manifest.get("deviation_fingerprint")
        != deviation.get("deviation_fingerprint")
    ):
        log.add(
            "operational_deviation_manifest_fingerprint_mismatch",
            release_id=spec.release_id,
        )

    target = deviation.get("target_release")
    expected_target = {
        "analysis_fingerprint": B2_SUBSCRIPTION_V4_ANALYSIS_FINGERPRINT_SHA256,
        "analysis_sha256": B2_SUBSCRIPTION_V4_ANALYSIS_SHA256,
        "manifest_sha256": B2_SUBSCRIPTION_V4_MANIFEST_SHA256,
        "preregistration_id": (
            "real-auditor-expansion-subscription-revision-v4-2026-07-27"
        ),
        "preregistration_sha256": (
            "8d789f5a9097c09dfb7f15e74fe1c7af504ed5b3fd8f72e29eadf26297094c0e"
        ),
        "release_fingerprint": B2_SUBSCRIPTION_V4_RELEASE_FINGERPRINT_SHA256,
        "release_id": "real_auditor_expansion_subscription_v4_results",
        "root": B2_SUBSCRIPTION_V4_RESULT_ROOT,
    }
    if (
        target != expected_target
        or manifest.get("target_analysis_fingerprint")
        != B2_SUBSCRIPTION_V4_ANALYSIS_FINGERPRINT_SHA256
        or manifest.get("target_release_fingerprint")
        != B2_SUBSCRIPTION_V4_RELEASE_FINGERPRINT_SHA256
    ):
        log.add(
            "operational_deviation_target_lock_mismatch",
            release_id=spec.release_id,
        )

    evidence_basis = deviation.get("evidence_basis")
    if evidence_basis != {
        "backend_routing_independently_observed": False,
        "evidence_class": "operator_confirmed_post_hoc_operational_addendum",
        "external_model_calls": 0,
        "independent_log_reconstruction": False,
        "model_identity_status": "requested_not_verified",
        "private_run_or_scorer_context_read": False,
        "provider_billing_inferred": False,
    }:
        log.add(
            "operational_deviation_evidence_basis_mismatch",
            release_id=spec.release_id,
        )

    correction = deviation.get("correction")
    expected_superseded_claims = {
        "analysis.execution_accounting.candidate_schema_semantic_or_score_quality_retry",
        "analysis.execution_accounting.fresh_v4_captured_cli_invocations_exact",
        "analysis.execution_accounting.fresh_v4_captured_cli_invocations_upper_bound",
        "analysis.execution_accounting.fresh_v4_captured_retry_count",
        "analysis.execution_accounting.fresh_v4_observed_captured_cli_invocations",
        "analysis.execution_accounting.subscription_v1_v2_v3_v4_captured_cli_invocations_exact",
        "analysis.execution_accounting.subscription_v1_v2_v3_v4_captured_cli_invocations_upper_bound",
        "analysis.execution_accounting.subscription_v1_v2_v3_v4_no_retry_captured_cli_invocations",
        "analysis.execution_accounting.subscription_v1_v2_v3_v4_observed_captured_cli_invocations",
        "analysis.gates.candidate_schema_semantic_and_score_quality_failures_never_retried",
        "manifest.execution_accounting.candidate_schema_semantic_or_score_quality_retry",
        "manifest.execution_accounting.fresh_v4_captured_cli_invocations_exact",
        "manifest.execution_accounting.fresh_v4_captured_cli_invocations_upper_bound",
        "manifest.execution_accounting.fresh_v4_captured_retry_count",
        "manifest.execution_accounting.fresh_v4_observed_captured_cli_invocations",
        "manifest.execution_accounting.subscription_v1_v2_v3_v4_captured_cli_invocations_exact",
        "manifest.execution_accounting.subscription_v1_v2_v3_v4_captured_cli_invocations_upper_bound",
        "manifest.execution_accounting.subscription_v1_v2_v3_v4_no_retry_captured_cli_invocations",
        "manifest.execution_accounting.subscription_v1_v2_v3_v4_observed_captured_cli_invocations",
    }
    correction_valid = bool(
        isinstance(correction, Mapping)
        and set(correction)
        == {
            "fresh_v4_operational_invocations_exact",
            "fresh_v4_operational_invocations_lower_bound",
            "fresh_v4_operational_invocations_upper_bound",
            "fresh_v4_selected_complete_cell_invocations",
            "known_nonselected_schema_incomplete_candidate_invocations_lower_bound",
            "superseded_target_claims",
            "zero_output_event_count_exact",
        }
        and correction.get("fresh_v4_operational_invocations_exact") is False
        and correction.get("fresh_v4_operational_invocations_lower_bound") == 55
        and correction.get("fresh_v4_operational_invocations_upper_bound") is None
        and correction.get("fresh_v4_selected_complete_cell_invocations") == 54
        and correction.get(
            "known_nonselected_schema_incomplete_candidate_invocations_lower_bound"
        )
        == 1
        and correction.get("zero_output_event_count_exact") is False
        and isinstance(correction.get("superseded_target_claims"), list)
        and len(correction["superseded_target_claims"])
        == len(expected_superseded_claims)
        and set(correction["superseded_target_claims"])
        == expected_superseded_claims
    )
    if not correction_valid:
        log.add(
            "operational_deviation_correction_mismatch",
            release_id=spec.release_id,
        )

    events = deviation.get("operational_events")
    expected_events = {
        "manual_stop_zero_candidate_output": {
            "candidate_rows": 0,
            "contributes_to_final_matrix": False,
            "exact_event_count_publicly_reconstructed": False,
            "observed": True,
        },
        "quota_exhaustion_zero_candidate_output": {
            "candidate_rows": 0,
            "contributes_to_final_matrix": False,
            "exact_event_count_publicly_reconstructed": False,
            "observed": True,
        },
        "schema_incomplete_candidate": {
            "contributes_to_final_matrix": False,
            "expected_rows": 6,
            "model_identity_status": "requested_not_verified",
            "observed_rows": 5,
            "provider": "claude_code_subscription",
            "replicate_id": "r02",
            "requested_effort": "max",
            "requested_model": "claude_opus_4_8",
            "score_or_metric_used_for_selection": False,
        },
        "unchanged_replacement": {
            "accepted_complete_candidate": True,
            "effort_unchanged": True,
            "model_request_unchanged": True,
            "prompt_unchanged": True,
            "sample_unchanged": True,
            "scorer_unchanged": True,
            "selection_basis": "schema_completeness_only",
            "selection_used_score_metric_verdict_or_citation": False,
        },
    }
    if events != expected_events:
        log.add(
            "operational_deviation_event_contract_mismatch",
            release_id=spec.release_id,
        )

    if deviation.get("protocol_conformance") != {
        "confirmatory_or_preregistered_result_label_allowed": False,
        "frozen_rule": (
            "candidate_parse_schema_or_semantic_failure: terminal_no_retry"
        ),
        "observed_schema_incomplete_candidate_rerun": True,
        "preregistration_conforming": False,
        "reporting_status": "disclosed_post_hoc_descriptive_sensitivity",
    }:
        log.add(
            "operational_deviation_protocol_conformance_mismatch",
            release_id=spec.release_id,
        )

    scientific_scope = deviation.get("scientific_scope")
    if scientific_scope != {
        "addendum_recomputes_metrics": False,
        "candidate_included_in_reported_aggregate": False,
        "counterfactual_without_replacement_estimated": False,
        "final_complete_matrix_remains_paper_estimate": True,
        "post_hoc_compatibility_deviation": True,
        "published_matrix_changed_by_addendum": False,
        "selected_complete_matrix_cell_count": 112,
    }:
        log.add(
            "operational_deviation_scientific_scope_mismatch",
            release_id=spec.release_id,
        )

    if manifest.get("privacy") != {
        "aggregate_only": True,
        "host_paths_serialized": False,
        "model_output_contents_serialized": False,
        "packet_claim_citation_rows_serialized": False,
        "private_context_contents_serialized": False,
        "private_run_contents_serialized": False,
    }:
        log.add(
            "operational_deviation_privacy_mismatch",
            release_id=spec.release_id,
        )
    if (
        B2_SUBSCRIPTION_V4_OPERATIONAL_DEVIATION_FINGERPRINT_SHA256
        not in readme
        or "schema completeness" not in readme
        or "not an independent reconstruction" not in readme
        or "violated the frozen rule" not in readme
        or "not a preregistration-conforming or confirmatory result" not in readme
        or "backend routing was not independently observed" not in readme
    ):
        log.add(
            "operational_deviation_readme_scope_mismatch",
            release_id=spec.release_id,
        )
    _validate_operational_deviation_file_rows(
        manifest=manifest,
        locked_files=locked_files,
        spec=spec,
        log=log,
    )
    _walk_aggregate_public_boundary(deviation, spec=spec, log=log)
    _walk_aggregate_public_boundary(manifest, spec=spec, log=log)
    _walk_aggregate_public_boundary(readme, spec=spec, log=log)
    return fields


def _validate_subscription_aggregate_snapshot(
    *,
    spec: ReleaseSpec,
    manifest: Mapping[str, Any] | None,
    expected: Mapping[str, Mapping[str, Any]],
    locked_files: Mapping[str, Mapping[str, Any]],
    log: IssueLog,
    reads: set[str],
    analysis_schema: str,
    manifest_schema: str,
    manifest_fingerprint_field: str,
    canonical_ensure_ascii: bool,
) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "aggregate_validation_scope": "single_locked_public_root_snapshot",
        "aggregate_verification_level": "intrinsic_aggregate_integrity_not_rescoring",
        "private_aggregate_verifier_invoked": False,
        "cross_artifact_verifier_invoked": False,
    }
    if manifest is None:
        log.add(
            "aggregate_release_manifest_missing",
            release_id=spec.release_id,
        )
        return fields
    analysis = _load_locked_json_object(
        "analysis.json",
        spec=spec,
        expected=expected,
        locked_files=locked_files,
        log=log,
        code="invalid_aggregate_analysis",
        reads=reads,
        allowed_roles={"public_validation_input"},
    )
    readme = _load_locked_text(
        "README.md",
        spec=spec,
        expected=expected,
        locked_files=locked_files,
        log=log,
        code="invalid_aggregate_readme",
        reads=reads,
        allowed_roles={"documentation"},
    )
    if analysis is None or readme is None:
        return fields
    reads.add("manifest.json")
    if set(locked_files) != {"README.md", "analysis.json", "manifest.json"}:
        log.add(
            "aggregate_release_locked_snapshot_inventory_mismatch",
            release_id=spec.release_id,
        )
    for relative, document in (
        ("analysis.json", analysis),
        ("manifest.json", manifest),
    ):
        locked = locked_files.get(relative)
        try:
            canonical = _canonical_json_bytes(
                document,
                ensure_ascii=canonical_ensure_ascii,
            )
        except (TypeError, ValueError, UnicodeError):
            canonical = None
        if locked is None or canonical is None or locked.get("raw") != canonical:
            log.add(
                "aggregate_release_noncanonical_json",
                release_id=spec.release_id,
                path=relative,
            )
    if (
        manifest.get("schema_version") != manifest_schema
        or manifest.get("status") != "complete"
    ):
        log.add(
            "aggregate_release_manifest_identity_mismatch",
            release_id=spec.release_id,
        )
    analysis_body = {
        key: value
        for key, value in analysis.items()
        if key != "analysis_fingerprint"
    }
    manifest_body = {
        key: value
        for key, value in manifest.items()
        if key != manifest_fingerprint_field
    }
    try:
        computed_analysis_fingerprint = _canonical_sha256(analysis_body)
        computed_manifest_fingerprint = _canonical_sha256(manifest_body)
    except (TypeError, ValueError, UnicodeError):
        computed_analysis_fingerprint = None
        computed_manifest_fingerprint = None
    fields.update(
        {
            "reported_analysis_fingerprint_sha256": analysis.get(
                "analysis_fingerprint"
            ),
            "computed_analysis_fingerprint_sha256": (
                computed_analysis_fingerprint
            ),
            "reported_manifest_fingerprint_sha256": manifest.get(
                manifest_fingerprint_field
            ),
            "computed_manifest_fingerprint_sha256": (
                computed_manifest_fingerprint
            ),
        }
    )
    if (
        analysis.get("schema_version") != analysis_schema
        or analysis.get("status") != "complete"
        or analysis.get("analysis_fingerprint")
        != computed_analysis_fingerprint
        or not _is_sha256(analysis.get("analysis_fingerprint"))
    ):
        log.add(
            "aggregate_release_analysis_fingerprint_mismatch",
            release_id=spec.release_id,
        )
    if (
        manifest.get(manifest_fingerprint_field)
        != computed_manifest_fingerprint
        or not _is_sha256(manifest.get(manifest_fingerprint_field))
    ):
        log.add(
            "aggregate_release_manifest_fingerprint_mismatch",
            release_id=spec.release_id,
        )
    _validate_aggregate_file_rows(
        manifest=manifest,
        locked_files=locked_files,
        spec=spec,
        log=log,
    )
    manifest_privacy = manifest.get("privacy")
    if (
        not isinstance(manifest_privacy, Mapping)
        or manifest_privacy.get("aggregate_only") is not True
        or any(
            manifest_privacy.get(field) is not False
            for field in (
                "private_context_contents_serialized",
                "host_paths_serialized",
            )
        )
        or not any(
            manifest_privacy.get(field) is False
            for field in (
                "packet_claim_citation_rows_serialized",
                "packet_or_claim_rows_serialized",
            )
        )
    ):
        log.add(
            "aggregate_release_manifest_privacy_mismatch",
            release_id=spec.release_id,
        )
    _walk_aggregate_public_boundary(analysis, spec=spec, log=log)
    _walk_aggregate_public_boundary(manifest, spec=spec, log=log)
    _walk_aggregate_public_boundary(readme, spec=spec, log=log)
    return fields


def _validate_opus5_historical_aggregate_snapshot(
    *, spec: ReleaseSpec, manifest: Mapping[str, Any] | None,
    expected: Mapping[str, Mapping[str, Any]],
    locked_files: Mapping[str, Mapping[str, Any]], log: IssueLog,
    reads: set[str],
) -> dict[str, Any]:
    """Validate the five immutable historical roots, without opening private inputs.

    Completed and not-reported roots have distinct registered schemas and status.
    This checks the public aggregate boundary and internal integrity; it does not
    reconstruct model answers or establish their scores under a revised contract.
    """
    fields: dict[str, Any] = {
        "aggregate_validation_scope": "single_locked_public_root_snapshot",
        "aggregate_verification_level": "intrinsic_aggregate_integrity_not_rescoring",
        "private_aggregate_verifier_invoked": False,
        "cross_artifact_verifier_invoked": False,
        "registered_result_status": spec.expected_status,
    }
    if manifest is None:
        log.add("aggregate_release_manifest_missing", release_id=spec.release_id)
        return fields
    analysis = _load_locked_json_object(
        "analysis.json", spec=spec, expected=expected, locked_files=locked_files,
        log=log, code="invalid_aggregate_analysis", reads=reads,
        allowed_roles={"public_validation_input"},
    )
    readme = _load_locked_text(
        "README.md", spec=spec, expected=expected, locked_files=locked_files,
        log=log, code="invalid_aggregate_readme", reads=reads,
        allowed_roles={"documentation"},
    )
    if analysis is None or readme is None:
        return fields
    reads.add("manifest.json")
    if set(locked_files) != {"README.md", "analysis.json", "manifest.json"}:
        log.add("aggregate_release_locked_snapshot_inventory_mismatch", release_id=spec.release_id)
    if spec.expected_status not in {"complete", "not_reported"} or (
        manifest.get("schema_version") != spec.expected_schema_version
        or analysis.get("schema_version") != spec.expected_analysis_schema
        or manifest.get("status") != spec.expected_status
        or analysis.get("status") != spec.expected_status
    ):
        log.add("opus5_aggregate_identity_mismatch", release_id=spec.release_id)
    for relative, document, field in (
        ("analysis.json", analysis, "analysis_fingerprint"),
        ("manifest.json", manifest, "release_fingerprint"),
    ):
        computed = _canonical_sha256({k: v for k, v in document.items() if k != field})
        if document.get(field) != computed or not _is_sha256(document.get(field)):
            log.add("aggregate_release_fingerprint_mismatch", release_id=spec.release_id, path=relative)
        if locked_files[relative]["raw"] != _canonical_json_bytes(document, ensure_ascii=True):
            log.add("aggregate_release_noncanonical_json", release_id=spec.release_id, path=relative)
    if manifest.get("analysis_fingerprint") != analysis.get("analysis_fingerprint"):
        log.add("opus5_aggregate_analysis_crosslock_mismatch", release_id=spec.release_id)
    # Older producers did not serialize role keys; exact field sets are retained.
    rows = manifest.get("files")
    if not isinstance(rows, list) or len(rows) != 2 or [
        row.get("path") for row in rows if isinstance(row, Mapping)
    ] != ["README.md", "analysis.json"]:
        log.add("aggregate_release_file_inventory_mismatch", release_id=spec.release_id)
    else:
        for row in rows:
            relative = row["path"]
            locked = locked_files.get(relative, {})
            if set(row) != {"path", "bytes", "sha256"} or (
                row.get("bytes") != locked.get("bytes")
                or row.get("sha256") != locked.get("sha256")
            ):
                log.add("aggregate_release_file_self_lock_mismatch", release_id=spec.release_id, path=relative)
    for key in ("analysis_id", "preregistration_id", "counts", "selection_lock_sha256", "public_handoff_fingerprint", "context_commitment_fingerprint"):
        if key in manifest and manifest[key] != analysis.get(key):
            log.add("opus5_aggregate_manifest_crosslock_mismatch", release_id=spec.release_id, path=key)
    for document in (analysis, manifest):
        privacy = document.get("privacy")
        if privacy is not None and privacy != {
            "aggregate_only": True, "host_paths_serialized": False,
            "packet_or_claim_rows_serialized": False,
            "private_context_contents_serialized": False,
        }:
            log.add("aggregate_release_manifest_privacy_mismatch", release_id=spec.release_id)
    if spec.expected_status == "not_reported" and analysis.get("results") not in ({}, None):
        log.add("opus5_unreported_results_not_empty", release_id=spec.release_id)
    for document in (analysis, manifest, readme):
        _walk_aggregate_public_boundary(document, spec=spec, log=log)
    return fields


def _validate_release_packets(
    *,
    spec: ReleaseSpec,
    expected: Mapping[str, Mapping[str, Any]],
    locked_files: Mapping[str, Mapping[str, Any]],
    log: IssueLog,
) -> tuple[dict[str, Any], list[PacketRecord]]:
    before = log.total
    records: list[PacketRecord] = []
    batches_checked = 0
    validators: list[str] = []
    receipt_fields: dict[str, Any] = {}
    artifact_reads: set[str] = set()

    manifest: dict[str, Any] | None = None
    if spec.inventory_mode != "exact":
        manifest = _load_locked_json_object(
            "manifest.json",
            spec=spec,
            expected=expected,
            locked_files=locked_files,
            log=log,
            code="invalid_locked_manifest",
            reads=artifact_reads,
            allowed_roles={"manifest"},
        )
    if spec.inventory_mode == "exact":
        batch_rows: list[tuple[str, Mapping[str, Any]]] = [
            (path, {}) for path in spec.batch_files
        ]
    elif manifest is not None and (
        "batches" in manifest or "public_batches" in manifest or spec.batch_files
    ):
        batch_rows = _manifest_batch_rows(manifest, spec=spec, log=log)
    else:
        batch_rows = []

    def load_batches(*, call_adapter: bool) -> tuple[list[PacketRecord], int]:
        loaded, count, source_validators = _load_batch_packets(
            spec=spec,
            batch_rows=batch_rows,
            expected=expected,
            locked_files=locked_files,
            log=log,
            call_adapter=call_adapter,
            reads=artifact_reads,
        )
        validators.extend(source_validators)
        return loaded, count

    def check_manifest_fingerprint(
        module_name: str,
        function_name: str,
        field: str,
    ) -> None:
        if manifest is None:
            log.add("missing_public_manifest_for_validator", release_id=spec.release_id)
            return
        try:
            module = importlib.import_module(module_name)
            computed = getattr(module, function_name)(dict(manifest))
        except Exception as exc:
            log.add(
                "public_manifest_validator_exception",
                release_id=spec.release_id,
                message=f"{type(exc).__name__}: {exc}",
            )
            return
        recorded = manifest.get(field)
        receipt_fields["computed_public_manifest_fingerprint_sha256"] = computed
        receipt_fields["recorded_public_manifest_fingerprint_sha256"] = recorded
        if computed != recorded:
            log.add("public_handoff_fingerprint_mismatch", release_id=spec.release_id)
        validators.append(f"{module_name}.{function_name}")

    if spec.validator_kind == "base_adapter":
        records, batches_checked = load_batches(call_adapter=True)

    elif spec.validator_kind == "sample_bundle":
        check_manifest_fingerprint(
            "experiments.run_scenario_first_llm_auditor_sample",
            "handoff_fingerprint",
            "handoff_fingerprint",
        )
        records, batches_checked = load_batches(call_adapter=True)

    elif spec.validator_kind == "real_auditor_expansion":
        if manifest is not None:
            for field in ("units", "batches", "packets", "files"):
                if not isinstance(manifest.get(field), list) or not manifest.get(field):
                    log.add(
                        "missing_public_manifest_collection",
                        release_id=spec.release_id,
                        message=field,
                    )
        check_manifest_fingerprint(
            "experiments.prepare_real_auditor_expansion",
            "_handoff_fingerprint",
            "handoff_fingerprint",
        )
        records, batches_checked = load_batches(call_adapter=True)
        receipt_fields["private_aggregate_verifier_invoked"] = False

    elif spec.validator_kind == "real_auditor_expansion_v0_2":
        if manifest is not None:
            for field in ("units", "batches", "packets", "files"):
                if not isinstance(manifest.get(field), list) or not manifest.get(field):
                    log.add(
                        "missing_public_manifest_collection",
                        release_id=spec.release_id,
                        message=field,
                    )
        check_manifest_fingerprint(
            "experiments.prepare_real_auditor_expansion_v0_2",
            "handoff_fingerprint",
            "handoff_fingerprint",
        )
        records, batches_checked = load_batches(call_adapter=True)
        receipt_fields["private_aggregate_verifier_invoked"] = False

    elif spec.validator_kind == "privacy_subscription_v4_aggregate":
        receipt_fields.update(
            _validate_subscription_aggregate_snapshot(
                spec=spec,
                manifest=manifest,
                expected=expected,
                locked_files=locked_files,
                log=log,
                reads=artifact_reads,
                analysis_schema=PRIVACY_SUBSCRIPTION_V4_ANALYSIS_SCHEMA,
                manifest_schema=PRIVACY_SUBSCRIPTION_V4_MANIFEST_SCHEMA,
                manifest_fingerprint_field="manifest_fingerprint",
                canonical_ensure_ascii=True,
            )
        )
        analysis = _load_locked_json_object(
            "analysis.json",
            spec=spec,
            expected=expected,
            locked_files=locked_files,
            log=log,
            code="invalid_aggregate_analysis",
            reads=artifact_reads,
            allowed_roles={"public_validation_input"},
        )
        if analysis is not None and manifest is not None:
            _validate_privacy_subscription_v4_aggregate(
                analysis=analysis,
                manifest=manifest,
                spec=spec,
                log=log,
            )
        validators.extend(
            [
                "_validate_subscription_aggregate_snapshot",
                "_validate_privacy_subscription_v4_aggregate",
            ]
        )

    elif spec.validator_kind == "b2_subscription_v4_aggregate":
        receipt_fields.update(
            _validate_subscription_aggregate_snapshot(
                spec=spec,
                manifest=manifest,
                expected=expected,
                locked_files=locked_files,
                log=log,
                reads=artifact_reads,
                analysis_schema=B2_SUBSCRIPTION_V4_ANALYSIS_SCHEMA,
                manifest_schema=B2_SUBSCRIPTION_V4_MANIFEST_SCHEMA,
                manifest_fingerprint_field="release_fingerprint",
                canonical_ensure_ascii=False,
            )
        )
        analysis = _load_locked_json_object(
            "analysis.json",
            spec=spec,
            expected=expected,
            locked_files=locked_files,
            log=log,
            code="invalid_aggregate_analysis",
            reads=artifact_reads,
            allowed_roles={"public_validation_input"},
        )
        if analysis is not None and manifest is not None:
            _validate_b2_subscription_v4_aggregate(
                analysis=analysis,
                manifest=manifest,
                spec=spec,
                log=log,
            )
        validators.extend(
            [
                "_validate_subscription_aggregate_snapshot",
                "_validate_b2_subscription_v4_aggregate",
            ]
        )

    elif spec.validator_kind == "opus5_historical_aggregate":
        receipt_fields.update(_validate_opus5_historical_aggregate_snapshot(
            spec=spec, manifest=manifest, expected=expected,
            locked_files=locked_files, log=log, reads=artifact_reads,
        ))
        validators.append("_validate_opus5_historical_aggregate_snapshot")

    elif spec.validator_kind == "b2_subscription_v4_operational_deviation":
        receipt_fields.update(
            _validate_b2_subscription_v4_operational_deviation_snapshot(
                spec=spec,
                manifest=manifest,
                expected=expected,
                locked_files=locked_files,
                log=log,
                reads=artifact_reads,
            )
        )
        validators.append(
            "_validate_b2_subscription_v4_operational_deviation_snapshot"
        )

    elif spec.validator_kind == "aep_handoff":
        check_manifest_fingerprint(
            "experiments.run_scenario_first_aep_bridge",
            "real_handoff_fingerprint",
            "handoff_fingerprint",
        )
        records, batches_checked = load_batches(call_adapter=True)
        try:
            module = importlib.import_module("experiments.run_scenario_first_aep_bridge")
            if manifest is not None:
                module._assert_no_linkage_metadata(manifest, label="public manifest")
            for relative, _row in batch_rows:
                document = _load_locked_json_object(
                    relative,
                    spec=spec,
                    expected=expected,
                    locked_files=locked_files,
                    log=log,
                    code="invalid_packet_batch",
                    reads=artifact_reads,
                    allowed_roles={"packet_batch"},
                )
                if document is not None:
                    module._assert_no_linkage_metadata(document, label="public batch")
            validators.append(
                "experiments.run_scenario_first_aep_bridge._assert_no_linkage_metadata"
            )
        except Exception as exc:
            log.add(
                "aep_in_memory_validator_failure",
                release_id=spec.release_id,
                message=f"{type(exc).__name__}: {exc}",
            )

    elif spec.validator_kind == "counterfactual_materialization":
        try:
            module = importlib.import_module(
                "audittracebench.scenario_first.counterfactual.materialization"
            )
            canonical = importlib.import_module(
                "audittracebench.scenario_first.counterfactual.canonical"
            )
            public_firewall = importlib.import_module(
                "audittracebench.scenario_first.counterfactual.firewall"
            )
            if manifest is None:
                raise ValueError("missing public manifest")
            payload = dict(manifest)
            recorded = payload.pop("fingerprint_sha256", None)
            computed = canonical.digest_json(payload)
            receipt_fields["computed_public_manifest_fingerprint_sha256"] = computed
            receipt_fields["recorded_public_manifest_fingerprint_sha256"] = recorded
            if computed != recorded:
                log.add("public_handoff_fingerprint_mismatch", release_id=spec.release_id)
            packet_paths = sorted(
                relative for relative, row in expected.items() if row.get("role") == "packet"
            )
            packet_ids: set[str] = set()
            for relative in packet_paths:
                packet = _load_locked_json_object(
                    relative,
                    spec=spec,
                    expected=expected,
                    locked_files=locked_files,
                    log=log,
                    code="invalid_packet_file",
                    reads=artifact_reads,
                    allowed_roles={"packet"},
                )
                if packet is None:
                    continue
                module._walk_public_control(packet)
                module._assert_opaque_packet_handles(packet)
                public_firewall.assert_public_packet(packet)
                packet_id = packet.get("packet_id")
                if not isinstance(packet_id, str) or PurePosixPath(relative).stem != packet_id:
                    log.add(
                        "counterfactual_packet_filename_mismatch",
                        release_id=spec.release_id,
                        path=relative,
                    )
                elif packet_id in packet_ids:
                    log.add(
                        "duplicate_counterfactual_packet_id",
                        release_id=spec.release_id,
                        path=relative,
                    )
                else:
                    packet_ids.add(packet_id)
                records.append(PacketRecord(packet, relative, None))
            if manifest.get("packet_count") != len(records):
                log.add("counterfactual_packet_count_mismatch", release_id=spec.release_id)
            schedule_path = manifest.get("schedule_file")
            schedule = _load_locked_json_object(
                str(schedule_path or ""),
                spec=spec,
                expected=expected,
                locked_files=locked_files,
                log=log,
                code="invalid_public_schedule",
                reads=artifact_reads,
                allowed_roles={"public_schedule_not_packet"},
            )
            contexts = schedule.get("contexts") if schedule is not None else None
            scheduled: list[str] = []
            if not isinstance(contexts, list):
                log.add("invalid_public_schedule_contexts", release_id=spec.release_id)
                contexts = []
            for context in contexts:
                files = context.get("packet_files") if isinstance(context, Mapping) else None
                if not isinstance(files, list) or not all(isinstance(item, str) for item in files):
                    log.add("invalid_public_schedule_context", release_id=spec.release_id)
                    continue
                scheduled.extend(files)
            if sorted(scheduled) != packet_paths or len(scheduled) != len(set(scheduled)):
                log.add("public_schedule_packet_coverage_mismatch", release_id=spec.release_id)
            if schedule is not None and (
                schedule.get("packet_count") != len(packet_paths)
                or schedule.get("context_count") != len(contexts)
            ):
                log.add("public_schedule_count_mismatch", release_id=spec.release_id)
            receipt_fields["contexts_checked"] = len(contexts)
            validators.extend(
                [
                    "audittracebench.scenario_first.counterfactual.canonical.digest_json",
                    "audittracebench.scenario_first.counterfactual.materialization._walk_public_control",
                    "audittracebench.scenario_first.counterfactual.materialization._assert_opaque_packet_handles",
                    "audittracebench.scenario_first.counterfactual.firewall.assert_public_packet",
                ]
            )
        except Exception as exc:
            log.add(
                "counterfactual_in_memory_validator_failure",
                release_id=spec.release_id,
                message=f"{type(exc).__name__}: {exc}",
            )

    elif spec.validator_kind == "counterfactual_model_sample":
        try:
            module = importlib.import_module(
                "experiments.prepare_counterfactual_model_auditor_sample"
            )
            public_firewall = importlib.import_module(
                "audittracebench.scenario_first.counterfactual.firewall"
            )
            if manifest is None:
                raise ValueError("missing public manifest")
            computed = module.document_digest(manifest, "public_fingerprint_sha256")
            recorded = manifest.get("public_fingerprint_sha256")
            receipt_fields["computed_public_manifest_fingerprint_sha256"] = computed
            receipt_fields["recorded_public_manifest_fingerprint_sha256"] = recorded
            if computed != recorded:
                log.add("public_handoff_fingerprint_mismatch", release_id=spec.release_id)
            route_path = str(manifest.get("route_file") or "")
            route = _load_locked_json_object(
                route_path,
                spec=spec,
                expected=expected,
                locked_files=locked_files,
                log=log,
                code="invalid_public_route",
                reads=artifact_reads,
                allowed_roles={"public_validation_input"},
            )
            if route is not None and module.document_digest(route, "route_sha256") != route.get(
                "route_sha256"
            ):
                log.add("public_route_fingerprint_mismatch", release_id=spec.release_id)
            schema_path = str(manifest.get("response_schema_file") or "")
            schema = _load_locked_json_object(
                schema_path,
                spec=spec,
                expected=expected,
                locked_files=locked_files,
                log=log,
                code="invalid_response_schema",
                reads=artifact_reads,
                allowed_roles={"public_validation_input"},
            )
            if schema != module.response_schema():
                log.add("response_schema_mismatch", release_id=spec.release_id)
            input_paths = sorted(
                relative
                for relative, row in expected.items()
                if row.get("role") == "packet_input"
            )
            for relative in input_paths:
                row = _locked_file_row(
                    relative,
                    spec=spec,
                    expected=expected,
                    locked_files=locked_files,
                    log=log,
                    allowed_roles={"packet_input"},
                )
                if row is None:
                    continue
                artifact_reads.add(relative)
                wrapper = module._strict_json_loads(row["raw"].decode("utf-8"))
                packet = wrapper.get("packet") if isinstance(wrapper, Mapping) else None
                if not isinstance(packet, dict):
                    log.add("missing_input_packet", release_id=spec.release_id, path=relative)
                    continue
                public_firewall.assert_public_packet(packet)
                module._public_stratum(packet)
                records.append(PacketRecord(packet, relative, None))
            requests = route.get("requests") if route is not None else None
            if not isinstance(requests, list):
                log.add("invalid_public_route_requests", release_id=spec.release_id)
                requests = []
            routed_files: list[str] = []
            request_ids: list[str] = []
            for request in requests:
                if not isinstance(request, Mapping):
                    log.add("invalid_public_route_request", release_id=spec.release_id)
                    continue
                relative = request.get("input_file")
                request_id = request.get("request_id")
                if not isinstance(relative, str) or relative not in locked_files:
                    log.add("route_input_not_inventory_locked", release_id=spec.release_id)
                    continue
                if request.get("input_sha256") != locked_files[relative].get("sha256"):
                    log.add("route_input_sha256_mismatch", release_id=spec.release_id)
                routed_files.append(relative)
                request_ids.append(str(request_id))
            if sorted(routed_files) != input_paths or len(routed_files) != len(set(routed_files)):
                log.add("public_route_input_coverage_mismatch", release_id=spec.release_id)
            if len(request_ids) != len(set(request_ids)):
                log.add("duplicate_public_route_request_id", release_id=spec.release_id)
            if manifest.get("counts", {}).get("packets") != len(records):
                log.add("model_sample_packet_count_mismatch", release_id=spec.release_id)
            validators.extend(
                [
                    "experiments.prepare_counterfactual_model_auditor_sample.document_digest",
                    "experiments.prepare_counterfactual_model_auditor_sample._strict_json_loads",
                    "experiments.prepare_counterfactual_model_auditor_sample._public_stratum",
                    "audittracebench.scenario_first.counterfactual.firewall.assert_public_packet",
                ]
            )
        except Exception as exc:
            log.add(
                "counterfactual_model_in_memory_validator_failure",
                release_id=spec.release_id,
                message=f"{type(exc).__name__}: {exc}",
            )

    elif spec.validator_kind == "human_pack":
        try:
            module = importlib.import_module("audittracebench.scenario_first.human_validation")
            if manifest is None:
                raise ValueError("missing public manifest")
            fingerprint_inputs = manifest.get("fingerprint_inputs")
            if not isinstance(fingerprint_inputs, list) or not all(
                isinstance(path, str) for path in fingerprint_inputs
            ):
                raise ValueError("invalid fingerprint_inputs")
            fingerprint_rows: list[dict[str, Any]] = []
            for relative in sorted(fingerprint_inputs):
                row = _locked_file_row(
                    relative,
                    spec=spec,
                    expected=expected,
                    locked_files=locked_files,
                    log=log,
                )
                if row is None:
                    continue
                fingerprint_rows.append(
                    {
                        "path": relative,
                        "bytes": row["bytes"],
                        "sha256": row["sha256"],
                    }
                )
            computed = module.canonical_sha256(fingerprint_rows)
            recorded = manifest.get("handoff_fingerprint_sha256")
            receipt_fields["computed_public_manifest_fingerprint_sha256"] = computed
            receipt_fields["recorded_public_manifest_fingerprint_sha256"] = recorded
            if computed != recorded:
                log.add("public_handoff_fingerprint_mismatch", release_id=spec.release_id)
            rater_packs = manifest.get("rater_packs")
            if not isinstance(rater_packs, list) or not rater_packs:
                log.add("missing_human_rater_pack_list", release_id=spec.release_id)
                rater_packs = []
            all_ids: dict[str, set[str]] = {}
            for rater in rater_packs:
                pack_path = f"{rater}/annotation_pack.jsonl"
                template_path = f"{rater}/response_template.jsonl"
                rows = _load_locked_jsonl(
                    pack_path,
                    spec=spec,
                    expected=expected,
                    locked_files=locked_files,
                    log=log,
                    code="invalid_human_annotation_pack",
                    reads=artifact_reads,
                    allowed_roles={"public_validation_input"},
                ) or []
                templates = _load_locked_jsonl(
                    template_path,
                    spec=spec,
                    expected=expected,
                    locked_files=locked_files,
                    log=log,
                    code="invalid_human_response_template",
                    reads=artifact_reads,
                    allowed_roles={"public_validation_input"},
                ) or []
                ids: list[str] = []
                for line_no, row in enumerate(rows, start=1):
                    module.assert_public_item_blinded(row)
                    annotation_id = str(row.get("annotation_id"))
                    ids.append(annotation_id)
                    records.append(
                        PacketRecord(
                            {
                                "claim": row["claim"],
                                "evidence_view": row["evidence_view"],
                                "packet_id": annotation_id,
                                "view": "FullTrace",
                            },
                            pack_path,
                            line_no,
                        )
                    )
                if len(ids) != len(set(ids)):
                    log.add("duplicate_human_annotation_id", release_id=spec.release_id)
                if len(ids) != manifest.get("sample_items_per_rater"):
                    log.add("human_pack_item_count_mismatch", release_id=spec.release_id)
                all_ids[str(rater)] = set(ids)
                expected_templates = {item: module.blank_response(item) for item in ids}
                actual_templates = {
                    str(row.get("annotation_id")): row for row in templates
                }
                if actual_templates != expected_templates:
                    log.add("human_response_template_mismatch", release_id=spec.release_id)
            id_sets = list(all_ids.values())
            if len(id_sets) >= 2 and any(
                id_sets[left] & id_sets[right]
                for left in range(len(id_sets))
                for right in range(left + 1, len(id_sets))
            ):
                log.add("human_rater_annotation_ids_overlap", release_id=spec.release_id)
            status = _load_locked_json_object(
                "status.json",
                spec=spec,
                expected=expected,
                locked_files=locked_files,
                log=log,
                code="invalid_human_status",
                reads=artifact_reads,
                allowed_roles={"public_validation_input"},
            )
            if status is None or status.get("human_execution_status") != "not_started":
                log.add("human_execution_status_not_frozen", release_id=spec.release_id)
            fingerprint_text = _load_locked_text(
                "FINGERPRINT.sha256",
                spec=spec,
                expected=expected,
                locked_files=locked_files,
                log=log,
                code="invalid_human_fingerprint_file",
                reads=artifact_reads,
                allowed_roles={"public_validation_input"},
            )
            if fingerprint_text is None or fingerprint_text.strip() != recorded:
                log.add("human_fingerprint_file_mismatch", release_id=spec.release_id)
            validators.extend(
                [
                    "audittracebench.scenario_first.human_validation.canonical_sha256",
                    "audittracebench.scenario_first.human_validation.assert_public_item_blinded",
                    "audittracebench.scenario_first.human_validation.blank_response",
                ]
            )
        except Exception as exc:
            log.add(
                "human_pack_in_memory_validator_failure",
                release_id=spec.release_id,
                message=f"{type(exc).__name__}: {exc}",
            )

    elif spec.validator_kind == "truth_review":
        try:
            module = importlib.import_module(
                "audittracebench.scenario_first.counterfactual_truth_review"
            )
            if manifest is None:
                raise ValueError("missing public manifest")
            fingerprint_inputs = manifest.get("fingerprint_inputs")
            if not isinstance(fingerprint_inputs, list) or not all(
                isinstance(path, str) for path in fingerprint_inputs
            ):
                raise ValueError("invalid fingerprint_inputs")
            fingerprint_rows: list[dict[str, Any]] = []
            for relative in sorted(fingerprint_inputs):
                row = _locked_file_row(
                    relative,
                    spec=spec,
                    expected=expected,
                    locked_files=locked_files,
                    log=log,
                )
                if row is None:
                    continue
                fingerprint_rows.append(
                    {
                        "path": relative,
                        "bytes": row["bytes"],
                        "sha256": row["sha256"],
                    }
                )
            computed = module.canonical_sha256(fingerprint_rows)
            recorded = manifest.get("handoff_fingerprint_sha256")
            receipt_fields["computed_public_manifest_fingerprint_sha256"] = computed
            receipt_fields["recorded_public_manifest_fingerprint_sha256"] = recorded
            if computed != recorded:
                log.add("public_handoff_fingerprint_mismatch", release_id=spec.release_id)
            review_rows = _load_locked_jsonl(
                "review_pairs.jsonl",
                spec=spec,
                expected=expected,
                locked_files=locked_files,
                log=log,
                code="invalid_truth_review_pairs",
                reads=artifact_reads,
                allowed_roles={"public_validation_input"},
            ) or []
            review_ids: list[str] = []
            for line_no, item in enumerate(review_rows, start=1):
                try:
                    module.assert_review_item_blinded(item)
                except Exception as exc:
                    log.add(
                        "truth_review_item_not_blinded",
                        release_id=spec.release_id,
                        path="review_pairs.jsonl",
                        message=f"line {line_no}: {type(exc).__name__}: {exc}",
                    )
                    continue
                review_id = str(item.get("review_id"))
                review_ids.append(review_id)
                for slot in module.VARIANT_SLOTS:
                    variant = item[slot]
                    records.append(
                        PacketRecord(
                            {
                                "claim": variant["claim"],
                                "evidence_view": variant["evidence_view"],
                                "packet_id": f"{review_id}::{slot}",
                                "view": "FullTrace",
                            },
                            "review_pairs.jsonl",
                            line_no,
                        )
                    )
            if len(review_ids) != len(set(review_ids)):
                log.add("duplicate_truth_review_id", release_id=spec.release_id)
            if len(review_ids) != manifest.get("review_pairs"):
                log.add("truth_review_pair_count_mismatch", release_id=spec.release_id)
            templates = _load_locked_jsonl(
                "response_template.jsonl",
                spec=spec,
                expected=expected,
                locked_files=locked_files,
                log=log,
                code="invalid_truth_review_template",
                reads=artifact_reads,
                allowed_roles={"public_validation_input"},
            ) or []
            template_ids = {str(row.get("review_id")) for row in templates}
            if template_ids != set(review_ids):
                log.add("truth_review_template_id_mismatch", release_id=spec.release_id)
            for row in templates:
                if any(
                    row.get(field) is not None for field in module.REVIEW_RESPONSE_FIELDS
                ):
                    log.add(
                        "truth_review_template_not_blank",
                        release_id=spec.release_id,
                        path="response_template.jsonl",
                    )
            status = _load_locked_json_object(
                "status.json",
                spec=spec,
                expected=expected,
                locked_files=locked_files,
                log=log,
                code="invalid_truth_review_status",
                reads=artifact_reads,
                allowed_roles={"public_validation_input"},
            )
            if status is None or status.get("human_execution_status") != "not_started":
                log.add("truth_review_status_not_frozen", release_id=spec.release_id)
            fingerprint_text = _load_locked_text(
                "FINGERPRINT.sha256",
                spec=spec,
                expected=expected,
                locked_files=locked_files,
                log=log,
                code="invalid_truth_review_fingerprint_file",
                reads=artifact_reads,
                allowed_roles={"public_validation_input"},
            )
            if fingerprint_text is None or fingerprint_text.strip() != recorded:
                log.add(
                    "truth_review_fingerprint_file_mismatch", release_id=spec.release_id
                )
            validators.extend(
                [
                    "audittracebench.scenario_first.counterfactual_truth_review.canonical_sha256",
                    "audittracebench.scenario_first.counterfactual_truth_review.assert_review_item_blinded",
                ]
            )
        except Exception as exc:
            log.add(
                "truth_review_in_memory_validator_failure",
                release_id=spec.release_id,
                message=f"{type(exc).__name__}: {exc}",
            )

    else:
        log.add(
            "unknown_validator_kind",
            release_id=spec.release_id,
            message=spec.validator_kind,
        )

    receipt = {
        "validators": sorted(set(validators)),
        "validation_input_mode": "in_memory_from_single_inventory_snapshot",
        "artifact_input_policy": "inventory_locked_public_files_only",
        "inventory_gate_pass": True,
        "inventory_snapshot_file_count": len(locked_files),
        "content_documents_parsed": sorted(artifact_reads),
        "content_documents_parsed_count": len(artifact_reads),
        "filesystem_delegates_invoked": [],
        "require_private": False,
        "private_files_read": False,
        "private_files_read_basis": (
            "validators receive only in-memory bytes captured from the exact registered "
            "public-root inventory snapshot"
        ),
        "runtime_syscall_tracing_used": False,
        "private_contracts_validated": False,
        "result_score_aggregates_packet_validated": False,
        "batches_checked": batches_checked,
        "packets_checked": len(records),
        **receipt_fields,
        "pass": log.total == before,
    }
    return receipt, records


def _phone_matches_are_dates(text: str) -> bool:
    date_spans = [match.span() for match in packet_accounting._DATE_RE.finditer(text)]
    phone_spans = [
        match.span()
        for match in packet_accounting._PHONE_RE.finditer(text)
        if 7 <= len(re.sub(r"\D", "", match.group(0))) <= 15
    ]
    return bool(phone_spans) and all(
        any(start <= left and right <= end for start, end in date_spans)
        for left, right in phone_spans
    )


def _effective_hard_categories(
    value: Any,
    categories: set[str],
    path: tuple[str, ...],
) -> tuple[set[str], str | None]:
    hard = set(categories & HARD_PATTERN_CATEGORIES)
    if not hard or not isinstance(value, str):
        return hard, None
    if "phone_pattern" in hard and _phone_matches_are_dates(value):
        hard.remove("phone_pattern")
        if not hard:
            return hard, "date_matched_by_phone_regex"
    last = path[-1] if path else ""
    if last in OPAQUE_VALUE_KEYS and re.fullmatch(r"[0-9a-fA-F]{16,64}", value):
        return set(), "opaque_hash_or_commitment"
    if (
        len(path) >= 2
        and path[-2] in OPAQUE_CONTAINER_KEYS
        and re.fullmatch(r"[0-9a-fA-F]{16}", value)
    ):
        return set(), "opaque_hash_container_value"
    if last in IDENTIFIER_KEYS or last.endswith("_id"):
        if hard <= {"payment_card_pattern", "phone_pattern"} and re.fullmatch(
            r"[A-Za-z0-9_.:-]+", value
        ):
            return set(), "opaque_identifier"
    if hard == {"credential_pattern"} and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]+", value):
        return set(), "schema_enum_or_key"
    return hard, None


def _signal_component(top_field: str, path: tuple[str, ...]) -> str:
    if top_field in CLAIM_FIELDS:
        return "claim"
    if any(key in TASK_CONTEXT_FIELDS for key in path):
        return "task_context"
    if top_field in EVIDENCE_FIELDS:
        return "evidence"
    if top_field in TASK_CONTEXT_FIELDS:
        return "task_context"
    return "other"


def _policy_allows_hard_evidence(policy: str, path: tuple[str, ...]) -> bool:
    if (
        policy in {"FullTrace", "TaskUtilityRedaction"}
        or policy.startswith("QueryAware<")
    ):
        # TaskUtilityRedaction is the exact, diagnostic task-utility proxy
        # already committed by the baseline builder. It intentionally retains
        # task-relevant public benchmark values and is not a claim of complete
        # PII removal or a faithful privacy-system adaptation.
        return True
    protected_keys = set(path) & RESTRICTED_CONTENT_KEYS
    if policy == "HashIdentity":
        return not bool(protected_keys & {"arguments", "output"})
    if policy in {"CommitmentContent", "PointerContent", "RedactContent"}:
        return not bool(protected_keys & {"arguments", "body", "content", "output", "payload", "text", "value"})
    return False


def _empty_disposition_stats() -> dict[str, Any]:
    return {
        "signal_units": 0,
        "raw_hard_pattern_units": 0,
        "effective_hard_pattern_units": 0,
        "category_match_counts": Counter(),
    }


def _empty_signal_summary() -> dict[str, Any]:
    return {
        "packets_checked": 0,
        "packets_with_sensitive_literal_signal": 0,
        "flagged_value_leaf_count": 0,
        "flagged_key_literal_count": 0,
        "sensitive_key_hint_count": 0,
        "category_match_counts": Counter(),
        "classifications": {
            disposition: _empty_disposition_stats() for disposition in SIGNAL_DISPOSITIONS
        },
        "raw_hard_pattern_units": 0,
        "effective_hard_pattern_units": 0,
        "policy_inconsistent_literal_matches": 0,
    }


def _record_signal_unit(
    summary: dict[str, Any],
    *,
    spec: ReleaseSpec,
    record: PacketRecord,
    top_field: str,
    path: tuple[str, ...],
    value: Any,
    categories: set[str],
    policy: str,
    log: IssueLog,
) -> None:
    raw_hard = set(categories & HARD_PATTERN_CATEGORIES)
    effective_hard, false_positive_reason = _effective_hard_categories(
        value, categories, path
    )
    component = _signal_component(top_field, path)
    policy_inconsistent = False
    if raw_hard and not effective_hard and false_positive_reason is not None:
        disposition = DETECTOR_FALSE_POSITIVE
    elif component == "claim":
        disposition = CLAIM_QUERY_FIELD_HEURISTIC
    elif component == "task_context":
        if spec.task_context_disposition is not None:
            disposition = TASK_CONTEXT_REQUIRES_DISPOSITION
        elif effective_hard:
            disposition = UNCLASSIFIED_HARD_PATTERN
        else:
            disposition = TASK_CONTEXT_REQUIRES_DISPOSITION
            log.add(
                "task_context_missing_registry_disposition",
                release_id=spec.release_id,
                path=record.file,
            )
    elif component == "evidence":
        if effective_hard and not _policy_allows_hard_evidence(policy, path):
            disposition = UNCLASSIFIED_HARD_PATTERN
            policy_inconsistent = True
        else:
            disposition = POLICY_EVIDENCE_FIELD_HEURISTIC
    elif effective_hard:
        disposition = UNCLASSIFIED_HARD_PATTERN
    else:
        disposition = DETECTOR_FALSE_POSITIVE

    stats = summary["classifications"][disposition]
    stats["signal_units"] += 1
    if raw_hard:
        stats["raw_hard_pattern_units"] += 1
        summary["raw_hard_pattern_units"] += 1
    if effective_hard:
        stats["effective_hard_pattern_units"] += 1
        summary["effective_hard_pattern_units"] += 1
    stats["category_match_counts"].update(categories)
    summary["category_match_counts"].update(categories)
    if policy_inconsistent:
        summary["policy_inconsistent_literal_matches"] += 1
        log.add(
            "policy_inconsistent_literal",
            release_id=spec.release_id,
            path=record.file,
            policy=policy or "unknown",
            pattern_categories=effective_hard,
        )
    elif disposition == UNCLASSIFIED_HARD_PATTERN:
        log.add(
            "unclassified_hard_pattern",
            release_id=spec.release_id,
            path=record.file,
            policy=policy or "unknown",
            pattern_categories=effective_hard,
        )


def _scan_signal_value(
    value: Any,
    *,
    summary: dict[str, Any],
    spec: ReleaseSpec,
    record: PacketRecord,
    top_field: str,
    path: tuple[str, ...],
    policy: str,
    log: IssueLog,
) -> int:
    units = 0
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                log.add(
                    "non_string_packet_key",
                    release_id=spec.release_id,
                    path=record.file,
                )
                continue
            child_path = (*path, key)
            if packet_accounting._is_sensitive_key(key):
                _record_signal_unit(
                    summary,
                    spec=spec,
                    record=record,
                    top_field=top_field,
                    path=child_path,
                    value=key,
                    categories={"sensitive_key_hint"},
                    policy=policy,
                    log=log,
                )
                units += 1
            key_categories = set(
                packet_accounting._literal_categories(key, include_long_text=False)
            )
            if key_categories:
                _record_signal_unit(
                    summary,
                    spec=spec,
                    record=record,
                    top_field=top_field,
                    path=child_path,
                    value=key,
                    categories=key_categories,
                    policy=policy,
                    log=log,
                )
                units += 1
            units += _scan_signal_value(
                child,
                summary=summary,
                spec=spec,
                record=record,
                top_field=top_field,
                path=child_path,
                policy=policy,
                log=log,
            )
        return units
    if isinstance(value, list):
        for child in value:
            units += _scan_signal_value(
                child,
                summary=summary,
                spec=spec,
                record=record,
                top_field=top_field,
                path=path,
                policy=policy,
                log=log,
            )
        return units
    if value is None:
        return units
    if not isinstance(value, (str, int, float, bool)):
        log.add(
            "unsupported_packet_leaf",
            release_id=spec.release_id,
            path=record.file,
            message=type(value).__name__,
        )
        return units
    categories: set[str] = set()
    if any(packet_accounting._is_sensitive_key(key) for key in path):
        categories.add("sensitive_field_context")
    if isinstance(value, str):
        categories.update(packet_accounting._literal_categories(value, include_long_text=True))
    if categories:
        _record_signal_unit(
            summary,
            spec=spec,
            record=record,
            top_field=top_field,
            path=path,
            value=value,
            categories=categories,
            policy=policy,
            log=log,
        )
        units += 1
    return units


def _classify_sensitive_signal(
    records: Sequence[PacketRecord],
    *,
    spec: ReleaseSpec,
    log: IssueLog,
) -> dict[str, Any]:
    summary = _empty_signal_summary()
    for record in records:
        packet = record.packet
        summary["packets_checked"] += 1
        try:
            accounting = packet_accounting.account_packet(packet)
        except (TypeError, ValueError, AssertionError) as exc:
            log.add(
                "sensitive_signal_accounting_failure",
                release_id=spec.release_id,
                path=record.file,
                message=f"{type(exc).__name__}: {exc}",
            )
            continue
        signal = accounting["whole_packet"]["sensitive_literal_signal"]
        expected_units = (
            signal["flagged_value_leaf_count"]
            + signal["flagged_key_literal_count"]
            + signal["sensitive_key_hint_count"]
        )
        if signal["present"]:
            summary["packets_with_sensitive_literal_signal"] += 1
        summary["flagged_value_leaf_count"] += signal["flagged_value_leaf_count"]
        summary["flagged_key_literal_count"] += signal["flagged_key_literal_count"]
        summary["sensitive_key_hint_count"] += signal["sensitive_key_hint_count"]
        policy = str(
            packet.get("disclosure_policy")
            or packet.get("policy")
            or packet.get("view")
            or ""
        )
        actual_units = 0
        for top_field, value in packet.items():
            actual_units += _scan_signal_value(
                value,
                summary=summary,
                spec=spec,
                record=record,
                top_field=top_field,
                path=(top_field,),
                policy=policy,
                log=log,
            )
        if actual_units != expected_units:
            log.add(
                "sensitive_signal_reconciliation_failure",
                release_id=spec.release_id,
                path=record.file,
                message=f"accounting={expected_units}, classified={actual_units}",
            )

    signal_units = (
        summary["flagged_value_leaf_count"]
        + summary["flagged_key_literal_count"]
        + summary["sensitive_key_hint_count"]
    )
    classified_units = sum(
        stats["signal_units"] for stats in summary["classifications"].values()
    )
    if signal_units != classified_units:
        log.add(
            "sensitive_signal_total_reconciliation_failure",
            release_id=spec.release_id,
            message=f"accounting={signal_units}, classified={classified_units}",
        )
    output_classifications: dict[str, Any] = {}
    for disposition in SIGNAL_DISPOSITIONS:
        stats = summary["classifications"][disposition]
        output_classifications[disposition] = {
            "signal_units": stats["signal_units"],
            "raw_hard_pattern_units": stats["raw_hard_pattern_units"],
            "effective_hard_pattern_units": stats["effective_hard_pattern_units"],
            "category_match_counts": dict(sorted(stats["category_match_counts"].items())),
        }
    return {
        "method": packet_accounting.SENSITIVE_SIGNAL_VERSION,
        "classification_method": "scenario_first_public_firewall_value_free_disposition_v2.1",
        "classification_basis": "field_policy_heuristic",
        "human_reviewed": False,
        "authorization_verified": False,
        "intended_use_verified": False,
        "raw_values_retained": False,
        "packets_checked": summary["packets_checked"],
        "packets_with_sensitive_literal_signal": summary[
            "packets_with_sensitive_literal_signal"
        ],
        "flagged_value_leaf_count": summary["flagged_value_leaf_count"],
        "flagged_key_literal_count": summary["flagged_key_literal_count"],
        "sensitive_key_hint_count": summary["sensitive_key_hint_count"],
        "broad_signal_units": signal_units,
        "raw_hard_pattern_units": summary["raw_hard_pattern_units"],
        "effective_hard_pattern_units": summary["effective_hard_pattern_units"],
        "category_match_counts": dict(sorted(summary["category_match_counts"].items())),
        "classifications": output_classifications,
        "unclassified_hard_pattern_matches": output_classifications[
            UNCLASSIFIED_HARD_PATTERN
        ]["signal_units"],
        "policy_inconsistent_literal_matches": summary[
            "policy_inconsistent_literal_matches"
        ],
        "task_context_disposition": spec.task_context_disposition,
    }


def _discover_public_roots(
    repo_root: Path,
    *,
    discovery_bases: Sequence[str],
    aep_discovery_bases: Sequence[str],
) -> dict[str, Any]:
    discovered: set[str] = set()
    symlink_entries: set[str] = set()
    walk_errors: list[dict[str, str]] = []

    def relative_for_report(path: Path | str) -> str:
        candidate = Path(path)
        try:
            return candidate.relative_to(repo_root).as_posix()
        except ValueError:
            return str(candidate)

    def onerror(exc: OSError) -> None:
        walk_errors.append(
            {
                "path": relative_for_report(exc.filename or "<unknown>"),
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
        )

    def safe_base(relative_base: str) -> Path | None:
        base = repo_root / relative_base
        try:
            mode = base.lstat().st_mode
        except FileNotFoundError:
            return None
        except OSError as exc:
            onerror(exc)
            return None
        if stat.S_ISLNK(mode):
            symlink_entries.add(relative_for_report(base))
            return None
        if not stat.S_ISDIR(mode):
            walk_errors.append(
                {
                    "path": relative_for_report(base),
                    "error_type": "NotADirectory",
                    "message": "discovery base is not a directory",
                }
            )
            return None
        return base

    def filter_dirnames(current_path: Path, dirnames: list[str]) -> None:
        kept: list[str] = []
        for name in sorted(dirnames):
            child = current_path / name
            if child.is_symlink():
                relative = relative_for_report(child)
                symlink_entries.add(relative)
                if name in {"ai_auditor_public", "public"}:
                    discovered.add(relative)
                continue
            if _private_directory_name(name):
                continue
            kept.append(name)
        dirnames[:] = kept

    for relative_base in discovery_bases:
        base = safe_base(relative_base)
        if base is None:
            continue
        for current, dirnames, _filenames in os.walk(
            base,
            topdown=True,
            followlinks=False,
            onerror=onerror,
        ):
            current_path = Path(current)
            filter_dirnames(current_path, dirnames)
            if current_path.name in {"ai_auditor_public", "public"}:
                discovered.add(relative_for_report(current_path))
    for relative_base in aep_discovery_bases:
        base = safe_base(relative_base)
        if base is None:
            continue
        for current, dirnames, filenames in os.walk(
            base,
            topdown=True,
            followlinks=False,
            onerror=onerror,
        ):
            current_path = Path(current)
            filter_dirnames(current_path, dirnames)
            if "manifest.json" in filenames:
                discovered.add(relative_for_report(current_path))
    return {
        "roots": sorted(discovered),
        "symlink_entries": sorted(symlink_entries),
        "walk_errors": sorted(
            walk_errors,
            key=lambda row: (row["path"], row["error_type"], row["message"]),
        ),
    }


def _merge_signal_summaries(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    merged = {
        "method": packet_accounting.SENSITIVE_SIGNAL_VERSION,
        "classification_method": "scenario_first_public_firewall_value_free_disposition_v2.1",
        "classification_basis": "field_policy_heuristic",
        "human_reviewed": False,
        "authorization_verified": False,
        "intended_use_verified": False,
        "raw_values_retained": False,
        "packets_checked": 0,
        "packets_with_sensitive_literal_signal": 0,
        "flagged_value_leaf_count": 0,
        "flagged_key_literal_count": 0,
        "sensitive_key_hint_count": 0,
        "broad_signal_units": 0,
        "raw_hard_pattern_units": 0,
        "effective_hard_pattern_units": 0,
        "category_match_counts": Counter(),
        "classifications": {
            disposition: {
                "signal_units": 0,
                "raw_hard_pattern_units": 0,
                "effective_hard_pattern_units": 0,
                "category_match_counts": Counter(),
            }
            for disposition in SIGNAL_DISPOSITIONS
        },
        "unclassified_hard_pattern_matches": 0,
        "policy_inconsistent_literal_matches": 0,
    }
    scalar_keys = (
        "packets_checked",
        "packets_with_sensitive_literal_signal",
        "flagged_value_leaf_count",
        "flagged_key_literal_count",
        "sensitive_key_hint_count",
        "broad_signal_units",
        "raw_hard_pattern_units",
        "effective_hard_pattern_units",
        "unclassified_hard_pattern_matches",
        "policy_inconsistent_literal_matches",
    )
    for row in rows:
        for key in scalar_keys:
            merged[key] += int(row[key])
        merged["category_match_counts"].update(row["category_match_counts"])
        for disposition in SIGNAL_DISPOSITIONS:
            target = merged["classifications"][disposition]
            source = row["classifications"][disposition]
            for key in (
                "signal_units",
                "raw_hard_pattern_units",
                "effective_hard_pattern_units",
            ):
                target[key] += int(source[key])
            target["category_match_counts"].update(source["category_match_counts"])
    merged["category_match_counts"] = dict(sorted(merged["category_match_counts"].items()))
    for disposition in SIGNAL_DISPOSITIONS:
        stats = merged["classifications"][disposition]
        stats["category_match_counts"] = dict(sorted(stats["category_match_counts"].items()))
    return merged


def build_report(
    repo_root: Path | str = ROOT,
    *,
    registry: Sequence[ReleaseSpec] = RELEASE_REGISTRY,
    discovery_bases: Sequence[str] = DISCOVERY_BASES,
    aep_discovery_bases: Sequence[str] = AEP_DISCOVERY_BASES,
    max_violations: int = 50,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    log = IssueLog(max_violations)
    specs = sorted(registry, key=lambda spec: spec.root)
    roots = [spec.root for spec in specs]
    if len(roots) != len(set(roots)):
        log.add("duplicate_registered_root")
    release_ids = [spec.release_id for spec in specs]
    if len(release_ids) != len(set(release_ids)):
        log.add("duplicate_release_id")
    discovery = _discover_public_roots(
        root,
        discovery_bases=discovery_bases,
        aep_discovery_bases=aep_discovery_bases,
    )
    discovered = discovery["roots"]
    registered = sorted(set(roots))
    unknown = sorted(set(discovered) - set(registered))
    for relative in unknown:
        log.add("unknown_discovered_public_root", path=relative)
    for relative in discovery["symlink_entries"]:
        log.add("discovery_symlink_entry", path=relative)
    for row in discovery["walk_errors"]:
        log.add(
            "discovery_walk_error",
            path=row["path"],
            message=f"{row['error_type']}: {row['message']}",
        )

    absolute_roots = {spec.root: root / spec.root for spec in specs}
    release_rows: list[dict[str, Any]] = []
    registered_root_statuses: dict[str, str] = {}
    for spec in specs:
        issue_start = log.total
        count_start = Counter(log.counts)
        public_root = root / spec.root
        root_status = _guard_registered_root(root, spec=spec, log=log)
        registered_root_statuses[spec.root] = root_status
        nested_roots = {
            candidate
            for relative, candidate in absolute_roots.items()
            if relative != spec.root and candidate.is_relative_to(absolute_roots[spec.root])
        }
        if root_status == "safe":
            expected, _manifest_for_inventory, _batch_rows_for_inventory = _expected_inventory(
                public_root,
                spec=spec,
                log=log,
            )
            inventory, locked_files = _audit_inventory(
                public_root,
                spec=spec,
                expected=expected,
                nested_roots=nested_roots,
                log=log,
            )
        else:
            expected, locked_files = {}, {}
            inventory = _empty_inventory(spec)
        if root_status == "safe" and inventory["pass"] is True:
            receipt, packets = _validate_release_packets(
                spec=spec,
                expected=expected,
                locked_files=locked_files,
                log=log,
            )
            sensitive_signal = _classify_sensitive_signal(packets, spec=spec, log=log)
        else:
            receipt = {
                "validators": [],
                "validation_input_mode": "skipped_before_content_validation",
                "artifact_input_policy": "inventory_locked_public_files_only",
                "inventory_gate_pass": False,
                "inventory_snapshot_file_count": 0,
                "content_documents_parsed": [],
                "content_documents_parsed_count": 0,
                "filesystem_delegates_invoked": [],
                "require_private": False,
                "private_files_read": False,
                "private_files_read_basis": (
                    "content validation was not entered because the registered-root or "
                    "inventory gate failed"
                ),
                "runtime_syscall_tracing_used": False,
                "private_contracts_validated": False,
                "result_score_aggregates_packet_validated": False,
                "batches_checked": 0,
                "packets_checked": 0,
                "pass": False,
                "skipped": True,
            }
            sensitive_signal = _classify_sensitive_signal([], spec=spec, log=log)
        issue_delta = log.total - issue_start
        code_delta = {
            code: log.counts[code] - count_start[code]
            for code in sorted(log.counts)
            if log.counts[code] - count_start[code]
        }
        release_rows.append(
            {
                "release_id": spec.release_id,
                "root": spec.root,
                "family": spec.family,
                "expected_schema_version": spec.expected_schema_version,
                "registered_root_status": root_status,
                "inventory": inventory,
                "validator_receipt": receipt,
                "sensitive_literal_signal": sensitive_signal,
                "issue_count": issue_delta,
                "issue_codes": code_delta,
                "pass": issue_delta == 0 and inventory["pass"] and receipt["pass"],
            }
        )

    missing = sorted(
        relative
        for relative, status in registered_root_statuses.items()
        if status == "missing"
    )
    total_signal = _merge_signal_summaries(
        [row["sensitive_literal_signal"] for row in release_rows]
    )
    totals = {
        "registered_roots": len(specs),
        "discovered_roots": len(discovered),
        "unknown_discovered_roots": len(unknown),
        "missing_registered_roots": len(missing),
        "inventory_files": sum(row["inventory"]["file_count"] for row in release_rows),
        "inventory_bytes": sum(row["inventory"]["bytes"] for row in release_rows),
        "manifest_declared_hashes": sum(
            row["inventory"]["manifest_declared_hashes"] for row in release_rows
        ),
        "registry_locked_files": sum(
            row["inventory"]["registry_locked_files"] for row in release_rows
        ),
        "unhashed_files": sum(row["inventory"]["unhashed_files"] for row in release_rows),
        "validator_receipts": len(release_rows),
        "batch_documents_checked": sum(
            int(row["validator_receipt"].get("batches_checked") or 0) for row in release_rows
        ),
        "packet_documents_checked": sum(
            int(row["validator_receipt"].get("packets_checked") or 0) for row in release_rows
        ),
        "violations": log.total,
    }
    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "registry_version": REGISTRY_VERSION,
        "audit_date": AUDIT_DATE,
        "repository_root": ".",
        "scope": (
            "Every registered scenario-first ai_auditor_public root and AEP public handoff; "
            "packet validation excludes result/score aggregates, while registered "
            "aggregate-only result roots receive intrinsic single-snapshot validation."
        ),
        "privacy_boundary": {
            "artifact_input_policy": "inventory_locked_registered_public_files_only",
            "content_validation_requires_inventory_pass": True,
            "require_private": False,
            "private_files_read": False,
            "private_files_read_basis": (
                "registered paths reject symlinks before manifest reads; exact inventory "
                "bytes are captured once and validators receive only that in-memory snapshot"
            ),
            "runtime_syscall_tracing_used": False,
            "credentials_inspected": False,
            "models_invoked": False,
            "unknown_roots_read": False,
        },
        "discovery_guard": {
            "discovery_bases": list(discovery_bases),
            "aep_discovery_bases": list(aep_discovery_bases),
            "registered_roots": registered,
            "discovered_roots": discovered,
            "unknown_discovered_roots": unknown,
            "missing_registered_roots": missing,
            "registered_root_statuses": registered_root_statuses,
            "symlink_entries": discovery["symlink_entries"],
            "walk_errors": discovery["walk_errors"],
            "pass": (
                not unknown
                and not missing
                and not discovery["symlink_entries"]
                and not discovery["walk_errors"]
                and all(status == "safe" for status in registered_root_statuses.values())
            ),
        },
        "release_registry": [
            {
                "release_id": spec.release_id,
                "root": spec.root,
                "family": spec.family,
                "validator_kind": spec.validator_kind,
                "inventory_mode": spec.inventory_mode,
                "expected_inventory_fingerprint_sha256": spec.expected_inventory_fingerprint_sha256,
                "task_context_disposition": spec.task_context_disposition,
            }
            for spec in specs
        ],
        "releases": release_rows,
        "sensitive_literal_signal": total_signal,
        "aggregate_boundary": {
            "packet_input_scope": (
                "manifested packet batches, packet files, model inputs, and human annotation "
                "packs only"
            ),
            "result_and_score_aggregates_in_packet_validation": False,
            "registered_aggregate_result_validation": (
                "intrinsic_single_locked_public_root_snapshot_not_rescoring"
            ),
            "cross_artifact_aggregate_verification_in_firewall": False,
            "aep_score_files_inventory_only": True,
        },
        "totals": totals,
        "violations": log.details,
        "violation_detail_limit": max(0, max_violations),
        "violation_details_truncated": log.total > len(log.details),
        "pass": log.total == 0 and all(row["pass"] for row in release_rows),
    }
    report["report_payload_fingerprint_sha256"] = _canonical_sha256(report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--write-report",
        action="store_true",
        help=(
            "explicitly create the default append-only report; an existing "
            "different report is never overwritten"
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "do not write a report; require the deterministic rebuild to match "
            "the expected append-only report byte for byte"
        ),
    )
    parser.add_argument(
        "--expected-report",
        type=Path,
        help=(
            "report to compare in --check mode (defaults to the task-specific "
            "v2.9 report)"
        ),
    )
    parser.add_argument("--max-violations", type=int, default=50)
    args = parser.parse_args(argv)
    write_requested = args.write_report or args.report is not None
    check_requested = args.check or not write_requested
    if check_requested and write_requested:
        parser.error("--check cannot be combined with --report or --write-report")
    if not check_requested and args.expected_report is not None:
        parser.error("--expected-report requires --check")

    repo_root = args.root.resolve()
    report = build_report(
        repo_root,
        max_violations=args.max_violations,
    )
    payload = render_report(report)
    payload_sha256 = hashlib.sha256(payload).hexdigest()

    if check_requested:
        expected_report = args.expected_report or DEFAULT_REPORT_RELATIVE
        if not expected_report.is_absolute():
            expected_report = repo_root / expected_report
        expected_sha256 = None
        byte_identical = False
        comparison_issue = _report_authority_path_issue(
            expected_report,
            operation="read",
        )
        if comparison_issue is None:
            try:
                expected_payload = _read_file_no_follow(expected_report)
            except OSError as exc:
                comparison_issue = (
                    f"could not read expected report {expected_report}: {exc}"
                )
            else:
                expected_sha256 = hashlib.sha256(expected_payload).hexdigest()
                byte_identical = expected_payload == payload
                if not byte_identical:
                    comparison_issue = (
                        "rebuilt public firewall report does not match the expected "
                        f"append-only report: {expected_report}"
                    )
        if comparison_issue:
            print(f"error: {comparison_issue}", file=sys.stderr)
        print(
            json.dumps(
                {
                    "pass": bool(report["pass"]) and byte_identical,
                    "report_pass": report["pass"],
                    "expected_report": str(expected_report),
                    "expected_report_sha256": expected_sha256,
                    "rebuilt_report_sha256": payload_sha256,
                    "byte_identical": byte_identical,
                    "totals": report["totals"],
                    "unclassified_hard_pattern_matches": report[
                        "sensitive_literal_signal"
                    ]["unclassified_hard_pattern_matches"],
                    "policy_inconsistent_literal_matches": report[
                        "sensitive_literal_signal"
                    ]["policy_inconsistent_literal_matches"],
                },
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            )
        )
        return 0 if report["pass"] and byte_identical else 2

    report_path = args.report or DEFAULT_REPORT_RELATIVE
    if not report_path.is_absolute():
        report_path = repo_root / report_path
    write_status = "not_written"
    write_issue = None
    if not report["pass"]:
        write_issue = (
            "refusing to write a failing public firewall report as an "
            "append-only authority"
        )
    elif path_issue := _append_only_report_path_issue(report_path):
        write_issue = path_issue
    else:
        try:
            existing = _read_file_no_follow(report_path)
        except FileNotFoundError:
            # The leaf or one of its lexical parents is absent. Create every
            # missing parent and the leaf through no-follow directory
            # descriptors; never switch back to path-based mkdir/open/unlink.
            write_issue = _append_only_report_path_issue(report_path)
            if write_issue is None:
                try:
                    _write_new_report_exclusive(report_path, payload)
                except _IncompleteReportRetainedError as exc:
                    write_status = "incomplete_retained"
                    write_issue = f"could not write report {report_path}: {exc}"
                except OSError as exc:
                    write_issue = f"could not write report {report_path}: {exc}"
                else:
                    write_status = "created"
        except OSError as exc:
            write_issue = f"could not read existing report {report_path}: {exc}"
        else:
            if existing == payload:
                write_status = "already_identical"
            else:
                write_issue = (
                    "refusing to overwrite a different append-only public "
                    f"firewall report: {report_path}"
                )
    if write_issue:
        print(f"error: {write_issue}", file=sys.stderr)
    print(
        json.dumps(
            {
                "pass": bool(report["pass"]) and write_issue is None,
                "report": str(report_path),
                "report_sha256": payload_sha256,
                "write_status": write_status,
                "totals": report["totals"],
                "unclassified_hard_pattern_matches": report["sensitive_literal_signal"][
                    "unclassified_hard_pattern_matches"
                ],
                "policy_inconsistent_literal_matches": report[
                    "sensitive_literal_signal"
                ]["policy_inconsistent_literal_matches"],
            },
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["pass"] and write_issue is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
