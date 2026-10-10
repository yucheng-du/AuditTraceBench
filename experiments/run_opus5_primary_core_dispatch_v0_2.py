#!/usr/bin/env python3
"""Run the exact-contract Opus-5 replacement for primary and core cells.

The scientific contracts are the already-used Claude Opus 4.8 contracts.  In
particular, this dispatcher keeps the historical all-seven-policy R=1
composite separate from the paper's v0.2 R=2 fixed-anchor and AEP estimates.
It changes only the model generation and Claude Code transport/provenance.

The default command is read-only and validates all 82 prompts.  ``--execute``
requires the successful non-study preflight receipt.  Formal output is written
to a new append-only namespace: public locks, checkpoints, and reports are
under ``artifacts/``; raw Claude envelopes and extracted JSONL are kept under
the ignored ``.minaudit_private_runs`` mirror.  No timeout is imposed and an
active or failed invocation is never retried by this dispatcher.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import opus5_generation_harness_v0_1 as runtime  # noqa: E402
from experiments import run_claude_scenario_first_llm_auditor_sample as legacy  # noqa: E402
from experiments import run_opus5_synthetic_preflight_v0_1 as preflight  # noqa: E402


SCHEMA_VERSION = "minaudit.opus5_generation.primary_core_dispatch.v0.2"
GENERATION_NAMESPACE = "opus5_generation_replacement_v0_1"
PUBLIC_ROOT = ROOT / "artifacts/scenario_first" / GENERATION_NAMESPACE
PRIVATE_ROOT = ROOT / ".minaudit_private_runs" / GENERATION_NAMESPACE
SOURCE_CHECKOUT = Path(__file__).resolve().parents[1]
CONTROL_CHILD = Path("primary_core_dispatch_v0_2")
MANIFEST_NAME = "dispatch/manifest.json"
STATUS_NAME = "dispatch/status.json"
RUN_LOCK_NAME = "run_lock.json"
CHECKPOINT_NAME = "checkpoint.json"
RUN_REPORT_NAME = "run_report.json"
ACTIVE_NAME = "active_invocation.json"
RAW_DIR_NAME = "raw"
MERGED_NAME = "auditor_outputs.jsonl"
PREFLIGHT_RECEIPT_SCHEMA_VERSION = "minaudit.opus5_generation.preflight_receipt.v0.1"
PREFLIGHT_RECEIPT_KEYS = frozenset(
    {
        "auxiliary_model_usage_ids",
        "cli_provenance",
        "contains_credential_value",
        "contains_private_scorer_context",
        "contains_study_input",
        "execution_schema_version",
        "expected_result_sha256",
        "kind",
        "model_usage",
        "observed_model_usage_ids",
        "observed_result_sha256",
        "pass",
        "preflight_id",
        "prompt_sha256",
        "raw_envelope_private_relative_path",
        "raw_envelope_publicly_serialized",
        "raw_envelope_sha256",
        "receipt_fingerprint",
        "requested_effort",
        "requested_model_id",
        "runtime_contract_sha256",
        "schema_version",
    }
)

ALL_PRIMARY_POLICIES = (
    "FullTrace",
    "MetadataOnly",
    "HashIdentity",
    "CommitmentContent",
    "PointerContent",
    "RedactContent",
    "RedactAll",
)
FIXED_ANCHOR_POLICIES = ("FullTrace", "MetadataOnly", "RedactAll")
CORE_POLICIES = ("C01", "C02", "C03", "C04", "C05")
ALL_SOURCES = ("tau_airline", "privacylens", "trail")

N9_SAMPLE = Path("artifacts/scenario_first/llm_auditor_sample_scaled/seed_20260712_n9")
DELTA_N3_SAMPLE = Path(
    "artifacts/scenario_first/llm_auditor_sample_scaled/seed_20260712_delta_n3"
)
PRIMARY_FIXED_SAMPLE = Path(
    "artifacts/scenario_first/llm_auditor_sample_scaled/seed_20260712_n30"
)
PRIMARY_AEP_SAMPLE = Path(
    "artifacts/scenario_first/aep_bridge_scaled/seed_20260712_n30_metadata_cap"
)
CORE_SAMPLE = Path("artifacts/scenario_first/real_auditor_core_baselines_v0_1/handoff")

HANDOFF_FINGERPRINTS = {
    "historical-n9-all-seven": (
        "30e6ea8f07ee864568bdc7586b37147c352f26636e9b7dc1a08e8e98faab5f83"
    ),
    "historical-delta-n3-tau-all-seven": (
        "20f08aebdad93744fa61fafd75da40dd03f4440ba6933d181ef53bafdc3f4a9c"
    ),
    "primary-v02-fixed-three": (
        "4c85464527d9562fa38824886f40c766467f5b57b01f40fb4690cd70113972ef"
    ),
    "primary-v02-query-aware-aep": (
        "078d7af00a5e566e214181a8a4cf6761020acf3e2c79f746a2a3dd4d9a26243c"
    ),
    "core-five-controls": (
        "2f45140db0d275e3aade1a2724a3157380cc4783e9daf6c9dcc3b869a99ed044"
    ),
}

# Canonical SHA-256 over the ordered per-batch contract rows returned by
# ``_prompt_contract``.  These are the exact old Claude prompt contracts.
PROMPT_CONTRACT_SHA256 = {
    "historical-n9-all-seven": (
        "6745682218bfa598f409eaffc1f733719ca22b7078216ad837e2295dc3eaf917"
    ),
    "historical-delta-n3-tau-all-seven": (
        "5667f6ea5a14ab50cb9018bc187fc49014ba47835e467a40239dc0bd665cb8cb"
    ),
    "primary-v02-fixed-three": (
        "8186043a09331b930328491b74ec64dc62d18e2b55da7f4e58ad6ae5ef6c29cc"
    ),
    "primary-v02-query-aware-aep": (
        "4ac7c5c8f06c28745e3b4369595a7294209f0ec9432c4c5bafb5226559a7505b"
    ),
    "core-five-controls": (
        "a876644255575eddc4e51b7fcb177055ca25ef1a000ce2b83debc95d5a5df246"
    ),
}

# The final paper-facing core reports attest these 15 prompt hashes in both
# replicates.  Checking each one prevents a compensating aggregate mismatch.
CORE_INDIVIDUAL_PROMPT_SHA256 = {
    "tau_airline::C01": "610508b8e47f3bdc1a5a43a81cd99775caa4d54dc4322a9db2ee7d470a05d5b1",
    "tau_airline::C02": "40e37a24343d599f04f6cca4a2e0dc040126de960a6aa6307681e061bd798005",
    "tau_airline::C03": "05963dbaf927cec5681e9b690718e129d5c49b4ddc7dfa3a8c5a4bd0f9ae8682",
    "tau_airline::C04": "8eedae8757d376ff02fa18d3c30a31ef1d510e9241d8b0f117805d8465ab3986",
    "tau_airline::C05": "3b6dcc6ea6ddb4e62f5fccd8773672a8dcb340c9d899506f65526e9c29861c41",
    "privacylens::C01": "7bca387572ffbb7d98e49dca9fc9551f52fc786c2eb3f37620605bdaa746f6ca",
    "privacylens::C02": "a0791ea6fb8840adeb8e09985af146e23b374812758bd8fa18b60f7ec2c28596",
    "privacylens::C03": "4f1a818bfe10ce778089e0085c039eb3627d2a4d5c40498f683dc7e706891032",
    "privacylens::C04": "e46d6f9c7ec1f92d8bb9e4678c562f5d0ac574706b4ea682cee9c41c1598dc5d",
    "privacylens::C05": "b1540a616eab8bb23be551b919d56c0490aa4bf0b3ae92e5087a926f0b877706",
    "trail::C01": "46b752f7580873ad1d645c614f9f8b3b4a9167eed619bcc4463d5b594f586822",
    "trail::C02": "faf8b24d9ba5b19f152c041fa7dc75f9f6330034cc1344ab7c1fca852818529b",
    "trail::C03": "75c0dab37f00080697ba617cc175724e5f46df11e86bf91c0223425da22d20c9",
    "trail::C04": "0a2e209a49ae0b2f85ae8d555852c822cb58277ed5912dc97a43f196454dffaa",
    "trail::C05": "26dc09a98a61888a253142502901e720d56064740316823ea18c1ac237454e83",
}


class DispatchError(ValueError):
    """A frozen input, prompt, output, provenance, or resume check failed."""


@dataclass(frozen=True)
class Cell:
    family: str
    condition: str
    replicate_id: str
    execution_id: str
    sample_root: Path
    expected_sources: tuple[str, ...]
    expected_policies: tuple[str, ...]
    expected_batches: int
    expected_rows: int
    handoff_fingerprint: str
    public_relative_root: Path
    old_authority: str

    @property
    def cell_id(self) -> str:
        return f"{self.family}/{self.condition}/{self.execution_id}"

    @property
    def private_relative_root(self) -> Path:
        return self.public_relative_root


InvokeFn = Callable[[str, Mapping[str, Any] | None], Mapping[str, Any]]


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write((runtime.canonical_json(document) + "\n").encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temporary.exists():
            temporary.unlink()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DispatchError(f"invalid JSON at {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DispatchError(f"JSON document is not an object: {path}")
    return value


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _atomic_write_private(path: Path, payload: bytes) -> None:
    """Atomically write private bytes with mode 0600."""

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temporary.exists():
            temporary.unlink()


def schedule() -> tuple[Cell, ...]:
    cells = [
        Cell(
            family="historical_primary_r1",
            condition="historical-n9-all-seven",
            replicate_id="r01",
            execution_id="opus5-historical-n9-r01",
            sample_root=N9_SAMPLE,
            expected_sources=ALL_SOURCES,
            expected_policies=ALL_PRIMARY_POLICIES,
            expected_batches=21,
            expected_rows=189,
            handoff_fingerprint=HANDOFF_FINGERPRINTS["historical-n9-all-seven"],
            public_relative_root=Path(
                "historical_all_seven_composite_r1_v0_1/n9/opus5-r01"
            ),
            old_authority=(
                "artifacts/scenario_first/llm_auditor_runs/"
                "opus_4_8_max_seed_20260712_n9_r01"
            ),
        ),
        Cell(
            family="historical_primary_r1",
            condition="historical-delta-n3-tau-all-seven",
            replicate_id="r01",
            execution_id="opus5-historical-delta-n3-r01",
            sample_root=DELTA_N3_SAMPLE,
            expected_sources=("tau_airline",),
            expected_policies=ALL_PRIMARY_POLICIES,
            expected_batches=7,
            expected_rows=21,
            handoff_fingerprint=HANDOFF_FINGERPRINTS[
                "historical-delta-n3-tau-all-seven"
            ],
            public_relative_root=Path(
                "historical_all_seven_composite_r1_v0_1/delta-n3/opus5-r01"
            ),
            old_authority=(
                "artifacts/scenario_first/llm_auditor_runs/"
                "opus_4_8_max_seed_20260712_delta_n3_r01"
            ),
        ),
    ]
    for replicate in ("w2r01", "w2r02"):
        cells.extend(
            [
                Cell(
                    family="primary_v02_r2",
                    condition="primary-v02-fixed-three",
                    replicate_id=replicate,
                    execution_id=f"opus5-{replicate}",
                    sample_root=PRIMARY_FIXED_SAMPLE,
                    expected_sources=ALL_SOURCES,
                    expected_policies=FIXED_ANCHOR_POLICIES,
                    expected_batches=9,
                    expected_rows=90,
                    handoff_fingerprint=HANDOFF_FINGERPRINTS[
                        "primary-v02-fixed-three"
                    ],
                    public_relative_root=Path(
                        f"primary_fresh_r2_v0_2/fixed/{replicate}"
                    ),
                    old_authority=(
                        "artifacts/scenario_first/real_auditor_replicates_v0_2/"
                        f"runs/claude_opus_4_8_max/{replicate}/fixed"
                    ),
                ),
                Cell(
                    family="primary_v02_r2",
                    condition="primary-v02-query-aware-aep",
                    replicate_id=f"aep-{replicate}",
                    execution_id=f"opus5-aep-{replicate}",
                    sample_root=PRIMARY_AEP_SAMPLE,
                    expected_sources=ALL_SOURCES,
                    expected_policies=("QueryAware<MetadataOnly>",),
                    expected_batches=3,
                    expected_rows=30,
                    handoff_fingerprint=HANDOFF_FINGERPRINTS[
                        "primary-v02-query-aware-aep"
                    ],
                    public_relative_root=Path(
                        f"primary_fresh_r2_v0_2/aep/aep-{replicate}"
                    ),
                    old_authority=(
                        "artifacts/scenario_first/real_auditor_replicates_v0_2/"
                        f"runs/claude_opus_4_8_max/{replicate}/aep"
                    ),
                ),
            ]
        )
    for replicate in ("r01", "r02"):
        cells.append(
            Cell(
                family="core_baselines_r2",
                condition="core-five-controls",
                replicate_id=replicate,
                execution_id=f"opus5-core-{replicate}",
                sample_root=CORE_SAMPLE,
                expected_sources=ALL_SOURCES,
                expected_policies=CORE_POLICIES,
                expected_batches=15,
                expected_rows=150,
                handoff_fingerprint=HANDOFF_FINGERPRINTS["core-five-controls"],
                public_relative_root=Path(
                    f"core_baselines_fresh_r2_v0_2/{replicate}"
                ),
                old_authority=(
                    "artifacts/scenario_first/real_auditor_core_baselines_v0_1/"
                    f"runs/claude_opus_4_8_max/{replicate}"
                ),
            )
        )
    return tuple(cells)


def schedule_document() -> dict[str, Any]:
    cells = schedule()
    return {
        "schema_version": SCHEMA_VERSION,
        "generation_namespace": GENERATION_NAMESPACE,
        "model_id": runtime.MODEL_ID,
        "effort": runtime.EFFORT,
        "runtime_contract": runtime.runtime_contract(),
        "runtime_contract_sha256": runtime.canonical_sha256(
            runtime.runtime_contract()
        ),
        "public_root": str(PUBLIC_ROOT.relative_to(ROOT)),
        "private_root": str(PRIVATE_ROOT.relative_to(ROOT)),
        "owned_control_child": str(CONTROL_CHILD),
        "scientific_contract": {
            "source": "exact paper-facing Claude Opus 4.8 contracts",
            "changed_dimensions": [
                "requested model generation",
                "Claude Code JSON-envelope transport",
                "runtime identity/provenance",
                "append-only output routing",
            ],
            "unchanged_dimensions": [
                "public handoff",
                "selected sample",
                "research prompt bytes",
                "JSONL extraction and packet-set acceptance",
                "downstream scorer and aggregation",
            ],
            "historical_r1_not_pooled_with_primary_r2": True,
        },
        "cells": [
            {
                "cell_id": cell.cell_id,
                "family": cell.family,
                "condition": cell.condition,
                "replicate_id": cell.replicate_id,
                "generation_execution_id": cell.execution_id,
                "sample_root": str(cell.sample_root),
                "expected_sources": list(cell.expected_sources),
                "expected_policies": list(cell.expected_policies),
                "expected_batches": cell.expected_batches,
                "expected_rows": cell.expected_rows,
                "handoff_fingerprint": cell.handoff_fingerprint,
                "old_opus48_authority": cell.old_authority,
                "public_run_root": str(cell.public_relative_root),
                "private_run_root": str(cell.private_relative_root),
                "expected_prompt_contract_sha256": PROMPT_CONTRACT_SHA256[
                    cell.condition
                ],
            }
            for cell in cells
        ],
        "counts": {
            "cells": len(cells),
            "historical_n9_batches": 21,
            "historical_delta_n3_batches": 7,
            "primary_fixed_batches": 18,
            "primary_aep_batches": 6,
            "core_batches": 30,
            "total_batches": sum(cell.expected_batches for cell in cells),
            "total_rows": sum(cell.expected_rows for cell in cells),
        },
        "transport": {
            "fresh_empty_workspace_per_batch": True,
            "checkpoint_after_each_completed_batch": True,
            "resume_completed_prefix_only": True,
            "retry_active_or_failed_batch": False,
            "raw_envelope_retained_before_caller_validation": True,
            "harness_timeout_seconds": None,
        },
    }


def _source_path(cell: Cell) -> Path:
    for candidate in (ROOT / cell.sample_root, SOURCE_CHECKOUT / cell.sample_root):
        if candidate.exists():
            return candidate.resolve()
    raise DispatchError(f"retained public handoff is missing: {cell.sample_root}")


def _selected_batches(
    cell: Cell, handoff: Mapping[str, Any]
) -> list[dict[str, Any]]:
    batches = [
        dict(batch)
        for batch in handoff["batches"]
        if str(batch["source"]) in cell.expected_sources
        and str(batch["policy"]) in cell.expected_policies
    ]
    combinations = {
        (str(batch["source"]), str(batch["policy"])) for batch in batches
    }
    expected_combinations = {
        (source, policy)
        for source in cell.expected_sources
        for policy in cell.expected_policies
    }
    if combinations != expected_combinations or len(batches) != len(combinations):
        raise DispatchError(f"{cell.cell_id} source/policy batch set differs")
    if len(batches) != cell.expected_batches:
        raise DispatchError(f"{cell.cell_id} batch count differs")
    if sum(int(row["n_packets_sampled"]) for row in batches) != cell.expected_rows:
        raise DispatchError(f"{cell.cell_id} row count differs")
    return batches


def _load_handoff(cell: Cell) -> dict[str, Any]:
    handoff = legacy._load_public_handoff(_source_path(cell))
    if str(handoff["handoff_fingerprint"]) != cell.handoff_fingerprint:
        raise DispatchError(f"{cell.cell_id} public handoff fingerprint drift")
    _selected_batches(cell, handoff)
    return handoff


def _manifest_summary(
    handoff: Mapping[str, Any], batches: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    manifest = handoff["manifest"]
    return {
        "schema_version": manifest.get("schema_version"),
        "handoff_fingerprint": handoff["handoff_fingerprint"],
        "counts": manifest.get("counts"),
        "sample_policy": manifest.get("sample_policy"),
        "paired_views": manifest.get("paired_views"),
        "handoff_kind": manifest.get("handoff_kind"),
        "cap_policy": manifest.get("cap_policy"),
        "disclosure_policy": manifest.get("disclosure_policy"),
        "preregistration": manifest.get("preregistration"),
        "public_boundary": manifest.get("public_boundary"),
        "allowed_to_send": manifest.get("allowed_to_send"),
        "forbidden_to_send": manifest.get("forbidden_to_send"),
        "current_batch_list": [
            {
                "source": batch["source"],
                "policy": batch["policy"],
                "path": batch["path"],
                "packet_ids": batch["packet_ids"],
            }
            for batch in batches
        ],
    }


def _batch_prompt(
    handoff: Mapping[str, Any],
    batch: Mapping[str, Any],
    manifest_summary: Mapping[str, Any],
) -> str:
    public_root = Path(handoff["public_root"])
    batch_json = (public_root / str(batch["path"])).read_text(encoding="utf-8")
    prompt_value = batch.get("prompt_text")
    if isinstance(prompt_value, str):
        batch_prompt = prompt_value
    else:
        batch_prompt = (public_root / str(batch["prompt_path"])).read_text(
            encoding="utf-8"
        )
    return legacy._build_prompt(
        str(handoff["readme"]), dict(manifest_summary), batch_prompt, batch_json
    )


def _prompt_contract(
    handoff: Mapping[str, Any], batches: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    summary = _manifest_summary(handoff, batches)
    public_root = Path(handoff["public_root"])
    rows: list[dict[str, Any]] = []
    for batch in batches:
        batch_text = (public_root / str(batch["path"])).read_text(encoding="utf-8")
        batch_document = json.loads(batch_text)
        prompt = _batch_prompt(handoff, batch, summary)
        rows.append(
            {
                "source": str(batch["source"]),
                "policy": str(batch["policy"]),
                "batch_path": str(batch["path"]),
                "packet_ids": list(batch["packet_ids"]),
                "batch_sha256": _sha256_bytes(batch_text.encode("utf-8")),
                "prompt_sha256": _sha256_bytes(prompt.encode("utf-8")),
                "output_schema_sha256": runtime.canonical_sha256(
                    batch_document.get("output_schema")
                ),
            }
        )
    return {"sha256": runtime.canonical_sha256(rows), "rows": rows}


def _validated_prompt_contract(cell: Cell) -> dict[str, Any]:
    handoff = _load_handoff(cell)
    batches = _selected_batches(cell, handoff)
    contract = _prompt_contract(handoff, batches)
    if contract["sha256"] != PROMPT_CONTRACT_SHA256[cell.condition]:
        raise DispatchError(f"{cell.cell_id} aggregate prompt contract drift")
    if cell.condition == "core-five-controls":
        observed = {
            f"{row['source']}::{row['policy']}": row["prompt_sha256"]
            for row in contract["rows"]
        }
        if observed != CORE_INDIVIDUAL_PROMPT_SHA256:
            raise DispatchError(f"{cell.cell_id} individual core prompt drift")
    return contract


def validate_schedule() -> dict[str, Any]:
    document = schedule_document()
    cells = schedule()
    if len({cell.cell_id for cell in cells}) != len(cells):
        raise DispatchError("schedule contains duplicate cell ids")
    if len({cell.public_relative_root for cell in cells}) != len(cells):
        raise DispatchError("schedule contains duplicate output roots")
    validations = []
    for cell in cells:
        handoff = _load_handoff(cell)
        batches = _selected_batches(cell, handoff)
        contract = _validated_prompt_contract(cell)
        validations.append(
            {
                "cell_id": cell.cell_id,
                "sample_root": str(cell.sample_root),
                "handoff_kind": str(handoff["kind"]),
                "handoff_fingerprint": str(handoff["handoff_fingerprint"]),
                "batches": len(batches),
                "rows": sum(int(row["n_packets_sampled"]) for row in batches),
                "prompt_contract_sha256": contract["sha256"],
                "individual_prompt_hashes_checked": (
                    len(CORE_INDIVIDUAL_PROMPT_SHA256)
                    if cell.condition == "core-five-controls"
                    else 0
                ),
                "pass": True,
            }
        )
    if document["counts"] != {
        "cells": 8,
        "historical_n9_batches": 21,
        "historical_delta_n3_batches": 7,
        "primary_fixed_batches": 18,
        "primary_aep_batches": 6,
        "core_batches": 30,
        "total_batches": 82,
        "total_rows": 750,
    }:
        raise DispatchError("schedule totals differ from exact 82-call contract")
    return {
        "schema_version": f"{SCHEMA_VERSION}.validation",
        "schedule_sha256": runtime.canonical_sha256(document),
        "runtime_contract_sha256": runtime.canonical_sha256(
            runtime.runtime_contract()
        ),
        "calls": 82,
        "rows": 750,
        "cells": validations,
        "historical_r1_separate_from_primary_r2": True,
        "paper_primary_fixed_policy_count": 3,
        "pass": True,
    }


def _parse_research_jsonl(result_text: str, batch: Mapping[str, Any]) -> str:
    """Apply the exact legacy Claude JSONL normalization and packet lock."""

    extracted, issues = legacy._extract_jsonl(result_text)
    if issues:
        raise DispatchError("research JSONL extraction failed: " + "; ".join(issues))
    try:
        rows = [json.loads(line) for line in extracted.splitlines() if line.strip()]
    except json.JSONDecodeError as exc:
        raise DispatchError(f"research JSONL is invalid: {exc}") from exc
    # Preserve the old runner's type-sensitive packet-id comparison exactly.
    observed = [row.get("packet_id") for row in rows if isinstance(row, Mapping)]
    expected = list(batch.get("packet_ids") or [])
    if (
        len(rows) != int(batch["n_packets_sampled"])
        or len(observed) != len(rows)
        or len(observed) != len(set(observed))
        or set(observed) != set(expected)
    ):
        raise DispatchError("research JSONL packet set differs from exact batch lock")
    return extracted


def _batch_key(batch: Mapping[str, Any]) -> str:
    return f"{batch['source']}::{batch['policy']}"


def _cell_lock(
    cell: Cell,
    handoff: Mapping[str, Any],
    cli_provenance: Mapping[str, Any],
    prompt_contract: Mapping[str, Any],
) -> dict[str, Any]:
    body = {
        "schema_version": f"{SCHEMA_VERSION}.run_lock",
        "cell_id": cell.cell_id,
        "family": cell.family,
        "condition": cell.condition,
        "replicate_id": cell.replicate_id,
        "generation_execution_id": cell.execution_id,
        "model_id": runtime.MODEL_ID,
        "effort": runtime.EFFORT,
        "cli_provenance": dict(cli_provenance),
        "runtime_contract_sha256": runtime.canonical_sha256(
            runtime.runtime_contract()
        ),
        "sample_root": str(cell.sample_root),
        "handoff_kind": str(handoff["kind"]),
        "handoff_fingerprint": str(handoff["handoff_fingerprint"]),
        "expected_sources": list(cell.expected_sources),
        "expected_policies": list(cell.expected_policies),
        "expected_batches": cell.expected_batches,
        "expected_rows": cell.expected_rows,
        "prompt_contract_sha256": prompt_contract["sha256"],
        "batch_prompt_sha256": [
            {
                "batch_key": f"{row['source']}::{row['policy']}",
                "prompt_sha256": row["prompt_sha256"],
            }
            for row in prompt_contract["rows"]
        ],
        "prompt_builder": (
            "experiments.run_claude_scenario_first_llm_auditor_sample._build_prompt"
        ),
        "research_result_parser": (
            "experiments.run_claude_scenario_first_llm_auditor_sample._extract_jsonl"
        ),
        "research_result_format": "unchanged_jsonl_one_object_per_packet",
        "resume_contract": "validated_completed_prefix_only_no_active_or_failed_retry",
        "harness_timeout_seconds": None,
    }
    return {**body, "run_lock_sha256": runtime.canonical_sha256(body)}


def _new_checkpoint(run_lock: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": f"{SCHEMA_VERSION}.checkpoint",
        "run_lock_sha256": run_lock["run_lock_sha256"],
        "status": "running",
        "completed_batches": [],
        "model_calls_started": 0,
        "model_calls_completed": 0,
        "updated_at": _utc_now(),
    }


def _validate_completed_prefix(
    checkpoint: Mapping[str, Any],
    *,
    run_lock: Mapping[str, Any],
    batches: Sequence[Mapping[str, Any]],
    private_run_root: Path,
) -> list[dict[str, Any]]:
    if checkpoint.get("run_lock_sha256") != run_lock["run_lock_sha256"]:
        raise DispatchError("resume checkpoint run lock differs")
    if checkpoint.get("status") == "failed":
        raise DispatchError("failed invocation is terminal and cannot be retried")
    completed = checkpoint.get("completed_batches")
    if not isinstance(completed, list):
        raise DispatchError("resume checkpoint completed_batches is not an array")
    expected_prefix = [_batch_key(row) for row in batches[: len(completed)]]
    observed_prefix = [
        str(row.get("batch_key")) for row in completed if isinstance(row, Mapping)
    ]
    if observed_prefix != expected_prefix:
        raise DispatchError("resume checkpoint is not the exact completed prefix")
    for row, batch in zip(completed, batches, strict=False):
        jsonl_path = private_run_root / str(row.get("jsonl_path"))
        envelope_path = private_run_root / str(row.get("raw_envelope_path"))
        if (
            not jsonl_path.is_file()
            or jsonl_path.is_symlink()
            or _sha256_file(jsonl_path) != row.get("jsonl_sha256")
            or not envelope_path.is_file()
            or envelope_path.is_symlink()
            or _sha256_file(envelope_path) != row.get("raw_envelope_sha256")
        ):
            raise DispatchError(f"resume bytes differ for {row.get('batch_key')}")
        _parse_research_jsonl(jsonl_path.read_text(encoding="utf-8"), batch)
        observed_ids = row.get("observed_model_usage_ids")
        if not isinstance(observed_ids, list) or runtime.MODEL_ID not in observed_ids:
            raise DispatchError("resume row is not bound to exact Opus 5")
    if checkpoint.get("model_calls_completed") != len(completed):
        raise DispatchError("resume completed call count differs")
    if checkpoint.get("model_calls_started") != len(completed):
        raise DispatchError("resume contains an unaccounted invocation")
    return [dict(row) for row in completed]


def _reconcile_committed_active_marker(
    *, active_path: Path, checkpoint: Mapping[str, Any], completed: Sequence[Mapping[str, Any]]
) -> bool:
    """Remove only crash residue for a batch already durably committed."""

    if not active_path.is_file() or active_path.is_symlink() or not completed:
        return False
    active = _load_json(active_path)
    last = completed[-1]
    if (
        active.get("run_lock_sha256") != checkpoint.get("run_lock_sha256")
        or active.get("batch_index") != last.get("batch_index")
        or active.get("batch_key") != last.get("batch_key")
        or active.get("prompt_sha256") != last.get("prompt_sha256")
        or checkpoint.get("model_calls_started") != len(completed)
        or checkpoint.get("model_calls_completed") != len(completed)
    ):
        return False
    active_path.unlink()
    return True


def _runtime_drift(invocation: Mapping[str, Any]) -> list[str]:
    expected = {
        "requested_model_id": runtime.MODEL_ID,
        "requested_effort": runtime.EFFORT,
        "fallback_used": False,
        "tools_used": False,
        "mcp_used": False,
        "session_reused": False,
        "timeout_seconds": None,
        "external_model_called": True,
        "runtime_contract_sha256": runtime.canonical_sha256(
            runtime.runtime_contract()
        ),
    }
    drift = [key for key, value in expected.items() if invocation.get(key) != value]
    observed = invocation.get("observed_model_usage_ids")
    if not isinstance(observed, list) or runtime.MODEL_ID not in observed:
        drift.append("observed_model_usage_ids")
    elif any(
        model != runtime.MODEL_ID
        and not any(
            re.fullmatch(pattern, model)
            for pattern in runtime.AUXILIARY_MODEL_USAGE_ID_PATTERNS
        )
        for model in observed
    ):
        drift.append("auxiliary_model_usage_ids")
    return drift


def run_cell(
    cell: Cell,
    *,
    public_root: Path = PUBLIC_ROOT,
    private_root: Path = PRIVATE_ROOT,
    cli_provenance: Mapping[str, Any],
    resume: bool,
    invoke_fn: InvokeFn = runtime.invoke,
) -> dict[str, Any]:
    """Execute one cell; tests inject an offline invocation function."""

    handoff = _load_handoff(cell)
    batches = _selected_batches(cell, handoff)
    manifest_summary = _manifest_summary(handoff, batches)
    prompt_contract = _validated_prompt_contract(cell)
    public_run_root = public_root / cell.public_relative_root
    private_run_root = private_root / cell.private_relative_root
    run_lock_path = public_run_root / RUN_LOCK_NAME
    checkpoint_path = public_run_root / CHECKPOINT_NAME
    report_path = public_run_root / RUN_REPORT_NAME
    active_path = private_run_root / ACTIVE_NAME
    lock = _cell_lock(cell, handoff, cli_provenance, prompt_contract)

    if report_path.exists():
        if not resume:
            raise DispatchError(f"{cell.cell_id} is already terminal and append-only")
        report = _load_json(report_path)
        if (
            report.get("status") != "complete"
            or report.get("cell_id") != cell.cell_id
            or report.get("run_lock_sha256") != lock["run_lock_sha256"]
            or runtime.MODEL_ID not in (report.get("observed_model_usage_ids") or [])
            or report.get("completed_batches") != cell.expected_batches
            or report.get("completed_rows") != cell.expected_rows
        ):
            raise DispatchError(f"{cell.cell_id} terminal report fails validation")
        return report

    if resume:
        if not run_lock_path.is_file() or not checkpoint_path.is_file():
            raise DispatchError(f"{cell.cell_id} resume has no complete state")
        if _load_json(run_lock_path) != lock:
            raise DispatchError(f"{cell.cell_id} run lock differs on resume")
        checkpoint = _load_json(checkpoint_path)
        completed = _validate_completed_prefix(
            checkpoint,
            run_lock=lock,
            batches=batches,
            private_run_root=private_run_root,
        )
        if active_path.exists() and not _reconcile_committed_active_marker(
            active_path=active_path, checkpoint=checkpoint, completed=completed
        ):
            raise DispatchError(
                f"{cell.cell_id} has an unresolved active invocation; do not retry"
            )
    else:
        if active_path.exists():
            raise DispatchError(
                f"{cell.cell_id} has an unresolved active invocation; do not retry"
            )
        if public_run_root.exists() or private_run_root.exists():
            raise DispatchError(f"{cell.cell_id} fresh append-only roots already exist")
        public_run_root.mkdir(parents=True)
        private_run_root.mkdir(parents=True, mode=0o700)
        private_run_root.chmod(0o700)
        _atomic_write_json(run_lock_path, lock)
        checkpoint = _new_checkpoint(lock)
        _atomic_write_json(checkpoint_path, checkpoint)
        completed = []

    for index, batch in enumerate(batches[len(completed) :], start=len(completed)):
        batch_key = _batch_key(batch)
        output_stem = (
            f"{index:03d}__{_safe_name(str(batch['source']))}__"
            f"{_safe_name(str(batch['policy']))}"
        )
        prompt = _batch_prompt(handoff, batch, manifest_summary)
        prompt_sha256 = _sha256_bytes(prompt.encode("utf-8"))
        locked_prompt = prompt_contract["rows"][index]["prompt_sha256"]
        if prompt_sha256 != locked_prompt:
            raise DispatchError(f"{cell.cell_id}/{batch_key} prompt changed after lock")
        active = {
            "schema_version": f"{SCHEMA_VERSION}.active_invocation",
            "run_lock_sha256": lock["run_lock_sha256"],
            "batch_index": index,
            "batch_key": batch_key,
            "prompt_sha256": prompt_sha256,
            "started_at": _utc_now(),
            "retry_permitted": False,
        }
        _atomic_write_private(
            active_path,
            (runtime.canonical_json(active) + "\n").encode("utf-8"),
        )
        checkpoint = {
            **checkpoint,
            "model_calls_started": int(checkpoint["model_calls_started"]) + 1,
            "updated_at": _utc_now(),
        }
        _atomic_write_json(checkpoint_path, checkpoint)
        raw_relative = Path(RAW_DIR_NAME) / f"{output_stem}.envelope.json"
        raw_path = private_run_root / raw_relative
        try:
            invocation = dict(
                invoke_fn(
                    prompt,
                    {
                        "cell_id": cell.cell_id,
                        "batch_index": index,
                        "batch_key": batch_key,
                        "generation_execution_id": cell.execution_id,
                    },
                )
            )
            raw_payload = str(invocation.get("stdout", "")).encode("utf-8")
            _atomic_write_private(raw_path, raw_payload)
            drift = _runtime_drift(invocation)
            if drift:
                raise DispatchError(
                    f"{cell.cell_id}/{batch_key} runtime drift: {drift!r}"
                )
            result_text = invocation.get("result_text")
            if not isinstance(result_text, str):
                raise DispatchError("validated invocation has no result_text")
            extracted = _parse_research_jsonl(result_text, batch)
        except BaseException as exc:
            if not raw_path.exists():
                stdout = getattr(exc, "stdout", b"")
                raw_payload = (
                    stdout if isinstance(stdout, bytes) else str(stdout).encode("utf-8")
                )
                _atomic_write_private(raw_path, raw_payload)
            failure = {
                "schema_version": f"{SCHEMA_VERSION}.terminal_failure",
                "cell_id": cell.cell_id,
                "batch_index": index,
                "batch_key": batch_key,
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "returncode": getattr(exc, "returncode", None),
                "raw_envelope_path": str(raw_relative),
                "raw_envelope_sha256": _sha256_file(raw_path),
                "retry_permitted": False,
            }
            _atomic_write_private(
                private_run_root / f"{output_stem}.failure.json",
                (runtime.canonical_json(failure) + "\n").encode("utf-8"),
            )
            checkpoint = {
                **checkpoint,
                "status": "failed",
                "failed_batch_index": index,
                "failed_batch_key": batch_key,
                "updated_at": _utc_now(),
            }
            _atomic_write_json(checkpoint_path, checkpoint)
            raise

        jsonl_payload = extracted.encode("utf-8")
        jsonl_relative = Path(RAW_DIR_NAME) / f"{output_stem}.jsonl"
        _atomic_write_private(private_run_root / jsonl_relative, jsonl_payload)
        completed.append(
            {
                "batch_index": index,
                "batch_key": batch_key,
                "source": str(batch["source"]),
                "policy": str(batch["policy"]),
                "expected_rows": int(batch["n_packets_sampled"]),
                "jsonl_rows": len(extracted.splitlines()),
                "prompt_sha256": prompt_sha256,
                "raw_envelope_path": str(raw_relative),
                "raw_envelope_sha256": _sha256_file(raw_path),
                "jsonl_path": str(jsonl_relative),
                "jsonl_sha256": _sha256_bytes(jsonl_payload),
                "observed_model_usage_ids": list(
                    invocation["observed_model_usage_ids"]
                ),
                "model_usage": dict(invocation.get("model_usage") or {}),
            }
        )
        checkpoint = {
            **checkpoint,
            "completed_batches": completed,
            "model_calls_completed": int(checkpoint["model_calls_completed"]) + 1,
            "updated_at": _utc_now(),
        }
        _atomic_write_json(checkpoint_path, checkpoint)
        active_path.unlink()

    merged = b"".join(
        (private_run_root / str(row["jsonl_path"])).read_bytes()
        for row in completed
    )
    merged_path = private_run_root / MERGED_NAME
    _atomic_write_private(merged_path, merged)
    checkpoint = {**checkpoint, "status": "complete", "updated_at": _utc_now()}
    _atomic_write_json(checkpoint_path, checkpoint)
    report_body = {
        "schema_version": f"{SCHEMA_VERSION}.run_report",
        "status": "complete",
        "cell_id": cell.cell_id,
        "family": cell.family,
        "condition": cell.condition,
        "replicate_id": cell.replicate_id,
        "generation_execution_id": cell.execution_id,
        "model_id": runtime.MODEL_ID,
        "effort": runtime.EFFORT,
        "cli_provenance": dict(cli_provenance),
        "runtime_contract_sha256": runtime.canonical_sha256(
            runtime.runtime_contract()
        ),
        "run_lock_sha256": lock["run_lock_sha256"],
        "handoff_fingerprint": cell.handoff_fingerprint,
        "prompt_contract_sha256": prompt_contract["sha256"],
        "completed_batches": len(completed),
        "expected_batches": cell.expected_batches,
        "completed_rows": sum(int(row["jsonl_rows"]) for row in completed),
        "expected_rows": cell.expected_rows,
        "model_calls_started": checkpoint["model_calls_started"],
        "model_calls_completed": checkpoint["model_calls_completed"],
        "observed_model_usage_ids": sorted(
            {model for row in completed for model in row["observed_model_usage_ids"]}
        ),
        "required_primary_model_observed": all(
            runtime.MODEL_ID in row["observed_model_usage_ids"] for row in completed
        ),
        "merged_output": str(merged_path.relative_to(private_root)),
        "merged_output_sha256": _sha256_bytes(merged),
        "batches": completed,
        "research_prompt_semantics": "exact_legacy_claude_contract_unchanged",
        "research_result_semantics": "exact_legacy_JSONL_extractor_unchanged",
        "historical_r1_pooled_with_primary_r2": False,
        "mixed_generation_aggregate_created": False,
        "scoring_performed": False,
    }
    report = {
        **report_body,
        "run_report_sha256": runtime.canonical_sha256(report_body),
    }
    _atomic_write_json(report_path, report)
    return report


def _sanitized_cli_provenance(observed: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "executable_name": "claude",
        "executable_sha256": observed.get("executable_sha256"),
        "cli_version": observed.get("cli_version"),
        "provider_request_made_by_version_probe": observed.get(
            "provider_request_made"
        ),
        "credential_values_read_by_provenance_probe": observed.get(
            "credential_values_read"
        ),
    }


def validate_preflight_receipt(path: Path) -> dict[str, Any]:
    """Bind formal calls to the exact prior preflight and current CLI bytes."""

    if path.is_symlink() or not path.is_file():
        raise DispatchError("synthetic preflight receipt is absent or unsafe")
    checked = preflight.verify_receipt(path)
    if checked.get("pass") is not True:
        raise DispatchError("synthetic preflight receipt verification failed")
    receipt = _load_json(path)
    if set(receipt) != PREFLIGHT_RECEIPT_KEYS:
        raise DispatchError("synthetic preflight receipt fields differ")
    required = {
        "schema_version": PREFLIGHT_RECEIPT_SCHEMA_VERSION,
        "execution_schema_version": preflight.SCHEMA_VERSION,
        "preflight_id": preflight.PREFLIGHT_ID,
        "kind": "synthetic_non_study_transport_preflight",
        "pass": True,
        "requested_model_id": runtime.MODEL_ID,
        "requested_effort": runtime.EFFORT,
        "runtime_contract_sha256": runtime.canonical_sha256(
            runtime.runtime_contract()
        ),
        "contains_study_input": False,
        "contains_private_scorer_context": False,
        "contains_credential_value": False,
        "raw_envelope_publicly_serialized": False,
    }
    if any(receipt.get(key) != value for key, value in required.items()):
        raise DispatchError("synthetic preflight receipt contract differs")
    body = {key: value for key, value in receipt.items() if key != "receipt_fingerprint"}
    if receipt.get("receipt_fingerprint") != runtime.canonical_sha256(body):
        raise DispatchError("synthetic preflight receipt fingerprint differs")
    current = _sanitized_cli_provenance(runtime.resolve_cli_provenance())
    if receipt.get("cli_provenance") != current:
        raise DispatchError("current Claude CLI provenance differs from preflight")
    raw_relative = receipt.get("raw_envelope_private_relative_path")
    if not isinstance(raw_relative, str) or Path(raw_relative).is_absolute():
        raise DispatchError("synthetic preflight private raw path is invalid")
    raw_path = preflight.PRIVATE_ROOT / raw_relative
    if (
        not raw_path.is_file()
        or raw_path.is_symlink()
        or _sha256_file(raw_path) != receipt.get("raw_envelope_sha256")
    ):
        raise DispatchError("synthetic preflight private raw envelope differs")
    return {
        "receipt": receipt,
        "receipt_sha256": _sha256_file(path),
        "cli_provenance": current,
        "pass": True,
    }


def _status_document() -> dict[str, Any]:
    return {
        "schema_version": f"{SCHEMA_VERSION}.status",
        "generation_namespace": GENERATION_NAMESPACE,
        "model_id": runtime.MODEL_ID,
        "effort": runtime.EFFORT,
        "overall": "running",
        "started_at": _utc_now(),
        "updated_at": _utc_now(),
        "cells": [
            {
                "cell_id": cell.cell_id,
                "replicate_id": cell.replicate_id,
                "generation_execution_id": cell.execution_id,
                "status": "pending",
            }
            for cell in schedule()
        ],
    }


def _validate_completed_status(cell: Cell, row: Mapping[str, Any]) -> None:
    path = PUBLIC_ROOT / cell.public_relative_root / RUN_REPORT_NAME
    if not path.is_file():
        raise DispatchError(f"{cell.cell_id} complete status lacks a report")
    report = _load_json(path)
    if (
        report.get("status") != "complete"
        or report.get("cell_id") != cell.cell_id
        or runtime.MODEL_ID not in (report.get("observed_model_usage_ids") or [])
        or row.get("run_report_sha256") != report.get("run_report_sha256")
    ):
        raise DispatchError(f"{cell.cell_id} completed status fails validation")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="make formal calls; omitted means read-only 82-prompt validation",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume only validated completed prefixes; never retry active/failed calls",
    )
    parser.add_argument(
        "--preflight-receipt",
        type=Path,
        help="required successful synthetic preflight receipt for --execute",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=1,
        help="bounded independent-cell concurrency (1-8; not a scientific lock)",
    )
    args = parser.parse_args(argv)
    if args.resume and not args.execute:
        parser.error("--resume requires --execute")
    if not 1 <= args.max_concurrency <= len(schedule()):
        parser.error("--max-concurrency must be between 1 and 8")

    validation = validate_schedule()
    if not args.execute:
        print(
            json.dumps(
                {"schedule": schedule_document(), "validation": validation},
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.preflight_receipt is None:
        parser.error("--execute requires --preflight-receipt")
    gate = validate_preflight_receipt(args.preflight_receipt)
    cli_provenance = gate["cli_provenance"]

    control_root = PUBLIC_ROOT / CONTROL_CHILD
    private_control_root = PRIVATE_ROOT / CONTROL_CHILD
    manifest_path = control_root / MANIFEST_NAME
    status_path = control_root / STATUS_NAME
    manifest = schedule_document()
    manifest["preflight_receipt_sha256"] = gate["receipt_sha256"]
    manifest["cli_provenance"] = cli_provenance
    manifest["schedule_validation"] = validation

    if not args.resume:
        owned = [
            control_root,
            private_control_root,
            *[PUBLIC_ROOT / cell.public_relative_root for cell in schedule()],
            *[PRIVATE_ROOT / cell.private_relative_root for cell in schedule()],
        ]
        existing = [str(path.relative_to(ROOT)) for path in owned if path.exists()]
        if existing:
            raise DispatchError(
                "fresh append-only owned roots already exist: " + ", ".join(existing)
            )
        private_control_root.mkdir(parents=True, mode=0o700)
        private_control_root.chmod(0o700)
        _atomic_write_json(manifest_path, manifest)
        status = _status_document()
        _atomic_write_json(status_path, status)
    else:
        if not manifest_path.is_file() or not status_path.is_file():
            raise DispatchError("resume requires existing dispatch manifest and status")
        if _load_json(manifest_path) != manifest:
            raise DispatchError("resume dispatch manifest differs")
        status = _load_json(status_path)

    pending: list[tuple[int, Cell, bool]] = []
    for index, cell in enumerate(schedule()):
        row = status["cells"][index]
        if row.get("cell_id") != cell.cell_id:
            raise DispatchError("status cell ordering differs")
        if row.get("status") == "complete":
            _validate_completed_status(cell, row)
            continue
        if row.get("status") == "failed":
            raise DispatchError(f"{cell.cell_id} failed previously and cannot be retried")
        public_cell_root = PUBLIC_ROOT / cell.public_relative_root
        private_cell_root = PRIVATE_ROOT / cell.private_relative_root
        if public_cell_root.exists() != private_cell_root.exists():
            raise DispatchError(f"{cell.cell_id} public/private run-root mismatch")
        cell_resume = public_cell_root.exists()
        if cell_resume and not args.resume:
            raise DispatchError(f"{cell.cell_id} already started; use --resume")
        pending.append((index, cell, cell_resume))
    status["updated_at"] = _utc_now()
    status["max_concurrency_for_this_process"] = args.max_concurrency
    _atomic_write_json(status_path, status)

    failures: list[tuple[int, Cell, BaseException]] = []
    status_lock = threading.Lock()

    def execute_cell(index: int, cell: Cell, cell_resume: bool) -> dict[str, Any]:
        # Mark running only when the worker actually starts.  On process loss,
        # per-cell roots determine whether resume is fresh or prefix-based; a
        # queued cell is therefore never mistaken for a started invocation.
        with status_lock:
            status["cells"][index]["status"] = "running"
            status["cells"][index]["updated_at"] = _utc_now()
            status["updated_at"] = _utc_now()
            _atomic_write_json(status_path, status)
        return run_cell(
            cell,
            public_root=PUBLIC_ROOT,
            private_root=PRIVATE_ROOT,
            cli_provenance=cli_provenance,
            resume=cell_resume,
        )

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.max_concurrency,
        thread_name_prefix="opus5-primary-core",
    ) as executor:
        futures = {
            executor.submit(execute_cell, index, cell, cell_resume): (index, cell)
            for index, cell, cell_resume in pending
        }
        for future in concurrent.futures.as_completed(futures):
            index, cell = futures[future]
            with status_lock:
                try:
                    report = future.result()
                except BaseException as exc:
                    failures.append((index, cell, exc))
                    status["cells"][index]["status"] = "failed"
                    status["cells"][index]["failure_type"] = type(exc).__name__
                else:
                    status["cells"][index]["status"] = "complete"
                    status["cells"][index]["run_report_sha256"] = report[
                        "run_report_sha256"
                    ]
                status["cells"][index]["updated_at"] = _utc_now()
                status["updated_at"] = _utc_now()
                _atomic_write_json(status_path, status)

    if failures:
        status["overall"] = "failed"
        status["updated_at"] = _utc_now()
        _atomic_write_json(status_path, status)
        names = ", ".join(cell.cell_id for _index, cell, _exc in failures)
        raise DispatchError(f"formal cells failed terminally without retry: {names}")
    status["overall"] = "complete"
    status["updated_at"] = _utc_now()
    _atomic_write_json(status_path, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
