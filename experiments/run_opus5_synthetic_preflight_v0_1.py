#!/usr/bin/env python3
"""Run one append-only, non-study Claude Opus 5/max transport preflight.

The preflight sends no study packet, scorer context, or paper text.  It verifies
the exact fixed Claude Code command used by the formal runners, retains the raw
JSON envelope only in the ignored private namespace, and writes a sanitized
machine-readable receipt for execution gating.  No credential value is read,
printed, copied, or serialized.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import opus5_generation_harness_v0_1 as runtime  # noqa: E402


SCHEMA_VERSION = "minaudit.opus5_generation.synthetic_preflight_execution.v0.1"
PREFLIGHT_ID = "opus5-max-exact-transport-synthetic-v0_1-2026-08-13"
PUBLIC_ROOT = (
    ROOT
    / "artifacts/scenario_first/opus5_generation_replacement_v0_1"
    / "synthetic_preflight_v0_1"
)
PRIVATE_ROOT = (
    ROOT
    / ".minaudit_private_runs/opus5_generation_replacement_v0_1"
    / "synthetic_preflight_v0_1"
)
RECEIPT_PATH = PUBLIC_ROOT / "preflight_receipt.json"
RAW_PATH = PRIVATE_ROOT / "raw_envelope.json"
PROMPT = (
    "Synthetic transport preflight only. This contains no study input. "
    "Return exactly this ASCII token and nothing else: "
    "OPUS5_FINAL_TRANSPORT_PREFLIGHT_OK"
)
EXPECTED_RESULT = "OPUS5_FINAL_TRANSPORT_PREFLIGHT_OK"


class PreflightError(RuntimeError):
    """The append-only preflight or its exact transport contract failed."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_new(path: Path, payload: bytes, *, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700 if mode == 0o600 else 0o755)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, mode)
    except FileExistsError as exc:
        raise PreflightError(f"append-only preflight target already exists: {path}") from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreflightError(f"invalid preflight JSON: {path}") from exc
    if not isinstance(value, dict):
        raise PreflightError("preflight receipt is not an object")
    return value


def _sanitized_cli_provenance() -> dict[str, Any]:
    observed = runtime.resolve_cli_provenance()
    required = ("executable_sha256", "cli_version", "provider_request_made", "credential_values_read")
    if any(key not in observed for key in required):
        raise PreflightError("Claude CLI provenance is incomplete")
    return {
        "executable_name": "claude",
        "executable_sha256": observed["executable_sha256"],
        "cli_version": observed["cli_version"],
        "provider_request_made_by_version_probe": observed["provider_request_made"],
        "credential_values_read_by_provenance_probe": observed["credential_values_read"],
    }


def build_receipt(
    invocation: Mapping[str, Any], *, cli_provenance: Mapping[str, Any]
) -> dict[str, Any]:
    prompt_sha256 = _sha256_bytes(PROMPT.encode("utf-8"))
    base = runtime.preflight_receipt(invocation, prompt_sha256=prompt_sha256)
    if str(invocation.get("result_text", "")).strip() != EXPECTED_RESULT:
        raise PreflightError("synthetic preflight response token differs")
    body = {
        key: value for key, value in base.items() if key != "receipt_fingerprint"
    }
    body.update(
        {
            "execution_schema_version": SCHEMA_VERSION,
            "preflight_id": PREFLIGHT_ID,
            "kind": "synthetic_non_study_transport_preflight",
            "contains_study_input": False,
            "contains_private_scorer_context": False,
            "contains_credential_value": False,
            "expected_result_sha256": _sha256_bytes(EXPECTED_RESULT.encode("utf-8")),
            "observed_result_sha256": _sha256_bytes(
                str(invocation["result_text"]).strip().encode("utf-8")
            ),
            "raw_envelope_publicly_serialized": False,
            "raw_envelope_private_relative_path": "raw_envelope.json",
            "cli_provenance": dict(cli_provenance),
        }
    )
    return {**body, "receipt_fingerprint": runtime.canonical_sha256(body)}


def verify_receipt(path: Path = RECEIPT_PATH) -> dict[str, Any]:
    issues: list[str] = []
    try:
        if path.is_symlink() or not path.is_file():
            raise PreflightError("preflight receipt is absent or unsafe")
        receipt = _load_json(path)
        body = {
            key: value
            for key, value in receipt.items()
            if key != "receipt_fingerprint"
        }
        if receipt.get("receipt_fingerprint") != runtime.canonical_sha256(body):
            issues.append("receipt fingerprint differs")
        expected = {
            "pass": True,
            "execution_schema_version": SCHEMA_VERSION,
            "preflight_id": PREFLIGHT_ID,
            "requested_model_id": runtime.MODEL_ID,
            "requested_effort": runtime.EFFORT,
            "runtime_contract_sha256": runtime.canonical_sha256(
                runtime.runtime_contract()
            ),
            "prompt_sha256": _sha256_bytes(PROMPT.encode("utf-8")),
            "contains_study_input": False,
            "contains_private_scorer_context": False,
            "contains_credential_value": False,
            "raw_envelope_publicly_serialized": False,
        }
        for key, value in expected.items():
            if receipt.get(key) != value:
                issues.append(f"{key} differs")
        observed = receipt.get("observed_model_usage_ids")
        auxiliary = receipt.get("auxiliary_model_usage_ids")
        if (
            not isinstance(observed, list)
            or runtime.MODEL_ID not in observed
            or not isinstance(auxiliary, list)
            or sorted(observed) != sorted([runtime.MODEL_ID, *auxiliary])
        ):
            issues.append("observed modelUsage identity differs")
        if any(
            not any(
                re.fullmatch(pattern, model)
                for pattern in runtime.AUXILIARY_MODEL_USAGE_ID_PATTERNS
            )
            for model in (auxiliary if isinstance(auxiliary, list) else [])
        ):
            issues.append("auxiliary modelUsage is not allowlisted")
        if set(receipt.get("model_usage") or {}) != set(observed or []):
            issues.append("modelUsage map differs")
    except Exception as exc:
        issues.append(f"{type(exc).__name__}: {exc}")
    display_path = (
        path.relative_to(ROOT).as_posix()
        if path.is_absolute() and path.is_relative_to(ROOT)
        else path.name
    )
    return {
        "schema_version": f"{SCHEMA_VERSION}.verification",
        "pass": not issues,
        "status": "complete" if not issues else "invalid",
        "issues": issues,
        "receipt_path": display_path,
        "receipt_sha256": _sha256_file(path) if path.is_file() else None,
        "external_model_calls_by_verification": 0,
    }


def execute() -> dict[str, Any]:
    if os.path.lexists(PUBLIC_ROOT) or os.path.lexists(PRIVATE_ROOT):
        raise PreflightError("append-only synthetic preflight namespace already exists")
    cli_provenance = _sanitized_cli_provenance()
    invocation = runtime.invoke(
        PROMPT,
        {
            "kind": "synthetic_non_study_transport_preflight",
            "preflight_id": PREFLIGHT_ID,
        },
    )
    raw = str(invocation.get("stdout", "")).encode("utf-8")
    _write_new(RAW_PATH, raw, mode=0o600)
    if stat.S_IMODE(RAW_PATH.stat().st_mode) != 0o600:
        raise PreflightError("private raw envelope mode differs")
    receipt = build_receipt(invocation, cli_provenance=cli_provenance)
    receipt["raw_envelope_sha256"] = _sha256_bytes(raw)
    body = {
        key: value for key, value in receipt.items() if key != "receipt_fingerprint"
    }
    receipt["receipt_fingerprint"] = runtime.canonical_sha256(body)
    payload = (json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    _write_new(RECEIPT_PATH, payload, mode=0o644)
    checked = verify_receipt(RECEIPT_PATH)
    if checked["pass"] is not True:
        raise PreflightError("written synthetic preflight receipt failed verification")
    return checked


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    report = execute() if args.execute else verify_receipt()
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report.get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
