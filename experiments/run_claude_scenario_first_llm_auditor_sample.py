#!/usr/bin/env python3
"""Run Claude Code as a bounded real LLM auditor over the public sample bundle.

The script feeds Claude only files from:
    artifacts/scenario_first/llm_auditor_sample/ai_auditor_public/

It disables Claude Code tools for the auditor call and uses one fresh
non-persistent print session per public batch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import run_scenario_first_llm_auditor_sample as sample_runner

PUBLIC = ROOT / "artifacts/scenario_first/llm_auditor_sample/ai_auditor_public"
OUT = ROOT / "artifacts/scenario_first/llm_auditor_sample/claude_auditor_outputs"
RAW = OUT / "raw"
MERGED = OUT / "auditor_outputs.jsonl"
RUN_REPORT = OUT / "run_report.json"
DEFAULT_MODEL_ID = "claude-opus-4-8"
DEFAULT_EFFORT = "max"
DEFAULT_REPLICATE_ID = "1"
SAFE_ENV_KEYS = (
    "HOME",
    "PATH",
    "CLAUDE_CONFIG_DIR",
    "TMPDIR",
    "TMP",
    "TEMP",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "USER",
    "LOGNAME",
    "SHELL",
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _json_dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _subprocess_environment() -> dict[str, str]:
    return {key: os.environ[key] for key in SAFE_ENV_KEYS if key in os.environ}


def _claude_cli_version() -> str:
    proc = subprocess.run(
        ["claude", "--version"],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
        env=_subprocess_environment(),
    )
    version = (proc.stdout or proc.stderr).strip()
    if proc.returncode != 0 or not version:
        raise RuntimeError("could not determine Claude Code CLI version")
    return version


def _repo_path(path: Path | str) -> Path:
    result = Path(path)
    return result if result.is_absolute() else ROOT / result


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text)
    temporary.replace(path)


def _claude_command(*, model_id: str, effort: str) -> list[str]:
    """Build the exact-model command; no fallback model is configured."""
    return [
        "claude",
        "-p",
        "--model",
        model_id,
        "--effort",
        effort,
        "--tools",
        "",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--no-chrome",
        "--disable-slash-commands",
    ]


def _extract_jsonl(text: str) -> tuple[str, list[str]]:
    issues: list[str] = []
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]

    json_rows: list[str] = []
    for line in lines:
        if not line.startswith("{"):
            issues.append(f"skipped non-jsonl line: {line[:120]}")
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            issues.append(f"invalid JSONL line: {exc}: {line[:120]}")
            continue
        json_rows.append(json.dumps(parsed, ensure_ascii=False, sort_keys=True))
    return ("\n".join(json_rows) + ("\n" if json_rows else "")), issues


def _safe_output_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _validated_reusable_reports(
    prior: dict[str, Any],
    *,
    batches: list[dict[str, Any]],
    model_id: str,
    effort: str,
    replicate_id: str,
    handoff_fingerprint: str,
    cli_version: str,
    harness_sha256: str,
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[str]]:
    """Return completed prior batches that are byte-routing safe to reuse."""
    issues: list[str] = []
    expected_config = {
        "model_id": model_id,
        "effort": effort,
        "replicate_id": replicate_id,
        "handoff_fingerprint": handoff_fingerprint,
        "cli_version": cli_version,
        "harness_sha256": harness_sha256,
    }
    prior_config = prior.get("auditor_configuration") or {}
    for key, expected in expected_config.items():
        if prior_config.get(key) != expected:
            issues.append(
                f"prior run {key} mismatch: {prior_config.get(key)!r} != {expected!r}"
            )
    if issues:
        return {}, issues

    batch_by_key = {(str(row["source"]), str(row["policy"])): row for row in batches}
    reusable: dict[tuple[str, str], dict[str, Any]] = {}
    for report in prior.get("reports") or []:
        key = (str(report.get("source")), str(report.get("policy")))
        batch = batch_by_key.get(key)
        if batch is None or not report.get("ok") or report.get("dry_run"):
            continue
        report_config = report.get("auditor_configuration") or {}
        if any(report_config.get(name) != value for name, value in expected_config.items()):
            issues.append(f"prior completed batch has configuration mismatch: {key}")
            continue
        output_value = report.get("jsonl_output")
        if not isinstance(output_value, str):
            issues.append(f"prior completed batch has no JSONL output path: {key}")
            continue
        output_path = _repo_path(output_value)
        try:
            rows = [json.loads(line) for line in output_path.read_text().splitlines() if line.strip()]
        except (OSError, json.JSONDecodeError) as exc:
            issues.append(f"could not validate prior completed batch {key}: {type(exc).__name__}: {exc}")
            continue
        packet_ids = [row.get("packet_id") for row in rows if isinstance(row, dict)]
        expected_packet_ids = list(batch.get("packet_ids") or [])
        if (
            len(rows) != batch.get("n_packets_sampled")
            or len(packet_ids) != len(set(packet_ids))
            or set(packet_ids) != set(expected_packet_ids)
        ):
            issues.append(f"prior completed batch packet set mismatch: {key}")
            continue
        reused = dict(report)
        reused["reused_from_prior_run"] = True
        reusable[key] = reused
    return reusable, issues


def _persist_run_state(
    *,
    reports: list[dict[str, Any]],
    batches: list[dict[str, Any]],
    merged_path: Path,
    run_report_path: Path,
    auditor_configuration: dict[str, Any],
    public_root: Path,
    manifest_path: Path,
    handoff_validation: dict[str, Any],
    resume_metadata: dict[str, Any],
    n_new_model_calls: int,
    dry_run: bool,
    handoff_kind: str = "scenario_first_sample",
) -> dict[str, Any]:
    """Atomically checkpoint every completed batch for exact future resume."""
    if not dry_run:
        merged_parts = []
        for report in reports:
            output_value = report.get("jsonl_output")
            if not isinstance(output_value, str):
                continue
            path = _repo_path(output_value)
            if path.exists():
                merged_parts.append(path.read_text())
        _atomic_write_text(merged_path, "".join(merged_parts))

    run_report = {
        "model": auditor_configuration["model_id"],
        "model_id": auditor_configuration["model_id"],
        "exact_model_id_requested": auditor_configuration["model_id"],
        "cli_version": auditor_configuration["cli_version"],
        "harness_sha256": auditor_configuration["harness_sha256"],
        "effort": auditor_configuration["effort"],
        "replicate_id": auditor_configuration["replicate_id"],
        "auditor_configuration": auditor_configuration,
        "public_bundle": _display_path(public_root),
        "public_handoff_kind": handoff_kind,
        "sample_manifest": _display_path(manifest_path),
        "handoff_fingerprint": auditor_configuration["handoff_fingerprint"],
        "public_bundle_validation": handoff_validation,
        "n_batches_requested": len(batches),
        "n_batches_completed": len(reports),
        "n_rows_expected": sum(batch["n_packets_sampled"] for batch in batches),
        "n_rows_extracted": sum(report.get("jsonl_rows", 0) for report in reports),
        "merged_output": _display_path(merged_path),
        "reports": reports,
        "external_model_called": n_new_model_calls > 0,
        "resume": resume_metadata,
        "checkpointing": {
            "mode": "atomic_after_each_completed_batch",
            "completed_batches_durable": len(reports),
        },
        "tools_disabled_for_auditor": True,
        "fresh_non_persistent_session_per_batch": True,
        "model_fallback_allowed": False,
        "credential_handling": {
            "mode": "existing_claude_cli_login_state",
            "credential_values_read_by_harness": False,
            "dotenv_files_accessed_by_harness": False,
            "subprocess_environment_allowlist": list(SAFE_ENV_KEYS),
        },
    }
    _atomic_write_text(run_report_path, _json_dump(run_report) + "\n")
    return run_report


def _build_prompt(readme: str, manifest_summary: dict[str, Any], batch_prompt: str, batch_json: str) -> str:
    return (
        "You are the real LLM auditor for a bounded AuditTraceBench sample.\n"
        "You are receiving only public bundle content copied from ai_auditor_public.\n"
        "Do not rely on hidden/private context, source traces, scorer contexts, summaries, credentials, cookies, "
        "API keys, .env files, repo files, browser state, or prior sessions.\n"
        "Return raw JSONL only: no markdown fences, no prose, no blank commentary.\n"
        "Use one JSON object per packet and include every packet in the batch exactly once.\n"
        "Use verdict `unknown` when the public view does not contain enough evidence.\n\n"
        "=== ai_auditor_public/README.md ===\n"
        f"{readme}\n\n"
        "=== manifest summary ===\n"
        f"{_json_dump(manifest_summary)}\n\n"
        "=== batch prompt ===\n"
        f"{batch_prompt}\n\n"
        "=== batch JSON ===\n"
        f"{batch_json}\n"
    )


def _load_public_handoff(sample_root: Path) -> dict[str, Any]:
    standard_public = sample_root / "ai_auditor_public"
    standard_manifest = standard_public / "manifest.json"
    if standard_manifest.is_file():
        manifest = _load_json(standard_manifest)
        validation = sample_runner.validate_public_bundle(output_root=sample_root)
        if not validation["pass"]:
            raise SystemExit(f"public handoff validation failed: {validation['issues']}")
        return {
            "kind": "scenario_first_sample",
            "public_root": standard_public,
            "manifest_path": standard_manifest,
            "manifest": manifest,
            "validation": validation,
            "handoff_fingerprint": validation["handoff_fingerprint"],
            "readme": (standard_public / "README.md").read_text(),
            "batches": list(manifest["batches"]),
        }

    aep_manifest_path = sample_root / "manifest.json"
    if not aep_manifest_path.is_file():
        raise FileNotFoundError(
            f"missing public manifest: expected {standard_manifest} or {aep_manifest_path}"
        )
    from experiments import run_scenario_first_aep_bridge as aep_runner

    validation = aep_runner.validate_real_auditor_handoff(sample_root)
    if not validation["pass"]:
        raise SystemExit(f"AEP public handoff validation failed: {validation['issues']}")
    manifest = _load_json(aep_manifest_path)
    disclosure_policy = str(manifest["disclosure_policy"])
    batches: list[dict[str, Any]] = []
    for row in manifest.get("batches") or []:
        batch_path = sample_root / str(row["path"])
        document = _load_json(batch_path)
        packets = document.get("packets") or []
        packet_ids = [str(packet["packet_id"]) for packet in packets]
        if len(packet_ids) != len(set(packet_ids)) or len(packet_ids) != int(row["packet_count"]):
            raise ValueError(f"invalid AEP batch packet set: {row['path']}")
        batches.append(
            {
                "source": str(row["source"]),
                "policy": disclosure_policy,
                "path": str(row["path"]),
                "prompt_text": str(document.get("instructions") or "Audit every packet in this batch."),
                "suggested_output_name": (
                    f"{_safe_output_name(str(row['source']))}__"
                    f"{_safe_output_name(disclosure_policy)}.jsonl"
                ),
                "n_packets_sampled": len(packet_ids),
                "packet_ids": packet_ids,
            }
        )
    readme = (
        "This is a validated public-only query-aware AuditTraceBench handoff. "
        "Use only each embedded packet. Sibling fixed views, selection plans, routing metadata, "
        "private witnesses, source traces, and scorer contexts are not part of the handoff. "
        "Answer unknown whenever visible evidence is insufficient."
    )
    return {
        "kind": "scenario_first_query_aware_aep",
        "public_root": sample_root,
        "manifest_path": aep_manifest_path,
        "manifest": manifest,
        "validation": validation,
        "handoff_fingerprint": validation["handoff_fingerprint"],
        "readme": readme,
        "batches": batches,
    }


def run_batch(
    *,
    batch: dict[str, Any],
    readme: str,
    manifest_summary: dict[str, Any],
    model: str,
    effort: str,
    timeout_seconds: int | None,
    dry_run: bool,
    replicate_id: str = DEFAULT_REPLICATE_ID,
    handoff_fingerprint: str | None = None,
    cli_version: str = "unknown",
    harness_sha256: str = "unknown",
    public_root: Path = PUBLIC,
    raw_dir: Path = RAW,
) -> dict[str, Any]:
    rel_batch = batch["path"]
    batch_json = (public_root / rel_batch).read_text()
    batch_prompt_value = batch.get("prompt_text")
    if isinstance(batch_prompt_value, str):
        batch_prompt = batch_prompt_value
    else:
        rel_prompt = batch["prompt_path"]
        batch_prompt = (public_root / rel_prompt).read_text()
    output_stem = Path(_safe_output_name(batch["suggested_output_name"])).with_suffix("").name
    raw_path = raw_dir / f"{output_stem}.raw.txt"
    jsonl_path = raw_dir / batch["suggested_output_name"]
    prompt = _build_prompt(readme, manifest_summary, batch_prompt, batch_json)
    provenance = {
        "model_id": model,
        "effort": effort,
        "replicate_id": replicate_id,
        "handoff_fingerprint": handoff_fingerprint,
        "cli_version": cli_version,
        "harness_sha256": harness_sha256,
        "fallback_model": None,
        "fallback_allowed": False,
    }

    if dry_run:
        return {
            "source": batch["source"],
            "policy": batch["policy"],
            "batch": rel_batch,
            "prompt_chars": len(prompt),
            "raw_output": _display_path(raw_path),
            "jsonl_output": _display_path(jsonl_path),
            "expected_rows": batch["n_packets_sampled"],
            "auditor_configuration": provenance,
            "dry_run": True,
        }

    started = time.time()
    with tempfile.TemporaryDirectory(prefix="minaudit-claude-auditor-") as tmp:
        proc = subprocess.run(
            _claude_command(model_id=model, effort=effort),
            input=prompt,
            text=True,
            cwd=tmp,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
            env=_subprocess_environment(),
        )
    elapsed = round(time.time() - started, 3)
    raw_path.write_text(proc.stdout)
    stderr_path = raw_dir / f"{output_stem}.stderr.txt"
    if proc.stderr:
        stderr_path.write_text(proc.stderr)

    extracted, extraction_issues = _extract_jsonl(proc.stdout)
    extracted_rows = [
        json.loads(line) for line in extracted.splitlines() if line.strip()
    ]
    observed_packet_ids = [
        row.get("packet_id") for row in extracted_rows if isinstance(row, dict)
    ]
    expected_packet_ids = list(batch.get("packet_ids") or [])
    if (
        len(observed_packet_ids) != len(set(observed_packet_ids))
        or set(observed_packet_ids) != set(expected_packet_ids)
    ):
        extraction_issues.append("auditor output packet set differs from the exact batch lock")
    jsonl_path.write_text(extracted)
    n_rows = sum(1 for line in extracted.splitlines() if line.strip())
    return {
        "source": batch["source"],
        "policy": batch["policy"],
        "batch": rel_batch,
        "returncode": proc.returncode,
        "elapsed_seconds": elapsed,
        "raw_output": _display_path(raw_path),
        "jsonl_output": _display_path(jsonl_path),
        "stderr_output": _display_path(stderr_path) if proc.stderr else None,
        "jsonl_rows": n_rows,
        "expected_rows": batch["n_packets_sampled"],
        "extraction_issues": extraction_issues,
        "auditor_configuration": provenance,
        "ok": proc.returncode == 0 and n_rows == batch["n_packets_sampled"] and not extraction_issues,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", "--model-id", dest="model_id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--effort", default=DEFAULT_EFFORT)
    ap.add_argument("--replicate-id", "--replicate", default=DEFAULT_REPLICATE_ID)
    ap.add_argument("--source", action="append", help="limit to source key; repeatable")
    ap.add_argument("--policy", action="append", help="limit to disclosure policy; repeatable")
    ap.add_argument(
        "--output-dir",
        "--output-root",
        dest="output_dir",
        default=str(OUT.relative_to(ROOT)),
        help="directory for raw Claude outputs and merged JSONL, relative to repo root unless absolute",
    )
    ap.add_argument(
        "--sample-root",
        type=Path,
        default=sample_runner.OUT,
        help="sample root containing ai_auditor_public/; relative paths resolve from repo root",
    )
    ap.add_argument("--timeout-seconds", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Reuse only prior ok batches in output-root after validating exact auditor "
            "configuration, handoff fingerprint, row count, and packet ids"
        ),
    )
    args = ap.parse_args(argv)

    if not str(args.model_id).strip():
        ap.error("--model-id must be non-empty")
    if not str(args.effort).strip():
        ap.error("--effort must be non-empty")
    if not str(args.replicate_id).strip():
        ap.error("--replicate-id must be non-empty")
    cli_version = "not_probed_dry_run" if args.dry_run else _claude_cli_version()
    harness_sha256 = _file_sha256(Path(__file__))

    sample_root = _repo_path(args.sample_root)
    output_root = _repo_path(args.output_dir)
    raw_dir = output_root / "raw"
    merged_path = output_root / "auditor_outputs.jsonl"
    run_report_path = output_root / "run_report.json"

    handoff = _load_public_handoff(sample_root)
    handoff_kind = str(handoff["kind"])
    public_root = Path(handoff["public_root"])
    manifest_path = Path(handoff["manifest_path"])
    manifest = handoff["manifest"]
    handoff_validation = handoff["validation"]
    handoff_fingerprint = str(handoff["handoff_fingerprint"])
    readme = str(handoff["readme"])
    batches = list(handoff["batches"])
    if args.source:
        allowed = set(args.source)
        batches = [batch for batch in batches if batch["source"] in allowed]
    if args.policy:
        allowed = set(args.policy)
        batches = [batch for batch in batches if batch["policy"] in allowed]
    if not batches:
        ap.error("source/policy filters selected no public batches")

    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_summary = {
        "schema_version": manifest.get("schema_version"),
        "handoff_fingerprint": handoff_fingerprint,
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

    reusable_reports: dict[tuple[str, str], dict[str, Any]] = {}
    resume_validation_issues: list[str] = []
    prior_run_report: str | None = None
    if args.resume:
        if args.dry_run:
            ap.error("--resume cannot be combined with --dry-run")
        if not run_report_path.is_file():
            ap.error(f"--resume requires an existing run report: {run_report_path}")
        prior = _load_json(run_report_path)
        prior_run_report = _display_path(run_report_path)
        reusable_reports, resume_validation_issues = _validated_reusable_reports(
            prior,
            batches=batches,
            model_id=args.model_id,
            effort=args.effort,
            replicate_id=args.replicate_id,
            handoff_fingerprint=handoff_fingerprint,
            cli_version=cli_version,
            harness_sha256=harness_sha256,
        )
        fatal_resume_issues = [
            issue for issue in resume_validation_issues if "prior run " in issue
        ]
        if fatal_resume_issues:
            raise SystemExit(
                "resume validation failed for run-level provenance: "
                + "; ".join(fatal_resume_issues)
            )

    reports = []
    n_new_model_calls = 0
    auditor_configuration = {
        "model_id": args.model_id,
        "effort": args.effort,
        "replicate_id": args.replicate_id,
        "handoff_fingerprint": handoff_fingerprint,
        "cli_version": cli_version,
        "harness_sha256": harness_sha256,
        "fallback_model": None,
        "fallback_allowed": False,
    }
    resume_metadata = {
        "requested": args.resume,
        "prior_run_report": prior_run_report,
        "validated_batches_reused": len(reusable_reports),
        "new_model_calls": 0,
        "validation_issues": resume_validation_issues,
    }
    for index, batch in enumerate(batches, start=1):
        print(f"[{index}/{len(batches)}] {batch['source']} {batch['policy']}", flush=True)
        key = (str(batch["source"]), str(batch["policy"]))
        report = reusable_reports.get(key)
        if report is not None:
            print("  reused validated prior output", flush=True)
        else:
            report = run_batch(
                batch=batch,
                readme=readme,
                manifest_summary=manifest_summary,
                model=args.model_id,
                effort=args.effort,
                timeout_seconds=args.timeout_seconds,
                dry_run=args.dry_run,
                replicate_id=args.replicate_id,
                handoff_fingerprint=handoff_fingerprint,
                cli_version=cli_version,
                harness_sha256=harness_sha256,
                public_root=public_root,
                raw_dir=raw_dir,
            )
            if not args.dry_run:
                n_new_model_calls += 1
        reports.append(report)
        if not args.dry_run:
            resume_metadata["new_model_calls"] = n_new_model_calls
            _persist_run_state(
                reports=reports,
                batches=batches,
                merged_path=merged_path,
                run_report_path=run_report_path,
                auditor_configuration=auditor_configuration,
                public_root=public_root,
                manifest_path=manifest_path,
                handoff_validation=handoff_validation,
                resume_metadata=resume_metadata,
                n_new_model_calls=n_new_model_calls,
                dry_run=False,
                handoff_kind=handoff_kind,
            )
        if not args.dry_run and key not in reusable_reports:
            print(
                f"  returncode={report['returncode']} rows={report['jsonl_rows']}/{report['expected_rows']} "
                f"ok={report['ok']} elapsed={report['elapsed_seconds']}s",
                flush=True,
            )
            if report["returncode"] != 0:
                break

    resume_metadata["new_model_calls"] = n_new_model_calls
    run_report = _persist_run_state(
        reports=reports,
        batches=batches,
        merged_path=merged_path,
        run_report_path=run_report_path,
        auditor_configuration=auditor_configuration,
        public_root=public_root,
        manifest_path=manifest_path,
        handoff_validation=handoff_validation,
        resume_metadata=resume_metadata,
        n_new_model_calls=n_new_model_calls,
        dry_run=args.dry_run,
        handoff_kind=handoff_kind,
    )
    print(_json_dump(run_report))
    failed = [report for report in reports if not report.get("ok", args.dry_run)]
    return 0 if args.dry_run or not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
