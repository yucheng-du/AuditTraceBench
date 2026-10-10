#!/usr/bin/env python3
"""Run one exact model family over the frozen core-baseline public handoff.

The unchanged wave-2 Claude/Codex harnesses are used with the exact model,
effort, CLI, and R=2 design recorded in the preparation manifest.  Execution is
sequential within a family, resumable at the source-condition batch boundary,
and has no wall-clock timeout.  A completed, fully matching replicate is skipped
without invoking the harness again, avoiding the historical empty-resume report
rewrite.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import prepare_core_baseline_real_auditor as preparation


SCHEMA_VERSION = "scenario_first_core_baseline_real_auditor_dispatch_v0.1"
POLL_SECONDS = 15


class DispatchError(ValueError):
    """Raised when a dispatch input or durable checkpoint is invalid."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n"


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DispatchError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DispatchError(f"JSON is not an object: {path}")
    return value


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + path.name + ".tmp")
    temp.write_text(_json_text(value), encoding="utf-8")
    temp.replace(path)


def _repo_file(value: str) -> Path:
    path = Path(value)
    resolved = (path if path.is_absolute() else ROOT / path).resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise DispatchError(f"locked path escapes repository: {value}") from exc
    return resolved


def _validate_locks(manifest: Mapping[str, Any]) -> None:
    for group in ("artifact_locks", "code_locks"):
        rows = manifest.get(group)
        if not isinstance(rows, list) or not rows:
            raise DispatchError(f"input manifest has no {group}")
        for row in rows:
            if not isinstance(row, Mapping):
                raise DispatchError(f"{group} contains a non-object")
            path = _repo_file(str(row["path"]))
            if not path.is_file():
                raise DispatchError(f"locked file is missing: {path}")
            actual = _file_sha256(path)
            if actual != row.get("sha256"):
                raise DispatchError(
                    f"locked file changed: {row['path']} ({actual} != {row.get('sha256')})"
                )
    for row in manifest.get("scorer_contexts") or []:
        path = preparation.SCORER_CONTEXT_ROOT / str(row["path"])
        if not path.is_file() or _file_sha256(path) != row.get("sha256"):
            raise DispatchError(f"scorer-context lock changed: {row.get('path')}")


def _read_output_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DispatchError(f"cannot read merged output {path}: {exc}") from exc
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DispatchError(f"invalid merged JSONL {path}:{line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise DispatchError(f"merged JSONL row is not an object: {path}:{line_no}")
        rows.append(row)
    return rows


def _merged_output_path(report: Mapping[str, Any], output_root: Path) -> Path:
    value = report.get("merged_output")
    if isinstance(value, str) and value:
        path = _repo_file(value)
    else:
        path = output_root / "auditor_outputs.jsonl"
    try:
        path.resolve().relative_to(output_root.resolve())
    except ValueError as exc:
        raise DispatchError("merged output escapes its replicate root") from exc
    return path


def _complete_checkpoint(
    *,
    output_root: Path,
    model: Mapping[str, Any],
    replicate_id: str,
    input_manifest: Mapping[str, Any],
) -> tuple[bool, dict[str, Any]]:
    report_path = output_root / "run_report.json"
    if not report_path.is_file():
        return False, {"exists": False}
    report = _load_json(report_path)
    expected_common = {
        "model_id": model["model_id"],
        "effort": model["effort"],
        "replicate_id": replicate_id,
        "handoff_fingerprint": input_manifest["handoff_fingerprint"],
    }
    issues = [
        f"{key}: {report.get(key)!r} != {expected!r}"
        for key, expected in expected_common.items()
        if report.get(key) != expected
    ]
    if report.get("cli_version") != model["cli_version"]:
        issues.append("CLI version mismatch")
    if report.get("n_batches_requested") != preparation.EXPECTED_BATCHES:
        issues.append("requested batch count mismatch")
    completed = report.get("n_batches_completed", report.get("n_batches_valid"))
    if completed != preparation.EXPECTED_BATCHES:
        issues.append("completed batch count mismatch")
    if report.get("n_rows_expected") != preparation.EXPECTED_PACKETS:
        issues.append("expected row count mismatch")
    reports = report.get("reports")
    if not isinstance(reports, list) or len(reports) != preparation.EXPECTED_BATCHES:
        issues.append("batch report count mismatch")
    elif any(row.get("ok") is not True for row in reports if isinstance(row, Mapping)):
        issues.append("one or more batch reports are not ok")
    try:
        merged = _merged_output_path(report, output_root)
        rows = _read_output_rows(merged)
        packet_ids = [str(row.get("packet_id") or "") for row in rows]
        if len(rows) != preparation.EXPECTED_PACKETS:
            issues.append("merged row count mismatch")
        if len(set(packet_ids)) != preparation.EXPECTED_PACKETS or "" in packet_ids:
            issues.append("merged packet IDs are empty or duplicated")
    except DispatchError as exc:
        issues.append(str(exc))
    return not issues, {
        "exists": True,
        "issues": issues,
        "n_batches_completed": completed,
        "n_rows_expected": report.get("n_rows_expected"),
        "external_model_called": report.get("external_model_called"),
    }


def _model_row(input_manifest: Mapping[str, Any], harness: str) -> dict[str, Any]:
    rows = [
        dict(row)
        for row in input_manifest.get("models") or []
        if isinstance(row, Mapping) and row.get("harness") == harness
    ]
    if len(rows) != 1:
        raise DispatchError(f"input manifest has no unique {harness} model row")
    return rows[0]


def run_family(harness: str) -> dict[str, Any]:
    preparation.prepare()
    input_manifest = _load_json(preparation.ARTIFACT_ROOT / "input_manifest.json")
    _validate_locks(input_manifest)
    model = _model_row(input_manifest, harness)

    dispatch_root = preparation.ARTIFACT_ROOT / "dispatch"
    logs_root = dispatch_root / "logs"
    logs_root.mkdir(parents=True, exist_ok=True)
    status_path = dispatch_root / f"status_{harness}.json"
    runs_root = (
        preparation.ARTIFACT_ROOT
        / "runs"
        / f"{str(model['model_id']).replace('-', '_')}_{model['effort']}"
    )
    harness_path = (
        ROOT / "experiments/run_claude_scenario_first_llm_auditor_sample.py"
        if harness == "claude"
        else ROOT / "experiments/run_codex_scenario_first_llm_auditor_sample.py"
    )
    output_flag = "--output-dir" if harness == "claude" else "--output-root"

    cells = []
    for replicate_id in model["replicate_ids"]:
        output_root = runs_root / str(replicate_id)
        cells.append(
            {
                "replicate_id": str(replicate_id),
                "output_root": str(output_root.relative_to(ROOT)),
                "log": str(
                    (
                        logs_root
                        / f"{harness}__{model['model_id']}__{replicate_id}.log"
                    ).relative_to(ROOT)
                ),
                "status": "pending",
                "returncode": None,
                "checkpoint": {},
                "started_at": None,
                "finished_at": None,
            }
        )

    state: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "preregistration_id": input_manifest["preregistration_id"],
        "harness": harness,
        "model_id": model["model_id"],
        "effort": model["effort"],
        "cli_version": model["cli_version"],
        "handoff_fingerprint": input_manifest["handoff_fingerprint"],
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "started_at": _now(),
        "updated_at": _now(),
        "overall": "running",
        "cells": cells,
    }

    def flush() -> None:
        state["updated_at"] = _now()
        _atomic_write(status_path, state)

    flush()
    for cell in cells:
        output_root = ROOT / str(cell["output_root"])
        complete, checkpoint = _complete_checkpoint(
            output_root=output_root,
            model=model,
            replicate_id=str(cell["replicate_id"]),
            input_manifest=input_manifest,
        )
        cell["checkpoint"] = checkpoint
        if complete:
            cell["status"] = "done"
            cell["finished_at"] = _now()
            flush()
            continue

        command = [
            str(ROOT / ".venv/bin/python"),
            str(harness_path),
            "--model",
            str(model["model_id"]),
            "--effort",
            str(model["effort"]),
            "--replicate-id",
            str(cell["replicate_id"]),
            "--sample-root",
            str(preparation.HANDOFF_ROOT.relative_to(ROOT)),
            output_flag,
            str(output_root.relative_to(ROOT)),
        ]
        if (output_root / "run_report.json").is_file():
            command.append("--resume")
        cell["command"] = command
        cell["status"] = "running"
        cell["started_at"] = _now()
        flush()

        log_path = ROOT / str(cell["log"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(
                f"\n==== {harness}/{cell['replicate_id']} start {_now()} ====\n"
                f"{' '.join(command)}\n"
            )
            log.flush()
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            while process.poll() is None:
                _, checkpoint = _complete_checkpoint(
                    output_root=output_root,
                    model=model,
                    replicate_id=str(cell["replicate_id"]),
                    input_manifest=input_manifest,
                )
                cell["checkpoint"] = checkpoint
                flush()
                time.sleep(POLL_SECONDS)
            returncode = process.wait()

        complete, checkpoint = _complete_checkpoint(
            output_root=output_root,
            model=model,
            replicate_id=str(cell["replicate_id"]),
            input_manifest=input_manifest,
        )
        cell["returncode"] = returncode
        cell["checkpoint"] = checkpoint
        cell["finished_at"] = _now()
        cell["status"] = "done" if returncode == 0 and complete else "failed"
        flush()
        if cell["status"] != "done":
            state["overall"] = "failed"
            state["failed_replicate_id"] = cell["replicate_id"]
            flush()
            return state

    state["overall"] = "done"
    flush()
    return state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", choices=("claude", "codex"), required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    state = run_family(args.harness)
    if args.json:
        print(_json_text(state), end="")
    else:
        print(f"{args.harness}: {state['overall']}")
    return 0 if state["overall"] == "done" else 2


if __name__ == "__main__":
    raise SystemExit(main())
