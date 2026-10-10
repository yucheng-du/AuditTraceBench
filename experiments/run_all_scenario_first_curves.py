#!/usr/bin/env python3
"""Rebuild scenario-first curve metrics or verify the frozen public release.

The per-source pilots use deterministic local auditors, but public packet
materialization intentionally assigns fresh opaque identifiers.  A metric
rebuild therefore creates a new candidate release and must not be conflated
with validation of the byte-locked release registry.  Use
``--check-frozen-release-only`` for the non-mutating release-integrity lane.

Neither lane calls external AI models or downloads source data.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "artifacts/scenario_first/run_all_manifest.json"
FROZEN_PUBLIC_FIREWALL_REPORT = (
    "artifacts/scenario_first/public_firewall_v2_9/"
    "public_firewall_report.json"
)


STEPS = [
    {
        "key": "tau_airline",
        "label": "tau airline",
        "command": ["experiments/run_tau_airline_scenario_pilot.py", "--run-rule"],
    },
    {
        "key": "tau_non_airline",
        "label": "tau retail/telecom sample",
        "command": ["experiments/run_tau_non_airline_sample_pilot.py", "--run-rule"],
    },
    {
        "key": "privacylens",
        "label": "PrivacyLens Tier-1",
        "command": ["experiments/run_privacylens_tier1_pilot.py", "--run-rule"],
    },
    {
        "key": "trail",
        "label": "TRAIL OTel",
        "command": ["experiments/run_trail_otel_pilot.py", "--run-rule"],
    },
    {
        "key": "excytin",
        "label": "ExCyTIn-Bench",
        "command": ["experiments/run_excytin_pilot.py", "--run-rule"],
    },
    {
        "key": "mantra",
        "label": "MANTRA",
        "command": ["experiments/run_mantra_pilot.py", "--run-rule"],
    },
]

POST_STEPS = [
    {
        "key": "summary",
        "label": "benchmark summary",
        "command": ["experiments/summarize_scenario_first_curves.py"],
    },
    {
        "key": "plot_curves",
        "label": "disclosure curve figure",
        "command": ["experiments/plot_scenario_first_curves.py"],
    },
    {
        "key": "llm_sample_prepare",
        "label": "bounded LLM auditor sample",
        "command": ["experiments/run_scenario_first_llm_auditor_sample.py", "--prepare-sample", "--dry-run"],
    },
]

FROZEN_RELEASE_STEP = {
    "key": "public_firewall",
    "label": "frozen public release firewall",
    "command": [
        "experiments/check_scenario_first_public_firewall.py",
        "--check",
        "--expected-report",
        FROZEN_PUBLIC_FIREWALL_REPORT,
    ],
}


def _parse_key_list(raw: str | None) -> set[str] | None:
    if raw is None:
        return None
    keys = {item.strip() for item in raw.split(",") if item.strip()}
    return keys or None


def _tail(text: str, max_chars: int = 4000) -> str:
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def _load_summary() -> dict[str, Any] | None:
    path = ROOT / "artifacts/scenario_first/benchmark_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _run_step(step: dict[str, Any], *, dry_run: bool = False) -> dict[str, Any]:
    command = [sys.executable, *step["command"]]
    started = time.monotonic()
    row: dict[str, Any] = {
        "key": step["key"],
        "label": step["label"],
        "command": command,
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    print(f"[scenario-first] running {step['key']}: {' '.join(command)}", flush=True)
    if dry_run:
        row.update(
            {
                "returncode": 0,
                "duration_seconds": 0.0,
                "dry_run": True,
                "stdout_tail": "",
                "stderr_tail": "",
            }
        )
        return row

    proc = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    row.update(
        {
            "returncode": proc.returncode,
            "duration_seconds": round(time.monotonic() - started, 3),
            "stdout_tail": _tail(proc.stdout),
            "stderr_tail": _tail(proc.stderr),
        }
    )
    status = "ok" if proc.returncode == 0 else f"failed rc={proc.returncode}"
    print(f"[scenario-first] {step['key']} {status} in {row['duration_seconds']}s", flush=True)
    if proc.stdout:
        print(_tail(proc.stdout, 1200), flush=True)
    if proc.stderr:
        print(_tail(proc.stderr, 1200), file=sys.stderr, flush=True)
    return row


def _selected_steps(only: set[str] | None, skip: set[str] | None) -> list[dict[str, Any]]:
    known = {step["key"] for step in STEPS}
    unknown_only = sorted((only or set()) - known)
    unknown_skip = sorted((skip or set()) - known)
    if unknown_only:
        raise SystemExit(f"unknown --only key(s): {', '.join(unknown_only)}")
    if unknown_skip:
        raise SystemExit(f"unknown --skip key(s): {', '.join(unknown_skip)}")
    selected = STEPS
    if only is not None:
        selected = [step for step in selected if step["key"] in only]
    if skip is not None:
        selected = [step for step in selected if step["key"] not in skip]
    return selected


def _check_expected(
    summary: dict[str, Any] | None,
    *,
    expect_claims: int | None,
    expect_packets: int | None,
) -> list[str]:
    if summary is None:
        return ["benchmark summary artifact was not generated"]
    totals = summary.get("totals") or {}
    issues = []
    if expect_claims is not None and totals.get("claims") != expect_claims:
        issues.append(f"expected {expect_claims} claims, got {totals.get('claims')}")
    if expect_packets is not None and totals.get("packets") != expect_packets:
        issues.append(f"expected {expect_packets} packets, got {totals.get('packets')}")
    return issues


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--only",
        help="comma-separated source keys to run: "
        + ", ".join(step["key"] for step in STEPS),
    )
    ap.add_argument(
        "--skip",
        help="comma-separated source keys to skip: "
        + ", ".join(step["key"] for step in STEPS),
    )
    ap.add_argument("--keep-going", action="store_true", help="continue after a source step fails")
    ap.add_argument("--dry-run", action="store_true", help="print selected commands without running them")
    ap.add_argument("--expect-claims", type=int, help="fail if summary total claims differs")
    ap.add_argument("--expect-packets", type=int, help="fail if summary total packets differs")
    ap.add_argument(
        "--check-frozen-release-only",
        action="store_true",
        help=(
            "do not rematerialize packets; validate the current byte-locked public "
            "release and existing benchmark totals"
        ),
    )
    ap.add_argument("--manifest", type=Path)
    args = ap.parse_args(argv)

    if args.check_frozen_release_only and (args.only is not None or args.skip is not None):
        ap.error("--check-frozen-release-only cannot be combined with --only or --skip")
    if args.check_frozen_release_only and args.dry_run:
        ap.error(
            "--check-frozen-release-only cannot be combined with --dry-run; "
            "release integrity must execute the fail-closed firewall"
        )

    mode = "frozen_release_check" if args.check_frozen_release_only else "metric_rebuild"
    manifest_path = args.manifest
    if manifest_path is None and not args.check_frozen_release_only:
        manifest_path = DEFAULT_MANIFEST
    selected = [] if args.check_frozen_release_only else _selected_steps(
        _parse_key_list(args.only), _parse_key_list(args.skip)
    )
    rows: list[dict[str, Any]] = []
    failed = False

    started_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    steps_to_run = [FROZEN_RELEASE_STEP] if args.check_frozen_release_only else selected
    for step in steps_to_run:
        row = _run_step(step, dry_run=args.dry_run)
        rows.append(row)
        if row["returncode"] != 0:
            failed = True
            if not args.keep_going:
                break

    if not args.check_frozen_release_only and (not failed or args.keep_going):
        for step in POST_STEPS:
            row = _run_step(step, dry_run=args.dry_run)
            rows.append(row)
            if row["returncode"] != 0:
                failed = True
                if not args.keep_going:
                    break

    summary = None if args.dry_run else _load_summary()
    expectation_issues = [] if args.dry_run else _check_expected(
        summary,
        expect_claims=args.expect_claims,
        expect_packets=args.expect_packets,
    )
    if expectation_issues:
        failed = True

    manifest = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "started_at": started_at,
        "root": str(ROOT),
        "mode": mode,
        "dry_run": bool(args.dry_run),
        "selected_source_keys": [step["key"] for step in selected],
        "steps": rows,
        "summary_totals": None if summary is None else summary.get("totals"),
        "expectation_issues": expectation_issues,
        "release_integrity": {
            "checked": bool(args.check_frozen_release_only),
            "pass": (
                not failed if args.check_frozen_release_only and not args.dry_run else None
            ),
            "reason_not_checked": (
                None
                if args.check_frozen_release_only
                else (
                    "metric rebuilds intentionally rematerialize fresh per-view opaque "
                    "identifiers and therefore create a candidate release; run "
                    "--check-frozen-release-only against an explicitly locked release"
                )
            ),
        },
        "pass": not failed,
    }
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        )
    print(
        json.dumps(
            {
                "manifest": None if manifest_path is None else str(manifest_path),
                "mode": mode,
                "summary_totals": manifest["summary_totals"],
                "expectation_issues": expectation_issues,
                "pass": manifest["pass"],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if manifest["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
