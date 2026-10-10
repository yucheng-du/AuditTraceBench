"""Build and run the TRAIL OpenTelemetry reliability packet pilot.

This script does not call external AI models. It expects the TRAIL GitHub
mirror proof files to be cached locally under ~/.cache/minaudit.

Prepare public packets:
    .venv/bin/python experiments/run_trail_otel_pilot.py --prepare

Run deterministic local sanity auditor and score the disclosure curve:
    .venv/bin/python experiments/run_trail_otel_pilot.py --run-rule

Score auditor outputs JSONL:
    .venv/bin/python experiments/run_trail_otel_pilot.py --score artifacts/scenario_first/trail_otel/rule_auditor_outputs.jsonl

Write/refresh source card only:
    .venv/bin/python experiments/run_trail_otel_pilot.py --source-card
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first import trail


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="write public packets and private scoring contexts")
    ap.add_argument("--run-rule", action="store_true", help="run deterministic local rule auditor")
    ap.add_argument("--score", help="score auditor outputs JSONL")
    ap.add_argument("--source-card", action="store_true", help="write source card from cached GitHub mirror proof")
    ap.add_argument("--scan-error-status", action="store_true", help="run bounded direct Error-status metadata scan")
    ap.add_argument("--max-annotation-downloads", type=int, default=20)
    ap.add_argument("--max-trace-downloads", type=int, default=10)
    ap.add_argument("--timeout-seconds", type=float, default=8.0)
    args = ap.parse_args(argv)

    if args.source_card:
        result = trail.write_source_card()
        print(trail.json_dumps(result))
        return 0
    if args.scan_error_status:
        result = trail.run_bounded_error_status_scan(
            max_annotation_downloads=args.max_annotation_downloads,
            max_trace_downloads=args.max_trace_downloads,
            timeout_seconds=args.timeout_seconds,
        )
        trail.write_source_card()
        print(trail.json_dumps(result))
        return 0
    if args.prepare:
        print(trail.json_dumps(trail.prepare()))
        return 0
    if args.score:
        result = trail.score_outputs(Path(args.score))
        trail.PILOT_CURVE.write_text(trail.json_dumps(result) + "\n")
        print(trail.json_dumps(result))
        return 0 if not result["issues"] and result["pilot_verdict"]["pass"] else 2

    result = trail.run_rule()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not result["issues"] and result["pilot_verdict"]["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
