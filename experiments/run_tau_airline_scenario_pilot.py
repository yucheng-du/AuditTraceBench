"""Build and run the tau airline scenario-first disclosure-packet pilot.

This script does not call external AI models.

Prepare public packets:
    .venv/bin/python experiments/run_tau_airline_scenario_pilot.py --prepare

Run deterministic local sanity auditor and score the disclosure curve:
    .venv/bin/python experiments/run_tau_airline_scenario_pilot.py --run-rule

Score external auditor outputs JSONL:
    .venv/bin/python experiments/run_tau_airline_scenario_pilot.py --score artifacts/scenario_first/tau_airline/ai_auditor_outputs.jsonl

Write a read-only external auditor output integrity report:
    .venv/bin/python experiments/run_tau_airline_scenario_pilot.py --audit-output-report

Write a schema/claim-id repair preview without overwriting the original output:
    .venv/bin/python experiments/run_tau_airline_scenario_pilot.py --repair-output-preview
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first import tau_airline


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="write public packets and private scoring contexts")
    ap.add_argument("--run-rule", action="store_true", help="run deterministic local rule auditor")
    ap.add_argument("--score", help="score external auditor outputs JSONL")
    ap.add_argument(
        "--audit-output-report",
        nargs="?",
        const=str(tau_airline.AI_AUDITOR_OUTPUT_REPORT),
        help="write a read-only integrity report for external auditor raw/merged outputs",
    )
    ap.add_argument(
        "--repair-output-preview",
        nargs="?",
        const=str(tau_airline.AI_AUDITOR_REPAIR_REPORT),
        help="write a candidate schema/claim-id repair preview report and JSONL",
    )
    args = ap.parse_args(argv)

    if args.repair_output_preview:
        result = tau_airline.write_ai_auditor_repair_preview(report_path=Path(args.repair_output_preview))
        print(tau_airline.json_dumps(result))
        return 0
    if args.audit_output_report:
        result = tau_airline.write_ai_auditor_output_report(Path(args.audit_output_report))
        print(tau_airline.json_dumps(result))
        return 0
    if args.prepare:
        print(tau_airline.json_dumps(tau_airline.prepare()))
        return 0
    if args.score:
        result = tau_airline.score_outputs(Path(args.score))
        tau_airline.PILOT_CURVE.write_text(tau_airline.json_dumps(result))
        print(tau_airline.json_dumps(result))
        return 0 if not result["issues"] and result["pilot_verdict"]["pass"] else 2
    if args.run_rule:
        result = tau_airline.run_rule()
    else:
        result = tau_airline.run_rule()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not result["issues"] and result["pilot_verdict"]["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
