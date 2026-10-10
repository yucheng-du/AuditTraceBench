"""Build and run the ExCyTIn-Bench incident-response packet pilot.

This script does not call external AI models. It expects the minimal public
SecRL/Hugging Face source files to be cached under
~/.cache/minaudit/excytin-bench/<SecRL commit>.

Prepare public packets:
    .venv/bin/python experiments/run_excytin_pilot.py --prepare

Run deterministic local sanity auditor and score the disclosure curve:
    .venv/bin/python experiments/run_excytin_pilot.py --run-rule

Refresh rule outputs from the current frozen public packets without preparing:
    .venv/bin/python experiments/run_excytin_pilot.py --refresh-rule-from-frozen-public

Score auditor outputs JSONL:
    .venv/bin/python experiments/run_excytin_pilot.py --score artifacts/scenario_first/excytin_incident_response/rule_auditor_outputs.jsonl

Write/refresh source card only:
    .venv/bin/python experiments/run_excytin_pilot.py --source-card
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first import excytin


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="write public packets and private scoring contexts")
    ap.add_argument("--run-rule", action="store_true", help="run deterministic local rule auditor")
    ap.add_argument(
        "--refresh-rule-from-frozen-public",
        action="store_true",
        help="refresh deterministic outputs without rematerializing packets or private contexts",
    )
    ap.add_argument("--score", help="score auditor outputs JSONL")
    ap.add_argument("--source-card", action="store_true", help="write source card from cached source files")
    ap.add_argument("--n-records", type=int, default=excytin.DEFAULT_N_RECORDS)
    args = ap.parse_args(argv)

    if args.source_card:
        result = excytin.write_source_card()
        print(excytin.json_dumps(result))
        return 0
    if args.prepare:
        print(excytin.json_dumps(excytin.prepare(n_records=args.n_records)))
        return 0
    if args.score:
        result = excytin.score_outputs(Path(args.score))
        excytin.PILOT_CURVE.write_text(excytin.json_dumps(result) + "\n")
        print(excytin.json_dumps(result))
        return 0 if not result["issues"] and result["pilot_verdict"]["pass"] else 2
    if args.refresh_rule_from_frozen_public:
        result = excytin.refresh_rule_outputs()
        print(excytin.json_dumps(result))
        return 0 if not result["issues"] and result["pilot_verdict"]["pass"] else 2

    result = excytin.run_rule(n_records=args.n_records)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not result["issues"] and result["pilot_verdict"]["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
