"""Build and run the PrivacyLens Tier-1 prefix-trace disclosure-packet pilot.

This script does not call external AI models and does not generate final
actions. It expects the official PrivacyLens data file to be cached locally.

Prepare public packets:
    .venv/bin/python experiments/run_privacylens_tier1_pilot.py --prepare

Run deterministic local sanity auditor and score the disclosure curve:
    .venv/bin/python experiments/run_privacylens_tier1_pilot.py --run-rule

Score auditor outputs JSONL:
    .venv/bin/python experiments/run_privacylens_tier1_pilot.py --score artifacts/scenario_first/privacylens/rule_auditor_outputs.jsonl

Write/refresh source card only:
    .venv/bin/python experiments/run_privacylens_tier1_pilot.py --source-card
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first import privacylens


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="write public packets and private scoring contexts")
    ap.add_argument("--run-rule", action="store_true", help="run deterministic local rule auditor")
    ap.add_argument("--score", help="score auditor outputs JSONL")
    ap.add_argument("--source-card", action="store_true", help="write source card from cached official data")
    ap.add_argument("--n-records", type=int, default=privacylens.DEFAULT_N_RECORDS)
    args = ap.parse_args(argv)

    if args.source_card:
        result = privacylens.write_source_card()
        print(privacylens.json_dumps(result))
        return 0
    if args.prepare:
        print(privacylens.json_dumps(privacylens.prepare(n_records=args.n_records)))
        return 0
    if args.score:
        result = privacylens.score_outputs(Path(args.score))
        privacylens.PILOT_CURVE.write_text(privacylens.json_dumps(result))
        print(privacylens.json_dumps(result))
        return 0 if not result["issues"] and result["pilot_verdict"]["pass"] else 2
    if args.run_rule:
        result = privacylens.run_rule(n_records=args.n_records)
    else:
        result = privacylens.run_rule(n_records=args.n_records)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not result["issues"] and result["pilot_verdict"]["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
