"""Build and run the MANTRA scenario-first packet pilot.

This script does not call external AI models. It expects the minimal public
MANTRA Hugging Face files to be cached under
~/.cache/minaudit/mantra/<revision>/.

Prepare public packets:
    python3 experiments/run_mantra_pilot.py --prepare

Run deterministic local sanity auditor and score the disclosure curve:
    python3 experiments/run_mantra_pilot.py --run-rule

Score auditor outputs JSONL:
    python3 experiments/run_mantra_pilot.py --score artifacts/scenario_first/mantra/rule_auditor_outputs.jsonl

Write/refresh source card only:
    python3 experiments/run_mantra_pilot.py --source-card
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first import mantra


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="write public packets and private scoring contexts")
    ap.add_argument("--run-rule", action="store_true", help="run deterministic local rule auditor")
    ap.add_argument("--score", help="score auditor outputs JSONL")
    ap.add_argument("--source-card", action="store_true", help="write source card from cached source files")
    ap.add_argument("--n-cases", type=int, default=None)
    args = ap.parse_args(argv)

    if args.source_card:
        result = mantra.write_source_card()
        print(mantra.json_dumps(result))
        return 0
    if args.prepare:
        print(mantra.json_dumps(mantra.prepare(n_cases=args.n_cases)))
        return 0
    if args.score:
        result = mantra.score_outputs(Path(args.score))
        mantra.PILOT_CURVE.write_text(mantra.json_dumps(result) + "\n")
        print(mantra.json_dumps(result))
        return 0 if not result["issues"] and result["pilot_verdict"]["pass"] else 2

    result = mantra.run_rule(n_cases=args.n_cases)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not result["issues"] and result["pilot_verdict"]["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
