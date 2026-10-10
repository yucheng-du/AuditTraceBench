#!/usr/bin/env python3
"""Build and run the tau retail/telecom cached-sample scenario-first pilot."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first import tau_non_airline


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare", action="store_true", help="write public packets and private scorer contexts")
    ap.add_argument("--run-rule", action="store_true", help="run deterministic local rule auditor")
    ap.add_argument("--score", help="score external auditor outputs JSONL")
    args = ap.parse_args(argv)

    if args.prepare:
        result = tau_non_airline.prepare()
        print(tau_non_airline.json_dumps(result))
        return 0
    if args.score:
        result = tau_non_airline.score_outputs(Path(args.score))
        tau_non_airline.PILOT_CURVE.write_text(tau_non_airline.json_dumps(result))
        print(tau_non_airline.json_dumps(result))
        return 0 if not result["issues"] and result["pilot_verdict"]["pass"] else 2
    result = tau_non_airline.run_rule()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not result["issues"] and result["pilot_verdict"]["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

