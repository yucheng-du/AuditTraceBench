#!/usr/bin/env python3
"""Summarize scenario-first disclosure curves into a benchmark table."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


SOURCES = [
    {
        "scenario_family": "Transactional support",
        "source": "tau airline",
        "path": "artifacts/scenario_first/tau_airline/pilot_curve.json",
        "scale": "episodes",
        "status": "MVP main curve",
    },
    {
        "scenario_family": "Transactional support",
        "source": "tau retail/telecom sample",
        "path": "artifacts/scenario_first/tau_non_airline_sample/pilot_curve.json",
        "scale": "episodes",
        "status": "expanded cached sample",
    },
    {
        "scenario_family": "Privacy flow",
        "source": "PrivacyLens",
        "path": "artifacts/scenario_first/privacylens/pilot_curve.json",
        "scale": "records",
        "status": "full Tier-1 exact-match subset",
    },
    {
        "scenario_family": "Telemetry reliability",
        "source": "TRAIL",
        "path": "artifacts/scenario_first/trail_otel/pilot_curve.json",
        "scale": "records_spans",
        "status": "expanded OTel anchor",
    },
    {
        "scenario_family": "Incident response",
        "source": "ExCyTIn-Bench",
        "path": "artifacts/scenario_first/excytin_incident_response/pilot_curve.json",
        "scale": "cases",
        "status": "expanded offline spike",
    },
    {
        "scenario_family": "State-model witness",
        "source": "MANTRA",
        "path": "artifacts/scenario_first/mantra/pilot_curve.json",
        "scale": "cases",
        "status": "bounded cached spike",
    },
]


def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise SystemExit(f"missing curve artifact: {path}") from exc


def _summary(doc: dict[str, Any]) -> dict[str, Any]:
    return (
        doc.get("prepare_summary")
        or doc.get("prepare")
        or doc.get("manifest")
        or {}
    )


def _row_by_policy(doc: dict[str, Any], policy: str) -> dict[str, Any]:
    for row in doc.get("disclosure_curve") or []:
        if row.get("policy") == policy:
            return row
    return {}


def _metric(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    return float(value) if isinstance(value, int | float) else None


def _metric_pair(row: dict[str, Any]) -> str:
    cov = _metric(row, "coverage")
    proper = _metric(row, "proper_score")
    if cov is None or proper is None:
        return "n/a"
    return f"{cov:.3g} / {proper:.3g}"


def _reduced_pair(doc: dict[str, Any]) -> str:
    rows = [
        row for row in doc.get("disclosure_curve") or []
        if row.get("policy") not in {"FullTrace", "RedactAll"}
    ]
    covs = [_metric(row, "coverage") for row in rows]
    proper = [_metric(row, "proper_score") for row in rows]
    covs = [x for x in covs if x is not None]
    proper = [x for x in proper if x is not None]
    if not covs or not proper:
        return "n/a"
    if min(covs) == max(covs) and min(proper) == max(proper):
        return f"{covs[0]:.3g} / {proper[0]:.3g}"
    return f"mixed {min(covs):.3g}-{max(covs):.3g} / {min(proper):.3g}-{max(proper):.3g}"


def _scale_text(kind: str, summary: dict[str, Any]) -> str:
    if kind == "episodes":
        return f"{summary.get('n_episodes')} episodes"
    if kind == "records":
        return f"{summary.get('n_records')} records"
    if kind == "records_spans":
        return f"{summary.get('n_records')} records / {summary.get('n_spans')} OTel spans"
    if kind == "cases":
        count = summary.get("n_cases", summary.get("n_records"))
        return f"{count} cases"
    return "n/a"


def _claims(summary: dict[str, Any], doc: dict[str, Any]) -> int:
    if isinstance(summary.get("n_claims"), int):
        return int(summary["n_claims"])
    full = _row_by_policy(doc, "FullTrace")
    return int(full.get("n_claims") or 0)


def _packets(summary: dict[str, Any], doc: dict[str, Any]) -> int:
    if isinstance(summary.get("n_packets"), int):
        return int(summary["n_packets"])
    if isinstance(doc.get("n_packets_expected"), int):
        return int(doc["n_packets_expected"])
    full = _row_by_policy(doc, "FullTrace")
    n_packets = full.get("n_packets")
    return int(n_packets) if isinstance(n_packets, int) else 0


def build_summary() -> dict[str, Any]:
    rows = []
    for spec in SOURCES:
        path = ROOT / spec["path"]
        doc = _load_json(path)
        summary = _summary(doc)
        full = _row_by_policy(doc, "FullTrace")
        redacted = _row_by_policy(doc, "RedactAll")
        row = {
            "scenario_family": spec["scenario_family"],
            "source": spec["source"],
            "curve_path": spec["path"],
            "scale": _scale_text(spec["scale"], summary),
            "claims": _claims(summary, doc),
            "packets": _packets(summary, doc),
            "full_trace": _metric_pair(full),
            "reduced_views": _reduced_pair(doc),
            "redact_all": _metric_pair(redacted),
            "pass": bool((doc.get("pilot_verdict") or {}).get("pass")),
            "status": spec["status"],
        }
        rows.append(row)
    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "rows": rows,
        "totals": {
            "claims": sum(row["claims"] for row in rows),
            "packets": sum(row["packets"] for row in rows),
            "sources": len(rows),
        },
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Scenario-First Disclosure Curve Summary",
        "",
        f"Generated: `{summary['generated_at']}`",
        "",
        f"Total: **{summary['totals']['claims']} claims / {summary['totals']['packets']} packets** across "
        f"{summary['totals']['sources']} source/scenario rows.",
        "",
        "| Scenario family | Source | Scale | Claims | Packets | FullTrace | Reduced views | RedactAll | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["rows"]:
        lines.append(
            "| {scenario_family} | {source} | {scale} | {claims} | {packets} | {full_trace} | "
            "{reduced_views} | {redact_all} | {status} |".format(**row)
        )
    lines.append("")
    lines.append("Metric cells are `coverage / proper_score`.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/scenario_first")
    args = ap.parse_args(argv)

    summary = build_summary()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "benchmark_summary.json"
    md_path = args.out_dir / "benchmark_summary.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    md_path.write_text(render_markdown(summary))
    print(json.dumps({"json": str(json_path), "markdown": str(md_path), "totals": summary["totals"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
