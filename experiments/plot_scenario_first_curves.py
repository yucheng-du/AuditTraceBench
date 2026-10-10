#!/usr/bin/env python3
"""Plot scenario-first disclosure curves for the current benchmark snapshot."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.summarize_scenario_first_curves import SOURCES


POLICIES = [
    "FullTrace",
    "MetadataOnly",
    "HashIdentity",
    "CommitmentContent",
    "PointerContent",
    "RedactContent",
    "RedactAll",
]

SOURCE_LABELS = {
    "tau airline": "tau airline",
    "tau retail/telecom sample": "tau retail/telecom",
    "PrivacyLens": "PrivacyLens",
    "TRAIL": "TRAIL",
    "ExCyTIn-Bench": "ExCyTIn",
    "MANTRA": "MANTRA",
}


def _load_curve(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise SystemExit(f"missing curve artifact: {path}") from exc


def _metric(row: dict[str, Any] | None, key: str) -> float | None:
    if not row:
        return None
    value = row.get(key)
    return float(value) if isinstance(value, int | float) else None


def _supported_answer_rate(row: dict[str, Any] | None) -> float | None:
    coverage = _metric(row, "coverage")
    unsupported = _metric(row, "unsupported_rate")
    if coverage is None or unsupported is None:
        return None
    supported = coverage - unsupported
    if supported < -1e-12 or supported > 1.0 + 1e-12:
        raise ValueError(
            "curve row violates supported-answer identity: "
            f"coverage={coverage}, unsupported_rate={unsupported}"
        )
    return min(1.0, max(0.0, supported))


def _row_by_policy(doc: dict[str, Any], policy: str) -> dict[str, Any] | None:
    for row in doc.get("disclosure_curve") or []:
        if row.get("policy") == policy:
            return row
    return None


def build_points() -> dict[str, Any]:
    rows = []
    for spec in SOURCES:
        doc = _load_curve(ROOT / spec["path"])
        for policy_index, policy in enumerate(POLICIES):
            curve_row = _row_by_policy(doc, policy)
            rows.append(
                {
                    "scenario_family": spec["scenario_family"],
                    "source": spec["source"],
                    "source_label": SOURCE_LABELS.get(spec["source"], spec["source"]),
                    "policy": policy,
                    "policy_index": policy_index,
                    "coverage": _metric(curve_row, "coverage"),
                    "unsupported_rate": _metric(curve_row, "unsupported_rate"),
                    "supported_answer_rate": _supported_answer_rate(curve_row),
                    "proper_score": _metric(curve_row, "proper_score"),
                    "valid": None if curve_row is None else bool(curve_row.get("valid", True)),
                }
            )
    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "auditor": "deterministic local sanity auditors",
        "policies": POLICIES,
        "rows": rows,
    }


def _series(rows: list[dict[str, Any]], source: str, metric: str) -> list[float | None]:
    by_policy = {row["policy"]: row for row in rows if row["source"] == source}
    return [by_policy.get(policy, {}).get(metric) for policy in POLICIES]


def render_plot(points: dict[str, Any], out_base: Path) -> dict[str, str]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    rows = points["rows"]
    x = list(range(len(POLICIES)))
    palette = [
        "#1f77b4",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#17becf",
    ]
    markers = ["o", "s", "^", "D", "v", "P"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharex=True, sharey=True)
    for axis, metric, title in [
        (axes[0], "coverage", "Coverage"),
        (axes[1], "proper_score", "Proper score"),
    ]:
        for idx, spec in enumerate(SOURCES):
            values = _series(rows, spec["source"], metric)
            axis.plot(
                x,
                values,
                label=SOURCE_LABELS.get(spec["source"], spec["source"]),
                color=palette[idx % len(palette)],
                marker=markers[idx % len(markers)],
                linewidth=2.0,
                markersize=5.5,
            )
        axis.set_title(title)
        axis.set_ylim(-0.04, 1.04)
        axis.set_xticks(x)
        axis.set_xticklabels(POLICIES, rotation=35, ha="right")
        axis.grid(axis="y", color="#dddddd", linewidth=0.8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Scenario-first disclosure curves (deterministic sanity auditors)", y=1.12, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    outputs = {}
    for suffix in ("png", "pdf", "svg"):
        path = out_base.with_suffix(f".{suffix}")
        fig.savefig(path, bbox_inches="tight", dpi=180 if suffix == "png" else None)
        if suffix == "svg":
            rendered = path.read_text(encoding="utf-8")
            path.write_text(
                "\n".join(line.rstrip() for line in rendered.splitlines()) + "\n",
                encoding="utf-8",
            )
        outputs[suffix] = str(path)
    plt.close(fig)
    return outputs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/scenario_first/figures")
    args = ap.parse_args(argv)

    points = build_points()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data_path = args.out_dir / "disclosure_curve_points.json"
    data_path.write_text(json.dumps(points, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    outputs = render_plot(points, args.out_dir / "disclosure_curves")
    print(json.dumps({"data": str(data_path), "figures": outputs}, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
