#!/usr/bin/env python3
"""Draw the bounded general-selector result at the manuscript's 156.8 mm width.

This is a presentation of completed, manifest-bound results, not an experiment
runner. Rates are equal-source means of per-cluster claim averages. The three
stack components are S, O, and 1-response_rate; their identity is checked before
rendering. SVG text remains editable and every label is at least 8.5 pt at the
intended embedding width. Requires rsvg-convert and Arial fonts.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from html import escape
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "artifacts/scenario_first/general_selector_arr_october_v0_1"
WIDTH_MM = 156.8
W = WIDTH_MM / 25.4 * 72
H = 162.0
METHODS = (
    ("GeneralPublicLLM", "General LLM"),
    ("LexicalNgram", "Lexical n-gram"),
    ("RosterFirst", "Roster-first"),
)
AUDITOR = "gpt-6-astra/ultra"
COLORS = {"supported": "#71BE9B", "overclaim": "#EC9D6F", "abstain": "#E4EAF7"}
INK = "#24282D"
MUTED = "#454B52"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_verified_cells() -> tuple[list[dict], dict]:
    """Bind figure data to the completed scientific execution and its protocol."""
    manifest_path = INPUT_DIR / "execution_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    require(manifest["status"] == "complete", "Selector execution is incomplete")
    require(manifest["scientific_calls"] == manifest["accepted_scientific_calls"] == 90,
            "Expected all 90 scientific calls to be accepted")
    require(len(manifest["calls"]) == 90 and all(c["accepted"] for c in manifest["calls"]),
            "Missing or rejected scientific call")
    require(Counter(c["stage"] for c in manifest["calls"]) == {"selector": 30, "auditor": 60},
            "Scientific stage counts changed")
    documents = {}
    for name in ("analysis", "protocol"):
        data = (INPUT_DIR / f"{name}.json").read_bytes()
        require(sha256(data).hexdigest() == manifest[f"{name}_sha256"],
                f"{name}.json does not match the execution manifest")
        documents[name] = json.loads(data)
    protocol = documents["protocol"]
    analysis = documents["analysis"]
    require(protocol["input_lock"]["n_units"] == 30 and protocol["input_lock"]["n_claims"] == 125,
            "Expected the frozen 30-cluster / 125-claim sample")
    require(protocol["budget_fractions"] == [0.5, 1.0], "Budget fractions changed")
    require(protocol["audited_methods"] == [m for m, _ in METHODS], "Audited methods changed")
    require(protocol["model"] == "gpt-6-astra" and protocol["effort"] == "ultra",
            "Requested model identity changed")
    require(analysis["receipt"]["protocol_sha256"] == manifest["protocol_sha256"],
            "Analysis receipt is not bound to this protocol")
    require(analysis["receipt"]["model_outputs"] == 180
            and analysis["receipt"]["model_claim_responses"] == 750,
            "Incomplete model output denominator")
    cells = []
    for budget in (0.5, 1.0):
        for method, display in METHODS:
            matches = [c for c in analysis["cells"] if c["auditor"] == AUDITOR
                       and c["budget_fraction"] == budget and c["method"] == method]
            require(len(matches) == 1, f"Expected exactly one cell: {budget}, {method}")
            cell = matches[0]
            metrics = cell["metrics"]
            for key in ("supported_answer_rate", "overclaim_rate_all", "response_rate"):
                require(metrics[key]["estimand"] == "equal_source_cluster_macro",
                        f"Incompatible estimand in {method}")
                require(metrics[key]["clusters_by_source"] ==
                        {"privacylens": 9, "tau_airline": 12, "trail": 9},
                        f"Incomplete source sample in {method}")
            supported = metrics["supported_answer_rate"]["estimate"]
            overclaim = metrics["overclaim_rate_all"]["estimate"]
            response = metrics["response_rate"]["estimate"]
            abstain = 1 - response
            require(all(0 <= v <= 1 for v in (supported, overclaim, abstain)),
                    f"Out-of-range endpoint in {method}")
            require(math.isclose(supported + overclaim, response, abs_tol=1e-12),
                    f"S + O must equal response rate in {method}")
            cells.append({"method": method, "display": display, "budget_fraction": budget,
                          "supported": supported, "overclaim": overclaim, "abstain": abstain})
    provenance = {
        "analysis_sha256": manifest["analysis_sha256"],
        "protocol_sha256": manifest["protocol_sha256"],
        "execution_manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
        "execution_status": manifest["status"],
        "accepted_scientific_calls": manifest["accepted_scientific_calls"],
        "auditor": AUDITOR,
        "clusters": 30,
        "claims": 125,
        "estimand": "equal_source_cluster_macro",
        "endpoint_mapping": {"supported": "supported_answer_rate.estimate",
                             "overclaim": "overclaim_rate_all.estimate",
                             "abstain": "1 - response_rate.estimate"},
        "intervals": "Descriptive rates in the figure; paired 95% intervals reported in text.",
        "same_model_fresh_contexts": True,
        "actual_spend_is_not_matched": True,
        "cells": cells,
    }
    return cells, provenance


def render_svg(cells: list[dict]) -> tuple[str, list[dict]]:
    items = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH_MM}mm" '
        f'height="{H / 72 * 25.4:.6f}mm" viewBox="0 0 {W:.6f} {H}" '
        'role="img" aria-labelledby="title description">',
        '<title id="title">Audit outcomes under the same external disclosure caps</title>',
        '<desc id="description">Three selectors at 50% and 100% optional MetadataOnly capacity. '
        'Each horizontal bar partitions all claims into supported answers, overclaims, and '
        'abstentions using equal-source cluster averages. A general LLM selector gives more '
        'supported answers on this fixed sample, with nonzero overclaim at the tighter cap. '
        'Overclaim percentages, including zeros, are listed explicitly at right. '
        'Supported-answer percentages are printed inside the green segments.</desc>',
        '<style>text { font-family: Arial, Helvetica, sans-serif; }</style>',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]
    inventory = []

    def rect(x: float, y: float, width: float, height: float, color: str,
             endpoint: str | None = None, rate: float | None = None) -> None:
        data = (f' data-endpoint="{endpoint}" data-rate="{rate:.15g}"'
                if endpoint is not None and rate is not None else "")
        items.append(f'<rect x="{x:.6f}" y="{y:.6f}" width="{width:.6f}" '
                     f'height="{height:.6f}" fill="{color}"{data}/>')

    def text(x: float, y: float, value: str, size: float = 8.5,
             weight: int = 400, anchor: str = "start", color: str = INK) -> None:
        items.append(f'<text x="{x:.6f}" y="{y:.6f}" font-size="{size}" '
                     f'font-weight="{weight}" text-anchor="{anchor}" '
                     f'fill="{color}">{escape(value)}</text>')
        inventory.append({"text": value, "x": x, "baseline_y": y,
                          "font_size_pt": size, "anchor": anchor})

    bar_left, bar_right = 78.0, 386.0
    bar_width = bar_right - bar_left
    overclaim_column = 418.0
    # A single semantic color key for the full figure; methods are row labels.
    for x, endpoint, label in [(bar_left, "supported", "Supported (S)"),
                               (bar_left + 116, "overclaim", "Overclaim (O)"),
                               (bar_left + 232, "abstain", "Abstain")]:
        rect(x, 2.5, 8, 8, COLORS[endpoint])
        text(x + 13, 9.7, label, 9)

    bar_height = 11.0
    centers = [38.0, 54.0, 70.0, 104.0, 120.0, 136.0]
    for baseline, percent in [(25.0, "50%"), (91.0, "100%")]:
        text(4, baseline, f"{percent} capacity", 9.5, 700)
    text(overclaim_column, 25, "O (%)", 8.5, anchor="middle", color=MUTED)
    # Separate capacities with whitespace and a restrained rule, not panel boxes.
    items.append(f'<path d="M4 80.5 H{W - 10:.6f}" stroke="#E8EBEE" '
                 'stroke-width="0.4" fill="none"/>')
    for cell, cy in zip(cells, centers):
        text(bar_left - 9, cy + 3, cell["display"], 9, anchor="end")
        items.append(f'<g data-method="{cell["method"]}" '
                     f'data-capacity="{cell["budget_fraction"]}">')
        left = bar_left
        for endpoint in ("supported", "overclaim", "abstain"):
            fraction = cell[endpoint]
            width = fraction * bar_width
            # Retain all three exact components in the vector geometry, even
            # zero-width O segments. Only S is labelled inside the bars; O has
            # a common external column so narrow and zero segments stay clear.
            rect(left, cy - bar_height / 2, width, bar_height, COLORS[endpoint],
                 endpoint=endpoint, rate=fraction)
            if endpoint == "supported":
                text(left + width / 2, cy + 3, f"{fraction * 100:.1f}", 9,
                     weight=700, anchor="middle")
            left += width
        items.append('</g>')
        overclaim_label = f'{cell["overclaim"] * 100:.1f}' if cell["overclaim"] else "0"
        text(overclaim_column, cy + 3, overclaim_label, 8.5, anchor="middle", color=MUTED)
        require(math.isclose(left, bar_right, abs_tol=1e-8), "Stack does not fill 100%")
    # Tick labels use a percentage sign, so every in-bar value has a clear unit.
    for percent in (0, 25, 50, 75, 100):
        x = bar_left + bar_width * percent / 100
        items.append(f'<path d="M{x:.6f} 146 V149" stroke="#CCD2D9" '
                     'stroke-width="0.5" fill="none"/>')
        text(x, 158, f"{percent}%", 8.5, anchor="middle", color=MUTED)
    items.append('</svg>')
    return "\n".join(items) + "\n", inventory


def generate(output_dir: Path, qa_dir: Path | None = None) -> list[Path]:
    cells, provenance = load_verified_cells()
    svg, text_inventory = render_svg(cells)
    renderer = shutil.which(os.environ.get("RSVG_CONVERT", "rsvg-convert"))
    if renderer is None:
        raise RuntimeError("General-selector figure requires rsvg-convert")
    output_dir.mkdir(parents=True, exist_ok=True)
    svg_path = output_dir / "general_selector.svg"
    pdf_path = output_dir / "general_selector.pdf"
    png_path = output_dir / "general_selector.png"
    svg_path.write_text(svg)
    ET.parse(svg_path)
    env = os.environ.copy()
    env.setdefault("SOURCE_DATE_EPOCH", "946684800")
    subprocess.run([renderer, "-f", "pdf", "-o", str(pdf_path), str(svg_path)], check=True, env=env)
    subprocess.run([renderer, "-w", "1852", "-o", str(png_path), str(svg_path)], check=True, env=env)
    if qa_dir is not None:
        qa_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([renderer, "-w", "926", "-o", str(qa_dir / "general_selector-paper-scale.png"),
                        str(svg_path)], check=True, env=env)
        report = {"width_mm": WIDTH_MM, "height_mm": H / 72 * 25.4,
                  "minimum_font_size_pt": min(t["font_size_pt"] for t in text_inventory),
                  "expected_latex_width": "0.98\\textwidth (=156.8 mm)",
                  "embedded_manuscript_qa": "pending integration by manuscript editor",
                  "palette": COLORS, "bar_height_pt": 11,
                  "numeric_labels": "S inside each green segment; all O values in an external O (%) column",
                  "all_three_endpoint_geometries_preserved": True,
                  "text_inventory": text_inventory, "provenance": provenance}
        (qa_dir / "figure_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return [svg_path, pdf_path, png_path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/figures")
    parser.add_argument("--qa-dir", type=Path)
    args = parser.parse_args()
    for path in generate(args.output_dir, args.qa_dir):
        print(path)


if __name__ == "__main__":
    main()
