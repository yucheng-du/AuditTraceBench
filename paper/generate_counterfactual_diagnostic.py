#!/usr/bin/env python3
"""Generate the bounded counterfactual model-auditor diagnostic (Figure 4)."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = (
    REPO_ROOT
    / "artifacts"
    / "scenario_first_counterfactual"
    / "model_auditor_sample_v0.1"
    / "scores"
    / "codex_gpt-5.6-sol_ultra_r02_score.json"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "figures"

EXPECTED_SCHEMA = "scenario_first.counterfactual.model_auditor.score_report.v0.2"
MIN_FONT_SIZE = 7.0

# Okabe-Ito accents, with neutral supporting colors.
SUPPORTED = "#0072B2"
OVERCLAIM = "#D55E00"
INK = "#202124"
MUTED = "#5F6368"
GRID = "#D9DEE3"
RULE = "#B7C0C7"
BADGE_BG = "#EAF3F8"


@dataclass(frozen=True)
class Estimate:
    estimate: float
    lower: float
    upper: float
    n_clusters: int

    @property
    def xerr(self) -> list[list[float]]:
        return [
            [self.estimate - self.lower],
            [self.upper - self.estimate],
        ]

    def display(self) -> str:
        return f"{self.estimate:.3f} [{self.lower:.3f}, {self.upper:.3f}]"


def load_report(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        report = json.load(handle)

    if report.get("schema_version") != EXPECTED_SCHEMA:
        raise ValueError(
            f"unexpected score schema: {report.get('schema_version')!r}"
        )
    if report.get("status") != "complete_scored":
        raise ValueError(f"score artifact is not complete: {report.get('status')!r}")
    validate_release_contract(report)
    return report


def validate_release_contract(report: dict[str, Any]) -> None:
    counting = report.get("counting_contract")
    gate = report.get("private_truth_gate")
    provenance = report.get("source_private_provenance")
    limitations = report.get("limitations")
    if not isinstance(counting, dict) or not isinstance(gate, dict):
        raise ValueError("score artifact is missing its counting or frozen-run contract")
    if not isinstance(provenance, dict) or not isinstance(limitations, list):
        raise ValueError("score artifact is missing its truth or limitation contract")

    n_packets = counting.get("n_packets")
    if (
        not isinstance(n_packets, int)
        or gate.get("required_model_calls_completed") != n_packets
        or gate.get("observed_model_calls_completed") != n_packets
    ):
        raise ValueError("artifact does not establish one completed frozen response per packet")
    if report.get("external_model_called_by_scorer") is not False:
        raise ValueError("score artifact does not preserve frozen model outputs")
    if provenance.get("ground_truth_status") != (
        "checker_compiled_cross_check_not_independent_ground_truth"
    ):
        raise ValueError("artifact does not establish checker-compiled truth")

    required_limitations = {
        "Only the materialized FullTrace view is evaluated.",
        (
            "Cluster bootstrap conditions on one frozen response per packet and does not "
            "estimate model-sampling variance."
        ),
    }
    if not required_limitations.issubset(set(limitations)):
        raise ValueError("artifact does not establish the frozen FullTrace-only design")


def extract_estimate(section: dict[str, Any], metric: str) -> Estimate:
    interval = section["cluster_bootstrap_intervals"][metric]
    point = float(section["point_estimates"][metric])
    estimate = float(interval["estimate"])
    lower = float(interval["lower"])
    upper = float(interval["upper"])

    if abs(point - estimate) > 1e-12:
        raise ValueError(f"point and interval estimates disagree for {metric}")
    if interval.get("confidence") != 0.95:
        raise ValueError(f"{metric} does not report a 95% interval")
    if interval.get("estimand") != "cluster_macro":
        raise ValueError(f"{metric} is not a cluster-macro estimand")
    if not 0.0 <= lower <= estimate <= upper <= 1.0:
        raise ValueError(f"invalid bounded interval for {metric}")

    return Estimate(
        estimate=estimate,
        lower=lower,
        upper=upper,
        n_clusters=int(interval["n_clusters"]),
    )


def validate_counting_contract(
    report: dict[str, Any], estimates: list[Estimate]
) -> tuple[int, int, int]:
    uncertainty = report["uncertainty"]
    counting = report["counting_contract"]
    n_clusters = int(counting["n_independence_clusters"])
    n_packets = int(counting["n_packets"])
    n_resamples = int(uncertainty["n_resamples"])

    if uncertainty.get("confidence") != 0.95:
        raise ValueError("artifact-level uncertainty is not 95%")
    if uncertainty.get("method") != "percentile bootstrap of whole natural clusters":
        raise ValueError("unexpected interval method")
    if not counting.get("packets_are_not_n"):
        raise ValueError("artifact does not preserve the cluster counting contract")
    if any(item.n_clusters != n_clusters for item in estimates):
        raise ValueError("metric intervals disagree on the cluster count")
    return n_clusters, n_packets, n_resamples


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 7.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 7.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
            "savefig.facecolor": "white",
            "savefig.transparent": False,
        }
    )


def style_rate_axis(ax: mpl.axes.Axes, *, draw_row_separator: bool = True) -> None:
    ax.set_xlim(0.0, 1.95)
    ax.set_ylim(-0.50, 1.55)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xticklabels(["0", ".25", ".50", ".75", "1.0"])
    ax.grid(axis="x", color=GRID, linewidth=0.65, zorder=0)
    ax.tick_params(axis="x", colors=MUTED, length=0, pad=4)
    ax.tick_params(axis="y", colors=INK, length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.axvline(1.035, color=RULE, linewidth=0.65, zorder=0)
    if draw_row_separator:
        ax.hlines(0.50, 0.0, 1.0, color=GRID, linewidth=0.65, zorder=0)
    ax.xaxis.set_label_coords(0.257, -0.13)
    ax.set_xlabel("Rate", color=MUTED)


def draw_interval(
    ax: mpl.axes.Axes,
    estimate: Estimate,
    y: float,
    *,
    color: str,
    marker: str,
) -> None:
    ax.errorbar(
        estimate.estimate,
        y,
        xerr=estimate.xerr,
        fmt=marker,
        color=color,
        ecolor=color,
        markerfacecolor=color,
        markeredgecolor="white",
        markeredgewidth=0.75,
        markersize=6.1,
        elinewidth=1.45,
        capsize=3.0,
        capthick=1.15,
        zorder=3,
    )
    ax.text(
        1.07,
        y,
        estimate.display(),
        ha="left",
        va="center",
        fontsize=7.0,
        color=INK,
        clip_on=False,
    )


def validate_complementary_pair(
    robustness: Estimate, any_overclaim: Estimate
) -> None:
    """Require the redundant pair-level metric to be an exact complement."""

    values = (
        robustness.estimate + any_overclaim.estimate,
        robustness.lower + any_overclaim.upper,
        robustness.upper + any_overclaim.lower,
    )
    if robustness.n_clusters != any_overclaim.n_clusters or any(
        abs(value - 1.0) > 1e-12 for value in values
    ):
        raise ValueError(
            "paired any-overclaim is not the exact complement of paired robustness"
        )


def validate_typography_and_bounds(fig: mpl.figure.Figure) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    figure_box = fig.bbox

    for artist in fig.findobj(mpl.text.Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        if artist.get_fontsize() + 1e-9 < MIN_FONT_SIZE:
            raise ValueError(
                f"text below {MIN_FONT_SIZE:g} pt: {artist.get_text()!r}"
            )
        box = artist.get_window_extent(renderer=renderer)
        tolerance = 1.0
        if (
            box.x0 < figure_box.x0 - tolerance
            or box.y0 < figure_box.y0 - tolerance
            or box.x1 > figure_box.x1 + tolerance
            or box.y1 > figure_box.y1 + tolerance
        ):
            raise ValueError(f"text falls outside the figure: {artist.get_text()!r}")


def generate(report: dict[str, Any], output_dir: Path) -> list[Path]:
    packet = {
        "supported": {
            variant: extract_estimate(
                report["by_variant"][variant], "supported_answer_rate"
            )
            for variant in ("natural", "intervention")
        },
        "overclaim": {
            variant: extract_estimate(
                report["by_variant"][variant], "overclaim_rate_all"
            )
            for variant in ("natural", "intervention")
        },
    }
    paired = {
        "robustness": extract_estimate(report["paired"], "paired_robustness_rate"),
        "overclaim": extract_estimate(
            report["paired"], "paired_any_overclaim_rate"
        ),
    }
    validate_complementary_pair(paired["robustness"], paired["overclaim"])
    all_estimates = [
        packet[metric][variant]
        for metric in ("supported", "overclaim")
        for variant in ("natural", "intervention")
    ] + list(paired.values())
    n_clusters, n_packets, n_resamples = validate_counting_contract(
        report, all_estimates
    )

    configure_matplotlib()
    fig = plt.figure(figsize=(7.0, 3.45), facecolor="white")
    grid = fig.add_gridspec(
        1,
        2,
        left=0.125,
        right=0.985,
        bottom=0.285,
        top=0.710,
        wspace=0.49,
        width_ratios=(1.08, 1.0),
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])

    fig.text(
        0.018,
        0.938,
        "bounded diagnostic",
        ha="left",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=SUPPORTED,
        bbox={
            "boxstyle": "square,pad=0.24",
            "facecolor": BADGE_BG,
            "edgecolor": SUPPORTED,
            "linewidth": 0.65,
        },
    )
    fig.text(
        0.202,
        0.938,
        f"Model-auditor rates on {n_clusters} frozen FullTrace pairs",
        ha="left",
        va="center",
        fontsize=11.2,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.018,
        0.865,
        "Descriptive cluster estimates with reported 95% intervals",
        ha="left",
        va="center",
        fontsize=8.0,
        color=MUTED,
    )
    fig.add_artist(
        Line2D(
            [0.018, 0.985],
            [0.824, 0.824],
            transform=fig.transFigure,
            color=RULE,
            linewidth=0.75,
        )
    )

    style_rate_axis(ax_a)
    style_rate_axis(ax_b, draw_row_separator=False)
    ax_a.set_title("A   Natural and intervention packets", loc="left", pad=10, color=INK)
    ax_b.set_title("B   Pair-level robustness", loc="left", pad=10, color=INK)

    ax_a.set_yticks([1.0, 0.0])
    ax_a.set_yticklabels(["Supported\nanswer", "Overclaim\n(all)"])
    offsets = {"natural": 0.16, "intervention": -0.16}
    markers = {"natural": "o", "intervention": "D"}
    colors = {"supported": SUPPORTED, "overclaim": OVERCLAIM}
    centers = {"supported": 1.0, "overclaim": 0.0}
    for metric in ("supported", "overclaim"):
        for variant in ("natural", "intervention"):
            draw_interval(
                ax_a,
                packet[metric][variant],
                centers[metric] + offsets[variant],
                color=colors[metric],
                marker=markers[variant],
            )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=markers[variant],
            linestyle="none",
            markerfacecolor=INK,
            markeredgecolor="white",
            markeredgewidth=0.7,
            markersize=5.8,
            label=variant.capitalize(),
        )
        for variant in ("natural", "intervention")
    ]
    ax_a.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(-0.01, 1.01),
        ncol=2,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.0,
        borderaxespad=0,
    )

    ax_b.set_yticks([0.50])
    ax_b.set_yticklabels(["Paired\nrobustness"])
    draw_interval(
        ax_b,
        paired["robustness"],
        0.50,
        color=SUPPORTED,
        marker="o",
    )

    fig.add_artist(
        Line2D(
            [0.018, 0.985],
            [0.198, 0.198],
            transform=fig.transFigure,
            color=RULE,
            linewidth=0.75,
        )
    )
    fig.text(
        0.018,
        0.148,
        (
            f"n={n_clusters} natural clusters ({n_packets} packets); percentile "
            f"bootstrap of whole clusters, {n_resamples:,} resamples. One frozen "
            "response per packet."
        ),
        ha="left",
        va="center",
        fontsize=7.0,
        color=MUTED,
    )
    fig.text(
        0.018,
        0.092,
        "Checker-compiled truth; paired any-overclaim is exactly 1 - robustness here (appendix).",
        ha="left",
        va="center",
        fontsize=7.0,
        color=MUTED,
    )
    fig.text(
        0.018,
        0.038,
        "Descriptive only: no causal or natural-prevalence estimand.",
        ha="left",
        va="center",
        fontsize=7.0,
        color=MUTED,
    )

    validate_typography_and_bounds(fig)

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        output_dir / "counterfactual_diagnostic.pdf",
        output_dir / "counterfactual_diagnostic.png",
    ]
    fig.savefig(
        paths[0],
        metadata={
            "Title": "Bounded counterfactual model-auditor diagnostic",
            "Subject": "Descriptive rates and cluster-bootstrap intervals",
            "Creator": Path(__file__).name,
        },
    )
    fig.savefig(
        paths[1],
        dpi=360,
        metadata={"Software": Path(__file__).name},
    )
    plt.close(fig)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    report = load_report(args.artifact.resolve())
    for path in generate(report, args.output_dir.resolve()):
        print(path)


if __name__ == "__main__":
    main()
