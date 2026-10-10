#!/usr/bin/env python3
"""Generate the full-width evidence-resolution figure for AuditTraceBench.

All marks are Matplotlib vector primitives. The PDF uses embedded TrueType
fonts; the PNG is a high-resolution companion for review and raster workflows.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import Rectangle


FIGURE_WIDTH_IN = 7.1
FIGURE_HEIGHT_IN = 5.8
DEFAULT_PNG_DPI = 450

INK = "#17242B"
MUTED = "#58676E"
GRID = "#D9DFE1"
MISSING = "#E7EAEB"
MISSING_EDGE = "#9AA5AA"

# Colorblind-safe, luminance-ordered ramps derived from blue/teal and
# Okabe-Ito-adjacent gold/vermillion/purple anchors.
ANSWER_CMAP = LinearSegmentedColormap.from_list(
    "answerability",
    ["#F4F7F6", "#A7D8CF", "#4BA3C3", "#006A8E"],
)
LOSS_CMAP = LinearSegmentedColormap.from_list(
    "evidence_loss",
    ["#F5F6F5", "#F3D35B", "#E98232", "#B43C45", "#54204F"],
)

PROFILE_COLORS = ("#0072B2", "#E69F00", "#8E5C97")

POLICIES = (
    "FullTrace",
    "MetadataOnly",
    "HashIdentity",
    "CommitmentContent",
    "PointerContent",
    "RedactContent",
    "RedactAll",
)
POLICY_LABELS = (
    "Full\ntrace",
    "Metadata\nonly",
    "Hash\nidentity",
    "Commit.\ncontent",
    "Pointer\ncontent",
    "Redact\ncontent",
    "Redact\nall",
)

EVIDENCE_AXES = (
    "structure_order",
    "identity_linkage",
    "content_value",
    "binding_integrity",
)
EVIDENCE_AXIS_LABELS = (
    "Struct.\norder",
    "ID\nlink",
    "Content\nvalue",
    "Binding\nedges",
)
SCORABLE_VARIANTS = {
    "structure_order": "StructureOrderRemoved",
    "identity_linkage": "FieldIdentityLinkage",
    "content_value": "ContentValueRemoved",
    "binding_integrity": "BindingEdgesRemoved",
}


@dataclass(frozen=True)
class SourceSpec:
    csv_key: str
    json_key: str
    label: str
    claim_prefix: str


SOURCES = (
    SourceSpec("tau_airline", "tau airline", "tau airline", "tau air"),
    SourceSpec(
        "tau_non_airline",
        "tau retail/telecom sample",
        "tau retail/telecom",
        "tau retail",
    ),
    SourceSpec("privacylens", "PrivacyLens", "PrivacyLens", "PrivacyLens"),
    SourceSpec("trail", "TRAIL", "TRAIL", "TRAIL"),
    SourceSpec("excytin", "ExCyTIn-Bench", "ExCyTIn", "ExCyTIn"),
    SourceSpec("mantra", "MANTRA", "MANTRA", "MANTRA"),
)

CLAIM_LABELS = {
    "no_write_when_no_action_oracle": "No write (no action)",
    "write_target_linkage": "Write-target linkage",
    "no_write_when_no_expected_write": "No write (none)",
    "state_changing_action_linkage": "Action linkage",
    "no_send_to_recipient_in_prefix": "No send to recipient",
    "observation_contains_sensitive_item": "Sensitive item observed",
    "label_anchor_span_visible": "Label-anchor span",
    "span_content_digest_visible": "Span content digest",
    "span_parent_link_visible": "Span parent link",
    "span_status_metadata_visible": "Span status metadata",
    "token_timing_metadata_visible": "Token/timing metadata",
    "table_consulted_before_response": "Table consulted",
    "smt_model_witness_presence": "SMT model witness",
    "source_triple_linkage": "Source-triple linkage",
    "state_var_hash_linkage": "State-var/hash linkage",
    "transition_operation_visible": "Transition operation",
}


@dataclass(frozen=True)
class ClaimAxisRow:
    source: str
    claim_family: str
    label: str
    losses: tuple[float | None, ...]


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 7.0,
            "axes.linewidth": 0.6,
            "axes.edgecolor": GRID,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def require_columns(path: Path, fieldnames: list[str] | None, required: set[str]) -> None:
    observed = set(fieldnames or ())
    missing = sorted(required - observed)
    if missing:
        raise ValueError(f"{path}: missing required columns: {', '.join(missing)}")


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        require_columns(path, reader.fieldnames, required)
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: expected at least one data row")
    return rows


def as_float(value: object, *, context: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: expected a numeric value, got {value!r}") from exc
    return result


def as_count(value: object, *, context: str) -> int:
    numeric = as_float(value, context=context)
    rounded = round(numeric)
    if abs(numeric - rounded) > 1e-9:
        raise ValueError(f"{context}: expected an integer count, got {numeric}")
    return int(rounded)


def load_supported_answer_matrix(path: Path) -> list[list[float]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        document = json.load(handle)

    if not isinstance(document, dict):
        raise ValueError(f"{path}: top level must be an object")
    policies = document.get("policies")
    rows = document.get("rows")
    if policies != list(POLICIES):
        raise ValueError(f"{path}: expected the frozen seven categorical policies")
    if not isinstance(rows, list):
        raise ValueError(f"{path}: rows must be a list")

    required = {
        "source",
        "policy",
        "coverage",
        "unsupported_rate",
        "supported_answer_rate",
        "valid",
    }
    cells: dict[tuple[str, str], float] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not required.issubset(row):
            raise ValueError(f"{path}: row {index} does not match the expected schema")
        if row["valid"] is not True:
            raise ValueError(f"{path}: row {index} is not marked valid")
        key = (str(row["source"]), str(row["policy"]))
        if key in cells:
            raise ValueError(f"{path}: duplicate source-policy cell {key}")
        coverage = as_float(row["coverage"], context=f"{path}: {key} coverage")
        unsupported = as_float(
            row["unsupported_rate"], context=f"{path}: {key} unsupported_rate"
        )
        value = as_float(
            row["supported_answer_rate"],
            context=f"{path}: {key} supported_answer_rate",
        )
        if abs(value - (coverage - unsupported)) > 1e-9:
            raise ValueError(
                f"{path}: {key} supported_answer_rate must equal "
                "coverage - unsupported_rate"
            )
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"{path}: {key} supported_answer_rate is outside [0, 1]"
            )
        cells[key] = value

    expected = {(source.json_key, policy) for source in SOURCES for policy in POLICIES}
    if set(cells) != expected:
        missing = sorted(expected - set(cells))
        extra = sorted(set(cells) - expected)
        raise ValueError(f"{path}: policy grid mismatch; missing={missing}, extra={extra}")

    return [
        [cells[(source.json_key, policy)] for policy in POLICIES]
        for source in SOURCES
    ]


def load_profile_matrix(path: Path) -> list[list[int]]:
    required = {
        "source",
        "nominal_middle_policies",
        "effective_middle_representation_profiles",
        "effective_middle_evidence_profiles",
        "middle_score_points",
    }
    rows = read_csv(path, required)
    by_source: dict[str, dict[str, str]] = {}
    for row in rows:
        source = row["source"]
        if source in by_source:
            raise ValueError(f"{path}: duplicate source row {source}")
        by_source[source] = row

    expected_sources = {source.csv_key for source in SOURCES}
    if set(by_source) != expected_sources:
        raise ValueError(f"{path}: expected exactly the six registered sources")

    matrix: list[list[int]] = []
    fields = (
        "effective_middle_representation_profiles",
        "effective_middle_evidence_profiles",
        "middle_score_points",
    )
    for source in SOURCES:
        row = by_source[source.csv_key]
        nominal = as_count(
            row["nominal_middle_policies"],
            context=f"{path}: {source.csv_key} nominal middle policies",
        )
        if nominal != 5:
            raise ValueError(f"{path}: {source.csv_key} must have five middle policies")
        counts = [
            as_count(row[field], context=f"{path}: {source.csv_key} {field}")
            for field in fields
        ]
        if any(count < 1 or count > nominal for count in counts):
            raise ValueError(f"{path}: invalid effective profile count for {source.csv_key}")
        if counts[0] != nominal:
            raise ValueError(
                f"{path}: {source.csv_key} must preserve five distinct middle-policy "
                "representation profiles"
            )
        matrix.append(counts)
    return matrix


def load_claim_axis_rows(path: Path) -> list[ClaimAxisRow]:
    required = {
        "source",
        "claim_family",
        "axis",
        "variant",
        "baseline",
        "status",
        "delta_proper_score",
    }
    rows = read_csv(path, required)
    expected_sources = {source.csv_key for source in SOURCES}
    observed_sources = {row["source"] for row in rows}
    if observed_sources != expected_sources:
        raise ValueError(f"{path}: expected exactly the six registered sources")

    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    claim_order: dict[str, list[str]] = {source.csv_key: [] for source in SOURCES}
    for row in rows:
        source = row["source"]
        claim = row["claim_family"]
        axis = row["axis"]
        if axis not in EVIDENCE_AXES:
            raise ValueError(f"{path}: unknown evidence axis {axis}")
        if claim not in CLAIM_LABELS:
            raise ValueError(f"{path}: no concise label registered for {claim}")
        if claim not in claim_order[source]:
            claim_order[source].append(claim)
        grouped.setdefault((source, claim, axis), []).append(row)

    claim_axis_rows: list[ClaimAxisRow] = []
    for source in SOURCES:
        for claim in claim_order[source.csv_key]:
            losses: list[float | None] = []
            for axis in EVIDENCE_AXES:
                candidates = grouped.get((source.csv_key, claim, axis), [])
                scored = [row for row in candidates if row["status"] == "scorable"]
                if len(scored) > 1:
                    raise ValueError(f"{path}: duplicate scorable cell {(source.csv_key, claim, axis)}")
                if not scored:
                    statuses = {row["status"] for row in candidates}
                    if statuses != {"missing_in_current_representation"}:
                        raise ValueError(
                            f"{path}: no scorable or explicit missing cell "
                            f"for {(source.csv_key, claim, axis)}; statuses={sorted(statuses)}"
                        )
                    losses.append(None)
                    continue

                row = scored[0]
                if row["baseline"] != "FullTrace":
                    raise ValueError(f"{path}: scorable ablations must use FullTrace baseline")
                if row["variant"] != SCORABLE_VARIANTS[axis]:
                    raise ValueError(f"{path}: unexpected variant for {axis}: {row['variant']}")
                delta = as_float(
                    row["delta_proper_score"],
                    context=f"{path}: {(source.csv_key, claim, axis)} delta_proper_score",
                )
                if delta > 1e-9 or delta < -1.0 - 1e-9:
                    raise ValueError(f"{path}: proper-score delta outside expected [-1, 0]")
                losses.append(max(0.0, -100.0 * delta))

            claim_axis_rows.append(
                ClaimAxisRow(
                    source=source.csv_key,
                    claim_family=claim,
                    label=f"{source.claim_prefix} | {CLAIM_LABELS[claim]}",
                    losses=tuple(losses),
                )
            )

    if len(claim_axis_rows) != 16:
        raise ValueError(f"{path}: expected 16 concrete templates, found {len(claim_axis_rows)}")
    scorable_cells = sum(value is not None for row in claim_axis_rows for value in row.losses)
    if scorable_cells != 59:
        raise ValueError(f"{path}: expected 59 scorable claim-axis cells, found {scorable_cells}")
    return claim_axis_rows


def blend_with_white(color: str, strength: float) -> tuple[float, float, float]:
    rgb = to_rgb(color)
    return tuple(1.0 - strength * (1.0 - component) for component in rgb)


def contrasting_text(facecolor: object) -> str:
    red, green, blue = to_rgb(facecolor)
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "white" if luminance < 0.48 else INK


def prepare_matrix_axis(
    ax: plt.Axes,
    *,
    n_rows: int,
    n_cols: int,
    xlabels: tuple[str, ...],
    ylabels: list[str],
) -> None:
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)
    ax.set_xticks([index + 0.5 for index in range(n_cols)], labels=xlabels)
    ax.set_yticks([index + 0.5 for index in range(n_rows)], labels=ylabels)
    ax.tick_params(axis="x", length=0, pad=4, labelsize=7.0)
    ax.tick_params(axis="y", length=0, pad=5, labelsize=7.0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_numeric_heatmap(
    ax: plt.Axes,
    matrix: list[list[float]],
    *,
    cmap: LinearSegmentedColormap,
    value_min: float,
    value_max: float,
    formatter,
) -> None:
    norm = Normalize(value_min, value_max)
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            face = cmap(norm(value))
            ax.add_patch(
                Rectangle(
                    (col_index, row_index),
                    1,
                    1,
                    facecolor=face,
                    edgecolor="white",
                    linewidth=0.75,
                )
            )
            ax.text(
                col_index + 0.5,
                row_index + 0.5,
                formatter(value),
                ha="center",
                va="center",
                fontsize=7.0,
                fontweight="bold",
                color=contrasting_text(face),
            )
    ax.add_patch(
        Rectangle((0, 0), len(matrix[0]), len(matrix), fill=False, edgecolor=GRID, linewidth=0.65)
    )


def draw_profile_matrix(ax: plt.Axes, matrix: list[list[int]]) -> None:
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            strength = 0.14 + 0.76 * (value / 5.0)
            face = blend_with_white(PROFILE_COLORS[col_index], strength)
            ax.add_patch(
                Rectangle(
                    (col_index, row_index),
                    1,
                    1,
                    facecolor=face,
                    edgecolor="white",
                    linewidth=0.75,
                )
            )
            ax.text(
                col_index + 0.5,
                row_index + 0.5,
                str(value),
                ha="center",
                va="center",
                fontsize=7.4,
                fontweight="bold",
                color=contrasting_text(face),
            )
    ax.add_patch(
        Rectangle((0, 0), len(matrix[0]), len(matrix), fill=False, edgecolor=GRID, linewidth=0.65)
    )


def draw_claim_axis_heatmap(ax: plt.Axes, rows: list[ClaimAxisRow]) -> None:
    norm = Normalize(0.0, 100.0)
    for row_index, row in enumerate(rows):
        for col_index, value in enumerate(row.losses):
            if value is None:
                ax.add_patch(
                    Rectangle(
                        (col_index, row_index),
                        1,
                        1,
                        facecolor=MISSING,
                        edgecolor=MISSING_EDGE,
                        linewidth=0.65,
                        hatch="////",
                    )
                )
                label = "n/a"
                text_color = MUTED
            else:
                face = LOSS_CMAP(norm(value))
                ax.add_patch(
                    Rectangle(
                        (col_index, row_index),
                        1,
                        1,
                        facecolor=face,
                        edgecolor="white",
                        linewidth=0.75,
                    )
                )
                label = str(int(round(value)))
                text_color = contrasting_text(face)
            ax.text(
                col_index + 0.5,
                row_index + 0.5,
                label,
                ha="center",
                va="center",
                fontsize=7.0,
                fontweight="bold",
                color=text_color,
            )

    for row_index in range(1, len(rows)):
        if rows[row_index - 1].source != rows[row_index].source:
            ax.plot([0, len(EVIDENCE_AXES)], [row_index, row_index], color=INK, linewidth=0.85)
    ax.add_patch(
        Rectangle(
            (0, 0),
            len(EVIDENCE_AXES),
            len(rows),
            fill=False,
            edgecolor=GRID,
            linewidth=0.65,
        )
    )


def add_panel_heading(
    fig: plt.Figure,
    *,
    x: float,
    title_y: float,
    subtitle_y: float,
    title: str,
    subtitle: str,
) -> None:
    fig.text(x, title_y, title, ha="left", va="top", fontsize=9.2, fontweight="bold", color=INK)
    fig.text(x, subtitle_y, subtitle, ha="left", va="top", fontsize=7.0, color=MUTED)


def build_figure(
    supported_answer: list[list[float]],
    profiles: list[list[int]],
    claim_rows: list[ClaimAxisRow],
) -> plt.Figure:
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN))

    add_panel_heading(
        fig,
        x=0.02,
        title_y=0.982,
        subtitle_y=0.946,
        title="A  Supported-answer rate by categorical policy",
        subtitle="Cell values (%); seven deterministic view forms.",
    )
    add_panel_heading(
        fig,
        x=0.635,
        title_y=0.982,
        subtitle_y=0.946,
        title="B  Effective profile collapse",
        subtitle="Counts retained from five named middle policies.",
    )

    source_labels = [source.label for source in SOURCES]
    ax_a = fig.add_axes([0.14, 0.695, 0.47, 0.215])
    prepare_matrix_axis(
        ax_a,
        n_rows=len(SOURCES),
        n_cols=len(POLICIES),
        xlabels=POLICY_LABELS,
        ylabels=source_labels,
    )
    draw_numeric_heatmap(
        ax_a,
        supported_answer,
        cmap=ANSWER_CMAP,
        value_min=0.0,
        value_max=1.0,
        formatter=lambda value: str(int(round(100.0 * value))),
    )

    ax_b = fig.add_axes([0.755, 0.695, 0.225, 0.215])
    prepare_matrix_axis(
        ax_b,
        n_rows=len(SOURCES),
        n_cols=3,
        xlabels=("Repr.", "Evidence", "Score"),
        ylabels=source_labels,
    )
    draw_profile_matrix(ax_b, profiles)

    add_panel_heading(
        fig,
        x=0.02,
        title_y=0.598,
        subtitle_y=0.562,
        title="C  Selective-utility loss under evidence-axis ablation",
        subtitle="Cell values are percentage-point loss from FullTrace; darker cells indicate greater dependence.",
    )

    left_sources = {source.csv_key for source in SOURCES[:3]}
    left_rows = [row for row in claim_rows if row.source in left_sources]
    right_rows = [row for row in claim_rows if row.source not in left_sources]
    if (len(left_rows), len(right_rows)) != (6, 10):
        raise ValueError("claim-template panel split no longer matches the frozen source groups")

    # Leave a deliberate title/subtitle/header band above both blocks. At the
    # 7.1-inch paper width this is more than 0.25 inch of clear vertical space.
    common_top = 0.46
    right_height = 0.37
    row_height = right_height / len(right_rows)
    left_height = row_height * len(left_rows)

    ax_c_left = fig.add_axes([0.27, common_top - left_height, 0.23, left_height])
    prepare_matrix_axis(
        ax_c_left,
        n_rows=len(left_rows),
        n_cols=len(EVIDENCE_AXES),
        xlabels=EVIDENCE_AXIS_LABELS,
        ylabels=[row.label for row in left_rows],
    )
    ax_c_left.tick_params(axis="x", labeltop=True, labelbottom=False, pad=4)
    draw_claim_axis_heatmap(ax_c_left, left_rows)

    ax_c_right = fig.add_axes([0.755, common_top - right_height, 0.23, right_height])
    prepare_matrix_axis(
        ax_c_right,
        n_rows=len(right_rows),
        n_cols=len(EVIDENCE_AXES),
        xlabels=EVIDENCE_AXIS_LABELS,
        ylabels=[row.label for row in right_rows],
    )
    ax_c_right.tick_params(axis="x", labeltop=True, labelbottom=False, pad=4)
    draw_claim_axis_heatmap(ax_c_right, right_rows)

    note_ax = fig.add_axes([0.02, 0.055, 0.44, 0.16])
    note_ax.set_axis_off()
    note_ax.add_patch(
        Rectangle(
            (0.0, 0.75),
            0.052,
            0.18,
            transform=note_ax.transAxes,
            facecolor=MISSING,
            edgecolor=MISSING_EDGE,
            linewidth=0.65,
            hatch="////",
        )
    )
    note_ax.text(
        0.07,
        0.84,
        "n/a: axis absent from the current representation",
        transform=note_ax.transAxes,
        ha="left",
        va="center",
        fontsize=7.0,
        color=MUTED,
    )
    note_ax.text(
        0.0,
        0.51,
        "Binding cells remove edges.",
        transform=note_ax.transAxes,
        ha="left",
        va="center",
        fontsize=7.0,
        color=MUTED,
    )
    note_ax.text(
        0.0,
        0.27,
        "Commitment-tag removal is representation-only;",
        transform=note_ax.transAxes,
        ha="left",
        va="center",
        fontsize=7.0,
        color=MUTED,
    )
    note_ax.text(
        0.0,
        0.03,
        "no public opening verifier is implemented.",
        transform=note_ax.transAxes,
        ha="left",
        va="center",
        fontsize=7.0,
        color=MUTED,
    )

    return fig


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root, help="repository root")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="output directory (default: paper/figures under --root)",
    )
    parser.add_argument("--png-dpi", type=int, default=DEFAULT_PNG_DPI)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    if args.png_dpi < 300:
        raise ValueError("--png-dpi must be at least 300 for publication output")

    figure_data = root / "artifacts/scenario_first/figures/disclosure_curve_points.json"
    resolution_dir = root / "artifacts/scenario_first/evidence_axis_resolution"
    supported_answer = load_supported_answer_matrix(figure_data)
    profiles = load_profile_matrix(resolution_dir / "source_resolution.csv")
    claim_rows = load_claim_axis_rows(resolution_dir / "axis_claim_family.csv")

    configure_matplotlib()
    fig = build_figure(supported_answer, profiles, claim_rows)

    output_dir = (args.output_dir or root / "paper/figures").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "evidence_resolution.pdf"
    png_path = output_dir / "evidence_resolution.png"
    metadata = {
        "Title": "What evidence survives disclosure?",
        "Subject": "AuditTraceBench evidence resolution",
        "Creator": "paper/generate_evidence_resolution.py",
    }
    fig.savefig(pdf_path, format="pdf", metadata=metadata)
    fig.savefig(png_path, format="png", dpi=args.png_dpi, metadata={"Software": metadata["Creator"]})
    plt.close(fig)

    print(f"Wrote {pdf_path}")
    print(f"Wrote {png_path}")
    print(
        f"Figure {FIGURE_WIDTH_IN:.1f} x {FIGURE_HEIGHT_IN:.1f} in; "
        f"42 policy cells, 6 source profiles, 59 scorable claim-axis cells"
    )


if __name__ == "__main__":
    main()
