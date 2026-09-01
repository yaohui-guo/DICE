#!/usr/bin/env python3
"""Create an enrichment bubble plot from a transparent term-selection table.

The enrichment-results table must contain ``library``, ``term``,
``odds_ratio``, ``adjusted_p_value``, and ``overlap_count``. The term manifest
must contain ``category``, ``library``, ``term``, and ``display_term``; an
optional ``order`` column controls plotting order. Keeping term selection in a
separate table makes the biological grouping and displayed subset explicit.

Example:
    python analysis/enrichment_bubble_plot.py \
        --results /path/to/enrichment_results.tsv \
        --terms /path/to/selected_terms.tsv \
        --output analysis_results/enrichment_bubble.png

Example term manifest:
    category\tlibrary\tterm\tdisplay_term\torder
    RNA processing\tGO_Biological_Process\tmRNA processing\tmRNA processing\t1
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


def infer_separator(path: Path) -> str:
    return "\t" if any(suffix in {".tsv", ".txt"} for suffix in path.suffixes) else ","


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=infer_separator(path))


def require_columns(table: pd.DataFrame, columns: set[str], table_name: str) -> None:
    missing = columns - set(table.columns)
    if missing:
        raise ValueError(f"{table_name} is missing columns: {sorted(missing)}")


def select_terms(results: pd.DataFrame, terms: pd.DataFrame) -> pd.DataFrame:
    require_columns(
        results,
        {"library", "term", "odds_ratio", "adjusted_p_value", "overlap_count"},
        "Enrichment-results table",
    )
    require_columns(
        terms,
        {"category", "library", "term", "display_term"},
        "Term manifest",
    )
    if terms.duplicated(["library", "term"]).any():
        duplicates = terms.loc[
            terms.duplicated(["library", "term"], keep=False), ["library", "term"]
        ]
        raise ValueError(
            "Each selected library/term pair must be unique:\n"
            + duplicates.to_string(index=False)
        )

    selected_rows = []
    for manifest_index, term_specification in terms.reset_index(drop=True).iterrows():
        matches = results[
            (results["library"].astype(str) == str(term_specification["library"]))
            & (results["term"].astype(str) == str(term_specification["term"]))
        ]
        if len(matches) != 1:
            raise ValueError(
                "Expected exactly one enrichment result for "
                f"{term_specification['library']!r} / {term_specification['term']!r}; "
                f"found {len(matches)}"
            )
        row = matches.iloc[0].copy()
        row["category"] = str(term_specification["category"])
        row["display_term"] = str(term_specification["display_term"])
        row["plot_order"] = (
            term_specification["order"] if "order" in terms.columns else manifest_index
        )
        selected_rows.append(row)

    selected = pd.DataFrame(selected_rows)
    for column in ("odds_ratio", "adjusted_p_value", "overlap_count", "plot_order"):
        selected[column] = pd.to_numeric(selected[column], errors="raise")
    if not np.isfinite(selected[["odds_ratio", "adjusted_p_value", "overlap_count"]]).all().all():
        raise ValueError("Enrichment statistics must be finite")
    if (selected["odds_ratio"] < 0).any():
        raise ValueError("Odds ratios must be nonnegative")
    if ((selected["adjusted_p_value"] <= 0) | (selected["adjusted_p_value"] > 1)).any():
        raise ValueError("Adjusted p-values must be greater than 0 and at most 1")
    if (selected["overlap_count"] < 0).any():
        raise ValueError("Overlap counts must be nonnegative")

    selected = selected.sort_values("plot_order", kind="stable").reset_index(drop=True)
    selected["minus_log10_fdr"] = -np.log10(selected["adjusted_p_value"])
    return selected


def marker_sizes(
    values: np.ndarray,
    reference_minimum: float,
    reference_maximum: float,
    minimum_area: float = 65.0,
    maximum_area: float = 520.0,
) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if reference_maximum <= reference_minimum:
        return np.full(values.shape, (minimum_area + maximum_area) / 2.0)
    scaled = (np.sqrt(values) - np.sqrt(reference_minimum)) / (
        np.sqrt(reference_maximum) - np.sqrt(reference_minimum)
    )
    return minimum_area + np.clip(scaled, 0.0, 1.0) * (maximum_area - minimum_area)


def legend_counts(values: np.ndarray) -> list[int]:
    candidates = np.rint(np.quantile(values, [0.0, 0.5, 1.0])).astype(int).tolist()
    return list(dict.fromkeys(candidates))


def validate_category_blocks(categories: list[str]) -> None:
    for category in dict.fromkeys(categories):
        indices = [index for index, value in enumerate(categories) if value == category]
        if indices[-1] - indices[0] + 1 != len(indices):
            raise ValueError(
                f"Category {category!r} is split into multiple blocks; adjust the order column"
            )


def plot_enrichment(
    selected: pd.DataFrame,
    output_path: Path,
    title: Optional[str],
    wrap_width: int,
    dpi: int,
) -> None:
    categories = selected["category"].astype(str).tolist()
    validate_category_blocks(categories)
    category_order = list(dict.fromkeys(categories))
    category_colors = {
        category: plt.get_cmap("tab10").colors[index % 10]
        for index, category in enumerate(category_order)
    }

    figure_height = max(6.0, 0.52 * len(selected) + 2.3)
    figure, axis = plt.subplots(figsize=(9.6, figure_height))
    y_positions = np.arange(len(selected), dtype=float)[::-1]
    count_values = selected["overlap_count"].to_numpy(float)
    count_minimum = float(count_values.min())
    count_maximum = float(count_values.max())
    sizes = marker_sizes(count_values, count_minimum, count_maximum)

    selected = selected.assign(y=y_positions, marker_size=sizes)
    for category in category_order:
        group = selected[selected["category"] == category]
        lower = float(group["y"].min() - 0.48)
        upper = float(group["y"].max() + 0.48)
        color = category_colors[category]
        axis.axhspan(lower, upper, color=color, alpha=0.055, zorder=0)
        axis.vlines(0, lower + 0.08, upper - 0.08, color=color, linewidth=3.2, zorder=3)

    color_values = selected["minus_log10_fdr"].to_numpy(float)
    color_minimum = float(color_values.min())
    color_maximum = float(color_values.max())
    if color_maximum == color_minimum:
        color_minimum -= 0.5
        color_maximum += 0.5
    normalization = mpl.colors.Normalize(vmin=color_minimum, vmax=color_maximum)
    scatter = axis.scatter(
        selected["odds_ratio"],
        selected["y"],
        s=selected["marker_size"],
        c=selected["minus_log10_fdr"],
        cmap="viridis",
        norm=normalization,
        edgecolor="0.2",
        linewidth=0.7,
        alpha=0.94,
        zorder=4,
    )
    for row in selected.itertuples(index=False):
        axis.hlines(row.y, 0, row.odds_ratio, color="0.78", linewidth=0.8, zorder=1)

    labels = [
        textwrap.fill(str(label), width=wrap_width)
        for label in selected["display_term"]
    ]
    axis.set_yticks(selected["y"])
    axis.set_yticklabels(labels)
    axis.set_xlabel("Odds ratio")
    axis.set_xlim(0, max(1.0, float(selected["odds_ratio"].max()) * 1.12))
    axis.set_ylim(float(selected["y"].min() - 0.8), float(selected["y"].max() + 0.8))
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)
    if title:
        axis.set_title(title)
    for spine in ("top", "right", "left"):
        axis.spines[spine].set_visible(False)
    axis.tick_params(axis="y", length=0)

    colorbar = figure.colorbar(scatter, ax=axis, pad=0.025, fraction=0.04)
    colorbar.set_label(r"$-\log_{10}$(FDR)")

    count_examples = legend_counts(count_values)
    count_sizes = marker_sizes(
        np.asarray(count_examples, dtype=float), count_minimum, count_maximum
    )
    size_handles = [
        axis.scatter([], [], s=size, facecolor="0.75", edgecolor="0.2", linewidth=0.7)
        for size in count_sizes
    ]
    size_legend = axis.legend(
        size_handles,
        [str(value) for value in count_examples],
        title="Overlap genes",
        frameon=False,
        loc="lower right",
    )
    axis.add_artist(size_legend)

    category_handles = [
        Line2D(
            [0],
            [0],
            color=category_colors[category],
            linewidth=4.0,
            label=category,
        )
        for category in category_order
    ]
    figure.legend(
        handles=category_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=min(3, len(category_handles)),
        frameon=False,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an enrichment bubble plot.")
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--terms", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--title")
    parser.add_argument("--label-wrap", type=int, default=25)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    if args.label_wrap < 5:
        parser.error("--label-wrap must be at least 5")

    results_path = args.results.expanduser()
    terms_path = args.terms.expanduser()
    selected = select_terms(read_table(results_path), read_table(terms_path))

    output_path = args.output.expanduser()
    if output_path.suffix.lower() not in {".png", ".pdf"}:
        output_path = output_path.with_suffix(".png")
    elif output_path.suffix.lower() == ".pdf":
        output_path = output_path.with_suffix(".png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(
        output_path.with_name(output_path.stem + "_selected_terms.tsv"),
        sep="\t",
        index=False,
    )
    plot_enrichment(
        selected=selected,
        output_path=output_path,
        title=args.title,
        wrap_width=args.label_wrap,
        dpi=args.dpi,
    )
    print(f"Plotted {len(selected)} selected enrichment terms")
    print(f"Saved figure: {output_path}")


if __name__ == "__main__":
    main()
