#!/usr/bin/env python3
"""Plot pairwise m6A log odds ratios and their distance relationship.

The input is ``tables/06_pair_stats_all.tsv.gz`` produced by
``co_methylation_log_odds.py``. Log odds ratios are recomputed directly from
the four joint-read counts using the same 0.5 Haldane-Anscombe correction.
The distribution uses every observed pair. The distance panel uses every pair
with positive genomic distance; no significance or direction filter is
applied. Point color shows a two-dimensional density percentile, and point
area shows inverse-variance precision. These encodings only affect display:
the regression and correlations use the unweighted pair values. Plot-ready
tables contain every displayed value and encoding.

Example:
    python analysis/co_methylation_log_odds_plots.py \
        --dataset "RNA004 HeLa=/path/to/06_pair_stats_all.tsv.gz" \
        --output-dir analysis_results/co_methylation/figures
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde, linregress, spearmanr


COUNT_COLUMNS = ("joint_coverage", "n1_m", "n2_m", "n11_both_m")
DISTANCE_DENSITY_COLORMAP = LinearSegmentedColormap.from_list(
    "distance_density",
    ["#B9BBC3", "#7B82A5", "#4F82A0", "#62A594", "#B5A04D", "#C47B38"],
)
PRECISION_DISPLAY_MIN = 1.0
PRECISION_DISPLAY_MAX = 20.0


def normalize_name(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_").lower()
    return normalized or "co_methylation"


def parse_dataset(specification: str) -> tuple[str, Path]:
    if "=" not in specification:
        raise ValueError(f"Dataset must use NAME=PATH format: {specification!r}")
    name, raw_path = specification.split("=", 1)
    if not name.strip() or not raw_path.strip():
        raise ValueError(f"Dataset must contain a name and path: {specification!r}")
    return name.strip(), Path(raw_path).expanduser()


def load_pair_table(path: Path) -> pd.DataFrame:
    pairs = pd.read_csv(path, sep="\t", compression="infer", low_memory=False)
    required = set(COUNT_COLUMNS) | {"genomic_distance_nt"}
    missing = required - set(pairs.columns)
    if missing:
        raise ValueError(f"Pair table is missing columns: {sorted(missing)}")

    for column in required:
        pairs[column] = pd.to_numeric(pairs[column], errors="raise")
    values = pairs[list(required)].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Pair counts and distances must be finite")

    raw_counts = pairs[list(COUNT_COLUMNS)].to_numpy(float)
    if not np.allclose(raw_counts, np.rint(raw_counts), rtol=0.0, atol=0.0):
        raise ValueError("Joint-read counts must be integers")
    coverage = pairs["joint_coverage"].to_numpy(np.int64)
    n1 = pairs["n1_m"].to_numpy(np.int64)
    n2 = pairs["n2_m"].to_numpy(np.int64)
    n11 = pairs["n11_both_m"].to_numpy(np.int64)
    if (
        (coverage <= 0).any()
        or (n1 < 0).any()
        or (n2 < 0).any()
        or (n11 < 0).any()
        or (n1 > coverage).any()
        or (n2 > coverage).any()
        or (n11 > np.minimum(n1, n2)).any()
    ):
        raise ValueError("Pair table contains an invalid 2x2 count configuration")

    n10 = n1 - n11
    n01 = n2 - n11
    n00 = coverage - n1 - n2 + n11
    if (n00 < 0).any():
        raise ValueError("Pair table produces negative neither-modified counts")

    cell11 = n11.astype(float) + 0.5
    cell10 = n10.astype(float) + 0.5
    cell01 = n01.astype(float) + 0.5
    cell00 = n00.astype(float) + 0.5
    odds_ratio = (cell11 * cell00) / (cell10 * cell01)
    log_odds_ratio = np.log(odds_ratio)
    standard_error = np.sqrt(
        1.0 / cell11 + 1.0 / cell10 + 1.0 / cell01 + 1.0 / cell00
    )

    pairs["n10_site1_only_m_recomputed"] = n10
    pairs["n01_site2_only_m_recomputed"] = n01
    pairs["n00_neither_m_recomputed"] = n00
    pairs["odds_ratio_haldane_recomputed"] = odds_ratio
    pairs["log_odds_ratio_haldane_recomputed"] = log_odds_ratio
    pairs["se_log_odds_ratio_haldane"] = standard_error

    if "log_odds_ratio_haldane" in pairs.columns:
        stored = pd.to_numeric(pairs["log_odds_ratio_haldane"], errors="raise").to_numpy(float)
        if not np.allclose(stored, log_odds_ratio, rtol=1e-10, atol=1e-12):
            raise ValueError("Stored and recomputed log odds ratios do not agree")
    return pairs


def plot_distribution(
    values: np.ndarray,
    dataset_name: str,
    output_path: Path,
    bins: int,
    dpi: int,
) -> pd.DataFrame:
    figure, axis = plt.subplots(figsize=(5.6, 4.5))
    axis.hist(
        values,
        bins=bins,
        density=True,
        color="#D9A441",
        alpha=0.45,
        edgecolor="white",
        linewidth=0.4,
        label="Observed pairs",
    )

    curve = pd.DataFrame(columns=["log_odds_ratio", "density"])
    if len(values) >= 2 and np.std(values) > 0:
        grid = np.linspace(float(values.min()), float(values.max()), 600)
        density = gaussian_kde(values)(grid)
        axis.plot(grid, density, color="#B56D1D", linewidth=2.0)
        curve = pd.DataFrame({"log_odds_ratio": grid, "density": density})

    median = float(np.median(values))
    axis.axvline(0, color="0.4", linestyle=":", linewidth=1.2)
    axis.axvline(median, color="#B56D1D", linestyle="--", linewidth=1.2)
    axis.set_xlabel("Log odds ratio")
    axis.set_ylabel("Density")
    axis.set_title(dataset_name)
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(figure)
    return curve


def precision_to_marker_area(precision: np.ndarray) -> np.ndarray:
    """Map precision to marker area for display without changing statistics."""
    clipped = np.clip(precision, PRECISION_DISPLAY_MIN, PRECISION_DISPLAY_MAX)
    return 18.0 + 72.0 * (
        (clipped - PRECISION_DISPLAY_MIN)
        / (PRECISION_DISPLAY_MAX - PRECISION_DISPLAY_MIN)
    )


def prepare_distance_table(pairs: pd.DataFrame) -> pd.DataFrame:
    frame = pairs.loc[
        pairs["genomic_distance_nt"].gt(0)
        & np.isfinite(pairs["log_odds_ratio_haldane_recomputed"])
        & np.isfinite(pairs["se_log_odds_ratio_haldane"]),
        :,
    ].copy()
    if len(frame) < 3:
        raise ValueError("At least three positive-distance pairs are required")

    frame["log10_genomic_distance"] = np.log10(frame["genomic_distance_nt"])
    distance_mean = float(frame["log10_genomic_distance"].mean())
    distance_standard_deviation = float(
        frame["log10_genomic_distance"].std(ddof=0)
    )
    if not np.isfinite(distance_standard_deviation) or distance_standard_deviation <= 0:
        raise ValueError("Positive genomic distances must contain more than one value")
    frame["standardized_log10_genomic_distance"] = (
        frame["log10_genomic_distance"] - distance_mean
    ) / distance_standard_deviation

    standard_error = frame["se_log_odds_ratio_haldane"].to_numpy(float)
    if (standard_error <= 0).any():
        raise ValueError("Log-odds-ratio standard errors must be positive")
    frame["inverse_variance_precision"] = 1.0 / np.square(standard_error)
    frame["plot_marker_area"] = precision_to_marker_area(
        frame["inverse_variance_precision"].to_numpy(float)
    )

    coordinates = np.vstack(
        [
            frame["standardized_log10_genomic_distance"].to_numpy(float),
            frame["log_odds_ratio_haldane_recomputed"].to_numpy(float),
        ]
    )
    density = gaussian_kde(coordinates)(coordinates)
    frame["point_density_percentile"] = (
        pd.Series(density, index=frame.index).rank(method="average", pct=True) * 100
    )
    return frame


def precision_legend_handles() -> list[Line2D]:
    values = (2.0, 5.0, 10.0, 15.0)
    return [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=float(np.sqrt(precision_to_marker_area(np.array([value]))[0])),
            markerfacecolor="#555555",
            markeredgecolor="none",
            alpha=0.82,
            label=f"{value:g}",
        )
        for value in values
    ]


def plot_distance_relationship(
    pairs: pd.DataFrame,
    dataset_name: str,
    output_path: Path,
    dpi: int,
) -> tuple[dict[str, float], pd.DataFrame]:
    frame = prepare_distance_table(pairs)
    x_values = frame["standardized_log10_genomic_distance"].to_numpy(float)
    y_values = frame["log_odds_ratio_haldane_recomputed"].to_numpy(float)
    linear = linregress(x_values, y_values)
    spearman_rho, spearman_p = spearmanr(x_values, y_values)
    plot_frame = frame.sort_values("point_density_percentile")

    figure, axis = plt.subplots(figsize=(7.6, 5.2))
    scatter = axis.scatter(
        plot_frame["standardized_log10_genomic_distance"],
        plot_frame["log_odds_ratio_haldane_recomputed"],
        s=plot_frame["plot_marker_area"],
        c=plot_frame["point_density_percentile"],
        cmap=DISTANCE_DENSITY_COLORMAP,
        vmin=0,
        vmax=100,
        alpha=0.82,
        linewidths=0,
    )
    line_x = np.linspace(float(x_values.min()), float(x_values.max()), 200)
    axis.plot(
        line_x,
        linear.intercept + linear.slope * line_x,
        color="#A4554B",
        linewidth=2.0,
    )
    axis.axhline(0, color="0.5", linestyle="--", linewidth=1.0)
    axis.set_xlabel("Standardized log10 genomic distance")
    axis.set_ylabel("Log odds ratio")
    axis.set_title(dataset_name)
    axis.text(
        0.04,
        0.05,
        (
            f"Pearson r={linear.rvalue:.3f}, P={linear.pvalue:.2e}\n"
            f"Spearman rho={spearman_rho:.3f}, P={spearman_p:.2e}"
        ),
        transform=axis.transAxes,
        ha="left",
        va="bottom",
    )
    colorbar = figure.colorbar(scatter, ax=axis, pad=0.02)
    colorbar.set_label("Point density percentile")
    axis.legend(
        handles=precision_legend_handles(),
        title="Precision (1/SE²)",
        frameon=False,
        loc="upper right",
    )
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(figure)

    statistics = {
        "positive_distance_pairs": int(len(frame)),
        "distance_pair_filter": "genomic_distance_nt > 0 only",
        "distance_transform": (
            "z-score of log10 genomic distance using the plotted-pair mean and "
            "population standard deviation"
        ),
        "regression_weighting": "unweighted",
        "point_color_encoding": "two-dimensional KDE density percentile",
        "point_area_encoding": "clipped inverse-variance precision; display only",
        "pearson_r": float(linear.rvalue),
        "pearson_p_value": float(linear.pvalue),
        "linear_slope_per_standard_deviation_log10_distance": float(linear.slope),
        "spearman_rho": float(spearman_rho),
        "spearman_p_value": float(spearman_p),
        "log10_distance_mean": float(frame["log10_genomic_distance"].mean()),
        "log10_distance_standard_deviation": float(
            frame["log10_genomic_distance"].std(ddof=0)
        ),
        "precision_display_min": PRECISION_DISPLAY_MIN,
        "precision_display_max": PRECISION_DISPLAY_MAX,
    }
    return statistics, frame


def analyze_dataset(
    dataset_name: str,
    input_path: Path,
    output_dir: Path,
    bins: int,
    dpi: int,
) -> dict[str, Any]:
    pairs = load_pair_table(input_path)
    if pairs.empty:
        raise ValueError(f"Pair table is empty: {input_path}")
    values = pairs["log_odds_ratio_haldane_recomputed"].to_numpy(float)
    slug = normalize_name(dataset_name)

    output_dir.mkdir(parents=True, exist_ok=True)
    points_path = output_dir / f"{slug}_log_odds_ratio_pairs.tsv.gz"
    pairs.to_csv(points_path, sep="\t", index=False, compression="gzip")
    curve = plot_distribution(
        values=values,
        dataset_name=dataset_name,
        output_path=output_dir / f"{slug}_log_odds_ratio_distribution.png",
        bins=bins,
        dpi=dpi,
    )
    curve.to_csv(
        output_dir / f"{slug}_log_odds_ratio_density.tsv", sep="\t", index=False
    )
    distance_statistics, distance_points = plot_distance_relationship(
        pairs=pairs,
        dataset_name=dataset_name,
        output_path=output_dir / f"{slug}_log_odds_ratio_vs_distance.png",
        dpi=dpi,
    )
    distance_points.to_csv(
        output_dir / f"{slug}_log_odds_ratio_distance_points.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )

    summary: dict[str, Any] = {
        "dataset": dataset_name,
        "input_file": str(input_path),
        "pairs": int(len(values)),
        "positive_log_odds_ratio_pairs": int(np.sum(values > 0)),
        "positive_log_odds_ratio_fraction": float(np.mean(values > 0)),
        "mean_log_odds_ratio": float(np.mean(values)),
        "median_log_odds_ratio": float(np.median(values)),
        "standard_deviation_log_odds_ratio": float(np.std(values, ddof=1)),
        **distance_statistics,
    }
    with (output_dir / f"{slug}_log_odds_ratio_summary.json").open(
        "w", encoding="utf-8"
    ) as output_file:
        json.dump(summary, output_file, indent=2, sort_keys=True)
        output_file.write("\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot observed co-methylation log odds ratios."
    )
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="Pair table in NAME=PATH format; may be supplied repeatedly",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--bins", type=int, default=40)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    if args.bins < 2:
        parser.error("--bins must be at least 2")
    if args.dpi < 1:
        parser.error("--dpi must be positive")

    output_dir = args.output_dir.expanduser()
    summaries = [
        analyze_dataset(name, path, output_dir, args.bins, args.dpi)
        for name, path in (parse_dataset(value) for value in args.dataset)
    ]
    pd.DataFrame(summaries).to_csv(
        output_dir / "co_methylation_log_odds_summary.tsv", sep="\t", index=False
    )
    print(f"Saved log-odds-ratio plots to: {output_dir}")


if __name__ == "__main__":
    main()
