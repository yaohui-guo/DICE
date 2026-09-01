#!/usr/bin/env python3
"""Plot unmodified isoform-specific m6A stoichiometry results.

The distribution panel uses ``diff_m_ratio`` as reported by
``isoform_stoichiometry.py``. An optional example panel is produced when the
user supplies ``--example-locus CHR:POSITION:STRAND``.

Example:
    python analysis/isoform_stoichiometry_plots.py \
        --locus-table analysis_results/isoform/isoform_locus_difference.tsv \
        --isoform-table analysis_results/isoform/isoform_site_stoichiometry.tsv \
        --dataset-name "RNA004 HeLa" \
        --output-dir analysis_results/isoform/figures \
        --example-locus chr12:123456:+
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LOCUS_KEYS = ("gene_id", "gene_name", "chr", "gpos", "strand")


def normalize_name(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_").lower()
    return normalized or "isoform"


def short_transcript_id(transcript_id: str) -> str:
    identifier = str(transcript_id).split("|")[0]
    return re.sub(r"\.\d+$", "", identifier)


def parse_locus(specification: str) -> tuple[str, int, str]:
    parts = specification.rsplit(":", 2)
    if len(parts) != 3 or parts[2] not in {"+", "-"}:
        raise ValueError(
            "Example locus must use CHR:POSITION:STRAND format, such as chr1:12345:+"
        )
    try:
        position = int(parts[1])
    except ValueError as error:
        raise ValueError(f"Invalid genomic position in {specification!r}") from error
    return parts[0], position, parts[2]


def require_columns(table: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = columns - set(table.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")


def load_tables(locus_path: Path, isoform_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    loci = pd.read_csv(locus_path, sep="\t", dtype={"chr": str, "strand": str})
    isoforms = pd.read_csv(
        isoform_path,
        sep="\t",
        dtype={"chr": str, "strand": str, "transcript_id": str},
    )
    require_columns(
        loci,
        set(LOCUS_KEYS)
        | {"diff_m_ratio", "max_m_ratio", "min_m_ratio", "max_isoform", "min_isoform"},
        "Locus table",
    )
    require_columns(
        isoforms,
        set(LOCUS_KEYS) | {"transcript_id", "coverage", "M_count", "A_count", "m_ratio"},
        "Isoform table",
    )
    loci["gpos"] = pd.to_numeric(loci["gpos"], errors="raise").astype(int)
    isoforms["gpos"] = pd.to_numeric(isoforms["gpos"], errors="raise").astype(int)
    loci["diff_m_ratio"] = pd.to_numeric(loci["diff_m_ratio"], errors="raise")
    isoforms["m_ratio"] = pd.to_numeric(isoforms["m_ratio"], errors="raise")
    if not loci["diff_m_ratio"].between(0, 1).all():
        raise ValueError("diff_m_ratio values must be within [0, 1]")
    if not isoforms["m_ratio"].between(0, 1).all():
        raise ValueError("m_ratio values must be within [0, 1]")
    return loci, isoforms


def plot_distribution(
    loci: pd.DataFrame,
    dataset_name: str,
    difference_threshold: float,
    bin_count: int,
    output_path: Path,
    dpi: int,
) -> dict[str, object]:
    differences = loci["diff_m_ratio"].to_numpy(float)
    if differences.size == 0:
        raise ValueError("The locus table contains no qualified loci")

    figure, axis = plt.subplots(figsize=(5.6, 4.3))
    bins = np.linspace(0.0, 1.0, bin_count + 1)
    axis.hist(
        differences,
        bins=bins,
        color="#2F7EAA",
        edgecolor="white",
        linewidth=0.4,
    )
    axis.axvline(difference_threshold, color="0.35", linestyle="--", linewidth=1.2)
    fraction = float(np.mean(differences > difference_threshold))
    axis.text(
        0.97,
        0.94,
        f"{fraction * 100:.1f}% > {difference_threshold:g}",
        transform=axis.transAxes,
        ha="right",
        va="top",
    )
    axis.set_xlim(0, 1)
    axis.set_xlabel("Maximum difference in isoform m6A ratios")
    axis.set_ylabel("Site count")
    axis.set_title(dataset_name)
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)

    return {
        "qualified_loci": int(len(differences)),
        "difference_threshold": difference_threshold,
        "fraction_above_threshold": fraction,
        "mean_diff_m_ratio": float(np.mean(differences)),
        "median_diff_m_ratio": float(np.median(differences)),
        "max_diff_m_ratio": float(np.max(differences)),
    }


def select_example(
    loci: pd.DataFrame,
    isoforms: pd.DataFrame,
    specification: str,
    requested_transcripts: Optional[set[str]],
) -> tuple[pd.Series, pd.DataFrame]:
    chromosome, position, strand = parse_locus(specification)
    locus_matches = loci[
        (loci["chr"] == chromosome)
        & (loci["gpos"] == position)
        & (loci["strand"] == strand)
    ]
    if len(locus_matches) != 1:
        raise ValueError(
            f"Expected one qualified locus for {specification!r}; found {len(locus_matches)}"
        )
    locus = locus_matches.iloc[0]
    example = isoforms[
        (isoforms["chr"] == chromosome)
        & (isoforms["gpos"] == position)
        & (isoforms["strand"] == strand)
    ].copy()
    if requested_transcripts is not None:
        example = example[example["transcript_id"].isin(requested_transcripts)].copy()
        missing = requested_transcripts - set(example["transcript_id"])
        if missing:
            raise ValueError(f"Requested transcripts are absent at the example locus: {sorted(missing)}")
    if len(example) < 2:
        raise ValueError("At least two isoforms are required for the example panel")
    return locus, example.sort_values(["m_ratio", "transcript_id"], kind="stable")


def plot_example(
    locus: pd.Series,
    example: pd.DataFrame,
    output_path: Path,
    dpi: int,
) -> None:
    labels = [short_transcript_id(value) for value in example["transcript_id"]]
    values = example["m_ratio"].to_numpy(float)
    colors = [plt.get_cmap("tab10").colors[index % 10] for index in range(len(values))]

    figure_width = max(5.4, 0.85 * len(values) + 2.4)
    figure, axis = plt.subplots(figsize=(figure_width, 4.3))
    bars = axis.bar(np.arange(len(values)), values, width=0.62, color=colors)
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.3f}",
            ha="center",
            va="bottom",
        )
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("m6A ratio")
    axis.set_xticks(np.arange(len(labels)))
    axis.set_xticklabels(labels, rotation=35, ha="right")
    axis.set_title(
        f"{locus['gene_name']} {locus['chr']}:{int(locus['gpos'])}:{locus['strand']}"
    )
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot isoform-specific m6A stoichiometry results."
    )
    parser.add_argument("--locus-table", required=True, type=Path)
    parser.add_argument("--isoform-table", required=True, type=Path)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--difference-threshold", type=float, default=0.1)
    parser.add_argument("--bins", type=int, default=40)
    parser.add_argument("--example-locus")
    parser.add_argument(
        "--example-transcripts",
        help="Optional comma-separated full transcript IDs for the explicitly selected locus",
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    if not 0.0 <= args.difference_threshold <= 1.0:
        parser.error("--difference-threshold must be within [0, 1]")
    if args.bins < 2:
        parser.error("--bins must be at least 2")
    if args.example_transcripts and not args.example_locus:
        parser.error("--example-transcripts requires --example-locus")

    loci, isoforms = load_tables(args.locus_table.expanduser(), args.isoform_table.expanduser())
    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = normalize_name(args.dataset_name)
    summary = plot_distribution(
        loci=loci,
        dataset_name=args.dataset_name,
        difference_threshold=args.difference_threshold,
        bin_count=args.bins,
        output_path=output_dir / f"{prefix}_isoform_ratio_difference_distribution.png",
        dpi=args.dpi,
    )

    if args.example_locus:
        requested = (
            {value for value in args.example_transcripts.split(",") if value}
            if args.example_transcripts
            else None
        )
        locus, example = select_example(loci, isoforms, args.example_locus, requested)
        example.to_csv(
            output_dir / f"{prefix}_example_isoforms.tsv", sep="\t", index=False
        )
        plot_example(
            locus=locus,
            example=example,
            output_path=output_dir / f"{prefix}_example_isoform_stoichiometry.png",
            dpi=args.dpi,
        )
        summary["example_locus"] = args.example_locus
        summary["example_isoforms"] = int(len(example))

    with (output_dir / f"{prefix}_isoform_plot_summary.json").open(
        "w", encoding="utf-8"
    ) as output_file:
        json.dump(summary, output_file, indent=2, sort_keys=True)
        output_file.write("\n")
    print(f"Saved isoform plots to: {output_dir}")


if __name__ == "__main__":
    main()
