#!/usr/bin/env python3
"""Plot strand-aware DRACH 5-mer frequencies for multiple datasets.

The manifest is a TSV or CSV file with three columns: ``dataset``, ``sites``,
and ``fasta``. Relative paths are resolved from the manifest directory. Each
site table must contain ``chr``, ``gpos``, ``strand``, and ``classification``.
Only the requested positive classifications are analyzed. Motif frequencies
are calculated over all DRACH sites; ``--top-n`` only controls which motifs are
shown in the figure.

Example:
    python analysis/drach_motif_distribution.py \
        --manifest /path/to/datasets.tsv \
        --output-dir analysis_results/drach \
        --title RNA004

Example manifest:
    dataset\tsites\tfasta
    HEK293T\t/path/to/HEK293T.tsv\t/path/to/GRCh38.fa
    HeLa\t/path/to/HeLa.tsv\t/path/to/GRCh38.fa
    mESC\t/path/to/mESC.tsv\t/path/to/GRCm38.fa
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
from pyfaidx import Fasta


BASES_D = frozenset("AGT")
BASES_R = frozenset("AG")
BASES_H = frozenset("ACT")
DRACH_5MERS = tuple(
    d + r + "AC" + h for d in "AGT" for r in "AG" for h in "ACT"
)
STATUS_ORDER = ("DRACH", "non-DRACH", "missing")


def infer_separator(path: Path) -> str:
    return "\t" if any(suffix in {".tsv", ".txt"} for suffix in path.suffixes) else ","


def normalize_name(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_").lower()
    return normalized or "drach"


def resolve_manifest_path(raw_path: str, manifest_dir: Path) -> Path:
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else manifest_dir / path


def reverse_complement(sequence: str) -> str:
    translation = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return sequence.translate(translation)[::-1].upper()


def is_drach(sequence: str) -> bool:
    sequence = sequence.upper()
    return (
        len(sequence) == 5
        and sequence[0] in BASES_D
        and sequence[1] in BASES_R
        and sequence[2:4] == "AC"
        and sequence[4] in BASES_H
    )


def normalize_chromosome(chromosome: str, fasta_chromosomes: set[str]) -> Optional[str]:
    if chromosome in fasta_chromosomes:
        return chromosome
    if chromosome.startswith("chr") and chromosome[3:] in fasta_chromosomes:
        return chromosome[3:]
    prefixed = "chr" + chromosome
    if prefixed in fasta_chromosomes:
        return prefixed
    return None


def load_manifest(path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(path, sep=infer_separator(path), dtype=str)
    required = {"dataset", "sites", "fasta"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    manifest = manifest.dropna(subset=list(required)).copy()
    if manifest.empty:
        raise ValueError("The manifest contains no datasets")
    if manifest["dataset"].duplicated().any():
        duplicates = manifest.loc[manifest["dataset"].duplicated(), "dataset"].tolist()
        raise ValueError(f"Dataset names must be unique: {duplicates}")
    return manifest


def filter_positive_sites(
    sites: pd.DataFrame,
    classification_column: str,
    positive_values: set[str],
    ratio_column: str,
    minimum_ratio: Optional[float],
    coverage_column: str,
    minimum_coverage: Optional[float],
) -> pd.DataFrame:
    required = {"chr", "gpos", "strand", classification_column}
    missing = required - set(sites.columns)
    if missing:
        raise ValueError(f"Site table is missing columns: {sorted(missing)}")

    filtered = sites[
        sites[classification_column].astype(str).isin(positive_values)
    ].copy()
    if minimum_ratio is not None:
        if ratio_column not in filtered.columns:
            raise ValueError(f"Site table is missing ratio column {ratio_column!r}")
        ratios = pd.to_numeric(filtered[ratio_column], errors="coerce")
        filtered = filtered[ratios >= minimum_ratio].copy()
    if minimum_coverage is not None:
        if coverage_column not in filtered.columns:
            raise ValueError(f"Site table is missing coverage column {coverage_column!r}")
        coverage = pd.to_numeric(filtered[coverage_column], errors="coerce")
        filtered = filtered[coverage >= minimum_coverage].copy()

    filtered["gpos"] = pd.to_numeric(filtered["gpos"], errors="raise").astype(int)
    invalid_strands = sorted(set(filtered["strand"].astype(str)) - {"+", "-"})
    if invalid_strands:
        raise ValueError(f"Unsupported strand values: {invalid_strands}")
    return filtered


def annotate_sites(
    dataset: str,
    site_path: Path,
    fasta_path: Path,
    args: argparse.Namespace,
) -> pd.DataFrame:
    sites = pd.read_csv(site_path, sep=infer_separator(site_path), dtype={"chr": str})
    filtered = filter_positive_sites(
        sites=sites,
        classification_column=args.classification_column,
        positive_values=set(args.positive_values.split(",")),
        ratio_column=args.ratio_column,
        minimum_ratio=args.min_ratio,
        coverage_column=args.coverage_column,
        minimum_coverage=args.min_coverage,
    )

    fasta = Fasta(str(fasta_path), as_raw=True, sequence_always_upper=True)
    fasta_chromosomes = set(fasta.keys())
    records = []
    try:
        for row in filtered.itertuples(index=False):
            chromosome_raw = str(getattr(row, "chr"))
            chromosome = normalize_chromosome(chromosome_raw, fasta_chromosomes)
            position = int(getattr(row, "gpos"))
            strand = str(getattr(row, "strand"))
            motif = None
            if chromosome is not None and position >= 3 and position + 2 <= len(fasta[chromosome]):
                motif = str(fasta[chromosome][position - 3 : position + 2]).upper()
                if strand == "-":
                    motif = reverse_complement(motif)

            if motif is None or len(motif) != 5 or any(base not in "ACGT" for base in motif):
                status = "missing"
            else:
                status = "DRACH" if is_drach(motif) else "non-DRACH"
            records.append(
                {
                    "dataset": dataset,
                    "chr": chromosome_raw,
                    "gpos": position,
                    "strand": strand,
                    "strand_aware_5mer": motif,
                    "drach_status": status,
                }
            )
    finally:
        fasta.close()

    if not records:
        raise ValueError(f"No positive sites were found for dataset {dataset!r}")
    return pd.DataFrame.from_records(records)


def summarize_motifs(
    annotations: pd.DataFrame,
    dataset_order: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    status_index = pd.MultiIndex.from_product(
        [dataset_order, STATUS_ORDER], names=["dataset", "drach_status"]
    )
    status_counts = (
        annotations.groupby(["dataset", "drach_status"], sort=False)
        .size()
        .reindex(status_index, fill_value=0)
        .rename("count")
        .reset_index()
    )

    motif_index = pd.MultiIndex.from_product(
        [dataset_order, DRACH_5MERS], names=["dataset", "drach_5mer"]
    )
    motif_counts = (
        annotations.loc[annotations["drach_status"] == "DRACH"]
        .groupby(["dataset", "strand_aware_5mer"], sort=False)
        .size()
        .rename_axis(index=["dataset", "drach_5mer"])
        .reindex(motif_index, fill_value=0)
        .rename("count")
        .reset_index()
    )
    totals = motif_counts.groupby("dataset", sort=False)["count"].transform("sum")
    motif_counts["fraction_within_drach"] = np.divide(
        motif_counts["count"],
        totals,
        out=np.zeros(len(motif_counts), dtype=float),
        where=totals.to_numpy() > 0,
    )
    return status_counts, motif_counts


def select_motif_order(motif_counts: pd.DataFrame, top_n: int) -> list[str]:
    totals = (
        motif_counts.groupby("drach_5mer", sort=False)["count"]
        .sum()
        .reset_index()
        .sort_values(["count", "drach_5mer"], ascending=[False, True])
    )
    return totals.head(min(top_n, len(totals)))["drach_5mer"].tolist()


def plot_distribution(
    motif_counts: pd.DataFrame,
    dataset_order: list[str],
    motif_order: list[str],
    output_path: Path,
    title: Optional[str],
    dpi: int,
) -> None:
    figure_width = max(7.2, 0.62 * len(motif_order) + 2.6)
    figure, axis = plt.subplots(figsize=(figure_width, 4.8))
    x_positions = np.arange(len(motif_order), dtype=float)
    group_width = 0.8
    bar_width = group_width / len(dataset_order)
    colors = plt.get_cmap("tab10").colors

    for dataset_index, dataset in enumerate(dataset_order):
        values = (
            motif_counts[motif_counts["dataset"] == dataset]
            .set_index("drach_5mer")
            .loc[motif_order, "fraction_within_drach"]
            .to_numpy(float)
        )
        offset = (dataset_index - (len(dataset_order) - 1) / 2.0) * bar_width
        axis.bar(
            x_positions + offset,
            values,
            width=bar_width,
            color=colors[dataset_index % len(colors)],
            edgecolor="0.25",
            linewidth=0.6,
            label=dataset,
        )

    axis.set_xticks(x_positions)
    axis.set_xticklabels(motif_order, rotation=38, ha="right")
    axis.set_xlabel("Strand-aware DRACH 5-mer")
    axis.set_ylabel("Fraction of DRACH sites")
    if title:
        axis.set_title(title)
    axis.set_xlim(-0.6, len(motif_order) - 0.4)
    axis.set_ylim(bottom=0)
    axis.legend(frameon=False, ncol=min(3, len(dataset_order)))
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot strand-aware DRACH 5-mer frequencies."
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--classification-column", default="classification")
    parser.add_argument("--positive-values", default="TP,FP")
    parser.add_argument("--ratio-column", default="ratio")
    parser.add_argument("--min-ratio", type=float)
    parser.add_argument("--coverage-column", default="coverage")
    parser.add_argument("--min-coverage", type=float)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--title")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    if args.top_n < 1:
        parser.error("--top-n must be at least 1")
    if args.min_ratio is not None and not 0.0 <= args.min_ratio <= 1.0:
        parser.error("--min-ratio must be within [0, 1]")
    if args.min_coverage is not None and args.min_coverage < 0:
        parser.error("--min-coverage must be non-negative")
    if args.dpi < 1:
        parser.error("--dpi must be positive")
    positive_values = [
        value.strip() for value in args.positive_values.split(",") if value.strip()
    ]
    if not positive_values:
        parser.error("--positive-values must contain at least one value")
    args.positive_values = ",".join(positive_values)

    manifest_path = args.manifest.expanduser().resolve()
    manifest = load_manifest(manifest_path)
    dataset_order = manifest["dataset"].tolist()
    frames = []
    for row in manifest.itertuples(index=False):
        site_path = resolve_manifest_path(row.sites, manifest_path.parent)
        fasta_path = resolve_manifest_path(row.fasta, manifest_path.parent)
        frames.append(annotate_sites(row.dataset, site_path, fasta_path, args))

    annotations = pd.concat(frames, ignore_index=True)
    status_counts, motif_counts = summarize_motifs(annotations, dataset_order)
    motif_order = select_motif_order(motif_counts, args.top_n)

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = normalize_name(args.title or "drach_5mer")
    annotations.to_csv(output_dir / f"{prefix}_site_annotations.tsv", sep="\t", index=False)
    status_counts.to_csv(output_dir / f"{prefix}_status_counts.csv", index=False)
    motif_counts.to_csv(output_dir / f"{prefix}_motif_counts.csv", index=False)
    motif_selection = (
        motif_counts.groupby("drach_5mer", as_index=False)["count"]
        .sum()
        .rename(columns={"count": "count_across_datasets"})
        .sort_values(
            ["count_across_datasets", "drach_5mer"], ascending=[False, True]
        )
        .reset_index(drop=True)
    )
    motif_selection["pooled_count_rank"] = np.arange(1, len(motif_selection) + 1)
    motif_selection["shown_in_figure"] = motif_selection["drach_5mer"].isin(
        motif_order
    )
    motif_selection.to_csv(
        output_dir / f"{prefix}_motif_plot_selection.tsv", sep="\t", index=False
    )
    plot_distribution(
        motif_counts=motif_counts,
        dataset_order=dataset_order,
        motif_order=motif_order,
        output_path=output_dir / f"{prefix}_distribution.png",
        title=args.title,
        dpi=args.dpi,
    )

    run_summary = {
        "manifest": str(manifest_path),
        "datasets": dataset_order,
        "classification_column": args.classification_column,
        "positive_values": positive_values,
        "ratio_column": args.ratio_column,
        "minimum_ratio": args.min_ratio,
        "coverage_column": args.coverage_column,
        "minimum_coverage": args.min_coverage,
        "motifs_shown": motif_order,
        "motif_selection_rule": (
            f"top {args.top_n} DRACH 5-mers by pooled count across all datasets; "
            "alphabetical order breaks count ties"
        ),
        "positive_sites_analyzed": int(len(annotations)),
    }
    with (output_dir / f"{prefix}_run_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(run_summary, handle, indent=2)

    print(f"Analyzed {len(annotations):,} positive sites across {len(dataset_order)} datasets")
    print(f"Saved results to: {output_dir}")


if __name__ == "__main__":
    main()
