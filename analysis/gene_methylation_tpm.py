#!/usr/bin/env python3
"""Relate gene-level m6A methylation to miniQuant gene expression.

miniQuant is run before this script. For example::

    miniQuant quant \
      -r /path/to/transcripts.fa \
      -l /path/to/basecalls.fasta \
      --long_reads_library_prep dRNA-ONT \
      -t 16 \
      -o /path/to/miniquant_output

Then run::

    python gene_methylation_tpm.py \
      --eval-sites /path/to/eval_sitelevel_cov20.sites.tsv \
      --transcript-map /path/to/output_trans2gene.tsv \
      --miniquant-abundance /path/to/miniquant_output/abundance.tsv \
      --output-dir /path/to/output

The analysis follows the settings used in the DICE study: sites must have at
least 20-fold coverage and a called m6A ratio of at least 0.1, gene methylation
is the mean ratio across retained sites, and genes are divided into five
equal-frequency methylation bins. Raw TPM is shown in the boxplot, whereas
correlations use log2(TPM + 1).

The directional rank-sum test evaluates the pre-specified hypothesis that the
lowest-methylation bin has higher TPM than each higher bin. Two-sided and
Benjamini-Hochberg-adjusted p-values are saved alongside it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, ranksums, spearmanr


SITE_RATIO_THRESHOLD = 0.1
MIN_SITE_COVERAGE = 20
MIN_EXPECTED_LONG_READS = 1.0
N_BINS = 5


def read_table(path: Path) -> pd.DataFrame:
    """Read a tab-, comma-, or whitespace-delimited table."""
    with path.open("r", encoding="utf-8") as handle:
        first_line = handle.readline()
    if "\t" in first_line:
        return pd.read_csv(path, sep="\t")
    if "," in first_line:
        return pd.read_csv(path)
    return pd.read_csv(path, sep=r"\s+", engine="python")


def find_column(
    table: pd.DataFrame,
    candidates: Sequence[str],
    *,
    required: bool = True,
) -> Optional[str]:
    columns = {str(column).lower(): str(column) for column in table.columns}
    for candidate in candidates:
        if candidate.lower() in columns:
            return columns[candidate.lower()]
    if required:
        raise ValueError(
            f"Required column not found. Expected one of {list(candidates)}; "
            f"found {list(table.columns)}."
        )
    return None


def parse_transcript_identifier(value: object) -> Tuple[str, str, str]:
    parts = str(value).split("|")
    transcript_id = parts[0]
    gene_id = parts[1] if len(parts) > 1 else ""
    gene_name = parts[5] if len(parts) > 5 else ""
    return transcript_id, gene_id, gene_name


def parse_gtf_attributes(attributes: str) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for field in attributes.rstrip(";").split(";"):
        field = field.strip()
        if not field or " " not in field:
            continue
        key, value = field.split(" ", 1)
        parsed[key] = value.strip().strip('"')
    return parsed


def load_gtf_transcripts(path: Optional[Path]) -> Dict[str, Tuple[str, str]]:
    """Load an optional transcript-to-gene fallback map."""
    if path is None:
        return {}
    mapping: Dict[str, Tuple[str, str]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            attributes = parse_gtf_attributes(fields[8])
            transcript_id = attributes.get("transcript_id", "")
            gene_id = attributes.get("gene_id", "")
            if transcript_id and gene_id:
                mapping[transcript_id] = (
                    gene_id,
                    attributes.get("gene_name", ""),
                )
    return mapping


def add_gene_columns(
    table: pd.DataFrame,
    transcript_column: str,
    gtf_mapping: Dict[str, Tuple[str, str]],
) -> pd.DataFrame:
    parsed = table[transcript_column].map(parse_transcript_identifier)
    output = table.copy()
    output["transcript_base_id"] = parsed.map(lambda item: item[0])
    output["gene_id"] = parsed.map(lambda item: item[1])
    output["gene_name"] = parsed.map(lambda item: item[2])

    if gtf_mapping:
        missing = output["gene_id"].eq("")
        output.loc[missing, "gene_id"] = output.loc[
            missing, "transcript_base_id"
        ].map(lambda transcript: gtf_mapping.get(transcript, ("", ""))[0])
        output.loc[missing, "gene_name"] = output.loc[
            missing, "transcript_base_id"
        ].map(lambda transcript: gtf_mapping.get(transcript, ("", ""))[1])
    return output


def standardize_site_table(table: pd.DataFrame) -> pd.DataFrame:
    rename = {
        find_column(table, ["chr", "chrom", "chromosome"]): "chr",
        find_column(table, ["gpos", "genome_pos", "pos", "position"]): "gpos",
        find_column(table, ["strand"]): "strand",
        find_column(table, ["coverage", "cov"]): "coverage",
    }
    ratio_column = find_column(
        table, ["ratio", "model_ratio", "M_ratio", "m_ratio"], required=False
    )
    modified_column = find_column(
        table, ["m_calls", "M_calls", "modified_calls"], required=False
    )
    if ratio_column:
        rename[ratio_column] = "site_ratio"
    if modified_column:
        rename[modified_column] = "m_calls"

    sites = table.rename(columns=rename).copy()
    sites["chr"] = sites["chr"].astype(str)
    sites["strand"] = sites["strand"].astype(str)
    sites["gpos"] = pd.to_numeric(sites["gpos"], errors="coerce")
    sites["coverage"] = pd.to_numeric(sites["coverage"], errors="coerce")
    if "m_calls" in sites:
        sites["m_calls"] = pd.to_numeric(sites["m_calls"], errors="coerce")
    if "site_ratio" in sites:
        sites["site_ratio"] = pd.to_numeric(sites["site_ratio"], errors="coerce")
    elif "m_calls" in sites:
        sites["site_ratio"] = sites["m_calls"] / sites["coverage"]
    else:
        raise ValueError("The site table needs a ratio column or m_calls and coverage.")
    sites = sites.dropna(
        subset=["chr", "gpos", "strand", "coverage", "site_ratio"]
    )
    if not sites["site_ratio"].between(0, 1).all():
        raise ValueError("Site ratios must be within [0, 1].")
    if sites["coverage"].lt(0).any():
        raise ValueError("Site coverage must be non-negative.")
    return sites


def select_sites(sites: pd.DataFrame) -> pd.DataFrame:
    """Apply the site-selection rule used for the reported analysis."""
    selected = sites.loc[
        sites["site_ratio"].ge(SITE_RATIO_THRESHOLD)
        & sites["coverage"].ge(MIN_SITE_COVERAGE)
    ].copy()
    selected["gpos"] = selected["gpos"].astype(int)
    return selected.drop_duplicates(["chr", "gpos", "strand"])


def standardize_transcript_map(table: pd.DataFrame) -> pd.DataFrame:
    renamed = table.rename(
        columns={
            find_column(table, ["chr", "chrom", "chromosome"]): "chr",
            find_column(table, ["gpos", "genome_pos", "pos", "position"]): "gpos",
            find_column(table, ["strand"]): "strand",
            find_column(table, ["transcript", "transcript_id", "tx"]): "transcript_id",
        }
    ).copy()
    renamed["chr"] = renamed["chr"].astype(str)
    renamed["strand"] = renamed["strand"].astype(str)
    renamed["gpos"] = pd.to_numeric(renamed["gpos"], errors="coerce")
    renamed = renamed.dropna(subset=["chr", "gpos", "strand", "transcript_id"])
    renamed["gpos"] = renamed["gpos"].astype(int)
    return renamed


def standardize_abundance(table: pd.DataFrame) -> pd.DataFrame:
    renamed = table.rename(
        columns={
            find_column(table, ["Transcript_id", "transcript_id"]): "transcript_id",
            find_column(table, ["TPM", "tpm"]): "TPM",
            find_column(
                table, ["Expected_num_long_reads", "expected_num_long_reads"]
            ): "Expected_num_long_reads",
        }
    ).copy()
    renamed["TPM"] = pd.to_numeric(renamed["TPM"], errors="coerce")
    renamed["Expected_num_long_reads"] = pd.to_numeric(
        renamed["Expected_num_long_reads"], errors="coerce"
    )
    renamed = renamed.dropna(
        subset=["transcript_id", "TPM", "Expected_num_long_reads"]
    )
    if renamed["TPM"].lt(0).any() or renamed["Expected_num_long_reads"].lt(0).any():
        raise ValueError("miniQuant TPM and expected-read counts must be non-negative.")
    return renamed


def correlations(x: Iterable[float], y: Iterable[float]) -> Dict[str, float]:
    values = pd.DataFrame({"x": x, "y": y}).replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    if len(values) < 3:
        raise ValueError("At least three finite genes are required for correlation.")
    pearson = pearsonr(values["x"], values["y"])
    spearman = spearmanr(values["x"], values["y"])
    return {
        "n": int(len(values)),
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
    }


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted_ranked = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.clip(adjusted_ranked, 0, 1)
    return adjusted


def bin_genes(table: pd.DataFrame) -> pd.DataFrame:
    output = table.sort_values("gene_methylation_level").reset_index(drop=True).copy()
    output["methylation_bin"] = pd.qcut(
        output["gene_methylation_level"], q=N_BINS, labels=False, duplicates="drop"
    )
    if output["methylation_bin"].nunique() != N_BINS:
        raise ValueError(
            "Methylation values do not define five distinct equal-frequency bins."
        )
    output["methylation_bin"] = output["methylation_bin"].astype(int) + 1
    return output


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    for extension, options in (
        ("png", {"dpi": 600}),
        ("pdf", {}),
        ("svg", {}),
    ):
        fig.savefig(
            output_dir / f"{stem}.{extension}",
            bbox_inches="tight",
            facecolor="white",
            **options,
        )
    plt.close(fig)


def plot_tpm_boxplot(binned: pd.DataFrame, output_dir: Path) -> None:
    colors = ["#f1cfaa", "#edbf91", "#e9b77f", "#dda56d", "#d29360"]
    values = [
        binned.loc[binned["methylation_bin"].eq(index), "gene_TPM"]
        .dropna()
        .to_numpy()
        for index in range(1, N_BINS + 1)
    ]
    medians = [float(np.median(group)) for group in values]

    fig, axis = plt.subplots(figsize=(4.8, 3.9))
    boxes = axis.boxplot(
        values,
        positions=np.arange(1, N_BINS + 1),
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#b54b33", "linewidth": 2.0},
        boxprops={"color": "#2b2b2b", "linewidth": 1.2},
        whiskerprops={"color": "#2b2b2b", "linewidth": 1.1},
        capprops={"color": "#2b2b2b", "linewidth": 1.1},
    )
    for patch, color in zip(boxes["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.78)
    axis.plot(
        np.arange(1, N_BINS + 1),
        medians,
        color="#b54b33",
        marker="o",
        markersize=4.5,
        linewidth=1.4,
    )
    axis.set_xticks(np.arange(1, N_BINS + 1))
    axis.set_xticklabels(
        [f"Q{index}\nn={len(values[index - 1])}" for index in range(1, N_BINS + 1)]
    )
    axis.set_xlabel("Gene methylation level bin (low to high)")
    axis.set_ylabel("Gene TPM")
    axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    fig.tight_layout()
    save_figure(fig, output_dir, "gene_methylation_tpm_boxplot")


def format_p_value(value: float) -> str:
    return f"{value:.1e}" if value < 1e-4 else f"{value:.4f}"


def plot_correlation(
    table: pd.DataFrame,
    statistics: Dict[str, float],
    output_dir: Path,
) -> None:
    x = table["gene_methylation_level"].to_numpy(dtype=float)
    y = table["log2_gene_TPM_plus1"].to_numpy(dtype=float)
    coefficient = np.polyfit(x, y, deg=1)
    fit_x = np.linspace(float(x.min()), float(x.max()), 200)

    fig, axis = plt.subplots(figsize=(4.9, 3.9))
    axis.scatter(x, y, s=18, color="#4a8fbb", alpha=0.28, edgecolors="none")
    axis.plot(
        fit_x,
        coefficient[0] * fit_x + coefficient[1],
        color="#b54b33",
        linewidth=2.0,
    )
    annotation = (
        f"n = {statistics['n']}\n"
        f"Spearman rho = {statistics['spearman_rho']:.3f}\n"
        f"P = {format_p_value(statistics['spearman_p'])}\n"
        f"Pearson r = {statistics['pearson_r']:.3f}"
    )
    axis.text(
        0.97,
        0.96,
        annotation,
        transform=axis.transAxes,
        horizontalalignment="right",
        verticalalignment="top",
        fontsize=9.4,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.92},
    )
    axis.set_xlabel("Gene methylation level")
    axis.set_ylabel("log2(gene TPM + 1)")
    axis.grid(color="#e6e6e6", linewidth=0.75)
    fig.tight_layout()
    save_figure(fig, output_dir, "gene_methylation_tpm_correlation")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze gene methylation and miniQuant gene-level TPM."
    )
    parser.add_argument("--eval-sites", required=True, type=Path)
    parser.add_argument("--transcript-map", required=True, type=Path)
    parser.add_argument("--miniquant-abundance", required=True, type=Path)
    parser.add_argument("--output-dir", "-o", required=True, type=Path)
    parser.add_argument(
        "--gtf",
        type=Path,
        help="Optional transcript-to-gene fallback for transcript IDs without gene fields.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    args.eval_sites = args.eval_sites.expanduser().resolve()
    args.transcript_map = args.transcript_map.expanduser().resolve()
    args.miniquant_abundance = args.miniquant_abundance.expanduser().resolve()
    args.gtf = args.gtf.expanduser().resolve() if args.gtf else None
    for input_path in (
        args.eval_sites,
        args.transcript_map,
        args.miniquant_abundance,
        args.gtf,
    ):
        if input_path is not None and not input_path.is_file():
            raise FileNotFoundError(input_path)
    args.output_dir = args.output_dir.expanduser()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gtf_mapping = load_gtf_transcripts(args.gtf)

    sites = standardize_site_table(read_table(args.eval_sites))
    selected_sites = select_sites(sites)
    selected_sites.to_csv(
        args.output_dir / "selected_m6a_sites.tsv", sep="\t", index=False
    )

    transcript_map = standardize_transcript_map(read_table(args.transcript_map))
    transcript_map = add_gene_columns(transcript_map, "transcript_id", gtf_mapping)
    transcript_map = transcript_map.loc[transcript_map["gene_id"].ne("")]
    site_gene_map = transcript_map[
        ["chr", "gpos", "strand", "gene_id", "gene_name"]
    ].drop_duplicates()
    gene_sites = selected_sites.merge(
        site_gene_map, on=["chr", "gpos", "strand"], how="inner"
    ).drop_duplicates(["chr", "gpos", "strand", "gene_id"])
    if gene_sites.empty:
        raise RuntimeError(
            "No selected sites mapped to genes; check transcript identifiers or provide --gtf."
        )
    gene_sites.to_csv(args.output_dir / "selected_gene_sites.tsv", sep="\t", index=False)

    gene_methylation = (
        gene_sites.groupby(["gene_id", "gene_name"], as_index=False)
        .agg(
            n_selected_sites=("site_ratio", "size"),
            gene_methylation_level=("site_ratio", "mean"),
        )
    )
    gene_methylation.to_csv(
        args.output_dir / "gene_methylation.tsv", sep="\t", index=False
    )

    abundance = standardize_abundance(read_table(args.miniquant_abundance))
    abundance = add_gene_columns(abundance, "transcript_id", gtf_mapping)
    abundance = abundance.loc[abundance["gene_id"].ne("")]
    gene_abundance = (
        abundance.groupby(["gene_id", "gene_name"], as_index=False)
        .agg(
            gene_TPM=("TPM", "sum"),
            gene_expected_long_reads=("Expected_num_long_reads", "sum"),
        )
    )
    gene_abundance["log2_gene_TPM_plus1"] = np.log2(
        gene_abundance["gene_TPM"] + 1
    )
    gene_abundance.to_csv(
        args.output_dir / "gene_abundance.tsv", sep="\t", index=False
    )

    merged = gene_methylation.merge(
        gene_abundance, on=["gene_id", "gene_name"], how="inner"
    )
    filtered = merged.loc[
        merged["gene_expected_long_reads"].ge(MIN_EXPECTED_LONG_READS)
    ].replace([np.inf, -np.inf], np.nan).dropna(
        subset=["gene_methylation_level", "gene_TPM", "log2_gene_TPM_plus1"]
    )
    if len(filtered) < N_BINS:
        raise RuntimeError("Fewer than five genes remained after filtering.")
    filtered.to_csv(
        args.output_dir / "gene_methylation_tpm.tsv", sep="\t", index=False
    )

    binned = bin_genes(filtered)
    binned.to_csv(
        args.output_dir / "gene_methylation_tpm_binned.tsv", sep="\t", index=False
    )
    summary = (
        binned.groupby("methylation_bin", as_index=False)
        .agg(
            n_genes=("gene_id", "size"),
            min_methylation=("gene_methylation_level", "min"),
            median_methylation=("gene_methylation_level", "median"),
            max_methylation=("gene_methylation_level", "max"),
            median_TPM=("gene_TPM", "median"),
            mean_TPM=("gene_TPM", "mean"),
            q25_TPM=("gene_TPM", lambda values: float(np.quantile(values, 0.25))),
            q75_TPM=("gene_TPM", lambda values: float(np.quantile(values, 0.75))),
        )
    )
    summary.to_csv(args.output_dir / "tpm_bin_summary.tsv", sep="\t", index=False)

    low = binned.loc[binned["methylation_bin"].eq(1), "gene_TPM"].to_numpy()
    tests = []
    for comparison_bin in range(2, N_BINS + 1):
        comparison = binned.loc[
            binned["methylation_bin"].eq(comparison_bin), "gene_TPM"
        ].to_numpy()
        directional = ranksums(low, comparison, alternative="greater")
        two_sided = ranksums(low, comparison, alternative="two-sided")
        tests.append(
            {
                "reference_bin": 1,
                "comparison_bin": comparison_bin,
                "n_reference": len(low),
                "n_comparison": len(comparison),
                "statistic": float(directional.statistic),
                "p_value_one_sided": float(directional.pvalue),
                "p_value_two_sided": float(two_sided.pvalue),
                "alternative": "bin_1_TPM_greater",
            }
        )
    test_table = pd.DataFrame(tests)
    test_table["p_adjust_BH_one_sided"] = benjamini_hochberg(
        test_table["p_value_one_sided"]
    )
    test_table["p_adjust_BH_two_sided"] = benjamini_hochberg(
        test_table["p_value_two_sided"]
    )
    test_table.to_csv(
        args.output_dir / "tpm_bin_rank_sum_tests.tsv", sep="\t", index=False
    )

    statistics = correlations(
        filtered["gene_methylation_level"], filtered["log2_gene_TPM_plus1"]
    )
    pd.DataFrame([statistics]).to_csv(
        args.output_dir / "tpm_correlation.tsv", sep="\t", index=False
    )

    plot_tpm_boxplot(binned, args.output_dir)
    plot_correlation(filtered, statistics, args.output_dir)

    parameters = {
        "eval_sites": str(args.eval_sites.resolve()),
        "transcript_map": str(args.transcript_map.resolve()),
        "miniquant_abundance": str(args.miniquant_abundance.resolve()),
        "gtf": str(args.gtf.resolve()) if args.gtf else None,
        "site_ratio_threshold": SITE_RATIO_THRESHOLD,
        "minimum_site_coverage": MIN_SITE_COVERAGE,
        "minimum_expected_long_reads": MIN_EXPECTED_LONG_READS,
        "methylation_summary": "mean site ratio",
        "methylation_bins": N_BINS,
        "selected_sites": int(len(selected_sites)),
        "genes_analyzed": int(len(filtered)),
    }
    with (args.output_dir / "run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(parameters, handle, indent=2)

    print(f"Analyzed {len(filtered)} genes.")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
