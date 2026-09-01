#!/usr/bin/env python3
"""Compare gene methylation with public HeLa translation efficiency.

The translation-efficiency measurements come from the untreated siControl
samples in ``GSE63591_C-Y1-Ribosome_profiling.xlsx``. For each replicate,
log2 translation efficiency (TE) is calculated as log2(Ribo RPKM / RNA RPKM),
then averaged across the two replicates. Both Ribo replicates must have RPKM
at least 1 and both RNA replicates must have RPKM at least 2.

The public TE measurements and DICE methylation measurements are from separate
datasets. They are integrated by gene symbol and should not be described as
matched measurements from the same biological sample.

Example::

    python gene_methylation_translation_efficiency.py \
      --te-workbook /path/to/GSE63591_C-Y1-Ribosome_profiling.xlsx \
      --gene-methylation /path/to/gene_methylation_tpm.tsv \
      --output-dir /path/to/output

Genes are divided at the median methylation level into equal-sized Low and High
groups. The reported figure contains smoothed cumulative distributions of the
unmodified log2TE values and an inset boxplot.

The directional Mann-Whitney test evaluates the pre-specified hypothesis that
the Low group has higher TE than the High group. Its two-sided p-value is also
reported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, mannwhitneyu


MIN_RIBO_RPKM = 1.0
MIN_RNA_RPKM = 2.0
KDE_BANDWIDTH = 0.26
GROUP_ORDER = ("Low", "High")
GROUP_LABELS = {"Low": "Low methylation", "High": "High methylation"}
GROUP_COLORS = {"Low": "#efc3ad", "High": "#9b1d2a"}


def read_delimited_table(path: Path) -> pd.DataFrame:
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


def normalize_gene_symbol(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().upper()


def locate_header(
    workbook: Path,
    sheet_name: Optional[str],
    maximum_rows: int = 30,
) -> Tuple[str, int, pd.DataFrame]:
    excel = pd.ExcelFile(workbook)
    sheets = [sheet_name] if sheet_name else excel.sheet_names
    for sheet in sheets:
        raw = pd.read_excel(workbook, sheet_name=sheet, header=None)
        for row_index in range(min(maximum_rows, len(raw))):
            if raw.iloc[row_index].astype(str).str.strip().eq("Gene symbol").any():
                return str(sheet), row_index, raw
    raise ValueError(
        "No row containing 'Gene symbol' was found in the requested workbook."
    )


def extract_translation_efficiency(
    workbook: Path,
    sheet_name: Optional[str],
    columns: Tuple[int, int, int, int, int],
) -> Tuple[pd.DataFrame, str, int]:
    sheet, header_row, raw = locate_header(workbook, sheet_name)
    if raw.shape[1] <= max(columns):
        raise ValueError(
            f"The workbook has {raw.shape[1]} columns, but column {max(columns)} "
            "was requested."
        )

    gene, rep1_ribo, rep1_rna, rep2_ribo, rep2_rna = columns
    data = raw.iloc[header_row + 1 :]
    translation = pd.DataFrame(
        {
            "gene_symbol_public": data.iloc[:, gene],
            "rep1_control_ribo_RPKM": data.iloc[:, rep1_ribo],
            "rep1_control_RNA_RPKM": data.iloc[:, rep1_rna],
            "rep2_control_ribo_RPKM": data.iloc[:, rep2_ribo],
            "rep2_control_RNA_RPKM": data.iloc[:, rep2_rna],
        }
    )
    translation["gene_symbol_key"] = translation["gene_symbol_public"].map(
        normalize_gene_symbol
    )
    numeric_columns = [
        "rep1_control_ribo_RPKM",
        "rep1_control_RNA_RPKM",
        "rep2_control_ribo_RPKM",
        "rep2_control_RNA_RPKM",
    ]
    for column in numeric_columns:
        translation[column] = pd.to_numeric(translation[column], errors="coerce")

    translation = translation.replace([np.inf, -np.inf], np.nan).dropna(
        subset=numeric_columns
    )
    translation = translation.loc[
        translation["gene_symbol_key"].ne("")
        & translation["rep1_control_ribo_RPKM"].ge(MIN_RIBO_RPKM)
        & translation["rep2_control_ribo_RPKM"].ge(MIN_RIBO_RPKM)
        & translation["rep1_control_RNA_RPKM"].ge(MIN_RNA_RPKM)
        & translation["rep2_control_RNA_RPKM"].ge(MIN_RNA_RPKM)
    ].copy()
    translation["log2TE_control_rep1"] = np.log2(
        translation["rep1_control_ribo_RPKM"]
        / translation["rep1_control_RNA_RPKM"]
    )
    translation["log2TE_control_rep2"] = np.log2(
        translation["rep2_control_ribo_RPKM"]
        / translation["rep2_control_RNA_RPKM"]
    )
    translation["mean_log2TE_control"] = translation[
        ["log2TE_control_rep1", "log2TE_control_rep2"]
    ].mean(axis=1)

    value_columns = numeric_columns + [
        "log2TE_control_rep1",
        "log2TE_control_rep2",
        "mean_log2TE_control",
    ]
    unique = (
        translation.groupby("gene_symbol_key", as_index=False)
        .agg(
            gene_symbol_public=("gene_symbol_public", "first"),
            **{column: (column, "median") for column in value_columns},
        )
    )
    return unique, sheet, header_row


def prepare_methylation_table(
    path: Path,
    gene_column: Optional[str],
    methylation_column: Optional[str],
) -> Tuple[pd.DataFrame, str, str, int]:
    table = read_delimited_table(path)
    gene_column = gene_column or find_column(
        table, ["gene_name", "gene_symbol", "Gene symbol", "symbol"]
    )
    methylation_column = methylation_column or find_column(
        table,
        [
            "gene_methylation_level",
            "gene_methylation_level_for_binning",
            "mean_gene_methylation_level",
        ],
    )
    table[methylation_column] = pd.to_numeric(
        table[methylation_column], errors="coerce"
    )
    table["gene_symbol_user"] = table[gene_column].astype(str).str.strip()
    table["gene_symbol_key"] = table[gene_column].map(normalize_gene_symbol)
    table = table.dropna(subset=[methylation_column])
    table = table.loc[table["gene_symbol_key"].ne("")].copy()
    if not table[methylation_column].between(0, 1).all():
        raise ValueError("Gene methylation levels must be within [0, 1].")

    duplicate_symbols = table["gene_symbol_key"].duplicated(keep=False)
    duplicate_count = int(table.loc[duplicate_symbols, "gene_symbol_key"].nunique())
    unique = table.loc[~duplicate_symbols].copy()
    return unique, str(gene_column), str(methylation_column), duplicate_count


def split_at_median(
    table: pd.DataFrame,
    methylation_column: str,
) -> Tuple[pd.DataFrame, float]:
    output = table.copy()
    threshold = float(output[methylation_column].median())
    output["methylation_group"] = np.where(
        output[methylation_column].le(threshold), "Low", "High"
    )
    output["methylation_group"] = pd.Categorical(
        output["methylation_group"], categories=GROUP_ORDER, ordered=True
    )
    return output, threshold


def summarize_groups(
    table: pd.DataFrame,
    methylation_column: str,
    threshold: float,
) -> pd.DataFrame:
    rows = []
    for group in GROUP_ORDER:
        subset = table.loc[table["methylation_group"].eq(group)]
        methylation = subset[methylation_column].to_numpy(dtype=float)
        te = subset["mean_log2TE_control"].to_numpy(dtype=float)
        rows.append(
            {
                "group": group,
                "n_genes": len(subset),
                "methylation_split_threshold": threshold,
                "min_methylation_level": float(methylation.min()),
                "median_methylation_level": float(np.median(methylation)),
                "max_methylation_level": float(methylation.max()),
                "mean_log2TE": float(te.mean()),
                "median_log2TE": float(np.median(te)),
                "q25_log2TE": float(np.quantile(te, 0.25)),
                "q75_log2TE": float(np.quantile(te, 0.75)),
            }
        )
    return pd.DataFrame(rows)


def smooth_cdf(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    if len(values) < 2 or np.ptp(values) == 0:
        raise ValueError("Each methylation group needs variable TE values for KDE.")
    estimator = gaussian_kde(values, bw_method=KDE_BANDWIDTH)
    return np.asarray(
        [estimator.integrate_box_1d(-np.inf, value) for value in grid],
        dtype=float,
    )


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


def plot_translation_efficiency(table: pd.DataFrame, output_dir: Path) -> None:
    all_values = table["mean_log2TE_control"].to_numpy(dtype=float)
    span = float(np.ptp(all_values))
    padding = max(1.0, 0.1 * span)
    x_min = min(-3.2, float(all_values.min()) - padding)
    x_max = max(4.8, float(all_values.max()) + padding)
    grid = np.linspace(x_min, x_max, 700)

    fig, axis = plt.subplots(figsize=(4.0, 3.95))
    for group in GROUP_ORDER:
        values = table.loc[
            table["methylation_group"].eq(group), "mean_log2TE_control"
        ].to_numpy(dtype=float)
        axis.plot(
            grid,
            smooth_cdf(values, grid),
            color=GROUP_COLORS[group],
            linewidth=1.9,
            label=GROUP_LABELS[group],
        )
    axis.set_xlabel(r"log$_2$ TE")
    axis.set_ylabel("Cumulative fraction")
    axis.set_xlim(x_min, x_max)
    axis.set_ylim(0, 1)
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.legend(frameon=False, loc="upper left")

    inset = axis.inset_axes([0.70, 0.11, 0.25, 0.46])
    box_data = [
        table.loc[
            table["methylation_group"].eq(group), "mean_log2TE_control"
        ].to_numpy(dtype=float)
        for group in GROUP_ORDER
    ]
    boxes = inset.boxplot(
        box_data,
        positions=np.arange(1, 3),
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#555555", "linewidth": 1.1},
        whiskerprops={"color": "#777777", "linewidth": 1.0},
        capprops={"color": "#777777", "linewidth": 1.0},
        boxprops={"color": "#555555", "linewidth": 1.0},
    )
    for patch, group in zip(boxes["boxes"], GROUP_ORDER):
        patch.set_facecolor(GROUP_COLORS[group])
        patch.set_alpha(0.82)
    inset.set_xticks([])
    inset.set_ylabel(r"log$_2$ TE", fontsize=9.5)
    inset.spines["top"].set_visible(False)
    inset.spines["right"].set_visible(False)
    save_figure(fig, output_dir, "gene_methylation_translation_efficiency")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Integrate DICE gene methylation with public GSE63591 HeLa "
            "translation-efficiency measurements."
        )
    )
    parser.add_argument("--te-workbook", required=True, type=Path)
    parser.add_argument("--gene-methylation", required=True, type=Path)
    parser.add_argument("--output-dir", "-o", required=True, type=Path)
    parser.add_argument("--sheet-name")
    parser.add_argument("--gene-column")
    parser.add_argument("--methylation-column")
    parser.add_argument("--excel-gene-column", type=int, default=0)
    parser.add_argument("--rep1-ribo-column", type=int, default=1)
    parser.add_argument("--rep1-rna-column", type=int, default=4)
    parser.add_argument("--rep2-ribo-column", type=int, default=8)
    parser.add_argument("--rep2-rna-column", type=int, default=11)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    args.te_workbook = args.te_workbook.expanduser().resolve()
    args.gene_methylation = args.gene_methylation.expanduser().resolve()
    for input_path in (args.te_workbook, args.gene_methylation):
        if not input_path.is_file():
            raise FileNotFoundError(input_path)
    excel_columns = (
        args.excel_gene_column,
        args.rep1_ribo_column,
        args.rep1_rna_column,
        args.rep2_ribo_column,
        args.rep2_rna_column,
    )
    if min(excel_columns) < 0:
        raise ValueError("Excel column indexes must be non-negative.")
    args.output_dir = args.output_dir.expanduser()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    translation, sheet, header_row = extract_translation_efficiency(
        args.te_workbook,
        args.sheet_name,
        excel_columns,
    )
    translation.to_csv(
        args.output_dir / "public_translation_efficiency.tsv", sep="\t", index=False
    )

    methylation, gene_column, methylation_column, duplicate_count = (
        prepare_methylation_table(
            args.gene_methylation,
            args.gene_column,
            args.methylation_column,
        )
    )
    merged = methylation.merge(
        translation, on="gene_symbol_key", how="inner", validate="one_to_one"
    ).replace([np.inf, -np.inf], np.nan).dropna(
        subset=[methylation_column, "mean_log2TE_control"]
    )
    if len(merged) < 4:
        raise RuntimeError("Fewer than four genes matched between the two datasets.")
    merged.to_csv(
        args.output_dir / "gene_methylation_translation_efficiency.tsv",
        sep="\t",
        index=False,
    )

    grouped, threshold = split_at_median(merged, methylation_column)
    grouped.to_csv(
        args.output_dir / "gene_methylation_translation_efficiency_groups.tsv",
        sep="\t",
        index=False,
    )
    summarize_groups(grouped, methylation_column, threshold).to_csv(
        args.output_dir / "translation_efficiency_group_summary.tsv",
        sep="\t",
        index=False,
    )

    low = grouped.loc[
        grouped["methylation_group"].eq("Low"), "mean_log2TE_control"
    ].to_numpy(dtype=float)
    high = grouped.loc[
        grouped["methylation_group"].eq("High"), "mean_log2TE_control"
    ].to_numpy(dtype=float)
    directional_test = mannwhitneyu(
        low, high, alternative="greater", method="auto"
    )
    two_sided_test = mannwhitneyu(
        low, high, alternative="two-sided", method="auto"
    )
    pd.DataFrame(
        [
            {
                "group_A": "Low",
                "group_B": "High",
                "alternative": "Low_TE_greater_than_High_TE",
                "n_A": len(low),
                "n_B": len(high),
                "median_A": float(np.median(low)),
                "median_B": float(np.median(high)),
                "mannwhitney_U": float(directional_test.statistic),
                "p_value_one_sided": float(directional_test.pvalue),
                "p_value_two_sided": float(two_sided_test.pvalue),
            }
        ]
    ).to_csv(
        args.output_dir / "translation_efficiency_mannwhitney.tsv",
        sep="\t",
        index=False,
    )

    plot_translation_efficiency(grouped, args.output_dir)

    summary = {
        "public_dataset": "GSE63591",
        "te_workbook": str(args.te_workbook.resolve()),
        "gene_methylation_table": str(args.gene_methylation.resolve()),
        "excel_sheet": sheet,
        "excel_header_row_zero_based": header_row,
        "minimum_control_ribo_RPKM": MIN_RIBO_RPKM,
        "minimum_control_RNA_RPKM": MIN_RNA_RPKM,
        "public_genes_after_filtering": int(len(translation)),
        "gene_symbol_column": gene_column,
        "methylation_column": methylation_column,
        "duplicated_user_gene_symbols_excluded": duplicate_count,
        "matched_genes": int(len(merged)),
        "methylation_median_split": threshold,
        "KDE_bandwidth": KDE_BANDWIDTH,
    }
    with (args.output_dir / "run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Matched {len(merged)} genes.")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
