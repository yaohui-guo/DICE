#!/usr/bin/env python3
"""Calculate gene-level pairwise m6A log odds ratios from joint reads.

Only reads carrying calls at both sites of a pair contribute to its 2x2 table;
missing calls are never interpreted as unmodified. Binary calls use a default
probability threshold of 0.5. The Haldane-Anscombe correction adds 0.5 to all
four cells before calculating the odds ratio and its natural logarithm. A
right-tailed exact hypergeometric test is adjusted across all retained pairs
with the Benjamini-Hochberg procedure.

The paper settings are the defaults: site ratio at least 0.1, site coverage at
least 100, and pairwise joint coverage at least 100. Classification labels are
retained only as annotations and do not select candidate sites.

Example:
    python analysis/co_methylation_log_odds.py \
        --site-tsv /path/to/site_level.tsv \
        --readlevel-csv /path/to/readlevel.csv \
        --trans2gene-tsv /path/to/transcript_genome_mapping.tsv \
        --output-dir analysis_results/co_methylation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

from co_methylation_log_odds_core import (
    add_exact_pvalues_in_chunks,
    bh_fdr_sql,
    duckdb,
    ensure_file,
    join_read_calls,
    log,
    map_candidate_sites,
    prepare_analysis_sites,
    prepare_candidate_sites,
    scalar,
    sql_quote,
    write_query_parquet,
    write_query_tsv_gz,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=(
            "Calculate pairwise m6A log odds ratios with out-of-core DuckDB "
            "processing."
        ),
    )
    parser.add_argument(
        "--site-tsv",
        required=True,
        help="Site-level TSV: chr, gpos, strand, coverage, m_calls, ratio, ...",
    )
    parser.add_argument(
        "--readlevel-csv",
        required=True,
        help=(
            "Read-level CSV: transcript_id, transcript_position, read_index, "
            "probability_modified"
        ),
    )
    parser.add_argument(
        "--trans2gene-tsv",
        required=True,
        help=(
            "Transcript/genome coordinate TSV: chr, gpos, strand, transcript, "
            "transcript_pos"
        ),
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--site-ratio-min",
        type=float,
        default=0.1,
        help="Initial numeric site-level ratio threshold from --site-tsv",
    )
    parser.add_argument(
        "--site-coverage-min",
        type=int,
        default=100,
        help="Initial site-level coverage threshold from --site-tsv",
    )
    parser.add_argument(
        "--read-threshold",
        type=float,
        default=0.5,
        help="Read probability >= threshold is M=1; otherwise A=0",
    )
    parser.add_argument(
        "--joint-coverage-min",
        type=int,
        default=100,
        help="Minimum reads carrying calls at both sites of a pair",
    )
    parser.add_argument(
        "--joint-expected-min",
        type=float,
        default=0.0,
        help=(
            "Optional minimum expected double-M count using pair-specific joint "
            "margins; 0 disables this extra filter"
        ),
    )
    parser.add_argument(
        "--fdr",
        type=float,
        default=0.05,
        help="BH FDR cutoff for significant positive co-methylation pairs",
    )
    parser.add_argument(
        "--readlevel-pos-offset",
        type=int,
        default=0,
        help=(
            "Join read-level transcript_position to transcript_pos + offset; "
            "use 0 when both tables use identical coordinates"
        ),
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--memory-limit",
        default="40GB",
        help="DuckDB memory limit; excess work spills to --tmpdir",
    )
    parser.add_argument(
        "--tmpdir",
        help="DuckDB temporary directory; default: <output-dir>/duckdb_tmp",
    )
    parser.add_argument(
        "--chunk-vectors",
        type=int,
        default=100,
        help="DuckDB vectors per p-value chunk; approximately 2048 rows/vector",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.site_ratio_min <= 1.0:
        raise ValueError("--site-ratio-min must be within [0, 1]")
    if not 0.0 <= args.read_threshold <= 1.0:
        raise ValueError("--read-threshold must be within [0, 1]")
    if args.site_coverage_min < 1 or args.joint_coverage_min < 1:
        raise ValueError("Coverage thresholds must be positive")
    if args.joint_expected_min < 0:
        raise ValueError("--joint-expected-min must be nonnegative")
    if not 0.0 < args.fdr <= 1.0:
        raise ValueError("--fdr must be greater than 0 and at most 1")
    if args.threads < 1 or args.chunk_vectors < 1:
        raise ValueError("--threads and --chunk-vectors must be positive")


def calculate_pair_counts(
    connection: duckdb.DuckDBPyConnection,
    joint_coverage_minimum: int,
    tables_directory: Path,
) -> int:
    """Construct pairwise 2x2 margins from reads observed at both sites."""
    log("Step 5/7: calculating pairwise co-methylation counts")
    connection.execute("DROP TABLE IF EXISTS pair_counts")
    connection.execute(
        f"""
        CREATE TABLE pair_counts AS
        SELECT
            a.gene_id,
            MAX(a.gene_name) AS gene_name,
            a.chr AS chr1,
            a.gpos AS gpos1,
            a.strand AS strand1,
            b.chr AS chr2,
            b.gpos AS gpos2,
            b.strand AS strand2,
            COUNT(*)::BIGINT AS joint_coverage,
            SUM(a.is_m)::BIGINT AS n1_m,
            SUM(b.is_m)::BIGINT AS n2_m,
            SUM(a.is_m * b.is_m)::BIGINT AS n11_both_m
        FROM analysis_calls_gene AS a
        INNER JOIN analysis_calls_gene AS b
          ON a.gene_id = b.gene_id
         AND a.read_index = b.read_index
         AND (
                a.gpos < b.gpos
                OR (a.gpos = b.gpos AND a.strand < b.strand)
             )
        GROUP BY
            a.gene_id,
            a.chr, a.gpos, a.strand,
            b.chr, b.gpos, b.strand
        HAVING COUNT(*) >= {joint_coverage_minimum}
        """
    )
    pair_count = scalar(connection, "SELECT COUNT(*) FROM pair_counts")
    log(
        f"Site pairs with joint coverage >= {joint_coverage_minimum}: "
        f"{pair_count:,}"
    )
    if pair_count == 0:
        write_query_tsv_gz(
            connection,
            "SELECT * FROM pair_counts",
            tables_directory / "05_pair_counts_joint_coverage_filtered.tsv.gz",
        )
        raise RuntimeError(
            "No site pairs met the joint-coverage threshold. You may need "
            "lower coverage or verify the coordinate join."
        )
    return int(pair_count)


def calculate_log_odds_ratios(
    connection: duckdb.DuckDBPyConnection,
    minimum_expected_count: float,
    tables_directory: Path,
) -> int:
    """Build each pair's 2x2 table and Haldane-corrected log odds ratio."""
    log("Step 6/7: calculating pairwise log odds ratios")
    connection.execute("DROP TABLE IF EXISTS pair_stats_core")
    connection.execute(
        f"""
        CREATE TABLE pair_stats_core AS
        WITH enriched AS (
            SELECT
                p.*,
                s1.eval_coverage AS site1_eval_coverage,
                s1.eval_m_calls AS site1_eval_m_calls,
                s1.eval_ratio AS site1_eval_ratio,
                s1.readlevel_coverage AS site1_readlevel_coverage,
                s1.binary_m_calls AS site1_binary_m_calls,
                s1.binary_ratio AS site1_binary_ratio_global,
                s1.mean_probability AS site1_mean_probability,
                s1.classification AS site1_classification,
                s1.is_truth_glori AS site1_is_truth_glori,
                s1.is_predicted AS site1_is_predicted,
                s1.glori_ratio AS site1_glori_ratio,
                s2.eval_coverage AS site2_eval_coverage,
                s2.eval_m_calls AS site2_eval_m_calls,
                s2.eval_ratio AS site2_eval_ratio,
                s2.readlevel_coverage AS site2_readlevel_coverage,
                s2.binary_m_calls AS site2_binary_m_calls,
                s2.binary_ratio AS site2_binary_ratio_global,
                s2.mean_probability AS site2_mean_probability,
                s2.classification AS site2_classification,
                s2.is_truth_glori AS site2_is_truth_glori,
                s2.is_predicted AS site2_is_predicted,
                s2.glori_ratio AS site2_glori_ratio
            FROM pair_counts AS p
            INNER JOIN analysis_sites AS s1
              ON p.gene_id = s1.gene_id
             AND p.chr1 = s1.chr
             AND p.gpos1 = s1.gpos
             AND p.strand1 = s1.strand
            INNER JOIN analysis_sites AS s2
              ON p.gene_id = s2.gene_id
             AND p.chr2 = s2.chr
             AND p.gpos2 = s2.gpos
             AND p.strand2 = s2.strand
        ),
        joint_summary AS (
            SELECT
                *,
                (n11_both_m::DOUBLE / joint_coverage) AS observed_both_rate,
                (n1_m::DOUBLE / joint_coverage) AS site1_binary_ratio_joint,
                (n2_m::DOUBLE / joint_coverage) AS site2_binary_ratio_joint,
                ((n1_m::DOUBLE / joint_coverage) *
                 (n2_m::DOUBLE / joint_coverage)) AS expected_rate_joint_margins,
                (n11_both_m::DOUBLE -
                 (n1_m::DOUBLE * n2_m::DOUBLE / joint_coverage))
                    AS excess_both_m_reads,
                ABS(gpos2 - gpos1)::BIGINT AS genomic_distance_nt,
                (n1_m - n11_both_m)::BIGINT AS n10_site1_only_m,
                (n2_m - n11_both_m)::BIGINT AS n01_site2_only_m,
                (joint_coverage - n1_m - n2_m + n11_both_m)::BIGINT
                    AS n00_neither_m
            FROM enriched
        ),
        corrected AS (
            SELECT
                *,
                (joint_coverage * expected_rate_joint_margins)
                    AS expected_both_m_reads_joint,
                ((n11_both_m + 0.5) * (n00_neither_m + 0.5)) /
                ((n10_site1_only_m + 0.5) * (n01_site2_only_m + 0.5))
                    AS odds_ratio_haldane
            FROM joint_summary
            WHERE (joint_coverage * expected_rate_joint_margins) >=
                  {minimum_expected_count}
        )
        SELECT
            *,
            LN(odds_ratio_haldane) AS log_odds_ratio_haldane
        FROM corrected
        """
    )
    pair_count = scalar(connection, "SELECT COUNT(*) FROM pair_stats_core")
    log(f"Pairs after optional expected-count filter: {pair_count:,}")
    write_query_parquet(
        connection,
        "SELECT * FROM pair_stats_core",
        tables_directory / "05_pair_stats_before_pvalue.parquet",
    )
    if pair_count == 0:
        raise RuntimeError("No pairs remained after the expected-count filter.")
    return int(pair_count)


def calculate_pvalues_and_export(
    connection: duckdb.DuckDBPyConnection,
    database_path: Path,
    parts_directory: Path,
    tables_directory: Path,
    vectors_per_chunk: int,
    fdr_cutoff: float,
) -> int:
    """Calculate exact p-values, apply BH correction, and export final tables."""
    log("Step 7/7: calculating exact permutation-equivalent p-values and BH FDR")
    pvalue_count = add_exact_pvalues_in_chunks(
        connection=connection,
        database_path=database_path,
        source_table="pair_stats_core",
        parts_directory=parts_directory,
        vectors_per_chunk=vectors_per_chunk,
    )
    log(f"P-values calculated for {pvalue_count:,} pairs")
    if pvalue_count == 0:
        raise RuntimeError("P-value calculation unexpectedly produced zero rows.")

    connection.execute("DROP VIEW IF EXISTS pair_pvalues")
    connection.execute("DROP TABLE IF EXISTS pair_stats")
    connection.execute(
        "CREATE VIEW pair_pvalues AS SELECT * FROM read_parquet("
        f"{sql_quote(str(parts_directory / 'part_*.parquet'))})"
    )
    connection.execute(f"CREATE TABLE pair_stats AS {bh_fdr_sql('pair_pvalues')}")
    significant_count = scalar(
        connection,
        f"""
        SELECT COUNT(*)
        FROM pair_stats
        WHERE log_odds_ratio_haldane > 0
          AND fdr_bh <= {fdr_cutoff}
        """,
    )
    log(f"Positive log-odds-ratio pairs passing BH FDR: {significant_count:,}")

    write_query_parquet(
        connection,
        "SELECT * FROM pair_stats",
        tables_directory / "06_pair_stats_all.parquet",
    )
    write_query_tsv_gz(
        connection,
        "SELECT * FROM pair_stats "
        "ORDER BY fdr_bh, p_positive, gene_id, gpos1, gpos2",
        tables_directory / "06_pair_stats_all.tsv.gz",
    )
    connection.execute("DROP TABLE IF EXISTS significant_positive_pairs")
    connection.execute(
        f"""
        CREATE TABLE significant_positive_pairs AS
        SELECT *
        FROM pair_stats
        WHERE log_odds_ratio_haldane > 0
          AND fdr_bh <= {fdr_cutoff}
        """
    )
    write_query_tsv_gz(
        connection,
        "SELECT * FROM significant_positive_pairs "
        "ORDER BY fdr_bh, p_positive, gene_id, gpos1, gpos2",
        tables_directory / "07_positive_significant_pairs.tsv.gz",
    )
    return int(significant_count)


def main() -> None:
    args = parse_args()
    if duckdb is None:
        raise ImportError(
            "This analysis requires DuckDB. Install it with: pip install duckdb"
        )
    validate_args(args)

    site_table = ensure_file(args.site_tsv, "--site-tsv")
    read_table = ensure_file(args.readlevel_csv, "--readlevel-csv")
    transcript_map = ensure_file(args.trans2gene_tsv, "--trans2gene-tsv")
    output_directory = args.output_dir.expanduser().resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    temporary_directory = (
        Path(args.tmpdir).expanduser().resolve()
        if args.tmpdir
        else output_directory / "duckdb_tmp"
    )
    temporary_directory.mkdir(parents=True, exist_ok=True)
    database_path = output_directory / "co_methylation.duckdb"
    parts_directory = output_directory / "pvalue_parts"
    tables_directory = output_directory / "tables"
    tables_directory.mkdir(parents=True, exist_ok=True)

    log("Starting gene-level pooled-read co-methylation analysis")
    log(f"Site-level TSV       : {site_table}")
    log(f"Read-level CSV       : {read_table}")
    log(f"Transcript map TSV   : {transcript_map}")
    log(f"Output directory     : {output_directory}")
    log(f"DuckDB temporary dir : {temporary_directory}")

    connection = duckdb.connect(str(database_path))
    connection.execute(f"SET threads = {args.threads}")
    connection.execute(f"SET memory_limit = {sql_quote(args.memory_limit)}")
    connection.execute(
        f"SET temp_directory = {sql_quote(str(temporary_directory))}"
    )
    connection.execute("SET preserve_insertion_order = false")

    run_parameters: Dict[str, Any] = vars(args).copy()
    run_parameters.update(
        {
            "site_tsv_resolved": str(site_table),
            "readlevel_csv_resolved": str(read_table),
            "trans2gene_tsv_resolved": str(transcript_map),
            "outdir_resolved": str(output_directory),
        }
    )
    (output_directory / "run_parameters.json").write_text(
        json.dumps(run_parameters, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )

    try:
        candidate_count = prepare_candidate_sites(
            connection,
            site_table,
            tables_directory,
            args.site_ratio_min,
            args.site_coverage_min,
        )
        mapping_count, mapped_site_count = map_candidate_sites(
            connection,
            transcript_map,
            tables_directory,
            candidate_count,
        )
        transcript_call_count, gene_call_count = join_read_calls(
            connection,
            read_table,
            tables_directory,
            args.read_threshold,
            args.readlevel_pos_offset,
        )
        all_site_count, analysis_site_count, analysis_gene_count = (
            prepare_analysis_sites(
                connection,
                tables_directory,
                args.site_coverage_min,
                args.site_ratio_min,
            )
        )
        joint_pair_count = calculate_pair_counts(
            connection,
            args.joint_coverage_min,
            tables_directory,
        )
        core_pair_count = calculate_log_odds_ratios(
            connection,
            args.joint_expected_min,
            tables_directory,
        )
        significant_count = calculate_pvalues_and_export(
            connection,
            database_path,
            parts_directory,
            tables_directory,
            args.chunk_vectors,
            args.fdr,
        )

        summary = {
            "n_initial_candidate_genomic_sites": candidate_count,
            "n_candidate_site_transcript_mappings": mapping_count,
            "n_candidate_genomic_sites_with_transcript_mapping": mapped_site_count,
            "n_candidate_calls_by_transcript": transcript_call_count,
            "n_candidate_calls_gene_pooled": gene_call_count,
            "n_gene_specific_sites_with_read_calls": all_site_count,
            "n_eligible_gene_specific_sites": analysis_site_count,
            "n_eligible_genes": analysis_gene_count,
            "n_pairs_joint_coverage_filtered": joint_pair_count,
            "n_pairs_after_expected_count_filter": core_pair_count,
            "n_positive_fdr_significant_pairs": significant_count,
            "site_ratio_min": args.site_ratio_min,
            "site_coverage_min": args.site_coverage_min,
            "read_threshold": args.read_threshold,
            "joint_coverage_min": args.joint_coverage_min,
            "joint_expected_min": args.joint_expected_min,
            "fdr": args.fdr,
            "readlevel_pos_offset": args.readlevel_pos_offset,
            "pvalue_method": (
                "exact hypergeometric right-tail on pairwise joint-read margins; "
                "equivalent to permuting one binary site column only within joint reads"
            ),
        }
        (output_directory / "run_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        log("Finished successfully")
        log(
            "Main plot-ready table: "
            f"{tables_directory / '06_pair_stats_all.tsv.gz'}"
        )
        log(
            "Significant positive pairs: "
            f"{tables_directory / '07_positive_significant_pairs.tsv.gz'}"
        )
        log(f"Persistent DuckDB database: {database_path}")
    finally:
        connection.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"[ERROR] {type(error).__name__}: {error}",
            file=sys.stderr,
            flush=True,
        )
        raise
