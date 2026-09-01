"""Core I/O and exact-test helpers for co-methylation analysis.

This module is used by ``co_methylation_log_odds.py`` and is not a separate
command-line program. Keeping DuckDB export and exact hypergeometric routines
here makes the command entry point easier to audit without changing the
analysis or output format.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

try:
    import duckdb
except ImportError:
    duckdb = None


def sql_quote(value: str) -> str:
    """Quote a string safely for an SQL literal."""
    return "'" + str(value).replace("'", "''") + "'"


def ensure_file(path: str, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"{label} does not exist or is not a file: {resolved}"
        )
    return resolved


def scalar(connection: duckdb.DuckDBPyConnection, sql: str):
    return connection.execute(sql).fetchone()[0]


def write_query_tsv_gz(
    connection: duckdb.DuckDBPyConnection,
    sql: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    connection.execute(
        f"COPY ({sql}) TO {sql_quote(str(output_path))} "
        "(FORMAT CSV, HEADER TRUE, DELIMITER '\t', COMPRESSION GZIP)"
    )


def write_query_parquet(
    connection: duckdb.DuckDBPyConnection,
    sql: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    connection.execute(
        f"COPY ({sql}) TO {sql_quote(str(output_path))} "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def bh_fdr_sql(source_relation: str) -> str:
    """Return SQL applying BH adjustment to a relation containing p_positive."""
    return f"""
    WITH ranked AS (
        SELECT
            *,
            ROW_NUMBER() OVER (
                ORDER BY p_positive ASC, gene_id, chr1, gpos1, chr2, gpos2
            ) AS bh_rank,
            COUNT(*) OVER () AS bh_n_tests
        FROM {source_relation}
    ),
    raw_q AS (
        SELECT
            *,
            LEAST(1.0, p_positive * bh_n_tests / bh_rank) AS bh_q_raw
        FROM ranked
    )
    SELECT
        * EXCLUDE (bh_q_raw),
        MIN(bh_q_raw) OVER (
            ORDER BY bh_rank DESC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS fdr_bh
    FROM raw_q
    """


def prepare_candidate_sites(
    connection: duckdb.DuckDBPyConnection,
    site_table: Path,
    tables_directory: Path,
    minimum_ratio: float,
    minimum_coverage: int,
) -> int:
    """Read, filter, deduplicate, and export candidate genomic sites."""
    log("Step 1/7: reading and filtering site-level candidates")
    connection.execute("DROP TABLE IF EXISTS candidate_sites_raw")
    connection.execute("DROP TABLE IF EXISTS candidate_sites")
    connection.execute(
        f"""
        CREATE TABLE candidate_sites_raw AS
        SELECT
            CAST(chr AS VARCHAR) AS chr,
            TRY_CAST(gpos AS BIGINT) AS gpos,
            CAST(strand AS VARCHAR) AS strand,
            TRY_CAST(coverage AS BIGINT) AS eval_coverage,
            TRY_CAST(m_calls AS BIGINT) AS eval_m_calls,
            TRY_CAST(ratio AS DOUBLE) AS eval_ratio,
            CAST(is_truth_glori AS VARCHAR) AS is_truth_glori,
            CAST(is_predicted AS VARCHAR) AS is_predicted,
            CAST(classification AS VARCHAR) AS classification,
            TRY_CAST(glori_ratio AS DOUBLE) AS glori_ratio
        FROM read_csv_auto(
            {sql_quote(str(site_table))},
            delim='\t', header=true, sample_size=1000000, nullstr=''
        )
        WHERE TRY_CAST(coverage AS BIGINT) >= {minimum_coverage}
          AND TRY_CAST(ratio AS DOUBLE) >= {minimum_ratio}
          AND TRY_CAST(gpos AS BIGINT) IS NOT NULL
          AND chr IS NOT NULL
          AND strand IS NOT NULL
        """
    )
    connection.execute(
        """
        CREATE TABLE candidate_sites AS
        SELECT * EXCLUDE (_rn)
        FROM (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY chr, gpos, strand
                    ORDER BY eval_ratio DESC, eval_coverage DESC
                ) AS _rn
            FROM candidate_sites_raw
        )
        WHERE _rn = 1
        """
    )
    candidate_count = scalar(connection, "SELECT COUNT(*) FROM candidate_sites")
    if candidate_count == 0:
        raise RuntimeError(
            "No candidate sites remained after numeric filtering. Check the "
            "site TSV columns and thresholds."
        )
    log(f"Initial candidate genomic sites: {candidate_count:,}")
    write_query_tsv_gz(
        connection,
        "SELECT * FROM candidate_sites ORDER BY chr, gpos, strand",
        tables_directory / "01_candidate_sites_from_eval.tsv.gz",
    )
    return int(candidate_count)


def map_candidate_sites(
    connection: duckdb.DuckDBPyConnection,
    transcript_map: Path,
    tables_directory: Path,
    candidate_count: int,
) -> tuple[int, int]:
    """Map candidate genomic sites to transcript and gene coordinates."""
    log("Step 2/7: mapping candidate genomic sites to transcript positions")
    connection.execute("DROP TABLE IF EXISTS candidate_site_transcript_map")
    connection.execute(
        f"""
        CREATE TABLE candidate_site_transcript_map AS
        SELECT DISTINCT
            cs.chr,
            cs.gpos,
            cs.strand,
            cs.eval_coverage,
            cs.eval_m_calls,
            cs.eval_ratio,
            cs.is_truth_glori,
            cs.is_predicted,
            cs.classification,
            cs.glori_ratio,
            CAST(tm.transcript AS VARCHAR) AS transcript_id,
            TRY_CAST(tm.transcript_pos AS BIGINT) AS transcript_position,
            NULLIF(split_part(CAST(tm.transcript AS VARCHAR), '|', 2), '') AS gene_id,
            NULLIF(split_part(CAST(tm.transcript AS VARCHAR), '|', 6), '') AS gene_name
        FROM candidate_sites AS cs
        INNER JOIN read_csv_auto(
            {sql_quote(str(transcript_map))},
            delim='\t', header=true, sample_size=1000000, nullstr=''
        ) AS tm
          ON CAST(tm.chr AS VARCHAR) = cs.chr
         AND TRY_CAST(tm.gpos AS BIGINT) = cs.gpos
         AND CAST(tm.strand AS VARCHAR) = cs.strand
        WHERE TRY_CAST(tm.transcript_pos AS BIGINT) IS NOT NULL
          AND NULLIF(split_part(CAST(tm.transcript AS VARCHAR), '|', 2), '') IS NOT NULL
        """
    )
    mapping_count = scalar(
        connection, "SELECT COUNT(*) FROM candidate_site_transcript_map"
    )
    mapped_site_count = scalar(
        connection,
        "SELECT COUNT(DISTINCT chr || ':' || CAST(gpos AS VARCHAR) || ':' "
        "|| strand) FROM candidate_site_transcript_map",
    )
    log(f"Candidate site-to-transcript mappings: {mapping_count:,}")
    log(
        "Candidate genomic sites with >=1 transcript mapping: "
        f"{mapped_site_count:,} / {candidate_count:,}"
    )

    write_query_parquet(
        connection,
        "SELECT * FROM candidate_site_transcript_map "
        "ORDER BY gene_id, chr, gpos, transcript_id, transcript_position",
        tables_directory / "02_candidate_site_transcript_map.parquet",
    )
    write_query_tsv_gz(
        connection,
        """
        SELECT cs.*
        FROM candidate_sites AS cs
        LEFT JOIN (
            SELECT DISTINCT chr, gpos, strand
            FROM candidate_site_transcript_map
        ) AS m
          ON cs.chr = m.chr AND cs.gpos = m.gpos AND cs.strand = m.strand
        WHERE m.gpos IS NULL
        ORDER BY cs.chr, cs.gpos, cs.strand
        """,
        tables_directory / "02b_candidate_sites_without_transcript_map.tsv.gz",
    )
    if mapping_count == 0:
        raise RuntimeError(
            "No candidate sites matched the transcript-coordinate map. Check "
            "genome build, chr naming, strand, and 0/1-based genomic coordinates."
        )
    return int(mapping_count), int(mapped_site_count)


def join_read_calls(
    connection: duckdb.DuckDBPyConnection,
    read_table: Path,
    tables_directory: Path,
    read_threshold: float,
    position_offset: int,
) -> tuple[int, int]:
    """Join read calls to mapped sites and deduplicate them within each gene."""
    log("Step 3/7: joining read-level calls to mapped candidate sites")
    connection.execute("DROP TABLE IF EXISTS candidate_calls_by_transcript")
    connection.execute(
        f"""
        CREATE TABLE candidate_calls_by_transcript AS
        SELECT
            m.gene_id,
            m.gene_name,
            m.chr,
            m.gpos,
            m.strand,
            m.eval_coverage,
            m.eval_m_calls,
            m.eval_ratio,
            m.is_truth_glori,
            m.is_predicted,
            m.classification,
            m.glori_ratio,
            m.transcript_id,
            m.transcript_position,
            CAST(r.read_index AS VARCHAR) AS read_index,
            MAX(TRY_CAST(r.probability_modified AS DOUBLE)) AS probability_modified,
            MAX(CASE
                WHEN TRY_CAST(r.probability_modified AS DOUBLE) >= {read_threshold}
                THEN 1 ELSE 0
            END) AS is_m,
            COUNT(*) AS n_raw_join_rows
        FROM candidate_site_transcript_map AS m
        INNER JOIN read_csv_auto(
            {sql_quote(str(read_table))},
            delim=',', header=true, sample_size=1000000, nullstr=''
        ) AS r
          ON CAST(r.transcript_id AS VARCHAR) = m.transcript_id
         AND TRY_CAST(r.transcript_position AS BIGINT) =
             m.transcript_position + {position_offset}
        WHERE r.read_index IS NOT NULL
          AND TRY_CAST(r.probability_modified AS DOUBLE) IS NOT NULL
        GROUP BY
            m.gene_id, m.gene_name, m.chr, m.gpos, m.strand,
            m.eval_coverage, m.eval_m_calls, m.eval_ratio,
            m.is_truth_glori, m.is_predicted, m.classification, m.glori_ratio,
            m.transcript_id, m.transcript_position, CAST(r.read_index AS VARCHAR)
        """
    )
    transcript_call_count = scalar(
        connection, "SELECT COUNT(*) FROM candidate_calls_by_transcript"
    )
    log(
        "Candidate read calls after transcript-coordinate join: "
        f"{transcript_call_count:,}"
    )
    if transcript_call_count == 0:
        raise RuntimeError(
            "The read-level join produced zero calls. The most common cause is "
            "transcript-position offset or transcript-id mismatch. Try "
            "--readlevel-pos-offset 1 or -1 only after checking a few known sites."
        )

    connection.execute("DROP TABLE IF EXISTS candidate_calls_gene")
    connection.execute(
        """
        CREATE TABLE candidate_calls_gene AS
        SELECT
            gene_id,
            MAX(gene_name) AS gene_name,
            chr,
            gpos,
            strand,
            MAX(eval_coverage) AS eval_coverage,
            MAX(eval_m_calls) AS eval_m_calls,
            MAX(eval_ratio) AS eval_ratio,
            MAX(is_truth_glori) AS is_truth_glori,
            MAX(is_predicted) AS is_predicted,
            MAX(classification) AS classification,
            MAX(glori_ratio) AS glori_ratio,
            read_index,
            MAX(probability_modified) AS probability_modified,
            MAX(is_m) AS is_m,
            COUNT(*) AS n_transcript_call_rows,
            COUNT(DISTINCT transcript_id) AS n_matched_transcripts
        FROM candidate_calls_by_transcript
        GROUP BY gene_id, chr, gpos, strand, read_index
        """
    )
    gene_call_count = scalar(connection, "SELECT COUNT(*) FROM candidate_calls_gene")
    log(f"Deduplicated gene-level candidate read calls: {gene_call_count:,}")
    write_query_parquet(
        connection,
        "SELECT * FROM candidate_calls_by_transcript",
        tables_directory / "03_candidate_calls_by_transcript.parquet",
    )
    write_query_parquet(
        connection,
        "SELECT * FROM candidate_calls_gene",
        tables_directory / "03b_candidate_calls_gene_pooled.parquet",
    )
    return int(transcript_call_count), int(gene_call_count)


def prepare_analysis_sites(
    connection: duckdb.DuckDBPyConnection,
    tables_directory: Path,
    minimum_coverage: int,
    minimum_ratio: float,
) -> tuple[int, int, int]:
    """Recompute eligible site summaries from the joined read calls."""
    log("Step 4/7: computing gene-level binary site summaries")
    connection.execute("DROP TABLE IF EXISTS site_binary_summary_all")
    connection.execute(
        """
        CREATE TABLE site_binary_summary_all AS
        SELECT
            gene_id,
            MAX(gene_name) AS gene_name,
            chr,
            gpos,
            strand,
            MAX(eval_coverage) AS eval_coverage,
            MAX(eval_m_calls) AS eval_m_calls,
            MAX(eval_ratio) AS eval_ratio,
            MAX(is_truth_glori) AS is_truth_glori,
            MAX(is_predicted) AS is_predicted,
            MAX(classification) AS classification,
            MAX(glori_ratio) AS glori_ratio,
            COUNT(*)::BIGINT AS readlevel_coverage,
            SUM(is_m)::BIGINT AS binary_m_calls,
            AVG(is_m)::DOUBLE AS binary_ratio,
            AVG(probability_modified)::DOUBLE AS mean_probability,
            COUNT(DISTINCT read_index)::BIGINT AS n_unique_reads,
            SUM(CASE WHEN n_matched_transcripts > 1 THEN 1 ELSE 0 END)::BIGINT
                AS n_calls_multi_transcript_mapped
        FROM candidate_calls_gene
        GROUP BY gene_id, chr, gpos, strand
        """
    )
    all_site_count = scalar(
        connection, "SELECT COUNT(*) FROM site_binary_summary_all"
    )
    connection.execute("DROP TABLE IF EXISTS analysis_sites")
    connection.execute(
        f"""
        CREATE TABLE analysis_sites AS
        SELECT *
        FROM site_binary_summary_all
        WHERE readlevel_coverage >= {minimum_coverage}
          AND binary_ratio >= {minimum_ratio}
        """
    )
    analysis_site_count = scalar(connection, "SELECT COUNT(*) FROM analysis_sites")
    analysis_gene_count = scalar(
        connection, "SELECT COUNT(DISTINCT gene_id) FROM analysis_sites"
    )
    log(
        "Eligible gene-specific sites for pair analysis: "
        f"{analysis_site_count:,} across {analysis_gene_count:,} genes"
    )
    write_query_tsv_gz(
        connection,
        "SELECT * FROM site_binary_summary_all ORDER BY gene_id, chr, gpos, strand",
        tables_directory / "04_site_binary_summary_all.tsv.gz",
    )
    write_query_tsv_gz(
        connection,
        "SELECT * FROM analysis_sites ORDER BY gene_id, chr, gpos, strand",
        tables_directory / "04b_site_binary_summary_eligible.tsv.gz",
    )
    if analysis_site_count < 2:
        raise RuntimeError(
            "Fewer than two sites passed the analysis filters. Pairwise "
            "co-methylation cannot be calculated."
        )

    connection.execute("DROP TABLE IF EXISTS analysis_calls_gene")
    connection.execute(
        """
        CREATE TABLE analysis_calls_gene AS
        SELECT c.*
        FROM candidate_calls_gene AS c
        INNER JOIN analysis_sites AS s
          ON c.gene_id = s.gene_id
         AND c.chr = s.chr
         AND c.gpos = s.gpos
         AND c.strand = s.strand
        """
    )
    return int(all_site_count), int(analysis_site_count), int(analysis_gene_count)


def add_exact_pvalues_in_chunks(
    connection: duckdb.DuckDBPyConnection,
    database_path: Path,
    source_table: str,
    parts_directory: Path,
    vectors_per_chunk: int = 100,
) -> int:
    """Calculate exact right-tailed hypergeometric p-values in bounded chunks."""
    parts_directory.mkdir(parents=True, exist_ok=True)
    for old_part in parts_directory.glob("part_*.parquet"):
        old_part.unlink()

    reader = duckdb.connect(str(database_path))
    cursor = reader.execute(f"SELECT * FROM {source_table}")
    total_rows = 0
    part_index = 0

    try:
        while True:
            frame = cursor.fetch_df_chunk(vectors_per_chunk)
            if frame is None or frame.empty:
                break

            coverage = frame["joint_coverage"].to_numpy(
                dtype=np.int64, copy=False
            )
            site1_modified = frame["n1_m"].to_numpy(dtype=np.int64, copy=False)
            site2_modified = frame["n2_m"].to_numpy(dtype=np.int64, copy=False)
            both_modified = frame["n11_both_m"].to_numpy(
                dtype=np.int64, copy=False
            )

            p_positive = hypergeom.sf(
                both_modified - 1,
                coverage,
                site1_modified,
                site2_modified,
            )
            p_positive = np.where(np.isfinite(p_positive), p_positive, 1.0)
            frame["p_positive"] = p_positive.astype(np.float64)
            frame["pvalue_method"] = (
                "exact_hypergeom_equivalent_to_binary_permutation"
            )

            part_path = parts_directory / f"part_{part_index:06d}.parquet"
            connection.register("_pair_p_chunk", frame)
            connection.execute(
                f"COPY _pair_p_chunk TO {sql_quote(str(part_path))} "
                "(FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            connection.unregister("_pair_p_chunk")

            total_rows += len(frame)
            part_index += 1
            if part_index % 10 == 0:
                log(
                    "Computed exact permutation-equivalent p-values for "
                    f"{total_rows:,} pairs"
                )
    finally:
        reader.close()
    return total_rows
