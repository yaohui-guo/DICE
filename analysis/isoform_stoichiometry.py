#!/usr/bin/env python3
"""Quantify isoform-specific m6A stoichiometry at reference m6A sites.

Read-level m6A probabilities are joined to transcript/genome coordinates and
aggregated separately for each transcript isoform. For every genomic site with
at least two sufficiently covered isoforms, the script reports the maximum
difference in binary m6A ratios. The paper settings are the defaults:
probability threshold 0.5, total site coverage 20, per-isoform coverage 10,
and difference threshold 0.1.

Example:
    python analysis/isoform_stoichiometry.py \
        --read-level /path/to/readlevel.csv \
        --mapping /path/to/transcript_genome_mapping.tsv \
        --glori /path/to/glori_sites.tsv \
        --output-dir analysis_results/isoform
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from itertools import chain
from pathlib import Path


def norm_int(value):
    """Normalize values like '65.0' to int 65."""
    return int(float(str(value).strip()))


def strip_version(transcript_id):
    """ENST000...1 -> ENST000... ; keeps non-versioned IDs unchanged."""
    return re.sub(r"\.\d+$", "", transcript_id)


def open_text(path):
    if path.endswith(".gz"):
        import gzip

        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def parse_gtf_attrs(attr_text):
    attrs = {}
    for item in attr_text.strip().rstrip(";").split(";"):
        item = item.strip()
        if not item:
            continue
        if " " not in item:
            continue
        key, val = item.split(" ", 1)
        attrs[key] = val.strip().strip('"')
    return attrs


def read_gtf_transcript_gene(gtf_path):
    """
    Return transcript -> (gene_id, gene_name) from a GTF/GFF-like file.

    Exact transcript IDs and version-stripped transcript IDs are both stored,
    because read-level CSV, GTF and mapping files often disagree on version suffixes.
    """
    transcript_to_gene = {}
    if not gtf_path:
        return transcript_to_gene

    with open_text(gtf_path) as f:
        for raw in f:
            if not raw or raw.startswith("#"):
                continue
            parts = raw.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            attrs = parse_gtf_attrs(parts[8])
            transcript_id = attrs.get("transcript_id")
            gene_id = attrs.get("gene_id")
            if not transcript_id or not gene_id:
                continue
            gene_name = attrs.get("gene_name", gene_id)
            transcript_to_gene[transcript_id] = (gene_id, gene_name)
            transcript_to_gene.setdefault(strip_version(transcript_id), (gene_id, gene_name))

    return transcript_to_gene


def parse_gene_from_pipe_transcript(transcript_id):
    """
    Parse IDs like:
    transcript_id|gene_id|...|transcript_name|gene_name|length|biotype|
    """
    parts = transcript_id.split("|")
    if len(parts) >= 6 and parts[1] and parts[5]:
        return parts[1], parts[5]
    if len(parts) >= 2 and parts[1]:
        return parts[1], parts[1]
    return None


def gene_for_transcript(transcript_id, transcript_to_gene):
    if transcript_id in transcript_to_gene:
        return transcript_to_gene[transcript_id]
    tid_no_ver = strip_version(transcript_id)
    if tid_no_ver in transcript_to_gene:
        return transcript_to_gene[tid_no_ver]

    embedded_gene = parse_gene_from_pipe_transcript(transcript_id)
    if embedded_gene is not None:
        return embedded_gene

    return tid_no_ver, tid_no_ver


def read_mapping(mapping_path):
    """
    Mapping file columns:
    chr  gpos  strand  transcript  transcript_pos
    """
    mapping = {}
    total = 0
    duplicates = 0
    with open(mapping_path, encoding="utf-8") as f:
        header = f.readline().strip().split()
        if len(header) < 5:
            raise ValueError(
                f"Mapping header has <5 columns: {header}. "
                "Expected: chr gpos strand transcript transcript_pos"
            )

        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            chrom, gpos, strand, transcript, tpos = parts[:5]
            try:
                key = (transcript, norm_int(tpos))
                val = (chrom, norm_int(gpos), strand)
            except ValueError:
                continue
            total += 1
            if key in mapping and mapping[key] != val:
                duplicates += 1
            mapping[key] = val

            key_no_ver = (strip_version(transcript), norm_int(tpos))
            mapping.setdefault(key_no_ver, val)

    return mapping, total, duplicates


def normalized_col_name(name):
    return re.sub(r"[^a-z0-9]+", "", name.strip().lower())


def is_float_text(value):
    try:
        float(value)
        return True
    except ValueError:
        return False


def find_column(header, explicit_name, candidates, required_label):
    normalized = {normalized_col_name(name): i for i, name in enumerate(header)}
    if explicit_name:
        key = normalized_col_name(explicit_name)
        if key not in normalized:
            raise ValueError(
                f"GLORI column '{explicit_name}' was requested for {required_label}, "
                f"but header columns are: {header}"
            )
        return normalized[key]

    for name in candidates:
        key = normalized_col_name(name)
        if key in normalized:
            return normalized[key]
    return None


def read_glori_sites(
    glori_path,
    glori_positive_cutoff,
    glori_min_coverage,
    glori_chr_col=None,
    glori_pos_col=None,
    glori_strand_col=None,
    glori_value_col=None,
    glori_coverage_col=None,
):
    """
    GLORI file columns with header are auto-detected when possible.
    Without a header, expected columns are:
    chr  gpos  strand  value  [coverage]

    If a GLORI coverage column exists and glori_min_coverage > 0, sites with
    GLORI coverage below the threshold are excluded.
    """
    glori_value = {}
    glori_coverage = {}
    glori_positive = set()
    total = 0
    kept = 0
    low_coverage = 0
    bad_rows = 0
    missing_coverage = 0

    chr_candidates = ["chr", "chrom", "chromosome"]
    pos_candidates = ["gpos", "pos", "position", "site", "sites", "start"]
    strand_candidates = ["strand"]
    value_candidates = [
        "value",
        "ratio",
        "avgratio",
        "avg_ratio",
        "m6aratio",
        "m6a_ratio",
        "level",
        "stoichiometry",
    ]
    coverage_candidates = [
        "coverage",
        "cov",
        "depth",
        "reads",
        "nreads",
        "n_reads",
        "totalreads",
        "total_reads",
        "totalcoverage",
        "total_coverage",
        "totalcov",
        "agcov",
        "acov",
        "tcov",
        "validcoverage",
        "validcov",
    ]

    with open(glori_path, encoding="utf-8") as f:
        first_data_line = None
        for raw in f:
            if raw.strip():
                first_data_line = raw
                break

        if first_data_line is None:
            return glori_value, glori_positive, glori_coverage, {
                "rows": total,
                "kept_after_coverage": kept,
                "low_coverage": low_coverage,
                "bad_rows": bad_rows,
                "missing_coverage": missing_coverage,
            }

        first_parts = first_data_line.strip().split()
        has_header = len(first_parts) >= 4 and not is_float_text(first_parts[1])

        if has_header:
            header = first_parts
            chr_idx = find_column(header, glori_chr_col, chr_candidates, "chromosome")
            pos_idx = find_column(header, glori_pos_col, pos_candidates, "position")
            strand_idx = find_column(header, glori_strand_col, strand_candidates, "strand")
            value_idx = find_column(header, glori_value_col, value_candidates, "GLORI value")
            coverage_idx = find_column(
                header, glori_coverage_col, coverage_candidates, "GLORI coverage"
            )
            missing = [
                name
                for name, idx in [
                    ("chromosome", chr_idx),
                    ("position", pos_idx),
                    ("strand", strand_idx),
                    ("GLORI value", value_idx),
                ]
                if idx is None
            ]
            if missing:
                raise ValueError(
                    f"Could not identify GLORI columns for: {', '.join(missing)}. "
                    "Use --glori-chr-col/--glori-pos-col/--glori-strand-col/--glori-value-col."
                )
            if coverage_idx is None and glori_min_coverage > 0:
                raise ValueError(
                    "Could not identify a GLORI coverage column, but --glori-min-coverage "
                    f"is {glori_min_coverage}. Use --glori-coverage-col, or set "
                    "--glori-min-coverage 0 to disable this filter."
                )
            data_iter = f
        else:
            chr_idx, pos_idx, strand_idx, value_idx = 0, 1, 2, 3
            coverage_idx = 4 if len(first_parts) >= 5 else None
            if coverage_idx is None and glori_min_coverage > 0:
                raise ValueError(
                    "Headerless GLORI input must have at least 5 columns "
                    "(chr gpos strand value coverage) when --glori-min-coverage > 0."
                )
            data_iter = chain([first_data_line], f)

        for raw in data_iter:
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            max_idx = max(i for i in [chr_idx, pos_idx, strand_idx, value_idx, coverage_idx] if i is not None)
            if len(parts) <= max_idx:
                bad_rows += 1
                continue
            chrom = parts[chr_idx]
            gpos = parts[pos_idx]
            strand = parts[strand_idx]
            value = parts[value_idx]
            try:
                gpos_i = norm_int(gpos)
                val = float(value)
            except ValueError:
                bad_rows += 1
                continue

            coverage = math.nan
            if coverage_idx is not None:
                try:
                    coverage = float(parts[coverage_idx])
                except ValueError:
                    bad_rows += 1
                    continue
                if coverage < glori_min_coverage:
                    total += 1
                    low_coverage += 1
                    continue
            elif glori_min_coverage > 0:
                missing_coverage += 1
                continue

            site = (chrom, gpos_i, strand)
            total += 1
            kept += 1
            glori_value[site] = val
            glori_coverage[site] = coverage
            if val >= glori_positive_cutoff:
                glori_positive.add(site)

    return glori_value, glori_positive, glori_coverage, {
        "rows": total,
        "kept_after_coverage": kept,
        "low_coverage": low_coverage,
        "bad_rows": bad_rows,
        "missing_coverage": missing_coverage,
    }


def readlevel_to_isoform_counts(
    read_level_path,
    mapping,
    glori_sites,
    transcript_to_gene,
    prob_threshold,
    m6a_pos_offset,
):
    """
    Aggregate read-level probabilities to transcript-isoform-specific sites.

    site_key: (gene_id, gene_name, chrom, gpos, strand)
    isoform_key: transcript_id
    """
    site_isoform_counts = defaultdict(
        lambda: defaultdict(lambda: {"coverage": 0, "prob_sum": 0.0, "M": 0, "A": 0})
    )
    total_rows = 0
    bad_rows = 0
    missing_mapping = 0
    not_in_glori = 0
    used_rows = 0
    missing_examples = []

    with open(read_level_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"transcript_id", "transcript_position", "read_index", "probability_modified"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"read-level CSV missing required columns. Need {sorted(required)}, "
                f"got {reader.fieldnames}"
            )

        for row in reader:
            total_rows += 1
            try:
                transcript_id = row["transcript_id"].strip()
                raw_pos = norm_int(row["transcript_position"])
                tpos = raw_pos + m6a_pos_offset
                prob = float(row["probability_modified"])
            except (ValueError, KeyError):
                bad_rows += 1
                continue

            loc = mapping.get((transcript_id, tpos))
            if loc is None:
                loc = mapping.get((strip_version(transcript_id), tpos))
            if loc is None:
                missing_mapping += 1
                if len(missing_examples) < 20:
                    missing_examples.append(
                        (transcript_id, raw_pos, tpos, row.get("read_index", ""))
                    )
                continue

            if loc not in glori_sites:
                not_in_glori += 1
                continue

            if not math.isfinite(prob) or not 0.0 <= prob <= 1.0:
                bad_rows += 1
                continue
            gene_id, gene_name = gene_for_transcript(transcript_id, transcript_to_gene)
            site_key = (gene_id, gene_name, loc[0], loc[1], loc[2])
            cnt = site_isoform_counts[site_key][transcript_id]
            cnt["coverage"] += 1
            cnt["prob_sum"] += prob
            if prob >= prob_threshold:
                cnt["M"] += 1
            else:
                cnt["A"] += 1
            used_rows += 1

    stats = {
        "read_rows_total": total_rows,
        "read_rows_bad": bad_rows,
        "read_rows_missing_mapping": missing_mapping,
        "read_rows_not_in_glori": not_in_glori,
        "read_rows_used": used_rows,
        "missing_mapping_examples": missing_examples,
    }
    return site_isoform_counts, stats


def summarize_isoform_differences(
    site_isoform_counts,
    glori_value,
    glori_positive,
    glori_coverage,
    min_site_coverage,
    min_isoform_coverage,
    min_isoforms,
    diff_threshold,
):
    isoform_rows = []
    locus_rows = []
    diff_values = []
    loci_with_large_diff = 0
    max_diff = float("nan")
    max_diff_locus = None
    sites_below_min_coverage = 0

    for site_key, isoform_counts in site_isoform_counts.items():
        gene_id, gene_name, chrom, gpos, strand = site_key
        site = (chrom, gpos, strand)
        site_total_coverage = sum(cnt["coverage"] for cnt in isoform_counts.values())
        if site_total_coverage < min_site_coverage:
            sites_below_min_coverage += 1
            continue

        usable = []

        for transcript_id, cnt in isoform_counts.items():
            coverage = cnt["coverage"]
            if coverage < min_isoform_coverage:
                continue
            mean_prob = cnt["prob_sum"] / coverage if coverage else float("nan")
            m_ratio = cnt["M"] / coverage if coverage else float("nan")
            usable.append((transcript_id, coverage, cnt["M"], cnt["A"], mean_prob, m_ratio))

            isoform_rows.append(
                {
                    "gene_id": gene_id,
                    "gene_name": gene_name,
                    "chr": chrom,
                    "gpos": gpos,
                    "strand": strand,
                    "transcript_id": transcript_id,
                    "site_total_coverage": site_total_coverage,
                    "coverage": coverage,
                    "M_count": cnt["M"],
                    "A_count": cnt["A"],
                    "mean_probability": mean_prob,
                    "m_ratio": m_ratio,
                    "glori_value": glori_value.get(site, math.nan),
                    "glori_coverage": glori_coverage.get(site, math.nan),
                    "glori_positive": int(site in glori_positive),
                }
            )

        if len(usable) < min_isoforms:
            continue

        mean_probs = [x[4] for x in usable]
        m_ratios = [x[5] for x in usable]
        diff_mean_prob = max(mean_probs) - min(mean_probs)
        diff_m_ratio = max(m_ratios) - min(m_ratios)
        diff_values.append(diff_m_ratio)
        if diff_m_ratio > diff_threshold:
            loci_with_large_diff += 1
        if math.isnan(max_diff) or diff_m_ratio > max_diff:
            max_diff = diff_m_ratio
            max_diff_locus = (gene_name, chrom, gpos, strand)

        max_iso = max(usable, key=lambda x: x[5])
        min_iso = min(usable, key=lambda x: x[5])
        locus_rows.append(
            {
                "gene_id": gene_id,
                "gene_name": gene_name,
                "chr": chrom,
                "gpos": gpos,
                "strand": strand,
                "n_isoforms": len(usable),
                "site_total_coverage": site_total_coverage,
                "usable_isoform_coverage": sum(x[1] for x in usable),
                "max_mean_probability": max(mean_probs),
                "min_mean_probability": min(mean_probs),
                "diff_mean_probability": diff_mean_prob,
                "max_m_ratio": max(m_ratios),
                "min_m_ratio": min(m_ratios),
                "diff_m_ratio": diff_m_ratio,
                "max_isoform": max_iso[0],
                "min_isoform": min_iso[0],
                "glori_value": glori_value.get(site, math.nan),
                "glori_coverage": glori_coverage.get(site, math.nan),
                "glori_positive": int(site in glori_positive),
            }
        )

    locus_rows.sort(key=lambda r: (-r["diff_m_ratio"], r["gene_name"], r["chr"], r["gpos"]))
    isoform_rows.sort(key=lambda r: (r["gene_name"], r["chr"], r["gpos"], r["transcript_id"]))

    summary = {
        "qualified_gene_loci": len(locus_rows),
        "sites_below_min_site_coverage": sites_below_min_coverage,
        "loci_diff_gt_threshold": loci_with_large_diff,
        "diff_threshold": diff_threshold,
        "fraction_diff_gt_threshold": (
            loci_with_large_diff / len(locus_rows) if locus_rows else 0.0
        ),
        "max_diff_m_ratio": max_diff,
        "max_diff_locus": max_diff_locus,
        "mean_diff_m_ratio": (
            sum(diff_values) / len(diff_values) if diff_values else float("nan")
        ),
    }
    return isoform_rows, locus_rows, summary


def write_dict_tsv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_metrics(path, args, mapping_stats, glori_stats, read_stats, summary):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"read_level_file\t{args.read_level}\n")
        f.write(f"mapping_file\t{args.mapping}\n")
        f.write(f"gtf_file\t{args.gtf or 'NA'}\n")
        f.write(f"glori_file\t{args.glori}\n")
        f.write(f"prob_threshold\t{args.prob_threshold}\n")
        f.write(f"m6a_pos_offset\t{args.m6a_pos_offset}\n")
        f.write(f"glori_positive_cutoff\t{args.glori_positive_cutoff}\n")
        f.write(f"glori_min_coverage\t{args.glori_min_coverage}\n")
        f.write(f"min_site_coverage\t{args.min_site_coverage}\n")
        f.write(f"min_isoform_coverage\t{args.min_isoform_coverage}\n")
        f.write(f"min_isoforms\t{args.min_isoforms}\n")
        f.write(f"diff_threshold\t{args.diff_threshold}\n")
        f.write(f"mapping_rows\t{mapping_stats['rows']}\n")
        f.write(f"mapping_conflicting_duplicates\t{mapping_stats['duplicates']}\n")
        for key, value in glori_stats.items():
            f.write(f"glori_{key}\t{value}\n")
        for key, value in read_stats.items():
            if key == "missing_mapping_examples":
                continue
            f.write(f"{key}\t{value}\n")
        for key, value in summary.items():
            f.write(f"{key}\t{value}\n")
        if read_stats["missing_mapping_examples"]:
            f.write("missing_mapping_examples\ttranscript_id,csv_pos,shifted_pos,read_index\n")
            for item in read_stats["missing_mapping_examples"]:
                f.write("missing_mapping_example\t" + ",".join(map(str, item)) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Quantify isoform-specific m6A stoichiometry differences at "
            "GLORI-annotated sites."
        )
    )
    parser.add_argument(
        "--read-level",
        required=True,
        help=(
            "CSV containing transcript_id, transcript_position, read_index, "
            "and probability_modified"
        ),
    )
    parser.add_argument(
        "--mapping",
        required=True,
        help="TSV containing chr, gpos, strand, transcript, and transcript_pos",
    )
    parser.add_argument("--glori", required=True, help="GLORI site file: chr gpos strand value")
    parser.add_argument(
        "--gtf",
        default=None,
        help=(
            "Optional GTF/GTF.gz for transcript_id -> gene_id/gene_name. "
            "Not needed when transcript_id already contains pipe-delimited gene fields."
        ),
    )
    parser.add_argument(
        "--prob-threshold",
        type=float,
        default=0.5,
        help="Read-level probability threshold for binary M ratio (default: 0.5)",
    )
    parser.add_argument(
        "--m6a-pos-offset",
        type=int,
        default=0,
        help="Offset applied to read-level transcript_position before mapping (default: 0)",
    )
    parser.add_argument(
        "--glori-positive-cutoff",
        type=float,
        default=0.1,
        help="GLORI value threshold for positive site (default: 0.1)",
    )
    parser.add_argument(
        "--glori-min-coverage",
        type=float,
        default=0,
        help=(
            "Minimum GLORI-provided site coverage if the GLORI file has a coverage column "
            "(default: 0, disabled)"
        ),
    )
    parser.add_argument("--glori-chr-col", default=None, help="GLORI chromosome column name")
    parser.add_argument("--glori-pos-col", default=None, help="GLORI genomic position column name")
    parser.add_argument("--glori-strand-col", default=None, help="GLORI strand column name")
    parser.add_argument("--glori-value-col", default=None, help="GLORI ratio/value column name")
    parser.add_argument("--glori-coverage-col", default=None, help="GLORI coverage column name")
    parser.add_argument(
        "--min-site-coverage",
        type=int,
        default=20,
        help="Minimum total read-level coverage at a GLORI genomic site (default: 20)",
    )
    parser.add_argument(
        "--min-isoform-coverage",
        type=int,
        default=10,
        help="Minimum reads required for one transcript isoform at a locus (default: 10)",
    )
    parser.add_argument(
        "--min-isoforms",
        type=int,
        default=2,
        help="Minimum covered isoforms required to compare one gene locus (default: 2)",
    )
    parser.add_argument(
        "--diff-threshold",
        type=float,
        default=0.1,
        help="Threshold for reporting widespread isoform difference (default: 0.1)",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Output directory",
    )
    args = parser.parse_args()

    if not 0.0 <= args.prob_threshold <= 1.0:
        parser.error("--prob-threshold must be within [0, 1]")
    if args.min_site_coverage < 1 or args.min_isoform_coverage < 1:
        parser.error("Coverage thresholds must be positive")
    if args.min_isoforms < 2:
        parser.error("--min-isoforms must be at least 2")
    if not 0.0 <= args.diff_threshold <= 1.0:
        parser.error("--diff-threshold must be within [0, 1]")

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    out_isoform_tsv = output_dir / "isoform_site_stoichiometry.tsv"
    out_locus_tsv = output_dir / "isoform_locus_difference.tsv"
    out_metrics_txt = output_dir / "isoform_difference_metrics.txt"

    transcript_to_gene = read_gtf_transcript_gene(args.gtf)
    mapping, mapping_rows, mapping_dupes = read_mapping(args.mapping)
    glori_value, glori_positive, glori_coverage, glori_stats = read_glori_sites(
        args.glori,
        args.glori_positive_cutoff,
        args.glori_min_coverage,
        args.glori_chr_col,
        args.glori_pos_col,
        args.glori_strand_col,
        args.glori_value_col,
        args.glori_coverage_col,
    )
    glori_sites = set(glori_value)

    site_isoform_counts, read_stats = readlevel_to_isoform_counts(
        args.read_level,
        mapping,
        glori_sites,
        transcript_to_gene,
        args.prob_threshold,
        args.m6a_pos_offset,
    )
    isoform_rows, locus_rows, summary = summarize_isoform_differences(
        site_isoform_counts,
        glori_value,
        glori_positive,
        glori_coverage,
        args.min_site_coverage,
        args.min_isoform_coverage,
        args.min_isoforms,
        args.diff_threshold,
    )

    isoform_fields = [
        "gene_id",
        "gene_name",
        "chr",
        "gpos",
        "strand",
        "transcript_id",
        "site_total_coverage",
        "coverage",
        "M_count",
        "A_count",
        "mean_probability",
        "m_ratio",
        "glori_value",
        "glori_coverage",
        "glori_positive",
    ]
    locus_fields = [
        "gene_id",
        "gene_name",
        "chr",
        "gpos",
        "strand",
        "n_isoforms",
        "site_total_coverage",
        "usable_isoform_coverage",
        "max_mean_probability",
        "min_mean_probability",
        "diff_mean_probability",
        "max_m_ratio",
        "min_m_ratio",
        "diff_m_ratio",
        "max_isoform",
        "min_isoform",
        "glori_value",
        "glori_coverage",
        "glori_positive",
    ]
    write_dict_tsv(out_isoform_tsv, isoform_rows, isoform_fields)
    write_dict_tsv(out_locus_tsv, locus_rows, locus_fields)
    write_metrics(
        out_metrics_txt,
        args,
        {"rows": mapping_rows, "duplicates": mapping_dupes},
        {**glori_stats, "positive_sites": len(glori_positive)},
        read_stats,
        summary,
    )

    print("Done.")
    print(f"Per-isoform site table: {out_isoform_tsv}")
    print(f"Locus difference table: {out_locus_tsv}")
    print(f"Metrics summary:       {out_metrics_txt}")
    print(
        "Qualified gene loci: "
        f"{summary['qualified_gene_loci']} | "
        f"diff>{args.diff_threshold}: {summary['loci_diff_gt_threshold']} "
        f"({summary['fraction_diff_gt_threshold']:.4%}) | "
        f"max_diff_m_ratio={summary['max_diff_m_ratio']}"
    )
    if summary["max_diff_locus"] is not None:
        gene_name, chrom, gpos, strand = summary["max_diff_locus"]
        print(f"Max-diff locus: {gene_name} {chrom}:{gpos}:{strand}")
    if read_stats["read_rows_missing_mapping"] > 0:
        print(
            "[WARN] Some read-level rows had no transcript->genome mapping. "
            f"See {out_metrics_txt} for examples.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)
