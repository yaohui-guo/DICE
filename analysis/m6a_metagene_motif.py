#!/usr/bin/env python3
"""Analyze the metagene distribution and sequence context of m6A sites.

The site table must contain ``chr``, ``gpos``, ``strand``, ``classification``,
``ratio``, and ``coverage``. Positive sites are selected from the requested
classification values, mapped to the longest coding transcript per gene, and
filtered using the reported ratio and coverage thresholds. Genomic positions
and GTF coordinates are interpreted as one-based and inclusive. Sequence
windows on the minus strand are reverse complemented so every motif is
reported in transcript orientation.

Example:
    python analysis/m6a_metagene_motif.py \
        --sites /path/to/sites.tsv \
        --gtf /path/to/annotation.gtf.gz \
        --fasta /path/to/reference.fa \
        --out-prefix analysis_results/hela
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from pyfaidx import Fasta
from scipy.stats import gaussian_kde


def open_text(path):
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "rt", encoding="utf-8")


def parse_gtf_attrs(attr_string):
    attrs = {}
    for item in attr_string.strip().split(";"):
        item = item.strip()
        if not item:
            continue
        if " " in item:
            key, val = item.split(" ", 1)
            attrs[key] = val.strip().strip('"')
    return attrs


def revcomp(seq):
    table = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return seq.translate(table)[::-1].upper()


def normalize_chrom(chrom, chrom_set):
    chrom = str(chrom)
    if chrom in chrom_set:
        return chrom
    if chrom.startswith("chr") and chrom[3:] in chrom_set:
        return chrom[3:]
    if (not chrom.startswith("chr")) and ("chr" + chrom) in chrom_set:
        return "chr" + chrom
    return chrom


def filter_sites(df, args):
    df = df.copy()

    required = {"classification", "ratio", "coverage"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Site table is missing columns: {sorted(missing)}")
    keep = {value for value in args.classification_values.split(",") if value}
    if not keep:
        raise ValueError("--classification-values must contain at least one value")
    mask = df["classification"].astype(str).isin(keep)
    mask &= pd.to_numeric(df["ratio"], errors="coerce") >= args.ratio_min
    mask &= pd.to_numeric(df["coverage"], errors="coerce") >= args.coverage_min

    out = df.loc[mask].copy()
    out["gpos"] = pd.to_numeric(out["gpos"], errors="raise").astype(int)
    out["site_id"] = np.arange(len(out))
    return out


# ------------------------
# GTF transcript model
# ------------------------

def parse_gtf(gtf_path):
    transcripts = {}

    with open_text(gtf_path) as f:
        for line in f:
            if not line or line.startswith("#"):
                continue

            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue

            chrom, _source, feature, start, end, _score, strand, _frame, attrs_raw = parts
            if feature not in {"exon", "CDS"}:
                continue

            attrs = parse_gtf_attrs(attrs_raw)
            tid = attrs.get("transcript_id")
            gid = attrs.get("gene_id")
            if tid is None or gid is None:
                continue

            gene_name = attrs.get("gene_name", gid)
            tx_type = (
                attrs.get("transcript_type")
                or attrs.get("transcript_biotype")
                or attrs.get("gene_type")
                or attrs.get("gene_biotype")
                or ""
            )

            rec = transcripts.setdefault(
                tid,
                {
                    "transcript_id": tid,
                    "gene_id": gid,
                    "gene_name": gene_name,
                    "transcript_type": tx_type,
                    "chrom": chrom,
                    "strand": strand,
                    "exons": [],
                    "cds": [],
                },
            )

            s = int(start)
            e = int(end)

            if feature == "exon":
                rec["exons"].append((s, e))
            elif feature == "CDS":
                rec["cds"].append((s, e))

    return transcripts


def genomic_to_tpos(exon_maps, strand, gpos):
    """
    Convert 1-based genomic position to 0-based transcript position.
    transcript position is always in transcript 5'->3' direction.
    """
    for s, e, offset in exon_maps:
        if s <= gpos <= e:
            if strand == "+":
                return offset + (gpos - s)
            else:
                return offset + (e - gpos)
    return None


def build_transcript_models(transcripts):
    models = {}

    for tid, rec in transcripts.items():
        if not rec["exons"] or not rec["cds"]:
            continue

        strand = rec["strand"]

        # Exons are ordered in transcript 5' -> 3' direction.
        if strand == "+":
            ordered_exons = sorted(rec["exons"], key=lambda x: x[0])
        else:
            ordered_exons = sorted(rec["exons"], key=lambda x: x[0], reverse=True)

        exon_maps = []
        offset = 0
        for s, e in ordered_exons:
            exon_maps.append((s, e, offset))
            offset += e - s + 1

        tx_len = offset

        cds_tcoords = []
        for s, e in rec["cds"]:
            ts = genomic_to_tpos(exon_maps, strand, s)
            te = genomic_to_tpos(exon_maps, strand, e)
            if ts is not None:
                cds_tcoords.append(ts)
            if te is not None:
                cds_tcoords.append(te)

        if not cds_tcoords:
            continue

        cds_start = min(cds_tcoords)
        cds_end = max(cds_tcoords) + 1  # half-open transcript coordinate

        if cds_end <= cds_start:
            continue

        model = dict(rec)
        model["exon_maps"] = exon_maps
        model["tx_len"] = tx_len
        model["cds_start"] = cds_start
        model["cds_end"] = cds_end
        model["utr5_len"] = cds_start
        model["cds_len"] = cds_end - cds_start
        model["utr3_len"] = tx_len - cds_end

        models[tid] = model

    return models


def choose_representative_transcripts(models):
    """
    Pick one transcript per gene.
    Default: longest coding transcript.
    """
    best = {}
    for tid, m in models.items():
        gid = m["gene_id"]
        key = (m["tx_len"], m["cds_len"], tid)
        if gid not in best or key > best[gid][0]:
            best[gid] = (key, tid)
    return {tid for _, tid in best.values()}


def build_exon_bin_index(models, selected_tids, bin_size):
    index = defaultdict(list)
    chroms = set()

    for tid in selected_tids:
        m = models[tid]
        chrom = m["chrom"]
        strand = m["strand"]
        chroms.add(chrom)

        for s, e, offset in m["exon_maps"]:
            for b in range(s // bin_size, e // bin_size + 1):
                index[(chrom, strand, b)].append((s, e, tid))

    return index, chroms


def classify_and_scale(model, tpos):
    """
    Scale each transcript region to length 1:
      5'UTR: [0,1)
      CDS  : [1,2)
      3'UTR: [2,3]
    """
    cds_start = model["cds_start"]
    cds_end = model["cds_end"]

    if tpos < cds_start:
        if model["utr5_len"] <= 0:
            return None, None
        return "5UTR", tpos / model["utr5_len"]

    if tpos < cds_end:
        if model["cds_len"] <= 0:
            return None, None
        return "CDS", 1 + (tpos - cds_start) / model["cds_len"]

    if model["utr3_len"] <= 0:
        return None, None
    return "3UTR", 2 + (tpos - cds_end) / model["utr3_len"]


def map_sites_to_metagene(sites, models, index, gtf_chroms, bin_size):
    rows = []

    for row in sites.itertuples(index=False):
        chrom_raw = str(getattr(row, "chr"))
        chrom = normalize_chrom(chrom_raw, gtf_chroms)
        gpos = int(getattr(row, "gpos"))
        strand = str(getattr(row, "strand"))
        site_id = int(getattr(row, "site_id"))

        candidates = index.get((chrom, strand, gpos // bin_size), [])

        seen_tids = set()
        for s, e, tid in candidates:
            if tid in seen_tids:
                continue
            if not (s <= gpos <= e):
                continue

            seen_tids.add(tid)
            m = models[tid]

            tpos = genomic_to_tpos(m["exon_maps"], m["strand"], gpos)
            if tpos is None:
                continue

            region, x = classify_and_scale(m, tpos)
            if region is None:
                continue

            rows.append(
                {
                    "site_id": site_id,
                    "chr": chrom_raw,
                    "gpos": gpos,
                    "strand": strand,
                    "transcript_id": tid,
                    "gene_id": m["gene_id"],
                    "gene_name": m["gene_name"],
                    "transcript_pos_0based": tpos,
                    "region": region,
                    "metagene_x": x,
                    "tx_len": m["tx_len"],
                    "utr5_len": m["utr5_len"],
                    "cds_len": m["cds_len"],
                    "utr3_len": m["utr3_len"],
                    "cds_start_0based": m["cds_start"],
                    "cds_end_0based_exclusive": m["cds_end"],
                }
            )

    mapped = pd.DataFrame(rows)
    if mapped.empty:
        return mapped

    extra_cols = []
    for c in ["coverage", "m_calls", "ratio", "is_truth_glori", "is_predicted", "classification", "glori_ratio"]:
        if c in sites.columns:
            extra_cols.append(c)

    if extra_cols:
        mapped = mapped.merge(sites[["site_id"] + extra_cols], on="site_id", how="left")

    return mapped


def plot_metagene_density(mapped, out_prefix, title, bw_method=None, dpi=300):
    x = mapped["metagene_x"].dropna().to_numpy(float)
    x = x[(x >= 0) & (x <= 3)]

    if len(x) < 2:
        raise ValueError("Not enough mapped sites to plot density")

    grid = np.linspace(0, 3, 900)
    kde = gaussian_kde(x, bw_method=bw_method)
    density = kde(grid)

    fig, ax = plt.subplots(figsize=(5.4, 4.5))
    ax.fill_between(grid, density, alpha=0.45)
    ax.plot(grid, density, linewidth=1.2)

    for v in [0, 1, 2, 3]:
        ax.axvline(v, linestyle="--", linewidth=1.0)

    ax.set_xlim(0, 3)
    ax.set_xticks([0.5, 1.5, 2.5])
    ax.set_xticklabels(["5'UTR", "CDS", "3'UTR"], fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(title, fontsize=14)

    ymax = float(np.nanmax(density))
    bar_h = ymax * 0.045
    bar_y = -ymax * 0.10
    ax.add_patch(Rectangle((0, bar_y), 1, bar_h, alpha=0.35, clip_on=False))
    ax.add_patch(Rectangle((1, bar_y), 1, bar_h, alpha=0.35, clip_on=False))
    ax.add_patch(Rectangle((2, bar_y), 1, bar_h, alpha=0.35, clip_on=False))
    ax.set_ylim(bar_y * 1.8, ymax * 1.08)
    ax.grid(alpha=0.2)
    fig.tight_layout()

    png = str(out_prefix) + ".metagene_density.png"
    pdf = str(out_prefix) + ".metagene_density.pdf"
    fig.savefig(png, dpi=dpi)
    fig.savefig(pdf)
    plt.close(fig)

    return png, pdf


# ------------------------
# Motif extraction / logo
# ------------------------

def extract_motif_sequences(sites, fasta_path, flank):
    fa = Fasta(str(fasta_path), as_raw=True, sequence_always_upper=True)
    fasta_chroms = set(fa.keys())

    rows = []
    window_len = 2 * flank + 1

    for row in sites.itertuples(index=False):
        chrom_raw = str(getattr(row, "chr"))
        chrom = normalize_chrom(chrom_raw, fasta_chroms)
        if chrom not in fa:
            continue

        gpos = int(getattr(row, "gpos"))
        strand = str(getattr(row, "strand"))
        site_id = int(getattr(row, "site_id"))

        start1 = gpos - flank
        end1 = gpos + flank

        if start1 < 1:
            continue
        if end1 > len(fa[chrom]):
            continue

        # pyfaidx is 0-based, end-exclusive.
        seq = str(fa[chrom][start1 - 1:end1]).upper()
        if len(seq) != window_len:
            continue

        if strand == "-":
            seq = revcomp(seq)

        rows.append(
            {
                "site_id": site_id,
                "chr": chrom_raw,
                "gpos": gpos,
                "strand": strand,
                "sequence": seq,
                "center_base": seq[flank],
            }
        )

    seq_df = pd.DataFrame(rows)
    if seq_df.empty:
        return seq_df

    extra_cols = []
    for c in ["coverage", "m_calls", "ratio", "is_truth_glori", "is_predicted", "classification", "glori_ratio"]:
        if c in sites.columns:
            extra_cols.append(c)

    if extra_cols:
        seq_df = seq_df.merge(sites[["site_id"] + extra_cols], on="site_id", how="left")

    return seq_df


def make_logo_matrix(seq_df):
    """
    Return a probability matrix suitable for logomaker.
    Columns: A,C,G,T
    Rows: positions 1..L
    """
    seqs = seq_df["sequence"].astype(str).tolist()
    if not seqs:
        return pd.DataFrame()

    L = len(seqs[0])
    bases = ["A", "C", "G", "T"]
    mat = []

    for i in range(L):
        col = [s[i].upper() for s in seqs]
        total = sum(1 for b in col if b in bases)
        row = {}
        for b in bases:
            row[b] = sum(1 for x in col if x == b) / total if total else 0.0
        mat.append(row)

    df = pd.DataFrame(mat)
    df.index = np.arange(1, L + 1)
    return df


def write_base_counts(seq_df, out_path):
    seqs = seq_df["sequence"].astype(str).tolist()
    if not seqs:
        pd.DataFrame().to_csv(out_path, sep="\t", index=False)
        return

    L = len(seqs[0])
    bases = ["A", "C", "G", "T", "N"]
    rows = []

    for i in range(L):
        col = [s[i].upper() for s in seqs]
        for b in bases:
            rows.append(
                {
                    "position": i + 1,
                    "base": b,
                    "count": sum(1 for x in col if x == b),
                    "fraction": sum(1 for x in col if x == b) / len(col),
                }
            )

    pd.DataFrame(rows).to_csv(out_path, sep="\t", index=False)


def plot_motif_logo(seq_df, out_prefix, title, flank, dpi=300):
    try:
        import logomaker
    except ImportError as e:
        raise ImportError(
            "Motif plotting requires logomaker. Install it with: pip install logomaker"
        ) from e

    logo_mat = make_logo_matrix(seq_df)
    if logo_mat.empty:
        raise ValueError("No sequences available for motif logo")

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    color_scheme = {
        "A": "#2ca02c",
        "C": "#1f77b4",
        "G": "#f1b31c",
        "T": "#d62728",
    }

    logomaker.Logo(
        logo_mat,
        ax=ax,
        color_scheme=color_scheme,
        font_name="DejaVu Sans",
        fade_below=0.0,
        stack_order="big_on_top",
    )

    center = flank + 1
    ax.axvline(center, linestyle="--", color="black", linewidth=1.0, alpha=0.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Probability")
    ax.set_xlabel("Position")
    ax.set_title(f"{title} (n={len(seq_df):,})")
    ax.set_xticks(range(1, 2 * flank + 2))
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    png = str(out_prefix) + ".motif_logo.png"
    pdf = str(out_prefix) + ".motif_logo.pdf"
    fig.savefig(png, dpi=dpi)
    fig.savefig(pdf)
    plt.close(fig)

    return png, pdf


# ------------------------
# Main
# ------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Draw metagene density and strand-aware motif logo for m6A sites."
    )

    parser.add_argument("--sites", required=True, help="site-level TSV")
    parser.add_argument("--gtf", required=True, help="matched GTF/GTF.gz")
    parser.add_argument("--fasta", required=True, help="matched reference FASTA")
    parser.add_argument("--out-prefix", required=True, help="output prefix")

    parser.add_argument("--classification-values", default="TP,FP")
    parser.add_argument("--ratio-min", type=float, default=0.1)
    parser.add_argument("--coverage-min", type=int, default=20)
    parser.add_argument("--bin-size", type=int, default=100000)
    parser.add_argument("--kde-bw", type=float, default=None, help="e.g. 0.15; default scipy automatic")
    parser.add_argument("--motif-flank", type=int, default=4, help="4 gives 9-mer; 5 gives 11-mer")
    parser.add_argument("--metagene-title", default="m6A distribution across transcript regions")
    parser.add_argument("--motif-title", default="Sequence motif around m6A sites")
    parser.add_argument("--dpi", type=int, default=300)

    args = parser.parse_args()
    if not 0.0 <= args.ratio_min <= 1.0:
        parser.error("--ratio-min must be within [0, 1]")
    if args.coverage_min < 1:
        parser.error("--coverage-min must be positive")
    if args.bin_size < 1:
        parser.error("--bin-size must be positive")
    if args.motif_flank < 1:
        parser.error("--motif-flank must be positive")
    if args.dpi < 1:
        parser.error("--dpi must be positive")
    if args.kde_bw is not None and args.kde_bw <= 0:
        parser.error("--kde-bw must be positive")
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    print("[1/8] Reading and filtering sites")
    sites = pd.read_csv(args.sites, sep="\t", dtype={"chr": str, "strand": str})
    required = {"chr", "gpos", "strand"}
    missing = required - set(sites.columns)
    if missing:
        raise ValueError(f"Site file missing columns: {missing}")
    sites_f = filter_sites(sites, args)
    print(f"  Input sites: {len(sites):,}")
    print(f"  Filtered sites: {len(sites_f):,}")

    print("[2/8] Parsing GTF")
    transcripts = parse_gtf(args.gtf)
    models = build_transcript_models(transcripts)
    print(f"  Coding transcript models: {len(models):,}")

    selected_tids = choose_representative_transcripts(models)
    print(f"  Representative transcripts selected: {len(selected_tids):,}")

    print("[3/8] Building exon index")
    index, gtf_chroms = build_exon_bin_index(models, selected_tids, args.bin_size)

    print("[4/8] Mapping sites to scaled 5UTR/CDS/3UTR positions")
    mapped = map_sites_to_metagene(sites_f, models, index, gtf_chroms, args.bin_size)
    if mapped.empty:
        raise RuntimeError("No site mapped to transcript regions. Check genome build, chr naming, and strand.")
    mapped = mapped.drop_duplicates(["site_id", "transcript_id"])
    mapped_path = str(out_prefix) + ".metagene_mapped_sites.tsv.gz"
    mapped.to_csv(mapped_path, sep="\t", index=False, compression="gzip")
    print(f"  Mapped site-transcript records: {len(mapped):,}")

    print("[5/8] Writing region summary and plotting metagene")
    region_counts = mapped["region"].value_counts().rename_axis("region").reset_index(name="count")
    region_counts["fraction"] = region_counts["count"] / region_counts["count"].sum()
    region_path = str(out_prefix) + ".region_counts.tsv"
    region_counts.to_csv(region_path, sep="\t", index=False)
    print(region_counts.to_string(index=False))

    bw = args.kde_bw
    meta_png, meta_pdf = plot_metagene_density(
        mapped=mapped,
        out_prefix=out_prefix,
        title=args.metagene_title,
        bw_method=bw,
        dpi=args.dpi,
    )

    print("[6/8] Extracting strand-aware FASTA windows")
    seq_df = extract_motif_sequences(sites_f, args.fasta, args.motif_flank)
    if seq_df.empty:
        raise RuntimeError("No motif sequences extracted. Check FASTA build and chr naming.")

    seq_all_path = str(out_prefix) + ".motif_sequences.all.tsv.gz"
    seq_df.to_csv(seq_all_path, sep="\t", index=False, compression="gzip")
    print(f"  Extracted sequences: {len(seq_df):,}")

    before = len(seq_df)
    seq_df = seq_df[seq_df["center_base"] == "A"].copy()
    print(f"  Kept center-base A sequences: {len(seq_df):,} / {before:,}")

    seq_path = str(out_prefix) + ".motif_sequences.centerA.tsv.gz"
    seq_df.to_csv(seq_path, sep="\t", index=False, compression="gzip")

    print("[7/8] Writing motif base counts")
    counts_path = str(out_prefix) + ".motif_base_counts.tsv"
    write_base_counts(seq_df, counts_path)

    print("[8/8] Plotting motif logo")
    motif_png, motif_pdf = plot_motif_logo(
        seq_df=seq_df,
        out_prefix=out_prefix,
        title=args.motif_title,
        flank=args.motif_flank,
        dpi=args.dpi,
    )

    run_summary = {
        "sites": str(Path(args.sites).expanduser().resolve()),
        "gtf": str(Path(args.gtf).expanduser().resolve()),
        "fasta": str(Path(args.fasta).expanduser().resolve()),
        "classification_values": [
            value for value in args.classification_values.split(",") if value
        ],
        "ratio_min": args.ratio_min,
        "coverage_min": args.coverage_min,
        "representative_transcript_rule": (
            "longest coding transcript per gene; coding length then transcript ID "
            "break exact transcript-length ties"
        ),
        "bin_size": args.bin_size,
        "kde_bandwidth": bw if bw is not None else "scipy_default",
        "motif_flank": args.motif_flank,
        "input_sites": int(len(sites)),
        "filtered_sites": int(len(sites_f)),
        "coding_transcript_models": int(len(models)),
        "representative_transcripts": int(len(selected_tids)),
        "mapped_site_transcript_records": int(len(mapped)),
        "mapped_unique_sites": int(mapped["site_id"].nunique()),
        "motif_sequences_extracted": int(before),
        "motif_sequences_center_A": int(len(seq_df)),
        "region_counts": {
            str(row.region): int(row.count) for row in region_counts.itertuples()
        },
    }
    summary_path = str(out_prefix) + ".run_summary.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(run_summary, handle, indent=2)

    print("Done.")
    print(f"Metagene mapped sites: {mapped_path}")
    print(f"Region summary       : {region_path}")
    print(f"Metagene PNG         : {meta_png}")
    print(f"Metagene PDF         : {meta_pdf}")
    print(f"Motif sequences all  : {seq_all_path}")
    print(f"Motif sequences A    : {seq_path}")
    print(f"Motif base counts    : {counts_path}")
    print(f"Motif PNG            : {motif_png}")
    print(f"Motif PDF            : {motif_pdf}")
    print(f"Run summary          : {summary_path}")


if __name__ == "__main__":
    main()
