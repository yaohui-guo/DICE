#!/usr/bin/env python3
"""Calculate median per-read basecalling metrics from SAM or BAM alignments.

Only primary alignments that pass the mapping-quality threshold and contain an
NM tag are included. The reported definitions match those used for the DICE
basecalling comparison:

    denominator = matches + mismatches + insertions + deletions

Each rate is calculated per read, and the median across reads is written to a
CSV file.

Example:
    python analysis/basecalling_alignment_metrics.py \
        --input /path/to/alignment.bam \
        --sample DICE \
        --output basecalling_alignment_metrics.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path
from typing import Any

import pysam


OUTPUT_FIELDS = [
    "sample",
    "input_file",
    "min_mapq",
    "aligned_reads",
    "median_accuracy_percent",
    "median_mismatch_rate_percent",
    "median_insertion_rate_percent",
    "median_deletion_rate_percent",
]


def alignment_mode(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".bam":
        return "rb"
    if suffix == ".sam":
        return "r"
    raise ValueError(f"Expected a SAM or BAM file, received: {path}")


def read_error_rates(read: pysam.AlignedSegment) -> tuple[float, float, float, float] | None:
    """Return mismatch, insertion, deletion, and identity percentages."""
    if read.cigartuples is None:
        return None

    aligned_substitution_columns = 0
    insertions = 0
    deletions = 0

    for operation, length in read.cigartuples:
        if operation in {0, 7, 8}:  # M, =, or X
            aligned_substitution_columns += length
        elif operation == 1:  # I: insertion relative to the reference
            insertions += length
        elif operation == 2:  # D: deletion relative to the reference
            deletions += length

    # NM counts substitutions plus inserted and deleted bases. Using it for
    # every CIGAR representation avoids treating mixed M/=/X records
    # differently. Soft clipping and reference skips are excluded.
    edit_distance = int(read.get_tag("NM"))
    mismatches = edit_distance - insertions - deletions
    if mismatches < 0 or mismatches > aligned_substitution_columns:
        raise ValueError("NM and CIGAR fields define inconsistent edit counts")
    matches = aligned_substitution_columns - mismatches

    denominator = matches + mismatches + insertions + deletions
    if denominator == 0:
        return None

    scale = 100.0 / denominator
    return (
        mismatches * scale,
        insertions * scale,
        deletions * scale,
        matches * scale,
    )


def calculate_median_metrics(input_path: Path, min_mapq: int) -> dict[str, float | int]:
    mismatch_rates: list[float] = []
    insertion_rates: list[float] = []
    deletion_rates: list[float] = []
    accuracy_rates: list[float] = []

    with pysam.AlignmentFile(str(input_path), alignment_mode(input_path)) as alignment_file:
        for read in alignment_file.fetch(until_eof=True):
            if read.is_unmapped or read.is_secondary or read.is_supplementary:
                continue
            if read.mapping_quality < min_mapq or not read.has_tag("NM"):
                continue

            rates = read_error_rates(read)
            if rates is None:
                continue
            mismatch, insertion, deletion, accuracy = rates
            mismatch_rates.append(mismatch)
            insertion_rates.append(insertion)
            deletion_rates.append(deletion)
            accuracy_rates.append(accuracy)

    if not accuracy_rates:
        raise ValueError(
            f"No qualifying primary alignments found in {input_path}. "
            "Check the mapping-quality threshold and NM tags."
        )

    return {
        "aligned_reads": len(accuracy_rates),
        "median_accuracy_percent": statistics.median(accuracy_rates),
        "median_mismatch_rate_percent": statistics.median(mismatch_rates),
        "median_insertion_rate_percent": statistics.median(insertion_rates),
        "median_deletion_rate_percent": statistics.median(deletion_rates),
    }


def write_result(result: dict[str, Any], output_path: Path, append: bool) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    should_append = append and output_path.exists()
    mode = "a" if should_append else "w"
    with output_path.open(mode, newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_FIELDS)
        if not should_append:
            writer.writeheader()
        writer.writerow(result)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "-i", required=True, type=Path, help="Input SAM or BAM file")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("basecalling_alignment_metrics.csv"),
        help="Output CSV file",
    )
    parser.add_argument(
        "--sample",
        default=None,
        help="Sample or method name; defaults to the input filename",
    )
    parser.add_argument("--min-mapq", type=int, default=20, help="Minimum mapping quality")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append one row when the output CSV already exists",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if args.min_mapq < 0:
        raise ValueError("--min-mapq must be non-negative")

    metrics = calculate_median_metrics(input_path, args.min_mapq)
    result: dict[str, Any] = {
        "sample": args.sample or input_path.name,
        "input_file": str(input_path),
        "min_mapq": args.min_mapq,
        **{
            key: round(value, 6) if isinstance(value, float) else value
            for key, value in metrics.items()
        },
    }
    output_path = args.output.expanduser()
    write_result(result, output_path, args.append)
    print(f"Saved median basecalling metrics: {output_path}")


if __name__ == "__main__":
    main()
