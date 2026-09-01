#!/usr/bin/env python3
"""Project transcript m6A sites onto RNA002 Taiyaki read references.

The program uses a read-reference SAM/BAM alignment to convert transcript
coordinates into indices of the original Taiyaki ``Reference`` arrays. Only
positions that are A in both the aligned query and the source HDF5 are changed
from canonical code 0 to modified code 4. The output contains only reads with
at least one validated M label.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import TextIO

import h5py
import numpy as np
import pysam


A_CODE = 0
M_CODE = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Add validated m6A labels to RNA002 Taiyaki reads.",
    )
    parser.add_argument("--input-hdf5", required=True, type=Path)
    parser.add_argument("--alignment", required=True, type=Path)
    parser.add_argument("--m6a-table", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--query-is-reversed",
        action="store_true",
        help="Map query position q to HDF5 index length - 1 - q",
    )
    parser.add_argument(
        "--transcript-column",
        type=int,
        default=4,
        help="One-based transcript-ID column in the m6A table",
    )
    parser.add_argument(
        "--position-column",
        type=int,
        default=5,
        help="One-based transcript-position column in the m6A table",
    )
    parser.add_argument(
        "--position-offset",
        type=int,
        default=-1,
        help="Offset added before matching zero-based SAM reference positions",
    )
    parser.add_argument(
        "--no-header",
        action="store_true",
        help="Interpret the first m6A-table row as data",
    )
    parser.add_argument("--minimum-mapq", type=int, default=0)
    return parser.parse_args()


def require_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def transcript_id(value: str) -> str:
    return str(value).split("|")[0]


def load_m6a_sites(
    table_path: Path,
    transcript_column: int,
    position_column: int,
    position_offset: int,
    has_header: bool,
) -> tuple[dict[str, set[int]], Counter[str]]:
    if transcript_column < 1 or position_column < 1:
        raise ValueError("m6A table column numbers must be positive")

    sites: dict[str, set[int]] = defaultdict(set)
    statistics: Counter[str] = Counter()
    required_columns = max(transcript_column, position_column)
    with table_path.open("r", encoding="utf-8") as handle:
        if has_header:
            next(handle, None)
        for line_number, line in enumerate(handle, start=2 if has_header else 1):
            if not line.strip():
                continue
            statistics["nonempty_rows"] += 1
            fields = line.rstrip("\n").split("\t")
            if len(fields) < required_columns:
                statistics["rows_with_too_few_columns"] += 1
                continue
            identifier = transcript_id(fields[transcript_column - 1])
            try:
                position = int(fields[position_column - 1]) + position_offset
            except ValueError:
                statistics["rows_with_invalid_position"] += 1
                continue
            if not identifier or position < 0:
                statistics["rows_with_invalid_identifier_or_position"] += 1
                continue
            before = len(sites[identifier])
            sites[identifier].add(position)
            if len(sites[identifier]) == before:
                statistics["duplicate_sites"] += 1
            else:
                statistics["loaded_sites"] += 1

    if not sites:
        raise RuntimeError("No valid m6A sites were loaded")
    statistics["transcripts_with_sites"] = len(sites)
    return sites, statistics


def initialize_database(database_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(database_path)
    connection.execute(
        """
        CREATE TABLE m_positions (
            read_id TEXT NOT NULL,
            hdf5_index INTEGER NOT NULL,
            transcript_id TEXT NOT NULL,
            transcript_position INTEGER NOT NULL,
            query_position INTEGER NOT NULL,
            PRIMARY KEY (read_id, hdf5_index)
        )
        """
    )
    connection.execute(
        "CREATE INDEX m_positions_read_id ON m_positions(read_id)"
    )
    connection.commit()
    return connection


def write_mismatch(
    handle: TextIO,
    stage: str,
    read_id: str,
    transcript: str,
    transcript_position: int,
    query_position: int,
    hdf5_index: int,
    observed: str,
    reason: str,
) -> None:
    handle.write(
        f"{stage}\t{read_id}\t{transcript}\t{transcript_position}\t"
        f"{query_position}\t{hdf5_index}\t{observed}\t{reason}\n"
    )


def collect_candidate_positions(
    alignment_path: Path,
    sites: dict[str, set[int]],
    database_path: Path,
    mismatch_handle: TextIO,
    query_is_reversed: bool,
    minimum_mapq: int,
    batch_size: int = 100_000,
) -> Counter[str]:
    connection = initialize_database(database_path)
    statistics: Counter[str] = Counter()
    insert_buffer: list[tuple[str, int, str, int, int]] = []
    alignment_mode = "rb" if alignment_path.suffix.lower() == ".bam" else "r"

    with pysam.AlignmentFile(alignment_path, alignment_mode) as alignments:
        for alignment in alignments:
            statistics["alignments"] += 1
            if alignment.is_unmapped:
                statistics["unmapped_alignments"] += 1
                continue
            if alignment.is_secondary or alignment.is_supplementary:
                statistics["non_primary_alignments"] += 1
                continue
            if alignment.mapping_quality < minimum_mapq:
                statistics["low_mapq_alignments"] += 1
                continue

            reference_name = transcript_id(alignment.reference_name)
            if reference_name not in sites:
                statistics["transcripts_without_m6a_sites"] += 1
                continue
            query_length = alignment.query_length
            query_sequence = alignment.query_sequence
            if query_length is None or query_length <= 0 or query_sequence is None:
                statistics["alignments_without_query_sequence"] += 1
                continue

            for query_position, reference_position in alignment.get_aligned_pairs(
                matches_only=True
            ):
                if query_position is None or reference_position is None:
                    continue
                if reference_position not in sites[reference_name]:
                    continue
                statistics["aligned_m6a_site_hits"] += 1

                hdf5_index = (
                    query_length - 1 - query_position
                    if query_is_reversed
                    else query_position
                )
                query_base = query_sequence[query_position].upper()
                if query_base != "A":
                    statistics["query_base_not_a"] += 1
                    write_mismatch(
                        mismatch_handle,
                        "alignment",
                        alignment.query_name,
                        reference_name,
                        reference_position,
                        query_position,
                        hdf5_index,
                        query_base,
                        "query_base_not_A",
                    )
                    continue

                insert_buffer.append(
                    (
                        alignment.query_name,
                        int(hdf5_index),
                        reference_name,
                        int(reference_position),
                        int(query_position),
                    )
                )
                if len(insert_buffer) >= batch_size:
                    connection.executemany(
                        "INSERT OR IGNORE INTO m_positions VALUES (?, ?, ?, ?, ?)",
                        insert_buffer,
                    )
                    connection.commit()
                    insert_buffer.clear()

    if insert_buffer:
        connection.executemany(
            "INSERT OR IGNORE INTO m_positions VALUES (?, ?, ?, ?, ?)",
            insert_buffer,
        )
        connection.commit()

    statistics["candidate_positions"] = connection.execute(
        "SELECT COUNT(*) FROM m_positions"
    ).fetchone()[0]
    statistics["candidate_reads"] = connection.execute(
        "SELECT COUNT(DISTINCT read_id) FROM m_positions"
    ).fetchone()[0]
    connection.close()
    return statistics


def copy_attributes(source, destination) -> None:
    for name, value in source.attrs.items():
        destination.attrs[name] = value


def write_labeled_reads(
    input_path: Path,
    output_path: Path,
    database_path: Path,
    mismatch_handle: TextIO,
) -> Counter[str]:
    if output_path.exists():
        raise FileExistsError(output_path)
    statistics: Counter[str] = Counter()
    connection = sqlite3.connect(database_path)
    read_ids = [
        row[0]
        for row in connection.execute(
            "SELECT DISTINCT read_id FROM m_positions ORDER BY read_id"
        )
    ]

    with h5py.File(input_path, "r") as source_file, h5py.File(
        output_path, "x", libver="latest"
    ) as output_file:
        if "Reads" not in source_file:
            raise KeyError("Input HDF5 does not contain a Reads group")
        copy_attributes(source_file, output_file)
        source_reads = source_file["Reads"]
        output_reads = output_file.create_group("Reads")

        for read_id in read_ids:
            statistics["candidate_reads"] += 1
            if read_id not in source_reads:
                statistics["reads_missing_from_hdf5"] += 1
                continue
            source_group = source_reads[read_id]
            if "Reference" not in source_group:
                statistics["reads_without_reference"] += 1
                continue

            reference = np.asarray(source_group["Reference"][:], dtype=np.int16)
            records = connection.execute(
                """
                SELECT hdf5_index, transcript_id, transcript_position,
                       query_position
                FROM m_positions
                WHERE read_id = ?
                ORDER BY hdf5_index
                """,
                (read_id,),
            ).fetchall()
            changed = 0
            for hdf5_index, identifier, transcript_position, query_position in records:
                if hdf5_index < 0 or hdf5_index >= len(reference):
                    statistics["hdf5_index_out_of_range"] += 1
                    write_mismatch(
                        mismatch_handle,
                        "hdf5",
                        read_id,
                        identifier,
                        transcript_position,
                        query_position,
                        hdf5_index,
                        "NA",
                        "hdf5_index_out_of_range",
                    )
                    continue
                observed_code = int(reference[hdf5_index])
                if observed_code != A_CODE:
                    statistics["hdf5_base_not_a"] += 1
                    write_mismatch(
                        mismatch_handle,
                        "hdf5",
                        read_id,
                        identifier,
                        transcript_position,
                        query_position,
                        hdf5_index,
                        str(observed_code),
                        "hdf5_base_not_A",
                    )
                    continue
                reference[hdf5_index] = M_CODE
                changed += 1

            if changed == 0:
                statistics["reads_without_valid_m6a_change"] += 1
                continue

            destination_group = output_reads.create_group(read_id)
            copy_attributes(source_group, destination_group)
            source_reference = source_group["Reference"]
            destination_reference = destination_group.create_dataset(
                "Reference",
                data=reference,
                dtype=source_reference.dtype,
            )
            copy_attributes(source_reference, destination_reference)
            for name in source_group:
                if name == "Reference":
                    continue
                source_file.copy(source_group[name], destination_group, name=name)

            statistics["written_reads"] += 1
            statistics["written_m6a_positions"] += changed

    connection.close()
    return statistics


def main() -> None:
    args = parse_args()
    if args.minimum_mapq < 0:
        raise ValueError("--minimum-mapq must be nonnegative")

    input_path = require_file(args.input_hdf5, "Input HDF5")
    alignment_path = require_file(args.alignment, "Alignment")
    table_path = require_file(args.m6a_table, "m6A table")
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path == input_path:
        raise ValueError("--output must not overwrite --input-hdf5")

    sites, table_statistics = load_m6a_sites(
        table_path,
        args.transcript_column,
        args.position_column,
        args.position_offset,
        has_header=not args.no_header,
    )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix="rna002_m6a_",
        suffix=".sqlite",
        dir=output_path.parent,
    )
    os.close(descriptor)
    temporary_database = Path(temporary_name)
    mismatch_path = output_path.with_suffix(output_path.suffix + ".mismatches.tsv")
    summary_path = output_path.with_suffix(output_path.suffix + ".summary.json")

    try:
        with mismatch_path.open("x", encoding="utf-8") as mismatch_handle:
            mismatch_handle.write(
                "stage\tread_id\ttranscript_id\ttranscript_position\t"
                "query_position\thdf5_index\tobserved\treason\n"
            )
            alignment_statistics = collect_candidate_positions(
                alignment_path,
                sites,
                temporary_database,
                mismatch_handle,
                args.query_is_reversed,
                args.minimum_mapq,
            )
            hdf5_statistics = write_labeled_reads(
                input_path,
                output_path,
                temporary_database,
                mismatch_handle,
            )
    finally:
        temporary_database.unlink(missing_ok=True)

    summary = {
        "input_hdf5": str(input_path),
        "alignment": str(alignment_path),
        "m6a_table": str(table_path),
        "output_hdf5": str(output_path),
        "query_is_reversed": args.query_is_reversed,
        "transcript_column_one_based": args.transcript_column,
        "position_column_one_based": args.position_column,
        "position_offset": args.position_offset,
        "minimum_mapq": args.minimum_mapq,
        "table": dict(table_statistics),
        "alignment_statistics": dict(alignment_statistics),
        "hdf5_statistics": dict(hdf5_statistics),
        "mismatch_report": str(mismatch_path),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Written reads: {hdf5_statistics['written_reads']}")
    print(f"Written M positions: {hdf5_statistics['written_m6a_positions']}")
    print(f"Saved: {output_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
