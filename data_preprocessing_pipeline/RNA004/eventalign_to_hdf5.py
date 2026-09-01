#!/usr/bin/env python3
"""Convert RNA004 UNCALLED4 eventalign output to mapped-read HDF5.

Raw POD5 signal is normalized with median and median absolute deviation (MAD).
When ``--m6a-table`` is provided, matching reference A bases are encoded as M.
The default table interpretation matches the data used for DICE: transcript ID
in column 4, transcript position in column 5, and a position offset of -5.

Example:
    python data_preprocessing_pipeline/RNA004/eventalign_to_hdf5.py \
        --input /path/to/eventalign.txt \
        --pod5 /path/to/reads.pod5 \
        --output /path/to/mapped_reads.hdf5 \
        --m6a-table /path/to/m6a_sites.tsv
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
from pod5 import Reader as Pod5Reader


BASE_TO_INTEGER = {"A": 0, "C": 1, "G": 2, "T": 3, "M": 4}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Convert RNA004 eventalign output to mapped-read HDF5.",
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--pod5", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--m6a-table",
        type=Path,
        help="Optional tab-delimited m6A-site table with one header row",
    )
    parser.add_argument(
        "--m6a-transcript-column",
        type=int,
        default=4,
        help="One-based transcript-ID column in --m6a-table",
    )
    parser.add_argument(
        "--m6a-position-column",
        type=int,
        default=5,
        help="One-based transcript-position column in --m6a-table",
    )
    parser.add_argument(
        "--m6a-position-offset",
        type=int,
        default=-5,
        help="Offset added to m6A-table positions before eventalign matching",
    )
    return parser.parse_args()


def validate_input_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def median_mad(signal: np.ndarray, factor: float = 1.4826) -> tuple[float, float]:
    median = float(np.median(signal))
    mad = float(np.median(np.abs(signal - median)) * factor)
    if mad == 0:
        mad = 1e-6
    return median, mad


def load_m6a_sites(
    table_path: Optional[Path],
    transcript_column: int,
    position_column: int,
    position_offset: int,
) -> dict[str, set[int]]:
    sites: dict[str, set[int]] = defaultdict(set)
    if table_path is None:
        return sites
    if transcript_column < 1 or position_column < 1:
        raise ValueError("m6A table column numbers must be positive")

    required_column = max(transcript_column, position_column)
    with table_path.open("r", encoding="utf-8") as handle:
        next(handle, None)
        for line_number, line in enumerate(handle, start=2):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < required_column:
                raise ValueError(
                    f"m6A table line {line_number} has fewer than "
                    f"{required_column} columns"
                )
            transcript_id = fields[transcript_column - 1].split("|")[0]
            try:
                position = int(fields[position_column - 1]) + position_offset
            except ValueError as exc:
                raise ValueError(
                    f"Invalid m6A position on table line {line_number}"
                ) from exc
            sites[transcript_id].add(position)
    return sites


def middle_base(kmer: str) -> str:
    if not kmer:
        raise ValueError("Empty reference k-mer")
    base = kmer[len(kmer) // 2].upper()
    if base == "U":
        base = "T"
    if base not in BASE_TO_INTEGER:
        raise ValueError(f"Unsupported reference base: {base}")
    return base


def parse_event(fields: list[str]) -> dict[str, int | str]:
    contig = fields[0]
    return {
        "transcript_id": contig.split("|")[0],
        "position": int(fields[1]),
        "base": middle_base(fields[2]),
        "read_id": fields[3],
        "start": int(fields[-3]),
        "end": int(fields[-2]),
    }


def encode_reference(
    events: list[dict[str, int | str]],
    m6a_sites: dict[str, set[int]],
) -> tuple[np.ndarray, bool]:
    if not events:
        raise ValueError("Cannot encode an empty event list")

    modified_events = [dict(event) for event in events]
    has_m6a = False
    for event in modified_events:
        transcript_id = str(event["transcript_id"])
        position = int(event["position"])
        if position not in m6a_sites.get(transcript_id, set()):
            continue
        if event["base"] != "A":
            raise ValueError("m6A_pos_not_A")
        event["base"] = "M"
        has_m6a = True

    bases: list[int] = []
    previous_position: int | None = None
    for event in modified_events:
        position = int(event["position"])
        if position == previous_position:
            continue
        bases.append(BASE_TO_INTEGER[str(event["base"])])
        previous_position = position
    return np.asarray(bases, dtype=np.int16), has_m6a


def build_reference_to_signal(
    events: list[dict[str, int | str]],
) -> np.ndarray:
    boundaries: list[int] = []
    index = 0
    while index < len(events):
        next_index = index + 1
        start = int(events[index]["start"])
        while (
            next_index < len(events)
            and int(events[next_index]["start"]) == start
        ):
            next_index += 1

        repeated_event_count = next_index - index
        if repeated_event_count == 1:
            boundaries.append(start)
        else:
            end = int(events[index]["end"])
            step = (end - start) / repeated_event_count
            boundaries.extend(
                int(round(start + repeat * step))
                for repeat in range(repeated_event_count)
            )
        index = next_index

    boundaries.append(int(events[-1]["end"]))
    return np.asarray(boundaries, dtype=np.int32)


def fetch_normalized_signal(
    pod5_reader: Pod5Reader,
    read_id: str,
) -> Optional[np.ndarray]:
    read_data = next(
        pod5_reader.reads(selection=[read_id], missing_ok=True),
        None,
    )
    if read_data is None:
        return None
    raw_signal = np.asarray(read_data.signal, dtype=np.float32)
    median, mad = median_mad(raw_signal)
    return np.asarray((raw_signal - median) / mad, dtype=np.float32)


def write_read(
    reads_group: h5py.Group,
    pod5_reader: Pod5Reader,
    read_id: str,
    events: list[dict[str, int | str]],
    m6a_sites: dict[str, set[int]],
) -> tuple[bool, str, bool]:
    if read_id in reads_group:
        return False, "duplicate_read_id", False
    try:
        reference, has_m6a = encode_reference(events, m6a_sites)
    except ValueError as error:
        return False, str(error), False

    reference_to_signal = build_reference_to_signal(events)
    if len(reference) != len(reference_to_signal) - 1:
        return False, "length_mismatch", False

    try:
        signal = fetch_normalized_signal(pod5_reader, read_id)
    except Exception as error:
        return False, f"pod5_error_{type(error).__name__}", False
    if signal is None:
        return False, "not_found_in_pod5", False

    read_group = reads_group.create_group(read_id)
    read_group.attrs["read_id"] = read_id
    read_group.create_dataset("Reference", data=reference, dtype=np.int16)
    read_group.create_dataset("Dacs", data=signal, dtype=np.float32)
    read_group.create_dataset(
        "Ref_to_signal",
        data=reference_to_signal,
        dtype=np.int32,
    )
    return True, "success", has_m6a


def process_eventalign(
    eventalign_path: Path,
    pod5_path: Path,
    output_path: Path,
    m6a_sites: dict[str, set[int]],
) -> tuple[int, int, int, Counter[str], int]:
    total_reads = 0
    kept_reads = 0
    reads_with_m6a = 0
    malformed_rows = 0
    skip_reasons: Counter[str] = Counter()
    current_read_id: Optional[str] = None
    current_events: list[dict[str, int | str]] = []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        h5py.File(output_path, "w", libver="latest") as output_handle,
        Pod5Reader(pod5_path) as pod5_reader,
        eventalign_path.open("r", encoding="utf-8") as eventalign_handle,
    ):
        reads_group = output_handle.create_group("Reads")

        def flush_current_read() -> None:
            nonlocal total_reads, kept_reads, reads_with_m6a
            if current_read_id is None or not current_events:
                return
            total_reads += 1
            success, reason, has_m6a = write_read(
                reads_group,
                pod5_reader,
                current_read_id,
                current_events,
                m6a_sites,
            )
            if success:
                kept_reads += 1
                reads_with_m6a += int(has_m6a)
            else:
                skip_reasons[reason] += 1

        for line in eventalign_handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("contig"):
                continue
            fields = stripped.split()
            try:
                event = parse_event(fields)
            except (IndexError, ValueError):
                malformed_rows += 1
                continue

            read_id = str(event["read_id"])
            if current_read_id is None:
                current_read_id = read_id
            elif read_id != current_read_id:
                flush_current_read()
                current_events = []
                current_read_id = read_id
            current_events.append(event)

        flush_current_read()

    if kept_reads == 0:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(
            "No reads were written; verify the eventalign columns and POD5 input"
        )
    return total_reads, kept_reads, reads_with_m6a, skip_reasons, malformed_rows


def main() -> None:
    args = parse_args()
    eventalign_path = validate_input_file(args.input, "Eventalign file")
    pod5_path = validate_input_file(args.pod5, "POD5 file")
    table_path = (
        validate_input_file(args.m6a_table, "m6A table")
        if args.m6a_table is not None
        else None
    )
    output_path = args.output.expanduser().resolve()
    m6a_sites = load_m6a_sites(
        table_path,
        args.m6a_transcript_column,
        args.m6a_position_column,
        args.m6a_position_offset,
    )

    total, kept, with_m6a, reasons, malformed_rows = process_eventalign(
        eventalign_path,
        pod5_path,
        output_path,
        m6a_sites,
    )
    print(f"Total reads: {total}")
    print(f"Kept reads: {kept}")
    print(f"Reads containing M labels: {with_m6a}")
    print(f"Skipped reads: {sum(reasons.values())}")
    for reason, count in reasons.most_common():
        print(f"  {reason}: {count}")
    print(f"Malformed eventalign rows: {malformed_rows}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
