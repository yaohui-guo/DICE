#!/usr/bin/env python3
"""Export Taiyaki per-read reference arrays as FASTA sequences."""

from __future__ import annotations

import argparse
import multiprocessing
from pathlib import Path

import h5py


BASES = {0: "A", 1: "C", 2: "G", 3: "T"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Export Taiyaki HDF5 Reference arrays as read FASTA.",
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="Reverse each sequence without complementing it",
    )
    return parser.parse_args()


def encode_reference(reference, reverse: bool) -> str:
    try:
        sequence = "".join(BASES[int(code)] for code in reference)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "Taiyaki Reference must contain only canonical codes 0, 1, 2, and 3"
        ) from error
    return sequence[::-1] if reverse else sequence


def export_batch(
    input_path: str,
    read_ids: list[str],
    reverse: bool,
) -> list[str]:
    records: list[str] = []
    with h5py.File(input_path, "r") as handle:
        reads = handle["Reads"]
        for read_id in read_ids:
            if "Reference" not in reads[read_id]:
                raise KeyError(f"Read {read_id!r} does not contain Reference")
            sequence = encode_reference(reads[read_id]["Reference"][:], reverse)
            records.append(f">{read_id}\n{sequence}\n")
    return records


def split_batches(values: list[str], count: int) -> list[list[str]]:
    batch_size = max(1, (len(values) + count - 1) // count)
    return [values[index : index + batch_size] for index in range(0, len(values), batch_size)]


def export_fasta(
    input_path: Path,
    output_path: Path,
    workers: int,
    reverse: bool,
) -> int:
    resolved_input = input_path.expanduser().resolve()
    if not resolved_input.is_file():
        raise FileNotFoundError(resolved_input)
    if workers < 1:
        raise ValueError("--workers must be positive")

    with h5py.File(resolved_input, "r") as handle:
        if "Reads" not in handle:
            raise KeyError("Input HDF5 does not contain a Reads group")
        read_ids = sorted(handle["Reads"].keys())
    if not read_ids:
        raise RuntimeError("Input HDF5 contains no reads")

    batches = split_batches(read_ids, min(workers, len(read_ids)))
    arguments = [
        (str(resolved_input), batch, reverse)
        for batch in batches
    ]
    if len(arguments) == 1:
        results = [export_batch(*arguments[0])]
    else:
        with multiprocessing.Pool(processes=len(arguments)) as pool:
            results = pool.starmap(export_batch, arguments)

    resolved_output = output_path.expanduser().resolve()
    if resolved_output.exists():
        raise FileExistsError(resolved_output)
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    with resolved_output.open("x", encoding="utf-8") as output_handle:
        for records in results:
            output_handle.writelines(records)
    print(f"Exported reads: {len(read_ids)}")
    print(f"Saved: {resolved_output}")
    return len(read_ids)


def main() -> None:
    args = parse_args()
    export_fasta(args.input, args.output, args.workers, args.reverse)


if __name__ == "__main__":
    main()
