#!/usr/bin/env python3
"""Merge RNA002 M-labeled Taiyaki HDF5 shards without altering reads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge M-labeled Taiyaki HDF5 shards by read ID."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="HDF5 file or directory containing m_labeled_reads.hdf5 shards",
    )
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def find_shards(input_path: Path, output_path: Path) -> list[Path]:
    resolved = input_path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(resolved)
    if resolved.is_file():
        shards = [resolved]
    else:
        shards = sorted(resolved.rglob("m_labeled_reads.hdf5"))
    shards = [path.resolve() for path in shards if path.resolve() != output_path]
    if not shards:
        raise FileNotFoundError(f"No m_labeled_reads.hdf5 shards found under {resolved}")
    return shards


def copy_attributes(source, destination) -> None:
    for name, value in source.attrs.items():
        destination.attrs[name] = value


def merge_shards(shards: list[Path], output_path: Path) -> tuple[int, list[dict]]:
    if output_path.exists():
        raise FileExistsError(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_reads = 0
    shard_summaries: list[dict] = []

    with h5py.File(output_path, "x", libver="latest") as output_file:
        output_reads = output_file.create_group("Reads")
        for shard_index, shard_path in enumerate(shards):
            with h5py.File(shard_path, "r") as source_file:
                if "Reads" not in source_file:
                    raise KeyError(f"Shard does not contain Reads: {shard_path}")
                if shard_index == 0:
                    copy_attributes(source_file, output_file)
                source_reads = source_file["Reads"]
                shard_read_count = 0
                for read_id in source_reads:
                    if read_id in output_reads:
                        raise RuntimeError(
                            f"Duplicate read ID {read_id!r} in {shard_path}"
                        )
                    source_file.copy(source_reads[read_id], output_reads, name=read_id)
                    total_reads += 1
                    shard_read_count += 1
                shard_summaries.append(
                    {"path": str(shard_path), "reads": shard_read_count}
                )

    if total_reads == 0:
        output_path.unlink(missing_ok=True)
        raise RuntimeError("The input shards contained no reads")
    return total_reads, shard_summaries


def main() -> None:
    args = parse_args()
    output_path = args.output.expanduser().resolve()
    shards = find_shards(args.input, output_path)
    total_reads, shard_summaries = merge_shards(shards, output_path)

    summary_path = output_path.with_suffix(output_path.suffix + ".summary.json")
    summary = {
        "output_hdf5": str(output_path),
        "input_shards": shard_summaries,
        "total_reads": total_reads,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Merged shards: {len(shards)}")
    print(f"Merged reads: {total_reads}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
