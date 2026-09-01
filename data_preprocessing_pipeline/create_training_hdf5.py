#!/usr/bin/env python3
"""Create fixed-length DICE training chunks from mapped RNA reads.

RNA002 input is a Taiyaki mapped-read HDF5 file. Its raw DAC signal is
converted to picoamperes and normalized with the Taiyaki ``shift_frompA`` and
``scale_frompA`` attributes. RNA004 input is produced by
``RNA004/eventalign_to_hdf5.py`` and already contains median/MAD-normalized
signal, so it is used directly.

Example:
    python data_preprocessing_pipeline/create_training_hdf5.py \
        --rna RNA002 \
        --input /path/to/taiyaki_reads.hdf5 \
        --output /path/to/train.hdf5
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import h5py
import numpy as np


RNA002 = "RNA002"
RNA004 = "RNA004"


@dataclass(frozen=True)
class ReadLocation:
    path: Path
    read_id: str


class TrainingHdf5Writer:
    """Append batches to the HDF5 layout consumed by ``code/data_loader.py``."""

    def __init__(self, output_path: Path, sequence_length: int) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = h5py.File(output_path, "w", libver="latest")
        self.sequence_length = sequence_length
        self.size = 0
        self.label_width = 0
        self.events = self.handle.create_dataset(
            "events",
            shape=(0, sequence_length),
            maxshape=(None, sequence_length),
            dtype=np.float32,
        )
        self.labels = self.handle.create_dataset(
            "labels",
            shape=(0, 0),
            maxshape=(None, sequence_length),
            dtype=np.int64,
        )
        self.label_lengths = self.handle.create_dataset(
            "labels_len",
            shape=(0,),
            maxshape=(None,),
            dtype=np.int64,
        )

    def append(
        self,
        events: Sequence[np.ndarray],
        labels: Sequence[np.ndarray],
    ) -> None:
        if not events:
            return

        batch_size = len(events)
        label_lengths = np.fromiter(
            (len(label) for label in labels),
            dtype=np.int64,
            count=batch_size,
        )
        batch_label_width = int(label_lengths.max())
        if batch_label_width > self.label_width:
            self.label_width = batch_label_width
            self.labels.resize((self.size, self.label_width))

        padded_labels = np.zeros(
            (batch_size, self.label_width),
            dtype=np.int64,
        )
        for index, label in enumerate(labels):
            padded_labels[index, : len(label)] = label

        new_size = self.size + batch_size
        self.events.resize(new_size, axis=0)
        self.events[self.size : new_size] = np.asarray(events, dtype=np.float32)
        self.labels.resize(new_size, axis=0)
        self.labels[self.size : new_size] = padded_labels
        self.label_lengths.resize(new_size, axis=0)
        self.label_lengths[self.size : new_size] = label_lengths
        self.size = new_size

    def close(self) -> None:
        self.handle.close()

    def __enter__(self) -> "TrainingHdf5Writer":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Create a DICE training HDF5 file from mapped RNA reads.",
    )
    parser.add_argument("--rna", required=True, choices=(RNA002, RNA004))
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Mapped-read HDF5 file or directory containing HDF5 files",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument(
        "--random-start",
        type=int,
        default=1024,
        help="Sample the first chunk offset from [0, random-start)",
    )
    parser.add_argument("--minimum-samples-per-base", type=float, default=20.0)
    parser.add_argument("--maximum-samples-per-base", type=float, default=70.0)
    parser.add_argument("--trim", type=int, default=0)
    parser.add_argument("--maximum-signal-length", type=int, default=10**10)
    parser.add_argument("--maximum-chunks-per-read", type=int, default=10_000)
    parser.add_argument(
        "--maximum-chunks",
        type=int,
        default=0,
        help="Maximum total chunks; 0 processes all reads",
    )
    parser.add_argument("--write-batch-size", type=int, default=1024)
    parser.add_argument(
        "--seed",
        type=int,
        help="Optional random seed for read order and starting offsets",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    input_path = args.input.expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input does not exist: {input_path}")
    if args.sequence_length < 1:
        raise ValueError("--sequence-length must be positive")
    if args.random_start < 0:
        raise ValueError("--random-start must be nonnegative")
    if args.minimum_samples_per_base <= 0:
        raise ValueError("--minimum-samples-per-base must be positive")
    if args.maximum_samples_per_base < args.minimum_samples_per_base:
        raise ValueError(
            "--maximum-samples-per-base must be at least "
            "--minimum-samples-per-base"
        )
    if args.trim < 0 or 2 * args.trim >= args.sequence_length:
        raise ValueError("--trim must be nonnegative and less than half a chunk")
    if args.maximum_signal_length < 1:
        raise ValueError("--maximum-signal-length must be positive")
    if args.maximum_chunks_per_read < 1:
        raise ValueError("--maximum-chunks-per-read must be positive")
    if args.maximum_chunks < 0:
        raise ValueError("--maximum-chunks must be nonnegative")
    if args.write_batch_size < 1:
        raise ValueError("--write-batch-size must be positive")


def find_hdf5_files(input_path: Path) -> list[Path]:
    resolved = input_path.expanduser().resolve()
    if resolved.is_file():
        return [resolved]
    files = sorted(
        path
        for path in resolved.rglob("*")
        if path.is_file() and path.suffix.lower() in {".h5", ".hdf5"}
    )
    if not files:
        raise FileNotFoundError(f"No HDF5 files found under: {resolved}")
    return files


def collect_read_locations(paths: Sequence[Path]) -> list[ReadLocation]:
    locations: list[ReadLocation] = []
    for path in paths:
        with h5py.File(path, "r") as handle:
            if "Reads" not in handle:
                continue
            locations.extend(
                ReadLocation(path=path, read_id=read_id)
                for read_id in handle["Reads"].keys()
            )
    if not locations:
        raise RuntimeError("No reads were found in an input 'Reads' group")
    return locations


def load_signal(read_group: h5py.Group, chemistry: str) -> np.ndarray:
    dacs = read_group["Dacs"][:]
    if chemistry == RNA004:
        return np.asarray(dacs, dtype=np.float32)

    required_attributes = (
        "offset",
        "range",
        "digitisation",
        "shift_frompA",
        "scale_frompA",
    )
    missing = [name for name in required_attributes if name not in read_group.attrs]
    if missing:
        raise KeyError(
            "RNA002 Taiyaki read is missing attributes: " + ", ".join(missing)
        )

    digitisation = float(read_group.attrs["digitisation"])
    scale = float(read_group.attrs["scale_frompA"])
    if digitisation == 0 or scale == 0:
        raise ValueError("RNA002 digitisation and scale_frompA must be nonzero")

    picoamperes = (
        (np.asarray(dacs, dtype=np.float32) + float(read_group.attrs["offset"]))
        * float(read_group.attrs["range"])
        / digitisation
    )
    return np.asarray(
        (picoamperes - float(read_group.attrs["shift_frompA"])) / scale,
        dtype=np.float32,
    )


def iter_read_chunks(
    signal: np.ndarray,
    reference: np.ndarray,
    reference_to_signal: np.ndarray,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    if len(signal) > args.maximum_signal_length:
        return
    if reference.ndim != 1 or reference_to_signal.ndim != 1:
        raise ValueError("Reference and Ref_to_signal must be one-dimensional")
    if len(reference_to_signal) < 2:
        return
    if np.any(np.diff(reference_to_signal) < 0):
        raise ValueError("Ref_to_signal must be monotonically nondecreasing")

    position = (
        int(rng.integers(0, args.random_start))
        if args.random_start > 0
        else 0
    )
    emitted = 0
    while position < len(signal) and emitted < args.maximum_chunks_per_read:
        end_position = position + args.sequence_length
        if end_position >= len(signal):
            break

        begin_base, end_base = np.searchsorted(
            reference_to_signal,
            (position + args.trim, end_position - args.trim),
        )
        base_count = int(end_base - begin_base)
        position = end_position
        if base_count == 0:
            continue

        samples_per_base = args.sequence_length / base_count
        if not (
            args.minimum_samples_per_base
            <= samples_per_base
            <= args.maximum_samples_per_base
        ):
            continue

        label = np.asarray(reference[begin_base:end_base], dtype=np.int64) + 1
        if len(label) != base_count:
            continue
        chunk = np.asarray(
            signal[end_position - args.sequence_length : end_position],
            dtype=np.float32,
        )
        yield chunk, label
        emitted += 1


def create_training_hdf5(args: argparse.Namespace) -> int:
    input_files = find_hdf5_files(args.input)
    output_path = args.output.expanduser().resolve()
    if output_path in input_files:
        raise ValueError("--output must not overwrite an input HDF5 file")
    locations = collect_read_locations(input_files)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(locations)

    buffered_events: list[np.ndarray] = []
    buffered_labels: list[np.ndarray] = []
    total_chunks = 0

    print(f"RNA chemistry: {args.rna}")
    print(f"Input HDF5 files: {len(input_files)}")
    print(f"Mapped reads: {len(locations)}")

    with TrainingHdf5Writer(output_path, args.sequence_length) as writer:
        for read_number, location in enumerate(locations, start=1):
            with h5py.File(location.path, "r") as handle:
                read_group = handle["Reads"][location.read_id]
                signal = load_signal(read_group, args.rna)
                reference = np.asarray(read_group["Reference"][:])
                reference_to_signal = np.asarray(read_group["Ref_to_signal"][:])

            for chunk, label in iter_read_chunks(
                signal,
                reference,
                reference_to_signal,
                args,
                rng,
            ):
                buffered_events.append(chunk)
                buffered_labels.append(label)
                total_chunks += 1

                if len(buffered_events) >= args.write_batch_size:
                    writer.append(buffered_events, buffered_labels)
                    buffered_events.clear()
                    buffered_labels.clear()

                if args.maximum_chunks and total_chunks >= args.maximum_chunks:
                    break

            if args.maximum_chunks and total_chunks >= args.maximum_chunks:
                break
            if read_number % 1000 == 0:
                print(f"Processed reads: {read_number}/{len(locations)}")

        writer.append(buffered_events, buffered_labels)

    if total_chunks == 0:
        output_path.unlink(missing_ok=True)
        raise RuntimeError("No training chunks passed the configured filters")
    print(f"Training chunks: {total_chunks}")
    print(f"Saved: {output_path}")
    return total_chunks


def main() -> None:
    args = parse_args()
    validate_args(args)
    create_training_hdf5(args)


if __name__ == "__main__":
    main()
