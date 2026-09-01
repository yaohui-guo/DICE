#!/usr/bin/env python3
"""Generate ACTG LDA coordinates from DICE per-read embedding NPZ files.

Expected NPZ arrays:

``embedding``
    Two-dimensional array with shape ``[frames, features]``.
``range_starts`` and ``range_ends``
    Base-aligned frame boundaries.
``range_bases``
    Base labels associated with the frame boundaries.

The script balances A/C/G/T samples, performs PCA pre-reduction followed by
two-dimensional LDA, and writes plot-ready coordinates, a summary JSON file,
and a diagnostic scatter plot. Optional Gaussian-feature and shuffled-label
controls reproduce the control analyses used with the DICE embeddings.

Example:
    python analysis/actg_embedding_lda.py \
        --input /path/to/embedding_npz_directory \
        --dataset-name HeLa \
        --output-dir analysis_results/actg_lda
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASES = ("A", "C", "G", "T")
BASE_COLORS = {
    "A": "#328A40",
    "C": "#286AA1",
    "G": "#D8AA49",
    "T": "#AF4F42",
}
CONTROL_NAMES = ("real", "featurewise_gaussian", "shuffled_labels")


def normalize_name(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_").lower()
    return normalized or "dataset"


def parse_dataset(specification: str) -> tuple[str, Path]:
    if "=" not in specification:
        path = Path(specification).expanduser()
        return path.stem or "dataset", path
    name, raw_path = specification.split("=", 1)
    if not name.strip():
        raise ValueError(f"Dataset name is empty in {specification!r}")
    return name.strip(), Path(raw_path).expanduser()


def discover_npz_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() != ".npz":
            raise ValueError(f"Expected an NPZ file, received: {input_path}")
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(input_path)
    files = sorted(input_path.rglob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No NPZ files found under {input_path}")
    return files


def load_npz_arrays(
    path: Path,
    embedding_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        candidate_keys = (embedding_key, "embedding", "lstm_embedding", "actg_features")
        embedding = None
        for key in dict.fromkeys(candidate_keys):
            if key in archive.files and archive[key].ndim == 2:
                embedding = archive[key].astype(np.float32)
                break
        if embedding is None:
            raise KeyError(
                "No two-dimensional embedding array found; expected one of "
                + ", ".join(dict.fromkeys(candidate_keys))
            )

        required = ("range_starts", "range_ends", "range_bases")
        missing = [key for key in required if key not in archive.files]
        if missing:
            raise KeyError("Missing NPZ arrays: " + ", ".join(missing))
        starts = archive["range_starts"].astype(np.int64)
        ends = archive["range_ends"].astype(np.int64)
        bases = archive["range_bases"].astype(str)

    if not (len(starts) == len(ends) == len(bases)):
        raise ValueError("range_starts, range_ends, and range_bases must have equal lengths")
    return embedding, starts, ends, bases


def reservoir_add(
    samples: dict[str, list[np.ndarray]],
    observed: dict[str, int],
    base: str,
    vector: np.ndarray,
    max_per_base: int,
    rng: np.random.Generator,
) -> None:
    if base not in samples or not np.isfinite(vector).all():
        return
    observed[base] += 1
    if len(samples[base]) < max_per_base:
        samples[base].append(vector.astype(np.float32))
        return
    replacement = int(rng.integers(0, observed[base]))
    if replacement < max_per_base:
        samples[base][replacement] = vector.astype(np.float32)


def collect_embeddings(
    files: list[Path],
    embedding_key: str,
    pool_mode: str,
    pool_frames: int,
    max_span: int,
    max_per_base: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    rng = np.random.default_rng(seed)
    shuffled_files = np.array(files, dtype=object)
    rng.shuffle(shuffled_files)

    samples: dict[str, list[np.ndarray]] = {base: [] for base in BASES}
    observed = {base: 0 for base in BASES}
    processed_files = 0
    skipped_files = 0
    skipped_ranges = 0

    for path_object in shuffled_files:
        if all(len(samples[base]) >= max_per_base for base in BASES):
            break
        path = Path(path_object)
        try:
            embedding, starts, ends, bases = load_npz_arrays(path, embedding_key)
        except (OSError, ValueError, KeyError) as error:
            skipped_files += 1
            print(f"Skipping {path}: {error}")
            continue

        processed_files += 1
        frame_count = embedding.shape[0]
        for start, end, raw_base in zip(starts, ends, bases):
            base = str(raw_base).upper().replace("U", "T")
            if base not in BASES:
                skipped_ranges += 1
                continue

            start_frame = int(np.clip(start, 0, frame_count))
            end_frame = int(np.clip(end, start_frame, frame_count))
            span = end_frame - start_frame
            if span <= 0 or (max_span > 0 and span > max_span):
                skipped_ranges += 1
                continue

            block = embedding[start_frame : min(end_frame, start_frame + pool_frames)]
            if block.size == 0:
                skipped_ranges += 1
                continue
            vector = block.max(axis=0) if pool_mode == "max" else block.mean(axis=0)
            reservoir_add(samples, observed, base, vector, max_per_base, rng)

    balanced_per_base = min(len(samples[base]) for base in BASES)
    if balanced_per_base < 2:
        raise RuntimeError(
            "At least two usable samples per base are required: "
            + str({base: len(samples[base]) for base in BASES})
        )

    features = np.concatenate(
        [np.stack(samples[base][:balanced_per_base]) for base in BASES], axis=0
    ).astype(np.float32)
    labels = np.concatenate(
        [np.full(balanced_per_base, base, dtype="U1") for base in BASES]
    )
    metadata = {
        "discovered_npz_files": len(files),
        "processed_npz_files": processed_files,
        "skipped_npz_files": skipped_files,
        "skipped_ranges": skipped_ranges,
        **{f"observed_{base}": observed[base] for base in BASES},
        **{f"sampled_{base}": len(samples[base]) for base in BASES},
        "balanced_per_base": balanced_per_base,
        "balanced_total": len(labels),
        "embedding_dimensions": features.shape[1],
    }
    return features, labels, metadata


def stratified_split(
    labels: np.ndarray,
    test_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    test_indices: list[int] = []
    for base in BASES:
        indices = np.flatnonzero(labels == base)
        rng.shuffle(indices)
        test_count = min(len(indices) - 1, max(1, int(round(len(indices) * test_fraction))))
        test_indices.extend(indices[:test_count].tolist())
        train_indices.extend(indices[test_count:].tolist())
    return np.asarray(train_indices, dtype=np.int64), np.asarray(test_indices, dtype=np.int64)


def fit_pca(features: np.ndarray, requested_components: int) -> tuple[np.ndarray, np.ndarray]:
    maximum = min(features.shape[0] - 1, features.shape[1])
    components = min(requested_components, maximum)
    if components < 2:
        raise ValueError("At least two PCA components are required before LDA")
    mean = features.mean(axis=0, keepdims=True)
    centered = features.astype(np.float64) - mean
    _left, _singular_values, right = np.linalg.svd(centered, full_matrices=False)
    return mean.astype(np.float32), right[:components].astype(np.float32)


def transform(features: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    coordinates = (features - mean) @ components.T
    if not np.isfinite(coordinates).all():
        raise FloatingPointError("Non-finite coordinates produced by the linear transform")
    return coordinates.astype(np.float32)


def fit_lda(
    features: np.ndarray,
    labels: np.ndarray,
    regularization: float,
) -> tuple[np.ndarray, np.ndarray]:
    overall_mean = features.mean(axis=0, keepdims=True).astype(np.float64)
    dimensions = features.shape[1]
    within = np.zeros((dimensions, dimensions), dtype=np.float64)
    between = np.zeros((dimensions, dimensions), dtype=np.float64)

    for base in BASES:
        group = features[labels == base].astype(np.float64)
        if len(group) == 0:
            raise ValueError(f"No training samples available for base {base}")
        group_mean = group.mean(axis=0, keepdims=True)
        centered = group - group_mean
        within += centered.T @ centered
        difference = group_mean - overall_mean
        between += len(group) * (difference.T @ difference)

    trace_scale = np.trace(within) / max(dimensions, 1)
    within += np.eye(dimensions, dtype=np.float64) * regularization * trace_scale
    matrix = np.linalg.pinv(within) @ between
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    order = np.argsort(np.real(eigenvalues))[::-1]
    components = np.real(eigenvectors[:, order[:2]]).T
    if components.shape[0] != 2 or not np.isfinite(components).all():
        raise FloatingPointError("Unable to obtain two finite LDA components")
    return overall_mean.astype(np.float32), components.astype(np.float32)


def nearest_centroid_accuracy(
    train_coordinates: np.ndarray,
    train_labels: np.ndarray,
    test_coordinates: np.ndarray,
    test_labels: np.ndarray,
) -> float:
    centroids = np.stack(
        [train_coordinates[train_labels == base].mean(axis=0) for base in BASES]
    )
    distances = (
        (test_coordinates[:, None, :] - centroids[None, :, :]) ** 2
    ).sum(axis=2)
    predictions = np.asarray(BASES)[distances.argmin(axis=1)]
    return float(np.mean(predictions == test_labels))


def featurewise_gaussian(features: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mean = features.mean(axis=0, keepdims=True)
    standard_deviation = features.std(axis=0, keepdims=True)
    standard_deviation = np.where(standard_deviation < 1e-6, 1.0, standard_deviation)
    random_values = rng.normal(size=features.shape).astype(np.float32)
    return (random_values * standard_deviation + mean).astype(np.float32)


def build_controls(
    features: np.ndarray,
    labels: np.ndarray,
    seed: int,
    include_controls: bool,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    controls = {"real": (features, labels)}
    if include_controls:
        rng = np.random.default_rng(seed)
        controls["featurewise_gaussian"] = (
            featurewise_gaussian(features, seed + 11),
            labels.copy(),
        )
        controls["shuffled_labels"] = (features.copy(), rng.permutation(labels))
    return controls


def write_coordinates(
    path: Path,
    dataset_name: str,
    rows: list[tuple[str, np.ndarray, np.ndarray]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=("dataset", "control", "label", "lda1", "lda2"),
        )
        writer.writeheader()
        for control, labels, coordinates in rows:
            for label, coordinate in zip(labels, coordinates):
                writer.writerow(
                    {
                        "dataset": dataset_name,
                        "control": control,
                        "label": label,
                        "lda1": float(coordinate[0]),
                        "lda2": float(coordinate[1]),
                    }
                )


def plot_controls(
    dataset_name: str,
    rows: list[tuple[str, np.ndarray, np.ndarray]],
    output_path: Path,
    dpi: int,
) -> None:
    figure, axes = plt.subplots(1, len(rows), figsize=(5.0 * len(rows), 4.4), squeeze=False)
    for axis, (control, labels, coordinates) in zip(axes[0], rows):
        for base in BASES:
            selected = labels == base
            axis.scatter(
                coordinates[selected, 0],
                coordinates[selected, 1],
                s=7,
                alpha=0.42,
                color=BASE_COLORS[base],
                label=base,
                edgecolors="none",
            )
        axis.set_title(control.replace("_", " ").title())
        axis.set_xlabel("LDA 1")
        axis.set_ylabel("LDA 2")
        axis.grid(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    figure.suptitle(f"{dataset_name} ACTG embedding separation")
    figure.tight_layout(rect=(0, 0.08, 1, 0.95))
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def analyze_dataset(
    dataset_name: str,
    input_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    files = discover_npz_files(input_path)
    features, labels, metadata = collect_embeddings(
        files=files,
        embedding_key=args.embedding_key,
        pool_mode=args.pool_mode,
        pool_frames=args.pool_frames,
        max_span=args.max_span,
        max_per_base=args.max_per_base,
        seed=args.seed,
    )
    controls = build_controls(features, labels, args.seed, not args.no_controls)
    output_dir.mkdir(parents=True, exist_ok=True)

    coordinate_rows: list[tuple[str, np.ndarray, np.ndarray]] = []
    control_metrics: dict[str, dict[str, float]] = {}
    for control_index, (
        control_name,
        (control_features, control_labels),
    ) in enumerate(controls.items()):
        control_seed = args.seed + control_index
        train_indices, test_indices = stratified_split(
            control_labels, args.test_fraction, control_seed
        )
        train_features = control_features[train_indices]
        pca_mean, pca_components = fit_pca(train_features, args.pca_components)
        pca_features = transform(control_features, pca_mean, pca_components)
        lda_mean, lda_components = fit_lda(
            pca_features[train_indices],
            control_labels[train_indices],
            args.lda_regularization,
        )
        lda_coordinates = transform(pca_features, lda_mean, lda_components)
        accuracy = nearest_centroid_accuracy(
            lda_coordinates[train_indices],
            control_labels[train_indices],
            lda_coordinates[test_indices],
            control_labels[test_indices],
        )
        coordinate_rows.append((control_name, control_labels, lda_coordinates))
        control_metrics[control_name] = {
            "nearest_centroid_accuracy": accuracy,
            "training_samples": int(len(train_indices)),
            "test_samples": int(len(test_indices)),
        }

    slug = normalize_name(dataset_name)
    coordinate_path = output_dir / f"{slug}_actg_lda_coordinates.csv"
    figure_path = output_dir / f"{slug}_actg_lda.png"
    summary_path = output_dir / f"{slug}_actg_lda_summary.json"
    write_coordinates(coordinate_path, dataset_name, coordinate_rows)
    plot_controls(dataset_name, coordinate_rows, figure_path, args.dpi)

    summary: dict[str, Any] = {
        "dataset": dataset_name,
        "input": str(input_path.resolve()),
        "parameters": {
            "embedding_key": args.embedding_key,
            "pool_mode": args.pool_mode,
            "pool_frames": args.pool_frames,
            "max_span": args.max_span,
            "max_per_base": args.max_per_base,
            "test_fraction": args.test_fraction,
            "pca_components": args.pca_components,
            "lda_regularization": args.lda_regularization,
            "seed": args.seed,
            "controls": not args.no_controls,
        },
        "data": metadata,
        "controls": control_metrics,
        "outputs": {
            "coordinates": str(coordinate_path),
            "figure": str(figure_path),
        },
    }
    with summary_path.open("w", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2, sort_keys=True)
    print(f"[{dataset_name}] coordinates: {coordinate_path}")
    print(f"[{dataset_name}] summary: {summary_path}")
    print(f"[{dataset_name}] figure: {figure_path}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Dataset specification NAME=PATH; may be supplied more than once",
    )
    parser.add_argument("--input", type=Path, default=None, help="One NPZ file or NPZ directory")
    parser.add_argument("--dataset-name", default=None, help="Name for the single --input dataset")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_results/actg_lda"),
        help="Output directory",
    )
    parser.add_argument("--embedding-key", default="embedding")
    parser.add_argument("--pool-mode", choices=("max", "mean"), default="max")
    parser.add_argument("--pool-frames", type=int, default=8)
    parser.add_argument("--max-span", type=int, default=80)
    parser.add_argument("--max-per-base", type=int, default=5000)
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument("--pca-components", type=int, default=64)
    parser.add_argument("--lda-regularization", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--no-controls", action="store_true", help="Analyze only real embeddings")
    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    if args.pool_frames <= 0:
        raise ValueError("--pool-frames must be positive")
    if args.max_per_base <= 1:
        raise ValueError("--max-per-base must be greater than one")
    if not 0.0 < args.test_fraction < 1.0:
        raise ValueError("--test-fraction must be between zero and one")
    if args.pca_components < 2:
        raise ValueError("--pca-components must be at least two")
    if args.lda_regularization < 0:
        raise ValueError("--lda-regularization must be non-negative")
    if args.dpi <= 0:
        raise ValueError("--dpi must be positive")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    validate_arguments(args)

    datasets: list[tuple[str, Path]] = []
    if args.input is not None:
        input_path = args.input.expanduser()
        datasets.append((args.dataset_name or input_path.stem or "dataset", input_path))
    if args.dataset:
        datasets.extend(parse_dataset(specification) for specification in args.dataset)
    if not datasets:
        parser.error("Provide --input PATH or at least one --dataset NAME=PATH")

    output_root = args.output_dir.expanduser()
    output_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    for dataset_name, dataset_path in datasets:
        dataset_output = output_root / normalize_name(dataset_name)
        summaries.append(analyze_dataset(dataset_name, dataset_path, dataset_output, args))

    with (output_root / "actg_lda_run_summary.json").open("w", encoding="utf-8") as output_file:
        json.dump(summaries, output_file, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
