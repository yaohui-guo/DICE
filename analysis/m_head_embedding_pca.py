#!/usr/bin/env python3
"""Run standard PCA on labeled DICE M-head embeddings.

The input is a TSV or CSV file with one class label and one comma-separated
embedding vector per row. Modified and unmodified classes are sampled to the
same size before PCA. Coordinates are not rescaled or adjusted after fitting.

Example:
    python analysis/m_head_embedding_pca.py \
        --input /path/to/labeled_embeddings.tsv \
        --dataset-name HeLa \
        --output-dir analysis_results/m_head_pca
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
from sklearn.decomposition import PCA


CLASS_NAMES = {0: "Unmodified", 1: "Modified"}
CLASS_COLORS = {0: "#4D7EA8", 1: "#C95B4A"}


def normalize_name(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_").lower()
    return normalized or "dataset"


def infer_delimiter(path: Path) -> str:
    return "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","


def parse_label(value: str) -> int:
    normalized = str(value).strip().lower()
    positive = {"1", "true", "positive", "modified", "m"}
    negative = {"0", "false", "negative", "unmodified", "a"}
    if normalized in positive:
        return 1
    if normalized in negative:
        return 0
    raise ValueError(f"Unsupported binary label: {value!r}")


def parse_embedding(value: str) -> np.ndarray:
    embedding = np.fromstring(str(value), sep=",", dtype=np.float32)
    if embedding.size < 2 or not np.isfinite(embedding).all():
        raise ValueError("Embedding must contain at least two finite values")
    return embedding


def reservoir_add(
    reservoir: list[tuple[int, np.ndarray]],
    item: tuple[int, np.ndarray],
    observed: int,
    capacity: int,
    rng: np.random.Generator,
) -> int:
    observed += 1
    if len(reservoir) < capacity:
        reservoir.append(item)
    else:
        replacement = int(rng.integers(0, observed))
        if replacement < capacity:
            reservoir[replacement] = item
    return observed


def load_balanced_embeddings(
    input_path: Path,
    label_column: str,
    embedding_column: str,
    max_per_class: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    rng = np.random.default_rng(seed)
    reservoirs: dict[int, list[tuple[int, np.ndarray]]] = {0: [], 1: []}
    observed = {0: 0, 1: 0}
    embedding_dimension = None

    with input_path.open("r", encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file, delimiter=infer_delimiter(input_path))
        if reader.fieldnames is None:
            raise ValueError(f"No header found in {input_path}")
        missing = [
            column
            for column in (label_column, embedding_column)
            if column not in reader.fieldnames
        ]
        if missing:
            raise ValueError(
                f"Missing columns {missing} in {input_path}; "
                f"available columns are {reader.fieldnames}"
            )

        for row_number, row in enumerate(reader, start=2):
            try:
                label = parse_label(row[label_column])
                embedding = parse_embedding(row[embedding_column])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid row {row_number} in {input_path}: {error}") from error

            if embedding_dimension is None:
                embedding_dimension = embedding.size
            elif embedding.size != embedding_dimension:
                raise ValueError(
                    f"Embedding dimension mismatch at row {row_number}: "
                    f"{embedding.size} != {embedding_dimension}"
                )
            observed[label] = reservoir_add(
                reservoirs[label],
                (row_number, embedding),
                observed[label],
                max_per_class,
                rng,
            )

    selected_per_class = min(len(reservoirs[0]), len(reservoirs[1]))
    if selected_per_class < 2:
        raise ValueError(
            "At least two valid embeddings are required for each class; "
            f"observed counts were {observed}"
        )

    selected: dict[int, list[tuple[int, np.ndarray]]] = {}
    for label in (0, 1):
        rows = reservoirs[label]
        if len(rows) > selected_per_class:
            indices = rng.choice(len(rows), size=selected_per_class, replace=False)
            rows = [rows[int(index)] for index in indices]
        selected[label] = rows

    source_rows = np.asarray(
        [row_number for label in (0, 1) for row_number, _embedding in selected[label]],
        dtype=np.int64,
    )
    labels = np.asarray(
        [label for label in (0, 1) for _row_number, _embedding in selected[label]],
        dtype=np.int8,
    )
    matrix = np.stack(
        [embedding for label in (0, 1) for _row_number, embedding in selected[label]]
    ).astype(np.float32)
    metadata = {
        "observed_unmodified": observed[0],
        "observed_modified": observed[1],
        "selected_per_class": selected_per_class,
        "selected_total": len(labels),
        "embedding_dimension": int(matrix.shape[1]),
    }
    return matrix, labels, source_rows, metadata


def write_coordinates(
    output_path: Path,
    dataset_name: str,
    labels: np.ndarray,
    source_rows: np.ndarray,
    coordinates: np.ndarray,
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=("dataset", "source_row", "label", "class", "pc1", "pc2"),
        )
        writer.writeheader()
        for label, source_row, coordinate in zip(labels, source_rows, coordinates):
            writer.writerow(
                {
                    "dataset": dataset_name,
                    "source_row": int(source_row),
                    "label": int(label),
                    "class": CLASS_NAMES[int(label)],
                    "pc1": float(coordinate[0]),
                    "pc2": float(coordinate[1]),
                }
            )


def plot_coordinates(
    dataset_name: str,
    labels: np.ndarray,
    coordinates: np.ndarray,
    explained_variance: np.ndarray,
    output_path: Path,
    dpi: int,
) -> None:
    figure, axis = plt.subplots(figsize=(6.2, 5.2))
    for label in (0, 1):
        selected = labels == label
        axis.scatter(
            coordinates[selected, 0],
            coordinates[selected, 1],
            s=6,
            alpha=0.25,
            color=CLASS_COLORS[label],
            label=CLASS_NAMES[label],
            edgecolors="none",
        )
    axis.set_xlabel(f"PC1 ({explained_variance[0] * 100.0:.2f}% variance)")
    axis.set_ylabel(f"PC2 ({explained_variance[1] * 100.0:.2f}% variance)")
    axis.set_title(f"{dataset_name} M-head embedding PCA")
    axis.legend(frameon=False)
    axis.grid(False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Labeled embedding TSV or CSV")
    parser.add_argument("--dataset-name", default=None, help="Dataset name used in outputs")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_results/m_head_pca"),
        help="Output directory",
    )
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--embedding-column", default="embedding")
    parser.add_argument("--max-per-class", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if args.max_per_class < 2:
        raise ValueError("--max-per-class must be at least two")
    if args.dpi <= 0:
        raise ValueError("--dpi must be positive")

    dataset_name = args.dataset_name or input_path.stem
    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = normalize_name(dataset_name)

    matrix, labels, source_rows, metadata = load_balanced_embeddings(
        input_path=input_path,
        label_column=args.label_column,
        embedding_column=args.embedding_column,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )
    pca = PCA(n_components=2, svd_solver="randomized", random_state=args.seed)
    coordinates = pca.fit_transform(matrix).astype(np.float32)
    explained_variance = pca.explained_variance_ratio_.astype(np.float64)

    coordinate_path = output_dir / f"{slug}_m_head_pca_coordinates.csv"
    figure_path = output_dir / f"{slug}_m_head_pca.png"
    summary_path = output_dir / f"{slug}_m_head_pca_summary.json"
    write_coordinates(coordinate_path, dataset_name, labels, source_rows, coordinates)
    plot_coordinates(
        dataset_name,
        labels,
        coordinates,
        explained_variance,
        figure_path,
        args.dpi,
    )

    summary: dict[str, Any] = {
        "dataset": dataset_name,
        "input": str(input_path),
        "sampling": {
            "balanced": True,
            "max_per_class": args.max_per_class,
            "seed": args.seed,
        },
        "data": metadata,
        "pca": {
            "implementation": "sklearn.decomposition.PCA",
            "n_components": 2,
            "svd_solver": "randomized",
            "pc1_explained_variance_ratio": float(explained_variance[0]),
            "pc2_explained_variance_ratio": float(explained_variance[1]),
        },
        "outputs": {
            "coordinates": str(coordinate_path),
            "figure": str(figure_path),
        },
    }
    with summary_path.open("w", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2, sort_keys=True)

    print(f"Coordinates: {coordinate_path}")
    print(f"Summary: {summary_path}")
    print(f"Figure: {figure_path}")


if __name__ == "__main__":
    main()
