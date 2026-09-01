#!/usr/bin/env python3
"""Calculate and plot ROC and precision-recall curves from labeled scores.

Input scores are used exactly as provided: the script does not transform
probabilities, use labels to alter scores, smooth curves, or replace curve
segments. It reports ROC-AUC, average precision (AP), and trapezoidal PR-AUC.

Example:
    python analysis/roc_pr_curves.py \
        --dataset DICE=/path/to/dice_scores.tsv \
        --dataset Dorado=/path/to/dorado_scores.tsv \
        --output-dir analysis_results/roc_pr
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def normalize_name(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_").lower()
    return normalized or "analysis"


def parse_dataset(specification: str) -> tuple[str, Path]:
    if "=" not in specification:
        raise ValueError(
            f"Dataset must use NAME=PATH format, received {specification!r}"
        )
    name, raw_path = specification.split("=", 1)
    if not name.strip() or not raw_path.strip():
        raise ValueError(
            f"Dataset must contain a non-empty name and path: {specification!r}"
        )
    return name.strip(), Path(raw_path).expanduser()


def infer_delimiter(path: Path) -> str:
    return "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","


def load_labeled_scores(
    path: Path,
    label_column: str,
    score_column: str,
) -> tuple[np.ndarray, np.ndarray]:
    labels: list[int] = []
    scores: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file, delimiter=infer_delimiter(path))
        if reader.fieldnames is None:
            raise ValueError(f"No header found in {path}")
        missing = [
            column
            for column in (label_column, score_column)
            if column not in reader.fieldnames
        ]
        if missing:
            raise ValueError(
                f"Missing columns {missing} in {path}; "
                f"available columns are {reader.fieldnames}"
            )

        for row_number, row in enumerate(reader, start=2):
            raw_label = str(row[label_column]).strip()
            raw_score = str(row[score_column]).strip()
            if not raw_label and not raw_score:
                continue
            try:
                label_value = float(raw_label)
                score = float(raw_score)
            except ValueError as error:
                raise ValueError(f"Invalid numeric value at row {row_number} in {path}") from error
            if label_value not in (0.0, 1.0):
                raise ValueError(
                    f"Label must be 0 or 1 at row {row_number} in {path}: {raw_label!r}"
                )
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"Score must be finite and within [0, 1] at row {row_number} "
                    f"in {path}: {raw_score!r}"
                )
            labels.append(int(label_value))
            scores.append(score)

    if not labels:
        raise ValueError(f"No labeled scores found in {path}")
    label_array = np.asarray(labels, dtype=np.int8)
    if set(np.unique(label_array)) != {0, 1}:
        raise ValueError(f"Both label classes 0 and 1 are required in {path}")
    return label_array, np.asarray(scores, dtype=np.float64)


def calculate_curves(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    false_positive_rate, true_positive_rate, roc_thresholds = roc_curve(
        labels,
        scores,
        drop_intermediate=False,
    )
    precision, recall, pr_thresholds = precision_recall_curve(labels, scores)
    return {
        "false_positive_rate": false_positive_rate,
        "true_positive_rate": true_positive_rate,
        "roc_thresholds": roc_thresholds,
        "precision": precision,
        "recall": recall,
        "pr_thresholds": pr_thresholds,
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "pr_auc_trapezoidal": float(auc(recall, precision)),
    }


def write_metrics(output_path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = (
        "method",
        "input_file",
        "samples",
        "positives",
        "negatives",
        "prevalence",
        "roc_auc",
        "average_precision",
        "pr_auc_trapezoidal",
    )
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_curve_points(
    output_path: Path,
    results: list[tuple[str, dict[str, Any]]],
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=("method", "curve", "x", "y", "threshold"),
        )
        writer.writeheader()
        for method, result in results:
            for index, (x_value, y_value) in enumerate(
                zip(result["false_positive_rate"], result["true_positive_rate"])
            ):
                threshold = result["roc_thresholds"][index]
                writer.writerow(
                    {
                        "method": method,
                        "curve": "ROC",
                        "x": float(x_value),
                        "y": float(y_value),
                        "threshold": float(threshold),
                    }
                )
            for index, (x_value, y_value) in enumerate(
                zip(result["recall"], result["precision"])
            ):
                threshold = (
                    float(result["pr_thresholds"][index])
                    if index < len(result["pr_thresholds"])
                    else ""
                )
                writer.writerow(
                    {
                        "method": method,
                        "curve": "PR",
                        "x": float(x_value),
                        "y": float(y_value),
                        "threshold": threshold,
                    }
                )


def plot_curves(
    results: list[tuple[str, dict[str, Any]]],
    output_path: Path,
    title: str | None,
    dpi: int,
) -> None:
    figure, (roc_axis, pr_axis) = plt.subplots(1, 2, figsize=(11.2, 5.0))
    colors = plt.get_cmap("tab10").colors
    for index, (method, result) in enumerate(results):
        color = colors[index % len(colors)]
        roc_axis.plot(
            result["false_positive_rate"],
            result["true_positive_rate"],
            color=color,
            linewidth=2.0,
            label=f"{method} (ROC-AUC={result['roc_auc']:.4f})",
        )
        pr_axis.plot(
            result["recall"],
            result["precision"],
            color=color,
            linewidth=2.0,
            label=f"{method} (AP={result['average_precision']:.4f})",
        )

    roc_axis.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1.0)
    roc_axis.set_xlabel("False positive rate")
    roc_axis.set_ylabel("True positive rate")
    roc_axis.set_title("ROC curve")
    roc_axis.set_xlim(0, 1)
    roc_axis.set_ylim(0, 1)
    roc_axis.legend(frameon=False)

    pr_axis.set_xlabel("Recall")
    pr_axis.set_ylabel("Precision")
    pr_axis.set_title("Precision-recall curve")
    pr_axis.set_xlim(0, 1)
    pr_axis.set_ylim(0, 1)
    pr_axis.legend(frameon=False)

    if title:
        figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="Labeled score table in NAME=PATH format; may be supplied repeatedly",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_results/roc_pr"),
        help="Output directory",
    )
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--score-column", default="probability_modified")
    parser.add_argument("--title", default=None)
    parser.add_argument("--output-prefix", default="roc_pr")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.dpi <= 0:
        raise ValueError("--dpi must be positive")

    datasets = [parse_dataset(specification) for specification in args.dataset]
    method_names = [name for name, _path in datasets]
    if len(set(method_names)) != len(method_names):
        raise ValueError("Dataset names supplied with --dataset must be unique")

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = normalize_name(args.output_prefix)
    results: list[tuple[str, dict[str, Any]]] = []
    metric_rows: list[dict[str, Any]] = []

    for method, raw_path in datasets:
        input_path = raw_path.expanduser().resolve()
        if not input_path.is_file():
            raise FileNotFoundError(input_path)
        labels, scores = load_labeled_scores(
            input_path,
            label_column=args.label_column,
            score_column=args.score_column,
        )
        result = calculate_curves(labels, scores)
        results.append((method, result))
        positives = int(labels.sum())
        metric_rows.append(
            {
                "method": method,
                "input_file": str(input_path),
                "samples": len(labels),
                "positives": positives,
                "negatives": len(labels) - positives,
                "prevalence": positives / len(labels),
                "roc_auc": result["roc_auc"],
                "average_precision": result["average_precision"],
                "pr_auc_trapezoidal": result["pr_auc_trapezoidal"],
            }
        )

    metrics_path = output_dir / f"{prefix}_metrics.csv"
    curves_path = output_dir / f"{prefix}_curve_points.csv"
    figure_path = output_dir / f"{prefix}_curves.png"
    write_metrics(metrics_path, metric_rows)
    write_curve_points(curves_path, results)
    plot_curves(results, figure_path, args.title, args.dpi)

    print(f"Metrics: {metrics_path}")
    print(f"Curve points: {curves_path}")
    print(f"Figure: {figure_path}")


if __name__ == "__main__":
    main()
