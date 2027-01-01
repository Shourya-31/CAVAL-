"""Compact plots and annotated video rendering for inference and evaluation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve


def plot_anomaly_scores(
    timestamps: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    output_path: str | Path,
    title: str = "CAVAL frame anomaly scores",
) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.plot(timestamps, probabilities, color="#1769aa", linewidth=1.5, label="score")
    axis.axhline(threshold, color="#c62828", linestyle="--", label=f"threshold {threshold:.2f}")
    axis.set(xlabel="Timestamp (seconds)", ylabel="Anomaly probability", ylim=(0, 1), title=title)
    axis.grid(alpha=0.25)
    axis.legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def plot_training_history(csv_path: str | Path, output_path: str | Path) -> Path:
    source = Path(csv_path)
    if not source.is_file():
        raise FileNotFoundError(f"training history does not exist: {source}")
    with source.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"training history is empty: {source}")
    epochs = [int(row["epoch"]) for row in rows]
    train = [float(row["training_loss"]) for row in rows]
    valid = [float(row["validation_loss"]) for row in rows]
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(epochs, train, label="training")
    axis.plot(epochs, valid, label="validation")
    axis.set(
        xlabel="Epoch",
        ylabel="Objective loss",
        title="CAVAL training and validation objective",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def plot_ablation_table(
    rows: list[dict[str, Any]], output_path: str | Path, metric: str = "roc_auc"
) -> Path:
    valid = [row for row in rows if isinstance(row.get(metric), (float, int))]
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 5))
    if valid:
        axis.bar(
            [row["ablation"] for row in valid],
            [float(row[metric]) for row in valid],
            color="#3182bd",
        )
        axis.set_ylim(0, 1)
        axis.tick_params(axis="x", rotation=25)
    else:
        axis.text(0.5, 0.5, "No labelled evaluation results available", ha="center", va="center")
        axis.set_axis_off()
    axis.set_ylabel(metric.replace("_", " ").title())
    axis.set_title(f"CAVAL ablation: {metric}")
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def plot_roc_pr_curves(
    labels: np.ndarray,
    scores: np.ndarray,
    roc_path: str | Path,
    precision_recall_path: str | Path,
) -> tuple[Path, Path]:
    """Save frame ROC and precision-recall curves when both classes are present."""
    y_true = np.asarray(labels, dtype=np.int64)
    y_score = np.asarray(scores, dtype=np.float64)
    if y_true.shape != y_score.shape or y_true.ndim != 1 or not len(y_true):
        raise ValueError("ROC/PR inputs must be matching non-empty vectors")
    if len(np.unique(y_true)) != 2:
        raise ValueError("ROC/PR curves require both normal and anomalous frames")
    roc_destination = Path(roc_path)
    pr_destination = Path(precision_recall_path)
    roc_destination.parent.mkdir(parents=True, exist_ok=True)
    pr_destination.parent.mkdir(parents=True, exist_ok=True)

    false_positive, true_positive, _ = roc_curve(y_true, y_score)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(false_positive, true_positive, color="#1769aa", label="CAVAL Avenue")
    axis.plot([0, 1], [0, 1], color="#777777", linestyle="--", label="chance")
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="Avenue frame ROC")
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(roc_destination, dpi=150)
    plt.close(figure)

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(recall, precision, color="#c62828", label="CAVAL Avenue")
    axis.set(
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1),
        title="Avenue frame precision-recall",
    )
    axis.grid(alpha=0.25)
    axis.legend(loc="lower left")
    figure.tight_layout()
    figure.savefig(pr_destination, dpi=150)
    plt.close(figure)
    return roc_destination, pr_destination


def render_annotated_video(
    frames: np.ndarray,
    frame_indices: np.ndarray,
    timestamps: np.ndarray,
    probabilities: np.ndarray,
    object_evidence: list[list[dict[str, Any]]],
    attention: np.ndarray,
    threshold: float,
    output_path: str | Path,
    fps: float,
    resize_transforms: np.ndarray | None = None,
    original_size: tuple[int, int] | None = None,
    status_label: str | None = None,
) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame_height, frame_width = frames.shape[1:3]
    width, height = original_size or (frame_width, frame_height)
    writer = cv2.VideoWriter(
        str(destination),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(
            1.0 / float(np.median(np.diff(timestamps)))
            if len(timestamps) > 1 and np.median(np.diff(timestamps)) > 0
            else float(fps),
            1.0,
        ),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not create annotated video: {destination}")
    try:
        for index, rgb in enumerate(frames):
            if resize_transforms is not None and original_size is not None:
                resized_width, resized_height, pad_x, pad_y, _, _ = (
                    int(value) for value in resize_transforms[index]
                )
                rgb = rgb[
                    pad_y : pad_y + resized_height,
                    pad_x : pad_x + resized_width,
                ]
                rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
            canvas = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
            probability = float(probabilities[index])
            is_anomaly = probability >= threshold
            if is_anomaly:
                overlay = canvas.copy()
                cv2.rectangle(overlay, (0, 0), (width, height), (0, 0, 180), 3)
                canvas = cv2.addWeighted(canvas, 0.88, overlay, 0.12, 0)
            cv2.putText(
                canvas,
                f"frame {int(frame_indices[index])}  t={timestamps[index]:.2f}s  "
                f"score={probability:.3f}",
                (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255) if is_anomaly else (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            if status_label:
                cv2.putText(
                    canvas,
                    status_label,
                    (6, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (0, 220, 255),
                    1,
                    cv2.LINE_AA,
                )
            for slot, item in enumerate(object_evidence[index]):
                box = (
                    item["bbox_xyxy"]
                    if "bbox_xyxy" in item
                    else item["bbox_model_xyxy"]
                )
                x1, y1, x2, y2 = (int(value) for value in box)
                weight = float(attention[index][slot]) if slot < attention.shape[1] else 0.0
                color = (0, 210, 255)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
                label = f"{item['label']} a={weight:.2f}"
                cv2.putText(
                    canvas,
                    label,
                    (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            writer.write(canvas)
    finally:
        writer.release()
    return destination
