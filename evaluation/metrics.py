"""Frame classification and temporal event-localisation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _segments(labels: np.ndarray) -> list[tuple[int, int]]:
    active = np.asarray(labels, dtype=bool)
    padded = np.pad(active.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def temporal_localisation_metrics(
    targets: dict[str, np.ndarray],
    predictions: dict[str, np.ndarray],
    iou_threshold: float = 0.1,
) -> dict[str, float | None]:
    true_events = 0
    predicted_events = 0
    matched_true = 0
    matched_predicted = 0
    for key, target in targets.items():
        predicted = predictions[key]
        actual_segments = _segments(target)
        predicted_segments = _segments(predicted)
        true_events += len(actual_segments)
        predicted_events += len(predicted_segments)
        used: set[int] = set()
        for pred_start, pred_end in predicted_segments:
            best = 0.0
            best_index = -1
            for index, (true_start, true_end) in enumerate(actual_segments):
                if index in used:
                    continue
                intersection = max(0, min(pred_end, true_end) - max(pred_start, true_start) + 1)
                union = max(pred_end, true_end) - min(pred_start, true_start) + 1
                iou = intersection / union if union else 0.0
                if iou > best:
                    best, best_index = iou, index
            if best >= iou_threshold:
                matched_predicted += 1
                matched_true += 1
                used.add(best_index)
    precision = matched_predicted / predicted_events if predicted_events else 0.0
    recall = matched_true / true_events if true_events else 0.0
    return {
        "temporal_event_precision": precision if predicted_events else None,
        "temporal_event_recall": recall if true_events else None,
        "temporal_event_f1": (
            2 * precision * recall / (precision + recall)
            if true_events and predicted_events and precision + recall
            else (0.0 if true_events and predicted_events else None)
        ),
        "true_event_count": float(true_events),
        "predicted_event_count": float(predicted_events),
    }


def compute_frame_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    y_true = np.asarray(labels, dtype=np.int64).reshape(-1)
    scores = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if y_true.shape != scores.shape or not len(y_true):
        raise ValueError("labels and probabilities must have equal non-zero lengths")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("ground-truth frame labels must be binary")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("probabilities must be finite and lie in [0,1]")
    predicted = scores >= threshold
    both_classes = len(np.unique(y_true)) == 2
    return {
        "frame_count": int(len(y_true)),
        "positive_frame_count": int(y_true.sum()),
        "roc_auc": float(roc_auc_score(y_true, scores)) if both_classes else None,
        "average_precision": float(average_precision_score(y_true, scores))
        if y_true.sum()
        else None,
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "threshold": float(threshold),
        "roc_auc_supported": both_classes,
        "average_precision_supported": bool(y_true.sum()),
    }


def compute_video_metrics(
    labels_by_video: dict[str, np.ndarray],
    scores_by_video: dict[str, np.ndarray],
    threshold: float,
    temporal_iou_threshold: float,
) -> dict[str, Any]:
    if set(labels_by_video) != set(scores_by_video):
        raise ValueError("ground-truth and prediction video keys differ")
    labels = np.concatenate(list(labels_by_video.values()))
    scores = np.concatenate(list(scores_by_video.values()))
    metrics = compute_frame_metrics(labels, scores, threshold)
    temporal = temporal_localisation_metrics(
        labels_by_video,
        {
            key: np.asarray(value) >= threshold
            for key, value in scores_by_video.items()
        },
        temporal_iou_threshold,
    )
    return {**metrics, **temporal, "video_count": len(labels_by_video)}
