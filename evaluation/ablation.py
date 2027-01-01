"""Reproducible full-model and branch-combination ablation evaluation."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evaluation.metrics import compute_video_metrics
from evaluation.visualization import plot_ablation_table
from models.context_localizer import CAVALModel
from training.dataset import VideoAnomalyDataset, split_video_paths
from training.trainer import select_device

LOGGER = logging.getLogger(__name__)

ABLATIONS: dict[str, tuple[str, ...]] = {
    "object_only": ("object",),
    "scene_only": ("scene",),
    "motion_only": ("motion",),
    "object_scene": ("object", "scene"),
    "object_motion": ("object", "motion"),
    "scene_motion": ("scene", "motion"),
    "full_caval": ("object", "scene", "motion"),
}


def _save_status(config: dict[str, Any], status: dict[str, Any]) -> dict[str, Any]:
    output_dir = Path(config["outputs"]["predictions_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"ablation": name, "status": "skipped", "reason": status["reason"]}
        for name in ABLATIONS
    ]
    with (output_dir / "ablation_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=["ablation", "status", "reason"])
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "evaluation_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    status["ablations"] = rows
    with (output_dir / "ablation_results.json").open("w", encoding="utf-8") as stream:
        json.dump(status, stream, indent=2)
    plot_ablation_table(rows, Path(config["outputs"]["graphs_dir"]) / "ablation.png")
    return status


def run_ablation(
    config: dict[str, Any], checkpoint_path: str | Path
) -> dict[str, Any]:
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        return _save_status(
            config,
            {
                "status": "not_evaluated",
                "reason": f"trained checkpoint is missing: {checkpoint}",
                "dataset": "not checked because no model checkpoint was supplied",
            },
        )
    device = select_device(config)
    all_annotated = VideoAnomalyDataset(config, device)
    if not all_annotated.labelled_paths:
        return _save_status(
            config,
            {
                "status": "not_evaluated",
                "reason": "no frame-level annotated videos found; no metrics were fabricated",
                "checkpoint": str(checkpoint.resolve()),
            },
        )
    checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = CAVALModel(config).to(device)
    state = checkpoint_state.get(
        "model_state", checkpoint_state.get("state_dict", checkpoint_state)
    )
    model.load_state_dict(state)
    model.eval()
    saved_test_paths = checkpoint_state.get("test_videos")
    if saved_test_paths is None:
        try:
            _, _, test_paths = split_video_paths(config)
        except ValueError as exc:
            return _save_status(
                config,
                {
                    "status": "not_evaluated",
                    "reason": str(exc),
                    "checkpoint": str(checkpoint.resolve()),
                },
            )
    else:
        test_paths = [Path(path) for path in saved_test_paths]
    if not test_paths:
        return _save_status(
            config,
            {
                "status": "not_evaluated",
                "reason": "checkpoint has no held-out test videos; no training/validation video is reused",
                "checkpoint": str(checkpoint.resolve()),
            },
        )
    dataset = VideoAnomalyDataset(config, device, test_paths)
    labels_by_variant = {name: {} for name in ABLATIONS}
    scores_by_variant = {name: {} for name in ABLATIONS}
    prediction_rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for video_index in range(len(dataset)):
            sample = dataset[video_index]
            video_key = Path(sample["video"]).name
            input_batch = {
                key: sample[key].unsqueeze(0).to(device)
                for key in (
                    "frames",
                    "object_crops",
                    "boxes",
                    "confidence",
                    "object_mask",
                    "motion_features",
                )
            }
            target = sample["labels"].numpy()
            for name, active in ABLATIONS.items():
                output = model(**input_batch, active_branches=active)
                scores = output["probabilities"][0].cpu().numpy()
                labels_by_variant[name][video_key] = target
                scores_by_variant[name][video_key] = scores
                if name == "full_caval":
                    for index in range(len(scores)):
                        prediction_rows.append(
                            {
                                "video": video_key,
                                "frame_index": int(sample["frame_indices"][index]),
                                "timestamp_seconds": float(sample["timestamps"][index]),
                                "ground_truth": int(target[index]),
                                "anomaly_probability": float(scores[index]),
                            }
                        )
    threshold = float(config.get("evaluation", {}).get("threshold", 0.5))
    iou_threshold = float(
        config.get("evaluation", {}).get("temporal_iou_threshold", 0.1)
    )
    rows = []
    for name in ABLATIONS:
        rows.append(
            {
                "ablation": name,
                "active_branches": "+".join(ABLATIONS[name]),
                "status": "evaluated",
                **compute_video_metrics(
                    labels_by_variant[name],
                    scores_by_variant[name],
                    threshold,
                    iou_threshold,
                ),
            }
        )
    output_dir = Path(config["outputs"]["predictions_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "ablation_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "status": "evaluated",
        "checkpoint": str(checkpoint.resolve()),
        "dataset": "held-out user-provided videos with frame-level annotations",
        "video_count": len(dataset),
        "metric_threshold": threshold,
        "results": rows,
        "sota_comparison": "not run; no reproducible baseline configured",
    }
    with (output_dir / "ablation_results.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    with (output_dir / "evaluation_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "video",
                "frame_index",
                "timestamp_seconds",
                "ground_truth",
                "anomaly_probability",
            ],
        )
        writer.writeheader()
        writer.writerows(prediction_rows)
    plot_ablation_table(rows, Path(config["outputs"]["graphs_dir"]) / "ablation.png")
    return result
