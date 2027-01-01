"""Held-out CUHK Avenue temporal and official mask-overlap evaluation."""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluation.metrics import compute_video_metrics
from evaluation.visualization import (
    plot_ablation_table,
    plot_anomaly_scores,
    plot_roc_pr_curves,
    render_annotated_video,
)
from models.avenue_normality import CAVALAvenueForecastModel
from training.avenue import (
    AvenueSequenceChunks,
    CachedAvenueVideo,
    _model_inputs,
    _targets,
    cache_avenue_features,
    discover_avenue_videos,
)
from training.avenue_data import load_avenue_masks
from training.trainer import select_device

LOGGER = logging.getLogger(__name__)
AVENUE_ABLATIONS: dict[str, tuple[str, ...]] = {
    "object_only": ("object",),
    "scene_only": ("scene",),
    "motion_only": ("motion",),
    "object_scene": ("object", "scene"),
    "object_motion": ("object", "motion"),
    "scene_motion": ("scene", "motion"),
    "full_caval": ("object", "scene", "motion"),
}
SPATIAL_IOU_THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def official_spatial_frame_iou(
    prediction: np.ndarray, ground_truth: np.ndarray
) -> float:
    """Pixel-mask IoU with the official convention that an empty union scores one."""
    predicted = np.asarray(prediction, dtype=bool)
    target = np.asarray(ground_truth, dtype=bool)
    if predicted.shape != target.shape or predicted.ndim != 2:
        raise ValueError("predicted and ground-truth masks must have equal 2-D shapes")
    union = np.count_nonzero(predicted | target)
    if union == 0:
        return 1.0
    return float(np.count_nonzero(predicted & target) / union)


def official_spatial_video_accuracy(
    frame_ious: np.ndarray, overlap_threshold: float
) -> float:
    """Reproduce the official per-video fraction of frames with IoU > threshold."""
    values = np.asarray(frame_ious, dtype=np.float64)
    if values.ndim != 1 or not len(values):
        raise ValueError("frame IoUs must be a non-empty vector")
    if not 0 <= overlap_threshold <= 1:
        raise ValueError("IoU threshold must lie in [0,1]")
    return float(np.mean(values > overlap_threshold))


def _collect_errors(
    model: CAVALAvenueForecastModel,
    videos: list[CachedAvenueVideo],
    sequence_length: int,
    device: torch.device,
    active_branches: tuple[str, ...],
    keep_attention: bool = False,
) -> tuple[
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, np.ndarray]],
    float,
    dict[str, np.ndarray],
]:
    dataset = AvenueSequenceChunks(videos, sequence_length)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    errors: dict[str, dict[str, np.ndarray]] = {}
    metadata: dict[str, dict[str, np.ndarray]] = {}
    attentions: dict[str, np.ndarray] = {}
    video_by_name = {video.name: video for video in videos}
    for video in videos:
        source_indices = np.load(video.cache_dir / "frame_indices.npy")
        timestamps = np.load(video.cache_dir / "timestamps.npy")
        errors[video.name] = {
            name: np.full(video.frame_count, np.nan, dtype=np.float32)
            for name in ("scene", "motion", "object")
        }
        metadata[video.name] = {
            "frame_indices": np.asarray(source_indices).copy(),
            "timestamps": np.asarray(timestamps).copy(),
        }
        if keep_attention:
            count = np.load(video.cache_dir / "object_mask.npy").shape[1]
            attentions[video.name] = np.zeros(
                (video.frame_count, count), dtype=np.float32
            )

    model.eval()
    started = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            name = str(batch["video"][0])
            video = video_by_name[name]
            values = _model_inputs(batch, device)
            targets = _targets(batch, device)
            output = model(**values, active_branches=active_branches)
            frame_indices = batch["frame_indices"][0, 1:].cpu().numpy()
            source = metadata[name]["frame_indices"]
            positions = np.searchsorted(source, frame_indices)
            if (positions >= len(source)).any() or not np.array_equal(
                source[positions], frame_indices
            ):
                raise ValueError(f"forecast frame indices do not align for {name}")
            for branch, prediction in output["forecasts"].items():
                residual = (
                    prediction.float() - targets[branch][:, 1:].float()
                ).square().mean(dim=-1)[0]
                errors[name][branch][positions] = residual.cpu().numpy()
            if keep_attention:
                attention = output["caval"]["object_attention"] if "caval" in output else None
                if attention is None:
                    attention = output["object_attention"]
                attentions[name][positions] = attention[0, 1:].cpu().numpy()
    elapsed = time.perf_counter() - started
    for name, tasks in errors.items():
        for values in tasks.values():
            valid = np.isfinite(values)
            if not valid.any():
                raise RuntimeError(f"no forecast errors were produced for {name}")
            first = int(np.flatnonzero(valid)[0])
            values[:first] = values[first]
            if not np.isfinite(values).all():
                raise RuntimeError(f"forecast scores are missing frames in {name}")
    return errors, metadata, elapsed, attentions


def _score_scale(
    validation_errors: dict[str, dict[str, np.ndarray]],
    quantile: float,
    active_branches: tuple[str, ...],
) -> dict[str, Any]:
    if not 0 < quantile < 1:
        raise ValueError("Avenue calibration_quantile must be in (0,1)")
    if not active_branches or any(
        branch not in ("object", "scene", "motion") for branch in active_branches
    ):
        raise ValueError(f"invalid Avenue scoring branches: {active_branches}")
    task_scales: dict[str, float] = {}
    for task in active_branches:
        values = np.concatenate(
            [item[task][1:] for item in validation_errors.values()]
        ).astype(np.float64)
        positive = values[values > 0]
        scale = float(np.quantile(positive if len(positive) else values, 0.95))
        task_scales[task] = max(scale, 1e-8)
    raw = _combine_errors(validation_errors, task_scales, active_branches)
    calibration_values = np.concatenate([values[1:] for values in raw.values()])
    ordered = np.sort(calibration_values.astype(np.float64))
    return {
        "task_scales": task_scales,
        "normal_score_quantile": quantile,
        "normal_score_threshold": float(np.quantile(ordered, quantile)),
        "normal_score_reference": ordered.tolist(),
        "normal_validation_frame_count": int(len(ordered)),
    }


def _combine_errors(
    errors: dict[str, dict[str, np.ndarray]],
    scales: dict[str, float],
    active_branches: tuple[str, ...],
) -> dict[str, np.ndarray]:
    return {
        video: np.mean(
            [
                np.log1p(np.maximum(tasks[branch], 0.0) / scales[branch])
                for branch in active_branches
            ],
            axis=0,
        )
        for video, tasks in errors.items()
    }


def _percentile_scores(
    raw_scores: dict[str, np.ndarray], calibration: dict[str, Any]
) -> dict[str, np.ndarray]:
    reference = np.asarray(calibration["normal_score_reference"], dtype=np.float64)
    if not len(reference):
        raise ValueError("normal validation calibration contains no scores")
    return {
        video: (
            np.searchsorted(reference, scores, side="right") / len(reference)
        ).astype(np.float32)
        for video, scores in raw_scores.items()
    }


def _box_to_original(
    box: np.ndarray,
    transform: np.ndarray,
    image_size: int,
) -> tuple[int, int, int, int]:
    resized_width, resized_height, pad_x, pad_y, width, height = (
        int(value) for value in transform
    )
    x1, y1, x2, y2 = (float(value) * image_size for value in box)
    left = int(np.clip(round((x1 - pad_x) * width / resized_width), 0, width - 1))
    top = int(np.clip(round((y1 - pad_y) * height / resized_height), 0, height - 1))
    right = int(np.clip(round((x2 - pad_x) * width / resized_width), left + 1, width))
    bottom = int(np.clip(round((y2 - pad_y) * height / resized_height), top + 1, height))
    return left, top, right, bottom


def _prediction_mask(
    video: CachedAvenueVideo,
    frame_position: int,
    is_anomaly: bool,
    image_size: int,
    transforms: np.ndarray,
    masks: np.ndarray,
    boxes: np.ndarray,
) -> tuple[np.ndarray, list[list[int]]]:
    height, width = video.original_size[1], video.original_size[0]
    output = np.zeros((height, width), dtype=bool)
    result_boxes: list[list[int]] = []
    if is_anomaly:
        for slot in np.flatnonzero(masks[frame_position]):
            box = _box_to_original(
                np.asarray(boxes[frame_position, slot]),
                np.asarray(transforms[frame_position]),
                image_size,
            )
            left, top, right, bottom = box
            output[top:bottom, left:right] = True
            result_boxes.append([left, top, right, bottom])
    return output, result_boxes


def _spatial_results(
    videos: list[CachedAvenueVideo],
    mask_paths_by_video: dict[str, Path],
    scores_by_video: dict[str, np.ndarray],
    threshold: float,
    image_size: int,
) -> tuple[dict[str, float], dict[str, dict[str, float]], dict[str, list[dict[str, Any]]]]:
    frame_ious_by_video: dict[str, np.ndarray] = {}
    per_video: dict[str, dict[str, float]] = {}
    localized: dict[str, list[dict[str, Any]]] = {}
    for video in videos:
        masks = load_avenue_masks(mask_paths_by_video[video.name])
        if video.stride > 1:
            masks = masks[:: video.stride]
        scores = scores_by_video[video.name]
        indices = np.load(video.cache_dir / "frame_indices.npy", mmap_mode="r")
        timestamps = np.load(video.cache_dir / "timestamps.npy", mmap_mode="r")
        transforms = np.load(
            video.cache_dir / "resize_transforms.npy", mmap_mode="r"
        )
        object_masks = np.load(video.cache_dir / "object_mask.npy", mmap_mode="r")
        boxes = np.load(video.cache_dir / "boxes.npy", mmap_mode="r")
        if len(masks) != video.frame_count or len(scores) != video.frame_count:
            raise ValueError(f"spatial scores, frames, and labels do not align for {video.name}")
        frame_ious = np.empty(video.frame_count, dtype=np.float32)
        localized_frames: list[dict[str, Any]] = []
        for position, ground_truth in enumerate(masks):
            predicted, predicted_boxes = _prediction_mask(
                video,
                position,
                bool(scores[position] >= threshold),
                image_size,
                transforms,
                object_masks,
                boxes,
            )
            frame_ious[position] = official_spatial_frame_iou(
                predicted, ground_truth
            )
            if scores[position] >= threshold:
                localized_frames.append(
                    {
                        "frame_position": position,
                        "frame_index": int(indices[position]),
                        "timestamp_seconds": float(timestamps[position]),
                        "anomaly_score_percentile": float(scores[position]),
                        "predicted_boxes_xyxy": predicted_boxes,
                    }
                )
        frame_ious_by_video[video.name] = frame_ious
        per_video[video.name] = {
            f"accuracy_iou_gt_{iou_threshold:.1f}": official_spatial_video_accuracy(
                frame_ious, iou_threshold
            )
            for iou_threshold in SPATIAL_IOU_THRESHOLDS
        }
        localized[video.name] = localized_frames
    average = {
        key: float(np.mean([row[key] for row in per_video.values()]))
        for key in next(iter(per_video.values()))
    }
    return average, per_video, localized


def evaluate_avenue(
    config: dict[str, Any],
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Evaluate all 21 official test clips; annotations are only read here."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Avenue checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    device = select_device(config)
    model = CAVALAvenueForecastModel(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    dataset_root = Path(config["avenue"]["dataset_root"])
    train_videos, test_videos = discover_avenue_videos(dataset_root)
    seed = int(checkpoint["seed"])
    training_paths = {Path(value).resolve() for value in checkpoint["training_videos"]}
    validation_paths = {
        Path(value).resolve() for value in checkpoint["validation_videos"]
    }
    held_out = {Path(value).resolve() for value in test_videos}
    if training_paths & held_out or validation_paths & held_out:
        raise RuntimeError("test-video leakage found in the saved Avenue checkpoint")
    if training_paths | validation_paths != {Path(path).resolve() for path in train_videos}:
        raise RuntimeError("checkpoint train/validation videos do not cover the normal training split")

    stride = int(config["avenue"].get("evaluation_frame_stride", 1))
    sequence_length = int(config["avenue"].get("sequence_length", 64))
    cache_device = device
    validation_cached = cache_avenue_features(
        [Path(path) for path in checkpoint["validation_videos"]],
        "validation",
        config,
        stride,
        cache_device,
    )
    test_cached = cache_avenue_features(
        test_videos, "test", config, stride, cache_device
    )
    mask_root = Path(config["avenue"]["ground_truth_root"]) / "testing_label_mask"
    mask_paths_by_video: dict[str, Path] = {}
    labels_by_video: dict[str, np.ndarray] = {}
    for video in test_cached:
        index = int(Path(video.name).stem)
        mask_path = mask_root / f"{index}_label.mat"
        masks = load_avenue_masks(mask_path)
        if stride > 1:
            masks = masks[::stride]
        if len(masks) != video.frame_count:
            raise ValueError(
                f"test mask/frame mismatch for {video.name}: {len(masks)} masks, "
                f"{video.frame_count} sampled frames"
            )
        mask_paths_by_video[video.name] = mask_path
        labels_by_video[video.name] = np.asarray(
            [int(mask.any()) for mask in masks], dtype=np.int64
        )
        del masks

    quantile = float(config["avenue"].get("calibration_quantile", 0.99))
    if not 0 < quantile < 1:
        raise ValueError("Avenue calibration_quantile must be in (0,1)")
    rows: list[dict[str, Any]] = []
    scores_by_variant: dict[str, dict[str, np.ndarray]] = {}
    percentile_by_variant: dict[str, dict[str, np.ndarray]] = {}
    spatial_per_video_by_variant: dict[str, Any] = {}
    localizations_by_variant: dict[str, Any] = {}
    inference_seconds: dict[str, float] = {}
    calibrations: dict[str, Any] = {}
    keep_attention_data: dict[str, np.ndarray] = {}
    metadata_by_video: dict[str, dict[str, np.ndarray]] = {}
    full_task_errors: dict[str, dict[str, np.ndarray]] = {}

    for name, active_branches in AVENUE_ABLATIONS.items():
        validation_errors, _, validation_seconds, _ = _collect_errors(
            model,
            validation_cached,
            sequence_length,
            device,
            active_branches,
        )
        calibration = _score_scale(validation_errors, quantile, active_branches)
        test_errors, metadata, elapsed, attention = _collect_errors(
            model,
            test_cached,
            sequence_length,
            device,
            active_branches,
            keep_attention=name == "full_caval",
        )
        raw_scores = _combine_errors(
            test_errors, calibration["task_scales"], active_branches
        )
        percentiles = _percentile_scores(raw_scores, calibration)
        calibration_without_ref = {
            key: value
            for key, value in calibration.items()
            if key != "normal_score_reference"
        }
        metric_result = compute_video_metrics(
            labels_by_video,
            percentiles,
            quantile,
            temporal_iou_threshold=0.1,
        )
        spatial_average, spatial_per_video, localizations = _spatial_results(
            test_cached,
            mask_paths_by_video,
            percentiles,
            quantile,
            int(config["data"].get("image_size", 128)),
        )
        row = {
            "ablation": name,
            "active_branches": "+".join(active_branches),
            "training_protocol": "full model trained with all branches; omitted branches disabled at inference",
            "checkpoint": str(checkpoint_path.resolve()),
            "calibration_quantile": quantile,
            "normal_validation_threshold": calibration["normal_score_threshold"],
            "test_inference_seconds": elapsed,
            "validation_calibration_seconds": validation_seconds,
            **metric_result,
            **spatial_average,
        }
        rows.append(row)
        scores_by_variant[name] = raw_scores
        percentile_by_variant[name] = percentiles
        inference_seconds[name] = elapsed
        calibrations[name] = calibration_without_ref
        spatial_per_video_by_variant[name] = spatial_per_video
        localizations_by_variant[name] = localizations
        metadata_by_video = metadata
        if name == "full_caval":
            keep_attention_data = attention
            full_task_errors = test_errors

    full_scores = scores_by_variant["full_caval"]
    full_percentiles = percentile_by_variant["full_caval"]
    all_labels = np.concatenate(
        [labels_by_video[video.name] for video in test_cached]
    )
    all_raw_scores = np.concatenate(
        [full_scores[video.name] for video in test_cached]
    )

    output_dir = Path(config["outputs"]["predictions_dir"])
    graph_dir = Path(config["outputs"]["graphs_dir"])
    video_dir = Path(config["outputs"]["videos_dir"]) / "avenue"
    report_dir = Path(config["outputs"]["logs_dir"]).parent / "reports"
    for directory in (output_dir, graph_dir, video_dir, report_dir):
        directory.mkdir(parents=True, exist_ok=True)

    ablation_csv = output_dir / "avenue_ablation_results.csv"
    with ablation_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(dict.fromkeys(key for row in rows for key in row)),
        )
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "avenue_ablation_results.json").write_text(
        json.dumps(
            {
                "status": "evaluated",
                "dataset": "CUHK Avenue official held-out testing split",
                "training_videos": checkpoint["training_videos"],
                "validation_videos": checkpoint["validation_videos"],
                "test_video_count": len(test_cached),
                "frame_sampling_stride": stride,
                "normal_only_calibration_quantile": quantile,
                "ablation_protocol": (
                    "Full CAVAL weights are shared; branches not in each row are "
                    "masked from fusion at inference. This is an inference ablation, "
                    "not seven independently trained models."
                ),
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    frame_csv = output_dir / "avenue_frame_scores.csv"
    frame_fields = [
        "video",
        "frame_index",
        "timestamp_seconds",
        "ground_truth_anomaly",
        "object_error",
        "scene_error",
        "motion_error",
        "full_caval_raw_score",
        "full_caval_score_percentile",
        "full_caval_prediction",
    ] + [
        f"{name}_score_percentile"
        for name in AVENUE_ABLATIONS
        if name != "full_caval"
    ]
    with frame_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=frame_fields)
        writer.writeheader()
        for video in test_cached:
            indices = metadata_by_video[video.name]["frame_indices"]
            timestamps = metadata_by_video[video.name]["timestamps"]
            for position in range(video.frame_count):
                row = {
                    "video": video.name,
                    "frame_index": int(indices[position]),
                    "timestamp_seconds": f"{timestamps[position]:.6f}",
                    "ground_truth_anomaly": int(labels_by_video[video.name][position]),
                    "object_error": f"{full_task_errors[video.name]['object'][position]:.8f}",
                    "scene_error": f"{full_task_errors[video.name]['scene'][position]:.8f}",
                    "motion_error": f"{full_task_errors[video.name]['motion'][position]:.8f}",
                    "full_caval_raw_score": f"{full_scores[video.name][position]:.8f}",
                    "full_caval_score_percentile": f"{full_percentiles[video.name][position]:.8f}",
                    "full_caval_prediction": int(
                        full_percentiles[video.name][position] >= quantile
                    ),
                }
                for name in AVENUE_ABLATIONS:
                    if name != "full_caval":
                        row[f"{name}_score_percentile"] = (
                            f"{percentile_by_variant[name][video.name][position]:.8f}"
                        )
                writer.writerow(row)

    video_csv = output_dir / "avenue_video_scores.csv"
    with video_csv.open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "video",
            "frame_count",
            "positive_frame_count",
            "mean_full_caval_score",
            "max_full_caval_score",
            "predicted_anomaly_frames",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for video in test_cached:
            scores = full_percentiles[video.name]
            labels = labels_by_video[video.name]
            writer.writerow(
                {
                    "video": video.name,
                    "frame_count": video.frame_count,
                    "positive_frame_count": int(labels.sum()),
                    "mean_full_caval_score": float(scores.mean()),
                    "max_full_caval_score": float(scores.max()),
                    "predicted_anomaly_frames": int(np.count_nonzero(scores >= quantile)),
                }
            )

    localization_json = output_dir / "avenue_localisation_predictions.json"
    localization_json.write_text(
        json.dumps(
            {
                "dataset": "CUHK Avenue held-out test split",
                "checkpoint": str(checkpoint_path.resolve()),
                "spatial_output": "union of foreground-proposal bounding boxes on score-positive frames",
                "interpretation_note": (
                    "Object proposals and branch scores are learned associations, not causal explanations. "
                    "Spatial metrics use the official frame-wise mask-IoU rule."
                ),
                "iou_thresholds": list(SPATIAL_IOU_THRESHOLDS),
                "full_caval": localizations_by_variant["full_caval"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if len(np.unique(all_labels)) == 2:
        plot_roc_pr_curves(
            all_labels,
            all_raw_scores,
            graph_dir / "avenue_frame_roc.png",
            graph_dir / "avenue_precision_recall.png",
        )
    first = test_cached[0]
    plot_anomaly_scores(
        metadata_by_video[first.name]["timestamps"],
        full_percentiles[first.name],
        quantile,
        graph_dir / f"avenue_{Path(first.name).stem}_temporal_scores.png",
        title=f"CUHK Avenue {first.name}: normal-calibrated score percentile",
    )
    plot_ablation_table(rows, graph_dir / "avenue_ablation_comparison.png")
    history_path = Path(checkpoint.get("history_csv", ""))
    if history_path.is_file():
        from evaluation.visualization import plot_training_history

        plot_training_history(history_path, graph_dir / "avenue_training_loss.png")

    first_frames = np.load(first.cache_dir / "frames.npy")
    first_indices = metadata_by_video[first.name]["frame_indices"]
    first_timestamps = metadata_by_video[first.name]["timestamps"]
    object_mask = np.load(first.cache_dir / "object_mask.npy")
    boxes = np.load(first.cache_dir / "boxes.npy")
    transforms = np.load(first.cache_dir / "resize_transforms.npy")
    evidence: list[list[dict[str, Any]]] = []
    for position in range(first.frame_count):
        frame_items = []
        for slot in np.flatnonzero(object_mask[position]):
            coords = _box_to_original(
                boxes[position, slot], transforms[position], int(config["data"]["image_size"])
            )
            frame_items.append(
                {
                    "bbox_xyxy": list(coords),
                    "label": "moving_foreground_region",
                }
            )
        evidence.append(frame_items)
    attention = keep_attention_data.get(first.name)
    if attention is None:
        attention = np.zeros(object_mask.shape, dtype=np.float32)
    render_annotated_video(
        first_frames,
        first_indices,
        first_timestamps,
        full_percentiles[first.name],
        evidence,
        attention,
        quantile,
        video_dir / f"avenue_{Path(first.name).stem}_annotated.mp4",
        first.fps,
        transforms,
        first.original_size,
    )

    result = {
        "status": "evaluated",
        "dataset": "CUHK Avenue",
        "checkpoint": str(checkpoint_path.resolve()),
        "epochs_trained": int(checkpoint["epoch"]),
        "seed": seed,
        "training_video_count": len(checkpoint["training_videos"]),
        "validation_video_count": len(checkpoint["validation_videos"]),
        "test_video_count": len(test_cached),
        "test_frame_count": int(len(all_labels)),
        "test_positive_frames": int(all_labels.sum()),
        "motion_backend": "opencv_farneback_optical_flow",
        "spatial_localization": (
            "Foreground-proposal bounding boxes rasterized to pixel masks; "
            "official per-video fraction of frames with mask IoU > each threshold."
        ),
        "normal_threshold_calibration": {
            "source": "held-out normal videos from Avenue training_videos only",
            "quantile": quantile,
            "thresholds_by_ablation": {
                name: value["normal_score_threshold"]
                for name, value in calibrations.items()
            },
        },
        "training_objective": checkpoint["objective"],
        "ablation_protocol": (
            "Inference ablations on the full trained checkpoint; omitted branches "
            "are masked from fusion. No separate ablation checkpoint was trained."
        ),
        "results": rows,
        "spatial_results_by_video": spatial_per_video_by_variant,
        "inference_seconds_by_ablation": inference_seconds,
        "artifacts": {
            "frame_scores_csv": str(frame_csv),
            "video_scores_csv": str(video_csv),
            "localisation_json": str(localization_json),
            "ablation_csv": str(ablation_csv),
            "roc_graph": str(graph_dir / "avenue_frame_roc.png"),
            "precision_recall_graph": str(graph_dir / "avenue_precision_recall.png"),
            "ablation_graph": str(graph_dir / "avenue_ablation_comparison.png"),
            "training_loss_graph": str(graph_dir / "avenue_training_loss.png"),
            "temporal_score_graph": str(
                graph_dir / f"avenue_{Path(first.name).stem}_temporal_scores.png"
            ),
            "annotated_test_video": str(
                video_dir / f"avenue_{Path(first.name).stem}_annotated.mp4"
            ),
            "final_experiment_report": str(
                report_dir / "avenue_final_experiment_report.md"
            ),
        },
    }
    report_path = report_dir / "avenue_evaluation_report.json"
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    md_path = report_dir / "avenue_evaluation_report.md"
    lines = [
        "# CUHK Avenue evaluation report",
        "",
        f"- Checkpoint: `{result['checkpoint']}`",
        f"- Trained epochs: {result['epochs_trained']}",
        f"- Split: {result['training_video_count']} normal train, "
        f"{result['validation_video_count']} normal validation, "
        f"{result['test_video_count']} held-out test videos",
        f"- Evaluated frames: {result['test_frame_count']}",
        f"- Positive frames from official pixel masks: {result['test_positive_frames']}",
        f"- Training objective: {result['training_objective']}",
        "- Test annotations are used only for final evaluation.",
        "",
        "| Ablation | ROC-AUC | AP | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['ablation']} | {row['roc_auc']!s} | "
            f"{row['average_precision']!s} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Spatial scores are the official per-video fraction of frames whose "
            "predicted box-union mask IoU is strictly greater than the reported threshold.",
            "Ablations mask branches during inference on the shared full-model checkpoint; "
            "they are not independently retrained.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    audit_path = report_dir / "avenue_dataset_audit.json"
    training_report_path = report_dir / "avenue_training_report.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else None
    training_report = (
        json.loads(training_report_path.read_text(encoding="utf-8"))
        if training_report_path.is_file()
        else None
    )
    final_report = {
        "dataset_audit": audit,
        "training_report": training_report,
        "evaluation_report": result,
        "limitations": [
            "Motion uses OpenCV Farneback optical flow; no DisMo embeddings were used.",
            "Objects are foreground motion proposals, not semantic detector categories.",
            "Spatial predictions rasterize proposal boxes and are not learned pixel-level anomaly maps.",
            "Ablations disable branches at inference on the shared full-model checkpoint; they are not independently trained.",
        ],
        "failed_experiments": [
            "The supplied local Avenue archive was incomplete; the official archive recovery and integrity-checked extraction are recorded in the dataset audit."
        ],
        "reproduction_commands": [
            r".\.venv\Scripts\python.exe prepare_avenue.py --dataset-archive F:\cuhk_avenue\official_recovery\Avenue_Dataset.zip --ground-truth-archive F:\cuhk_avenue\official_recovery\ground_truth_demo.zip",
            r".\.venv\Scripts\python.exe train_avenue.py --config configs/default.yaml",
            r".\.venv\Scripts\python.exe evaluate_avenue.py --config configs/default.yaml --checkpoint <best-checkpoint-path>",
        ],
    }
    final_json_path = report_dir / "avenue_final_experiment_report.json"
    final_json_path.write_text(
        json.dumps(final_report, indent=2), encoding="utf-8"
    )
    final_md_path = report_dir / "avenue_final_experiment_report.md"
    final_lines = [
        "# CUHK Avenue CAVAL experiment report",
        "",
        "## Dataset and protocol",
        "",
        f"- Verified official normal training videos: "
        f"{result['training_video_count'] + result['validation_video_count']} "
        f"({result['training_video_count']} training, "
        f"{result['validation_video_count']} validation).",
        f"- Held-out test videos: {result['test_video_count']}.",
        f"- Test frames evaluated: {result['test_frame_count']}; positive frames: {result['test_positive_frames']}.",
        "- Official test pixel masks are used only for final evaluation.",
        f"- Dataset audit: `{audit_path}`.",
        "",
        "## Training",
        "",
        f"- Objective: {result['training_objective']}.",
        f"- Checkpoint: `{result['checkpoint']}`.",
        f"- Training report: `{training_report_path}`.",
        "",
        "## Frame-level results and inference ablations",
        "",
        "| Ablation | ROC-AUC | Average precision | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        final_lines.append(
            f"| {row['ablation']} | {row['roc_auc']!s} | "
            f"{row['average_precision']!s} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['f1']:.4f} |"
        )
    final_lines.extend(
        [
            "",
            "Spatial IoU accuracies at thresholds 0.2–0.8 are included in "
            "`avenue_evaluation_report.json` and `avenue_ablation_results.csv`.",
            "",
            "## Interpretation and limitations",
            "",
            *[f"- {item}" for item in final_report["limitations"]],
            *[f"- {item}" for item in final_report["failed_experiments"]],
            "",
            "The branch comparisons are inference ablations over the shared trained "
            "checkpoint, not independently trained ablation models. No baseline or "
            "state-of-the-art comparison is claimed.",
            "",
            "## Reproduction commands",
            "",
            "```powershell",
            *final_report["reproduction_commands"],
            "```",
            "",
            "## Generated artifacts",
            "",
            *[
                f"- `{value}`"
                for value in result["artifacts"].values()
            ],
            f"- `{final_md_path}`",
        ]
    )
    final_md_path.write_text("\n".join(final_lines) + "\n", encoding="utf-8")
    return result
