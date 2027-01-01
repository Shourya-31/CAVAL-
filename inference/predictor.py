"""Frame-wise model prediction with auditable branch and object evidence."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evaluation.visualization import plot_anomaly_scores, render_annotated_video
from feature_extraction.pipeline import extract_video_bundle
from feature_extraction.visual_features import prepare_frame_tensor
from models.context_localizer import CAVALModel
from training.trainer import select_device

LOGGER = logging.getLogger(__name__)


def _load_checkpoint(
    model: CAVALModel, path: str | Path, device: torch.device
) -> dict[str, Any]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"CAVAL checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint.get("model_state", checkpoint.get("state_dict", checkpoint))
    model.load_state_dict(state)
    return checkpoint if isinstance(checkpoint, dict) else {}


def predict_video(
    video_path: str | Path,
    config: dict[str, Any],
    checkpoint_path: str | Path | None = None,
    threshold: float | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    if checkpoint_path is None:
        seed = int(config.get("seed", 17))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    device = select_device(config)
    model = CAVALModel(config).to(device)
    if checkpoint_path:
        checkpoint = _load_checkpoint(model, checkpoint_path, device)
        trained_checkpoint = bool(
            int(checkpoint.get("epoch", 0)) > 0 and checkpoint.get("training_videos")
        )
        model_status = (
            "trained_checkpoint_loaded"
            if trained_checkpoint
            else "checkpoint_loaded_training_status_unverified"
        )
    else:
        checkpoint = {}
        trained_checkpoint = False
        LOGGER.warning(
            "No trained checkpoint supplied. Scores are from random initialization and "
            "must not be interpreted as anomaly predictions or research results."
        )
        model_status = "untrained_random_initialization"
    model.eval()
    bundle = extract_video_bundle(str(video_path), config, device)
    inputs = {
        "frames": prepare_frame_tensor(bundle["frames"]).unsqueeze(0).to(device),
        "object_crops": torch.from_numpy(bundle["object_crops"]).unsqueeze(0).to(device),
        "boxes": torch.from_numpy(bundle["boxes"]).unsqueeze(0).to(device),
        "confidence": torch.from_numpy(bundle["confidence"]).unsqueeze(0).to(device),
        "object_mask": torch.from_numpy(bundle["object_mask"]).unsqueeze(0).to(device),
        "motion_features": torch.from_numpy(bundle["motion_features"])
        .unsqueeze(0)
        .to(device),
    }
    with torch.inference_mode():
        output = model(**inputs)
    scores = output["probabilities"][0].cpu().numpy()
    branch_scores = {
        name: values[0].cpu().numpy()
        for name, values in output["branch_probabilities"].items()
    }
    attention = output["object_attention"][0].cpu().numpy()
    fusion_weights = output["fusion_weights"][0].cpu().numpy()
    time_weights = output["time_weights"][0].cpu().numpy()
    limit = threshold if threshold is not None else float(
        config.get("inference", {}).get("anomaly_threshold", 0.5)
    )
    if not 0 <= limit <= 1:
        raise ValueError("anomaly threshold must lie in [0,1]")
    predicted = scores >= limit
    evidence_by_frame: list[list[dict[str, Any]]] = []
    for frame_index, detections in enumerate(bundle["object_evidence"]):
        frame_items = []
        for slot, item in enumerate(detections):
            frame_items.append(
                {
                    **item,
                    "attention_weight": float(attention[frame_index, slot]),
                    "interpretation_note": (
                        "Learned attention association, not proof of causal explanation."
                    ),
                }
            )
        evidence_by_frame.append(frame_items)

    video_stem = Path(video_path).stem
    root = Path(output_dir) if output_dir else Path(config["outputs"]["predictions_dir"])
    graph_dir = Path(config["outputs"]["graphs_dir"]) if output_dir is None else root
    video_dir = Path(config["outputs"]["videos_dir"]) if output_dir is None else root
    root.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    csv_path = root / f"{video_stem}_frame_scores.csv"
    csv_fields = [
        "frame_index",
        "timestamp_seconds",
        "model_status",
        "trained_checkpoint",
        "research_result",
        "anomaly_probability",
        "is_anomaly",
        "object_branch_score",
        "scene_branch_score",
        "motion_branch_score",
        "time_weight",
        "object_count",
        "max_object_attention",
        "object_evidence",
        "fusion_object_weight",
        "fusion_scene_weight",
        "fusion_motion_weight",
        "scene_red_mean",
        "scene_green_mean",
        "scene_blue_mean",
        "scene_grayscale_std",
        "flow_magnitude_mean",
        "flow_magnitude_std",
        "motion_feature_statistics",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()
        for index in range(len(scores)):
            writer.writerow(
                {
                    "frame_index": int(bundle["frame_indices"][index]),
                    "timestamp_seconds": f"{bundle['timestamps'][index]:.6f}",
                    "model_status": model_status,
                    "trained_checkpoint": trained_checkpoint,
                    "research_result": False,
                    "anomaly_probability": f"{scores[index]:.8f}",
                    "is_anomaly": int(predicted[index]),
                    "object_branch_score": f"{branch_scores['object'][index]:.8f}",
                    "scene_branch_score": f"{branch_scores['scene'][index]:.8f}",
                    "motion_branch_score": f"{branch_scores['motion'][index]:.8f}",
                    "time_weight": f"{time_weights[index]:.8f}",
                    "object_count": int(bundle["object_mask"][index].sum()),
                    "max_object_attention": f"{attention[index].max(initial=0):.8f}",
                    "object_evidence": json.dumps(evidence_by_frame[index]),
                    "fusion_object_weight": f"{fusion_weights[index, 0]:.8f}",
                    "fusion_scene_weight": f"{fusion_weights[index, 1]:.8f}",
                    "fusion_motion_weight": f"{fusion_weights[index, 2]:.8f}",
                    **{
                        f"scene_{name}": f"{value:.8f}"
                        for name, value in bundle["scene_statistics"][index].items()
                    },
                    "flow_magnitude_mean": bundle["motion_statistics"][index].get(
                        "flow_magnitude_mean", ""
                    ),
                    "flow_magnitude_std": bundle["motion_statistics"][index].get(
                        "flow_magnitude_std", ""
                    ),
                    "motion_feature_statistics": json.dumps(
                        bundle["motion_statistics"][index]
                    ),
                }
            )
    graph_path = plot_anomaly_scores(
        bundle["timestamps"],
        scores,
        limit,
        graph_dir / f"{video_stem}_scores.png",
        title=(
            "CAVAL frame anomaly scores"
            if trained_checkpoint
            else "UNTRAINED diagnostic scores (not anomaly predictions)"
        ),
    )
    video_path_out = render_annotated_video(
        bundle["frames"],
        bundle["frame_indices"],
        bundle["timestamps"],
        scores,
        evidence_by_frame,
        attention,
        limit,
        video_dir / f"{video_stem}_annotated.mp4",
        bundle["fps"],
        bundle["resize_transforms"],
        bundle["original_size"],
        status_label=(
            None
            if trained_checkpoint
            else "UNTRAINED DIAGNOSTIC - NOT ANOMALY PREDICTIONS"
        ),
    )
    timestamp_list = [
        {
            "frame_index": int(bundle["frame_indices"][index]),
            "timestamp_seconds": float(bundle["timestamps"][index]),
            "anomaly_probability": float(scores[index]),
        }
        for index in np.flatnonzero(predicted)
    ]
    evidence_path = root / f"{video_stem}_context_evidence.json"
    report = {
        "video": str(Path(video_path).resolve()),
        "model_status": model_status,
        "checkpoint": str(Path(checkpoint_path).resolve()) if checkpoint_path else None,
        "trained_checkpoint": trained_checkpoint,
        "research_result": False,
        "threshold": float(limit),
        "frame_count": int(len(scores)),
        "source_frame_indices": bundle["frame_indices"].tolist(),
        "source_timestamps_seconds": bundle["timestamps"].tolist(),
        "anomaly_timestamps": timestamp_list,
        "detector_backend": bundle["detector_backend"],
        "motion_backend": bundle["motion_backend"],
        "interpretation_caveat": (
            "Branch heads and attention weights are learned associations, not causal evidence."
        ),
        "frames": [
            {
                "frame_index": int(bundle["frame_indices"][index]),
                "timestamp_seconds": float(bundle["timestamps"][index]),
                "anomaly_probability": float(scores[index]),
                "branch_scores": {
                    name: float(values[index]) for name, values in branch_scores.items()
                },
                "time_weight": float(time_weights[index]),
                "fusion_weights": {
                    name: float(fusion_weights[index, branch_index])
                    for branch_index, name in enumerate(("object", "scene", "motion"))
                },
                "scene_statistics": bundle["scene_statistics"][index],
                "motion_statistics": bundle["motion_statistics"][index],
                "objects": evidence_by_frame[index],
            }
            for index in range(len(scores))
        ],
        "outputs": {
            "frame_scores_csv": str(csv_path),
            "score_graph": str(graph_path),
            "annotated_video": str(video_path_out),
            "context_evidence_json": str(evidence_path),
        },
    }
    with evidence_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    return report
