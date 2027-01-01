"""Combine frame sampling and branch-specific deterministic feature preparation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from feature_extraction.frame_extractor import FrameSequence, extract_video_frames
from feature_extraction.motion_features import extract_motion_features
from feature_extraction.object_detector import build_detector
from feature_extraction.object_features import prepare_object_inputs
from feature_extraction.scene_features import extract_scene_features


def extract_video_bundle(
    video_path: str,
    config: dict[str, Any],
    device: torch.device,
    detector: Any | None = None,
) -> dict[str, Any]:
    data_cfg = config.get("data", {})
    feature_cfg = config.get("features", {})
    sequence: FrameSequence = extract_video_frames(
        video_path,
        image_size=int(data_cfg.get("image_size", 128)),
        frame_stride=int(data_cfg.get("frame_stride", 1)),
        max_frames=data_cfg.get("max_frames"),
    )
    detector = detector or build_detector(config, device)
    detections = detector.detect_sequence(sequence.frames)
    max_objects = int(data_cfg.get("max_objects", 12))
    roi_size = int(feature_cfg.get("roi_size", 64))
    crops, boxes, confidence, object_mask, object_evidence = prepare_object_inputs(
        sequence.frames,
        detections,
        max_objects,
        roi_size,
        sequence.resize_transforms,
    )
    scene_features, scene_statistics = extract_scene_features(sequence.frames)
    motion_features, motion_statistics, motion_backend = extract_motion_features(
        sequence.frames, config, device
    )
    return {
        "frames": sequence.frames,
        "frame_indices": sequence.frame_indices,
        "timestamps": sequence.timestamps,
        "fps": sequence.fps,
        "original_size": sequence.original_size,
        "resize_transforms": sequence.resize_transforms,
        "object_crops": crops,
        "boxes": boxes,
        "confidence": confidence,
        "object_mask": object_mask,
        "object_evidence": object_evidence,
        "scene_features": scene_features,
        "scene_statistics": scene_statistics,
        "motion_features": motion_features,
        "motion_statistics": motion_statistics,
        "motion_backend": motion_backend,
        "detector_backend": getattr(detector, "source", "unknown"),
    }
