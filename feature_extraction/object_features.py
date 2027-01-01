"""ROI preparation, geometric attributes, and detection evidence serialization."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from feature_extraction.object_detector import Detection

OBJECT_FEATURE_DIM = 54


def _color_histogram(roi: np.ndarray) -> np.ndarray:
    channels = [
        cv2.calcHist([roi], [channel], None, [16], [0, 256]).reshape(-1)
        for channel in range(3)
    ]
    histogram = np.concatenate(channels).astype(np.float32)
    return histogram / max(float(histogram.sum()), 1.0)


def prepare_object_inputs(
    frames: np.ndarray,
    detections: list[list[Detection]],
    max_objects: int,
    roi_size: int,
    resize_transforms: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[list[dict[str, Any]]]]:
    time, height, width, _ = frames.shape
    crops = np.zeros((time, max_objects, 3, roi_size, roi_size), dtype=np.float32)
    boxes = np.zeros((time, max_objects, 4), dtype=np.float32)
    confidence = np.zeros((time, max_objects), dtype=np.float32)
    mask = np.zeros((time, max_objects), dtype=np.bool_)
    evidence: list[list[dict[str, Any]]] = []
    for t, frame in enumerate(frames):
        frame_evidence = []
        for slot, detection in enumerate(detections[t][:max_objects]):
            x1, y1, x2, y2 = detection.box
            left = int(np.clip(np.floor(x1), 0, width - 1))
            top = int(np.clip(np.floor(y1), 0, height - 1))
            right = int(np.clip(np.ceil(x2), left + 1, width))
            bottom = int(np.clip(np.ceil(y2), top + 1, height))
            roi = frame[top:bottom, left:right]
            resized = cv2.resize(roi, (roi_size, roi_size), interpolation=cv2.INTER_AREA)
            crops[t, slot] = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
            boxes[t, slot] = (
                left / width,
                top / height,
                right / width,
                bottom / height,
            )
            confidence[t, slot] = detection.score
            mask[t, slot] = True
            frame_evidence.append(
                {
                    "bbox_xyxy": [
                        left,
                        top,
                        right,
                        bottom,
                    ],
                    "bbox_model_xyxy": [left, top, right, bottom],
                    "confidence": float(detection.score),
                    "label": detection.label,
                    "class_id": int(detection.class_id),
                    "detector_source": getattr(detection, "source", None),
                    "appearance_histogram": _color_histogram(roi).tolist(),
                }
            )
            if resize_transforms is not None:
                resized_width, resized_height, pad_x, pad_y, orig_width, orig_height = (
                    int(value) for value in resize_transforms[t]
                )
                original_box = [
                    int(np.clip(round((left - pad_x) * orig_width / resized_width), 0, orig_width - 1)),
                    int(np.clip(round((top - pad_y) * orig_height / resized_height), 0, orig_height - 1)),
                    int(np.clip(round((right - pad_x) * orig_width / resized_width), 1, orig_width)),
                    int(np.clip(round((bottom - pad_y) * orig_height / resized_height), 1, orig_height)),
                ]
                frame_evidence[-1]["bbox_xyxy"] = original_box
        evidence.append(frame_evidence)
    return crops, boxes, confidence, mask, evidence
