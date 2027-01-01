"""Optional COCO detector and a clearly-labelled motion-region proposal fallback."""

from __future__ import annotations

import logging
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

LOGGER = logging.getLogger(__name__)


@dataclass
class Detection:
    box: tuple[float, float, float, float]
    score: float
    label: str
    class_id: int = 0
    source: str = "opencv_foreground_motion_proposals"


class ForegroundProposalDetector:
    """Find moving foreground regions; these are proposals, not semantic detections."""

    source = "opencv_foreground_motion_proposals"

    def __init__(
        self,
        min_area_fraction: float = 0.002,
        max_detections: int = 12,
        threshold: int = 24,
    ) -> None:
        self.min_area_fraction = min_area_fraction
        self.max_detections = max_detections
        self.threshold = threshold

    def detect_sequence(self, frames: np.ndarray) -> list[list[Detection]]:
        if frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError("frames must have shape [time, height, width, 3]")
        if len(frames) == 0:
            return []
        height, width = frames.shape[1:3]
        sample = frames[np.linspace(0, len(frames) - 1, min(len(frames), 16)).astype(int)]
        background = np.median(sample, axis=0).astype(np.uint8)
        background_gray = cv2.cvtColor(background, cv2.COLOR_RGB2GRAY)
        kernel = np.ones((3, 3), dtype=np.uint8)
        minimum_area = max(4, int(height * width * self.min_area_fraction))
        result: list[list[Detection]] = []
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            difference = cv2.absdiff(gray, background_gray)
            mask = cv2.threshold(difference, self.threshold, 255, cv2.THRESH_BINARY)[1]
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            candidates: list[tuple[int, Detection]] = []
            for contour in contours:
                x, y, box_width, box_height = cv2.boundingRect(contour)
                area = int(cv2.contourArea(contour))
                if area < minimum_area or box_width < 2 or box_height < 2:
                    continue
                score = float(np.clip(area / max(height * width * 0.08, 1), 0.05, 1))
                candidates.append(
                    (
                        area,
                        Detection(
                            (float(x), float(y), float(x + box_width), float(y + box_height)),
                            score,
                            "moving_foreground_region",
                            0,
                            self.source,
                        ),
                    )
                )
            result.append(
                [
                    detection
                    for _, detection in sorted(
                        candidates, key=lambda item: item[0], reverse=True
                    )[: self.max_detections]
                ]
            )
        return result


class TorchvisionDetector:
    """Load a torchvision COCO detector only when the user explicitly requests it."""

    source = "torchvision_fasterrcnn_mobilenet_v3_large_320_fpn"

    def __init__(
        self,
        device: torch.device,
        pretrained: bool = False,
        weights_path: str | None = None,
        score_threshold: float = 0.35,
        max_detections: int = 12,
        batch_size: int = 8,
    ) -> None:
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
            fasterrcnn_mobilenet_v3_large_320_fpn,
        )

        if weights_path:
            weights = None
        elif pretrained:
            weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
        else:
            raise ValueError(
                "torchvision detector requires pretrained=true or a trained weights_path; "
                "untrained detector predictions are not meaningful"
            )
        self.model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights)
        if weights_path:
            checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
            state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
            self.model.load_state_dict(state)
        self.model.to(device).eval()
        self.device = device
        self.threshold = score_threshold
        self.max_detections = max_detections
        self.batch_size = batch_size
        self.categories = (
            FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT.meta["categories"]
            if pretrained
            else []
        )

    def detect_sequence(self, frames: np.ndarray) -> list[list[Detection]]:
        inputs = [
            torch.from_numpy(frame.copy()).permute(2, 0, 1).float().div(255.0).to(self.device)
            for frame in frames
        ]
        result: list[list[Detection]] = []
        for start in range(0, len(inputs), self.batch_size):
            with torch.inference_mode():
                outputs = self.model(inputs[start : start + self.batch_size])
            for output in outputs:
                boxes = output["boxes"].detach().cpu().numpy()
                scores = output["scores"].detach().cpu().numpy()
                labels = output["labels"].detach().cpu().numpy()
                items = []
                for box, score, class_id in zip(boxes, scores, labels):
                    if score < self.threshold:
                        continue
                    index = int(class_id)
                    label = (
                        self.categories[index]
                        if self.categories and index < len(self.categories)
                        else f"coco_{index}"
                    )
                    items.append(
                        Detection(
                            tuple(float(value) for value in box),
                            float(score),
                            label,
                            index,
                            self.source,
                        )
                    )
                    if len(items) >= self.max_detections:
                        break
                result.append(items)
        return result


def build_detector(config: dict[str, Any], device: torch.device) -> Any:
    settings = config.get("features", {}).get("detector", {})
    backend = settings.get("backend", "foreground")
    if backend == "auto":
        weights_path = settings.get("weights_path")
        if weights_path and not Path(weights_path).is_file():
            raise FileNotFoundError(f"detector weights do not exist: {weights_path}")
        try:
            return TorchvisionDetector(
                device=device,
                pretrained=bool(settings.get("pretrained", True)),
                weights_path=weights_path,
                score_threshold=float(settings.get("score_threshold", 0.35)),
                max_detections=int(settings.get("max_detections", 12)),
                batch_size=int(settings.get("batch_size", 8)),
            )
        except (ImportError, OSError, RuntimeError, urllib.error.URLError) as exc:
            LOGGER.warning(
                "Pretrained torchvision detector unavailable (%s: %s); using explicitly "
                "labelled OpenCV foreground proposals instead.",
                type(exc).__name__,
                exc,
            )
            return ForegroundProposalDetector(
                min_area_fraction=float(settings.get("min_area_fraction", 0.002)),
                max_detections=int(settings.get("max_detections", 12)),
            )
    if backend == "foreground":
        LOGGER.info(
            "Using OpenCV foreground proposals; these are not semantic object detections."
        )
        return ForegroundProposalDetector(
            min_area_fraction=float(settings.get("min_area_fraction", 0.002)),
            max_detections=int(settings.get("max_detections", 12)),
        )
    if backend == "torchvision":
        weights_path = settings.get("weights_path")
        if weights_path and not Path(weights_path).is_file():
            raise FileNotFoundError(f"detector weights do not exist: {weights_path}")
        return TorchvisionDetector(
            device=device,
            pretrained=bool(settings.get("pretrained", False)),
            weights_path=weights_path,
            score_threshold=float(settings.get("score_threshold", 0.35)),
            max_detections=int(settings.get("max_detections", 12)),
            batch_size=int(settings.get("batch_size", 8)),
        )
    raise ValueError(f"unknown detector backend {backend!r}")
