"""Scene descriptor helpers for interpretable per-frame analysis."""

from __future__ import annotations

import cv2
import numpy as np


def scene_statistics(frame: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    """Return channel summaries and a 96-D histogram-plus-spatial descriptor."""
    image = frame.astype(np.uint8)
    normalized = image.astype(np.float32) / 255.0
    histogram_parts = []
    for channel in range(3):
        hist = cv2.calcHist([image], [channel], None, [16], [0, 256]).reshape(-1)
        histogram_parts.append(hist.astype(np.float32) / max(float(hist.sum()), 1.0))
    resized = cv2.resize(normalized, (4, 4), interpolation=cv2.INTER_AREA)
    descriptor = np.concatenate(
        [*histogram_parts, resized.reshape(-1)]
    ).astype(np.float32)
    statistics = {
        f"{name}_mean": float(normalized[:, :, index].mean())
        for index, name in enumerate(("red", "green", "blue"))
    }
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    statistics["grayscale_std"] = float(gray.std() / 255.0)
    return statistics, descriptor


def extract_scene_features(frames: np.ndarray) -> tuple[np.ndarray, list[dict[str, float]]]:
    results = [scene_statistics(frame) for frame in frames]
    return np.stack([item[1] for item in results]), [item[0] for item in results]
