"""Video decoding, deterministic frame sampling, and timestamp preservation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class FrameSequence:
    frames: np.ndarray
    frame_indices: np.ndarray
    timestamps: np.ndarray
    fps: float
    original_size: tuple[int, int]
    resize_transforms: np.ndarray


def extract_video_frames(
    video_path: str | Path,
    image_size: int = 128,
    frame_stride: int = 1,
    max_frames: int | None = None,
) -> FrameSequence:
    """Decode selected frames as RGB while retaining source indices and seconds."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"video does not exist: {path}")
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least 1")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    frames: list[np.ndarray] = []
    indices: list[int] = []
    timestamps: list[float] = []
    transforms: list[tuple[int, int, int, int, int, int]] = []
    original_size = (0, 0)
    frame_index = 0
    try:
        while max_frames is None or len(frames) < max_frames:
            ok, bgr = capture.read()
            if not ok:
                break
            if frame_index % frame_stride == 0:
                height, width = bgr.shape[:2]
                if not original_size[0]:
                    original_size = (width, height)
                scale = min(image_size / width, image_size / height)
                resized_width = max(1, round(width * scale))
                resized_height = max(1, round(height * scale))
                resized = cv2.resize(
                    bgr,
                    (resized_width, resized_height),
                    interpolation=cv2.INTER_AREA,
                )
                pad_x = (image_size - resized_width) // 2
                pad_y = (image_size - resized_height) // 2
                canvas = np.zeros((image_size, image_size, 3), dtype=np.uint8)
                canvas[
                    pad_y : pad_y + resized_height, pad_x : pad_x + resized_width
                ] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                frames.append(canvas)
                transforms.append(
                    (resized_width, resized_height, pad_x, pad_y, width, height)
                )
                reported_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                timestamp = (
                    reported_ms / 1000.0
                    if np.isfinite(reported_ms) and reported_ms > 0
                    else frame_index / fps
                )
                indices.append(frame_index)
                timestamps.append(timestamp)
            frame_index += 1
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"video contains no decodable frames: {path}")
    return FrameSequence(
        frames=np.stack(frames),
        frame_indices=np.asarray(indices, dtype=np.int64),
        timestamps=np.asarray(timestamps, dtype=np.float64),
        fps=fps,
        original_size=original_size,
        resize_transforms=np.asarray(transforms, dtype=np.int32),
    )
