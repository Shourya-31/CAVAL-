"""Optical-flow fallback and optional integration with the official DisMo extractor."""

from __future__ import annotations

import logging
import urllib.error
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

LOGGER = logging.getLogger(__name__)


def extract_farneback_features(
    frames: np.ndarray, grid_size: int = 8
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Pool dense Farneback flow to a fixed 2*grid_size^2 descriptor per frame."""
    if len(frames) == 0:
        raise ValueError("at least one frame is required")
    height, width = frames.shape[1:3]
    features = np.zeros((len(frames), 2 * grid_size * grid_size), dtype=np.float32)
    statistics = [
        {"flow_magnitude_mean": 0.0, "flow_magnitude_std": 0.0, "flow_backend": "opencv_farneback"}
        for _ in frames
    ]
    previous = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY)
    scale = float(max(height, width, 1))
    for index in range(1, len(frames)):
        current = cv2.cvtColor(frames[index], cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            previous, current, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        magnitude = np.linalg.norm(flow, axis=-1)
        pooled = cv2.resize(
            flow / scale, (grid_size, grid_size), interpolation=cv2.INTER_AREA
        )
        features[index] = np.transpose(pooled, (2, 0, 1)).reshape(-1)
        statistics[index] = {
            "flow_magnitude_mean": float(magnitude.mean()),
            "flow_magnitude_std": float(magnitude.std()),
            "flow_backend": "opencv_farneback",
        }
        previous = current
    return features, statistics


@lru_cache(maxsize=2)
def _load_dismo_model(
    repository: str,
    entrypoint: str,
    weights_path: str | None,
    device_name: str,
) -> torch.nn.Module:
    device = torch.device(device_name)
    if weights_path:
        if not Path(weights_path).is_file():
            raise FileNotFoundError(f"DisMo checkpoint does not exist: {weights_path}")
        model = torch.hub.load(repository, entrypoint, pretrained=False, trust_repo=True)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    else:
        model = torch.hub.load(repository, entrypoint, pretrained=True, trust_repo=True)
    return model.to(device).eval()


def _extract_dismo(
    frames: np.ndarray, settings: dict[str, Any], device: torch.device
) -> np.ndarray:
    if len(frames) < 5:
        raise ValueError("DisMo forward_sliding needs at least five frames for a non-empty output")
    repository = str(settings.get("dismo_repo", "CompVis/DisMo"))
    entrypoint = str(settings.get("dismo_model", "motion_extractor_large"))
    configured_weights = settings.get("dismo_weights")
    weights_path = str(configured_weights) if configured_weights else None
    model = _load_dismo_model(repository, entrypoint, weights_path, str(device))

    input_size = int(settings.get("dismo_input_size", 256))
    resized = np.stack(
        [
            cv2.resize(frame, (input_size, input_size), interpolation=cv2.INTER_AREA)
            for frame in frames
        ]
    )
    video = torch.from_numpy(resized).float().div(127.5).sub(1.0)
    video = video.unsqueeze(0).to(device)
    # Official README: [B,T,H,W,C], RGB in [-1,1]; sliding output has T-lookahead frames.
    with torch.inference_mode():
        embedding = model.forward_sliding(video)
    if embedding.ndim != 3 or embedding.shape[0] != 1:
        raise RuntimeError(f"unexpected DisMo output shape: {tuple(embedding.shape)}")
    output = embedding[0].float().cpu().numpy()
    if output.shape[-1] != 128:
        raise RuntimeError(
            f"expected the official 128-D DisMo embedding, got {output.shape[-1]}"
        )
    aligned = np.zeros((len(frames), 128), dtype=np.float32)
    count = min(len(output), len(frames))
    aligned[:count] = output[:count]
    return aligned


def extract_motion_features(
    frames: np.ndarray,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, list[dict[str, float | str]], str]:
    settings = config.get("features", {}).get("motion", {})
    backend = settings.get("backend", "optical_flow")
    if backend == "dismo":
        try:
            embeddings = _extract_dismo(frames, settings, device)
            stats = [
                {
                    "motion_embedding_l2": float(np.linalg.norm(value)),
                    "motion_backend": "DisMo pretrained MotionExtractor",
                }
                for value in embeddings
            ]
            return embeddings, stats, "dismo_pretrained_motion_extractor"
        except (
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
            urllib.error.URLError,
        ) as exc:
            LOGGER.warning(
                "DisMo integration unavailable (%s: %s); explicitly switching to "
                "the OpenCV Farneback optical-flow fallback.",
                type(exc).__name__,
                exc,
            )
            backend = "optical_flow"
    if backend != "optical_flow":
        raise ValueError(f"unknown motion backend {backend!r}")
    features, statistics = extract_farneback_features(
        frames, grid_size=int(config.get("features", {}).get("flow_grid_size", 8))
    )
    return features, statistics, "opencv_farneback_optical_flow"
