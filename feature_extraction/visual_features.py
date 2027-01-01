"""Normalize RGB frames into the tensor contract used by the visual CNN."""

from __future__ import annotations

import numpy as np
import torch


def prepare_frame_tensor(frames: np.ndarray) -> torch.Tensor:
    """Convert uint8 RGB `[T,H,W,3]` frames to float `[T,3,H,W]` in `[0,1]`."""
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("frames must have shape [time, height, width, 3]")
    if frames.dtype != np.uint8:
        raise ValueError("frame extractor must supply uint8 RGB frames")
    return torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float().div(255.0)
