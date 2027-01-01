"""Projection and temporal encoding of optical-flow or DisMo motion features."""

from __future__ import annotations

import torch
from torch import nn


class MotionAwareModule(nn.Module):
    def __init__(
        self, motion_dim: int = 128, hidden_dim: int = 128, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(motion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.temporal = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

    def forward(self, motion_features: torch.Tensor) -> torch.Tensor:
        if motion_features.ndim != 3:
            raise ValueError("motion_features must have shape [batch, time, features]")
        projected = self.projection(motion_features)
        output, _ = self.temporal(projected)
        return output
