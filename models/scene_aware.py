"""Scene semantics enhanced by temporal differences and object context."""

from __future__ import annotations

import torch
from torch import nn


class SceneAwareModule(nn.Module):
    def __init__(
        self,
        scene_dim: int = 128,
        object_context_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.enhancer = nn.Sequential(
            nn.Linear(scene_dim * 2 + object_context_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(
        self, global_features: torch.Tensor, object_context: torch.Tensor
    ) -> torch.Tensor:
        if global_features.ndim != 3:
            raise ValueError("global_features must have shape [batch, time, features]")
        if global_features.shape[:2] != object_context.shape[:2]:
            raise ValueError("scene and object context batch/time dimensions must match")
        temporal_difference = torch.zeros_like(global_features)
        if global_features.shape[1] > 1:
            temporal_difference[:, 1:] = (
                global_features[:, 1:] - global_features[:, :-1]
            )
        fused = torch.cat((global_features, temporal_difference, object_context), dim=-1)
        return self.enhancer(fused)
