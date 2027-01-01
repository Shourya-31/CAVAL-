"""Compact trainable visual feature encoder used by both visual branches."""

from __future__ import annotations

import torch
from torch import nn


class ConvEncoder(nn.Module):
    def __init__(self, output_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)


class FrameFeatureExtractor(nn.Module):
    """Encode whole frames and object crops with shared learned visual weights."""

    def __init__(self, embedding_dim: int = 128) -> None:
        super().__init__()
        self.encoder = ConvEncoder(embedding_dim)

    def forward(
        self, frames: torch.Tensor, object_crops: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if frames.ndim != 5 or frames.shape[2] != 3:
            raise ValueError("frames must have shape [batch, time, 3, height, width]")
        if object_crops.ndim != 6 or object_crops.shape[3] != 3:
            raise ValueError(
                "object_crops must have shape [batch, time, objects, 3, height, width]"
            )
        batch, time = frames.shape[:2]
        objects = object_crops.shape[2]
        scene = self.encoder(frames.flatten(0, 1)).reshape(batch, time, -1)
        crop_features = self.encoder(object_crops.flatten(0, 2))
        crop_features = crop_features.reshape(batch, time, objects, -1)
        return scene, crop_features
