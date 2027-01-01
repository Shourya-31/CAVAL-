"""Normal-only temporal forecasting wrapper for the CUHK Avenue protocol."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from models.context_localizer import CAVALModel

SCENE_TARGET_DIM = 96
OBJECT_SUMMARY_DIM = 5


def summarize_objects(boxes: torch.Tensor, confidence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Summarize object presence, center, scale, and confidence per frame."""
    valid = mask.to(boxes.dtype).unsqueeze(-1)
    count = valid.sum(dim=-2)
    denominator = count.clamp_min(1.0)
    center_x = (boxes[..., 0:1] + boxes[..., 2:3]) * 0.5
    center_y = (boxes[..., 1:2] + boxes[..., 3:4]) * 0.5
    area = (boxes[..., 2:3] - boxes[..., 0:1]).clamp_min(0) * (
        boxes[..., 3:4] - boxes[..., 1:2]
    ).clamp_min(0)
    mean_x = (center_x * valid).sum(dim=-2) / denominator
    mean_y = (center_y * valid).sum(dim=-2) / denominator
    mean_area = (area * valid).sum(dim=-2) / denominator
    mean_confidence = (
        confidence.unsqueeze(-1) * valid
    ).sum(dim=-2) / denominator
    count_fraction = count / max(1, boxes.shape[-2])
    return torch.cat(
        (
            count_fraction,
            mean_x,
            mean_y,
            mean_area,
            mean_confidence,
        ),
        dim=-1,
    )


class CAVALAvenueForecastModel(nn.Module):
    """Train CAVAL representations to forecast the next normal frame's evidence."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.caval = CAVALModel(config)
        hidden_dim = int(config.get("model", {}).get("hidden_dim", 128))
        motion_dim = int(config.get("features", {}).get("motion_feature_dim", 128))
        output_dims = {
            "scene": SCENE_TARGET_DIM,
            "motion": motion_dim,
            "object": OBJECT_SUMMARY_DIM,
        }
        self.forecasters = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, output_dim),
                )
                for name, output_dim in output_dims.items()
            }
        )

    def forward(
        self,
        frames: torch.Tensor,
        object_crops: torch.Tensor,
        boxes: torch.Tensor,
        confidence: torch.Tensor,
        object_mask: torch.Tensor,
        motion_features: torch.Tensor,
        active_branches: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        output = self.caval(
            frames=frames,
            object_crops=object_crops,
            boxes=boxes,
            confidence=confidence,
            object_mask=object_mask,
            motion_features=motion_features,
            active_branches=active_branches,
        )
        contextual = output["contextual_features"]
        if contextual.shape[1] < 2:
            raise ValueError("Avenue temporal forecasting requires at least two frames")
        output["forecasts"] = {
            name: head(contextual[:, :-1])
            for name, head in self.forecasters.items()
        }
        return output
