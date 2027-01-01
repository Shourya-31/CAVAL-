"""Masked supervised frame-level binary classification loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Mapping


def masked_bce_with_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    time_mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if logits.shape != labels.shape or logits.shape != time_mask.shape:
        raise ValueError("logits, labels, and time_mask must have identical shapes")
    losses = F.binary_cross_entropy_with_logits(
        logits, labels.float(), reduction="none", pos_weight=pos_weight
    )
    valid = time_mask.to(losses.dtype)
    return (losses * valid).sum() / valid.sum().clamp_min(1.0)


def masked_next_feature_loss(
    predictions: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor],
    time_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Forecast the next normal frame's scene, motion, and object evidence."""
    if time_mask.ndim != 2 or time_mask.shape[1] < 2:
        raise ValueError("time_mask must have shape [batch,time] with time >= 2")
    valid = time_mask[:, :-1].bool() & time_mask[:, 1:].bool()
    if not valid.any():
        raise ValueError("next-feature objective has no valid adjacent frame pairs")
    expected = {"scene", "motion", "object"}
    if set(predictions) != expected or set(targets) != expected:
        raise ValueError("forecast predictions and targets must contain scene, motion, object")
    components: dict[str, torch.Tensor] = {}
    for name in sorted(expected):
        prediction = predictions[name]
        target = targets[name][:, 1:].to(prediction.dtype)
        if prediction.shape != target.shape or prediction.shape[:2] != valid.shape:
            raise ValueError(f"{name} forecast and target shapes do not align")
        per_frame = F.smooth_l1_loss(prediction, target, reduction="none").mean(dim=-1)
        components[name] = (per_frame * valid.to(per_frame.dtype)).sum() / valid.sum()
    return torch.stack(list(components.values())).mean(), components
