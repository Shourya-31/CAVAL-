"""Masked supervised frame-level binary classification loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F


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
