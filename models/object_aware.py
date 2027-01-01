"""Object-aware context attention and temporal interaction modeling."""

from __future__ import annotations

import torch
from torch import nn


class ObjectAwareModule(nn.Module):
    def __init__(
        self,
        object_dim: int = 128,
        context_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.object_projection = nn.Sequential(
            nn.Linear(object_dim + context_dim + 5, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1, bias=False),
        )
        self.temporal = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

    def forward(
        self,
        object_embeddings: torch.Tensor,
        boxes: torch.Tensor,
        confidence: torch.Tensor,
        object_mask: torch.Tensor,
        scene_context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if object_embeddings.ndim != 4:
            raise ValueError("object_embeddings must have shape [batch, time, objects, dim]")
        batch, time, count, _ = object_embeddings.shape
        if boxes.shape != (batch, time, count, 4):
            raise ValueError("boxes must have shape [batch, time, objects, 4]")
        if confidence.shape != (batch, time, count):
            raise ValueError("confidence must have shape [batch, time, objects]")
        if object_mask.shape != (batch, time, count):
            raise ValueError("object_mask must have shape [batch, time, objects]")
        context = scene_context.unsqueeze(2).expand(-1, -1, count, -1)
        object_input = torch.cat(
            (object_embeddings, context, boxes, confidence.unsqueeze(-1)), dim=-1
        )
        projected = self.object_projection(object_input)
        logits = self.attention(projected).squeeze(-1)
        mask = object_mask.bool()
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=-1) * mask.to(logits.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        weighted = torch.sum(projected * weights.unsqueeze(-1), dim=2)
        contextual, _ = self.temporal(weighted)
        return contextual, weights
