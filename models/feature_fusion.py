"""Multi-branch projection, gated concatenation, and temporal fusion."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

BRANCH_NAMES = ("object", "scene", "motion")


class FeatureFusion(nn.Module):
    def __init__(
        self, branch_dim: int = 128, hidden_dim: int = 128, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.projections = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(branch_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                )
                for name in BRANCH_NAMES
            }
        )
        self.gates = nn.ModuleDict(
            {name: nn.Linear(hidden_dim, 1) for name in BRANCH_NAMES}
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * len(BRANCH_NAMES), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.temporal = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.time_embedding = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_weight = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        branches: dict[str, torch.Tensor],
        active_branches: Sequence[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        active = set(active_branches or BRANCH_NAMES)
        unknown = active.difference(BRANCH_NAMES)
        if unknown or not active:
            raise ValueError(f"invalid active branch set: {sorted(unknown or active)}")
        projected = {name: self.projections[name](branches[name]) for name in BRANCH_NAMES}
        gate_logits = torch.cat(
            [
                self.gates[name](projected[name])
                if name in active
                else torch.full_like(self.gates[name](projected[name]), -1e4)
                for name in BRANCH_NAMES
            ],
            dim=-1,
        )
        gate_weights = torch.softmax(gate_logits, dim=-1)
        gated = [
            projected[name] * gate_weights[..., index : index + 1]
            if name in active
            else torch.zeros_like(projected[name])
            for index, name in enumerate(BRANCH_NAMES)
        ]
        fused = self.fusion(torch.cat(gated, dim=-1))
        time = fused.shape[1]
        positions = torch.linspace(
            0.0, 1.0, time, device=fused.device, dtype=fused.dtype
        ).view(1, time, 1).expand(fused.shape[0], -1, -1)
        weighted_input = fused + self.time_embedding(positions)
        contextual, _ = self.temporal(weighted_input)
        time_weights = self.time_weight(contextual)
        return contextual, gate_weights, time_weights
