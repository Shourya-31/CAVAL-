"""End-to-end CAVAL frame-wise anomaly localisation model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from models.feature_extractor import FrameFeatureExtractor
from models.feature_fusion import BRANCH_NAMES, FeatureFusion
from models.motion_aware import MotionAwareModule
from models.object_aware import ObjectAwareModule
from models.scene_aware import SceneAwareModule


class CAVALModel(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        feature_cfg = config.get("features", {})
        model_cfg = config.get("model", {})
        embedding_dim = int(
            feature_cfg.get(
                "visual_embedding_dim", feature_cfg.get("scene_feature_dim", 128)
            )
        )
        hidden_dim = int(model_cfg.get("hidden_dim", 128))
        motion_dim = int(feature_cfg.get("motion_feature_dim", 128))
        dropout = float(model_cfg.get("dropout", 0.1))

        self.visual = FrameFeatureExtractor(embedding_dim)
        self.object_branch = ObjectAwareModule(
            embedding_dim, embedding_dim, hidden_dim, dropout
        )
        self.scene_branch = SceneAwareModule(
            embedding_dim, hidden_dim, hidden_dim, dropout
        )
        self.motion_branch = MotionAwareModule(motion_dim, hidden_dim, dropout)
        self.fusion = FeatureFusion(hidden_dim, hidden_dim, dropout)
        self.branch_classifiers = nn.ModuleDict(
            {name: nn.Linear(hidden_dim, 1) for name in BRANCH_NAMES}
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        frames: torch.Tensor,
        object_crops: torch.Tensor,
        boxes: torch.Tensor,
        confidence: torch.Tensor,
        object_mask: torch.Tensor,
        motion_features: torch.Tensor,
        active_branches: Sequence[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        if frames.shape[:2] != motion_features.shape[:2]:
            raise ValueError("frame and motion feature batch/time dimensions must match")
        global_features, object_embeddings = self.visual(frames, object_crops)
        object_context, attention = self.object_branch(
            object_embeddings, boxes, confidence, object_mask, global_features
        )
        object_context_for_scene = (
            object_context
            if active_branches is None or "object" in active_branches
            else torch.zeros_like(object_context)
        )
        scene_context = self.scene_branch(global_features, object_context_for_scene)
        motion_context = self.motion_branch(motion_features)
        branches = {
            "object": object_context,
            "scene": scene_context,
            "motion": motion_context,
        }
        contextual, fusion_weights, time_weights = self.fusion(branches, active_branches)
        branch_logits = {
            name: self.branch_classifiers[name](branches[name]).squeeze(-1)
            for name in BRANCH_NAMES
        }
        logits = self.classifier(contextual * time_weights).squeeze(-1)
        return {
            "logits": logits,
            "probabilities": torch.sigmoid(logits),
            "branch_logits": branch_logits,
            "branch_probabilities": {
                name: torch.sigmoid(value) for name, value in branch_logits.items()
            },
            "object_attention": attention,
            "fusion_weights": fusion_weights,
            "time_weights": time_weights.squeeze(-1),
            "contextual_features": contextual,
        }
