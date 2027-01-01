from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from config import load_config
from evaluation.avenue import (
    _combine_errors,
    official_spatial_frame_iou,
    official_spatial_video_accuracy,
)
from models.avenue_normality import CAVALAvenueForecastModel
from training.avenue import split_normal_training_videos
from training.losses import masked_next_feature_loss


class AvenueTrainingTests(unittest.TestCase):
    def test_split_uses_only_normal_training_videos(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            train_dir = Path(temporary) / "training_videos"
            test_dir = Path(temporary) / "testing_videos"
            train_dir.mkdir()
            test_dir.mkdir()
            training = [train_dir / f"{index:02d}.avi" for index in range(1, 17)]
            train, validation = split_normal_training_videos(training, 17, 0.25)
            self.assertEqual((len(train), len(validation)), (12, 4))
            self.assertFalse(set(train) & set(validation))
            with self.assertRaisesRegex(ValueError, "training_videos"):
                split_normal_training_videos([test_dir / "01.avi", *training[1:]], 17, 0.25)

    def test_forecasting_model_and_normal_only_loss_are_finite(self) -> None:
        config = load_config()
        config["device"] = "cpu"
        config["model"]["hidden_dim"] = 32
        config["features"]["visual_embedding_dim"] = 32
        config["features"]["scene_feature_dim"] = 32
        config["features"]["motion_feature_dim"] = 128
        config["features"]["flow_grid_size"] = 8
        model = CAVALAvenueForecastModel(config)
        batch, frames, objects = 1, 4, 2
        output = model(
            frames=torch.rand(batch, frames, 3, 64, 64),
            object_crops=torch.rand(batch, frames, objects, 3, 32, 32),
            boxes=torch.rand(batch, frames, objects, 4),
            confidence=torch.rand(batch, frames, objects),
            object_mask=torch.ones(batch, frames, objects, dtype=torch.bool),
            motion_features=torch.rand(batch, frames, 128),
        )
        targets = {
            "scene": torch.rand(batch, frames, 96),
            "motion": torch.rand(batch, frames, 128),
            "object": torch.rand(batch, frames, 5),
        }
        loss, components = masked_next_feature_loss(
            output["forecasts"], targets, torch.ones(batch, frames, dtype=torch.bool)
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(components), {"scene", "motion", "object"})
        loss.backward()

    def test_official_spatial_iou_empty_union_and_strict_threshold(self) -> None:
        empty = np.zeros((4, 4), dtype=bool)
        self.assertEqual(official_spatial_frame_iou(empty, empty), 1.0)
        truth = empty.copy()
        truth[:2, :2] = True
        prediction = empty.copy()
        prediction[:2, :1] = True
        self.assertAlmostEqual(official_spatial_frame_iou(prediction, truth), 0.5)
        self.assertEqual(official_spatial_video_accuracy(np.array([0.5, 1.0]), 0.5), 0.5)

    def test_ablation_score_uses_only_active_branch_errors(self) -> None:
        errors = {
            "01.avi": {
                "object": np.array([1.0, 1.0]),
                "scene": np.array([100.0, 100.0]),
                "motion": np.array([1000.0, 1000.0]),
            }
        }
        scores = _combine_errors(errors, {"object": 1.0}, ("object",))
        np.testing.assert_allclose(scores["01.avi"], np.log1p([1.0, 1.0]))


if __name__ == "__main__":
    unittest.main()
