from __future__ import annotations

import unittest

import torch

from config import load_config
from models.context_localizer import CAVALModel
from models.object_aware import ObjectAwareModule
from training.losses import masked_bce_with_logits


class ModuleTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)

    def test_object_attention_masks_padding_and_normalizes_valid_slots(self) -> None:
        module = ObjectAwareModule(dropout=0.0)
        objects = torch.randn(1, 3, 2, 128)
        boxes = torch.zeros(1, 3, 2, 4)
        confidence = torch.ones(1, 3, 2)
        mask = torch.tensor([[[True, True], [False, False], [True, False]]])
        context = torch.randn(1, 3, 128)
        features, weights = module(objects, boxes, confidence, mask, context)
        self.assertEqual(features.shape, (1, 3, 128))
        self.assertTrue(torch.allclose(weights[0, 0].sum(), torch.tensor(1.0)))
        self.assertEqual(float(weights[0, 1].sum()), 0.0)
        self.assertEqual(float(weights[0, 2, 1]), 0.0)

    def test_full_forward_and_ablation_outputs_are_framewise(self) -> None:
        config = load_config()
        config["device"] = "cpu"
        model = CAVALModel(config).eval()
        batch, time, objects, image_size = 2, 5, 3, 64
        inputs = {
            "frames": torch.rand(batch, time, 3, image_size, image_size),
            "object_crops": torch.rand(batch, time, objects, 3, 32, 32),
            "boxes": torch.rand(batch, time, objects, 4),
            "confidence": torch.rand(batch, time, objects),
            "object_mask": torch.ones(batch, time, objects, dtype=torch.bool),
            "motion_features": torch.rand(batch, time, 128),
        }
        with torch.inference_mode():
            full = model(**inputs)
            object_only = model(**inputs, active_branches=("object",))
        self.assertEqual(full["logits"].shape, (batch, time))
        self.assertEqual(full["object_attention"].shape, (batch, time, objects))
        self.assertEqual(full["fusion_weights"].shape, (batch, time, 3))
        self.assertEqual(full["time_weights"].shape, (batch, time))
        self.assertTrue(torch.isfinite(full["probabilities"]).all())
        self.assertTrue(torch.all((full["probabilities"] >= 0) & (full["probabilities"] <= 1)))
        self.assertTrue(torch.allclose(object_only["fusion_weights"][..., 0], torch.ones(batch, time)))

    def test_masked_bce_ignores_padded_frames(self) -> None:
        logits = torch.tensor([[0.0, 1.0, 80.0]])
        labels = torch.tensor([[0.0, 1.0, 0.0]])
        mask = torch.tensor([[True, True, False]])
        loss = masked_bce_with_logits(logits, labels, mask)
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            logits[:, :2], labels[:, :2]
        )
        self.assertTrue(torch.allclose(loss, expected))


if __name__ == "__main__":
    unittest.main()
