from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from feature_extraction.frame_extractor import extract_video_frames
from feature_extraction.motion_features import extract_farneback_features
from feature_extraction.object_detector import ForegroundProposalDetector
from feature_extraction.scene_features import scene_statistics


def make_video(path: Path, count: int = 8, size: int = 64) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (size, size))
    if not writer.isOpened():
        raise RuntimeError("OpenCV test video writer is unavailable")
    try:
        for index in range(count):
            frame = np.zeros((size, size, 3), dtype=np.uint8)
            cv2.rectangle(frame, (2 + index * 4, 18), (12 + index * 4, 30), (255, 255, 255), -1)
            writer.write(frame)
    finally:
        writer.release()


class FeatureTests(unittest.TestCase):
    def test_frame_sampling_preserves_source_indices_and_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.mp4"
            make_video(path)
            sequence = extract_video_frames(path, image_size=32, frame_stride=2, max_frames=3)
        self.assertEqual(sequence.frames.shape, (3, 32, 32, 3))
        self.assertEqual(sequence.frame_indices.tolist(), [0, 2, 4])
        np.testing.assert_allclose(sequence.timestamps, [0.0, 0.2, 0.4], atol=0.04)

    def test_scene_and_motion_features_have_fixed_finite_shapes(self) -> None:
        frames = np.zeros((5, 32, 32, 3), dtype=np.uint8)
        for index in range(1, len(frames)):
            frames[index, 8:18, 3 + index * 2 : 13 + index * 2] = 255
        _, descriptor = scene_statistics(frames[0])
        motion, stats = extract_farneback_features(frames, grid_size=4)
        self.assertEqual(descriptor.shape, (96,))
        self.assertEqual(motion.shape, (5, 32))
        self.assertTrue(np.isfinite(motion).all())
        self.assertEqual(motion[0].sum(), 0.0)
        self.assertEqual(len(stats), 5)

    def test_foreground_proposals_are_explicitly_not_semantic_detections(self) -> None:
        frames = np.zeros((6, 64, 64, 3), dtype=np.uint8)
        for index in range(1, len(frames)):
            frames[index, 20:36, index * 4 : index * 4 + 16] = 255
        detector = ForegroundProposalDetector(min_area_fraction=0.001)
        detections = detector.detect_sequence(frames)
        self.assertEqual(len(detections), len(frames))
        self.assertTrue(
            any(frame for frame in detections),
            "moving test object should yield at least one foreground proposal",
        )
        self.assertEqual(detector.source, "opencv_foreground_motion_proposals")


if __name__ == "__main__":
    unittest.main()
