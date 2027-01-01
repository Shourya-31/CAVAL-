from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from config import load_config
from evaluation.metrics import compute_frame_metrics, temporal_localisation_metrics
from inference.predictor import predict_video
from training.dataset import (
    VideoAnnotations,
    _labels_for_bundle,
    count_training_frame_labels,
    split_video_paths,
)


class PipelineTests(unittest.TestCase):
    def test_empty_complete_interval_file_means_normal_frames(self) -> None:
        labels = _labels_for_bundle(
            Path("normal.mp4"),
            VideoAnnotations({}, [], intervals_complete=True),
            {
                "frame_indices": np.array([0, 1, 2]),
                "timestamps": np.array([0.0, 0.1, 0.2]),
            },
        )
        np.testing.assert_array_equal(labels, [0.0, 0.0, 0.0])

    def test_class_weight_counts_only_explicit_training_frame_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video_dir = root / "videos"
            annotation_dir = root / "annotations"
            video_dir.mkdir()
            annotation_dir.mkdir()
            video = video_dir / "clip.mp4"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"mp4v"), 8, (32, 32)
            )
            self.assertTrue(writer.isOpened())
            try:
                for index in range(8):
                    writer.write(np.full((32, 32, 3), index * 20, dtype=np.uint8))
            finally:
                writer.release()
            annotations = annotation_dir / "frames.csv"
            annotations.write_text(
                "video,frame_index,label\n"
                + "".join(
                    f"clip.mp4,{index},{int(index < 2)}\n" for index in range(8)
                ),
                encoding="utf-8",
            )
            config = load_config()
            config["data"]["video_dir"] = str(video_dir)
            config["data"]["frame_annotations_path"] = str(annotations)
            config["data"]["interval_annotations_path"] = str(
                annotation_dir / "missing.json"
            )
            positives, negatives = count_training_frame_labels(config, [video])
            self.assertEqual((positives, negatives), (2, 6))

    def test_video_split_is_disjoint_and_metrics_report_unsupported_auc(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video_dir = root / "videos"
            annotation_dir = root / "annotations"
            video_dir.mkdir()
            annotation_dir.mkdir()
            for name in ("a.mp4", "b.mp4", "c.mp4"):
                (video_dir / name).touch()
            csv_path = annotation_dir / "frames.csv"
            csv_path.write_text(
                "video,frame_index,label\na.mp4,0,0\nb.mp4,0,1\nc.mp4,0,0\n",
                encoding="utf-8",
            )
            config = load_config()
            config["data"]["video_dir"] = str(video_dir)
            config["data"]["frame_annotations_path"] = str(csv_path)
            config["data"]["interval_annotations_path"] = str(annotation_dir / "missing.json")
            train, validation, test = split_video_paths(config)
            self.assertEqual(len(train), 1)
            self.assertEqual(len(validation), 1)
            self.assertEqual(len(test), 1)
            self.assertFalse(set(train) & set(validation))
            self.assertFalse(set(train) & set(test))
            metrics = compute_frame_metrics(np.zeros(3), np.array([0.1, 0.2, 0.3]))
            self.assertIsNone(metrics["roc_auc"])
            self.assertFalse(metrics["roc_auc_supported"])
            temporal = temporal_localisation_metrics(
                {"clip": np.array([0, 1, 1, 0])},
                {"clip": np.array([0, 1, 0, 0])},
                iou_threshold=0.1,
            )
            self.assertEqual(temporal["true_event_count"], 1.0)
            self.assertEqual(temporal["predicted_event_count"], 1.0)

    def test_end_to_end_untrained_inference_writes_auditable_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / "tiny.mp4"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"mp4v"), 8, (64, 64)
            )
            self.assertTrue(writer.isOpened(), "OpenCV must be able to encode the test clip")
            try:
                for index in range(8):
                    frame = np.zeros((64, 64, 3), dtype=np.uint8)
                    cv2.circle(frame, (8 + index * 5, 32), 6, (255, 255, 255), -1)
                    writer.write(frame)
            finally:
                writer.release()

            config = load_config()
            config["device"] = "cpu"
            config["features"]["detector"]["backend"] = "foreground"
            config["data"]["max_frames"] = 8
            config["data"]["image_size"] = 64
            config["data"]["max_objects"] = 4
            config["features"]["roi_size"] = 32
            report = predict_video(
                video,
                config,
                checkpoint_path=None,
                threshold=0.5,
                output_dir=root / "results",
            )
            self.assertEqual(report["model_status"], "untrained_random_initialization")
            self.assertFalse(report["research_result"])
            for output in report["outputs"].values():
                self.assertTrue(Path(output).is_file(), output)
            with Path(report["outputs"]["frame_scores_csv"]).open(
                "r", newline="", encoding="utf-8"
            ) as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertEqual(int(rows[0]["frame_index"]), 0)
            self.assertEqual(
                rows[0]["model_status"], "untrained_random_initialization"
            )
            self.assertEqual(rows[0]["research_result"], "False")
            self.assertIn("motion_branch_score", rows[0])
            self.assertIn("object_evidence", rows[0])


if __name__ == "__main__":
    unittest.main()
