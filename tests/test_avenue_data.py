from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.io import savemat

from training.avenue_data import audit_avenue_dataset, load_avenue_masks, validate_zip


class AvenueDataTests(unittest.TestCase):
    def test_corrupted_zip_is_rejected_before_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "broken.zip"
            path.write_bytes(b"PK\x03\x04 incomplete archive")
            with self.assertRaisesRegex(ValueError, "invalid ZIP structure"):
                validate_zip(path)

    def test_official_cell_array_masks_are_read_as_binary_frames(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "1_label.mat"
            cells = np.empty((1, 2), dtype=object)
            cells[0, 0] = np.array([[0, 255], [0, 0]], dtype=np.uint8)
            cells[0, 1] = np.zeros((2, 2), dtype=np.uint8)
            savemat(path, {"volLabel": cells})
            masks = load_avenue_masks(path)
            self.assertEqual(len(masks), 2)
            np.testing.assert_array_equal(masks[0], [[False, True], [False, False]])
            self.assertFalse(masks[1].any())

    def test_video_and_mask_frame_counts_must_align(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            train_dir = dataset / "training_videos"
            test_dir = dataset / "testing_videos"
            mask_dir = root / "ground_truth" / "testing_label_mask"
            train_dir.mkdir(parents=True)
            test_dir.mkdir(parents=True)
            mask_dir.mkdir(parents=True)

            def create_video(path: Path, frames: int) -> None:
                writer = cv2.VideoWriter(
                    str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8.0, (32, 24)
                )
                self.assertTrue(writer.isOpened())
                try:
                    for index in range(frames):
                        writer.write(np.full((24, 32, 3), index, dtype=np.uint8))
                finally:
                    writer.release()

            for index in range(1, 17):
                create_video(train_dir / f"{index:02d}.avi", 2)
            for index in range(1, 22):
                create_video(test_dir / f"{index:02d}.avi", 2)
                cells = np.empty((1, 2), dtype=object)
                cells[0, 0] = np.zeros((24, 32), dtype=np.uint8)
                cells[0, 1] = np.zeros((24, 32), dtype=np.uint8)
                if index == 1:
                    cells = cells[:, :1]
                savemat(mask_dir / f"{index}_label.mat", {"volLabel": cells})

            with self.assertRaisesRegex(ValueError, "frame mismatch"):
                audit_avenue_dataset(dataset, root / "ground_truth", decode_all=True)


if __name__ == "__main__":
    unittest.main()
