"""Video-level train/validation separation and frame-annotation parsing."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from feature_extraction.pipeline import extract_video_bundle
from feature_extraction.object_detector import build_detector
from feature_extraction.visual_features import prepare_frame_tensor

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@dataclass
class VideoAnnotations:
    frame_labels: dict[int, float]
    intervals: list[tuple[float, float, str]]
    intervals_complete: bool = False


def _video_lookup(video_dir: Path) -> tuple[list[Path], dict[str, list[Path]]]:
    paths = sorted(
        path.resolve()
        for path in video_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )
    lookup: dict[str, list[Path]] = {}
    for path in paths:
        relative = path.relative_to(video_dir.resolve()).as_posix().lower()
        lookup.setdefault(relative, []).append(path)
        lookup.setdefault(path.name.lower(), []).append(path)
    return paths, lookup


def _resolve_annotation_video(reference: str, video_dir: Path, lookup: dict[str, list[Path]]) -> Path:
    normalized = reference.replace("\\", "/").lstrip("./").lower()
    candidates = lookup.get(normalized, [])
    if not candidates:
        candidates = lookup.get(Path(normalized).name, [])
    unique = list(dict.fromkeys(candidates))
    if not unique:
        raise FileNotFoundError(
            f"annotation references {reference!r}, but no matching video exists under {video_dir}"
        )
    if len(unique) > 1:
        raise ValueError(
            f"ambiguous video annotation reference {reference!r}; use a unique relative path"
        )
    return unique[0]


def load_video_annotations(config: dict[str, Any]) -> dict[Path, VideoAnnotations]:
    video_dir = Path(config["data"]["video_dir"])
    _, lookup = _video_lookup(video_dir)
    annotations: dict[Path, VideoAnnotations] = {}
    csv_path = Path(config["data"]["frame_annotations_path"])
    if csv_path.is_file():
        with csv_path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            required = {"video", "frame_index", "label"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(
                    f"{csv_path} must contain columns: {', '.join(sorted(required))}"
                )
            for row in reader:
                path = _resolve_annotation_video(row["video"], video_dir, lookup)
                label = int(row["label"])
                if label not in (0, 1):
                    raise ValueError(f"frame labels must be 0 or 1; found {label}")
                frame_index = int(row["frame_index"])
                record = annotations.setdefault(path, VideoAnnotations({}, []))
                record.intervals_complete = True
                if frame_index in record.frame_labels:
                    raise ValueError(f"duplicate annotation for {path.name} frame {frame_index}")
                record.frame_labels[frame_index] = float(label)

    intervals_path = Path(config["data"]["interval_annotations_path"])
    if intervals_path.is_file():
        with intervals_path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        if not isinstance(payload, (dict, list)):
            raise ValueError("temporal interval JSON must be an object or a list")
        videos = payload if isinstance(payload, list) else payload.get("videos", [])
        if not isinstance(videos, list):
            raise ValueError("temporal interval JSON must contain a 'videos' list")
        for item in videos:
            path = _resolve_annotation_video(item["video"], video_dir, lookup)
            record = annotations.setdefault(path, VideoAnnotations({}, []))
            for interval in item.get("intervals", []):
                if "start_frame" in interval and "end_frame" in interval:
                    start, end, unit = interval["start_frame"], interval["end_frame"], "frame"
                elif "start_time" in interval and "end_time" in interval:
                    start, end, unit = interval["start_time"], interval["end_time"], "seconds"
                else:
                    raise ValueError(
                        "each interval needs start_frame/end_frame or start_time/end_time"
                    )
                start_value, end_value = float(start), float(end)
                if start_value < 0 or end_value < start_value:
                    raise ValueError(f"invalid anomaly interval: {interval}")
                record.intervals.append((start_value, end_value, unit))
    return annotations


def _labels_for_bundle(
    path: Path, annotations: VideoAnnotations, bundle: dict[str, Any]
) -> np.ndarray:
    labels = np.full(len(bundle["frame_indices"]), np.nan, dtype=np.float32)
    for position, (index, timestamp) in enumerate(
        zip(bundle["frame_indices"], bundle["timestamps"])
    ):
        if int(index) in annotations.frame_labels:
            labels[position] = annotations.frame_labels[int(index)]
    if annotations.intervals_complete:
        for start, end, unit in annotations.intervals:
            values = bundle["frame_indices"] if unit == "frame" else bundle["timestamps"]
            selected = (values >= start) & (values <= end)
            labels[selected] = 1.0
        labels[np.isnan(labels)] = 0.0
    if np.isnan(labels).any():
        missing = bundle["frame_indices"][np.isnan(labels)][:5].tolist()
        raise ValueError(
            f"incomplete frame labels for {path.name}; missing sampled frame indices {missing}. "
            "Use complete frame annotations or complete temporal intervals; video-level labels "
            "are not expanded to frames."
        )
    return labels


class VideoAnomalyDataset(Dataset[dict[str, Any]]):
    """One sample per video; every included video must have frame-level supervision."""

    def __init__(
        self,
        config: dict[str, Any],
        device: torch.device,
        video_paths: list[Path] | None = None,
    ) -> None:
        self.config = config
        self.device = device
        self.video_dir = Path(config["data"]["video_dir"]).resolve()
        self.video_paths, _ = _video_lookup(self.video_dir)
        self.annotations = load_video_annotations(config)
        self._detector = None
        self.labelled_paths = sorted(
            path for path in self.video_paths if path in self.annotations
        )
        selected = video_paths if video_paths is not None else self.labelled_paths
        self.video_paths = [Path(path).resolve() for path in selected]
        missing = [path for path in self.video_paths if path not in self.annotations]
        if missing:
            raise ValueError(f"videos lack frame-level annotations: {missing[:3]}")

    def __len__(self) -> int:
        return len(self.video_paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = self.video_paths[index]
        if self._detector is None:
            self._detector = build_detector(self.config, self.device)
        bundle = extract_video_bundle(
            str(path), self.config, self.device, detector=self._detector
        )
        labels = _labels_for_bundle(path, self.annotations[path], bundle)
        frames = prepare_frame_tensor(bundle["frames"])
        return {
            "video": str(path),
            "frames": frames,
            "object_crops": torch.from_numpy(bundle["object_crops"]),
            "boxes": torch.from_numpy(bundle["boxes"]),
            "confidence": torch.from_numpy(bundle["confidence"]),
            "object_mask": torch.from_numpy(bundle["object_mask"]),
            "motion_features": torch.from_numpy(bundle["motion_features"]),
            "labels": torch.from_numpy(labels),
            "frame_indices": torch.from_numpy(bundle["frame_indices"]),
            "timestamps": torch.from_numpy(bundle["timestamps"].astype(np.float32)),
        }


def collate_video_sequences(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("cannot collate an empty batch")
    max_time = max(sample["frames"].shape[0] for sample in samples)
    batch_size = len(samples)
    reference = samples[0]
    time_mask = torch.zeros(batch_size, max_time, dtype=torch.bool)
    result: dict[str, Any] = {"videos": [sample["video"] for sample in samples]}
    for key in (
        "frames",
        "object_crops",
        "boxes",
        "confidence",
        "object_mask",
        "motion_features",
        "labels",
        "frame_indices",
        "timestamps",
    ):
        shape = (batch_size, max_time, *reference[key].shape[1:])
        fill = -1 if key == "frame_indices" else 0
        padded = torch.full(shape, fill, dtype=reference[key].dtype)
        for batch_index, sample in enumerate(samples):
            count = sample[key].shape[0]
            padded[batch_index, :count] = sample[key]
            if key == "frames":
                time_mask[batch_index, :count] = True
        result[key] = padded
    result["time_mask"] = time_mask
    return result


def split_video_paths(
    config: dict[str, Any],
) -> tuple[list[Path], list[Path], list[Path]]:
    dataset = VideoAnomalyDataset(config, torch.device("cpu"))
    paths = dataset.labelled_paths
    if len(paths) < 3:
        raise ValueError(
            f"a leakage-free train/validation/test split needs at least three separately "
            f"annotated videos; found {len(paths)}. Add frame annotations for more videos."
        )
    seed = int(config.get("seed", 17))
    random.Random(seed).shuffle(paths)
    validation_fraction = float(
        config.get("training", {}).get(
            "validation_fraction",
            config.get("data", {}).get("validation_fraction", 0.2),
        )
    )
    test_fraction = float(config.get("data", {}).get("test_fraction", 0.2))
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("validation_fraction and test_fraction must be between 0 and 1")
    test_count = min(len(paths) - 2, max(1, round(len(paths) * test_fraction)))
    test = sorted(paths[:test_count])
    training_validation = paths[test_count:]
    validation_count = min(
        len(training_validation) - 1,
        max(1, round(len(training_validation) * validation_fraction)),
    )
    validation = sorted(training_validation[:validation_count])
    training = sorted(training_validation[validation_count:])
    if (
        set(training).intersection(validation)
        or set(training).intersection(test)
        or set(validation).intersection(test)
    ):
        raise RuntimeError("video leakage detected in train/validation/test split")
    return training, validation, test


def count_training_frame_labels(
    config: dict[str, Any], video_paths: list[Path]
) -> tuple[int, int]:
    """Count sampled labels from frame annotations only, without extracting features."""
    annotations = load_video_annotations(config)
    data_cfg = config.get("data", {})
    stride = int(data_cfg.get("frame_stride", 1))
    max_frames = data_cfg.get("max_frames")
    positives = 0
    negatives = 0
    for path in video_paths:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError(f"could not read video metadata for class weighting: {path}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        capture.release()
        if frame_count <= 0:
            raise RuntimeError(f"video reports no frames for class weighting: {path}")
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0
        indices = np.arange(0, frame_count, stride, dtype=np.int64)
        if max_frames is not None:
            indices = indices[: int(max_frames)]
        labels = np.full(len(indices), np.nan, dtype=np.float32)
        record = annotations[path]
        labels_by_index = record.frame_labels
        labels[:] = [labels_by_index.get(int(index), np.nan) for index in indices]
        if record.intervals_complete:
            times = indices.astype(np.float64) / fps
            for start, end, unit in record.intervals:
                values = indices if unit == "frame" else times
                labels[(values >= start) & (values <= end)] = 1.0
            labels[np.isnan(labels)] = 0.0
        if np.isnan(labels).any():
            missing = indices[np.isnan(labels)][:5].tolist()
            raise ValueError(
                f"incomplete frame labels for {path.name}; missing sampled frame indices "
                f"{missing}. Video-level labels are not expanded to frames."
            )
        positives += int(labels.sum())
        negatives += int(len(labels) - labels.sum())
    return positives, negatives
