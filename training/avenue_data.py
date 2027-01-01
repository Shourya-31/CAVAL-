"""Official CUHK Avenue archive preparation and integrity checks."""

from __future__ import annotations

import json
import os
import shutil
import stat
import zipfile
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import numpy as np
from scipy.io import loadmat, whosmat


TRAIN_VIDEO_COUNT = 16
TEST_VIDEO_COUNT = 21
VIDEO_SUFFIXES = {".avi", ".mp4", ".mov", ".mkv"}


@dataclass(frozen=True)
class VideoAudit:
    path: str
    split: str
    fps: float
    width: int
    height: int
    reported_frames: int
    decoded_frames: int
    annotation_frames: int | None = None
    annotation_shape: tuple[int, int] | None = None
    anomalous_frames: int | None = None


def validate_zip(path: str | Path) -> list[zipfile.ZipInfo]:
    """Require a readable central directory and a clean CRC check before extraction."""
    archive_path = Path(path)
    if not archive_path.is_file() or archive_path.stat().st_size == 0:
        raise ValueError(f"archive is missing or empty: {archive_path}")
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            if not members:
                raise ValueError(f"archive contains no members: {archive_path}")
            for member in members:
                member_path = PurePosixPath(member.filename)
                if (
                    member_path.is_absolute()
                    or ".." in member_path.parts
                    or stat.S_ISLNK(member.external_attr >> 16)
                ):
                    raise ValueError(
                        f"unsafe ZIP member path or link in {archive_path}: {member.filename}"
                    )
            bad_member = archive.testzip()
            if bad_member is not None:
                raise ValueError(
                    f"ZIP CRC validation failed for {bad_member!r} in {archive_path}"
                )
            return members
    except zipfile.BadZipFile as exc:
        raise ValueError(f"archive has invalid ZIP structure: {archive_path}: {exc}") from exc


def _extract_to_stage(
    archive_path: Path,
    staging_dir: Path,
    members: list[zipfile.ZipInfo],
) -> None:
    staging_dir.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(staging_dir, members=members)


def prepare_avenue_archives(
    dataset_archive: str | Path,
    ground_truth_archive: str | Path,
    dataset_destination: str | Path,
    ground_truth_destination: str | Path,
) -> tuple[Path, Path]:
    """Validate both official archives, then extract them without replacing existing data."""
    dataset_archive = Path(dataset_archive)
    ground_truth_archive = Path(ground_truth_archive)
    dataset_destination = Path(dataset_destination)
    ground_truth_destination = Path(ground_truth_destination)
    dataset_members = validate_zip(dataset_archive)
    ground_truth_members = validate_zip(ground_truth_archive)
    for destination in (dataset_destination, ground_truth_destination):
        if destination.exists():
            raise FileExistsError(
                f"refusing to overwrite existing Avenue data: {destination}"
            )

    dataset_stage = dataset_destination.with_name(dataset_destination.name + ".staging")
    ground_truth_stage = ground_truth_destination.with_name(
        ground_truth_destination.name + ".staging"
    )
    for stage in (dataset_stage, ground_truth_stage):
        if stage.exists():
            raise FileExistsError(f"staging directory already exists: {stage}")

    _extract_to_stage(dataset_archive, dataset_stage, dataset_members)
    _extract_to_stage(ground_truth_archive, ground_truth_stage, ground_truth_members)
    dataset_inner = dataset_stage / "Avenue Dataset"
    ground_truth_inner = ground_truth_stage / "ground_truth_demo"
    if not dataset_inner.is_dir() or not ground_truth_inner.is_dir():
        raise ValueError("official archive root directories do not match expected names")
    if not (dataset_inner / "training_videos").is_dir() or not (
        dataset_inner / "testing_videos"
    ).is_dir():
        raise ValueError("official Avenue archive is missing its video split directories")
    if not (ground_truth_inner / "testing_label_mask").is_dir():
        raise ValueError("ground-truth archive lacks testing_label_mask")

    dataset_destination.parent.mkdir(parents=True, exist_ok=True)
    ground_truth_destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(dataset_inner, dataset_destination)
    os.replace(ground_truth_inner, ground_truth_destination)
    shutil.rmtree(dataset_stage)
    shutil.rmtree(ground_truth_stage)
    return dataset_destination, ground_truth_destination


def load_avenue_masks(path: str | Path) -> list[np.ndarray]:
    """Load official volLabel cell arrays as a list of 2-D boolean masks."""
    annotation_path = Path(path)
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Avenue ground-truth MAT file is missing: {annotation_path}")
    try:
        payload = loadmat(annotation_path, variable_names=["volLabel"])
    except (OSError, ValueError, NotImplementedError) as exc:
        raise ValueError(f"could not read Avenue labels from {annotation_path}: {exc}") from exc
    if "volLabel" not in payload:
        raise ValueError(f"{annotation_path} does not contain the official 'volLabel' variable")
    cells = np.asarray(payload["volLabel"])
    if cells.dtype != object or cells.size == 0:
        raise ValueError(f"volLabel in {annotation_path} is not a non-empty MATLAB cell array")
    masks: list[np.ndarray] = []
    expected_shape: tuple[int, int] | None = None
    for index, cell in enumerate(cells.ravel()):
        mask = np.asarray(cell)
        if mask.ndim != 2 or mask.size == 0:
            raise ValueError(
                f"volLabel frame {index} in {annotation_path} is not a 2-D mask"
            )
        if expected_shape is None:
            expected_shape = (int(mask.shape[0]), int(mask.shape[1]))
        elif mask.shape != expected_shape:
            raise ValueError(f"inconsistent mask dimensions in {annotation_path}")
        masks.append(mask != 0)
    return masks


def inspect_mat_archive(path: str | Path) -> list[dict[str, Any]]:
    """Return actual MAT variable names, shapes, and MATLAB/scipy data types."""
    result: list[dict[str, Any]] = []
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.is_dir() or not member.filename.lower().endswith(".mat"):
                continue
            try:
                variables = whosmat(BytesIO(archive.read(member)))
            except (OSError, ValueError, NotImplementedError) as exc:
                raise ValueError(f"could not inspect MAT member {member.filename}: {exc}") from exc
            result.append(
                {
                    "member": member.filename,
                    "variables": [
                        {"name": name, "shape": list(shape), "mat_type": mat_type}
                        for name, shape, mat_type in variables
                    ],
                }
            )
    return result


def _video_metadata(path: Path, split: str, decode_all: bool) -> tuple[VideoAudit, int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open Avenue video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    decoded_frames = 0
    try:
        if decode_all:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame is None or frame.shape[:2] != (height, width):
                    raise RuntimeError(f"invalid decoded frame in Avenue video: {path}")
                decoded_frames += 1
        else:
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"first frame could not be decoded: {path}")
            decoded_frames = 1
    finally:
        capture.release()
    if not np.isfinite(fps) or fps <= 0 or min(width, height, reported_frames) <= 0:
        raise RuntimeError(f"invalid video metadata in {path}")
    if decode_all and decoded_frames != reported_frames:
        raise RuntimeError(
            f"frame-count mismatch in {path}: metadata={reported_frames}, decoded={decoded_frames}"
        )
    return (
        VideoAudit(
            path=str(path),
            split=split,
            fps=fps,
            width=width,
            height=height,
            reported_frames=reported_frames,
            decoded_frames=decoded_frames,
        ),
        decoded_frames,
    )


def audit_avenue_dataset(
    dataset_root: str | Path,
    ground_truth_root: str | Path,
    decode_all: bool = True,
) -> dict[str, Any]:
    """Audit the official 16/21 splits and frame-aligned spatial annotations."""
    dataset_root = Path(dataset_root)
    ground_truth_root = Path(ground_truth_root)
    train_dir = dataset_root / "training_videos"
    test_dir = dataset_root / "testing_videos"
    mask_dir = ground_truth_root / "testing_label_mask"
    train_videos = sorted(
        path for path in train_dir.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )
    test_videos = sorted(
        path for path in test_dir.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )
    if len(train_videos) != TRAIN_VIDEO_COUNT:
        raise ValueError(
            f"expected {TRAIN_VIDEO_COUNT} Avenue training videos, found {len(train_videos)}"
        )
    if len(test_videos) != TEST_VIDEO_COUNT:
        raise ValueError(
            f"expected {TEST_VIDEO_COUNT} Avenue testing videos, found {len(test_videos)}"
        )

    video_audits: list[VideoAudit] = []
    for video in train_videos:
        audit, _ = _video_metadata(video, "training_normal_only", decode_all)
        video_audits.append(audit)

    annotation_files = {
        int(path.stem.removesuffix("_label")): path
        for path in mask_dir.glob("*_label.mat")
    }
    expected_indices = set(range(1, TEST_VIDEO_COUNT + 1))
    missing_annotations = sorted(expected_indices.difference(annotation_files))
    extra_annotations = sorted(set(annotation_files).difference(expected_indices))
    if missing_annotations or extra_annotations:
        raise ValueError(
            f"Avenue annotation/video index mismatch: missing={missing_annotations}, "
            f"extra={extra_annotations}"
        )

    for video in test_videos:
        try:
            video_index = int(video.stem)
        except ValueError as exc:
            raise ValueError(f"unexpected Avenue test video name: {video.name}") from exc
        if video_index not in expected_indices:
            raise ValueError(f"unexpected Avenue test video index: {video.name}")
        audit, _ = _video_metadata(video, "held_out_test", decode_all)
        masks = load_avenue_masks(annotation_files[video_index])
        mask_shape = masks[0].shape
        frame_count = (
            audit.decoded_frames if decode_all else audit.reported_frames
        )
        if len(masks) != frame_count:
            raise ValueError(
                f"video/ground-truth frame mismatch for {video.name}: "
                f"video_frames={frame_count}, masks={len(masks)}"
            )
        if mask_shape != (audit.height, audit.width):
            raise ValueError(
                f"video/ground-truth resolution mismatch for {video.name}: "
                f"video={(audit.height, audit.width)}, masks={mask_shape}"
            )
        audit = VideoAudit(
            **{
                **asdict(audit),
                "annotation_frames": len(masks),
                "annotation_shape": mask_shape,
                "anomalous_frames": sum(bool(mask.any()) for mask in masks),
            }
        )
        video_audits.append(audit)

    return {
        "dataset": "CUHK Avenue",
        "dataset_root": str(dataset_root.resolve()),
        "ground_truth_root": str(ground_truth_root.resolve()),
        "training_video_count": len(train_videos),
        "testing_video_count": len(test_videos),
        "ground_truth_video_count": len(annotation_files),
        "all_testing_annotations_frame_aligned": True,
        "spatial_annotation_format": "MATLAB volLabel cell array of uint8 pixel masks",
        "videos": [asdict(item) for item in video_audits],
    }


def save_audit_report(
    audit: dict[str, Any],
    mat_metadata: list[dict[str, Any]],
    json_path: str | Path,
    markdown_path: str | Path,
) -> None:
    json_path = Path(json_path)
    markdown_path = Path(markdown_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps({**audit, "mat_archive_metadata": mat_metadata}, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# CUHK Avenue dataset audit",
        "",
        f"- Training videos: {audit['training_video_count']} (normal-only protocol)",
        f"- Held-out testing videos: {audit['testing_video_count']}",
        f"- Ground-truth videos: {audit['ground_truth_video_count']}",
        f"- Frame alignment: {audit['all_testing_annotations_frame_aligned']}",
        f"- Spatial labels: {audit['spatial_annotation_format']}",
        "",
        "| Split | Video | FPS | Resolution | Decoded frames | GT frames | Frames with mask |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for item in audit["videos"]:
        lines.append(
            f"| {item['split']} | {Path(item['path']).name} | {item['fps']:.3f} | "
            f"{item['width']}x{item['height']} | {item['decoded_frames']} | "
            f"{item['annotation_frames'] if item['annotation_frames'] is not None else '—'} | "
            f"{item['anomalous_frames'] if item['anomalous_frames'] is not None else '—'} |"
        )
    lines.extend(
        [
            "",
            "MAT variables, dimensions, and data types are recorded in the companion JSON.",
            "Ground-truth labels were used only for held-out testing, never for model fitting.",
        ]
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
