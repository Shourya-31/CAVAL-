"""Normal-only Avenue forecasting training and reusable feature caching."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import random
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from feature_extraction.object_detector import build_detector
from feature_extraction.pipeline import extract_video_bundle
from feature_extraction.visual_features import prepare_frame_tensor
from models.avenue_normality import CAVALAvenueForecastModel, summarize_objects
from training.losses import masked_next_feature_loss
from training.trainer import seed_everything, select_device

LOGGER = logging.getLogger(__name__)
CACHE_ARRAYS = (
    "frames",
    "object_crops",
    "boxes",
    "confidence",
    "object_mask",
    "scene_features",
    "motion_features",
    "frame_indices",
    "timestamps",
    "resize_transforms",
)
MODEL_INPUTS = (
    "frames",
    "object_crops",
    "boxes",
    "confidence",
    "object_mask",
    "motion_features",
)


@dataclass(frozen=True)
class CachedAvenueVideo:
    name: str
    source: str
    cache_dir: Path
    frame_count: int
    stride: int
    fps: float
    original_size: tuple[int, int]


def discover_avenue_videos(
    dataset_root: str | Path,
) -> tuple[list[Path], list[Path]]:
    root = Path(dataset_root)
    train_dir = root / "training_videos"
    test_dir = root / "testing_videos"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"Avenue videos must contain training_videos and testing_videos under {root}"
        )
    train = sorted(train_dir.glob("*.avi"), key=lambda path: int(path.stem))
    test = sorted(test_dir.glob("*.avi"), key=lambda path: int(path.stem))
    if len(train) != 16 or len(test) != 21:
        raise ValueError(
            f"expected 16 Avenue training and 21 testing AVI files; found {len(train)} and {len(test)}"
        )
    return train, test


def split_normal_training_videos(
    training_videos: list[Path],
    seed: int,
    validation_fraction: float,
) -> tuple[list[Path], list[Path]]:
    """Split only the official normal training videos; test paths are never accepted."""
    if len(training_videos) < 2:
        raise ValueError("at least two normal training videos are required")
    if not 0 < validation_fraction < 1:
        raise ValueError("Avenue validation_fraction must be between 0 and 1")
    paths = [Path(path).resolve() for path in training_videos]
    if any(path.parent.name.lower() != "training_videos" for path in paths):
        raise ValueError("normal-only training split accepts training_videos paths only")
    shuffled = paths.copy()
    random.Random(seed).shuffle(shuffled)
    validation_count = min(
        len(shuffled) - 1,
        max(1, round(len(shuffled) * validation_fraction)),
    )
    train = sorted(shuffled[validation_count:])
    validation = sorted(shuffled[:validation_count])
    if set(train) & set(validation):
        raise RuntimeError("Avenue train/validation split overlaps")
    return train, validation


def _cache_fingerprint(
    video: Path, split: str, stride: int, config: dict[str, Any]
) -> str:
    data_cfg = config.get("data", {})
    feature_cfg = config.get("features", {})
    detector_cfg = feature_cfg.get("detector", {})
    avenue_cfg = config.get("avenue", {})
    identity = {
        "source": str(video.resolve()),
        "bytes": video.stat().st_size,
        "mtime_ns": video.stat().st_mtime_ns,
        "split": split,
        "stride": stride,
        "image_size": data_cfg.get("image_size", 128),
        "max_objects": avenue_cfg.get(
            "max_objects", data_cfg.get("max_objects", 12)
        ),
        "roi_size": avenue_cfg.get("roi_size", feature_cfg.get("roi_size", 64)),
        "flow_grid_size": feature_cfg.get("flow_grid_size", 8),
        "detector": detector_cfg.get("backend", "foreground"),
        "motion": feature_cfg.get("motion", {}).get("backend", "optical_flow"),
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]


def _load_cache(cache_dir: Path) -> CachedAvenueVideo:
    metadata_path = cache_dir / "metadata.json"
    if not metadata_path.is_file():
        raise ValueError(f"incomplete Avenue feature cache: {cache_dir}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    missing = [name for name in CACHE_ARRAYS if not (cache_dir / f"{name}.npy").is_file()]
    if missing:
        raise ValueError(f"incomplete Avenue cache {cache_dir}; missing arrays {missing}")
    return CachedAvenueVideo(
        name=str(metadata["name"]),
        source=str(metadata["source"]),
        cache_dir=cache_dir,
        frame_count=int(metadata["frame_count"]),
        stride=int(metadata["stride"]),
        fps=float(metadata["fps"]),
        original_size=tuple(int(value) for value in metadata["original_size"]),
    )


def cache_avenue_features(
    videos: Iterable[Path],
    split: str,
    config: dict[str, Any],
    stride: int,
    device: torch.device,
) -> list[CachedAvenueVideo]:
    """Extract deterministic CAVAL inputs once and retain them as ignored .npy caches."""
    if stride < 1:
        raise ValueError("Avenue frame stride must be >= 1")
    cache_root = Path(config["avenue"]["feature_cache_dir"]) / split
    cache_root.mkdir(parents=True, exist_ok=True)
    extraction_config = {
        **config,
        "data": {
            **config["data"],
            "frame_stride": stride,
            "max_frames": None,
            "max_objects": int(config["avenue"].get("max_objects", 4)),
        },
        "features": {
            **config["features"],
            "roi_size": int(config["avenue"].get("roi_size", 32)),
        },
    }
    detector = build_detector(config, device)
    results: list[CachedAvenueVideo] = []
    for video in videos:
        video = Path(video).resolve()
        fingerprint = _cache_fingerprint(video, split, stride, config)
        cache_dir = cache_root / f"{video.stem}_{fingerprint}"
        if cache_dir.exists():
            results.append(_load_cache(cache_dir))
            continue
        stage = cache_root / f".{video.stem}_{fingerprint}.{os.getpid()}.tmp"
        stage.mkdir(parents=False, exist_ok=False)
        bundle: dict[str, Any] | None = None
        try:
            bundle = extract_video_bundle(
                str(video), extraction_config, device, detector=detector
            )
            arrays = {
                "frames": bundle["frames"],
                "object_crops": bundle["object_crops"],
                "boxes": bundle["boxes"],
                "confidence": bundle["confidence"],
                "object_mask": bundle["object_mask"],
                "scene_features": bundle["scene_features"],
                "motion_features": bundle["motion_features"],
                "frame_indices": bundle["frame_indices"],
                "timestamps": bundle["timestamps"],
                "resize_transforms": bundle["resize_transforms"],
            }
            for name, array in arrays.items():
                np.save(stage / f"{name}.npy", array, allow_pickle=False)
            metadata = {
                "name": video.name,
                "source": str(video),
                "frame_count": len(bundle["frames"]),
                "stride": stride,
                "fps": bundle["fps"],
                "original_size": list(bundle["original_size"]),
                "detector_backend": bundle["detector_backend"],
                "motion_backend": bundle["motion_backend"],
                "fingerprint": fingerprint,
            }
            (stage / "metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
            os.replace(stage, cache_dir)
            results.append(_load_cache(cache_dir))
            LOGGER.info(
                "cached %s frames=%d detector=%s motion=%s",
                video.name,
                len(bundle["frames"]),
                bundle["detector_backend"],
                bundle["motion_backend"],
            )
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        finally:
            if bundle is not None:
                del bundle
    return results


class AvenueSequenceChunks(Dataset[dict[str, Any]]):
    """Lazy fixed-window reader over cached feature arrays."""

    def __init__(
        self, videos: list[CachedAvenueVideo], sequence_length: int
    ) -> None:
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least two")
        self.videos = videos
        self.sequence_length = sequence_length
        self.segments: list[tuple[int, int, int]] = []
        step = sequence_length - 1
        for video_index, video in enumerate(videos):
            for start in range(0, video.frame_count - 1, step):
                end = min(start + sequence_length, video.frame_count)
                if end - start >= 2:
                    self.segments.append((video_index, start, end))
        if not self.segments:
            raise ValueError("no Avenue video chunks contain adjacent frames")

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, index: int) -> dict[str, Any]:
        video_index, start, end = self.segments[index]
        video = self.videos[video_index]
        arrays = {
            name: np.load(video.cache_dir / f"{name}.npy", mmap_mode="r")[
                start:end
            ]
            for name in CACHE_ARRAYS
        }
        frames = np.asarray(arrays["frames"]).copy()
        tensors = {
            "frames": prepare_frame_tensor(frames),
            "object_crops": torch.from_numpy(np.asarray(arrays["object_crops"]).copy()),
            "boxes": torch.from_numpy(np.asarray(arrays["boxes"]).copy()),
            "confidence": torch.from_numpy(np.asarray(arrays["confidence"]).copy()),
            "object_mask": torch.from_numpy(np.asarray(arrays["object_mask"]).copy()),
            "scene_features": torch.from_numpy(
                np.asarray(arrays["scene_features"]).copy()
            ),
            "motion_features": torch.from_numpy(
                np.asarray(arrays["motion_features"]).copy()
            ),
            "frame_indices": torch.from_numpy(
                np.asarray(arrays["frame_indices"]).copy()
            ),
            "timestamps": torch.from_numpy(np.asarray(arrays["timestamps"]).copy()),
        }
        tensors["object_summary"] = summarize_objects(
            tensors["boxes"].unsqueeze(0),
            tensors["confidence"].unsqueeze(0),
            tensors["object_mask"].unsqueeze(0),
        ).squeeze(0)
        tensors["video"] = video.name
        tensors["source"] = video.source
        return tensors


def _model_inputs(batch: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: batch[name].to(device, non_blocking=True) for name in MODEL_INPUTS}


def _targets(batch: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        name: batch[target].to(device, non_blocking=True)
        for name, target in (
            ("scene", "scene_features"),
            ("motion", "motion_features"),
            ("object", "object_summary"),
        )
    }


def _run_epoch(
    model: CAVALAvenueForecastModel,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    gradient_clip_norm: float,
    description: str,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "scene": 0.0, "motion": 0.0, "object": 0.0}
    valid_transitions = 0
    for batch in tqdm(loader, desc=description, leave=False):
        values = _model_inputs(batch, device)
        target = _targets(batch, device)
        time_mask = torch.ones(
            values["frames"].shape[:2], dtype=torch.bool, device=device
        )
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            output = model(**values)
            loss, components = masked_next_feature_loss(
                output["forecasts"], target, time_mask
            )
            if training:
                loss.backward()
                if gradient_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), gradient_clip_norm
                    )
                optimizer.step()
        transition_count = int(
            (time_mask[:, :-1] & time_mask[:, 1:]).sum().item()
        )
        totals["loss"] += float(loss.detach().item()) * transition_count
        for name, component in components.items():
            totals[name] += float(component.detach().item()) * transition_count
        valid_transitions += transition_count
    if not valid_transitions:
        raise RuntimeError(f"{description} had no training windows")
    return {key: value / valid_transitions for key, value in totals.items()}


def _atomic_torch_save(state: dict[str, Any], destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, destination)


def train_avenue(
    config: dict[str, Any],
    epochs: int | None = None,
    run_name: str | None = None,
    resume_checkpoint: str | Path | None = None,
) -> Path:
    """Train a CAVAL forecaster on normal Avenue training videos only."""
    seed = int(config.get("seed", 17))
    seed_everything(seed)
    device = select_device(config)
    avenue_cfg = config["avenue"]
    dataset_root = Path(avenue_cfg["dataset_root"])
    train_videos, test_videos = discover_avenue_videos(dataset_root)
    train_paths, validation_paths = split_normal_training_videos(
        train_videos,
        seed,
        float(avenue_cfg.get("validation_fraction", 0.25)),
    )
    stride = int(avenue_cfg.get("train_frame_stride", 1))
    train_cached = cache_avenue_features(
        train_paths, "train", config, stride, device
    )
    validation_cached = cache_avenue_features(
        validation_paths, "validation", config, stride, device
    )
    sequence_length = int(avenue_cfg.get("sequence_length", 64))
    train_data = AvenueSequenceChunks(train_cached, sequence_length)
    validation_data = AvenueSequenceChunks(validation_cached, sequence_length)
    batch_size = int(avenue_cfg.get("batch_size", 1))
    if batch_size != 1:
        raise ValueError("Avenue currently requires batch_size=1 for variable video windows")
    loader_options = {
        "batch_size": 1,
        "num_workers": 0,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_data, shuffle=True, **loader_options)
    validation_loader = DataLoader(validation_data, shuffle=False, **loader_options)

    model = CAVALAvenueForecastModel(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(avenue_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(avenue_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=int(avenue_cfg.get("scheduler_patience", 2)),
    )
    epoch_count = int(epochs if epochs is not None else avenue_cfg.get("epochs", 10))
    if epoch_count < 1:
        raise ValueError("Avenue training epochs must be positive")
    checkpoint_root = Path(config["training"]["checkpoint_dir"]) / "avenue"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    log_dir = Path(config["outputs"]["logs_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    resume_value = resume_checkpoint or config.get("training", {}).get(
        "resume_checkpoint"
    )
    start_epoch = 0
    best_validation = float("inf")
    if resume_value:
        resume_path = Path(resume_value)
        if not resume_path.is_absolute():
            resume_path = Path(config["_project_root"]) / resume_path
        resume_path = resume_path.resolve()
        if not resume_path.is_file() or resume_path.name != "last.pt":
            raise ValueError("Avenue resume requires an existing last.pt checkpoint")
        state = torch.load(resume_path, map_location=device, weights_only=False)
        if set(state["training_videos"]) != {str(path) for path in train_paths} or set(
            state["validation_videos"]
        ) != {str(path) for path in validation_paths}:
            raise ValueError("Avenue resume checkpoint uses a different video split")
        if int(state["seed"]) != seed:
            raise ValueError("Avenue resume checkpoint uses a different random seed")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        start_epoch = int(state["epoch"])
        best_validation = float(state["best_validation_loss"])
        run_dir = resume_path.parent
        if run_name and run_name != run_dir.name:
            raise ValueError("--run-name must match the resumed checkpoint directory")
        history_path = Path(state["history_csv"])
        if not history_path.is_file() or not (run_dir / "best.pt").is_file():
            raise FileNotFoundError("Avenue resume requires its history CSV and best.pt")
        with history_path.open("r", newline="", encoding="utf-8") as stream:
            history_rows = list(csv.DictReader(stream))
        committed_rows = [
            row for row in history_rows if int(row["epoch"]) <= start_epoch
        ]
        if (
            len(committed_rows) != start_epoch
            or int(committed_rows[-1]["epoch"]) != start_epoch
        ):
            raise ValueError("Avenue resume history does not match the last checkpoint")
        if len(committed_rows) != len(history_rows):
            with history_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(committed_rows[0]))
                writer.writeheader()
                writer.writerows(committed_rows)
        LOGGER.info("Resuming Avenue run at epoch %d from %s", start_epoch, resume_path)
    else:
        run_name = run_name or datetime.now().strftime(
            f"normal_forecast_seed{seed}_%Y%m%d_%H%M%S"
        )
        run_dir = checkpoint_root / run_name
        run_dir.mkdir(parents=False, exist_ok=False)
        history_path = log_dir / f"{run_name}_training_history.csv"
    if epoch_count <= start_epoch:
        raise ValueError(
            f"configured Avenue epochs ({epoch_count}) must exceed resumed epoch ({start_epoch})"
        )
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    history_fields = [
        "epoch",
        "training_loss",
        "validation_loss",
        "validation_scene_loss",
        "validation_motion_loss",
        "validation_object_loss",
        "learning_rate",
        "epoch_seconds",
        "peak_gpu_memory_bytes",
    ]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start_time = time.perf_counter()
    history_mode = "a" if start_epoch else "w"
    with history_path.open(history_mode, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=history_fields)
        if not start_epoch:
            writer.writeheader()
        for epoch in range(start_epoch + 1, epoch_count + 1):
            epoch_start = time.perf_counter()
            train_result = _run_epoch(
                model,
                train_loader,
                device,
                optimizer,
                float(avenue_cfg.get("gradient_clip_norm", 1.0)),
                f"Avenue train {epoch}/{epoch_count}",
            )
            validation_result = _run_epoch(
                model,
                validation_loader,
                device,
                None,
                0.0,
                f"Avenue validation {epoch}/{epoch_count}",
            )
            scheduler.step(validation_result["loss"])
            epoch_seconds = time.perf_counter() - epoch_start
            peak_memory = (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda"
                else 0
            )
            row = {
                "epoch": epoch,
                "training_loss": train_result["loss"],
                "validation_loss": validation_result["loss"],
                "validation_scene_loss": validation_result["scene"],
                "validation_motion_loss": validation_result["motion"],
                "validation_object_loss": validation_result["object"],
                "learning_rate": optimizer.param_groups[0]["lr"],
                "epoch_seconds": epoch_seconds,
                "peak_gpu_memory_bytes": peak_memory,
            }
            writer.writerow(row)
            stream.flush()
            state = {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "epoch": epoch,
                "best_validation_loss": min(best_validation, validation_result["loss"]),
                "training_videos": [str(path) for path in train_paths],
                "validation_videos": [str(path) for path in validation_paths],
                "test_videos": [str(path) for path in test_videos],
                "seed": seed,
                "training_device": str(device),
                "objective": "normal-only next-frame scene/motion/object feature forecasting",
                "config": config,
                "dataset_audit": {
                    "training_video_count": len(train_videos),
                    "testing_video_count": len(test_videos),
                    "note": "training reads no testing annotations",
                },
                "history_csv": str(history_path),
            }
            _atomic_torch_save(state, last_path)
            if validation_result["loss"] < best_validation:
                best_validation = validation_result["loss"]
                state["best_validation_loss"] = best_validation
                _atomic_torch_save(state, best_path)
            LOGGER.info(
                "epoch=%d train=%.6f val=%.6f time=%.1fs gpu_peak=%d",
                epoch,
                train_result["loss"],
                validation_result["loss"],
                epoch_seconds,
                peak_memory,
            )
    LOGGER.info(
        "Avenue training finished in %.1fs; best checkpoint: %s",
        time.perf_counter() - start_time,
        best_path,
    )
    return best_path
