"""Reproducible supervised training with per-video validation and checkpoints."""

from __future__ import annotations

import csv
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.context_localizer import CAVALModel
from training.dataset import (
    VideoAnomalyDataset,
    collate_video_sequences,
    count_training_frame_labels,
    split_video_paths,
)
from training.losses import masked_bce_with_logits

LOGGER = logging.getLogger(__name__)


def select_device(config: dict[str, Any]) -> torch.device:
    requested = str(config.get("device", "auto"))
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch installation")
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _epoch(
    model: CAVALModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    pos_weight: torch.Tensor | None,
    gradient_clip: float,
    label: str,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_frames = 0
    progress = tqdm(loader, desc=label, leave=False)
    for batch in progress:
        values = {
            key: batch[key].to(device)
            for key in (
                "frames",
                "object_crops",
                "boxes",
                "confidence",
                "object_mask",
                "motion_features",
            )
        }
        labels = batch["labels"].to(device)
        mask = batch["time_mask"].to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            output = model(**values)
            loss = masked_bce_with_logits(output["logits"], labels, mask, pos_weight)
            if training:
                loss.backward()
                if gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
        frames = int(mask.sum().item())
        total_loss += float(loss.detach().item()) * frames
        total_frames += frames
        progress.set_postfix(loss=f"{loss.detach().item():.4f}")
    if total_frames == 0:
        raise RuntimeError(f"{label} loader contained no labelled frames")
    return total_loss / total_frames


def train(config: dict[str, Any], resume: str | None = None) -> Path:
    training_cfg = config.get("training", {})
    seed_everything(int(config.get("seed", 17)))
    device = select_device(config)
    train_paths, validation_paths, test_paths = split_video_paths(config)
    train_dataset = VideoAnomalyDataset(config, device, train_paths)
    validation_dataset = VideoAnomalyDataset(config, device, validation_paths)
    loader_options = {
        "batch_size": int(training_cfg.get("batch_size", 1)),
        "num_workers": int(training_cfg.get("num_workers", 0)),
        "collate_fn": collate_video_sequences,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_options)

    model = CAVALModel(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("learning_rate", 3e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=int(training_cfg.get("scheduler_patience", 3)),
    )
    configured_pos_weight = training_cfg.get("pos_weight", "auto")
    pos_weight = None
    if configured_pos_weight not in (None, False, "none"):
        if configured_pos_weight == "auto":
            positive_count, negative_count = count_training_frame_labels(
                config, train_paths
            )
            if positive_count > 0 and negative_count > 0:
                pos_weight = torch.tensor(
                    [negative_count / positive_count], device=device
                )
                LOGGER.info(
                    "Using frame-annotation-only pos_weight=%.5f (%d negative / %d positive sampled frames)",
                    negative_count / positive_count,
                    negative_count,
                    positive_count,
                )
            else:
                LOGGER.warning(
                    "Training split contains %d positive and %d negative sampled frames; "
                    "using unweighted BCE because both classes are required for pos_weight.",
                    positive_count,
                    negative_count,
                )
        else:
            numeric_weight = float(configured_pos_weight)
            if numeric_weight <= 0:
                raise ValueError("training.pos_weight must be positive")
            pos_weight = torch.tensor([numeric_weight], device=device)

    start_epoch = 0
    best_loss = float("inf")
    resume_path = resume or training_cfg.get("resume_checkpoint")
    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = int(checkpoint["epoch"])
        best_loss = float(checkpoint.get("best_validation_loss", best_loss))
        LOGGER.info("Resuming from epoch %d: %s", start_epoch, resume_path)

    checkpoint_dir = Path(training_cfg.get("checkpoint_dir", "checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(config["outputs"]["logs_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    history_path = log_dir / "training_history.csv"
    write_header = not history_path.exists() or start_epoch == 0
    with history_path.open("w" if write_header else "a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["epoch", "training_loss", "validation_loss", "learning_rate"],
        )
        if write_header:
            writer.writeheader()
        for epoch in range(start_epoch, int(training_cfg.get("epochs", 20))):
            train_loss = _epoch(
                model,
                train_loader,
                optimizer,
                device,
                pos_weight,
                float(training_cfg.get("gradient_clip_norm", 1.0)),
                f"train {epoch + 1}",
            )
            validation_loss = _epoch(
                model,
                validation_loader,
                None,
                device,
                pos_weight,
                0.0,
                f"valid {epoch + 1}",
            )
            scheduler.step(validation_loss)
            learning_rate = float(optimizer.param_groups[0]["lr"])
            writer.writerow(
                {
                    "epoch": epoch + 1,
                    "training_loss": train_loss,
                    "validation_loss": validation_loss,
                    "learning_rate": learning_rate,
                }
            )
            stream.flush()
            LOGGER.info(
                "epoch=%d train_loss=%.6f val_loss=%.6f lr=%.7g",
                epoch + 1,
                train_loss,
                validation_loss,
                learning_rate,
            )
            state = {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "epoch": epoch + 1,
                "best_validation_loss": min(best_loss, validation_loss),
                "config": config,
                "training_videos": [str(path) for path in train_paths],
                "validation_videos": [str(path) for path in validation_paths],
                "test_videos": [str(path) for path in test_paths],
            }
            checkpoint_path = checkpoint_dir / f"caval_epoch_{epoch + 1:03d}.pt"
            torch.save(state, checkpoint_path)
            if validation_loss < best_loss:
                best_loss = validation_loss
                torch.save(state, checkpoint_dir / "caval_best.pt")
    return checkpoint_dir / "caval_best.pt"
