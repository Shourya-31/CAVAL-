"""Train CAVAL with normal-only next-frame forecasting on CUHK Avenue."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import torch

from config import load_config
from evaluation.visualization import plot_training_history
from training.avenue import train_avenue


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--resume", default=None, help="Resume from a run's last.pt")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = load_config(args.config)
    checkpoint_path = train_avenue(
        config, args.epochs, args.run_name, args.resume
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    history = Path(checkpoint["history_csv"])
    graph = Path(config["outputs"]["graphs_dir"]) / "avenue_training_loss.png"
    plot_training_history(history, graph)
    with history.open("r", newline="", encoding="utf-8") as stream:
        epochs = list(csv.DictReader(stream))
    report = {
        "status": "trained",
        "dataset": "CUHK Avenue",
        "protocol": "normal-only; held-out testing videos and masks excluded from training",
        "training_objective": checkpoint["objective"],
        "seed": checkpoint["seed"],
        "training_device": checkpoint["training_device"],
        "epochs_completed": len(epochs),
        "best_epoch": checkpoint["epoch"],
        "best_validation_loss": checkpoint["best_validation_loss"],
        "training_seconds": sum(float(row["epoch_seconds"]) for row in epochs),
        "peak_gpu_memory_bytes": max(
            int(row["peak_gpu_memory_bytes"]) for row in epochs
        ),
        "training_videos": checkpoint["training_videos"],
        "validation_videos": checkpoint["validation_videos"],
        "test_videos": checkpoint["test_videos"],
        "config": checkpoint["config"],
        "checkpoint": str(checkpoint_path.resolve()),
        "history_csv": str(history.resolve()),
        "dataset_audit": str(
            Path(config["_project_root"]) / "outputs" / "reports" / "avenue_dataset_audit.md"
        ),
        "training_loss_graph": str(graph.resolve()),
    }
    report_dir = Path(config["_project_root"]) / "outputs" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_json = report_dir / "avenue_training_report.json"
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report_md = report_dir / "avenue_training_report.md"
    report_md.write_text(
        "\n".join(
            [
                "# CUHK Avenue training report",
                "",
                f"- Status: {report['status']}",
                f"- Protocol: {report['protocol']}",
                f"- Objective: {report['training_objective']}",
                f"- Device: {report['training_device']}",
                f"- Seed: {report['seed']}",
                f"- Epochs completed: {report['epochs_completed']}",
                f"- Best epoch: {report['best_epoch']}",
                f"- Best validation loss: {report['best_validation_loss']:.8f}",
                f"- Training duration (sum of epochs): {report['training_seconds']:.1f} seconds",
                f"- Peak allocated GPU memory: {report['peak_gpu_memory_bytes']} bytes",
                f"- Best checkpoint: `{report['checkpoint']}`",
                f"- Training history: `{report['history_csv']}`",
                f"- Dataset audit: `{report['dataset_audit']}`",
                "",
                "Train and validation videos are normal-only clips from `training_videos`; "
                "test clips and annotations are excluded from optimization.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Best Avenue checkpoint: {checkpoint_path}")
    print(f"Training history: {history}")
    print(f"Training graph: {graph}")
    print(f"Training report: {report_md}")


if __name__ == "__main__":
    main()
