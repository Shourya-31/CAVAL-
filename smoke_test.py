"""Create a tiny synthetic clip and exercise the complete untrained inference path."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from config import load_config
from inference.predictor import predict_video


def create_synthetic_video(
    path: str | Path, frames: int = 24, fps: float = 12.0, size: int = 128
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size)
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not create synthetic smoke video: {destination}")
    try:
        for index in range(frames):
            image = np.zeros((size, size, 3), dtype=np.uint8)
            cv2.rectangle(
                image,
                (4 + index * 3 % (size - 28), size // 3),
                (24 + index * 3 % (size - 28), size // 3 + 20),
                (40, 230, 245),
                -1,
            )
            if 14 <= index <= 18:
                cv2.circle(image, (size - 20, size - 20), 8, (0, 0, 255), -1)
            writer.write(image)
    finally:
        writer.release()
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    sample = Path(config["data"]["processed_dir"]) / "synthetic_smoke_video.mp4"
    create_synthetic_video(sample)
    report = predict_video(
        sample,
        config,
        checkpoint_path=None,
        threshold=float(config["inference"]["anomaly_threshold"]),
    )
    report["data_note"] = (
        "Synthetic video for execution testing only. No annotations were created, "
        "no training was performed, and its scores are not research results."
    )
    with Path(report["outputs"]["context_evidence_json"]).open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({"smoke_test": "completed", "outputs": report["outputs"]}, indent=2))


if __name__ == "__main__":
    main()
