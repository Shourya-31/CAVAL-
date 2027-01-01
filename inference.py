"""Command-line CAVAL video inference."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from config import load_config
from inference.predictor import predict_video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="path to an input video")
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default=None, help="trained CAVAL checkpoint")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    checkpoint = args.checkpoint
    if checkpoint and not Path(checkpoint).is_absolute():
        checkpoint = str(Path(config["_project_root"]) / checkpoint)
    result = predict_video(
        args.video,
        config,
        checkpoint_path=checkpoint,
        threshold=args.threshold,
        output_dir=args.output_dir,
    )
    print(json.dumps(result["outputs"], indent=2))
    print(f"model_status={result['model_status']} frames={result['frame_count']}")


if __name__ == "__main__":
    main()
