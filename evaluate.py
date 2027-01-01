"""Evaluate frame-localisation metrics and seven branch ablations."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from config import load_config
from evaluation.ablation import run_ablation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default="checkpoints/caval_best.pt")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = Path(config["_project_root"]) / checkpoint
    result = run_ablation(config, checkpoint)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
