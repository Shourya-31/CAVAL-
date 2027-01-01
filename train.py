"""Train CAVAL using only explicitly frame-annotated videos."""

from __future__ import annotations

import argparse
import logging

from config import load_config
from evaluation.visualization import plot_training_history
from training.trainer import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--resume", default=None, help="checkpoint path to resume")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    try:
        checkpoint = train(config, args.resume)
    except (FileNotFoundError, ValueError) as exc:
        logging.getLogger(__name__).error("training could not start: %s", exc)
        raise SystemExit(2) from exc
    history = config["outputs"]["logs_dir"] + "/training_history.csv"
    graph = config["outputs"]["graphs_dir"] + "/training_loss.png"
    plot_training_history(history, graph)
    logging.getLogger(__name__).info("Best checkpoint: %s", checkpoint)


if __name__ == "__main__":
    main()
