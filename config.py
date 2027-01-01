"""Configuration loading and project-path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML settings and resolve all configured paths relative to the project."""
    config_path = Path(path) if path else PROJECT_ROOT / "configs" / "default.yaml"
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    config["_project_root"] = str(PROJECT_ROOT)
    config["_config_path"] = str(config_path.resolve())
    for section in ("data", "outputs", "training", "avenue"):
        values = config.get(section, {})
        for key, value in list(values.items()):
            if value and (
                key.endswith("_dir")
                or key.endswith("_path")
                or key.endswith("_checkpoint")
                or key.endswith("_root")
            ):
                resolved = Path(value)
                if not resolved.is_absolute():
                    values[key] = str((PROJECT_ROOT / resolved).resolve())
    for section, key in (
        ("detector", "weights_path"),
        ("motion", "dismo_weights"),
    ):
        value = config.get("features", {}).get(section, {}).get(key)
        if value:
            resolved = Path(value)
            if not resolved.is_absolute():
                config["features"][section][key] = str(
                    (PROJECT_ROOT / resolved).resolve()
                )
    feature_cfg = config.get("features", {})
    if feature_cfg.get("motion", {}).get("backend", "optical_flow") == "optical_flow":
        grid = int(feature_cfg.get("flow_grid_size", 8))
        motion_dim = int(feature_cfg.get("motion_feature_dim", 128))
        if motion_dim != 2 * grid * grid:
            raise ValueError(
                f"motion_feature_dim must equal 2*flow_grid_size^2 ({2 * grid * grid}) "
                "for the optical-flow backend"
            )
    return config


def ensure_output_dirs(config: dict[str, Any]) -> None:
    for value in config.get("outputs", {}).values():
        if isinstance(value, str):
            Path(value).mkdir(parents=True, exist_ok=True)
