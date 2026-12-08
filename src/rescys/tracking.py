"""MLflow helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from rescys.config import MLflowConfig


def setup_mlflow(cfg: MLflowConfig):
    """Point MLflow at the configured store and experiment; returns the mlflow module."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    if cfg.tracking_uri.startswith("sqlite:///"):
        Path(cfg.tracking_uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(cfg.tracking_uri)
    if mlflow.get_experiment_by_name(cfg.experiment) is None:
        artifact_dir = Path(cfg.artifact_location).resolve()
        artifact_dir.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(cfg.experiment, artifact_location=artifact_dir.as_uri())
    mlflow.set_experiment(cfg.experiment)
    return mlflow


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts to dotted keys for ``mlflow.log_params``."""
    out: dict[str, Any] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{name}."))
        else:
            out[name] = value
    return out
