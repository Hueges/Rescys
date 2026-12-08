"""Typed configs, loaded from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from rescys.utils import load_yaml


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(_Strict):
    processed_dir: str = "data/processed"


class EvalConfig(_Strict):
    k: int = Field(10, gt=0)
    exclude_seen: bool = True
    batch_size: int = Field(512, gt=0)


class MLflowConfig(_Strict):
    tracking_uri: str = "sqlite:///mlruns/mlflow.db"
    artifact_location: str = "mlruns/artifacts"
    experiment: str = "rescys-ml1m"


class BaselinesConfig(_Strict):
    seed: int = 42
    models: list[Literal["random", "mostpop", "recentpop"]] = ["random", "mostpop", "recentpop"]
    recentpop_window: float = Field(0.1, gt=0, le=1)
    data: DataConfig = DataConfig()
    eval: EvalConfig = EvalConfig()
    mlflow: MLflowConfig = MLflowConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> BaselinesConfig:
        return cls.model_validate(load_yaml(path))
