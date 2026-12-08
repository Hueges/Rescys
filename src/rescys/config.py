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


class SASRecModelConfig(_Strict):
    max_len: int = Field(200, gt=0)
    hidden: int = Field(50, gt=0)
    blocks: int = Field(2, gt=0)
    heads: int = Field(1, gt=0)
    dropout: float = Field(0.2, ge=0, lt=1)


class TrainConfig(_Strict):
    loss: Literal["bce", "ce"] = "bce"
    lr: float = Field(1e-3, gt=0)
    betas: tuple[float, float] = (0.9, 0.98)
    weight_decay: float = Field(0.0, ge=0)
    batch_size: int = Field(128, gt=0)
    epochs: int = Field(200, gt=0)
    eval_every: int = Field(5, gt=0)
    patience: int = Field(4, gt=0)  # number of evaluations without valid NDCG improvement
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"


class SASRecConfig(_Strict):
    seed: int = 42
    run_name: str = "sasrec"
    output_dir: str = "artifacts/sasrec"
    data: DataConfig = DataConfig()
    model: SASRecModelConfig = SASRecModelConfig()
    train: TrainConfig = TrainConfig()
    eval: EvalConfig = EvalConfig()
    mlflow: MLflowConfig = MLflowConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> SASRecConfig:
        return cls.model_validate(load_yaml(path))
