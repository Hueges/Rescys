"""Train SASRec, log the run to MLflow, and export the serving bundle."""

from __future__ import annotations

import argparse

from rescys.config import SASRecConfig
from rescys.data.preprocess import SequenceData
from rescys.tracking import flatten, setup_mlflow
from rescys.training.train import export_bundle, resolve_device, train_sasrec
from rescys.utils import git_commit, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sasrec.yaml")
    parser.add_argument("--loss", choices=["bce", "ce"], help="override train.loss")
    parser.add_argument("--epochs", type=int, help="override train.epochs")
    parser.add_argument("--device", help="override train.device")
    parser.add_argument("--run-name", help="override run_name")
    parser.add_argument("--output-dir", help="override output_dir")
    args = parser.parse_args()

    cfg = SASRecConfig.from_yaml(args.config)
    if args.loss:
        cfg.train.loss = args.loss
    if args.epochs:
        cfg.train.epochs = args.epochs
    if args.device:
        cfg.train.device = args.device
    if args.run_name:
        cfg.run_name = args.run_name
    if args.output_dir:
        cfg.output_dir = args.output_dir

    set_seed(cfg.seed)
    data = SequenceData.load(cfg.data.processed_dir)
    mlflow = setup_mlflow(cfg.mlflow)
    with mlflow.start_run(run_name=cfg.run_name):
        mlflow.set_tags({"model": "sasrec", "loss": cfg.train.loss, "git_commit": git_commit()})
        params = flatten(cfg.model_dump(mode="json", exclude={"mlflow"}))
        params["num_items"] = data.num_items
        params["device_resolved"] = str(resolve_device(cfg.train.device))
        mlflow.log_params(params)

        result = train_sasrec(cfg, data, mlflow=mlflow)
        mlflow.log_metric("best_epoch", result.best_epoch)
        mlflow.log_metrics({f"best_valid_{k}": v for k, v in result.valid.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in result.test.items()})
        out = export_bundle(result, cfg, data)
        mlflow.log_artifacts(str(out), artifact_path="bundle")

    k = cfg.eval.k
    print(
        f"best epoch {result.best_epoch} | test Recall@{k} {result.test[f'recall_{k}']:.4f} "
        f"NDCG@{k} {result.test[f'ndcg_{k}']:.4f} | bundle -> {out}"
    )


if __name__ == "__main__":
    main()
