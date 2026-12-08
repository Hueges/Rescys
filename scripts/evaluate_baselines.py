"""Evaluate popularity / random baselines on valid and test splits and log them to MLflow."""

from __future__ import annotations

import argparse

from rescys.config import BaselinesConfig
from rescys.data.preprocess import SequenceData
from rescys.data.split import leave_one_out
from rescys.evaluation.metrics import evaluate
from rescys.models.base import Recommender
from rescys.models.baselines import MostPop, RandomRecommender, RecentPop
from rescys.tracking import flatten, setup_mlflow
from rescys.utils import git_commit, set_seed


def build(name: str, num_items: int, cfg: BaselinesConfig) -> Recommender:
    if name == "random":
        return RandomRecommender(num_items, seed=cfg.seed)
    if name == "mostpop":
        return MostPop(num_items)
    if name == "recentpop":
        return RecentPop(num_items, window=cfg.recentpop_window)
    raise ValueError(name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baselines.yaml")
    args = parser.parse_args()
    cfg = BaselinesConfig.from_yaml(args.config)

    set_seed(cfg.seed)
    data = SequenceData.load(cfg.data.processed_dir)
    loo = leave_one_out(data.sequences)
    mlflow = setup_mlflow(cfg.mlflow)
    k = cfg.eval.k

    rows = []
    for name in cfg.models:
        model = build(name, data.num_items, cfg).fit(loo.train, data.timestamps)
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"model": name, "git_commit": git_commit()})
            params = flatten(cfg.model_dump(exclude={"models", "mlflow"}))
            params.update({"model": name, "num_items": data.num_items})
            mlflow.log_params(params)
            result = {}
            for split in ("valid", "test"):
                m = evaluate(model, loo.eval_set(split), **cfg.eval.model_dump())
                mlflow.log_metrics({f"{split}_{key}": v for key, v in m.items()})
                result[split] = m
        rows.append((name, result))

    print(
        f"{'model':<10} {'valid R@' + str(k):>10} {'valid N@' + str(k):>10} "
        f"{'test R@' + str(k):>10} {'test N@' + str(k):>10}"
    )
    for name, r in rows:
        print(
            f"{name:<10} {r['valid'][f'recall_{k}']:>10.4f} {r['valid'][f'ndcg_{k}']:>10.4f} "
            f"{r['test'][f'recall_{k}']:>10.4f} {r['test'][f'ndcg_{k}']:>10.4f}"
        )


if __name__ == "__main__":
    main()
