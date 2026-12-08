"""SASRec training loop with early stopping on validation NDCG@k and MLflow logging."""

from __future__ import annotations

import copy
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from rescys.config import SASRecConfig
from rescys.data.dataset import SASRecTrainDataset
from rescys.data.preprocess import PAD, SequenceData, save_item_map
from rescys.data.split import leave_one_out
from rescys.evaluation.metrics import evaluate
from rescys.models.baselines import MostPop
from rescys.models.sasrec import SASRec, SASRecNet


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_loss(net: SASRecNet, batch: dict[str, torch.Tensor], loss: str) -> torch.Tensor:
    hidden = net(batch["input"])
    target = batch["target"]
    valid = target != PAD
    if loss == "bce":
        pos = net.pair_logits(hidden, target)[valid]
        neg = net.pair_logits(hidden, batch["negative"])[valid]
        return F.binary_cross_entropy_with_logits(
            pos, torch.ones_like(pos)
        ) + F.binary_cross_entropy_with_logits(neg, torch.zeros_like(neg))
    if loss == "ce":
        logits = net.item_logits(hidden[valid])
        logits[:, PAD] = float("-inf")
        return F.cross_entropy(logits, target[valid])
    raise ValueError(f"unknown loss {loss!r}")


@dataclass
class TrainResult:
    model: SASRec
    best_epoch: int
    valid: dict[str, float]
    test: dict[str, float]
    history: list[dict[str, float]] = field(default_factory=list)


def train_sasrec(cfg: SASRecConfig, data: SequenceData, mlflow=None) -> TrainResult:
    """Train on ``s[:-2]``, early-stop on valid, report test for the best checkpoint."""
    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.train.device)
    loo = leave_one_out(data.sequences)
    k = cfg.eval.k
    ndcg_key = f"ndcg_{k}"

    dataset = SASRecTrainDataset(loo.train, data.num_items, cfg.model.max_len, seed=cfg.seed)
    loader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    net = SASRecNet(num_items=data.num_items, **cfg.model.model_dump()).to(device)
    model = SASRec(net, device=device)
    opt = torch.optim.Adam(
        net.parameters(),
        lr=cfg.train.lr,
        betas=cfg.train.betas,
        weight_decay=cfg.train.weight_decay,
    )

    best_score, best_epoch, best_state, bad_evals = -1.0, 0, None, 0
    best_valid: dict[str, float] = {}
    history = []
    for epoch in range(1, cfg.train.epochs + 1):
        net.train()
        t0, total, n = time.perf_counter(), 0.0, 0
        for batch in loader:
            batch = {key: v.to(device) for key, v in batch.items()}
            loss = compute_loss(net, batch, cfg.train.loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
            n += 1
        row = {
            "epoch": epoch,
            "train_loss": total / max(n, 1),
            "epoch_sec": time.perf_counter() - t0,
        }
        if mlflow:
            mlflow.log_metrics({"train_loss": row["train_loss"]}, step=epoch)

        if epoch % cfg.train.eval_every == 0 or epoch == cfg.train.epochs:
            valid = evaluate(model, loo.valid, **cfg.eval.model_dump())
            row.update({f"valid_{key}": v for key, v in valid.items()})
            if mlflow:
                mlflow.log_metrics({f"valid_{key}": v for key, v in valid.items()}, step=epoch)
            print(
                f"epoch {epoch:4d} loss {row['train_loss']:.4f} "
                f"valid R@{k} {valid[f'recall_{k}']:.4f} N@{k} {valid[ndcg_key]:.4f} "
                f"({row['epoch_sec']:.1f}s/epoch)",
                flush=True,
            )
            if valid[ndcg_key] > best_score:
                best_score, best_epoch, best_valid, bad_evals = valid[ndcg_key], epoch, valid, 0
                best_state = copy.deepcopy(net.state_dict())
            else:
                bad_evals += 1
                if bad_evals >= cfg.train.patience:
                    print(f"early stopping at epoch {epoch} (best {best_epoch})", flush=True)
                    history.append(row)
                    break
        history.append(row)

    if best_state is not None:
        net.load_state_dict(best_state)
    test = evaluate(model, loo.test, **cfg.eval.model_dump())
    return TrainResult(model, best_epoch, best_valid, test, history)


def export_bundle(result: TrainResult, cfg: SASRecConfig, data: SequenceData) -> Path:
    """Write everything the API needs into ``cfg.output_dir``."""
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result.model.save(out / "model.pt", extra={"best_epoch": result.best_epoch})
    save_item_map(data.item_map, out / "item_map.json")
    # Popularity ranking on the training split, used by the API for cold-start fallback.
    train = leave_one_out(data.sequences).train
    popularity = MostPop(data.num_items).fit(train).popularity
    ranking = [int(i) for i in torch.argsort(popularity, descending=True, stable=True) if i != PAD]
    (out / "popularity.json").write_text(
        json.dumps({"ranking": ranking, "counts": [float(popularity[i]) for i in ranking]})
    )
    movies = Path(cfg.data.processed_dir) / "movies.json"
    if movies.exists():
        shutil.copy(movies, out / "movies.json")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False))
    (out / "metrics.json").write_text(
        json.dumps({"best_epoch": result.best_epoch, "valid": result.valid, "test": result.test})
    )
    return out
