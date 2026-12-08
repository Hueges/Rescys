"""Leave-one-out ranking metrics with full ranking over all items.

Ranks are 1-based. Ties are broken pessimistically: items scoring equal to the
target count as ranked above it, so a constant scorer cannot get lucky. NaN scores
are treated as ``-inf``.
"""

from __future__ import annotations

import torch

from rescys.data.split import EvalSet
from rescys.models.base import Recommender


def target_ranks(
    scores: torch.Tensor,
    targets: torch.Tensor,
    exclude: list[list[int]] | None = None,
) -> torch.Tensor:
    """1-based rank of each target among all items (column 0 = padding is never ranked).

    ``exclude`` lists, per row, items to drop from the ranking (e.g. the user's history).
    The target itself is never excluded.
    """
    # NaN never compares equal/greater, which would make a NaN target look like rank 0.
    # Treat NaN as the worst possible score so a diverged model gets the worst rank.
    scores = torch.nan_to_num(scores.detach().to(torch.float32), nan=float("-inf"))
    batch = torch.arange(scores.size(0))
    target_scores = scores[batch, targets].clone()

    scores[:, 0] = float("-inf")
    if exclude is not None:
        rows = [r for r, items in enumerate(exclude) for _ in items]
        cols = [i for items in exclude for i in items]
        if rows:
            scores[torch.tensor(rows), torch.tensor(cols)] = float("-inf")
    scores[batch, targets] = target_scores

    t = target_scores.unsqueeze(1)
    higher = (scores > t).sum(dim=1)
    ties = (scores == t).sum(dim=1) - 1  # minus the target itself
    return 1 + higher + ties


def recall_at_k(ranks: torch.Tensor, k: int) -> float:
    return (ranks <= k).float().mean().item()


def ndcg_at_k(ranks: torch.Tensor, k: int) -> float:
    gains = torch.where(ranks <= k, 1.0 / torch.log2(ranks.float() + 1.0), torch.zeros(()))
    return gains.mean().item()


@torch.inference_mode()
def evaluate(
    model: Recommender,
    eval_set: EvalSet,
    k: int = 10,
    exclude_seen: bool = True,
    batch_size: int = 512,
) -> dict[str, float]:
    """Shared evaluation for every model: full ranking, Recall@k and NDCG@k."""
    all_ranks = []
    for start in range(0, len(eval_set), batch_size):
        hist = eval_set.histories[start : start + batch_size]
        tgt = torch.tensor(eval_set.targets[start : start + batch_size])
        scores = model.score(hist)
        if scores.shape != (len(hist), model.num_items + 1):
            raise ValueError(f"bad score shape {tuple(scores.shape)} from {model.name}")
        all_ranks.append(target_ranks(scores.cpu(), tgt, hist if exclude_seen else None))
    ranks = torch.cat(all_ranks)
    return {
        f"recall_{k}": recall_at_k(ranks, k),
        f"ndcg_{k}": ndcg_at_k(ranks, k),
        "mean_rank": ranks.float().mean().item(),
        "n_users": float(len(ranks)),
    }
