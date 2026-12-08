"""Non-personalized baselines."""

from __future__ import annotations

import numpy as np
import torch

from rescys.models.base import Recommender


def _counts(items: list[int] | np.ndarray, num_items: int) -> torch.Tensor:
    c = np.bincount(np.asarray(items, dtype=np.int64), minlength=num_items + 1).astype(np.float32)
    c[0] = 0.0
    return torch.from_numpy(c)


class PopularityRecommender(Recommender):
    """Scores every item by a fixed popularity vector (same for all users)."""

    def __init__(self, num_items: int) -> None:
        super().__init__(num_items)
        self.popularity: torch.Tensor | None = None

    def score(self, histories: list[list[int]]) -> torch.Tensor:
        if self.popularity is None:
            raise RuntimeError(f"{self.name} must be fit before scoring")
        return self.popularity.unsqueeze(0).expand(len(histories), -1).clone()


class MostPop(PopularityRecommender):
    """Global interaction count over the training data."""

    name = "mostpop"

    def fit(self, train, timestamps=None):
        all_items = [i for seq in train.values() for i in seq]
        self.popularity = _counts(all_items, self.num_items)
        return self


class RecentPop(PopularityRecommender):
    """Interaction count over the most recent ``window`` fraction of training interactions."""

    name = "recentpop"

    def __init__(self, num_items: int, window: float = 0.1) -> None:
        super().__init__(num_items)
        if not 0 < window <= 1:
            raise ValueError("window must be in (0, 1]")
        self.window = window

    def fit(self, train, timestamps=None):
        if timestamps is None:
            raise ValueError("RecentPop needs timestamps")
        items, times = [], []
        for user, seq in train.items():
            items.extend(seq)
            times.extend(timestamps[user][: len(seq)])
        items_arr, times_arr = np.asarray(items), np.asarray(times)
        n_recent = max(1, int(round(len(items_arr) * self.window)))
        recent = np.argsort(times_arr, kind="stable")[-n_recent:]
        self.popularity = _counts(items_arr[recent], self.num_items)
        return self


class RandomRecommender(Recommender):
    """Uniform random scores; a sanity floor."""

    name = "random"

    def __init__(self, num_items: int, seed: int = 0) -> None:
        super().__init__(num_items)
        self.generator = torch.Generator().manual_seed(seed)

    def score(self, histories: list[list[int]]) -> torch.Tensor:
        return torch.rand(len(histories), self.num_items + 1, generator=self.generator)
