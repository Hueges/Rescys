"""Training dataset for SASRec: shifted input/target sequences plus sampled negatives."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from rescys.data.preprocess import PAD


def sample_negatives(
    rng: np.random.Generator, num_items: int, exclude: set[int], size: int
) -> np.ndarray:
    """Uniform items from ``1..num_items`` not in ``exclude`` (and never padding)."""
    if len(exclude) >= num_items:
        raise ValueError("no items left to sample negatives from")
    out = rng.integers(1, num_items + 1, size=size)
    bad = np.fromiter((i in exclude for i in out), dtype=bool, count=size)
    while bad.any():
        out[bad] = rng.integers(1, num_items + 1, size=int(bad.sum()))
        bad = np.fromiter((i in exclude for i in out), dtype=bool, count=size)
    return out


class SASRecTrainDataset(Dataset):
    """One example per user: ``input = s[:-1]``, ``target = s[1:]``, both left-padded.

    Negatives are drawn fresh every time an example is read, avoiding all items the
    user has interacted with in training.
    """

    def __init__(
        self,
        train: dict[int, list[int]],
        num_items: int,
        max_len: int,
        seed: int = 0,
    ) -> None:
        self.users = [u for u, s in sorted(train.items()) if len(s) >= 2]
        self.train = train
        self.item_sets = {u: set(train[u]) for u in self.users}
        self.num_items = num_items
        self.max_len = max_len
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        user = self.users[idx]
        seq = self.train[user]
        inp = seq[:-1][-self.max_len :]
        tgt = seq[1:][-self.max_len :]
        n = len(inp)
        neg = sample_negatives(self.rng, self.num_items, self.item_sets[user], n)

        def left_pad(values) -> torch.Tensor:
            out = torch.full((self.max_len,), PAD, dtype=torch.long)
            out[self.max_len - n :] = torch.as_tensor(values, dtype=torch.long)
            return out

        return {"input": left_pad(inp), "target": left_pad(tgt), "negative": left_pad(neg)}
