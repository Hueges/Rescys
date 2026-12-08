"""Common interface for every recommender, so all are evaluated identically."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class Recommender(ABC):
    name: str = "recommender"

    def __init__(self, num_items: int) -> None:
        self.num_items = num_items

    def fit(
        self,
        train: dict[int, list[int]],
        timestamps: dict[int, list[int]] | None = None,
    ) -> Recommender:
        return self

    @abstractmethod
    def score(self, histories: list[list[int]]) -> torch.Tensor:
        """Return scores of shape ``[B, num_items + 1]``; column 0 (padding) is ignored."""
