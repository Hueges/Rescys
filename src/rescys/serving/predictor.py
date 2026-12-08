"""Loads a model bundle and turns movie-ID histories into recommendations."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from rescys.data.preprocess import load_item_map
from rescys.models.sasrec import SASRec
from rescys.serving.metrics import INFERENCE_LATENCY


@dataclass
class Recommendation:
    movie_ids: list[int]
    titles: list[str | None]
    scores: list[float]
    model: str
    fallback: bool
    unknown_ids: list[int]


class Predictor:
    """Bundle layout: ``model.pt``, ``item_map.json``, ``popularity.json``, ``movies.json``."""

    def __init__(
        self,
        model: SASRec,
        item_map: dict[int, int],
        popularity: list[int],
        titles: dict[int, str] | None = None,
    ) -> None:
        self.model = model
        self.item_map = item_map
        self.index_to_item = {idx: item for item, idx in item_map.items()}
        self.popularity = popularity  # item indices, most popular first
        self.titles = titles or {}

    @classmethod
    def from_dir(cls, bundle_dir: str | Path, device: str = "cpu") -> Predictor:
        d = Path(bundle_dir)
        model = SASRec.load(d / "model.pt", device=device)
        item_map = load_item_map(d / "item_map.json")
        popularity = json.loads((d / "popularity.json").read_text())["ranking"]
        titles = {}
        if (d / "movies.json").exists():
            titles = {int(k): v for k, v in json.loads((d / "movies.json").read_text()).items()}
        return cls(model, item_map, popularity, titles)

    @property
    def num_items(self) -> int:
        return self.model.num_items

    def recommend(
        self, history: list[int], k: int = 10, exclude_seen: bool = True
    ) -> Recommendation:
        known = [self.item_map[m] for m in history if m in self.item_map]
        unknown = sorted({m for m in history if m not in self.item_map})
        seen = set(known) if exclude_seen else set()

        if not known:
            picked = [i for i in self.popularity if i not in seen][:k]
            scores = [float(len(self.popularity) - r) for r in range(len(picked))]
            return self._build(picked, scores, "mostpop", True, unknown)

        t0 = time.perf_counter()
        logits = self.model.score([known])[0]
        INFERENCE_LATENCY.observe(time.perf_counter() - t0)
        logits[0] = float("-inf")
        if seen:
            logits[torch.tensor(sorted(seen))] = float("-inf")
        k = min(k, int(torch.isfinite(logits).sum()))
        top = torch.topk(logits, k)
        return self._build(top.indices.tolist(), top.values.tolist(), "sasrec", False, unknown)

    def _build(self, indices, scores, model, fallback, unknown) -> Recommendation:
        movie_ids = [self.index_to_item[i] for i in indices]
        return Recommendation(
            movie_ids=movie_ids,
            titles=[self.titles.get(m) for m in movie_ids],
            scores=[float(s) for s in scores],
            model=model,
            fallback=fallback,
            unknown_ids=unknown,
        )
