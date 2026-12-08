"""Turn raw MovieLens ratings into per-user chronological item sequences.

Conventions:
- every rating is an implicit interaction (the rating value is ignored)
- item indices are ``1..N``; index ``0`` is reserved for padding
- ties in timestamp are broken by the original row order (deterministic)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PAD = 0


@dataclass
class SequenceData:
    """Per-user chronological sequences in item-index space."""

    sequences: dict[int, list[int]]  # user_id -> [item_idx, ...] oldest first
    timestamps: dict[int, list[int]]  # user_id -> [unix_ts, ...] aligned with sequences
    item_map: dict[int, int]  # original movie_id -> item_idx (1..N)

    @property
    def num_items(self) -> int:
        return len(self.item_map)

    @property
    def num_users(self) -> int:
        return len(self.sequences)

    def index_to_item(self) -> dict[int, int]:
        return {idx: item for item, idx in self.item_map.items()}

    def save(self, out_dir: str | Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "sequences": {str(u): s for u, s in self.sequences.items()},
            "timestamps": {str(u): t for u, t in self.timestamps.items()},
        }
        (out_dir / "sequences.json").write_text(json.dumps(payload))
        save_item_map(self.item_map, out_dir / "item_map.json")

    @classmethod
    def load(cls, out_dir: str | Path) -> SequenceData:
        out_dir = Path(out_dir)
        payload = json.loads((out_dir / "sequences.json").read_text())
        return cls(
            sequences={int(u): s for u, s in payload["sequences"].items()},
            timestamps={int(u): t for u, t in payload["timestamps"].items()},
            item_map=load_item_map(out_dir / "item_map.json"),
        )


def save_item_map(item_map: dict[int, int], path: str | Path) -> None:
    Path(path).write_text(json.dumps({str(k): v for k, v in item_map.items()}))


def load_item_map(path: str | Path) -> dict[int, int]:
    return {int(k): v for k, v in json.loads(Path(path).read_text()).items()}


def load_ratings(path: str | Path) -> pd.DataFrame:
    """Read ``ratings.dat`` (``UserID::MovieID::Rating::Timestamp``)."""
    df = pd.read_csv(
        path,
        sep="::",
        engine="python",
        names=["user_id", "item_id", "rating", "timestamp"],
        dtype={"user_id": int, "item_id": int, "rating": int, "timestamp": int},
    )
    return df[["user_id", "item_id", "timestamp"]]


def load_movie_titles(path: str | Path) -> dict[int, str]:
    """Read ``movies.dat`` (``MovieID::Title::Genres``) into ``{movie_id: title}``."""
    df = pd.read_csv(
        path, sep="::", engine="python", names=["item_id", "title", "genres"], encoding="latin-1"
    )
    return dict(zip(df["item_id"].astype(int), df["title"], strict=True))


def filter_min_interactions(df: pd.DataFrame, min_user: int = 5, min_item: int = 5) -> pd.DataFrame:
    """Iteratively drop users/items below the thresholds until both hold (k-core)."""
    while True:
        item_counts = df["item_id"].map(df["item_id"].value_counts())
        user_counts = df["user_id"].map(df["user_id"].value_counts())
        keep = (item_counts >= min_item) & (user_counts >= min_user)
        if keep.all():
            return df
        df = df[keep]


def build_sequences(df: pd.DataFrame) -> SequenceData:
    """Re-index items to ``1..N`` and group interactions into chronological user sequences."""
    df = df.reset_index(drop=True)
    df = df.assign(_row=range(len(df)))
    # Stable sort: timestamp first, original row order breaks ties.
    df = df.sort_values(["user_id", "timestamp", "_row"], kind="mergesort")

    unique_items = sorted(df["item_id"].unique())
    item_map = {int(item): idx for idx, item in enumerate(unique_items, start=1)}
    df = df.assign(item_idx=df["item_id"].map(item_map))

    sequences: dict[int, list[int]] = {}
    timestamps: dict[int, list[int]] = {}
    for user_id, group in df.groupby("user_id", sort=True):
        sequences[int(user_id)] = group["item_idx"].astype(int).tolist()
        timestamps[int(user_id)] = group["timestamp"].astype(int).tolist()
    return SequenceData(sequences=sequences, timestamps=timestamps, item_map=item_map)


def preprocess(ratings_path: str | Path, min_user: int = 5, min_item: int = 5) -> SequenceData:
    df = load_ratings(ratings_path)
    df = filter_min_interactions(df, min_user=min_user, min_item=min_item)
    return build_sequences(df)
