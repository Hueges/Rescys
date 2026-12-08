"""Download ML-1M and write processed sequences to data/processed/."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from rescys.data.download import download_ml1m
from rescys.data.preprocess import load_movie_titles, preprocess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--min-user", type=int, default=5)
    parser.add_argument("--min-item", type=int, default=5)
    args = parser.parse_args()

    ml_dir = download_ml1m(args.raw_dir)
    data = preprocess(ml_dir / "ratings.dat", min_user=args.min_user, min_item=args.min_item)
    out = Path(args.out_dir)
    data.save(out)

    titles = load_movie_titles(ml_dir / "movies.dat")
    (out / "movies.json").write_text(json.dumps({str(k): v for k, v in titles.items()}))
    shutil.copy(ml_dir / "README", out / "ML1M_README.txt")

    lengths = [len(s) for s in data.sequences.values()]
    print(
        f"users={data.num_users} items={data.num_items} interactions={sum(lengths)} "
        f"min_len={min(lengths)} median_len={sorted(lengths)[len(lengths) // 2]} "
        f"max_len={max(lengths)} -> {out}"
    )


if __name__ == "__main__":
    main()
