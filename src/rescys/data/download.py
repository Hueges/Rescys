"""Download and extract MovieLens-1M."""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def download_ml1m(raw_dir: str | Path = "data/raw", url: str = ML1M_URL) -> Path:
    """Download and unzip ML-1M into ``raw_dir``. Returns the ``ml-1m`` folder. Idempotent."""
    raw_dir = Path(raw_dir)
    target = raw_dir / "ml-1m"
    if (target / "ratings.dat").exists():
        return target
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "ml-1m.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(url, zip_path)  # noqa: S310 - fixed https URL
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(raw_dir)
    return target
