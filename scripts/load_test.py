"""Send realistic traffic to the API so the Grafana panels have data.

Histories are sampled from real ML-1M user sequences when ``data/processed`` exists;
a small share of requests is cold-start (empty history) or invalid (to show errors).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx


def load_histories(processed_dir: Path, bundle_dir: Path) -> list[list[int]]:
    seq_file = processed_dir / "sequences.json"
    map_file = processed_dir / "item_map.json"
    if not map_file.exists():
        map_file = bundle_dir / "item_map.json"
    index_to_item = {v: int(k) for k, v in json.loads(map_file.read_text()).items()}
    if seq_file.exists():
        seqs = json.loads(seq_file.read_text())["sequences"].values()
        return [[index_to_item[i] for i in s] for s in seqs]
    items = list(index_to_item.values())
    return [random.sample(items, 30) for _ in range(500)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--duration", type=float, default=60, help="seconds")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--cold-share", type=float, default=0.05)
    parser.add_argument("--invalid-share", type=float, default=0.02)
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--bundle-dir", default="artifacts/sasrec")
    args = parser.parse_args()

    histories = load_histories(Path(args.processed_dir), Path(args.bundle_dir))
    deadline = time.monotonic() + args.duration

    def worker(seed: int) -> tuple[int, int, list[float]]:
        rng = random.Random(seed)
        ok = err = 0
        latencies = []
        with httpx.Client(base_url=args.url, timeout=10) as client:
            while time.monotonic() < deadline:
                roll = rng.random()
                if roll < args.invalid_share:
                    payload = {"history": [1], "k": 0}
                elif roll < args.invalid_share + args.cold_share:
                    payload = {"history": [], "k": 10}
                else:
                    h = rng.choice(histories)
                    cut = rng.randint(1, len(h))
                    payload = {"history": h[max(0, cut - 200) : cut], "k": 10}
                t0 = time.perf_counter()
                r = client.post("/recommend", json=payload)
                latencies.append(time.perf_counter() - t0)
                ok, err = (ok + 1, err) if r.status_code == 200 else (ok, err + 1)
        return ok, err, latencies

    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(worker, range(args.concurrency)))
    ok = sum(r[0] for r in results)
    err = sum(r[1] for r in results)
    lat = sorted(x for r in results for x in r[2])

    def pct(p: float) -> float:
        return lat[min(len(lat) - 1, int(p * len(lat)))] * 1000

    print(
        f"{ok + err} requests in {args.duration:.0f}s ({(ok + err) / args.duration:.1f} req/s), "
        f"{err} non-200 | client latency p50 {pct(0.5):.1f} ms, p95 {pct(0.95):.1f} ms, "
        f"p99 {pct(0.99):.1f} ms"
    )


if __name__ == "__main__":
    main()
