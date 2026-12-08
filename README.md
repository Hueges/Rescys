# Rescys

Next-movie recommendation on **MovieLens-1M** with a **SASRec** transformer (PyTorch). It is benchmarked against popularity baselines with leave-one-out **Recall@10 / NDCG@10** and tracked in **MLflow**. The model is served by a Dockerized **FastAPI** service with **Prometheus** latency metrics and a **Grafana** dashboard, and tested with **pytest** in **GitHub Actions**.

## Results

ML-1M has 6,040 users, 3,416 items and about 1M interactions. The split is leave-one-out. Ranking is over **all items** (no sampled negatives), and items the user has already seen are excluded. Numbers below are on the test split.

<!-- RESULTS -->

Every model is scored by the same `evaluate()` function (`src/rescys/evaluation/metrics.py`). Ties count against the model.

## How it works

```
ratings.dat ──► preprocess (chronological, k-core 5, items → 1..N) ──► leave-one-out split
                                                                          │
              ┌───────────────────────────────────────────────────────────┤
              ▼                                                           ▼
   baselines (Random, MostPop, RecentPop)                    SASRec (2 blocks, d=50, L=200)
              │                                                           │
              └────────────► shared evaluate(): Recall@10, NDCG@10 ◄──────┘
                                        │
                                     MLflow  ──► model bundle ──► FastAPI ──► Prometheus ──► Grafana
```

- **SASRec**: item and positional embeddings, causal self-attention blocks, and scores from a dot product with the shared item embeddings. It is trained either with the paper's BCE loss (one sampled negative per position) or with full softmax cross-entropy.
- **API**: `POST /recommend` takes a list of MovieLens movie IDs and returns the top-k movies with titles. Unknown IDs are reported. An empty or fully unknown history falls back to popularity.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). Docker is needed for the full stack.

```bash
make install     # deps (Python 3.11)
make data        # download + preprocess ML-1M
make baselines   # Random / MostPop / RecentPop -> MLflow
make train       # SASRec -> MLflow + bundle in artifacts/sasrec
make mlflow-ui   # http://localhost:5000
make test        # pytest
```

### Serve

```bash
make serve       # local, http://localhost:8000/docs

cp .env.example .env    # set GRAFANA_ADMIN_PASSWORD
make docker             # api :8000, prometheus :9090, grafana :3000
make load               # send traffic for 60 s to fill the dashboard
```

```bash
curl -s localhost:8000/recommend -H 'content-type: application/json' \
  -d '{"history": [1, 2571, 260, 1196], "k": 5}'
```

### Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Readiness and model info |
| POST | `/recommend` | `{"history": [movie_id, ...], "k": 10, "exclude_seen": true}` |
| GET | `/metrics` | Prometheus metrics: `http_request_duration_seconds`, `model_inference_duration_seconds`, request and fallback counters |

## Project layout

```
src/rescys/   data/ models/ evaluation/ training/ serving/
scripts/      prepare_data.py, evaluate_baselines.py, train.py, load_test.py
configs/      sasrec.yaml, baselines.yaml
monitoring/   prometheus.yml, grafana/ (provisioned datasource + dashboard)
tests/        pytest suite (no network, tiny synthetic data)
```

See [PLAN.md](PLAN.md) for the full design.
