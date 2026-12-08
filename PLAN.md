# Rescys — SASRec Next-Item Recommender

Project plan and specification. This file is the source of truth for scope and design decisions until the code exists; once it does, user-facing docs move to `README.md`.

## 1. Goal

Build an end-to-end sequential recommender:

1. **Model:** a SASRec (Self-Attentive Sequential Recommendation, Kang & McAuley 2018) transformer in PyTorch that predicts a user's next movie from their interaction history.
2. **Evaluation:** benchmark it against popularity baselines on MovieLens-1M using leave-one-out **Recall@10** and **NDCG@10**.
3. **Experiment tracking:** log every run (params, metrics, artifacts) to **MLflow**.
4. **Serving:** expose the trained model through a **FastAPI** service, packaged with **Docker**, with **Prometheus** latency metrics visualized in a **Grafana** dashboard.
5. **Quality:** **pytest** test suite run in **GitHub Actions** CI.

Target bullet points this project must support:

> - Implementing a SASRec transformer for next-item prediction on MovieLens-1M in PyTorch, benchmarked against popularity baselines with leave-one-out Recall@10 and NDCG@10 and tracked in MLflow.
> - Served the model via a Dockerized FastAPI service with Prometheus latency metrics, tested with pytest in GitHub Actions CI.

Extra on top of the bullets: a **Grafana** dashboard over the Prometheus metrics.

## 2. Tech stack

| Area | Choice |
|---|---|
| Language | Python 3.11 |
| Packaging | `pyproject.toml` + `uv` (pip works too) |
| Modeling | PyTorch, NumPy, pandas |
| Tracking | MLflow (local SQLite store `mlruns/mlflow.db`, artifacts in `mlruns/artifacts/`) |
| Config | YAML configs + `pydantic` models |
| Serving | FastAPI, Uvicorn, `prometheus_client` |
| Container | Docker (CPU-only torch), docker-compose (API + Prometheus + Grafana) |
| Monitoring | Prometheus (scraping), Grafana (dashboards, provisioned as code) |
| Testing | pytest, `httpx` / FastAPI `TestClient` |
| Lint / format | ruff |
| CI | GitHub Actions |

## 3. Data: MovieLens-1M

- Source: `https://files.grouplens.org/datasets/movielens/ml-1m.zip`. Downloaded by a script; never committed.
- `ratings.dat` format: `UserID::MovieID::Rating::Timestamp`. About 1M ratings from 6,040 users on about 3,700 movies. Every user has at least 20 ratings.

### Preprocessing

1. Treat every rating as an **implicit interaction** and ignore the rating value.
2. Sort each user's interactions by timestamp. Break ties by the original row order, so the result is deterministic.
3. Drop users and items with fewer than 5 interactions (a standard step; it barely affects ML-1M).
4. Re-index items to `1..N`. Index `0` is reserved for **padding**.
5. Save the processed sequences and the `item_id ↔ index` mapping to `data/processed/`. The mapping is needed for serving.

### Split: leave-one-out

For each user sequence `s = [i_1, …, i_T]`:

- **train:** `i_1 … i_{T-2}`
- **valid:** predict `i_{T-1}` given `i_1 … i_{T-2}`
- **test:** predict `i_T` given `i_1 … i_{T-1}`

Validation is used for early stopping and model selection. Test is touched only for final numbers.

## 4. Evaluation protocol

- **Metrics:** Recall@10 and NDCG@10. Leave-one-out has one target item per user, so:
  - `Recall@10 = 1` if the target is in the top 10, else `0` (equal to HitRate@10)
  - `NDCG@10 = 1 / log2(rank + 1)` if `rank ≤ 10`, else `0` (rank counted from 1)
  - Both are averaged over all users.
- **Ranking:** **full ranking over all items** is the primary protocol. Sampled metrics (100 negatives, as in the original paper) are known to be misleading (Krichene & Rendle, 2020). They may be reported as a secondary number, clearly labeled, for comparison with the paper.
- **Masking:** items already in the user's input history are excluded from the ranking. This is a configurable flag and must be identical for all models.
- One shared `evaluate(model, split)` function is used for **every** model, so the comparison is fair.

## 5. Models

### 5.1 Baselines

| Baseline | Description |
|---|---|
| `MostPop` | Global item popularity computed on the training data. Same ranking for every user. |
| `RecentPop` | Popularity over the last *X* days or last *K* interactions of training data. Stronger and time-aware. |
| `Random` | Sanity floor. |

All baselines implement the same interface as SASRec (`score(histories) -> [B, N]`).

### 5.2 SASRec

The architecture follows the paper:

- Item embedding `[N+1, d]` (padding_idx=0) plus a **learned positional embedding** `[L, d]`
- Stack of `b` transformer blocks: causal multi-head self-attention, point-wise FFN, residual connections, LayerNorm, dropout
- **Causal mask**, so position *t* attends only to positions `≤ t`. Padding positions are masked.
- Prediction: dot product of the last hidden state with the (shared) item embeddings

**Training objective:**

- Default: **BCE with 1 sampled negative per position**, as in the paper.
- Option: **full softmax cross-entropy** over all items. It is usually stronger on ML-1M and is enabled through config.

**Default hyperparameters** (paper settings for ML-1M):

| Param | Value |
|---|---|
| max sequence length `L` | 200 |
| hidden dim `d` | 50 |
| blocks `b` | 2 |
| heads | 1 |
| dropout | 0.2 |
| optimizer | Adam, lr 1e-3, betas (0.9, 0.98) |
| batch size | 128 |
| epochs | up to 200, early stopping on valid NDCG@10 (patience 10–20 evals) |

Seeds are fixed (`torch`, `numpy`, `random`) for reproducibility.

## 6. Experiment tracking: MLflow

Each training or evaluation run logs:

- **params:** full config (model hyperparams, loss type, masking flag, seed, data version)
- **metrics:** train loss per epoch; valid Recall@10 and NDCG@10 per eval step; final test Recall@10 and NDCG@10
- **artifacts:** best checkpoint (`model.pt`), item mapping, resolved config YAML, and a results table
- **tags:** model name (`sasrec`, `mostpop`, …) and git commit hash

Baselines are logged as runs in the same experiment, so the MLflow UI shows a direct comparison. To view runs: `make mlflow-ui` (`mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`). The SQLite store is used because recent MLflow versions deprecate the plain file store.

## 7. Serving: FastAPI

On startup the service loads a **model bundle** directory set by the `MODEL_DIR` environment variable (default `artifacts/sasrec`). `make train` exports the bundle, and it is also logged to MLflow under `bundle/`. It contains `model.pt` (weights and hparams), `item_map.json`, `popularity.json` (fallback ranking), `movies.json` (titles), `config.yaml` and `metrics.json`.

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness and readiness (model loaded?) |
| `POST` | `/recommend` | Body: `{"history": [movie_id, ...], "k": 10, "exclude_seen": true}` → top-k movie IDs, with titles and scores |
| `GET` | `/metrics` | Prometheus exposition |

- Input is validated with pydantic. Unknown movie IDs are dropped and a warning is returned. An empty history falls back to `MostPop`.
- Inference runs under `torch.inference_mode()` on CPU, and the history is truncated to the last `L` items.

### Prometheus metrics

- `http_request_duration_seconds` (Histogram, labels: `endpoint`, `method`, `status`), recorded by middleware
- `model_inference_duration_seconds` (Histogram): the forward pass only
- `recommend_requests_total` (Counter), plus a fallback counter

### Docker

- Multi-stage `Dockerfile` with a slim Python base and **CPU-only torch wheels**, running as a non-root user.
- `docker-compose.yml` runs the `api`, `prometheus` and `grafana` services. The Prometheus service scrapes `api:8000/metrics`.
- The model bundle is **mounted as a read-only volume** (`${MODEL_BUNDLE:-./artifacts/sasrec}:/models`). The image therefore holds only code and dependencies, and a new model needs no rebuild.

### Grafana

- Runs as a service in `docker-compose.yml` (`grafana/grafana`, port `3000`).
- **Provisioned as code**, so nothing is set up by hand in the UI:
  - `monitoring/grafana/provisioning/datasources/prometheus.yml` sets Prometheus (`http://prometheus:9090`) as the default datasource
  - `monitoring/grafana/provisioning/dashboards/dashboards.yml` sets up the dashboard provider
  - `monitoring/grafana/dashboards/rescys.json` holds the dashboard
- Dashboard panels:
  - Request latency p50 / p95 / p99 (`histogram_quantile` over `http_request_duration_seconds_bucket`)
  - Model inference latency p50 / p95 / p99
  - Requests per second by endpoint
  - Error rate (4xx / 5xx share)
  - Empty-history fallback rate
- Anonymous viewer access is enabled for local use. The admin password comes from an env var, never hardcoded.
- A screenshot of the dashboard under load goes in the README. A small load script (`scripts/load_test.py`) generates traffic for it.

## 8. Testing: pytest

| Area | Tests |
|---|---|
| Data | ID re-indexing round-trip; chronological order; leave-one-out split (last item → test, second last → valid, no overlap) |
| Metrics | Recall@10 and NDCG@10 on hand-computed examples (rank 1 → NDCG 1.0; rank 11 → 0) |
| Model | output shapes; **causal mask leakage test** (changing a future item must not change earlier outputs); padding is ignored; a tiny model overfits a toy dataset |
| Baselines | MostPop ranks the most frequent item first |
| API | `/health`, `/recommend` happy path, validation errors (422), unknown IDs, empty history fallback, `/metrics` contains the histograms. Uses a **tiny randomly initialized model fixture**, with no dataset download. |

Tests must run in under about 1 minute on CPU and must not need network access or the full dataset.

## 9. CI: GitHub Actions

Workflow `.github/workflows/ci.yml`, triggered on push and PR:

1. Set up Python 3.11 with a dependency cache.
2. `ruff check` and `ruff format --check`.
3. `pytest -q` with a coverage report.
4. `docker build` to verify the image builds. Optionally smoke-test `/health` in the container.

## 10. Repository structure

```
Rescys/
├── PLAN.md
├── README.md
├── pyproject.toml
├── Makefile
├── Dockerfile
├── docker-compose.yml
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/
│       ├── provisioning/
│       │   ├── datasources/prometheus.yml
│       │   └── dashboards/dashboards.yml
│       └── dashboards/rescys.json
├── configs/
│   ├── sasrec.yaml
│   └── baselines.yaml
├── data/                     # gitignored
│   ├── raw/
│   └── processed/
├── src/rescys/
│   ├── __init__.py
│   ├── config.py
│   ├── data/
│   │   ├── download.py
│   │   ├── preprocess.py
│   │   └── dataset.py        # torch Dataset + negative sampling
│   ├── models/
│   │   ├── sasrec.py
│   │   └── baselines.py
│   ├── evaluation/
│   │   └── metrics.py        # recall_at_k, ndcg_at_k, evaluate()
│   ├── training/
│   │   └── train.py          # training loop + MLflow logging
│   └── serving/
│       ├── app.py            # FastAPI app
│       ├── schemas.py
│       ├── predictor.py      # model loading + inference
│       └── metrics.py        # Prometheus instruments
├── scripts/
│   ├── train.py
│   ├── evaluate_baselines.py
│   └── load_test.py          # traffic generator for the Grafana dashboard
├── tests/
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_metrics.py
│   ├── test_sasrec.py
│   ├── test_baselines.py
│   └── test_api.py
└── .github/workflows/ci.yml
```

## 11. Commands (Makefile)

```bash
make install      # uv sync / pip install -e ".[dev]"
make data         # download + preprocess ML-1M
make baselines    # evaluate MostPop / RecentPop / Random -> MLflow
make train        # train SASRec with configs/sasrec.yaml -> MLflow
make test         # pytest
make mlflow-ui    # browse runs at localhost:5000
make lint         # ruff
make serve        # uvicorn rescys.serving.app:app --reload
make docker       # docker compose up --build (api + prometheus + grafana)
make load         # send test traffic to the API (fills Grafana panels)
```

## 12. Milestones

1. **Scaffold:** pyproject, ruff, pytest, Makefile, CI skeleton (lint + empty tests).
2. **Data:** download, preprocessing, leave-one-out split, data tests.
3. **Evaluation and baselines:** metrics, shared `evaluate()`, MostPop, RecentPop and Random logged to MLflow.
4. **SASRec:** model, dataset with negative sampling, training loop, early stopping, MLflow logging, model tests.
5. **Experiments:** BCE vs CE, a small hyperparameter sweep, and a final results table.
6. **Serving:** FastAPI app, Prometheus metrics, API tests.
7. **Docker and monitoring:** Dockerfile, compose with Prometheus and Grafana (provisioned datasource and dashboard), load script, docker build in CI.
8. **Docs:** README with results, architecture diagram and how-to-run.

## 13. Definition of done

- [ ] `make data && make baselines && make train` reproduces the results from a clean clone.
- [ ] SASRec clearly beats MostPop on test Recall@10 and NDCG@10 (full ranking).
- [ ] All runs are visible and comparable in the MLflow UI.
- [ ] `docker compose up` serves `/recommend`, and Prometheus scrapes latency histograms.
- [ ] Grafana at `localhost:3000` shows the Rescys dashboard with live latency panels and needs no manual setup.
- [ ] CI is green: lint, tests and docker build.
- [ ] The README has a results table filled with the real numbers.

## 14. Results (fill in)

| Model | Recall@10 | NDCG@10 | Notes |
|---|---|---|---|
| Random | 0.0043 | 0.0019 | |
| MostPop | 0.0369 | 0.0180 | |
| RecentPop | 0.0467 | 0.0224 | window = last 10% of train interactions |
| SASRec (BCE) | 0.2373 | 0.1278 | best epoch 100 |
| SASRec (CE) | **0.3030** | **0.1716** | best epoch 110; headline and served model |

*Full ranking over all items, leave-one-out, test split, seen items excluded.*

## 15. Open decisions

- Should the final headline number use BCE (faithful to the paper) or CE (usually better)?
  - **Decided:** both are reported. CE is the headline and the served model because it is better on valid. `make train` defaults to CE, and `make train-bce` runs the paper setup.
- Should the serving model come from the MLflow Model Registry or a plain checkpoint path?
  - **Decided:** a bundle directory (`MODEL_DIR`). The bundle is also logged to MLflow under `bundle/`. The registry is a stretch goal.
- Should seen items be excluded during evaluation?
  - Current plan: yes, applied the same way for every model.
