# CLAUDE.md

Rescys: a SASRec transformer for next-item prediction on MovieLens-1M (PyTorch). It is benchmarked against popularity baselines with leave-one-out Recall@10 and NDCG@10 and tracked in MLflow. The model is served through a Dockerized FastAPI service with Prometheus latency metrics and a Grafana dashboard, and tested with pytest in GitHub Actions.

The full spec, design decisions and milestones are in PLAN.md (imported below). Keep PLAN.md up to date when a decision changes.

@PLAN.md

## Commands

```bash
make install      # install package + dev deps
make data         # download + preprocess ML-1M
make baselines    # evaluate baselines -> MLflow
make train        # train SASRec (configs/sasrec.yaml) -> MLflow
make test         # pytest
make mlflow-ui    # browse runs at localhost:5000
make lint         # ruff check + format check
make serve        # run FastAPI locally
make docker       # docker compose up --build (api + prometheus + grafana)
make load         # send test traffic to the API (fills Grafana panels)
```

Run a single test file with `pytest tests/test_metrics.py -q`.

## Conventions

- Python 3.11. Code lives in `src/rescys/` (src layout), tests in `tests/`, and runnable entry points in `scripts/`.
- Use ruff for linting and formatting. Code must pass `make lint` and `make test` before work is considered done.
- Add type hints to public functions. Use pydantic for configs and API schemas.
- Hyperparameters go in `configs/*.yaml`, never hard-coded in training code.
- Item index `0` is **padding**. Real items are `1..N`. Always keep the `item_id ↔ index` mapping next to the model.
- **Every model is evaluated with the same `evaluate()` function** (full ranking, same masking of seen items). Never write model-specific metric code.
- Fix seeds (`torch`, `numpy`, `random`) in every training or eval entry point.
- Every training or eval run logs to MLflow (`mlruns/`, SQLite store) with params, metrics, artifacts and a model-name tag.
- Monitoring config lives in `monitoring/`. Grafana datasources and dashboards are **provisioned as code**: edit `monitoring/grafana/dashboards/rescys.json`, never only in the UI. When a Prometheus metric is renamed, update the dashboard queries too.
- Local URLs: API `localhost:8000` (`/docs`, `/metrics`), Prometheus `localhost:9090`, Grafana `localhost:3000`.

## Git

- Remote: `github.com/Hueges/Rescys`, branch `main`.
- Commit and push after every meaningful change: a finished milestone step, a new feature, or a fix. Don't push WIP or broken code. `make lint` and `make test` must pass first.
- The user is the only author and contributor. **Never add `Co-Authored-By: Claude` or any other Claude/AI attribution** to commit messages or PR descriptions.
- Write short commit messages in the imperative mood, in English (e.g. `Add leave-one-out split`).

## Agents

- `test-reviewer` (`.claude/agents/test-reviewer.md`) reviews code and writes tests. It may only change files in `tests/`, plus its report.
- **When to use it:** not after every feature. Run it once all milestones are implemented. From then on, run it whenever the user asks.
- The user may run it in a separate terminal (`claude --agent test-reviewer`). Its latest report is always in `.claude/reviews/latest.md` (gitignored). Read that file and `git status` / `git diff tests/` to see what it found and changed.

## Testing rules

- Tests must not download data or need network access. Use small synthetic sequences and a tiny randomly initialized model (fixtures in `tests/conftest.py`).
- The test suite should run in under about 1 minute on CPU.
- Keep the causal-mask leakage test: changing a future item must not change earlier outputs.

## Don't

- Don't commit `data/`, `mlruns/`, checkpoints or `.env`. They are all gitignored.
- Don't touch the test split for model selection. Use the valid split for early stopping and tuning.
- Don't install the CUDA torch build in the Docker image. Use CPU-only wheels.
- Don't hardcode the Grafana admin password. Read it from an env var (`GF_SECURITY_ADMIN_PASSWORD`).
