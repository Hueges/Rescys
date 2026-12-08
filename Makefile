.PHONY: install data baselines train train-bce test lint format serve docker load mlflow-ui

install:
	uv sync --all-extras

data:
	uv run python scripts/prepare_data.py

baselines:
	uv run python scripts/evaluate_baselines.py --config configs/baselines.yaml

train:
	uv run python scripts/train.py --config configs/sasrec.yaml

train-bce:
	uv run python scripts/train.py --config configs/sasrec.yaml --loss bce --run-name sasrec-bce --output-dir artifacts/sasrec-bce

test:
	uv run pytest -q

mlflow-ui:
	uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

serve:
	uv run uvicorn rescys.serving.app:app --reload --port 8000

docker:
	@test -f .env || (echo 'missing .env: cp .env.example .env' && exit 1)
	docker compose up --build

load:
	uv run python scripts/load_test.py
