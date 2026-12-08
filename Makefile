.PHONY: install data baselines train test lint format serve docker load

install:
	uv sync --all-extras

data:
	uv run python scripts/prepare_data.py

baselines:
	uv run python scripts/evaluate_baselines.py --config configs/baselines.yaml

train:
	uv run python scripts/train.py --config configs/sasrec.yaml

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

serve:
	uv run uvicorn rescys.serving.app:app --reload --port 8000

docker:
	docker compose up --build

load:
	uv run python scripts/load_test.py
