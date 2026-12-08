import json

import pytest
import torch
from fastapi.testclient import TestClient

from rescys.data.preprocess import save_item_map
from rescys.models.sasrec import SASRec, SASRecNet
from rescys.serving.app import create_app
from rescys.serving.predictor import Predictor

# movie_id = 1000 + item_idx for 20 items
ITEM_MAP = {1000 + i: i for i in range(1, 21)}


@pytest.fixture
def bundle(tmp_path):
    torch.manual_seed(0)
    net = SASRecNet(num_items=20, max_len=8, hidden=16, blocks=1, heads=1, dropout=0.0)
    SASRec(net).save(tmp_path / "model.pt")
    save_item_map(ITEM_MAP, tmp_path / "item_map.json")
    ranking = list(range(20, 0, -1))  # item 20 most popular
    (tmp_path / "popularity.json").write_text(json.dumps({"ranking": ranking}))
    (tmp_path / "movies.json").write_text(json.dumps({str(m): f"Movie {m}" for m in ITEM_MAP}))
    return tmp_path


@pytest.fixture
def client(bundle):
    app = create_app(Predictor.from_dir(bundle))
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True, "num_items": 20}


def test_app_loads_bundle_from_env(bundle, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(bundle))
    with TestClient(create_app()) as c:
        assert c.get("/health").json()["model_loaded"] is True


def test_recommend_happy_path_excludes_seen(client):
    r = client.post("/recommend", json={"history": [1001, 1002, 1003], "k": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "sasrec"
    assert body["fallback"] is False
    ids = [it["movie_id"] for it in body["items"]]
    assert len(ids) == 5 == len(set(ids))
    assert not {1001, 1002, 1003} & set(ids)
    assert all(m in ITEM_MAP for m in ids)
    assert body["items"][0]["title"] == f"Movie {ids[0]}"
    scores = [it["score"] for it in body["items"]]
    assert scores == sorted(scores, reverse=True)


def test_recommend_can_include_seen(client):
    r = client.post("/recommend", json={"history": [1001], "k": 20, "exclude_seen": False})
    assert len(r.json()["items"]) == 20


def test_k_larger_than_available_items(client):
    r = client.post("/recommend", json={"history": [1001, 1002], "k": 100})
    assert len(r.json()["items"]) == 18


def test_unknown_ids_are_reported_and_ignored(client):
    r = client.post("/recommend", json={"history": [1001, 5, 99999], "k": 3})
    body = r.json()
    assert body["unknown_ids"] == [5, 99999]
    assert body["model"] == "sasrec"


@pytest.mark.parametrize("history", [[], [42, 43]])
def test_empty_or_unknown_history_falls_back_to_popularity(client, history):
    r = client.post("/recommend", json={"history": history, "k": 3})
    body = r.json()
    assert body["fallback"] is True
    assert body["model"] == "mostpop"
    assert [it["movie_id"] for it in body["items"]] == [1020, 1019, 1018]


@pytest.mark.parametrize(
    "payload",
    [{"history": [1], "k": 0}, {"history": [1], "k": 101}, {"history": "abc"}, {"k": "x"}],
)
def test_validation_errors(client, payload):
    assert client.post("/recommend", json=payload).status_code == 422


def test_metrics_expose_latency_histograms(client):
    client.post("/recommend", json={"history": [1001], "k": 3})
    client.post("/recommend", json={"history": [], "k": 3})
    text = client.get("/metrics").text
    assert 'http_request_duration_seconds_bucket{endpoint="/recommend"' in text
    assert "model_inference_duration_seconds_count" in text
    assert "recommend_requests_total" in text
    assert "recommend_fallback_total" in text
