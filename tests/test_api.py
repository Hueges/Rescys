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


# --- review additions -------------------------------------------------------


@pytest.fixture
def shuffled_predictor():
    """Item map that is NOT an offset of the index, so id<->index mix-ups show up."""
    torch.manual_seed(1)
    net = SASRecNet(num_items=20, max_len=8, hidden=16, blocks=1, heads=1, dropout=0.0)
    movie_ids = [7, 3, 501, 42, 9000, 12, 88, 1, 66, 250, 31, 4, 777, 15, 2, 999, 60, 5, 314, 8]
    item_map = {m: idx for idx, m in enumerate(movie_ids, start=1)}
    return Predictor(SASRec(net), item_map, popularity=list(range(1, 21)))


def test_recommend_maps_ids_to_indices_and_back(shuffled_predictor):
    p = shuffled_predictor
    history = [501, 9000, 4]
    rec = p.recommend(history, k=5)
    idx_hist = [p.item_map[m] for m in history]
    logits = p.model.score([idx_hist])[0]
    logits[0] = float("-inf")
    logits[idx_hist] = float("-inf")
    top = torch.topk(logits, 5)
    assert rec.movie_ids == [p.index_to_item[i] for i in top.indices.tolist()]
    assert rec.scores == pytest.approx(top.values.tolist())


def test_fallback_maps_popularity_indices_to_movie_ids(shuffled_predictor):
    rec = shuffled_predictor.recommend([], k=3)
    assert rec.fallback is True
    assert rec.movie_ids == [7, 3, 501]  # indices 1, 2, 3


def test_duplicate_history_items_are_excluded_once(client):
    r = client.post("/recommend", json={"history": [1001, 1001, 1002, 1001], "k": 100})
    ids = [it["movie_id"] for it in r.json()["items"]]
    assert len(ids) == 18 == len(set(ids))
    assert not {1001, 1002} & set(ids)


def test_duplicate_unknown_ids_reported_once_sorted(client):
    r = client.post("/recommend", json={"history": [77, 5, 77, 1001], "k": 2})
    assert r.json()["unknown_ids"] == [5, 77]


def test_history_longer_than_max_len_uses_last_items_but_excludes_all(bundle):
    p = Predictor.from_dir(bundle)
    history = [1000 + i for i in range(1, 16)]  # 15 items, max_len 8
    rec = p.recommend(history, k=100)
    assert sorted(rec.movie_ids) == [1000 + i for i in range(16, 21)]
    short = p.recommend(history[-8:], k=100, exclude_seen=False)
    full = p.recommend(history, k=100, exclude_seen=False)
    assert full.movie_ids == short.movie_ids  # the model only sees the last 8 items


def test_all_items_seen_returns_empty_list(client):
    r = client.post("/recommend", json={"history": [1000 + i for i in range(1, 21)], "k": 10})
    assert r.status_code == 200
    assert r.json()["items"] == []
    assert r.json()["fallback"] is False


def test_fallback_k_larger_than_catalog(client):
    r = client.post("/recommend", json={"history": [], "k": 100})
    ids = [it["movie_id"] for it in r.json()["items"]]
    assert ids == [1000 + i for i in range(20, 0, -1)]


def test_history_over_max_length_is_rejected(client):
    assert client.post("/recommend", json={"history": [1001] * 1001}).status_code == 422


def _count(text, labels):
    for line in text.splitlines():
        if line.startswith(f"http_request_duration_seconds_count{{{labels}}}"):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


def test_latency_histogram_labels_match_dashboard_queries(client):
    before = client.get("/metrics").text
    client.post("/recommend", json={"history": [1], "k": 0})
    client.get("/does-not-exist")
    after = client.get("/metrics").text
    bad = 'endpoint="/recommend",method="POST",status="422"'
    missing = 'endpoint="unmatched",method="GET",status="404"'
    assert _count(after, bad) == _count(before, bad) + 1
    assert _count(after, missing) == _count(before, missing) + 1


def test_fallback_counter_increments_only_on_fallback(client):
    def value(name):
        for line in client.get("/metrics").text.splitlines():
            if line.startswith(name + " "):
                return float(line.split()[1])
        return 0.0

    req0, fb0 = value("recommend_requests_total"), value("recommend_fallback_total")
    client.post("/recommend", json={"history": [1001], "k": 1})
    client.post("/recommend", json={"history": [], "k": 1})
    client.post("/recommend", json={"history": [1], "k": 0})  # 422, not counted
    assert value("recommend_requests_total") == req0 + 2
    assert value("recommend_fallback_total") == fb0 + 1


def test_health_reports_loading_without_model():
    # no `with`: the lifespan (which loads MODEL_DIR) is not run
    c = TestClient(create_app(None))
    r = c.get("/health")
    assert r.status_code == 503
    assert r.json()["model_loaded"] is False
    assert c.post("/recommend", json={"history": [1]}).status_code == 503
