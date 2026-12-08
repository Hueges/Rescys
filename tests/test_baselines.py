import pytest
import torch

from rescys.models.baselines import MostPop, RandomRecommender, RecentPop


@pytest.fixture
def train():
    return {1: [1, 2, 2, 3], 2: [2, 3, 3, 3]}


@pytest.fixture
def timestamps():
    return {1: [1, 2, 3, 4], 2: [5, 6, 7, 8]}


def test_mostpop_ranks_most_frequent_first(train):
    model = MostPop(num_items=4).fit(train)
    s = model.score([[1], []])
    assert s.shape == (2, 5)
    assert s[0].argmax().item() == 3
    assert s[0, 0] == 0  # padding has no popularity
    assert s[0, 4] == 0  # unseen item
    assert torch.equal(s[0], s[1])  # non-personalized


def test_recentpop_uses_only_recent_interactions(train, timestamps):
    model = RecentPop(num_items=4, window=0.25).fit(train, timestamps)  # last 2 events: 3, 3
    s = model.score([[]])
    assert s[0, 3] == 2
    assert s[0, 2] == 0


def test_recentpop_requires_timestamps(train):
    with pytest.raises(ValueError):
        RecentPop(num_items=4).fit(train)


def test_popularity_requires_fit():
    with pytest.raises(RuntimeError):
        MostPop(num_items=3).score([[1]])


def test_random_is_seeded():
    a = RandomRecommender(num_items=5, seed=1).score([[1]])
    b = RandomRecommender(num_items=5, seed=1).score([[1]])
    assert torch.equal(a, b)
    assert a.shape == (1, 6)
