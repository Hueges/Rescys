import pytest
import torch

from rescys.data.preprocess import SequenceData
from rescys.models.sasrec import SASRecNet


@pytest.fixture
def tiny_net():
    torch.manual_seed(0)
    net = SASRecNet(num_items=20, max_len=8, hidden=16, blocks=2, heads=2, dropout=0.0)
    return net.eval()


@pytest.fixture
def toy_data():
    """Deterministic cyclic sequences over 40 items: next item = (current % 40) + 1.

    40 items (not fewer) so that sampled BCE negatives rarely hit the held-out targets.
    """
    n_items = 40
    sequences, timestamps = {}, {}
    for user in range(1, 61):
        start = user % n_items
        seq = [((start + t) % n_items) + 1 for t in range(10)]
        sequences[user] = seq
        timestamps[user] = list(range(user * 100, user * 100 + 10))
    item_map = {100 + i: i for i in range(1, n_items + 1)}
    return SequenceData(sequences=sequences, timestamps=timestamps, item_map=item_map)
