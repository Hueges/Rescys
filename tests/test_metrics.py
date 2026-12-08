import math

import pytest
import torch

from rescys.data.split import EvalSet
from rescys.evaluation.metrics import evaluate, ndcg_at_k, recall_at_k, target_ranks
from rescys.models.base import Recommender


def test_rank_is_one_based():
    scores = torch.tensor([[0.0, 0.9, 0.5, 0.1]])
    assert target_ranks(scores, torch.tensor([1])).tolist() == [1]
    assert target_ranks(scores, torch.tensor([3])).tolist() == [3]


def test_padding_column_never_outranks_target():
    scores = torch.tensor([[100.0, 0.1, 0.2]])
    assert target_ranks(scores, torch.tensor([2])).tolist() == [1]


def test_excluded_items_are_removed_but_target_kept():
    scores = torch.tensor([[0.0, 0.9, 0.8, 0.1]])
    # item 1 and 2 outrank target 3; excluding them moves it to rank 1
    assert target_ranks(scores, torch.tensor([3]), exclude=[[1, 2]]).tolist() == [1]
    # target listed in exclude is still ranked
    assert target_ranks(scores, torch.tensor([3]), exclude=[[3]]).tolist() == [3]


def test_ties_are_pessimistic():
    scores = torch.tensor([[0.0, 1.0, 1.0, 1.0]])
    assert target_ranks(scores, torch.tensor([1])).tolist() == [3]


@pytest.mark.parametrize(
    "rank, recall, ndcg",
    [(1, 1.0, 1.0), (2, 1.0, 1 / math.log2(3)), (10, 1.0, 1 / math.log2(11)), (11, 0.0, 0.0)],
)
def test_metrics_single_rank(rank, recall, ndcg):
    ranks = torch.tensor([rank])
    assert recall_at_k(ranks, 10) == pytest.approx(recall)
    assert ndcg_at_k(ranks, 10) == pytest.approx(ndcg)


def test_metrics_are_averaged_over_users():
    ranks = torch.tensor([1, 11])
    assert recall_at_k(ranks, 10) == pytest.approx(0.5)
    assert ndcg_at_k(ranks, 10) == pytest.approx(0.5)


class FixedScorer(Recommender):
    name = "fixed"

    def __init__(self, scores):
        super().__init__(num_items=len(scores) - 1)
        self.scores = torch.tensor(scores)

    def score(self, histories):
        return self.scores.expand(len(histories), -1).clone()


def test_evaluate_batches_and_masks_seen():
    model = FixedScorer([0.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    es = EvalSet(users=[1, 2, 3], histories=[[1], [1, 2], []], targets=[2, 3, 5])
    out = evaluate(model, es, k=1, exclude_seen=True, batch_size=2)
    # ranks: user1 -> 1, user2 -> 1, user3 -> 5
    assert out["recall_1"] == pytest.approx(2 / 3)
    assert out["n_users"] == 3


def test_evaluate_without_masking():
    model = FixedScorer([0.0, 5.0, 4.0, 3.0])
    es = EvalSet(users=[1], histories=[[1]], targets=[2])
    assert evaluate(model, es, k=1, exclude_seen=False)["recall_1"] == 0.0
    assert evaluate(model, es, k=1, exclude_seen=True)["recall_1"] == 1.0


def test_evaluate_rejects_wrong_score_shape():
    class Bad(FixedScorer):
        def score(self, histories):
            return torch.zeros(len(histories), 2)

    with pytest.raises(ValueError):
        evaluate(Bad([0.0, 1.0, 2.0]), EvalSet([1], [[1]], [2]))
