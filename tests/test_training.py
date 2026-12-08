"""Early stopping, best-checkpoint restore, split hygiene and bundle export of train_sasrec."""

import json

import pytest
import torch

import rescys.training.train as train_mod
from rescys.config import SASRecConfig
from rescys.data.split import leave_one_out
from rescys.models.sasrec import SASRec, SASRecNet
from rescys.training.train import TrainResult, export_bundle, train_sasrec


def _cfg(tmp_path=None, **train):
    train_cfg = {
        "loss": "ce",
        "lr": 0.01,
        "batch_size": 16,
        "epochs": 20,
        "eval_every": 1,
        "patience": 2,
        "device": "cpu",
    }
    train_cfg.update(train)
    cfg = {
        "seed": 0,
        "model": {"max_len": 10, "hidden": 8, "blocks": 1, "heads": 1, "dropout": 0.0},
        "train": train_cfg,
        "eval": {"k": 5, "exclude_seen": False, "batch_size": 64},
    }
    if tmp_path is not None:
        cfg["output_dir"] = str(tmp_path / "bundle")
    return SASRecConfig.model_validate(cfg)


class ScriptedEvaluate:
    """Stand-in for ``evaluate``: scripted valid NDCG; snapshots weights at every call."""

    def __init__(self, valid_ndcg, loo):
        self.valid_ndcg = list(valid_ndcg)
        self.loo = loo
        self.calls = []  # ("valid" | "test", state_dict snapshot)

    def __call__(self, model, eval_set, k=10, **_):
        split = "test" if eval_set.targets == self.loo.test.targets else "valid"
        state = {n: p.detach().clone() for n, p in model.net.state_dict().items()}
        self.calls.append((split, state))
        n_valid = sum(s == "valid" for s, _ in self.calls)
        ndcg = self.valid_ndcg[n_valid - 1] if split == "valid" else -1.0
        return {f"recall_{k}": ndcg, f"ndcg_{k}": ndcg, "mean_rank": 1.0, "n_users": 1.0}


@pytest.fixture
def scripted(monkeypatch, toy_data):
    def install(valid_ndcg):
        fake = ScriptedEvaluate(valid_ndcg, leave_one_out(toy_data.sequences))
        monkeypatch.setattr(train_mod, "evaluate", fake)
        return fake

    return install


def test_early_stopping_after_patience_evals_without_improvement(scripted, toy_data):
    fake = scripted([0.5, 0.4, 0.3, 0.9, 0.9])
    result = train_sasrec(_cfg(patience=2), toy_data)
    assert result.best_epoch == 1
    assert [row["epoch"] for row in result.history] == [1, 2, 3]
    assert result.valid["ndcg_5"] == 0.5
    assert [s for s, _ in fake.calls] == ["valid", "valid", "valid", "test"]


def test_equal_valid_score_does_not_count_as_improvement(scripted, toy_data):
    scripted([0.5, 0.5, 0.5])
    result = train_sasrec(_cfg(patience=2), toy_data)
    assert result.best_epoch == 1
    assert len(result.history) == 3


def test_best_checkpoint_is_restored_before_test(scripted, toy_data):
    fake = scripted([0.1, 0.9, 0.2, 0.3])
    result = train_sasrec(_cfg(patience=2), toy_data)
    assert result.best_epoch == 2
    splits = [s for s, _ in fake.calls]
    assert splits == ["valid"] * 4 + ["test"]  # test touched exactly once, after training
    best_state = fake.calls[1][1]
    last_state = fake.calls[3][1]
    test_state = fake.calls[-1][1]
    final_state = result.model.net.state_dict()
    # training actually moved the weights after the best epoch ...
    assert not all(torch.equal(best_state[n], last_state[n]) for n in best_state)
    # ... and both the test evaluation and the returned model use the best weights
    for name, value in best_state.items():
        assert torch.equal(test_state[name], value)
        assert torch.equal(final_state[name], value)


def test_last_epoch_is_evaluated_when_not_multiple_of_eval_every(scripted, toy_data):
    fake = scripted([0.1, 0.2, 0.3])
    result = train_sasrec(_cfg(epochs=7, eval_every=3, patience=5), toy_data)
    assert [s for s, _ in fake.calls] == ["valid", "valid", "valid", "test"]
    assert result.best_epoch == 7


def test_training_examples_never_contain_valid_or_test_targets(toy_data, monkeypatch):
    seen_users = {}
    real_init = train_mod.SASRecTrainDataset.__init__

    def spy(self, train, *args, **kwargs):
        seen_users.update(train)
        real_init(self, train, *args, **kwargs)

    monkeypatch.setattr(train_mod.SASRecTrainDataset, "__init__", spy)
    train_sasrec(_cfg(epochs=1), toy_data)
    for user, seq in toy_data.sequences.items():
        assert seen_users[user] == seq[:-2]


def test_exported_popularity_is_computed_on_train_split_only(toy_data, tmp_path):
    # item 40 appears only as a valid/test target -> must have zero popularity
    seqs = {u: [i for i in s if i != 40] + [40, 40] for u, s in toy_data.sequences.items()}
    data = type(toy_data)(seqs, toy_data.timestamps, toy_data.item_map)
    net = SASRecNet(num_items=data.num_items, max_len=10, hidden=8, blocks=1, heads=1)
    result = TrainResult(SASRec(net), 1, {}, {})
    out = export_bundle(result, _cfg(tmp_path), data)
    pop = json.loads((out / "popularity.json").read_text())
    counts = dict(zip(pop["ranking"], pop["counts"], strict=True))
    assert counts[40] == 0.0
    assert 0 not in pop["ranking"]
    assert sorted(pop["ranking"]) == list(range(1, data.num_items + 1))
    assert pop["counts"] == sorted(pop["counts"], reverse=True)
