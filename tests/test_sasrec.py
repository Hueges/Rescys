import numpy as np
import pytest
import torch

from rescys.config import SASRecConfig
from rescys.data.dataset import SASRecTrainDataset, sample_negatives
from rescys.data.preprocess import PAD
from rescys.models.sasrec import SASRec, pad_left
from rescys.training.train import compute_loss, train_sasrec


def test_pad_left_truncates_and_pads():
    out = pad_left([[1, 2, 3], [], [4, 5, 6, 7, 8]], max_len=4)
    assert out.tolist() == [[0, 1, 2, 3], [0, 0, 0, 0], [5, 6, 7, 8]]


def test_forward_shapes(tiny_net):
    seq = pad_left([[1, 2, 3], [4]], 8)
    hidden = tiny_net(seq)
    assert hidden.shape == (2, 8, 16)
    assert tiny_net.item_logits(hidden[:, -1]).shape == (2, 21)


def test_causal_mask_no_future_leakage(tiny_net):
    seq = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    changed = seq.clone()
    changed[0, 5] = 15  # change a "future" item
    a, b = tiny_net(seq), tiny_net(changed)
    assert torch.allclose(a[0, :5], b[0, :5], atol=1e-6)
    assert not torch.allclose(a[0, 5:], b[0, 5:])


def test_output_independent_of_padding_amount(tiny_net):
    short = pad_left([[3, 4, 5]], 4)
    long = pad_left([[3, 4, 5]], 8)
    assert torch.allclose(tiny_net(short)[0, -1], tiny_net(long)[0, -1], atol=1e-5)


def test_padding_outputs_are_finite_and_empty_history_works(tiny_net):
    hidden = tiny_net(pad_left([[], [1]], 8))
    assert torch.isfinite(hidden).all()


def test_rejects_sequence_longer_than_max_len(tiny_net):
    with pytest.raises(ValueError):
        tiny_net(torch.ones(1, 9, dtype=torch.long))


def test_padding_embedding_is_zero(tiny_net):
    assert torch.count_nonzero(tiny_net.item_emb.weight[PAD]) == 0


def test_sample_negatives_avoid_excluded_and_padding():
    rng = np.random.default_rng(0)
    neg = sample_negatives(rng, num_items=5, exclude={1, 2, 3}, size=200)
    assert set(neg.tolist()) <= {4, 5}


def test_sample_negatives_errors_when_nothing_left():
    with pytest.raises(ValueError):
        sample_negatives(np.random.default_rng(0), 2, {1, 2}, 3)


def test_train_dataset_shift_and_padding():
    ds = SASRecTrainDataset({7: [1, 2, 3, 4], 8: [5]}, num_items=10, max_len=5, seed=0)
    assert len(ds) == 1  # user 8 too short
    ex = ds[0]
    assert ex["input"].tolist() == [0, 0, 1, 2, 3]
    assert ex["target"].tolist() == [0, 0, 2, 3, 4]
    neg = ex["negative"]
    assert (neg[:2] == PAD).all()
    assert not set(neg[2:].tolist()) & {1, 2, 3, 4, PAD}


@pytest.mark.parametrize("loss", ["bce", "ce"])
def test_compute_loss_is_finite_and_backprops(tiny_net, loss):
    ds = SASRecTrainDataset({1: [1, 2, 3, 4, 5], 2: [6, 7, 8]}, num_items=20, max_len=8)
    batch = {k: torch.stack([ds[0][k], ds[1][k]]) for k in ds[0]}
    tiny_net.train()
    value = compute_loss(tiny_net, batch, loss)
    assert torch.isfinite(value)
    value.backward()
    assert tiny_net.item_emb.weight.grad is not None


def test_save_load_roundtrip(tmp_path, tiny_net):
    model = SASRec(tiny_net)
    model.save(tmp_path / "m.pt")
    loaded = SASRec.load(tmp_path / "m.pt")
    hist = [[1, 2, 3]]
    assert torch.allclose(model.score(hist), loaded.score(hist))


@pytest.mark.parametrize("loss", ["bce", "ce"])
def test_tiny_model_learns_toy_pattern(toy_data, loss):
    cfg = SASRecConfig.model_validate(
        {
            "seed": 0,
            "model": {"max_len": 10, "hidden": 32, "blocks": 1, "heads": 1, "dropout": 0.0},
            "train": {
                "loss": loss,
                "lr": 0.01,
                "batch_size": 16,
                "epochs": 60,
                "eval_every": 20,
                "patience": 10,
                "device": "cpu",
            },
            "eval": {"k": 5, "exclude_seen": False, "batch_size": 64},
        }
    )
    result = train_sasrec(cfg, toy_data)
    # chance level is 5/40 = 0.125
    assert result.test["recall_5"] > 0.8


def test_exported_bundle_loads_in_predictor(toy_data, tmp_path):
    from rescys.serving.predictor import Predictor
    from rescys.training.train import export_bundle

    cfg = SASRecConfig.model_validate(
        {
            "output_dir": str(tmp_path / "bundle"),
            "model": {"max_len": 10, "hidden": 8, "blocks": 1},
            "train": {"epochs": 1, "device": "cpu"},
        }
    )
    result = train_sasrec(cfg, toy_data)
    out = export_bundle(result, cfg, toy_data)
    for name in ("model.pt", "item_map.json", "popularity.json", "config.yaml", "metrics.json"):
        assert (out / name).exists()
    rec = Predictor.from_dir(out).recommend([101, 102], k=5)
    assert len(rec.movie_ids) == 5
    assert not {101, 102} & set(rec.movie_ids)
