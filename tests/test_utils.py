import numpy as np
import torch

from rescys.utils import load_yaml, set_seed


def test_set_seed_makes_torch_and_numpy_deterministic():
    set_seed(123)
    a = (torch.rand(3), np.random.rand(3))  # noqa: NPY002
    set_seed(123)
    b = (torch.rand(3), np.random.rand(3))  # noqa: NPY002
    assert torch.equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


def test_load_yaml_reads_mapping(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("a: 1\nb: [2, 3]\n")
    assert load_yaml(p) == {"a": 1, "b": [2, 3]}


def test_load_yaml_empty_file_returns_empty_dict(tmp_path):
    p = tmp_path / "empty.yaml"
    p.write_text("")
    assert load_yaml(p) == {}
