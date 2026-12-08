import pandas as pd
import pytest

from rescys.data.preprocess import (
    PAD,
    SequenceData,
    build_sequences,
    filter_min_interactions,
    load_ratings,
)
from rescys.data.split import leave_one_out


@pytest.fixture
def ratings_df():
    # user 1: items 30, 10, 20 out of time order; user 2: tie at ts=5 (row order 40 then 10)
    return pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 2],
            "item_id": [30, 10, 20, 40, 10, 30],
            "timestamp": [3, 1, 2, 5, 5, 9],
        }
    )


def test_load_ratings_parses_double_colon_format(tmp_path):
    p = tmp_path / "ratings.dat"
    p.write_text("1::1193::5::978300760\n1::661::3::978302109\n")
    df = load_ratings(p)
    assert list(df.columns) == ["user_id", "item_id", "timestamp"]
    assert df.iloc[0].tolist() == [1, 1193, 978300760]


def test_items_reindexed_from_one_and_padding_unused(ratings_df):
    data = build_sequences(ratings_df)
    assert sorted(data.item_map.values()) == [1, 2, 3, 4]
    assert data.item_map == {10: 1, 20: 2, 30: 3, 40: 4}
    assert all(PAD not in s for s in data.sequences.values())


def test_sequences_are_chronological(ratings_df):
    data = build_sequences(ratings_df)
    inv = data.index_to_item()
    assert [inv[i] for i in data.sequences[1]] == [10, 20, 30]
    assert data.timestamps[1] == [1, 2, 3]


def test_timestamp_ties_keep_original_row_order(ratings_df):
    data = build_sequences(ratings_df)
    inv = data.index_to_item()
    assert [inv[i] for i in data.sequences[2]] == [40, 10, 30]


def test_filter_min_interactions_is_iterative():
    # item 99 has 2 users; dropping user 3 (1 interaction) leaves item 99 with 1 -> dropped too
    df = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 3],
            "item_id": [10, 99, 10, 11, 99],
            "timestamp": [1, 2, 1, 2, 1],
        }
    )
    out = filter_min_interactions(df, min_user=2, min_item=2)
    assert 99 not in set(out["item_id"])
    assert (out["user_id"].value_counts() >= 2).all()
    assert (out["item_id"].value_counts() >= 2).all()


def test_save_load_roundtrip(tmp_path, ratings_df):
    data = build_sequences(ratings_df)
    data.save(tmp_path)
    loaded = SequenceData.load(tmp_path)
    assert loaded.sequences == data.sequences
    assert loaded.timestamps == data.timestamps
    assert loaded.item_map == data.item_map


def test_leave_one_out_positions():
    loo = leave_one_out({7: [1, 2, 3, 4, 5]})
    assert loo.train[7] == [1, 2, 3]
    assert (loo.valid.histories[0], loo.valid.targets[0]) == ([1, 2, 3], 4)
    assert (loo.test.histories[0], loo.test.targets[0]) == ([1, 2, 3, 4], 5)


def test_leave_one_out_train_never_contains_eval_targets_position():
    seq = [5, 6, 7, 8]
    loo = leave_one_out({1: seq})
    # targets are the last two positions; train is strictly before them
    assert len(loo.train[1]) == len(seq) - 2
    assert loo.valid.histories[0] == loo.train[1]
    assert loo.test.histories[0] == loo.train[1] + [loo.valid.targets[0]]


def test_leave_one_out_skips_too_short_users():
    loo = leave_one_out({1: [1, 2], 2: [1, 2, 3]})
    assert loo.valid.users == [2]
    assert list(loo.train) == [2]


def test_eval_set_rejects_unknown_split():
    loo = leave_one_out({1: [1, 2, 3]})
    with pytest.raises(ValueError):
        loo.eval_set("train")
