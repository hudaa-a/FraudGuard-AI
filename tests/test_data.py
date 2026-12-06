import pandas as pd

from fraudguard.data import chronological_split, deduplicate, features_and_target


def _frame(rows: int) -> pd.DataFrame:
    records = []
    for index in range(rows):
        row = {"Time": float(index), "Amount": float(index), "Class": 1 if index % 17 == 0 else 0}
        for feature in range(1, 29):
            row[f"V{feature}"] = float(index + feature)
        records.append(row)
    return pd.DataFrame(records)


def test_deduplicate_keeps_one_exact_copy():
    frame = _frame(5)
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    unique = deduplicate(duplicated)
    assert len(unique) == 5


def test_chronological_split_is_ordered_and_60_20_20():
    frame = _frame(100)
    train_df, val_df, test_df = chronological_split(frame)

    assert len(train_df) == 60
    assert len(val_df) == 20
    assert len(test_df) == 20
    assert train_df["Time"].max() < val_df["Time"].min()
    assert val_df["Time"].max() < test_df["Time"].min()
    assert list(train_df["Time"]) == sorted(train_df["Time"])


def test_features_exclude_the_label():
    features, target = features_and_target(_frame(3))
    assert "Class" not in features.columns
    assert list(features.columns)[:2] == ["Time", "V1"]
    assert features.columns[-1] == "Amount"
    assert len(target) == 3
