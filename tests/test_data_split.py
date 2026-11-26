"""Tests for the stratified train/validation/test split."""

from __future__ import annotations

import pandas as pd
import pytest

from churn.data.ingestion import load_raw_data, raw_data_path
from churn.data.prepare_data import clean_data, separate_features
from churn.data.split import DataSplits, split_summary, stratified_split, validate_splits

pytestmark = pytest.mark.skipif(
    not raw_data_path().exists(), reason="raw data not downloaded"
)


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    return separate_features(clean_data(load_raw_data()))


@pytest.fixture(scope="module")
def splits(data: tuple[pd.DataFrame, pd.Series, pd.Series]) -> DataSplits:
    X, y, ids = data
    return stratified_split(X, y, ids, random_state=42)


def test_split_dimensions(data, splits):
    X, _, _ = data
    n = len(X)
    sizes = {k: len(v[0]) for k, v in splits.items().items()}
    assert sum(sizes.values()) == n
    assert abs(sizes["train"] / n - 0.7) < 0.005
    assert abs(sizes["validation"] / n - 0.15) < 0.005
    assert abs(sizes["test"] / n - 0.15) < 0.005
    for name, (Xs, ys, ids) in splits.items().items():
        assert Xs.shape[1] == 19
        assert len(Xs) == len(ys) == len(ids)


def test_stratification_preserved(data, splits):
    _, y, _ = data
    overall = y.mean()
    for _, (_, ys, _) in splits.items().items():
        assert abs(ys.mean() - overall) < 0.005


def test_no_customer_overlap(splits):
    sets = [set(v[2]) for v in splits.items().values()]
    a, b, c = sets
    assert not (a & b)
    assert not (a & c)
    assert not (b & c)
    assert len(a | b | c) == len(a) + len(b) + len(c)


def test_no_index_overlap(splits):
    idx = []
    for v in splits.items().values():
        idx.append(v[0].index)
    combined = pd.concat([pd.Series(i) for i in idx])
    assert combined.is_unique


def test_deterministic(data, splits):
    X, y, ids = data
    again = stratified_split(X, y, ids, random_state=42)
    pd.testing.assert_series_equal(splits.ids_test, again.ids_test)


def test_overlap_detection_raises(splits):
    # Artificially inject an overlap
    bad = DataSplits(
        X_train=splits.X_train,
        X_validation=splits.X_test.iloc[:2],
        X_test=splits.X_test,
        y_train=splits.y_train,
        y_validation=splits.y_test.iloc[:2],
        y_test=splits.y_test,
        ids_train=splits.ids_train,
        ids_validation=splits.ids_test.iloc[:2],
        ids_test=splits.ids_test,
    )
    with pytest.raises(AssertionError):
        validate_splits(bad, n_total=len(splits.X_train) + len(splits.X_test) + 2)


def test_invalid_sizes_raise(data):
    X, y, ids = data
    with pytest.raises(ValueError):
        stratified_split(X, y, ids, train_size=0.8, validation_size=0.15, test_size=0.15)


def test_summary(splits):
    s = split_summary(splits)
    assert set(s) == {"train", "validation", "test"}
    assert all(v["churn_1"] + v["churn_0"] == v["rows"] for v in s.values())
