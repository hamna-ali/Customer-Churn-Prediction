"""Tests for cleaning, feature separation and the preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse as sp

from churn.data.ingestion import load_raw_data, raw_data_path
from churn.data.prepare_data import (
    DataQualityError,
    clean_data,
    clean_total_charges,
    encode_senior_citizen,
    encode_target,
    get_feature_spec,
    separate_features,
)
from churn.data.split import stratified_split
from churn.features.preprocessing import (
    build_preprocessor,
    get_feature_names,
    load_preprocessor,
    save_preprocessor,
)

pytestmark = pytest.mark.skipif(
    not raw_data_path().exists(), reason="raw data not downloaded"
)

SPEC = get_feature_spec()


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return load_raw_data()


@pytest.fixture(scope="module")
def splits(raw: pd.DataFrame):
    X, y, ids = separate_features(clean_data(raw))
    return stratified_split(X, y, ids, random_state=42)


@pytest.fixture(scope="module")
def fitted(splits):
    prep = build_preprocessor(SPEC.numerical, SPEC.categorical)
    return prep.fit(splits.X_train)


def _tc_frame(values: list[str], tenures: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"TotalCharges": values, "tenure": tenures})


def test_total_charges_strips_and_converts():
    out = clean_total_charges(
        _tc_frame([" 10.5", "20 ", " "], [1, 2, 0]), expected_missing=1
    )
    assert out["TotalCharges"].dtype == float
    assert out["TotalCharges"].tolist() == [10.5, 20.0, 0.0]


def test_structural_missing_filled_with_zero():
    out = clean_total_charges(
        _tc_frame(["", " ", "5"], [0, 0, 3]), expected_missing=2
    )
    assert out["TotalCharges"].tolist() == [0.0, 0.0, 5.0]


def test_missing_with_positive_tenure_raises():
    with pytest.raises(DataQualityError, match="tenure > 0"):
        clean_total_charges(_tc_frame([" ", "5"], [4, 3]), expected_missing=1)


def test_unexpected_missing_count_raises():
    with pytest.raises(DataQualityError, match="Expected exactly"):
        clean_total_charges(_tc_frame([" ", "5"], [0, 3]), expected_missing=11)


def test_unparseable_value_raises():
    with pytest.raises(DataQualityError, match="non-numeric"):
        clean_total_charges(_tc_frame(["abc", "5"], [1, 3]), expected_missing=0)


def test_input_not_mutated():
    df = _tc_frame([" "], [0])
    clean_total_charges(df, expected_missing=1)
    assert df["TotalCharges"].iloc[0] == " "


def test_real_data_eleven_structural_missing(raw):
    blanks = raw["TotalCharges"].astype(str).str.strip().eq("")
    assert blanks.sum() == 11
    assert (raw.loc[blanks, "tenure"] == 0).all()

    cleaned = clean_data(raw)
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert (cleaned.loc[blanks, "TotalCharges"] == 0.0).all()
    assert raw["TotalCharges"].dtype == object  # raw not mutated


def test_target_encoding():
    assert encode_target(pd.Series(["Yes", "No", "Yes"])).tolist() == [1, 0, 1]
    with pytest.raises(DataQualityError):
        encode_target(pd.Series(["Yes", "maybe"]))


def test_senior_citizen_to_string():
    out = encode_senior_citizen(pd.DataFrame({"SeniorCitizen": [0, 1]}))
    assert out["SeniorCitizen"].tolist() == ["No", "Yes"]


def test_customer_id_and_target_excluded(raw):
    X, y, ids = separate_features(clean_data(raw))
    assert "customerID" not in X.columns
    assert "Churn" not in X.columns
    assert ids.is_unique
    assert len(X) == len(y) == len(ids) == len(raw)


def test_feature_separation(raw):
    X, _, _ = separate_features(clean_data(raw))
    assert list(SPEC.numerical) == ["tenure", "MonthlyCharges", "TotalCharges"]
    assert len(SPEC.categorical) == 16
    assert set(X.columns) == set(SPEC.numerical) | set(SPEC.categorical)
    assert "No internet service" in set(raw["OnlineSecurity"])
    assert "No phone service" in set(raw["MultipleLines"])


def test_missing_column_raises(raw):
    with pytest.raises(DataQualityError, match="Missing expected columns"):
        clean_data(raw.drop(columns=["Contract"]))


def test_preprocessor_fit_on_train_only(splits, fitted):
    scaler = fitted.named_transformers_["num"].named_steps["scaler"]
    np.testing.assert_allclose(
        scaler.mean_, splits.X_train[list(SPEC.numerical)].mean().values
    )
    full = pd.concat([splits.X_train, splits.X_validation, splits.X_test])
    assert not np.allclose(scaler.mean_, full[list(SPEC.numerical)].mean().values)
    assert scaler.n_samples_seen_ == len(splits.X_train)

    imputer = fitted.named_transformers_["num"].named_steps["imputer"]
    np.testing.assert_allclose(
        imputer.statistics_, splits.X_train[list(SPEC.numerical)].median().values
    )


def test_transform_does_not_refit(splits, fitted):
    scaler = fitted.named_transformers_["num"].named_steps["scaler"]
    before = scaler.mean_.copy()
    fitted.transform(splits.X_validation)
    fitted.transform(splits.X_test)
    np.testing.assert_array_equal(before, scaler.mean_)


def test_unseen_categories_handled(splits, fitted):
    row = splits.X_test.head(2).copy()
    row["PaymentMethod"] = "Crypto wallet"
    row["Contract"] = "Ten year"
    out = fitted.transform(row)
    dense = out.toarray() if sp.issparse(out) else out

    names = get_feature_names(fitted)
    pm_cols = [i for i, n in enumerate(names) if n.startswith("cat__PaymentMethod_")]
    assert dense.shape == (2, len(names))
    assert dense[:, pm_cols].sum() == 0


def test_missing_values_at_inference_imputed(splits, fitted):
    row = splits.X_test.head(1).copy()
    row["MonthlyCharges"] = np.nan
    row["Contract"] = np.nan
    out = fitted.transform(row)
    dense = out.toarray() if sp.issparse(out) else out
    assert np.isfinite(dense).all()


def test_no_nan_or_inf_in_output(splits, fitted):
    for X in (splits.X_train, splits.X_validation, splits.X_test):
        out = fitted.transform(X)
        dense = out.toarray() if sp.issparse(out) else out
        assert np.isfinite(dense).all()
        assert dense.shape[1] == len(get_feature_names(fitted))


def test_save_and_load_preprocessor(tmp_path, splits, fitted):
    path = save_preprocessor(fitted, tmp_path / "pre.joblib")
    loaded = load_preprocessor(path)
    a = fitted.transform(splits.X_test)
    b = loaded.transform(splits.X_test)
    a = a.toarray() if sp.issparse(a) else a
    b = b.toarray() if sp.issparse(b) else b
    np.testing.assert_array_equal(a, b)
    assert get_feature_names(loaded) == get_feature_names(fitted)
