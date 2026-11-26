"""Unit and integration tests for Phase 5: Explainable AI using SHAP."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from churn.explainability.explanation_utils import (
    compute_top_tree_interactions,
)
from churn.explainability.feature_mapping import (
    ORIGINAL_FEATURE_NAMES,
    aggregate_shap_by_original_feature,
    clean_feature_name,
    compute_encoded_feature_importance,
    get_encoded_to_original_mapping,
    get_original_to_encoded_indices,
)
from churn.explainability.local_explanations import (
    explain_single_customer,
)
from churn.explainability.shap_explainer import ChurnSHAPExplainer


@pytest.fixture(scope="module")
def champion_pipeline_path() -> Path:
    return Path("artifacts/best_model.joblib")


@pytest.fixture(scope="module")
def sample_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load small subsets of train and validation data for fast testing."""
    X_train = pd.read_csv("data/processed/X_train.csv", nrows=50)
    X_val = pd.read_csv("data/processed/X_validation.csv", nrows=25)
    return X_train, X_val


def test_load_champion_pipeline_structure(champion_pipeline_path: Path):
    """Verify champion model exists, is a Pipeline, and contains preprocessor and XGBClassifier."""
    assert champion_pipeline_path.exists(), "Champion model artifact does not exist."
    pipeline = joblib.load(champion_pipeline_path)
    assert isinstance(pipeline, Pipeline)
    assert "preprocessor" in pipeline.named_steps
    assert "classifier" in pipeline.named_steps
    assert isinstance(pipeline.named_steps["classifier"], XGBClassifier)


def test_feature_transformation_and_names(
    champion_pipeline_path: Path, sample_data: tuple[pd.DataFrame, pd.DataFrame]
):
    """Verify preprocessor produces exactly 46 encoded features matching names."""
    _, X_val = sample_data
    pipeline = joblib.load(champion_pipeline_path)
    preprocessor = pipeline.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()
    assert len(feature_names) == 46

    X_trans = preprocessor.transform(X_val)
    assert X_trans.shape == (len(X_val), 46)
    assert not np.isnan(X_trans).any()


def test_encoded_to_original_feature_mapping(champion_pipeline_path: Path):
    """Verify that all 46 encoded features map to one of the 19 original features."""
    pipeline = joblib.load(champion_pipeline_path)
    feature_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())

    mapping = get_encoded_to_original_mapping(feature_names, ORIGINAL_FEATURE_NAMES)
    assert len(mapping) == 46

    # Every mapped value must be in ORIGINAL_FEATURE_NAMES
    for enc_feat, orig_feat in mapping.items():
        assert orig_feat in ORIGINAL_FEATURE_NAMES, f"{enc_feat} mapped to unknown {orig_feat}"

    # Verify original-to-encoded indices
    indices_dict = get_original_to_encoded_indices(feature_names, ORIGINAL_FEATURE_NAMES)
    assert len(indices_dict) == 19
    total_indices = sum(len(idxs) for idxs in indices_dict.values())
    assert total_indices == 46


def test_clean_feature_name_formatting():
    """Verify that clean_feature_name properly strips prefixes."""
    assert clean_feature_name("num__tenure") == "Tenure (months)"
    assert clean_feature_name("num__MonthlyCharges") == "Monthly Charges ($)"
    assert clean_feature_name("cat__Contract_Month-to-month") == "Contract: Month-to-month"
    assert clean_feature_name("cat__InternetService_Fiber optic") == "InternetService: Fiber optic"


def test_shap_explainer_initialization_and_output_shape(
    champion_pipeline_path: Path, sample_data: tuple[pd.DataFrame, pd.DataFrame]
):
    """Verify TreeExplainer initializes, transforms, and produces correct explanation shape."""
    X_train, X_val = sample_data

    explainer = ChurnSHAPExplainer(
        pipeline=champion_pipeline_path,
        background_data=X_train,
        background_size=20,
        model_output="probability",
        random_state=42,
    )

    explanation = explainer.explain(X_val)
    assert explanation.values.shape == (len(X_val), 46)
    assert len(explanation.feature_names) == 46
    assert np.all(np.isfinite(explanation.values))


def test_shap_additivity_and_probability_reconstruction(
    champion_pipeline_path: Path, sample_data: tuple[pd.DataFrame, pd.DataFrame]
):
    """Verify exact SHAP additivity: base_value + sum(shap_values) == predict_proba."""
    X_train, X_val = sample_data

    explainer = ChurnSHAPExplainer(
        pipeline=champion_pipeline_path,
        background_data=X_train,
        background_size=25,
        model_output="probability",
        random_state=42,
    )

    explanation = explainer.explain(X_val)
    metrics = explainer.verify_additivity(explanation, X_val, tolerance=1e-4)

    assert metrics["pass_verification"] == 1.0
    assert metrics["max_abs_diff"] < 1e-4
    assert metrics["sample_count"] == len(X_val)


def test_aggregated_feature_importance(champion_pipeline_path: Path):
    """Verify aggregated feature importance calculates proper statistics for all 19 features."""
    pipeline = joblib.load(champion_pipeline_path)
    feature_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())

    # Create dummy SHAP values (10 samples, 46 features)
    np.random.seed(42)
    dummy_shap = np.random.normal(0, 0.05, size=(10, 46))

    df_agg = aggregate_shap_by_original_feature(dummy_shap, feature_names)

    assert len(df_agg) == 19
    assert list(df_agg.columns) == [
        "rank",
        "original_feature",
        "display_name",
        "encoded_column_count",
        "mean_abs_shap",
        "importance_pct",
        "cumulative_pct",
    ]
    assert df_agg["rank"].tolist() == list(range(1, 20))
    # Cumulative pct at end must be 100%
    assert np.isclose(df_agg["cumulative_pct"].iloc[-1], 100.0, atol=1e-3)
    # Ranks must be sorted descending by mean_abs_shap
    assert df_agg["mean_abs_shap"].is_monotonic_decreasing


def test_encoded_feature_importance(champion_pipeline_path: Path):
    """Verify encoded feature importance calculates correctly for all 46 columns."""
    pipeline = joblib.load(champion_pipeline_path)
    feature_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())

    np.random.seed(42)
    dummy_shap = np.random.normal(0, 0.05, size=(15, 46))

    df_enc = compute_encoded_feature_importance(dummy_shap, feature_names)

    assert len(df_enc) == 46
    assert df_enc["rank"].tolist() == list(range(1, 47))
    assert np.isclose(df_enc["cumulative_pct"].iloc[-1], 100.0, atol=1e-3)
    assert df_enc["mean_abs_shap"].is_monotonic_decreasing


def test_local_single_customer_explanation(champion_pipeline_path: Path, sample_data):
    """Verify local explanation generation returns structured metadata and proper top contributors."""
    pipeline = joblib.load(champion_pipeline_path)
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = list(preprocessor.get_feature_names_out())

    _, X_val = sample_data
    cust_raw = X_val.iloc[0]
    cust_trans = preprocessor.transform(X_val.iloc[[0]])[0]

    np.random.seed(42)
    shap_row = np.random.normal(0, 0.05, size=46)
    # Ensure at least one positive and one negative
    shap_row[0] = 0.15
    shap_row[1] = -0.10

    result = explain_single_customer(
        customer_raw=cust_raw,
        customer_id="TEST-123",
        shap_values_row=shap_row,
        base_value=0.274,
        predicted_probability=0.82,
        feature_names=feature_names,
        transformed_values=cust_trans,
        threshold=0.26,
        top_n=5,
    )

    assert result["customer_id"] == "TEST-123"
    assert result["predicted_churn_probability"] == 0.82
    assert result["predicted_class"] == 1
    assert result["risk_tier"] == "High Risk"
    assert result["explanation_scale"] == "probability"
    assert "disclaimer" in result

    # Check top contributors
    pos_contribs = result["top_positive_churn_contributors"]
    neg_contribs = result["top_negative_churn_contributors"]
    assert len(pos_contribs) <= 5
    assert len(neg_contribs) <= 5
    for c in pos_contribs:
        assert c["shap_contribution"] > 0
    for c in neg_contribs:
        assert c["shap_contribution"] < 0


def test_tree_interactions_computation(champion_pipeline_path: Path, sample_data):
    """Verify tree interaction tensor calculation and top interaction extraction."""
    X_train, X_val = sample_data
    explainer = ChurnSHAPExplainer(
        pipeline=champion_pipeline_path,
        background_data=X_train,
        background_size=15,
        random_state=42,
    )

    sub_val = X_val.head(5)
    interactions = explainer.compute_interaction_values(sub_val)
    assert interactions.shape == (5, 46, 46)

    top_df = compute_top_tree_interactions(interactions, explainer.feature_names, top_n=5)
    assert len(top_df) <= 5
    assert "mean_abs_interaction" in top_df.columns
    if not top_df.empty:
        assert top_df["mean_abs_interaction"].is_monotonic_decreasing


def test_reproducibility(champion_pipeline_path: Path, sample_data):
    """Verify that same random seed produces identical background and SHAP values."""
    X_train, X_val = sample_data

    exp1 = ChurnSHAPExplainer(
        pipeline=champion_pipeline_path,
        background_data=X_train,
        background_size=20,
        random_state=42,
    )
    exp2 = ChurnSHAPExplainer(
        pipeline=champion_pipeline_path,
        background_data=X_train,
        background_size=20,
        random_state=42,
    )

    vals1 = exp1.explain(X_val.head(5)).values
    vals2 = exp2.explain(X_val.head(5)).values

    np.testing.assert_allclose(vals1, vals2, atol=1e-7)


def test_handling_invalid_input(champion_pipeline_path: Path):
    """Verify informative errors on invalid pipelines or parameters."""
    with pytest.raises(TypeError):
        ChurnSHAPExplainer(pipeline=123)

    # Missing step
    pipe_dummy = Pipeline([("classifier", XGBClassifier())])
    with pytest.raises(KeyError, match="preprocessor"):
        ChurnSHAPExplainer(pipeline=pipe_dummy)

    # Invalid model output
    pipe = joblib.load(champion_pipeline_path)
    with pytest.raises(ValueError, match="Unsupported model_output"):
        ChurnSHAPExplainer(pipeline=pipe, model_output="invalid_mode")
