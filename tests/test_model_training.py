"""Unit and integration tests for model development, pipelines, training, and tracking."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from churn.config import PROJECT_ROOT
from churn.data.prepare_data import FeatureSpec, get_feature_spec
from churn.experiments.mlflow_tracking import log_experiment_run, setup_mlflow
from churn.models.evaluate import evaluate_cv, evaluate_model_on_split
from churn.models.model_factory import (
    compute_scale_pos_weight,
    create_pipeline,
    get_candidate_models,
)
from churn.models.train import load_and_validate_datasets


@pytest.fixture
def sample_feature_spec() -> FeatureSpec:
    return FeatureSpec(
        id_column="customerID",
        target="Churn",
        numerical=("tenure", "MonthlyCharges"),
        categorical=("gender", "Contract"),
    )


@pytest.fixture
def sample_data(sample_feature_spec: FeatureSpec):
    np.random.seed(42)
    n = 100
    X = pd.DataFrame(
        {
            "tenure": np.random.randint(1, 72, size=n),
            "MonthlyCharges": np.random.uniform(20.0, 110.0, size=n),
            "gender": np.random.choice(["Male", "Female"], size=n),
            "Contract": np.random.choice(
                ["Month-to-month", "One year", "Two year"], size=n
            ),
        }
    )
    y = pd.Series(np.random.choice([0, 1], size=n, p=[0.7, 0.3]))
    return X, y


def test_scale_pos_weight_calculation():
    y = pd.Series([0, 0, 0, 1])
    assert compute_scale_pos_weight(y) == 3.0

    y_balanced = pd.Series([0, 1, 0, 1])
    assert compute_scale_pos_weight(y_balanced) == 1.0


def test_pipeline_construction_and_training(sample_feature_spec, sample_data):
    X, y = sample_data
    pipe = create_pipeline(LogisticRegression(random_state=42), feature_spec=sample_feature_spec)

    assert "preprocessor" in pipe.named_steps
    assert "classifier" in pipe.named_steps

    pipe.fit(X, y)
    probs = pipe.predict_proba(X)
    preds = pipe.predict(X)

    assert probs.shape == (len(X), 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert preds.shape == (len(X),)
    assert set(preds).issubset({0, 1})


def test_pipeline_handles_unseen_categories(sample_feature_spec, sample_data):
    X, y = sample_data
    pipe = create_pipeline(LogisticRegression(random_state=42), feature_spec=sample_feature_spec)
    pipe.fit(X, y)

    # Test sample with unseen category
    X_unseen = pd.DataFrame(
        {
            "tenure": [12],
            "MonthlyCharges": [50.0],
            "gender": ["UnknownGender"],
            "Contract": ["Multi-Century"],
        }
    )
    # Should transform and predict smoothly without raising KeyError or ValueError
    probs = pipe.predict_proba(X_unseen)
    assert probs.shape == (1, 2)


def test_candidate_models_catalog():
    models = get_candidate_models(scale_pos_weight=2.5, random_state=42)
    expected_models = [
        "Baseline (Dummy Most Frequent)",
        "Logistic Regression (Unweighted)",
        "Logistic Regression (Balanced)",
        "Decision Tree (Unweighted)",
        "Decision Tree (Balanced)",
        "Random Forest (Unweighted)",
        "Random Forest (Balanced)",
        "XGBoost (Unweighted)",
        "XGBoost (Weighted)",
    ]
    for exp in expected_models:
        assert exp in models


def test_cross_validation_evaluation(sample_feature_spec, sample_data):
    X, y = sample_data
    pipe = create_pipeline(LogisticRegression(random_state=42), feature_spec=sample_feature_spec)
    cv_res = evaluate_cv(pipe, X, y, n_splits=3, random_state=42)

    assert "cv_pr_auc_mean" in cv_res
    assert "cv_pr_auc_std" in cv_res
    assert "cv_roc_auc_mean" in cv_res
    assert "cv_f1_mean" in cv_res
    assert 0.0 <= cv_res["cv_pr_auc_mean"] <= 1.0


def test_evaluate_model_on_split(sample_feature_spec, sample_data):
    X, y = sample_data
    pipe = create_pipeline(LogisticRegression(random_state=42), feature_spec=sample_feature_spec)
    pipe.fit(X, y)

    metrics, preds, probs = evaluate_model_on_split(pipe, X, y, threshold=0.5)

    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "roc_auc" in metrics
    assert "pr_auc" in metrics
    assert len(preds) == len(X)
    assert len(probs) == len(X)


def test_reproducibility(sample_feature_spec, sample_data):
    X, y = sample_data
    pipe1 = create_pipeline(LogisticRegression(random_state=42), feature_spec=sample_feature_spec)
    pipe2 = create_pipeline(LogisticRegression(random_state=42), feature_spec=sample_feature_spec)

    pipe1.fit(X, y)
    pipe2.fit(X, y)

    np.testing.assert_array_equal(pipe1.predict_proba(X), pipe2.predict_proba(X))


def test_data_loading_validation():
    # Tests that load_and_validate_datasets runs without raising exceptions
    datasets = load_and_validate_datasets()
    assert "X_train" in datasets
    assert "y_train" in datasets
    assert "X_validation" in datasets
    assert "y_validation" in datasets
    assert "X_test" in datasets
    assert "y_test" in datasets
    assert len(datasets["X_train"]) == 4930
    assert len(datasets["X_validation"]) == 1056
    assert len(datasets["X_test"]) == 1057


def test_mlflow_logging_run(tmp_path):
    exp_id = setup_mlflow(
        experiment_name="test-experiment",
        tracking_dir=tmp_path / "mlruns",
    )
    assert exp_id

    run_id = log_experiment_run(
        run_name="test_run",
        params={"model": "Dummy", "param_a": 10},
        metrics={"accuracy": 0.85, "pr_auc": 0.65},
        model=None,
        artifacts=None,
    )
    assert isinstance(run_id, str) and len(run_id) > 0
