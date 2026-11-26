"""Unit tests for model pipeline serialization, deserialization, and metadata persistence."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from churn.config import PROJECT_ROOT
from churn.data.prepare_data import FeatureSpec
from churn.models.model_factory import create_pipeline


@pytest.fixture
def synthetic_spec() -> FeatureSpec:
    return FeatureSpec(
        id_column="customerID",
        target="Churn",
        numerical=("num_a", "num_b"),
        categorical=("cat_x", "cat_y"),
    )


@pytest.fixture
def synthetic_data(synthetic_spec: FeatureSpec):
    X = pd.DataFrame(
        {
            "num_a": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "num_b": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
            "cat_x": ["A", "B", "A", "B", "A", "B"],
            "cat_y": ["Yes", "No", "Yes", "No", "Yes", "No"],
        }
    )
    y = pd.Series([0, 1, 0, 1, 0, 1])
    return X, y


def test_pipeline_serialization_roundtrip(tmp_path: Path, synthetic_spec, synthetic_data):
    X, y = synthetic_data
    pipe = create_pipeline(LogisticRegression(random_state=42), feature_spec=synthetic_spec)
    pipe.fit(X, y)

    save_path = tmp_path / "test_model.joblib"
    joblib.dump(pipe, save_path)
    assert save_path.exists()

    loaded_pipe = joblib.load(save_path)

    orig_probs = pipe.predict_proba(X)
    loaded_probs = loaded_pipe.predict_proba(X)
    np.testing.assert_allclose(orig_probs, loaded_probs, rtol=1e-6)

    orig_preds = pipe.predict(X)
    loaded_preds = loaded_pipe.predict(X)
    np.testing.assert_array_equal(orig_preds, loaded_preds)


def test_best_model_artifact_exists_and_loads():
    model_path = PROJECT_ROOT / "artifacts" / "best_model.joblib"
    meta_path = PROJECT_ROOT / "artifacts" / "best_model_metadata.json"

    assert model_path.exists(), "best_model.joblib should exist in artifacts/"
    assert meta_path.exists(), "best_model_metadata.json should exist in artifacts/"

    loaded = joblib.load(model_path)
    assert hasattr(loaded, "predict_proba")
    assert hasattr(loaded, "predict")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    assert "model_name" in metadata
    assert "validation_metrics_default_0_5" in metadata
    assert "threshold_optimization" in metadata
    assert "feature_schema" in metadata
    assert metadata["threshold_optimization"]["recommended_threshold"] > 0
