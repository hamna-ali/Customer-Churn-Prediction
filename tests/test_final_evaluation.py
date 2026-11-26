"""Unit tests for Phase 6.5 Final Holdout Test Evaluation.

Verifies:
1. Integrity of the untouched test split (dimensions, feature schema, label distribution).
2. Frozen champion model evaluation reproducibility (exact metric match).
3. Threshold classification mechanics at operating point 0.26 and reference 0.50.
4. Calibration metrics and Expected Calibration Error (ECE) calculation.
5. Integrity checks and export of phase_6_5_metrics.json.
6. Generation and validity of all diagnostic evaluation figures.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from churn.models.evaluate_holdout import calculate_ece, evaluate_threshold_performance


@pytest.fixture(scope="module")
def evaluation_artifacts() -> Dict[str, Any]:
    """Load model, test dataset, and metrics artifact."""
    model = joblib.load("artifacts/best_model.joblib")
    X_test = pd.read_csv("data/processed/X_test.csv")
    y_test = pd.read_csv("data/processed/y_test.csv").iloc[:, 0].to_numpy()

    with open("reports/phase_6_5_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    return {
        "model": model,
        "X_test": X_test,
        "y_test": y_test,
        "metrics": metrics,
    }


def test_test_dataset_integrity(evaluation_artifacts: Dict[str, Any]):
    """Verify test dataset shape, feature count, missing values, and class balance."""
    X_test = evaluation_artifacts["X_test"]
    y_test = evaluation_artifacts["y_test"]

    # 1. Exact sample count
    assert len(X_test) == 1057
    assert len(y_test) == 1057

    # 2. 19 Raw features
    assert X_test.shape[1] == 19
    expected_cols = [
        "tenure", "MonthlyCharges", "TotalCharges", "gender", "SeniorCitizen",
        "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"
    ]
    assert list(X_test.columns) == expected_cols

    # 3. Zero missing values
    assert X_test.isnull().sum().sum() == 0

    # 4. Class balance (281 churners, 776 retained)
    n_churn = int(np.sum(y_test == 1))
    n_retained = int(np.sum(y_test == 0))
    assert n_churn == 281
    assert n_retained == 776
    assert abs(np.mean(y_test) - 0.2658) < 1e-4


def test_frozen_model_probability_metrics(evaluation_artifacts: Dict[str, Any]):
    """Verify probability ranking and calibration metrics on holdout test set."""
    model = evaluation_artifacts["model"]
    X_test = evaluation_artifacts["X_test"]
    y_test = evaluation_artifacts["y_test"]
    metrics = evaluation_artifacts["metrics"]

    y_prob = model.predict_proba(X_test)[:, 1]

    # PR-AUC
    pr_auc = float(average_precision_score(y_test, y_prob))
    assert round(pr_auc, 4) == metrics["probability_ranking_and_calibration"]["test"]["pr_auc"]
    assert pr_auc > 0.65  # Exceeds 0.65 threshold

    # ROC-AUC
    roc_auc = float(roc_auc_score(y_test, y_prob))
    assert round(roc_auc, 4) == metrics["probability_ranking_and_calibration"]["test"]["roc_auc"]
    assert roc_auc > 0.83

    # Brier Score
    brier = float(brier_score_loss(y_test, y_prob))
    assert round(brier, 4) == metrics["probability_ranking_and_calibration"]["test"]["brier_score"]
    assert brier < 0.15


def test_classification_metrics_operating_threshold_0_26(evaluation_artifacts: Dict[str, Any]):
    """Verify classification metrics at operating threshold 0.26."""
    model = evaluation_artifacts["model"]
    X_test = evaluation_artifacts["X_test"]
    y_test = evaluation_artifacts["y_test"]
    metrics_json = evaluation_artifacts["metrics"]["classification_operating_threshold_0_26"]

    y_prob = model.predict_proba(X_test)[:, 1]
    res = evaluate_threshold_performance(y_test, y_prob, threshold=0.26)

    # Precision >= 50% constraint
    assert res["precision"] >= 0.50
    assert res["precision"] == metrics_json["precision"]

    # High recall capturing vast majority of churners
    assert res["recall"] >= 0.75
    assert res["recall"] == metrics_json["recall"]

    # Confusion matrix exact counts
    cm = res["confusion_matrix"]
    assert cm["true_positives"] == 221
    assert cm["false_negatives"] == 60
    assert cm["false_positives"] == 208
    assert cm["true_negatives"] == 568
    assert cm["true_positives"] + cm["false_negatives"] == 281
    assert cm["true_negatives"] + cm["false_positives"] == 776


def test_classification_metrics_reference_threshold_0_50(evaluation_artifacts: Dict[str, Any]):
    """Verify classification metrics at standard reference threshold 0.50."""
    model = evaluation_artifacts["model"]
    X_test = evaluation_artifacts["X_test"]
    y_test = evaluation_artifacts["y_test"]
    metrics_json = evaluation_artifacts["metrics"]["classification_reference_threshold_0_50"]

    y_prob = model.predict_proba(X_test)[:, 1]
    res = evaluate_threshold_performance(y_test, y_prob, threshold=0.50)

    assert res["accuracy"] >= 0.80
    assert res["precision"] >= 0.65
    assert res["specificity"] >= 0.90
    assert res["confusion_matrix"]["true_positives"] == 134
    assert res["confusion_matrix"]["false_positives"] == 63


def test_expected_calibration_error(evaluation_artifacts: Dict[str, Any]):
    """Verify calibration curve binning and Expected Calibration Error (ECE)."""
    model = evaluation_artifacts["model"]
    X_test = evaluation_artifacts["X_test"]
    y_test = evaluation_artifacts["y_test"]

    y_prob = model.predict_proba(X_test)[:, 1]
    ece, bins = calculate_ece(y_test, y_prob, n_bins=10)

    # ECE must be under 3% (excellent calibration)
    assert ece < 0.03
    assert len(bins) > 0
    total_samples = sum(b["sample_count"] for b in bins)
    assert total_samples == 1057


def test_generated_diagnostic_figures_exist():
    """Verify all 8 publication-quality figures exist and are non-empty."""
    fig_dir = Path("reports/figures/phase_6_5")
    expected_files = [
        "calibration_curve.png",
        "confusion_matrix_0_26.png",
        "confusion_matrix_0_50.png",
        "precision_recall_curve.png",
        "probability_distribution.png",
        "roc_curve.png",
        "segment_performance.png",
        "validation_vs_test_comparison.png",
    ]

    for fname in expected_files:
        fpath = fig_dir / fname
        assert fpath.exists(), f"Figure '{fname}' missing from {fig_dir}"
        assert fpath.stat().st_size > 5000, f"Figure '{fname}' is suspiciously small (<5KB)"
