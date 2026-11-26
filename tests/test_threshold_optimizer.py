"""Unit tests for decision threshold optimization and grid evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from churn.models.threshold_optimizer import evaluate_threshold_grid, optimize_threshold


def test_evaluate_threshold_grid_shapes():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    thresholds = np.array([0.2, 0.5, 0.8])

    table = evaluate_threshold_grid(y_true, y_prob, thresholds=thresholds)

    assert len(table) == 3
    assert list(table.columns) == [
        "threshold",
        "precision",
        "recall",
        "f1",
        "tn",
        "fp",
        "fn",
        "tp",
        "predicted_positives",
    ]
    # As threshold increases, recall should be non-increasing
    assert table["recall"].is_monotonic_decreasing or (table["recall"].diff().dropna() <= 0).all()


def test_optimize_threshold_selection():
    # Synthetic dataset where lower threshold achieves higher recall
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.15, 0.2, 0.35, 0.45, 0.4, 0.55, 0.7, 0.85, 0.9])
    thresholds = np.linspace(0.1, 0.9, 9)

    res = optimize_threshold(y_true, y_prob, min_precision=0.50, thresholds=thresholds)

    assert "best_f1" in res
    assert "constrained_recall" in res
    assert "default_0_5" in res
    assert "recommended_threshold" in res
    assert 0.1 <= res["recommended_threshold"] <= 0.9

    best_f1_th = res["best_f1"]["threshold"]
    assert 0.1 <= best_f1_th <= 0.9
    assert res["best_f1"]["f1"] >= res["default_0_5"]["f1"]


def test_optimize_threshold_no_satisfying_precision():
    # Extreme case where precision >= 0.95 cannot be met
    y_true = np.array([0, 0, 0, 0, 1])
    y_prob = np.array([0.8, 0.7, 0.6, 0.5, 0.4])  # inverted probabilities

    res = optimize_threshold(y_true, y_prob, min_precision=0.95)

    assert res["constrained_recall"] is None
    assert res["recommended_threshold"] == res["best_f1"]["threshold"]
