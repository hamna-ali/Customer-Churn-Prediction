"""Unit tests for classification metrics calculations."""

from __future__ import annotations

import numpy as np
import pytest

from churn.models.metrics import calculate_classification_metrics


def test_metrics_perfect_predictions():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])

    metrics = calculate_classification_metrics(y_true, y_pred, y_prob)

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert metrics["tn"] == 2.0
    assert metrics["fp"] == 0.0
    assert metrics["fn"] == 0.0
    assert metrics["tp"] == 2.0


def test_metrics_zero_division():
    # Model predicts only negatives -> no positive predictions
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 0])
    y_prob = np.array([0.1, 0.2, 0.3, 0.4])

    metrics = calculate_classification_metrics(y_true, y_pred, y_prob)

    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
    assert metrics["tn"] == 2.0
    assert metrics["tp"] == 0.0
    assert metrics["fn"] == 2.0


def test_metrics_without_probabilities():
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 0])

    metrics = calculate_classification_metrics(y_true, y_pred, y_prob=None)

    assert metrics["accuracy"] == 0.5
    assert np.isnan(metrics["roc_auc"])
    assert np.isnan(metrics["pr_auc"])
    assert metrics["tn"] == 1.0
    assert metrics["tp"] == 1.0
    assert metrics["fp"] == 1.0
    assert metrics["fn"] == 1.0


def test_metrics_known_calculation():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    # TN=3, FP=1, FN=1, TP=3
    # Accuracy = 6/8 = 0.75
    # Precision = 3/4 = 0.75
    # Recall = 3/4 = 0.75
    # F1 = 0.75
    y_prob = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9])

    metrics = calculate_classification_metrics(y_true, y_pred, y_prob)

    assert metrics["accuracy"] == 0.75
    assert metrics["precision"] == 0.75
    assert metrics["recall"] == 0.75
    assert metrics["f1"] == 0.75
    assert metrics["tn"] == 3.0
    assert metrics["fp"] == 1.0
    assert metrics["fn"] == 1.0
    assert metrics["tp"] == 3.0
    assert metrics["roc_auc"] > 0.8
