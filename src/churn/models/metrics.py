"""Classification metrics computation for model evaluation and validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calculate_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    y_prob: pd.Series | np.ndarray | None = None,
) -> dict[str, float]:
    """Calculate standard classification evaluation metrics.

    Parameters
    ----------
    y_true : pd.Series or np.ndarray
        Ground truth binary labels (0 or 1).
    y_pred : pd.Series or np.ndarray
        Predicted binary class labels (0 or 1).
    y_prob : pd.Series or np.ndarray, optional
        Predicted probabilities for the positive class (class 1).

    Returns
    -------
    dict[str, float]
        Dictionary with accuracy, precision, recall, f1, roc_auc, pr_auc,
        and confusion matrix counts (tn, fp, fn, tp).
    """
    y_true_arr = np.asarray(y_true).ravel()
    y_pred_arr = np.asarray(y_pred).ravel()

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }

    if y_prob is not None:
        y_prob_arr = np.asarray(y_prob).ravel()
        # Handle cases where all probabilities are constant or only 1 class is present
        try:
            if len(np.unique(y_true_arr)) > 1:
                metrics["roc_auc"] = float(roc_auc_score(y_true_arr, y_prob_arr))
                metrics["pr_auc"] = float(average_precision_score(y_true_arr, y_prob_arr))
            else:
                metrics["roc_auc"] = 0.5
                metrics["pr_auc"] = float(np.mean(y_true_arr))
        except (ValueError, TypeError):
            metrics["roc_auc"] = 0.5
            metrics["pr_auc"] = float(np.mean(y_true_arr))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")

    return metrics
