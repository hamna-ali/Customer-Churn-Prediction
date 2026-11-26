"""Decision threshold exploration and optimization on validation probabilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


def evaluate_threshold_grid(
    y_true: pd.Series | np.ndarray,
    y_prob: pd.Series | np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate classification metrics across a grid of decision thresholds.

    Parameters
    ----------
    y_true : pd.Series or np.ndarray
        Ground truth binary labels (0 or 1).
    y_prob : pd.Series or np.ndarray
        Predicted probabilities for the positive class (class 1).
    thresholds : np.ndarray, optional
        Array of candidate threshold values. Defaults to np.arange(0.10, 0.91, 0.02).

    Returns
    -------
    pd.DataFrame
        Table indexed by threshold with precision, recall, f1, tn, fp, fn, tp.
    """
    y_true_arr = np.asarray(y_true).ravel()
    y_prob_arr = np.asarray(y_prob).ravel()

    if thresholds is None:
        thresholds = np.arange(0.10, 0.91, 0.02)

    rows: list[dict[str, Any]] = []
    for th in thresholds:
        th_val = round(float(th), 4)
        y_pred = (y_prob_arr >= th_val).astype(int)

        cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        prec = float(precision_score(y_true_arr, y_pred, zero_division=0))
        rec = float(recall_score(y_true_arr, y_pred, zero_division=0))
        f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))

        rows.append(
            {
                "threshold": th_val,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "predicted_positives": int(tp + fp),
            }
        )

    return pd.DataFrame(rows)


def optimize_threshold(
    y_true: pd.Series | np.ndarray,
    y_prob: pd.Series | np.ndarray,
    min_precision: float = 0.50,
    thresholds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Identify optimal decision thresholds based on F1 and constrained recall criteria.

    Parameters
    ----------
    y_true : pd.Series or np.ndarray
        Ground truth binary labels (0 or 1).
    y_prob : pd.Series or np.ndarray
        Predicted probabilities for class 1.
    min_precision : float, default=0.50
        Minimum precision requirement for the constrained recall optimization.
    thresholds : np.ndarray, optional
        Array of candidate threshold values.

    Returns
    -------
    dict[str, Any]
        Dictionary with:
        - "threshold_table": pd.DataFrame
        - "best_f1": dict summary for max F1 threshold
        - "constrained_recall": dict summary for max recall with precision >= min_precision
        - "default_0_5": dict summary for default 0.50 threshold
        - "recommended_threshold": float
        - "recommendation_reason": str
    """
    table = evaluate_threshold_grid(y_true, y_prob, thresholds=thresholds)

    # A. Threshold maximizing F1
    best_f1_idx = table["f1"].idxmax()
    best_f1_row = table.loc[best_f1_idx].to_dict()

    # B. Threshold maximizing recall subject to precision >= min_precision
    qualified = table[table["precision"] >= min_precision]
    if not qualified.empty:
        # Among precision >= min_precision, pick maximum recall (break ties with highest F1)
        constrained_idx = qualified.sort_values(
            by=["recall", "f1"], ascending=[False, False]
        ).index[0]
        constrained_row: dict[str, Any] | None = table.loc[constrained_idx].to_dict()
    else:
        constrained_row = None

    # C. Default threshold of 0.50 (nearest to 0.50)
    idx_default = (table["threshold"] - 0.50).abs().idxmin()
    default_row = table.loc[idx_default].to_dict()

    # Provisional recommendation logic
    # If the constrained threshold achieves significantly higher recall without severe precision drops,
    # or max F1 balances both, select the max F1 or constrained threshold.
    if constrained_row is not None and constrained_row["recall"] > best_f1_row["recall"] + 0.05:
        recommended = float(constrained_row["threshold"])
        reason = (
            f"Threshold {recommended:.2f} satisfies precision >= {min_precision:.2f} "
            f"while maximizing churn recall at {constrained_row['recall']:.2%} "
            f"(compared to {default_row['recall']:.2%} at default 0.50 threshold)."
        )
    else:
        recommended = float(best_f1_row["threshold"])
        reason = (
            f"Threshold {recommended:.2f} maximizes balanced F1-score at {best_f1_row['f1']:.4f} "
            f"(Precision: {best_f1_row['precision']:.2%}, Recall: {best_f1_row['recall']:.2%})."
        )

    return {
        "threshold_table": table,
        "best_f1": best_f1_row,
        "constrained_recall": constrained_row,
        "default_0_5": default_row,
        "recommended_threshold": recommended,
        "recommendation_reason": reason,
    }
