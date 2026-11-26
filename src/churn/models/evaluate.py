"""Cross-validation, validation evaluation, and diagnostic visualization generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from churn.logger import get_logger
from churn.models.metrics import calculate_classification_metrics

logger = get_logger(__name__)


def evaluate_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, float]:
    """Execute stratified k-fold cross-validation on the complete pipeline.

    Computes mean and standard deviation for PR-AUC, ROC-AUC, F1, Recall, Precision, Accuracy.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "accuracy": "accuracy",
    }

    scores = cross_validate(
        pipeline,
        X_train,
        np.asarray(y_train).ravel(),
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False,
    )

    result: dict[str, float] = {}
    for metric_name in scoring:
        key = f"test_{metric_name}"
        vals = scores[key]
        result[f"cv_{metric_name}_mean"] = round(float(np.mean(vals)), 4)
        result[f"cv_{metric_name}_std"] = round(float(np.std(vals)), 4)

    return result


def evaluate_model_on_split(
    fitted_pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    threshold: float = 0.50,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Evaluate a fitted pipeline on a given partition (e.g. validation).

    Returns
    -------
    tuple
        (metrics_dict, y_pred, y_prob)
    """
    y_arr = np.asarray(y).ravel()

    # Get positive class probability
    if hasattr(fitted_pipeline, "predict_proba"):
        probs = fitted_pipeline.predict_proba(X)
        if probs.shape[1] == 2:
            y_prob = probs[:, 1]
        else:
            y_prob = np.zeros(len(X))
    elif hasattr(fitted_pipeline, "decision_function"):
        df = fitted_pipeline.decision_function(X)
        y_prob = 1.0 / (1.0 + np.exp(-df))
    else:
        y_prob = np.zeros(len(X))

    y_pred = (y_prob >= threshold).astype(int)
    metrics = calculate_classification_metrics(y_arr, y_pred, y_prob)
    return metrics, y_pred, y_prob


# ==============================================================================
# Visualization Functions
# ==============================================================================


def plot_model_comparison(
    results_df: pd.DataFrame,
    save_path: Path,
) -> Path:
    """Generate grouped bar chart comparing models across validation metrics."""
    metrics_to_plot = ["val_pr_auc", "val_roc_auc", "val_f1", "val_recall", "val_precision"]
    present = [m for m in metrics_to_plot if m in results_df.columns]
    plot_df = results_df[["model_name"] + present].copy()
    plot_df = plot_df.melt(id_vars=["model_name"], var_name="Metric", value_name="Score")
    plot_df["Metric"] = plot_df["Metric"].str.replace("val_", "").str.upper()

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=plot_df, x="model_name", y="Score", hue="Metric", ax=ax, palette="deep")
    ax.set_title("Validation Metrics Comparison Across Models", fontsize=14, pad=12)
    ax.set_xlabel("Model Architecture", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.05)
    plt.xticks(rotation=25, ha="right")
    ax.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_cv_comparison(
    cv_df: pd.DataFrame,
    save_path: Path,
) -> Path:
    """Generate bar chart of 5-fold CV PR-AUC and ROC-AUC with standard deviation error bars."""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(cv_df))
    width = 0.35

    ax.bar(
        x - width / 2,
        cv_df["cv_pr_auc_mean"],
        width,
        yerr=cv_df["cv_pr_auc_std"],
        capsize=4,
        label="CV PR-AUC",
        color="#DD8452",
        alpha=0.9,
    )
    ax.bar(
        x + width / 2,
        cv_df["cv_roc_auc_mean"],
        width,
        yerr=cv_df["cv_roc_auc_std"],
        capsize=4,
        label="CV ROC-AUC",
        color="#4C72B0",
        alpha=0.9,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(cv_df["model_name"], rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Cross-Validation Score (Mean ± Std)", fontsize=11)
    ax.set_title("5-Fold Cross-Validation Performance (PR-AUC vs ROC-AUC)", fontsize=13, pad=12)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="lower right")
    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_roc_curves(
    model_probs: dict[str, np.ndarray],
    y_true: pd.Series | np.ndarray,
    save_path: Path,
) -> Path:
    """Plot overlaid ROC curves for all models."""
    y_arr = np.asarray(y_true).ravel()
    fig, ax = plt.subplots(figsize=(8, 6.5))

    for name, probs in model_probs.items():
        if len(np.unique(probs)) <= 1:
            continue
        fpr, tpr, _ = roc_curve(y_arr, probs)
        score = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC = {score:.3f})")

    ax.plot([0, 1], [0, 1], color="grey", lw=1.2, linestyle="--", label="No Skill (0.50)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.set_title("Receiver Operating Characteristic (ROC) Curves", fontsize=13, pad=10)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_precision_recall_curves(
    model_probs: dict[str, np.ndarray],
    y_true: pd.Series | np.ndarray,
    save_path: Path,
) -> Path:
    """Plot overlaid Precision-Recall curves for all candidate models."""
    y_arr = np.asarray(y_true).ravel()
    baseline_ap = float(np.mean(y_arr))

    fig, ax = plt.subplots(figsize=(8, 6.5))
    for name, probs in model_probs.items():
        if len(np.unique(probs)) <= 1:
            continue
        prec, rec, _ = precision_recall_curve(y_arr, probs)
        ap_score = auc(rec, prec)
        ax.plot(rec, prec, lw=1.8, label=f"{name} (PR-AUC = {ap_score:.3f})")

    ax.axhline(
        baseline_ap,
        color="grey",
        linestyle="--",
        lw=1.2,
        label=f"No Skill Baseline ({baseline_ap:.3f})",
    )
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title("Precision-Recall (PR) Curves", fontsize=13, pad=10)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_confusion_matrices(
    model_preds: dict[str, np.ndarray],
    y_true: pd.Series | np.ndarray,
    save_path: Path,
) -> Path:
    """Plot side-by-side confusion matrix heatmaps for key models."""
    y_arr = np.asarray(y_true).ravel()
    n_models = len(model_preds)
    cols = min(3, n_models)
    rows = int(np.ceil(n_models / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4 * rows))
    if n_models == 1:
        axes = np.array([axes])
    axes = np.asarray(axes).ravel()

    for idx, (name, pred) in enumerate(model_preds.items()):
        ax = axes[idx]
        cm = confusion_matrix(y_arr, pred, labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Stayed (0)", "Churned (1)"],
            yticklabels=["Stayed (0)", "Churned (1)"],
        )
        ax.set_title(name, fontsize=11, pad=8)
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("True Label", fontsize=10)

    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_threshold_curves(
    threshold_table: pd.DataFrame,
    recommended_threshold: float,
    save_path: Path,
) -> Path:
    """Plot Precision, Recall, and F1 across decision thresholds with recommended threshold."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(threshold_table["threshold"], threshold_table["precision"], label="Precision", color="#4C72B0", lw=2)
    ax.plot(threshold_table["threshold"], threshold_table["recall"], label="Recall", color="#55A868", lw=2)
    ax.plot(threshold_table["threshold"], threshold_table["f1"], label="F1-score", color="#DD8452", lw=2)

    ax.axvline(
        0.50,
        color="grey",
        linestyle=":",
        lw=1.5,
        label="Default (0.50)",
    )
    ax.axvline(
        recommended_threshold,
        color="#C44E52",
        linestyle="--",
        lw=2,
        label=f"Recommended ({recommended_threshold:.2f})",
    )

    ax.set_xlim([0.1, 0.9])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Decision Threshold", fontsize=11)
    ax.set_ylabel("Metric Value", fontsize=11)
    ax.set_title("Decision Threshold Trade-offs on Validation Set", fontsize=13, pad=10)
    ax.legend(loc="center right", fontsize=10)
    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
