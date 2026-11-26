"""Model architectures, training, evaluation, and threshold optimization."""

from __future__ import annotations

from churn.models.evaluate import (
    evaluate_cv,
    evaluate_model_on_split,
    plot_confusion_matrices,
    plot_cv_comparison,
    plot_model_comparison,
    plot_precision_recall_curves,
    plot_roc_curves,
    plot_threshold_curves,
)
from churn.models.metrics import calculate_classification_metrics
from churn.models.model_factory import (
    compute_scale_pos_weight,
    create_pipeline,
    get_candidate_models,
)
from churn.models.threshold_optimizer import evaluate_threshold_grid, optimize_threshold
from churn.models.train import load_and_validate_datasets, run_model_development
from churn.models.tune import tune_all_models, tune_pipeline

__all__ = [
    "calculate_classification_metrics",
    "compute_scale_pos_weight",
    "create_pipeline",
    "get_candidate_models",
    "evaluate_cv",
    "evaluate_model_on_split",
    "evaluate_threshold_grid",
    "optimize_threshold",
    "plot_confusion_matrices",
    "plot_cv_comparison",
    "plot_model_comparison",
    "plot_precision_recall_curves",
    "plot_roc_curves",
    "plot_threshold_curves",
    "tune_pipeline",
    "tune_all_models",
    "load_and_validate_datasets",
    "run_model_development",
]
