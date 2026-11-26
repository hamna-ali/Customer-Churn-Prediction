"""Explainability and SHAP attribution module for Customer Churn Prediction."""

from __future__ import annotations

import importlib
from typing import Any

from churn.explainability.feature_mapping import (
    ORIGINAL_FEATURE_NAMES,
    aggregate_shap_by_original_feature,
    clean_feature_name,
    compute_encoded_feature_importance,
    get_encoded_to_original_mapping,
    get_original_to_encoded_indices,
)

_LAZY_EXPORTS: dict[str, str] = {
    "ChurnSHAPExplainer": "churn.explainability.shap_explainer",
    "compute_top_tree_interactions": "churn.explainability.explanation_utils",
    "plot_dependence": "churn.explainability.explanation_utils",
    "generate_global_importance_reports": "churn.explainability.global_explanations",
    "plot_aggregated_importance": "churn.explainability.global_explanations",
    "plot_beeswarm": "churn.explainability.global_explanations",
    "plot_feature_contribution_distributions": "churn.explainability.global_explanations",
    "plot_global_importance": "churn.explainability.global_explanations",
    "explain_representative_cohort": "churn.explainability.local_explanations",
    "explain_single_customer": "churn.explainability.local_explanations",
    "plot_customer_force": "churn.explainability.local_explanations",
    "plot_customer_waterfall": "churn.explainability.local_explanations",
}

__all__ = [
    "ORIGINAL_FEATURE_NAMES",
    "ChurnSHAPExplainer",
    "aggregate_shap_by_original_feature",
    "clean_feature_name",
    "compute_encoded_feature_importance",
    "compute_top_tree_interactions",
    "explain_representative_cohort",
    "explain_single_customer",
    "generate_global_importance_reports",
    "get_encoded_to_original_mapping",
    "get_original_to_encoded_indices",
    "plot_aggregated_importance",
    "plot_beeswarm",
    "plot_customer_force",
    "plot_customer_waterfall",
    "plot_dependence",
    "plot_feature_contribution_distributions",
    "plot_global_importance",
]


def __getattr__(name: str) -> Any:
    """Lazily load explainers, visualization, and utilities upon first access (PEP 562)."""
    if name in _LAZY_EXPORTS:
        module = importlib.import_module(_LAZY_EXPORTS[name])
        attr = getattr(module, name)
        globals()[name] = attr
        return attr
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> list[str]:
    """Return module attribute list including lazy exports for discovery and auto-completion."""
    return sorted(list(globals().keys()) + list(_LAZY_EXPORTS.keys()))
