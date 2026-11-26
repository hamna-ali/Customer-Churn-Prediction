"""Forwarding module for feature_mapping."""

from __future__ import annotations

from churn.explainability.feature_mapping import (
    ORIGINAL_FEATURE_NAMES,
    aggregate_shap_by_original_feature,
    clean_feature_name,
    compute_encoded_feature_importance,
    get_encoded_to_original_mapping,
    get_original_to_encoded_indices,
)

__all__ = [
    "ORIGINAL_FEATURE_NAMES",
    "aggregate_shap_by_original_feature",
    "clean_feature_name",
    "compute_encoded_feature_importance",
    "get_encoded_to_original_mapping",
    "get_original_to_encoded_indices",
]
