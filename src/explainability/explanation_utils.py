"""Forwarding module for explanation_utils."""

from __future__ import annotations

from churn.explainability.explanation_utils import (
    compute_top_tree_interactions,
    plot_dependence,
)

__all__ = [
    "compute_top_tree_interactions",
    "plot_dependence",
]
