"""Customer explanation service with signed original-feature SHAP aggregation."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from app.schemas.prediction import CustomerExplanation, FeatureContribution
from app.services.model_service import ModelService
from churn.explainability.feature_mapping import (
    clean_feature_name,
    get_original_to_encoded_indices,
)

logger = logging.getLogger("churn.api.explanation_service")


class ExplanationService:
    """Service generating individual customer SHAP explanations in probability space."""

    def __init__(self, model_service: ModelService) -> None:
        self.model_service = model_service

    def explain_customer(
        self,
        customer_df: pd.DataFrame,
        predicted_prob: float,
        top_n: int = 5,
        tolerance: float = 1e-4,
    ) -> CustomerExplanation:
        """Compute local probability-space SHAP attribution aggregated to original domain features.

        Parameters
        ----------
        customer_df : pd.DataFrame
            DataFrame with exactly 1 row containing the 19 model features.
        predicted_prob : float
            Model predicted probability for this customer.
        top_n : int
            Number of top positive and negative contributors to isolate (default 5).
        tolerance : float
            Additivity numerical verification tolerance.

        Returns
        -------
        CustomerExplanation
            Pydantic schema containing signed feature attributions and additivity status.
        """
        explainer = self.model_service.get_explainer()
        explanation = explainer.explain(customer_df)

        shap_row = np.asarray(explanation.values)[0]
        base_val = float(
            explanation.base_values[0]
            if hasattr(explanation.base_values, "__len__")
            else explanation.base_values
        )

        # 1. Map 46 encoded features back to 19 original features using indices
        feature_names = explainer.feature_names
        orig_to_indices = get_original_to_encoded_indices(feature_names)

        # 2. Aggregate signed SHAP values per original feature
        aggregated_contributions: List[Tuple[str, str, float]] = []
        for orig_name, indices in orig_to_indices.items():
            # Sum signed contributions across all dummy variables of this original feature
            signed_sum = float(np.sum(shap_row[indices]))

            disp_name = (
                clean_feature_name(f"num__{orig_name}")
                if orig_name in ("tenure", "MonthlyCharges", "TotalCharges")
                else orig_name
            )
            aggregated_contributions.append((orig_name, disp_name, signed_sum))

        # 3. Additivity verification: baseline + sum(aggregated_contributions) ≈ predicted_prob
        total_attrib = sum(item[2] for item in aggregated_contributions)
        reconstructed = base_val + total_attrib
        discrepancy = abs(reconstructed - predicted_prob)
        additivity_passed = bool(discrepancy <= tolerance)

        if not additivity_passed:
            logger.warning(
                f"SHAP additivity discrepancy {discrepancy:.6e} exceeds tolerance {tolerance:.6e}. "
                f"Reconstructed: {reconstructed:.4f}, Predicted: {predicted_prob:.4f}"
            )

        # 4. Separate positive and negative contributors
        positive_items = [
            FeatureContribution(
                feature_name=name,
                display_name=disp,
                contribution=round(val, 5),
                direction="Increases Risk",
            )
            for name, disp, val in aggregated_contributions
            if val > 0
        ]
        positive_items.sort(key=lambda x: x.contribution, reverse=True)

        negative_items = [
            FeatureContribution(
                feature_name=name,
                display_name=disp,
                contribution=round(val, 5),
                direction="Decreases Risk",
            )
            for name, disp, val in aggregated_contributions
            if val < 0
        ]
        negative_items.sort(key=lambda x: x.contribution)  # Most negative first

        return CustomerExplanation(
            baseline_probability=round(base_val, 4),
            predicted_churn_probability=round(predicted_prob, 4),
            positive_contributions=positive_items[:top_n],
            negative_contributions=negative_items[:top_n],
            explanation_scale="probability",
            additivity_verified=additivity_passed,
            disclaimer=(
                "SHAP explanations describe model attribution based on learned patterns and do not "
                "establish causal relationships."
            ),
        )
