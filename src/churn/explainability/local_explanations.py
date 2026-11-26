"""Local customer-level SHAP explanations, waterfall plots, and JSON reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import shap

from churn.explainability.feature_mapping import clean_feature_name


def explain_single_customer(
    customer_raw: pd.Series,
    customer_id: str,
    shap_values_row: np.ndarray,
    base_value: float,
    predicted_probability: float,
    feature_names: Sequence[str],
    transformed_values: np.ndarray,
    threshold: float = 0.26,
    top_n: int = 5,
) -> dict[str, Any]:
    """Build a structured, business-friendly explanation dictionary for a single customer.

    Parameters
    ----------
    customer_raw : pd.Series
        Raw input customer features (19 columns).
    customer_id : str
        Customer identifier.
    shap_values_row : np.ndarray
        1D array of SHAP values for this customer (46 values).
    base_value : float
        Baseline model expected value (churn probability).
    predicted_probability : float
        Model predicted churn probability.
    feature_names : Sequence[str]
        Names of the 46 encoded features.
    transformed_values : np.ndarray
        Transformed feature values for this observation (46 values).
    threshold : float
        Operating decision threshold (default 0.26).
    top_n : int
        Number of positive and negative features to extract (default 5).

    Returns
    -------
    dict[str, Any]
        Structured explanation dictionary.
    """
    predicted_class = int(predicted_probability >= threshold)

    if predicted_probability >= 0.60:
        risk_tier = "High Risk"
    elif predicted_probability >= threshold:
        risk_tier = "Medium Risk (Actionable Churn Threat)"
    else:
        risk_tier = "Low Risk (Safe / Retained)"

    # Create mapping of encoded features to their values and attributions
    feature_data = []
    for idx, name in enumerate(feature_names):
        val_shap = float(shap_values_row[idx])
        val_trans = float(transformed_values[idx])
        display_name = clean_feature_name(name)

        feature_data.append(
            {
                "encoded_feature": name,
                "display_name": display_name,
                "transformed_value": val_trans,
                "shap_contribution": val_shap,
                "direction": "Increases Risk" if val_shap > 0 else "Decreases Risk",
            }
        )

    # Sort positive and negative contributors
    positive_contribs = sorted(
        [f for f in feature_data if f["shap_contribution"] > 0],
        key=lambda x: x["shap_contribution"],
        reverse=True,
    )[:top_n]

    negative_contribs = sorted(
        [f for f in feature_data if f["shap_contribution"] < 0],
        key=lambda x: x["shap_contribution"],
    )[:top_n]

    return {
        "customer_id": str(customer_id),
        "predicted_churn_probability": round(float(predicted_probability), 4),
        "predicted_churn_probability_pct": f"{predicted_probability * 100:.2f}%",
        "baseline_probability": round(float(base_value), 4),
        "decision_threshold": round(float(threshold), 4),
        "predicted_class": predicted_class,
        "predicted_class_label": "Churn" if predicted_class == 1 else "Stay",
        "risk_tier": risk_tier,
        "explanation_scale": "probability",
        "top_positive_churn_contributors": positive_contribs,
        "top_negative_churn_contributors": negative_contribs,
        "raw_customer_profile": {k: str(v) for k, v in customer_raw.to_dict().items()},
        "attribution_methodology": (
            "SHAP TreeExplainer with interventional feature perturbation on training background. "
            "Values represent additive shifts in predicted churn probability."
        ),
        "disclaimer": (
            "SHAP explanations describe model attribution based on learned patterns and do not "
            "establish causal relationships. High attribution indicates strong association with "
            "model output, not necessarily an actionable root cause."
        ),
    }


def plot_customer_waterfall(
    explanation_row: shap.Explanation,
    customer_id: str,
    output_path: Path | str,
    max_display: int = 10,
    threshold: float = 0.26,
) -> Path:
    """Generate and save an individual SHAP waterfall plot."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as err:
        raise ImportError(
            "Matplotlib is required for plot_customer_waterfall(). "
            "Please install matplotlib to use plotting functions."
        ) from err

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Clean display names
    exp_copy = shap.Explanation(
        values=explanation_row.values,
        base_values=explanation_row.base_values,
        data=explanation_row.data,
        feature_names=[clean_feature_name(n) for n in explanation_row.feature_names],
    )

    pred_prob = float(exp_copy.base_values + np.sum(exp_copy.values))

    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(exp_copy, max_display=max_display, show=False)
    plt.title(
        f"Customer Attribution Waterfall: {customer_id}\n"
        f"Predicted Churn Prob: {pred_prob:.1%} (Threshold: {threshold:.2f})",
        fontsize=11,
        fontweight="bold",
        pad=15,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close("all")
    return output_path


def plot_customer_force(
    explanation_row: shap.Explanation,
    customer_id: str,
    output_path: Path | str,
) -> Path:
    """Generate and save an individual SHAP force plot using matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as err:
        raise ImportError(
            "Matplotlib is required for plot_customer_force(). "
            "Please install matplotlib to use plotting functions."
        ) from err

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    clean_names = [clean_feature_name(n) for n in explanation_row.feature_names]

    plt.figure(figsize=(14, 3))
    shap.force_plot(
        float(explanation_row.base_values),
        explanation_row.values,
        feature_names=clean_names,
        matplotlib=True,
        show=False,
    )
    plt.title(
        f"SHAP Force Plot: Customer {customer_id}",
        fontsize=11,
        fontweight="bold",
        pad=20,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close("all")
    return output_path


def explain_representative_cohort(
    explainer_obj: Any,
    X_val_raw: pd.DataFrame,
    ids_val: pd.Series | Sequence[str],
    output_json_path: Path | str,
    waterfall_dir: Path | str,
    force_dir: Path | str,
    threshold: float = 0.26,
) -> dict[str, Any]:
    """Select high-, medium-, and low-risk representative customers and generate reports."""
    try:
        import matplotlib
    except ImportError as err:
        raise ImportError(
            "Matplotlib is required for explain_representative_cohort(). "
            "Please install matplotlib to use plotting functions."
        ) from err

    output_json_path = Path(output_json_path)
    waterfall_dir = Path(waterfall_dir)
    force_dir = Path(force_dir)
    waterfall_dir.mkdir(parents=True, exist_ok=True)
    force_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compute probabilities and explanation
    explanation = explainer_obj.explain(X_val_raw)
    X_trans = explainer_obj.transform_features(X_val_raw)
    probs = explainer_obj.classifier.predict_proba(X_trans)[:, 1]

    ids_series = pd.Series(ids_val).reset_index(drop=True)
    df_eval = pd.DataFrame(
        {
            "customer_id": ids_series,
            "churn_prob": probs,
            "orig_idx": np.arange(len(probs)),
        }
    )

    # Select representative cases
    # High risk: highest probability
    high_idx = int(df_eval.sort_values(by="churn_prob", ascending=False).iloc[0]["orig_idx"])
    # Low risk: lowest probability
    low_idx = int(df_eval.sort_values(by="churn_prob", ascending=True).iloc[0]["orig_idx"])
    # Medium risk: closest to threshold 0.26
    df_eval["dist_to_thresh"] = (df_eval["churn_prob"] - threshold).abs()
    med_idx = int(df_eval.sort_values(by="dist_to_thresh").iloc[0]["orig_idx"])

    representatives = [
        ("high_risk", high_idx),
        ("medium_risk", med_idx),
        ("low_risk", low_idx),
    ]

    cohort_explanations: dict[str, Any] = {}

    for label, row_idx in representatives:
        cust_id = str(df_eval.loc[row_idx, "customer_id"])
        prob = float(probs[row_idx])
        base_val = (
            float(explanation.base_values[row_idx])
            if hasattr(explanation.base_values, "__len__")
            else float(explanation.base_values)
        )
        shap_row = explanation.values[row_idx]
        trans_row = X_trans[row_idx]
        cust_raw = X_val_raw.iloc[row_idx]

        # Generate structured dictionary
        single_expl = explain_single_customer(
            customer_raw=cust_raw,
            customer_id=cust_id,
            shap_values_row=shap_row,
            base_value=base_val,
            predicted_probability=prob,
            feature_names=explainer_obj.feature_names,
            transformed_values=trans_row,
            threshold=threshold,
        )
        cohort_explanations[label] = single_expl

        # Generate plots
        single_exp_obj = explanation[row_idx]
        waterfall_path = waterfall_dir / f"customer_{label}_{cust_id}_waterfall.png"
        force_path = force_dir / f"customer_{label}_{cust_id}_force.png"

        plot_customer_waterfall(
            single_exp_obj,
            customer_id=cust_id,
            output_path=waterfall_path,
            threshold=threshold,
        )
        plot_customer_force(
            single_exp_obj,
            customer_id=cust_id,
            output_path=force_path,
        )

    # Save to JSON
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(cohort_explanations, f, indent=2)

    return cohort_explanations
