"""Model Information page detailing the champion XGBoost architecture, thresholds, and governance."""

from __future__ import annotations

from typing import Any, Dict
import pandas as pd
import streamlit as st

from dashboard.api_client import (
    APIClientError,
    cached_check_health,
    cached_get_model_info,
)
from dashboard.components.kpi_cards import render_kpi_card
from dashboard.utils.formatting import format_percentage, format_probability

# Verified Phase 6.5 Final Holdout Evaluation Benchmarks
# Source of Truth: reports/phase_6_5_metrics.json and reports/phase_6_5_final_evaluation.md
HOLDOUT_TEST_METRICS = {
    "sample_count": 1057,
    "actual_churners": 281,
    "actual_retained": 776,
    "pr_auc": 0.6730,
    "roc_auc": 0.8442,
    "operating_threshold": 0.26,
    "recall": 0.7865,
    "precision": 0.5152,
    "f1_score": 0.6225,
    "accuracy": 0.7465,
    "specificity": 0.7320,
    "brier_score": 0.1356,
}


def render_model_info_page() -> None:
    """Render technical metadata, feature definitions, metrics, and threshold rationale."""
    st.markdown("## ℹ️ Model Governance & Architecture")
    st.markdown(
        "<div style='color: #64748B; font-size: 0.95rem; margin-top: -10px; margin-bottom: 20px;'>"
        "Technical specifications, feature engineering schema, cross-validation metrics, and decision thresholds."
        "</div>",
        unsafe_allow_html=True,
    )

    # 1. Fetch Model Info & Health Data
    try:
        model_info: Dict[str, Any] = cached_get_model_info()
        health_info: Dict[str, Any] = cached_check_health()
    except APIClientError as err:
        st.error(f"⚠️ Unable to query model metadata from FastAPI gateway: {err.message}")
        return

    # 2. Executive Architecture Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            title="Champion Model",
            value=model_info.get("model_name", "Tuned XGBoost"),
            subtitle=model_info.get("classifier_type", "XGBClassifier"),
        )
    with k2:
        render_kpi_card(
            title="Feature Dimensions",
            value=f"{model_info.get('total_input_features', 19)} Raw",
            subtitle=f"{model_info.get('total_encoded_features', 46)} Encoded Features",
        )
    with k3:
        render_kpi_card(
            title="Operating Threshold",
            value=f"{model_info.get('default_threshold', 0.26):.2f}",
            subtitle=f"Alternative: {model_info.get('alternative_threshold', 0.32):.2f}",
        )
    with k4:
        render_kpi_card(
            title="Baseline Population Risk",
            value=format_percentage(model_info.get("baseline_churn_probability", 0.2740), 2),
            subtitle="Background SHAP expected value",
        )

    st.markdown("<hr style='margin: 25px 0 20px 0; border-color: #E2E8F0;' />", unsafe_allow_html=True)

    # ========================================================================
    # SECTION A: PRODUCTION GATEWAY METADATA (VALIDATION PARTITION)
    # ========================================================================
    st.markdown("### 📊 A. Production Gateway Metadata — Validation Partition")
    st.caption(
        "Dynamically fetched from the operational FastAPI `/model/info` endpoint. "
        "Reflects performance evaluated during hyperparameter tuning on the stratified validation partition (15% of dataset, 1,057 samples, 281 churners)."
    )

    metrics = model_info.get("training_metrics", {})
    val_metrics = metrics.get("validation", metrics)
    operating_metrics = metrics.get("operating_point_0_26", {})

    val_pr_auc = val_metrics.get("pr_auc", 0.6459)
    val_roc_auc = val_metrics.get("roc_auc", 0.8504)
    val_recall = operating_metrics.get("recall", 0.8464)
    val_precision = operating_metrics.get("precision", 0.5119)
    val_threshold = model_info.get("default_threshold", 0.26)

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric(
            "Validation PR-AUC",
            f"{val_pr_auc:.4f}",
            help="Precision-Recall Area Under Curve on validation split (5-Fold CV: 0.6715).",
        )
    with m2:
        st.metric(
            "Validation ROC-AUC",
            f"{val_roc_auc:.4f}",
            help="Receiver Operating Characteristic AUC on validation split (5-Fold CV: 0.8481).",
        )
    with m3:
        st.metric(
            "Operating Threshold",
            f"{val_threshold:.2f}",
            help="Cost-optimized decision threshold frozen for production inference.",
        )
    with m4:
        st.metric(
            "Validation Recall (0.26)",
            format_percentage(val_recall, 2),
            help="Proportion of actual churners flagged at threshold 0.26 (237/281 on validation split).",
        )
    with m5:
        st.metric(
            "Validation Precision (0.26)",
            format_percentage(val_precision, 2),
            help="Proportion of flagged customers who actually churned at threshold 0.26 (237/463 on validation split).",
        )

    st.markdown("<hr style='margin: 25px 0 20px 0; border-color: #E2E8F0;' />", unsafe_allow_html=True)

    # ========================================================================
    # SECTION B: AUDITED FINAL HOLDOUT BENCHMARK (TEST PARTITION)
    # ========================================================================
    st.markdown("### 🎯 B. Audited Final Holdout Benchmark — Test Partition")
    
    st.markdown(
        '<div class="disclaimer-box" style="margin-bottom: 20px;">'
        '<b>🔒 Quarantined Holdout Governance Disclosure:</b><br/>'
        'These metrics represent the official audited evaluation from Phase 6.5 conducted on the 15% quarantined holdout test partition (1,057 samples, 281 actual churners). '
        'The operating threshold of <b>0.26</b> was frozen prior to test evaluation to prevent data leakage and optimization bias. '
        'These metrics are historical audited evaluation results (sourced from <code>reports/phase_6_5_metrics.json</code>) and are <b>not</b> dynamically returned by the operational <code>/model/info</code> gateway endpoint. '
        'The holdout test partition remains strictly quarantined and must never be utilized for hyperparameter tuning or retraining.'
        '</div>',
        unsafe_allow_html=True,
    )

    t1, t2, t3, t4 = st.columns(4)
    with t1:
        st.metric(
            "Test PR-AUC",
            f"{HOLDOUT_TEST_METRICS['pr_auc']:.4f}",
            delta=f"{HOLDOUT_TEST_METRICS['pr_auc'] - val_pr_auc:+.4f} vs Val",
            help="Holdout test precision-recall area under curve (quarantined 1,057 samples).",
        )
    with t2:
        st.metric(
            "Test ROC-AUC",
            f"{HOLDOUT_TEST_METRICS['roc_auc']:.4f}",
            delta=f"{HOLDOUT_TEST_METRICS['roc_auc'] - val_roc_auc:+.4f} vs Val",
            help="Holdout test receiver operating characteristic area under curve.",
        )
    with t3:
        st.metric(
            "Test Recall (0.26)",
            format_percentage(HOLDOUT_TEST_METRICS["recall"], 2),
            delta=f"{(HOLDOUT_TEST_METRICS['recall'] - val_recall) * 100:+.2f}% vs Val",
            help="Holdout test recall: 221 / 281 actual churners captured at threshold 0.26.",
        )
    with t4:
        st.metric(
            "Test Precision (0.26)",
            format_percentage(HOLDOUT_TEST_METRICS["precision"], 2),
            delta=f"{(HOLDOUT_TEST_METRICS['precision'] - val_precision) * 100:+.2f}% vs Val",
            help="Holdout test precision: 221 / 429 flagged accounts confirmed churn.",
        )

    t5, t6, t7 = st.columns(3)
    with t5:
        st.metric(
            "Test F1 Score (0.26)",
            f"{HOLDOUT_TEST_METRICS['f1_score']:.4f}",
            help="Harmonic mean of test precision and recall at operating threshold 0.26.",
        )
    with t6:
        st.metric(
            "Test Accuracy (0.26)",
            format_percentage(HOLDOUT_TEST_METRICS["accuracy"], 2),
            help="Overall test accuracy across both classes (789 / 1,057 correct classifications).",
        )
    with t7:
        st.metric(
            "Test Specificity (0.26)",
            format_percentage(HOLDOUT_TEST_METRICS["specificity"], 2),
            help="True negative rate: 568 / 776 retained customers correctly classified.",
        )

    # Comparative Performance Table
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    comp_df = pd.DataFrame(
        [
            {
                "Metric": "PR-AUC (Primary Imbalanced Metric)",
                "Validation Split (15%)": f"{val_pr_auc:.4f}",
                "Final Holdout Test (15%)": f"{HOLDOUT_TEST_METRICS['pr_auc']:.4f}",
                "Delta (Test - Val)": f"{HOLDOUT_TEST_METRICS['pr_auc'] - val_pr_auc:+.4f}",
                "Status": "✅ Robust Generalization",
            },
            {
                "Metric": "ROC-AUC",
                "Validation Split (15%)": f"{val_roc_auc:.4f}",
                "Final Holdout Test (15%)": f"{HOLDOUT_TEST_METRICS['roc_auc']:.4f}",
                "Delta (Test - Val)": f"{HOLDOUT_TEST_METRICS['roc_auc'] - val_roc_auc:+.4f}",
                "Status": "✅ Well Calibrated",
            },
            {
                "Metric": "Operating Recall (Threshold 0.26)",
                "Validation Split (15%)": format_percentage(val_recall, 2),
                "Final Holdout Test (15%)": format_percentage(HOLDOUT_TEST_METRICS["recall"], 2),
                "Delta (Test - Val)": f"{(HOLDOUT_TEST_METRICS['recall'] - val_recall) * 100:+.2f}%",
                "Status": "✅ High Churn Capture",
            },
            {
                "Metric": "Operating Precision (Threshold 0.26)",
                "Validation Split (15%)": format_percentage(val_precision, 2),
                "Final Holdout Test (15%)": format_percentage(HOLDOUT_TEST_METRICS["precision"], 2),
                "Delta (Test - Val)": f"{(HOLDOUT_TEST_METRICS['precision'] - val_precision) * 100:+.2f}%",
                "Status": "✅ Stable Intervention Quality",
            },
        ]
    )
    st.dataframe(comp_df, hide_index=True, use_container_width=True)

    st.markdown("<hr style='margin: 25px 0 20px 0; border-color: #E2E8F0;' />", unsafe_allow_html=True)

    # ========================================================================
    # SECTION C: ARCHITECTURE, SCHEMA & THRESHOLD RATIONALE
    # ========================================================================
    col_pipe, col_schema = st.columns([1, 2])
    with col_pipe:
        st.markdown("#### Pipeline Architecture")
        steps = model_info.get("pipeline_steps", ["preprocessor", "classifier"])
        for idx, step in enumerate(steps, 1):
            st.markdown(
                f'<div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 10px 14px; margin-bottom: 8px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">'
                f'<span style="font-weight: 700; color: #1E40AF;">Step {idx}:</span>'
                f'<span style="color: #1E293B; font-weight: 600; margin-left: 6px;">{step}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        st.markdown("#### Gateway Service Status")
        st.json(health_info)

    with col_schema:
        st.markdown("#### Feature Engineering Schema (19 Input Features)")
        schema_dict = model_info.get("feature_schema", {})
        num_cols = schema_dict.get("numerical", ["tenure", "MonthlyCharges", "TotalCharges"])
        cat_cols = schema_dict.get("categorical", [])

        st.markdown("**Numerical Features (StandardScaler):**")
        st.write(", ".join([f"`{c}`" for c in num_cols]))

        st.markdown("**Categorical Features (OneHotEncoder - handle_unknown='ignore'):**")
        if cat_cols:
            st.write(", ".join([f"`{c}`" for c in cat_cols]))
        else:
            st.caption("16 demographic, contract, and subscribed service categorical features.")

    # Decision Threshold Engineering Rationale
    st.markdown("<hr style='margin: 25px 0 15px 0; border-color: #E2E8F0;' />", unsafe_allow_html=True)
    st.markdown("#### ⚖️ Decision Threshold Engineering Rationale")
    st.markdown(
        """
        In telecom customer churn, the business cost of an undetected churner (lost recurring contract revenue) substantially outweighs 
        the cost of a proactive retention intervention (e.g. promotional rate, loyalty discount, or dedicated customer success outreach).
        
        - **Champion Operating Threshold (0.26):** Derived via business cost-matrix optimization on validation data. 
          Prioritizes **Recall (78.65% holdout test / 84.64% validation)**, capturing approximately 8 out of every 10 at-risk churners while maintaining over 51% precision (compared to only 53.21% recall at the standard uncalibrated 0.50 threshold).
        - **Balanced Threshold (0.32):** Maximizes balanced F1 score (0.6529) with 79.29% recall and 55.50% precision when retention intervention capacity is budget-constrained.
        """
    )
