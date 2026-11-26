"""Risk Analytics page displaying segment distributions, risk classifications, and temporal trends."""

from __future__ import annotations

from typing import Any, Dict, List
import pandas as pd
import streamlit as st

from dashboard.api_client import APIClientError, get_api_client
from dashboard.components.charts import (
    render_activity_timeline,
    render_churn_donut,
    render_probability_histogram,
    render_risk_tier_bar,
)
from dashboard.components.kpi_cards import render_kpi_card
from dashboard.utils.formatting import format_percentage, format_probability


def render_analytics_page() -> None:
    """Render comprehensive portfolio risk analytics, tier distributions, and segments."""
    st.markdown("## 📈 Portfolio Risk Analytics")
    st.markdown(
        "<div style='color: #64748B; font-size: 0.95rem; margin-top: -10px; margin-bottom: 20px;'>"
        "Segmented analysis of churn risk concentrations, operational risk tiers, and customer behavior trends."
        "</div>",
        unsafe_allow_html=True,
    )

    client = get_api_client()

    # 1. Filters & Scope Controls
    with st.expander("Filter Analytics Sample Scope", expanded=False):
        f1, f2, f3 = st.columns(3)
        with f1:
            tier_filter = st.selectbox(
                "Filter by Operational Risk Tier:",
                options=["All Risk Tiers", "High Risk", "Medium Risk (Actionable Threat)", "Low Risk (Safe / Retained)"],
            )
        with f2:
            pred_filter = st.selectbox(
                "Filter by Classification:",
                options=["All Classifications", "Churn Only", "Stay Only"],
            )
        with f3:
            max_sample = st.slider("Maximum Sample Size (API pagination fetch):", 20, 100, 100, 20)

    # Convert filter selections for API call
    tier_param = None if tier_filter == "All Risk Tiers" else tier_filter
    pred_param = None
    if pred_filter == "Churn Only":
        pred_param = 1
    elif pred_filter == "Stay Only":
        pred_param = 0

    # 2. Fetch Data from Backend
    try:
        data = client.get_predictions(
            page=1,
            page_size=max_sample,
            risk_tier=tier_param,
            churn_prediction=pred_param,
            sort_order="desc",
        )
    except APIClientError as err:
        st.error(f"⚠️ Unable to query prediction records: {err.message}")
        return

    items: List[Dict[str, Any]] = data.get("items", [])
    total_in_db = data.get("total", 0)

    if not items:
        st.info("ℹ️ No historical records found matching the selected filter criteria.")
        return

    # Document analytics scope
    st.caption(
        f"Displaying analytics computed from **{len(items)}** recent prediction records "
        f"(Database total matching filter: **{total_in_db}**)."
    )

    # 3. Compute Metrics
    churn_count = sum(1 for r in items if r.get("churn_prediction") == 1)
    stay_count = len(items) - churn_count
    churn_pct = churn_count / len(items) if items else 0.0

    probs = [r.get("churn_probability", 0.0) for r in items if r.get("churn_probability") is not None]
    mean_prob = sum(probs) / len(probs) if probs else 0.0

    high_count = sum(1 for r in items if r.get("risk_tier") == "High Risk")
    medium_count = sum(1 for r in items if r.get("risk_tier") == "Medium Risk (Actionable Threat)")
    low_count = sum(1 for r in items if r.get("risk_tier") == "Low Risk (Safe / Retained)")

    # 4. KPI Summary Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            title="High-Risk Exposure",
            value=f"{high_count:,}",
            badge=format_percentage(high_count / len(items) if items else 0),
            badge_color="#DC2626",
            subtitle="Prob ≥ 0.60 (Priority Retention)",
        )
    with k2:
        render_kpi_card(
            title="Medium-Risk Threat",
            value=f"{medium_count:,}",
            badge=format_percentage(medium_count / len(items) if items else 0),
            badge_color="#D97706",
            subtitle="Threshold ≤ Prob < 0.60",
        )
    with k3:
        render_kpi_card(
            title="Safe / Retained",
            value=f"{low_count:,}",
            badge=format_percentage(low_count / len(items) if items else 0),
            badge_color="#059669",
            subtitle="Prob < Threshold (Healthy)",
        )
    with k4:
        render_kpi_card(
            title="Average Predicted Risk",
            value=format_percentage(mean_prob, 2),
            subtitle="Portfolio expected churn",
        )

    st.markdown("<hr style='margin: 20px 0; border-color: #E2E8F0;' />", unsafe_allow_html=True)

    # 5. Visualizations Grid
    col_a, col_b = st.columns(2)
    with col_a:
        render_risk_tier_bar(
            risk_counts={
                "High Risk": high_count,
                "Medium Risk (Actionable Threat)": medium_count,
                "Low Risk (Safe / Retained)": low_count,
            },
            title="Distribution by Operational Risk Tier",
        )
    with col_b:
        render_churn_donut(
            churn_count=churn_count,
            stay_count=stay_count,
            title="Binary Prediction Proportions",
        )

    col_c, col_d = st.columns(2)
    with col_c:
        thresh_sample = items[0].get("decision_threshold", 0.26)
        render_probability_histogram(
            probabilities=probs,
            threshold=thresh_sample,
            title="Probability Density & Decision Cut-off",
        )
    with col_d:
        timestamps = [r.get("created_at") for r in items if r.get("created_at")]
        render_activity_timeline(
            timestamps=timestamps,
            title="Temporal Inference Activity Trend (UTC)",
        )

    # 6. Methodological Disclosure
    st.markdown(
        '<div class="disclaimer-box" style="margin-top: 25px;">'
        '<b>Methodological & Aggregation Note:</b> '
        'These risk metrics reflect the distribution of customer profiles evaluated through the API and recorded in PostgreSQL. '
        'Because the API provides paginated access, this view summarizes the retrieved operational sample. '
        'Historical model predictions reflect automated risk estimation and do not represent confirmed customer outcomes.'
        '</div>',
        unsafe_allow_html=True,
    )
