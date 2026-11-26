"""Executive Overview page displaying macro KPI metrics and summary distributions."""

from __future__ import annotations

from typing import Any, Dict, List
import streamlit as st

from dashboard.api_client import APIClientError, get_api_client
from dashboard.components.charts import (
    render_activity_timeline,
    render_churn_donut,
    render_probability_histogram,
    render_risk_tier_bar,
)
from dashboard.components.kpi_cards import render_kpi_card
from dashboard.components.tables import render_predictions_table
from dashboard.state import PAGE_PREDICT, set_page, set_selected_prediction_id
from dashboard.utils.formatting import format_percentage, format_probability


def render_overview_page() -> None:
    """Render the executive KPI dashboard and high-level portfolio distributions."""
    st.markdown("## 📊 Executive Overview")
    st.markdown(
        "<div style='color: #64748B; font-size: 0.95rem; margin-top: -10px; margin-bottom: 20px;'>"
        "High-level portfolio churn exposure, risk classifications, and operational volume."
        "</div>",
        unsafe_allow_html=True,
    )

    client = get_api_client()

    # 1. Fetch recent prediction records from backend
    try:
        # Request up to 100 recent records for statistical distribution visualization
        predictions_resp = client.get_predictions(page=1, page_size=100, sort_order="desc")
    except APIClientError as err:
        st.error(f"⚠️ Unable to retrieve prediction records from backend: {err.message}")
        st.info("Ensure the FastAPI backend is running via `python -m uvicorn app.main:app --port 8000`.")
        return

    total_records = predictions_resp.get("total", 0)
    items: List[Dict[str, Any]] = predictions_resp.get("items", [])

    if total_records == 0 or not items:
        st.info("ℹ️ No historical predictions found in the database.")
        st.markdown(
            "Head over to the **Customer Prediction** page to evaluate customer profiles and generate predictions."
        )
        if st.button("Go to Customer Prediction ➔", type="primary"):
            set_page(PAGE_PREDICT)
            st.rerun()
        return

    # 2. Compute Aggregates from Available Sample
    # Note: Clearly documenting that percentages are derived from the query sample/database
    sample_size = len(items)
    churn_count = sum(1 for r in items if r.get("churn_prediction") == 1)
    stay_count = sample_size - churn_count
    churn_rate = churn_count / sample_size if sample_size > 0 else 0.0

    probs = [r.get("churn_probability", 0.0) for r in items if r.get("churn_probability") is not None]
    avg_prob = sum(probs) / len(probs) if probs else 0.0

    risk_counts = {
        "High Risk": sum(1 for r in items if r.get("risk_tier") == "High Risk"),
        "Medium Risk (Actionable Threat)": sum(
            1 for r in items if r.get("risk_tier") == "Medium Risk (Actionable Threat)"
        ),
        "Low Risk (Safe / Retained)": sum(
            1 for r in items if r.get("risk_tier") == "Low Risk (Safe / Retained)"
        ),
    }

    # 3. KPI Metrics Grid (Row 1)
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card(
            title="Total Predictions",
            value=f"{total_records:,}",
            subtitle=f"Sample window: {sample_size} records",
        )
    with k2:
        render_kpi_card(
            title="Predicted Churn",
            value=f"{churn_count:,}",
            badge=format_percentage(churn_rate),
            badge_color="#DC2626",
            subtitle=f"In sample ({churn_count}/{sample_size})" if total_records > sample_size else "Flagged for retention",
        )
    with k3:
        render_kpi_card(
            title="Predicted Retained",
            value=f"{stay_count:,}",
            badge=format_percentage(1.0 - churn_rate),
            badge_color="#059669",
            subtitle=f"In sample ({stay_count}/{sample_size})" if total_records > sample_size else "Safe / Low churn threat",
        )
    with k4:
        render_kpi_card(
            title="Avg Churn Risk",
            value=format_percentage(avg_prob, 1),
            subtitle=f"Mean prob: {avg_prob:.4f}",
        )
    with k5:
        render_kpi_card(
            title="High-Risk Customers",
            value=f"{risk_counts['High Risk']:,}",
            badge="Immediate Threat",
            badge_color="#DC2626",
            subtitle="Risk prob ≥ 60%",
        )

    st.caption(
        f"ℹ️ **Analytics Disclosure:** Summary metrics and distributions reflect the **{sample_size}** most recent "
        f"model predictions (Database total: **{total_records}**). Predicted Churn represents algorithmic risk "
        f"classification at operating threshold 0.26, not confirmed account termination."
    )

    st.markdown("<hr style='margin: 20px 0; border-color: #E2E8F0;' />", unsafe_allow_html=True)

    # 4. Distribution Visualizations (Row 2)
    c1, c2 = st.columns(2)
    with c1:
        render_churn_donut(
            churn_count=churn_count,
            stay_count=stay_count,
            title="Predicted Churn vs Retained Proportion",
        )
    with c2:
        render_risk_tier_bar(
            risk_counts=risk_counts,
            title="Operational Risk Classification",
        )

    # 5. Probability Histogram & Activity Timeline (Row 3)
    c3, c4 = st.columns(2)
    with c3:
        render_probability_histogram(
            probabilities=probs,
            threshold=items[0].get("decision_threshold", 0.26) if items else 0.26,
            title="Model Output Probability Distribution",
        )
    with c4:
        timestamps = [r.get("created_at") for r in items if r.get("created_at")]
        render_activity_timeline(
            timestamps=timestamps,
            title="Inference Frequency Over Time (UTC)",
        )

    st.markdown("<hr style='margin: 25px 0 15px 0; border-color: #E2E8F0;' />", unsafe_allow_html=True)

    # 6. Recent Predictions Table
    st.markdown("### 📋 Recent Customer Predictions")
    selected_id = render_predictions_table(
        items[:15],
        show_details_selector=True,
        key_prefix="overview_recent",
    )

    if selected_id:
        set_selected_prediction_id(selected_id)
        st.success(f"Selected Record `{selected_id}`. Opening record detail...")
        # Inspect record detail
        try:
            record_detail = client.get_prediction_by_id(selected_id)
            if record_detail:
                with st.expander(f"Record Details: {selected_id}", expanded=True):
                    st.json(record_detail)
        except Exception as e:
            st.error(f"Failed to load details: {e}")
