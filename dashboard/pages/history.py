"""Prediction History page with paginated log, multi-parameter filtering, and customer audit trails."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import streamlit as st

from dashboard.api_client import APIClientError, get_api_client
from dashboard.components.explanations import render_shap_explanation
from dashboard.components.tables import render_predictions_table
from dashboard.state import set_customer_lookup_id, set_selected_prediction_id
from dashboard.utils.formatting import (
    format_datetime,
    format_percentage,
    format_probability,
    format_risk_tier_badge,
)


def render_history_page() -> None:
    """Render historical prediction search, customer timeline tracking, and SHAP drilldown."""
    st.markdown("## 🕒 Prediction History & Audit Trail")
    st.markdown(
        "<div style='color: #64748B; font-size: 0.95rem; margin-top: -10px; margin-bottom: 20px;'>"
        "Search, filter, and inspect past customer churn evaluations recorded in PostgreSQL."
        "</div>",
        unsafe_allow_html=True,
    )

    client = get_api_client()

    # Tabbed Views: Global Prediction Log vs Customer-Specific History
    tab_log, tab_customer = st.tabs(["📋 Global Prediction Log", "👤 Customer Timeline Audit"])

    # ========================================================================
    # TAB 1: Global Prediction Log
    # ========================================================================
    with tab_log:
        # Multi-parameter Search & Filter Bar
        with st.expander("Filter & Search Predictions", expanded=True):
            f1, f2, f3, f4 = st.columns(4)
            with f1:
                search_cid = st.text_input("Customer ID Filter", value="", placeholder="e.g. 7590-VHVEG")
            with f2:
                filter_pred = st.selectbox(
                    "Prediction Label",
                    options=["All", "Churn (1)", "Stay (0)"],
                )
            with f3:
                filter_tier = st.selectbox(
                    "Risk Tier",
                    options=["All", "High Risk", "Medium Risk (Actionable Threat)", "Low Risk (Safe / Retained)"],
                )
            with f4:
                sort_order = st.selectbox("Sort Order", options=["Newest First (desc)", "Oldest First (asc)"])

            f5, f6 = st.columns([1, 1])
            with f5:
                page_size = st.selectbox("Page Size", options=[10, 20, 50], index=1)
            with f6:
                current_page = st.number_input("Page Number", min_value=1, value=1, step=1)

        # Map filters to API parameters
        cid_param = search_cid.strip() if search_cid.strip() else None
        pred_param = None
        if "Churn" in filter_pred:
            pred_param = 1
        elif "Stay" in filter_pred:
            pred_param = 0

        tier_param = None if filter_tier == "All" else filter_tier
        order_param = "asc" if "Oldest" in sort_order else "desc"

        # Fetch Paginated Records
        try:
            resp = client.get_predictions(
                page=current_page,
                page_size=page_size,
                customer_id=cid_param,
                churn_prediction=pred_param,
                risk_tier=tier_param,
                sort_order=order_param,
            )
        except APIClientError as err:
            st.error(f"⚠️ Error querying predictions: {err.message}")
            return

        total_items = resp.get("total", 0)
        total_pages = resp.get("total_pages", 0)
        items: List[Dict[str, Any]] = resp.get("items", [])

        st.caption(
            f"Showing **Page {current_page} of {max(1, total_pages)}** — "
            f"Total matching records: **{total_items}**"
        )

        selected_id = render_predictions_table(
            items=items,
            show_details_selector=True,
            key_prefix="global_hist",
        )

        # Inspect Record Detail & Stored SHAP
        target_id = selected_id or st.session_state.get("selected_prediction_id")
        if target_id:
            st.markdown("<hr style='margin: 25px 0 15px 0;' />", unsafe_allow_html=True)
            st.markdown(f"### 🔍 Detailed Record Inspection: `{target_id}`")
            try:
                rec_detail = client.get_prediction_by_id(target_id)
                if rec_detail:
                    r1, r2, r3, r4 = st.columns(4)
                    with r1:
                        st.metric("Customer ID", rec_detail.get("customer_id") or "Unassigned")
                    with r2:
                        st.metric(
                            "Churn Probability",
                            format_percentage(rec_detail.get("churn_probability"), 2),
                        )
                    with r3:
                        st.metric("Risk Classification", rec_detail.get("risk_tier", "—"))
                    with r4:
                        st.metric("Decision Threshold", f"{rec_detail.get('decision_threshold', 0.26):.2f}")

                    # Render Stored SHAP Explanation
                    explanation_data = rec_detail.get("explanation")
                    if explanation_data:
                        render_shap_explanation(
                            explanation=explanation_data,
                            predicted_probability=rec_detail.get("churn_probability"),
                            customer_id=rec_detail.get("customer_id"),
                        )
                    else:
                        st.info("ℹ️ No SHAP explanation payload was recorded for this prediction.")

                    with st.expander("Raw Database Record Payload", expanded=False):
                        st.json(rec_detail)

            except APIClientError as detail_err:
                st.error(f"⚠️ Could not load record details: {detail_err.message}")

    # ========================================================================
    # TAB 2: Customer Timeline Audit
    # ========================================================================
    with tab_customer:
        st.markdown("#### Search Customer Prediction History")
        st.markdown(
            "Retrieve the complete chronological history of evaluations performed for a specific customer ID."
        )

        c_col1, c_col2 = st.columns([3, 1])
        with c_col1:
            target_cid = st.text_input(
                "Enter Customer ID:",
                value=st.session_state.get("customer_lookup_id", ""),
                placeholder="e.g. 7590-VHVEG",
                key="timeline_cid_input",
            )
        with c_col2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            lookup_btn = st.button("Search History ➔", type="primary", use_container_width=True)

        if lookup_btn or target_cid:
            if not target_cid.strip():
                st.warning("Please enter a valid customer ID to retrieve history.")
            else:
                set_customer_lookup_id(target_cid.strip())
                try:
                    cust_resp = client.get_customer_predictions(
                        customer_id=target_cid.strip(),
                        page=1,
                        page_size=50,
                    )
                    cust_items = cust_resp.get("items", [])
                    cust_total = cust_resp.get("total", 0)

                    if not cust_items:
                        st.info(f"No historical records found for customer ID `{target_cid.strip()}`.")
                    else:
                        st.success(
                            f"Found **{cust_total}** historical prediction(s) for customer `{target_cid.strip()}`."
                        )

                        # Render customer table
                        cust_selected_id = render_predictions_table(
                            items=cust_items,
                            show_details_selector=True,
                            key_prefix="cust_timeline",
                        )

                        if cust_selected_id:
                            try:
                                sel_rec = client.get_prediction_by_id(cust_selected_id)
                                if sel_rec and sel_rec.get("explanation"):
                                    st.markdown("<hr style='margin: 20px 0;' />", unsafe_allow_html=True)
                                    render_shap_explanation(
                                        explanation=sel_rec.get("explanation"),
                                        predicted_probability=sel_rec.get("churn_probability"),
                                        customer_id=target_cid.strip(),
                                    )
                            except Exception:
                                pass

                except APIClientError as cust_err:
                    st.error(f"⚠️ Failed to retrieve customer history: {cust_err.message}")

    # Footnote
    st.markdown(
        '<div class="disclaimer-box" style="margin-top: 25px;">'
        '<b>Historical Records Note:</b> '
        'All logged records represent past automated inference requests processed by the champion XGBoost model. '
        'Predictions reflect risk evaluations at the moment of request and do not constitute actual observed customer churn events.'
        '</div>',
        unsafe_allow_html=True,
    )
