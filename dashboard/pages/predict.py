"""Customer Prediction page providing structured 19-feature input form and live SHAP inference."""

from __future__ import annotations

from typing import Any, Dict
import streamlit as st

from dashboard.api_client import APIClientError, get_api_client
from dashboard.components.explanations import render_shap_explanation
from dashboard.components.kpi_cards import render_kpi_card
from dashboard.config import ALTERNATIVE_THRESHOLD, DEFAULT_THRESHOLD
from dashboard.state import clear_last_prediction, set_last_prediction
from dashboard.utils.formatting import (
    format_currency,
    format_percentage,
    format_probability,
    format_risk_tier_badge,
)
from dashboard.utils.validation import (
    ALLOWED_CATEGORIES,
    validate_customer_inputs,
    validate_threshold,
)

PRESETS = {
    "High Risk (New Fiber Optic, Month-to-Month)": {
        "customerID": "HIGH-RISK-01",
        "gender": "Female",
        "SeniorCitizen": "Yes",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.80,
        "TotalCharges": 191.60,
    },
    "Low Risk (Loyal Two-Year Contract)": {
        "customerID": "LOYAL-SAFE-02",
        "gender": "Male",
        "SeniorCitizen": "No",
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 65,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 48.50,
        "TotalCharges": 3152.50,
    },
}


def render_predict_page() -> None:
    """Render customer input form, model inference execution, and SHAP explainability."""
    st.markdown("## 🔍 Customer Churn Prediction")
    st.markdown(
        "<div style='color: #64748B; font-size: 0.95rem; margin-top: -10px; margin-bottom: 20px;'>"
        "Enter individual customer demographics, account parameters, and subscribed services to calculate churn risk."
        "</div>",
        unsafe_allow_html=True,
    )

    client = get_api_client()

    # Preset Loader Toolbar
    col_pre, col_clr = st.columns([4, 1])
    with col_pre:
        preset_choice = st.selectbox(
            "Load Sample Customer Profile:",
            options=["Select a template...", *list(PRESETS.keys())],
            key="preset_selector",
        )
    with col_clr:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("Reset Form", use_container_width=True):
            clear_last_prediction()
            st.session_state.pop("preset_data", None)
            st.rerun()

    active_data = PRESETS.get(preset_choice, {}) if preset_choice in PRESETS else {}

    # Form Container
    with st.form("customer_prediction_form"):
        st.markdown("#### A. Customer Identification & Demographics")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            customer_id = st.text_input(
                "Customer ID (Optional)",
                value=active_data.get("customerID", "CUST-7590"),
                help="Identifier for traceability in logs and prediction history.",
            )
        with c2:
            gender = st.selectbox(
                "Gender",
                options=ALLOWED_CATEGORIES["gender"],
                index=ALLOWED_CATEGORIES["gender"].index(active_data.get("gender", "Female")),
            )
        with c3:
            senior_citizen = st.selectbox(
                "Senior Citizen",
                options=ALLOWED_CATEGORIES["SeniorCitizen"],
                index=ALLOWED_CATEGORIES["SeniorCitizen"].index(active_data.get("SeniorCitizen", "No")),
            )
        with c4:
            partner = st.selectbox(
                "Partner",
                options=ALLOWED_CATEGORIES["Partner"],
                index=ALLOWED_CATEGORIES["Partner"].index(active_data.get("Partner", "No")),
            )

        dependents = st.selectbox(
            "Dependents",
            options=ALLOWED_CATEGORIES["Dependents"],
            index=ALLOWED_CATEGORIES["Dependents"].index(active_data.get("Dependents", "No")),
        )

        st.markdown("<hr style='margin: 15px 0;' />", unsafe_allow_html=True)
        st.markdown("#### B. Account & Contract Information")
        c5, c6, c7, c8 = st.columns(4)
        with c5:
            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=120,
                value=int(active_data.get("tenure", 12)),
                help="Number of months customer has stayed with the company.",
            )
        with c6:
            contract = st.selectbox(
                "Contract Type",
                options=ALLOWED_CATEGORIES["Contract"],
                index=ALLOWED_CATEGORIES["Contract"].index(active_data.get("Contract", "Month-to-month")),
            )
        with c7:
            paperless_billing = st.selectbox(
                "Paperless Billing",
                options=ALLOWED_CATEGORIES["PaperlessBilling"],
                index=ALLOWED_CATEGORIES["PaperlessBilling"].index(
                    active_data.get("PaperlessBilling", "Yes")
                ),
            )
        with c8:
            payment_method = st.selectbox(
                "Payment Method",
                options=ALLOWED_CATEGORIES["PaymentMethod"],
                index=ALLOWED_CATEGORIES["PaymentMethod"].index(
                    active_data.get("PaymentMethod", "Electronic check")
                ),
            )

        st.markdown("<hr style='margin: 15px 0;' />", unsafe_allow_html=True)
        st.markdown("#### C. Services & Subscriptions")
        c9, c10, c11 = st.columns(3)
        with c9:
            phone_service = st.selectbox(
                "Phone Service",
                options=ALLOWED_CATEGORIES["PhoneService"],
                index=ALLOWED_CATEGORIES["PhoneService"].index(active_data.get("PhoneService", "Yes")),
            )
            multiple_lines = st.selectbox(
                "Multiple Lines",
                options=ALLOWED_CATEGORIES["MultipleLines"],
                index=ALLOWED_CATEGORIES["MultipleLines"].index(
                    active_data.get("MultipleLines", "No")
                ),
            )
            internet_service = st.selectbox(
                "Internet Service",
                options=ALLOWED_CATEGORIES["InternetService"],
                index=ALLOWED_CATEGORIES["InternetService"].index(
                    active_data.get("InternetService", "Fiber optic")
                ),
            )

        with c10:
            online_security = st.selectbox(
                "Online Security",
                options=ALLOWED_CATEGORIES["OnlineSecurity"],
                index=ALLOWED_CATEGORIES["OnlineSecurity"].index(
                    active_data.get("OnlineSecurity", "No")
                ),
            )
            online_backup = st.selectbox(
                "Online Backup",
                options=ALLOWED_CATEGORIES["OnlineBackup"],
                index=ALLOWED_CATEGORIES["OnlineBackup"].index(
                    active_data.get("OnlineBackup", "No")
                ),
            )
            device_protection = st.selectbox(
                "Device Protection",
                options=ALLOWED_CATEGORIES["DeviceProtection"],
                index=ALLOWED_CATEGORIES["DeviceProtection"].index(
                    active_data.get("DeviceProtection", "No")
                ),
            )

        with c11:
            tech_support = st.selectbox(
                "Tech Support",
                options=ALLOWED_CATEGORIES["TechSupport"],
                index=ALLOWED_CATEGORIES["TechSupport"].index(active_data.get("TechSupport", "No")),
            )
            streaming_tv = st.selectbox(
                "Streaming TV",
                options=ALLOWED_CATEGORIES["StreamingTV"],
                index=ALLOWED_CATEGORIES["StreamingTV"].index(active_data.get("StreamingTV", "No")),
            )
            streaming_movies = st.selectbox(
                "Streaming Movies",
                options=ALLOWED_CATEGORIES["StreamingMovies"],
                index=ALLOWED_CATEGORIES["StreamingMovies"].index(
                    active_data.get("StreamingMovies", "No")
                ),
            )

        st.markdown("<hr style='margin: 15px 0;' />", unsafe_allow_html=True)
        st.markdown("#### D. Billing & Charges")
        c12, c13 = st.columns(2)
        with c12:
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=500.0,
                value=float(active_data.get("MonthlyCharges", 70.35)),
                step=0.5,
                format="%.2f",
            )
        with c13:
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=20000.0,
                value=float(active_data.get("TotalCharges", 840.50)),
                step=1.0,
                format="%.2f",
            )

        st.markdown("<hr style='margin: 15px 0;' />", unsafe_allow_html=True)
        st.markdown("#### E. Operating Threshold & Explainability")
        c14, c15 = st.columns([3, 2])
        with c14:
            threshold_mode = st.radio(
                "Classification Decision Threshold",
                options=[
                    f"Operational Champion Default ({DEFAULT_THRESHOLD:.2f})",
                    f"Balanced Cost Matrix Alternative ({ALTERNATIVE_THRESHOLD:.2f})",
                    "Custom Threshold...",
                ],
                index=0,
                horizontal=True,
            )

            chosen_thresh = DEFAULT_THRESHOLD
            if "Default" in threshold_mode:
                chosen_thresh = DEFAULT_THRESHOLD
            elif "Alternative" in threshold_mode:
                chosen_thresh = ALTERNATIVE_THRESHOLD
            else:
                chosen_thresh = st.slider("Select Custom Threshold", 0.01, 0.99, 0.26, 0.01)

        with c15:
            st.markdown("<div style='height: 25px;'></div>", unsafe_allow_html=True)
            include_explanation = st.checkbox(
                "Generate SHAP Explanation",
                value=True,
                help="Computes signed additive probability shifts for top domain features.",
            )

        submitted = st.form_submit_button("⚡ Run Churn Prediction", type="primary", use_container_width=True)

    # 2. Form Submission Handling
    if submitted:
        raw_dict = {
            "customerID": customer_id,
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        # Validate inputs
        is_valid, validation_errors, cleaned_payload = validate_customer_inputs(raw_dict)
        thresh_valid, thresh_err = validate_threshold(chosen_thresh)

        if not is_valid:
            for err in validation_errors:
                st.error(f"❌ Input Error: {err}")
            return

        if not thresh_valid:
            st.error(f"❌ Threshold Error: {thresh_err}")
            return

        # Execute FastAPI Call
        with st.spinner("Executing model inference and persisting prediction record..."):
            try:
                response = client.predict(
                    customer_features=cleaned_payload,
                    threshold=chosen_thresh,
                    include_explanation=include_explanation,
                )
                set_last_prediction(response)
                st.success("✅ Prediction successfully generated and persisted to database!")
            except APIClientError as api_err:
                st.error(f"⚠️ Inference Error: {api_err.message}")
                return

    # 3. Display Prediction Results (if present in session state)
    last_res = st.session_state.get("last_prediction")
    if last_res:
        st.markdown("<hr style='margin: 30px 0 20px 0; border-color: #CBD5E1;' />", unsafe_allow_html=True)
        st.markdown("### 📊 Prediction Results & Decision Intelligence")

        prob = last_res.get("churn_probability", 0.0)
        pred_label = last_res.get("churn_prediction_label", "Stay")
        risk_tier = last_res.get("risk_tier", "Low Risk")
        thresh = last_res.get("decision_threshold", 0.26)
        pred_id = last_res.get("prediction_id", "—")
        cid_echo = last_res.get("customer_id") or "Unassigned"
        timestamp = last_res.get("timestamp_utc", "—")

        # Outcome Banner
        is_churn = (pred_label == "Churn")
        box_class = "churn" if is_churn else "stay"
        action_text = (
            "🚨 Immediate Retention Action Recommended"
            if is_churn
            else "✅ Standard Account Lifecycle (Low Threat)"
        )

        churn_color = '#991B1B' if is_churn else '#065F46'
        prob_color = '#DC2626' if is_churn else '#059669'
        st.markdown(
            f'<div class="prediction-box {box_class}">'
            f'<div style="display: flex; align-items: center; justify-content: space-between;">'
            f'<div>'
            f'<span style="font-size: 1.6rem; font-weight: 800; color: {churn_color};">'
            f'{pred_label.upper()} PREDICTED'
            f'</span>'
            f'<div style="font-size: 0.9rem; color: #475569; margin-top: 4px;">{action_text}</div>'
            f'</div>'
            f'<div style="text-align: right;">'
            f'<span style="font-size: 2.2rem; font-weight: 800; color: {prob_color};">'
            f'{prob * 100:.2f}%'
            f'</span>'
            f'<div style="font-size: 0.78rem; color: #64748B;">Predicted Churn Probability</div>'
            f'</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Meta KPI Grid
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card(
                title="Customer Profile",
                value=str(cid_echo),
                subtitle="Client Identifier",
            )
        with m2:
            render_kpi_card(
                title="Risk Classification",
                value=risk_tier.split(" ")[0],
                badge=risk_tier,
                badge_color="#DC2626" if "High" in risk_tier else ("#D97706" if "Medium" in risk_tier else "#059669"),
            )
        with m3:
            render_kpi_card(
                title="Decision Threshold",
                value=f"{thresh:.2f}",
                subtitle="Classification cut-off",
            )
        with m4:
            render_kpi_card(
                title="Record ID",
                value=f"{str(pred_id)[:8]}...",
                subtitle="Persisted Database UUID",
            )

        # Local SHAP Attribution
        explanation_data = last_res.get("explanation")
        if explanation_data:
            st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
            render_shap_explanation(
                explanation=explanation_data,
                predicted_probability=prob,
                customer_id=cid_echo,
            )
