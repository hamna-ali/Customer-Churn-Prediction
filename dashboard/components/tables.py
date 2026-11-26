"""Data table and list view components for predictions history."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import pandas as pd
import streamlit as st

from dashboard.utils.formatting import (
    format_currency,
    format_datetime,
    format_percentage,
    format_probability,
)


def render_predictions_table(
    items: List[Dict[str, Any]],
    show_details_selector: bool = True,
    key_prefix: str = "pred_tbl",
) -> Optional[str]:
    """Render a structured predictions table with formatting and record selection."""
    if not items:
        st.info("No prediction records found matching the current criteria.")
        return None

    # Transform records for tabular display
    table_rows = []
    id_map = {}
    for r in items:
        rec_id = str(r.get("id") or r.get("prediction_id", "—"))
        cid = r.get("customer_id") or "Unassigned"
        prob = r.get("churn_probability")
        pred = r.get("churn_prediction")
        pred_label = "Churn" if pred == 1 else "Stay"
        tier = r.get("risk_tier", "Unknown")
        thresh = r.get("decision_threshold", 0.26)
        created = format_datetime(r.get("created_at") or r.get("timestamp_utc"))

        label_display = f"{cid} ({rec_id[:8]}... - {pred_label})"
        id_map[label_display] = rec_id

        table_rows.append({
            "Prediction ID": rec_id,
            "Customer ID": cid,
            "Churn Probability": format_percentage(prob, 2),
            "Classification": pred_label,
            "Risk Tier": tier,
            "Threshold": f"{thresh:.2f}",
            "Timestamp": created,
        })

    df = pd.DataFrame(table_rows)

    # Render table
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
    )

    # Optional CSV Export
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Export Table as CSV",
        data=csv_bytes,
        file_name="churn_predictions_export.csv",
        mime="text/csv",
        key=f"{key_prefix}_csv_btn",
    )

    # Record Selection for Drill-down
    selected_id = None
    if show_details_selector and id_map:
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        col1, col2 = st.columns([3, 1])
        with col1:
            chosen_label = st.selectbox(
                "Select a prediction to inspect SHAP explanation and details:",
                options=list(id_map.keys()),
                key=f"{key_prefix}_select_box",
            )
            selected_id = id_map.get(chosen_label)

    return selected_id
