"""Visual component for local SHAP probability-space feature attribution."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.config import COLOR_RISK_HIGH, COLOR_RISK_LOW
from dashboard.utils.formatting import (
    clean_feature_display_name,
    format_percentage,
    format_probability,
)


def render_shap_explanation(
    explanation: Optional[Dict[str, Any]],
    predicted_probability: Optional[float] = None,
    customer_id: Optional[str] = None,
) -> None:
    """Render structured SHAP probability-space waterfall and contribution chart."""
    if not explanation:
        st.info("No local SHAP explanation was computed or persisted for this prediction.")
        return

    st.markdown("### 🔍 Model Decision Factors (SHAP Feature Attribution)")

    # 1. Metric Callouts
    baseline_prob = explanation.get("baseline_probability")
    pred_prob = explanation.get("predicted_churn_probability") or predicted_probability
    scale = explanation.get("explanation_scale", "probability")
    additivity = explanation.get("additivity_verified", False)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            label="Baseline Population Risk",
            value=format_percentage(baseline_prob, 2),
            help="Expected model churn probability across the representative background dataset.",
        )
    with col2:
        st.metric(
            label="Customer Predicted Risk",
            value=format_percentage(pred_prob, 2),
            help="Model-assigned churn probability for this specific customer profile.",
        )
    with col3:
        if baseline_prob is not None and pred_prob is not None:
            delta = pred_prob - baseline_prob
            delta_str = f"{'+' if delta > 0 else ''}{delta * 100:.2f}%"
            st.metric(
                label="Probability Shift (Δ)",
                value=delta_str,
                delta=delta_str,
                delta_color="inverse",
                help="Net probability difference driven by customer's specific feature values.",
            )

    # 2. Extract Positive and Negative Contributions
    pos_contribs: List[Dict[str, Any]] = explanation.get("positive_contributions", [])
    neg_contribs: List[Dict[str, Any]] = explanation.get("negative_contributions", [])

    all_contribs = []
    for c in pos_contribs:
        all_contribs.append({
            "feature": c.get("display_name") or clean_feature_display_name(c.get("feature_name", "")),
            "contribution": c.get("contribution", 0.0),
            "direction": "Increases Churn Risk",
            "color": COLOR_RISK_HIGH,
        })

    for c in neg_contribs:
        all_contribs.append({
            "feature": c.get("display_name") or clean_feature_display_name(c.get("feature_name", "")),
            "contribution": c.get("contribution", 0.0),
            "direction": "Decreases Churn Risk",
            "color": COLOR_RISK_LOW,
        })

    if not all_contribs:
        st.caption("No significant individual feature contributions exceeded threshold.")
        return

    # Sort contributions by absolute value
    df = pd.DataFrame(all_contribs)
    df["abs_val"] = df["contribution"].abs()
    df = df.sort_values(by="contribution", ascending=True)

    # 3. Horizontal Plotly Bar Chart
    min_contrib = float(df["contribution"].min())
    max_contrib = float(df["contribution"].max())
    x_min_bound = min(min_contrib - 0.06, -0.07) if min_contrib < 0 else -0.02
    x_max_bound = max(max_contrib + 0.05, 0.06)

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            y=df["feature"],
            x=df["contribution"],
            orientation="h",
            marker=dict(
                color=df["color"],
                line=dict(color="#FFFFFF", width=1.5),
            ),
            text=[f"{x * 100:+.2f}%" for x in df["contribution"]],
            textposition="auto",
            hovertemplate="<b>%{y}</b><br>Probability Impact: %{x:+.4f} (%{text})<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text="Top Feature Drivers of Churn Probability Shift (Percentage Points)",
            font=dict(size=14, color="#1E293B"),
            y=0.96,
            x=0.5,
            xanchor="center",
        ),
        xaxis=dict(
            title="Additive Impact on Predicted Churn Probability",
            range=[x_min_bound, x_max_bound],
            zeroline=True,
            zerolinecolor="#94A3B8",
            zerolinewidth=2,
            automargin=True,
        ),
        yaxis=dict(title="", tickfont=dict(size=12), automargin=True),
        margin=dict(l=150, r=40, t=55, b=40),
        height=max(280, len(df) * 38),
    )

    st.plotly_chart(fig, use_container_width=True)

    # 4. Mandatory Business Disclaimer Box
    disclaimer = explanation.get(
        "disclaimer",
        "SHAP explanations describe model attribution based on learned patterns and do not establish causal relationships.",
    )
    st.markdown(
        f'<div class="disclaimer-box">'
        f'<b>Important Interpretation Notice:</b> {disclaimer} '
        f'Factors pushing risk UP represent statistical risk markers identified by the tree ensemble, not direct causal guarantees.'
        f'</div>',
        unsafe_allow_html=True,
    )
