"""Interactive Plotly visualizations for churn analytics and risk distributions."""

from __future__ import annotations

from typing import Dict, List, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.config import (
    COLOR_CHURN,
    COLOR_PRIMARY,
    COLOR_RETAINED,
    COLOR_RISK_HIGH,
    COLOR_RISK_LOW,
    COLOR_RISK_MEDIUM,
)


def render_churn_donut(
    churn_count: int,
    stay_count: int,
    title: str = "Predicted Churn vs Retained",
) -> None:
    """Render a donut chart showing predicted churners vs retained customers."""
    total = churn_count + stay_count
    if total == 0:
        st.info("No predictions available to chart.")
        return

    labels = ["Predicted Churn", "Predicted Retained"]
    values = [churn_count, stay_count]
    colors = [COLOR_CHURN, COLOR_RETAINED]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.55,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="percent",
                hoverinfo="label+value+percent",
            )
        ]
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#1E293B"), y=0.98, x=0.5, xanchor="center"),
        margin=dict(l=20, r=20, t=65, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
        height=340,
    )

    st.plotly_chart(fig, use_container_width=True)


def render_risk_tier_bar(risk_counts: Dict[str, int], title: str = "Risk Tier Distribution") -> None:
    """Render a bar chart displaying customer counts by operational risk tier."""
    ordered_tiers = ["High Risk", "Medium Risk (Actionable Threat)", "Low Risk (Safe / Retained)"]
    counts = [risk_counts.get(tier, 0) for tier in ordered_tiers]
    colors = [COLOR_RISK_HIGH, COLOR_RISK_MEDIUM, COLOR_RISK_LOW]

    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered_tiers,
                y=counts,
                marker=dict(color=colors, line=dict(color="#FFFFFF", width=1.5)),
                text=counts,
                textposition="auto",
            )
        ]
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#1E293B"), y=0.98, x=0.5, xanchor="center"),
        xaxis=dict(title="Operational Risk Tier"),
        yaxis=dict(title=dict(text="Number of Predictions", standoff=15)),
        margin=dict(l=65, r=25, t=65, b=40),
        height=330,
    )

    st.plotly_chart(fig, use_container_width=True)


def render_probability_histogram(
    probabilities: List[float],
    threshold: float = 0.26,
    title: str = "Predicted Churn Probability Distribution",
) -> None:
    """Render probability distribution histogram with decision threshold reference line."""
    if not probabilities:
        st.info("No probability values available.")
        return

    df = pd.DataFrame({"Probability": probabilities})
    fig = px.histogram(
        df,
        x="Probability",
        nbins=20,
        title=title,
        color_discrete_sequence=[COLOR_PRIMARY],
    )

    fig.add_vline(
        x=threshold,
        line_width=2.5,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text=f"Decision Threshold ({threshold:.2f})",
        annotation_position="top right",
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#1E293B"), y=0.96, x=0.5, xanchor="center"),
        xaxis=dict(title="Predicted Churn Probability", range=[0.0, 1.0]),
        yaxis=dict(title="Frequency", automargin=True),
        margin=dict(l=50, r=30, t=55, b=35),
        height=320,
    )

    st.plotly_chart(fig, use_container_width=True)


def render_activity_timeline(
    timestamps: List[str],
    title: str = "Prediction Activity Over Time",
) -> None:
    """Render timeline showing prediction frequency across UTC timestamps."""
    if not timestamps:
        st.info("No timestamp data available.")
        return

    try:
        dt_series = pd.to_datetime(timestamps, utc=True)
        # Resample to hourly or daily depending on spread
        time_df = pd.DataFrame({"count": 1}, index=dt_series)
        grouped = time_df.resample("h").count().reset_index()
        time_col = grouped.columns[0]

        fig = px.bar(
            grouped,
            x=time_col,
            y="count",
            title=title,
            labels={time_col: "UTC Time", "count": "Predictions"},
            color_discrete_sequence=["#3B82F6"],
        )

        fig.update_layout(
            title=dict(text=title, font=dict(size=15, color="#1E293B"), y=0.96, x=0.5, xanchor="center"),
            margin=dict(l=20, r=20, t=55, b=30),
            height=320,
        )

        st.plotly_chart(fig, use_container_width=True)
    except Exception:
        # Fallback if timestamps are non-standard
        st.caption("Insufficient temporal spread to render timeline chart.")
