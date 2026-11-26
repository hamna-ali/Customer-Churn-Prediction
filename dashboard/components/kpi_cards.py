"""KPI Card visual components for executive and operational analytics."""

from __future__ import annotations

from typing import Optional
import streamlit as st


def render_kpi_card(
    title: str,
    value: str,
    subtitle: Optional[str] = None,
    badge: Optional[str] = None,
    badge_color: Optional[str] = None,
    help_text: Optional[str] = None,
) -> None:
    """Render a styled KPI metric card using native or styled container."""
    badge_html = ""
    if badge:
        color = badge_color or "#1E40AF"
        badge_html = (
            f'<span style="background-color: {color}15; color: {color}; '
            f'padding: 1px 6px; border-radius: 9999px; font-weight: 600; '
            f'font-size: 0.68rem; border: 1px solid {color}30; white-space: nowrap;">{badge}</span>'
        )

    subtitle_html = (
        f'<div class="kpi-subtitle" style="font-size: 0.74rem; color: #94A3B8; margin-top: 4px; line-height: 1.2;">{subtitle}</div>'
        if subtitle
        else ""
    )

    html = (
        f'<div class="kpi-card" style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 12px 14px; margin-bottom: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); min-height: 105px;">'
        f'<div class="kpi-title" style="font-size: 0.74rem; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.03em; margin-bottom: 4px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 2px;">'
        f'<span>{title}</span>{badge_html}'
        f'</div>'
        f'<div class="kpi-value" style="font-size: 1.45rem; font-weight: 700; color: #0F172A; line-height: 1.2;">{value}</div>'
        f'{subtitle_html}'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)
