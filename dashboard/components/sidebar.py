"""Sidebar navigation and live system status component."""

from __future__ import annotations

import streamlit as st

from dashboard.api_client import APIConnectionError, cached_check_health, cached_get_model_info
from dashboard.config import API_BASE_URL, APP_NAME, APP_SUBTITLE
from dashboard.state import (
    NAVIGATION_PAGES,
    PAGE_ANALYTICS,
    PAGE_HISTORY,
    PAGE_MODEL_INFO,
    PAGE_OVERVIEW,
    PAGE_PREDICT,
    set_page,
)

NAV_ICONS = {
    PAGE_OVERVIEW: "📊",
    PAGE_PREDICT: "🔍",
    PAGE_ANALYTICS: "📈",
    PAGE_HISTORY: "🕒",
    PAGE_MODEL_INFO: "ℹ️",
}


def render_sidebar() -> str:
    """Render sidebar navigation, environment status, and active model parameters."""
    with st.sidebar:
        # 1. Product Branding Header
        st.markdown(
            f'<div style="padding: 10px 0 15px 0;">'
            f'<h2 style="margin: 0; color: #FFFFFF; font-weight: 800; letter-spacing: -0.02em; display: flex; align-items: center; gap: 8px;">'
            f'<span style="color: #60A5FA;">⚡</span> {APP_NAME}'
            f'</h2>'
            f'<div style="font-size: 0.78rem; color: #94A3B8; font-weight: 500; margin-top: 4px;">'
            f'{APP_SUBTITLE}'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("<hr style='margin: 8px 0 15px 0; border-color: #334155;' />", unsafe_allow_html=True)

        # 2. Main Navigation
        current_page = st.session_state.get("current_page", PAGE_OVERVIEW)
        current_index = NAVIGATION_PAGES.index(current_page) if current_page in NAVIGATION_PAGES else 0

        selected_page = st.radio(
            "Navigation",
            options=NAVIGATION_PAGES,
            index=current_index,
            format_func=lambda p: f"{NAV_ICONS.get(p, '•')}  {p}",
            label_visibility="collapsed",
        )

        if selected_page != current_page:
            set_page(selected_page)

        st.markdown("<hr style='margin: 18px 0; border-color: #334155;' />", unsafe_allow_html=True)

        # 3. Live System & Gateway Status
        st.markdown(
            "<div style='font-size: 0.75rem; text-transform: uppercase; font-weight: 700; color: #94A3B8; letter-spacing: 0.05em; margin-bottom: 8px;'>System Status</div>",
            unsafe_allow_html=True,
        )

        backend_online = False
        health_data = None
        try:
            health_data = cached_check_health()
            backend_online = health_data.get("status") in ("healthy", "degraded")
        except Exception:
            backend_online = False

        if backend_online and health_data:
            model_loaded = health_data.get("model_loaded", False)
            explainer_loaded = health_data.get("explainer_loaded", False)
            version = health_data.get("version", "1.0.0")

            status_color = "#10B981" if (model_loaded and explainer_loaded) else "#F59E0B"
            status_text = "Operational" if (model_loaded and explainer_loaded) else "Degraded"

            st.markdown(
                f'<div style="background-color: #1E293B; border: 1px solid #334155; border-radius: 8px; padding: 12px; font-size: 0.8rem;">'
                f'<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px;">'
                f'<span style="font-weight: 600; color: #F1F5F9;">FastAPI Gateway:</span>'
                f'<span style="color: {status_color}; font-weight: 700;">● {status_text}</span>'
                f'</div>'
                f'<div style="color: #94A3B8; font-size: 0.75rem; margin-bottom: 2px;">Model Version: <b style="color: #E2E8F0;">v{version}</b></div>'
                f'<div style="color: #94A3B8; font-size: 0.75rem;">SHAP Engine: <b style="color: #E2E8F0;">{"Ready" if explainer_loaded else "Missing"}</b></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div style="background-color: #450A0A; border: 1px solid #7F1D1D; border-radius: 8px; padding: 12px; font-size: 0.8rem;">'
                f'<div style="color: #EF4444; font-weight: 700; margin-bottom: 2px;">● Backend Disconnected</div>'
                f'<div style="color: #FECACA; font-size: 0.75rem;">FastAPI server is unreachable at {API_BASE_URL}.</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # 4. Refresh Button
        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Refresh Data", use_container_width=True, help="Clear client caches and reload"):
            st.cache_data.clear()
            st.rerun()

        # 5. Operational Thresholds Info
        st.markdown("<hr style='margin: 18px 0 12px 0; border-color: #334155;' />", unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size: 0.75rem; color: #94A3B8; line-height: 1.5;">'
            '<div style="font-weight: 600; color: #CBD5E1; margin-bottom: 4px;">Standard Thresholds:</div>'
            '<div>• Default: <b style="color: #F8FAFC;">0.26</b> (Cost-Recall)</div>'
            '<div>• Balanced: <b style="color: #F8FAFC;">0.32</b> (Max F1)</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    return selected_page
