"""Main application entrypoint for the ChurnIQ Streamlit Dashboard."""

from __future__ import annotations

import logging
from pathlib import Path
import streamlit as st

from dashboard.components.sidebar import render_sidebar
from dashboard.config import APP_NAME
from dashboard.pages import (
    render_analytics_page,
    render_history_page,
    render_model_info_page,
    render_overview_page,
    render_predict_page,
)
from dashboard.state import (
    PAGE_ANALYTICS,
    PAGE_HISTORY,
    PAGE_MODEL_INFO,
    PAGE_OVERVIEW,
    PAGE_PREDICT,
    init_session_state,
)

logger = logging.getLogger("churn.dashboard.app")

# 1. Page Configuration (must be called first)
st.set_page_config(
    page_title=f"{APP_NAME} — Enterprise Churn Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_custom_css() -> None:
    """Inject custom SaaS theme styling."""
    css_path = Path(__file__).resolve().parent / "assets" / "styles.css"
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def main() -> None:
    """Main dashboard orchestrator."""
    import importlib
    import dashboard.components.charts
    import dashboard.components.kpi_cards
    import dashboard.components.sidebar
    import dashboard.pages.analytics
    import dashboard.pages.history
    import dashboard.pages.model_info
    import dashboard.pages.overview
    import dashboard.pages.predict

    importlib.reload(dashboard.components.sidebar)
    importlib.reload(dashboard.components.kpi_cards)
    importlib.reload(dashboard.components.charts)
    importlib.reload(dashboard.pages.overview)
    importlib.reload(dashboard.pages.predict)
    importlib.reload(dashboard.pages.analytics)
    importlib.reload(dashboard.pages.history)
    importlib.reload(dashboard.pages.model_info)

    load_custom_css()
    init_session_state()

    # Render Sidebar and receive active page
    selected_page = render_sidebar()

    # Route to Selected Page
    try:
        if selected_page == PAGE_OVERVIEW:
            dashboard.pages.overview.render_overview_page()
        elif selected_page == PAGE_PREDICT:
            dashboard.pages.predict.render_predict_page()
        elif selected_page == PAGE_ANALYTICS:
            dashboard.pages.analytics.render_analytics_page()
        elif selected_page == PAGE_HISTORY:
            dashboard.pages.history.render_history_page()
        elif selected_page == PAGE_MODEL_INFO:
            dashboard.pages.model_info.render_model_info_page()
        else:
            dashboard.pages.overview.render_overview_page()
    except Exception as exc:
        logger.error(f"Error rendering page '{selected_page}': {exc}", exc_info=True)
        st.error(
            "An unexpected error occurred while rendering this dashboard view. "
            "Please check the FastAPI backend connectivity and refresh the page."
        )


if __name__ == "__main__":
    main()
