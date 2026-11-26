"""Session state management helpers for ChurnIQ Streamlit dashboard."""

from __future__ import annotations

from typing import Any, Dict, Optional
import streamlit as st

PAGE_OVERVIEW = "Executive Overview"
PAGE_PREDICT = "Customer Prediction"
PAGE_ANALYTICS = "Risk Analytics"
PAGE_HISTORY = "Prediction History"
PAGE_MODEL_INFO = "Model Information"

NAVIGATION_PAGES = [
    PAGE_OVERVIEW,
    PAGE_PREDICT,
    PAGE_ANALYTICS,
    PAGE_HISTORY,
    PAGE_MODEL_INFO,
]


def init_session_state() -> None:
    """Initialize default session state keys if not already set."""
    if "current_page" not in st.session_state:
        st.session_state.current_page = PAGE_OVERVIEW

    if "last_prediction" not in st.session_state:
        st.session_state.last_prediction = None

    if "selected_prediction_id" not in st.session_state:
        st.session_state.selected_prediction_id = None

    if "customer_lookup_id" not in st.session_state:
        st.session_state.customer_lookup_id = ""

    if "history_page_number" not in st.session_state:
        st.session_state.history_page_number = 1

    if "backend_online" not in st.session_state:
        st.session_state.backend_online = False

    if "model_info" not in st.session_state:
        st.session_state.model_info = None


def set_page(page_name: str) -> None:
    """Change active navigation page."""
    if page_name in NAVIGATION_PAGES:
        st.session_state.current_page = page_name


def set_last_prediction(prediction_data: Optional[Dict[str, Any]]) -> None:
    """Record latest single customer prediction response."""
    st.session_state.last_prediction = prediction_data


def clear_last_prediction() -> None:
    """Reset active prediction state."""
    st.session_state.last_prediction = None


def set_selected_prediction_id(prediction_id: Optional[str]) -> None:
    """Set the prediction record ID for detail drill-down."""
    st.session_state.selected_prediction_id = prediction_id


def set_customer_lookup_id(customer_id: str) -> None:
    """Set the customer ID to inspect historical timeline."""
    st.session_state.customer_lookup_id = customer_id
