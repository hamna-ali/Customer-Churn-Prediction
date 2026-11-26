"""Dashboard page renderers."""

from dashboard.pages.analytics import render_analytics_page
from dashboard.pages.history import render_history_page
from dashboard.pages.model_info import render_model_info_page
from dashboard.pages.overview import render_overview_page
from dashboard.pages.predict import render_predict_page

__all__ = [
    "render_overview_page",
    "render_predict_page",
    "render_analytics_page",
    "render_history_page",
    "render_model_info_page",
]
