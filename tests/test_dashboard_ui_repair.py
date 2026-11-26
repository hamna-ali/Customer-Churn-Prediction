"""Unit tests verifying Phase 7.2 Dashboard UI Repair:
- Custom navigation architecture and native sidebar nav suppression
- Visual theme and CSS selectors for dark navy sidebar and light canvas
- Complete Executive Overview and Analytics visualizations
- Model Information separation of Validation vs Audited Test metrics
- Strict isolation from ML and database backend imports
"""

from __future__ import annotations

import os
from pathlib import Path
import tomllib
from typing import Any, Dict
from unittest.mock import MagicMock, patch
import pytest

from dashboard.config import (
    API_BASE_URL,
    APP_NAME,
    COLOR_CHURN,
    COLOR_PRIMARY,
    COLOR_RETAINED,
    COLOR_RISK_HIGH,
    COLOR_RISK_LOW,
    COLOR_RISK_MEDIUM,
)
from dashboard.state import (
    NAVIGATION_PAGES,
    PAGE_ANALYTICS,
    PAGE_HISTORY,
    PAGE_MODEL_INFO,
    PAGE_OVERVIEW,
    PAGE_PREDICT,
)
from dashboard.utils.validation import validate_customer_inputs, validate_threshold


# ============================================================================
# 1. NAVIGATION & CONFIGURATION TESTS
# ============================================================================

def test_streamlit_config_suppresses_sidebar_navigation() -> None:
    """Verify dashboard/.streamlit/config.toml exists and suppresses native sidebar nav."""
    config_path = Path("dashboard/.streamlit/config.toml")
    assert config_path.exists(), "dashboard/.streamlit/config.toml must exist"

    with open(config_path, "rb") as f:
        config = tomllib.load(f)

    assert "client" in config, "config.toml must have [client] section"
    assert config["client"].get("showSidebarNavigation") is False, (
        "showSidebarNavigation must be set to false to suppress duplicate/blank native navigation"
    )

    assert "theme" in config, "config.toml must have [theme] section"
    theme = config["theme"]
    assert theme.get("primaryColor") == "#1E40AF"
    assert theme.get("backgroundColor") == "#F8FAFC"
    assert theme.get("secondaryBackgroundColor") == "#0F172A"
    assert theme.get("textColor") == "#0F172A"


def test_custom_navigation_declares_all_five_views() -> None:
    """Verify all five expected SaaS views are declared in navigation constants."""
    expected_pages = [
        PAGE_OVERVIEW,
        PAGE_PREDICT,
        PAGE_ANALYTICS,
        PAGE_HISTORY,
        PAGE_MODEL_INFO,
    ]
    assert len(NAVIGATION_PAGES) == 5
    for page in expected_pages:
        assert page in NAVIGATION_PAGES, f"Page '{page}' must be in NAVIGATION_PAGES"


# ============================================================================
# 2. THEME & CSS SELECTOR TESTS
# ============================================================================

def test_styles_css_contains_required_selectors_and_palette() -> None:
    """Verify styles.css targets Streamlit DOM selectors for sidebar and canvas."""
    css_path = Path("dashboard/assets/styles.css")
    assert css_path.exists(), "styles.css must exist"

    content = css_path.read_text(encoding="utf-8")

    # Dark navy sidebar selector
    assert 'section[data-testid="stSidebar"]' in content
    assert "#0F172A" in content

    # Light canvas background selector
    assert '[data-testid="stAppViewContainer"]' in content
    assert "#F8FAFC" in content

    # White KPI card styling
    assert ".kpi-card" in content
    assert "#FFFFFF" in content

    # Native nav suppression backup selector
    assert '[data-testid="stSidebarNav"]' in content
    assert "display: none" in content


# ============================================================================
# 3. ARCHITECTURAL DECOUPLING (NO ML OR DATABASE IMPORTS)
# ============================================================================

def test_dashboard_code_strictly_excludes_ml_and_database_libraries() -> None:
    """Verify dashboard package does not import scikit-learn, XGBoost, SHAP, or database drivers."""
    dashboard_dir = Path("dashboard")
    prohibited_modules = [
        "xgboost",
        "shap",
        "sklearn",
        "scikit-learn",
        "sqlalchemy",
        "asyncpg",
        "alembic",
        "mlflow",
        "churn.models",
        "churn.database",
    ]

    for py_file in dashboard_dir.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        for line in text.splitlines():
            clean = line.strip()
            if clean.startswith("#") or not clean:
                continue
            for prohibited in prohibited_modules:
                assert not (clean.startswith(f"import {prohibited}") or clean.startswith(f"from {prohibited}")), (
                    f"Forbidden import '{prohibited}' detected in {py_file}: '{clean}'"
                )


# ============================================================================
# 4. MODEL INFORMATION GOVERNANCE & METRICS SEPARATION
# ============================================================================

def test_model_info_quarantined_test_metrics_accuracy() -> None:
    """Verify Phase 6.5 holdout test metrics match verified evaluation benchmark."""
    from dashboard.pages.model_info import HOLDOUT_TEST_METRICS

    assert HOLDOUT_TEST_METRICS["pr_auc"] == 0.6730
    assert HOLDOUT_TEST_METRICS["roc_auc"] == 0.8442
    assert HOLDOUT_TEST_METRICS["recall"] == 0.7865
    assert HOLDOUT_TEST_METRICS["precision"] == 0.5152
    assert HOLDOUT_TEST_METRICS["f1_score"] == 0.6225
    assert HOLDOUT_TEST_METRICS["accuracy"] == 0.7465
    assert HOLDOUT_TEST_METRICS["specificity"] == 0.7320
    assert HOLDOUT_TEST_METRICS["operating_threshold"] == 0.26
    assert HOLDOUT_TEST_METRICS["sample_count"] == 1057
    assert HOLDOUT_TEST_METRICS["actual_churners"] == 281


@patch("dashboard.pages.model_info.st")
@patch("dashboard.pages.model_info.cached_get_model_info")
@patch("dashboard.pages.model_info.cached_check_health")
def test_render_model_info_page_separates_sections(
    mock_health: MagicMock,
    mock_model_info: MagicMock,
    mock_st: MagicMock,
) -> None:
    """Verify render_model_info_page renders both Section A and Section B without crashing."""
    from dashboard.pages.model_info import render_model_info_page

    mock_model_info.return_value = {
        "model_name": "Tuned XGBoost",
        "classifier_type": "XGBClassifier",
        "default_threshold": 0.26,
        "alternative_threshold": 0.32,
        "baseline_churn_probability": 0.2740,
        "total_input_features": 19,
        "total_encoded_features": 46,
        "pipeline_steps": ["preprocessor", "classifier"],
        "training_metrics": {
            "pr_auc": 0.6459,
            "roc_auc": 0.8504,
            "operating_point_0_26": {"recall": 0.8464, "precision": 0.5119},
        },
    }
    mock_health.return_value = {"status": "healthy", "model_loaded": True, "explainer_loaded": True}

    # Mock st.columns to return list of MagicMocks
    mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]

    render_model_info_page()

    # Verify section headings were rendered
    markdown_calls = [c[0][0] for c in mock_st.markdown.call_args_list if c[0]]
    assert any("A. Production Gateway Metadata" in str(c) for c in markdown_calls)
    assert any("B. Audited Final Holdout Benchmark" in str(c) for c in markdown_calls)
    assert any("Decision Threshold Engineering Rationale" in str(c) for c in markdown_calls)


# ============================================================================
# 5. OVERVIEW & ANALYTICS VISUALIZATION TESTS
# ============================================================================

@patch("dashboard.pages.overview.st")
@patch("dashboard.pages.overview.get_api_client")
def test_overview_page_renders_all_four_charts(
    mock_get_client: MagicMock,
    mock_st: MagicMock,
) -> None:
    """Verify Executive Overview renders all 4 charts with real data."""
    from dashboard.pages.overview import render_overview_page

    mock_client = MagicMock()
    mock_client.get_predictions.return_value = {
        "total": 5,
        "items": [
            {
                "id": "pred-001",
                "customer_id": "CUST-001",
                "churn_probability": 0.85,
                "churn_prediction": 1,
                "risk_tier": "High Risk",
                "decision_threshold": 0.26,
                "created_at": "2026-11-22T10:00:00Z",
            },
            {
                "id": "pred-002",
                "customer_id": "CUST-002",
                "churn_probability": 0.15,
                "churn_prediction": 0,
                "risk_tier": "Low Risk (Safe / Retained)",
                "decision_threshold": 0.26,
                "created_at": "2026-11-22T10:15:00Z",
            },
        ],
    }
    mock_get_client.return_value = mock_client
    mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]

    with patch("dashboard.pages.overview.render_churn_donut") as mock_donut, \
         patch("dashboard.pages.overview.render_risk_tier_bar") as mock_bar, \
         patch("dashboard.pages.overview.render_probability_histogram") as mock_hist, \
         patch("dashboard.pages.overview.render_activity_timeline") as mock_timeline, \
         patch("dashboard.pages.overview.render_predictions_table") as mock_table:

        mock_table.return_value = None
        render_overview_page()

        assert mock_donut.called, "render_churn_donut must be called"
        assert mock_bar.called, "render_risk_tier_bar must be called"
        assert mock_hist.called, "render_probability_histogram must be called"
        assert mock_timeline.called, "render_activity_timeline must be called"
        assert mock_table.called, "render_predictions_table must be called"


@patch("dashboard.pages.analytics.st")
@patch("dashboard.pages.analytics.get_api_client")
def test_analytics_handles_empty_dataset_gracefully(
    mock_get_client: MagicMock,
    mock_st: MagicMock,
) -> None:
    """Verify Portfolio Risk Analytics handles empty dataset without exception."""
    from dashboard.pages.analytics import render_analytics_page

    mock_client = MagicMock()
    mock_client.get_predictions.return_value = {"total": 0, "items": []}
    mock_get_client.return_value = mock_client

    # Form/expander mock
    mock_expander = MagicMock()
    mock_expander.__enter__.return_value = None
    mock_st.expander.return_value = mock_expander
    mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]

    render_analytics_page()
    assert mock_st.info.called, "st.info must be called when no records match filter"


# ============================================================================
# 6. PREDICTION & HISTORY FUNCTIONALITY PRESERVATION
# ============================================================================

def test_prediction_presets_and_validation_preserved() -> None:
    """Verify 19 customer features schema validation and persona presets exist."""
    from dashboard.pages.predict import PRESETS

    assert "High Risk (New Fiber Optic, Month-to-Month)" in PRESETS
    assert "Low Risk (Loyal Two-Year Contract)" in PRESETS

    high_risk = PRESETS["High Risk (New Fiber Optic, Month-to-Month)"]
    is_valid, errors, cleaned = validate_customer_inputs(high_risk)
    assert is_valid, f"Preset must be valid, got errors: {errors}"
    assert "customerID" in cleaned
    feature_keys = [k for k in cleaned if k != "customerID"]
    assert len(feature_keys) == 19

    thresh_valid, thresh_err = validate_threshold(0.26)
    assert thresh_valid
    assert thresh_err is None
