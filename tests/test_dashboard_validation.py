"""Unit tests for dashboard/utils/validation.py, formatting.py, and state.py."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

import pytest

from dashboard.state import (
    NAVIGATION_PAGES,
    PAGE_HISTORY,
    PAGE_OVERVIEW,
    PAGE_PREDICT,
    clear_last_prediction,
    init_session_state,
    set_customer_lookup_id,
    set_last_prediction,
    set_page,
    set_selected_prediction_id,
)
from dashboard.utils.formatting import (
    clean_feature_display_name,
    format_currency,
    format_datetime,
    format_percentage,
    format_probability,
    format_risk_tier_badge,
    format_tenure,
    get_risk_tier_color,
)
from dashboard.utils.validation import (
    ALLOWED_CATEGORIES,
    NUMERICAL_BOUNDS,
    validate_customer_inputs,
    validate_threshold,
)


@pytest.fixture
def valid_input_dict() -> Dict[str, Any]:
    """Complete valid 19-feature raw input dictionary."""
    return {
        "customerID": "7590-VHVEG",
        "gender": "Female",
        "SeniorCitizen": "No",
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": 29.85,
    }


# ============================================================================
# 1. Threshold Validation Tests
# ============================================================================

def test_validate_threshold_valid():
    """Verify valid decision thresholds pass validation."""
    valid_thresholds = [0.01, 0.26, 0.32, 0.50, 0.99, None]
    for thresh in valid_thresholds:
        is_valid, err = validate_threshold(thresh)
        assert is_valid is True
        assert err is None


def test_validate_threshold_out_of_bounds():
    """Verify out-of-bounds thresholds are rejected with error message."""
    invalid_thresholds = [0.00, -0.1, 1.00, 1.5, "invalid", []]
    for thresh in invalid_thresholds:
        is_valid, err = validate_threshold(thresh)
        assert is_valid is False
        assert err is not None


# ============================================================================
# 2. Customer Inputs Validation Tests
# ============================================================================

def test_validate_customer_inputs_valid(valid_input_dict: Dict[str, Any]):
    """Verify complete valid customer inputs pass schema checks."""
    is_valid, errors, cleaned = validate_customer_inputs(valid_input_dict)
    assert is_valid is True
    assert len(errors) == 0
    assert cleaned["customerID"] == "7590-VHVEG"
    assert cleaned["tenure"] == 1
    assert cleaned["MonthlyCharges"] == 29.85
    assert cleaned["TotalCharges"] == 29.85
    assert cleaned["Contract"] == "Month-to-month"


def test_validate_customer_inputs_optional_customer_id(valid_input_dict: Dict[str, Any]):
    """Verify customerID is optional and sets None when blank."""
    valid_input_dict["customerID"] = ""
    is_valid, errors, cleaned = validate_customer_inputs(valid_input_dict)
    assert is_valid is True
    assert cleaned["customerID"] is None


def test_validate_customer_inputs_invalid_tenure(valid_input_dict: Dict[str, Any]):
    """Verify negative and excessive tenure are rejected."""
    # Negative tenure
    bad_dict1 = valid_input_dict.copy()
    bad_dict1["tenure"] = -5
    is_valid1, errors1, _ = validate_customer_inputs(bad_dict1)
    assert is_valid1 is False
    assert any("Tenure must be between" in e for e in errors1)

    # Excessive tenure (> 120)
    bad_dict2 = valid_input_dict.copy()
    bad_dict2["tenure"] = 150
    is_valid2, errors2, _ = validate_customer_inputs(bad_dict2)
    assert is_valid2 is False
    assert any("Tenure must be between" in e for e in errors2)


def test_validate_customer_inputs_invalid_category(valid_input_dict: Dict[str, Any]):
    """Verify unapproved categorical option is rejected."""
    bad_dict = valid_input_dict.copy()
    bad_dict["Contract"] = "Lifetime Contract"
    is_valid, errors, _ = validate_customer_inputs(bad_dict)
    assert is_valid is False
    assert any("Invalid value for 'Contract'" in e for e in errors)


def test_validate_customer_inputs_missing_field(valid_input_dict: Dict[str, Any]):
    """Verify missing required features are detected."""
    bad_dict = valid_input_dict.copy()
    del bad_dict["MonthlyCharges"]
    del bad_dict["InternetService"]
    is_valid, errors, _ = validate_customer_inputs(bad_dict)
    assert is_valid is False
    assert any("Missing required numerical feature: 'MonthlyCharges'" in e for e in errors)
    assert any("Missing required categorical feature: 'InternetService'" in e for e in errors)


def test_validate_customer_inputs_long_customer_id(valid_input_dict: Dict[str, Any]):
    """Verify customer IDs exceeding 64 characters are rejected."""
    bad_dict = valid_input_dict.copy()
    bad_dict["customerID"] = "A" * 70
    is_valid, errors, _ = validate_customer_inputs(bad_dict)
    assert is_valid is False
    assert any("must not exceed 64 characters" in e for e in errors)


# ============================================================================
# 3. Formatting Utilities Tests
# ============================================================================

def test_format_percentage():
    """Verify percentage conversion and rounding."""
    assert format_percentage(0.7245) == "72.5%"
    assert format_percentage(0.7245, decimals=2) == "72.45%"
    assert format_percentage(0.0) == "0.0%"
    assert format_percentage(None) == "N/A"


def test_format_probability():
    """Verify decimal probability formatting."""
    assert format_probability(0.654321) == "0.6543"
    assert format_probability(0.654321, decimals=2) == "0.65"
    assert format_probability(None) == "N/A"


def test_format_currency():
    """Verify monetary formatting."""
    assert format_currency(85.5) == "$85.50"
    assert format_currency(1234.567) == "$1,234.57"
    assert format_currency(None) == "$0.00"


def test_format_tenure():
    """Verify tenure display in months and year conversion."""
    assert format_tenure(1) == "1 mo"
    assert format_tenure(6) == "6 mos"
    assert format_tenure(24) == "24 mos (2.0 yrs)"
    assert format_tenure(None) == "0 mos"


def test_format_datetime():
    """Verify UTC ISO string and datetime formatting."""
    now_dt = datetime(2026, 11, 17, 18, 30, 0, tzinfo=timezone.utc)
    assert format_datetime(now_dt) == "2026-11-17 18:30:00 UTC"
    iso_str = "2026-11-17T18:30:00+00:00"
    assert format_datetime(iso_str) == "2026-11-17 18:30:00 UTC"
    assert format_datetime(None) == "—"


def test_risk_tier_colors_and_badges():
    """Verify risk tier color retrieval and badge HTML rendering."""
    assert get_risk_tier_color("High Risk") == "#DC2626"
    assert get_risk_tier_color("Medium Risk (Actionable Threat)") == "#D97706"
    assert get_risk_tier_color("Low Risk (Safe / Retained)") == "#059669"
    assert get_risk_tier_color("Unknown") == "#64748B"

    badge_html = format_risk_tier_badge("High Risk")
    assert "High Risk" in badge_html
    assert "#DC2626" in badge_html


def test_clean_feature_display_name():
    """Verify feature name humanization."""
    assert clean_feature_display_name("MonthlyCharges") == "Monthly Charges ($)"
    assert clean_feature_display_name("tenure") == "Tenure (Months)"
    assert clean_feature_display_name("PaperlessBilling") == "Paperless Invoicing"
    assert clean_feature_display_name("CustomFeature") == "CustomFeature"


# ============================================================================
# 4. State Management Tests
# ============================================================================

def test_session_state_helpers():
    """Verify session state modifiers behave correctly."""
    import streamlit as st

    init_session_state()
    assert st.session_state.current_page == PAGE_OVERVIEW

    set_page(PAGE_PREDICT)
    assert st.session_state.current_page == PAGE_PREDICT

    set_last_prediction({"churn_probability": 0.85})
    assert st.session_state.last_prediction["churn_probability"] == 0.85

    clear_last_prediction()
    assert st.session_state.last_prediction is None

    set_selected_prediction_id("uuid-1234")
    assert st.session_state.selected_prediction_id == "uuid-1234"

    set_customer_lookup_id("CUST-999")
    assert st.session_state.customer_lookup_id == "CUST-999"
