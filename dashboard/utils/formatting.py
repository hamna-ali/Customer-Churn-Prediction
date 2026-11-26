"""Formatting utilities for display values, currency, probabilities, and dates."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from dashboard.config import RISK_TIER_COLORS


def format_percentage(value: Optional[float], decimals: int = 1) -> str:
    """Format floating point fraction as percentage string."""
    if value is None:
        return "N/A"
    return f"{value * 100:.{decimals}f}%"


def format_probability(value: Optional[float], decimals: int = 4) -> str:
    """Format decimal probability value with fixed decimal precision."""
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}"


def format_currency(value: Optional[float]) -> str:
    """Format monetary value in USD currency notation."""
    if value is None:
        return "$0.00"
    return f"${value:,.2f}"


def format_tenure(tenure_months: Optional[int]) -> str:
    """Format tenure in months with year equivalent."""
    if tenure_months is None:
        return "0 mos"
    years = tenure_months / 12.0
    if tenure_months < 12:
        return f"{tenure_months} mo" if tenure_months == 1 else f"{tenure_months} mos"
    return f"{tenure_months} mos ({years:.1f} yrs)"


def format_datetime(val: Any) -> str:
    """Convert timestamp string or datetime object into a concise UTC string."""
    if not val:
        return "—"
    if isinstance(val, str):
        try:
            # Parse ISO formatted string
            clean_str = val.replace("Z", "+00:00")
            dt = datetime.fromisoformat(clean_str)
        except ValueError:
            return val[:19]
    elif isinstance(val, datetime):
        dt = val
    else:
        return str(val)

    return dt.strftime("%Y-%m-%d %H:%M:%S UTC")


def get_risk_tier_color(risk_tier: str) -> str:
    """Retrieve canonical hex color for a given risk classification tier."""
    return RISK_TIER_COLORS.get(risk_tier, "#64748B")


def format_risk_tier_badge(risk_tier: str) -> str:
    """Generate HTML badge markup for risk tier with appropriate semantic styling."""
    color = get_risk_tier_color(risk_tier)
    bg_color = f"{color}15"  # 15% opacity hex
    return (
        f'<span style="background-color: {bg_color}; color: {color}; '
        f'padding: 3px 10px; border-radius: 9999px; font-weight: 600; font-size: 0.82rem; '
        f'border: 1px solid {color}40;">{risk_tier}</span>'
    )


def clean_feature_display_name(raw_name: str) -> str:
    """Translate raw camelCase or concatenated feature names into readable titles."""
    name_map = {
        "tenure": "Tenure (Months)",
        "MonthlyCharges": "Monthly Charges ($)",
        "TotalCharges": "Total Charges ($)",
        "SeniorCitizen": "Senior Citizen Status",
        "MultipleLines": "Multiple Phone Lines",
        "InternetService": "Internet Connection Type",
        "OnlineSecurity": "Online Security Add-on",
        "OnlineBackup": "Cloud Backup Service",
        "DeviceProtection": "Hardware Protection Plan",
        "TechSupport": "Premium Tech Support",
        "StreamingTV": "Streaming TV Service",
        "StreamingMovies": "Streaming Movies Service",
        "PaperlessBilling": "Paperless Invoicing",
        "PaymentMethod": "Billing Payment Method",
        "PhoneService": "Phone Line Service",
        "Contract": "Contract Duration",
        "Partner": "Has Partner",
        "Dependents": "Has Dependents",
        "gender": "Gender",
    }
    return name_map.get(raw_name, raw_name)
