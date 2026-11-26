"""Configuration settings and design constants for the ChurnIQ Dashboard."""

from __future__ import annotations

import os

# API Gateway Configuration
API_BASE_URL: str = os.getenv(
    "STREAMLIT_API_BASE_URL",
    os.getenv("API_BASE_URL", "http://127.0.0.1:8000"),
).rstrip("/")

# Client Connection Limits & Timeouts
DEFAULT_TIMEOUT: float = float(os.getenv("STREAMLIT_API_TIMEOUT", "15.0"))
MAX_RETRIES: int = 2

# Operational Threshold Defaults
DEFAULT_THRESHOLD: float = 0.26
ALTERNATIVE_THRESHOLD: float = 0.32

# Brand & Identity
APP_NAME: str = "ChurnIQ"
APP_SUBTITLE: str = "Enterprise Customer Churn Analytics & Decision Intelligence"

# Visual Theme & Color Palette
COLOR_PRIMARY: str = "#1E40AF"        # Deep Navy / Blue Accent
COLOR_SECONDARY: str = "#0F172A"      # Slate 900 / Dark Navigation
COLOR_CANVAS_BG: str = "#F8FAFC"      # Slate 50 / Clean Light Canvas
COLOR_CARD_BG: str = "#FFFFFF"        # Pure White Cards
COLOR_TEXT_MAIN: str = "#0F172A"      # Slate 900 Text
COLOR_TEXT_MUTED: str = "#64748B"     # Slate 500 Secondary Text

# Risk Tier Visual Palette
COLOR_RISK_HIGH: str = "#DC2626"      # Red 600
COLOR_RISK_MEDIUM: str = "#D97706"    # Amber 600
COLOR_RISK_LOW: str = "#059669"       # Emerald 600
COLOR_CHURN: str = "#E11D48"          # Rose 600
COLOR_RETAINED: str = "#0D9488"       # Teal 600

RISK_TIER_COLORS = {
    "High Risk": COLOR_RISK_HIGH,
    "Medium Risk (Actionable Threat)": COLOR_RISK_MEDIUM,
    "Low Risk (Safe / Retained)": COLOR_RISK_LOW,
}

# Cache Lifetimes (Seconds)
CACHE_TTL_METADATA: int = 300   # 5 minutes for model info / architecture
CACHE_TTL_HEALTH: int = 30      # 30 seconds for health check ping
