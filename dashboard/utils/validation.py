"""Validation logic for customer feature inputs, threshold parameters, and payloads."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

ALLOWED_CATEGORIES: Dict[str, List[str]] = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": ["No", "Yes"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

NUMERICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "tenure": (0, 120),
    "MonthlyCharges": (0.0, 500.0),
    "TotalCharges": (0.0, 20000.0),
}


def validate_threshold(threshold: Optional[float]) -> Tuple[bool, Optional[str]]:
    """Validate decision threshold boundaries [0.01, 0.99]."""
    if threshold is None:
        return True, None
    try:
        val = float(threshold)
        if not (0.01 <= val <= 0.99):
            return False, f"Decision threshold must be between 0.01 and 0.99 (got {val:.2f})."
        return True, None
    except (ValueError, TypeError):
        return False, "Decision threshold must be a valid numeric float."


def validate_customer_inputs(
    data: Dict[str, Any]
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Validate customer feature dictionary against exact 19-feature schema.

    Returns:
        (is_valid, errors, cleaned_payload)
    """
    errors: List[str] = []
    cleaned: Dict[str, Any] = {}

    # 1. Customer ID (Optional metadata)
    raw_cid = data.get("customerID")
    if raw_cid:
        cid_str = str(raw_cid).strip()
        if len(cid_str) > 64:
            errors.append("Customer ID must not exceed 64 characters.")
        else:
            cleaned["customerID"] = cid_str
    else:
        cleaned["customerID"] = None

    # 2. Numerical Features
    for feat, (low, high) in NUMERICAL_BOUNDS.items():
        if feat not in data or data[feat] is None or str(data[feat]).strip() == "":
            errors.append(f"Missing required numerical feature: '{feat}'.")
            continue
        try:
            val = float(data[feat])
            if feat == "tenure":
                int_val = int(round(val))
                if not (low <= int_val <= high):
                    errors.append(f"Tenure must be between {int(low)} and {int(high)} months (got {int_val}).")
                else:
                    cleaned[feat] = int_val
            else:
                if not (low <= val <= high):
                    errors.append(f"{feat} must be between {low:.2f} and {high:.2f} (got {val:.2f}).")
                else:
                    cleaned[feat] = round(val, 2)
        except (ValueError, TypeError):
            errors.append(f"Invalid numeric value for '{feat}': {data[feat]}")

    # 3. Categorical Features
    for feat, allowed_vals in ALLOWED_CATEGORIES.items():
        if feat not in data or data[feat] is None:
            errors.append(f"Missing required categorical feature: '{feat}'.")
            continue
        val_str = str(data[feat]).strip()
        if val_str not in allowed_vals:
            errors.append(
                f"Invalid value for '{feat}': '{val_str}'. Expected one of: {allowed_vals}"
            )
        else:
            cleaned[feat] = val_str

    # 4. Consistency Checks (EDA Domain Logic)
    if "tenure" in cleaned and cleaned["tenure"] == 0:
        # Customers with 0 tenure usually have 0.0 TotalCharges
        if cleaned.get("TotalCharges", 0.0) > 0.0 and cleaned.get("MonthlyCharges", 0.0) == 0.0:
            errors.append("Customer with tenure 0 cannot have positive TotalCharges when MonthlyCharges is 0.")

    return len(errors) == 0, errors, cleaned
