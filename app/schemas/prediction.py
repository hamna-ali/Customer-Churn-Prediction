"""Pydantic schemas for request validation and response serialization."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, field_validator


# Exact 19 input feature definitions according to dataset schema
class CustomerFeatures(BaseModel):
    """Raw customer attributes matching the 19 model input features.

    Excludes customerID from predictive modeling to prevent target leakage/id memorization.
    """

    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
        json_schema_extra={
            "example": {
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
        },
    )

    # Optional metadata (preserved for tracing predictions, NEVER fed to model pipeline)
    customer_id: Optional[str] = Field(
        default=None,
        alias="customerID",
        description="Optional customer identifier for result mapping. Kept strictly out of model inference.",
    )

    # 3 Numerical Features
    tenure: int = Field(
        ...,
        ge=0,
        le=120,
        description="Number of months customer has stayed with company (0 to 120)",
    )
    MonthlyCharges: float = Field(
        ...,
        ge=0.0,
        le=500.0,
        description="Current monthly bill amount in USD (0.0 to 500.0)",
    )
    TotalCharges: float = Field(
        ...,
        ge=0.0,
        le=50000.0,
        description="Total charges billed over tenure in USD (0.0 to 50000.0)",
    )

    # 16 Categorical Features
    gender: Literal["Female", "Male"] = Field(..., description="Customer gender")
    SeniorCitizen: Literal["No", "Yes"] = Field(
        ...,
        description="Senior citizen status: 'Yes' or 'No' (also accepts 1 or 0)",
    )
    Partner: Literal["No", "Yes"] = Field(..., description="Has partner: 'Yes' or 'No'")
    Dependents: Literal["No", "Yes"] = Field(..., description="Has dependents: 'Yes' or 'No'")
    PhoneService: Literal["No", "Yes"] = Field(..., description="Has phone service: 'Yes' or 'No'")
    MultipleLines: Literal["No", "No phone service", "Yes"] = Field(
        ..., description="Multiple telephone lines status"
    )
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(
        ..., description="Internet service provider tier"
    )
    OnlineSecurity: Literal["No", "No internet service", "Yes"] = Field(
        ..., description="Online security add-on status"
    )
    OnlineBackup: Literal["No", "No internet service", "Yes"] = Field(
        ..., description="Online cloud backup add-on status"
    )
    DeviceProtection: Literal["No", "No internet service", "Yes"] = Field(
        ..., description="Device protection / warranty add-on status"
    )
    TechSupport: Literal["No", "No internet service", "Yes"] = Field(
        ..., description="Technical support add-on status"
    )
    StreamingTV: Literal["No", "No internet service", "Yes"] = Field(
        ..., description="Streaming TV add-on status"
    )
    StreamingMovies: Literal["No", "No internet service", "Yes"] = Field(
        ..., description="Streaming movies add-on status"
    )
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        ..., description="Contract commitment duration"
    )
    PaperlessBilling: Literal["No", "Yes"] = Field(
        ..., description="Paperless billing opted in: 'Yes' or 'No'"
    )
    PaymentMethod: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ] = Field(..., description="Billing payment method")

    @field_validator("SeniorCitizen", mode="before")
    @classmethod
    def coerce_senior_citizen(cls, v: Any) -> str:
        """Allow 0/1 integer or string representation coerced to 'No'/'Yes'."""
        if v in (0, "0", False):
            return "No"
        if v in (1, "1", True):
            return "Yes"
        if isinstance(v, str) and v.capitalize() in ("No", "Yes"):
            return v.capitalize()
        return v

    def to_model_features(self) -> Dict[str, Any]:
        """Extract the exact 19 features required by the scikit-learn preprocessing pipeline.

        Strictly omits customer_id.
        """
        data = self.model_dump(exclude={"customer_id"})
        return data


class PredictionRequest(BaseModel):
    """Payload for single customer churn prediction."""

    customer: CustomerFeatures
    threshold: Optional[float] = Field(
        default=None,
        ge=0.01,
        le=0.99,
        description="Custom classification threshold. Defaults to system configuration (0.26).",
    )
    include_explanation: bool = Field(
        default=True,
        description="Whether to compute and return local SHAP probability attribution.",
    )


class BatchPredictionRequest(BaseModel):
    """Payload for batch customer churn prediction."""

    customers: List[CustomerFeatures] = Field(
        ...,
        min_length=1,
        description="List of customer profiles to evaluate.",
    )
    threshold: Optional[float] = Field(
        default=None,
        ge=0.01,
        le=0.99,
        description="Custom classification threshold applied to all customers in batch.",
    )
    include_explanation: bool = Field(
        default=False,
        description="Compute SHAP explanations for batch. Defaults to False for throughput.",
    )


class FeatureContribution(BaseModel):
    """Individual feature contribution to churn probability shift."""

    feature_name: str = Field(..., description="Original domain feature name")
    display_name: str = Field(..., description="Clean display name")
    contribution: float = Field(
        ...,
        description="Additive shift in predicted churn probability (percentage points in decimal)",
    )
    direction: Literal["Increases Risk", "Decreases Risk"]


class CustomerExplanation(BaseModel):
    """Local SHAP probability-space explanation payload."""

    baseline_probability: float = Field(
        ..., description="Model expected churn probability on representative background"
    )
    predicted_churn_probability: float = Field(
        ..., description="Reconstructed customer churn probability"
    )
    positive_contributions: List[FeatureContribution] = Field(
        ..., description="Top domain features pushing churn probability UP"
    )
    negative_contributions: List[FeatureContribution] = Field(
        ..., description="Top domain features pulling churn probability DOWN"
    )
    explanation_scale: Literal["probability"] = "probability"
    additivity_verified: bool = Field(
        ..., description="True if baseline + sum(contributions) matches predicted probability within tolerance"
    )
    disclaimer: str = (
        "SHAP explanations describe model attribution based on learned patterns and do not "
        "establish causal relationships."
    )


class PredictionResponse(BaseModel):
    """Response payload for customer churn prediction."""

    prediction_id: Optional[uuid.UUID] = Field(
        default=None, description="Database primary key UUID if persisted"
    )
    customer_id: Optional[str] = Field(default=None, description="Echoed customer ID")
    churn_probability: float = Field(
        ..., ge=0.0, le=1.0, description="Predicted probability of churning"
    )
    churn_probability_pct: str = Field(..., description="Formatted percentage string")
    decision_threshold: float = Field(..., description="Operating threshold used for binary classification")
    churn_prediction: int = Field(..., description="1 for Churn, 0 for Stay")
    churn_prediction_label: Literal["Churn", "Stay"]
    risk_tier: Literal["High Risk", "Medium Risk (Actionable Threat)", "Low Risk (Safe / Retained)"]
    explanation: Optional[CustomerExplanation] = None
    request_id: Optional[str] = None
    timestamp_utc: str


class BatchPredictionResponse(BaseModel):
    """Response payload for batch customer churn prediction."""

    predictions: List[PredictionResponse]
    batch_size: int
    churn_count: int
    stay_count: int
    mean_churn_probability: float
    decision_threshold: float
    request_id: Optional[str] = None
    timestamp_utc: str


class ModelInfoResponse(BaseModel):
    """Metadata response describing the active model pipeline."""

    model_name: str
    classifier_type: str
    pipeline_steps: List[str]
    total_input_features: int
    total_encoded_features: int
    default_threshold: float
    alternative_threshold: float
    baseline_churn_probability: float
    feature_schema: Dict[str, List[str]]
    training_metrics: Dict[str, Any]
    status: str = "ready"


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: Literal["healthy", "degraded", "unhealthy"]
    model_loaded: bool
    explainer_loaded: bool
    version: str
    environment: str
    timestamp_utc: str


# ============================================================================
# Database Record & Pagination Schemas (Phase 6.2)
# ============================================================================

class PredictionRecordResponse(BaseModel):
    """Schema for retrieved database prediction records."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID = Field(..., description="Unique record identifier")
    customer_id: Optional[str] = Field(default=None, description="Customer identifier")
    churn_probability: float = Field(..., description="Predicted churn probability")
    decision_threshold: float = Field(..., description="Decision threshold applied")
    churn_prediction: int = Field(..., description="Binary classification (1=Churn, 0=Stay)")
    risk_tier: str = Field(..., description="Operational risk tier")
    model_version: str = Field(..., description="Model version used for inference")
    explanation: Optional[Dict[str, Any]] = Field(
        default=None, description="Persisted SHAP feature attribution payload"
    )
    request_id: Optional[str] = Field(default=None, description="Correlating API request ID")
    created_at: datetime = Field(..., description="UTC creation timestamp")


class PaginatedPredictionsResponse(BaseModel):
    """Paginated list of prediction records with metadata."""

    items: List[PredictionRecordResponse] = Field(..., description="List of prediction records")
    total: int = Field(..., ge=0, description="Total matching records count")
    page: int = Field(..., ge=1, description="Current page number")
    page_size: int = Field(..., ge=1, description="Number of items per page")
    total_pages: int = Field(..., ge=0, description="Total number of pages")
