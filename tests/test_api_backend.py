"""Unit and integration tests for Phase 6.1: Production FastAPI Backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
from fastapi import HTTPException, status
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from app.api.deps import (
    get_explanation_service,
    get_model_service,
    get_prediction_service,
)
from app.api.routes import health, model, prediction
from app.config import Settings, get_settings
from app.main import app
from app.schemas.prediction import (
    BatchPredictionRequest,
    CustomerFeatures,
    PredictionRequest,
)
from app.services.explanation_service import ExplanationService
from app.services.model_service import ModelService
from app.services.prediction_service import PredictionService


@pytest.fixture(scope="module")
def settings() -> Settings:
    """Fixture providing cached application settings."""
    return get_settings()


@pytest.fixture(scope="module")
def initialized_model_service(settings: Settings) -> ModelService:
    """Fixture providing initialized singleton ModelService."""
    ms = ModelService.get_instance(settings)
    ms.load_artifacts()
    return ms


@pytest.fixture(scope="module")
def prediction_service(
    initialized_model_service: ModelService, settings: Settings
) -> PredictionService:
    """Fixture providing fully wired PredictionService."""
    es = ExplanationService(initialized_model_service)
    return PredictionService(
        model_service=initialized_model_service,
        explanation_service=es,
        settings=settings,
    )


@pytest.fixture
def valid_customer_dict() -> Dict[str, Any]:
    """Sample valid raw customer profile dictionary."""
    return {
        "customerID": "1069-XAIEM",
        "gender": "Female",
        "SeniorCitizen": "Yes",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.05,
        "TotalCharges": 85.05,
    }


class DummyState:
    request_id = "test-request-id-123"


class DummyRequest:
    state = DummyState()


# ============================================================================
# 1. Model Loading & Lifecycle Verification
# ============================================================================

def test_model_service_singleton_and_artifacts(
    initialized_model_service: ModelService, settings: Settings
):
    """Verify ModelService is a singleton, loads artifacts, and verifies components."""
    # Singleton identity
    ms2 = ModelService.get_instance(settings)
    assert ms2 is initialized_model_service

    # Ready status
    assert initialized_model_service.is_ready is True
    pipeline = initialized_model_service.get_model()
    assert isinstance(pipeline, Pipeline)
    assert "preprocessor" in pipeline.named_steps
    assert "classifier" in pipeline.named_steps
    assert isinstance(pipeline.named_steps["classifier"], XGBClassifier)

    # Encoded features count
    preprocessor = pipeline.named_steps["preprocessor"]
    assert len(preprocessor.get_feature_names_out()) == 46

    # Explainer status
    explainer = initialized_model_service.get_explainer()
    assert explainer is not None
    assert explainer.model_output == "probability"


def test_model_service_load_artifacts_idempotent(
    initialized_model_service: ModelService,
):
    """Verify calling load_artifacts multiple times does not recreate instances."""
    first_model = initialized_model_service.get_model()
    initialized_model_service.load_artifacts()
    second_model = initialized_model_service.get_model()
    assert first_model is second_model


# ============================================================================
# 2. Pydantic Schema Validation & Sanitization
# ============================================================================

def test_customer_features_valid(valid_customer_dict: Dict[str, Any]):
    """Verify CustomerFeatures parses and validates correct data."""
    cust = CustomerFeatures(**valid_customer_dict)
    assert cust.customer_id == "1069-XAIEM"
    assert cust.tenure == 1
    assert cust.MonthlyCharges == 85.05
    assert cust.Contract == "Month-to-month"

    # Verify to_model_features strictly excludes customer_id
    model_feat = cust.to_model_features()
    assert "customer_id" not in model_feat
    assert "customerID" not in model_feat
    assert len(model_feat) == 19


def test_customer_features_senior_citizen_coercion(valid_customer_dict: Dict[str, Any]):
    """Verify SeniorCitizen accepts 0/1 integer or string and coerces to No/Yes."""
    d0 = valid_customer_dict.copy()
    d0["SeniorCitizen"] = 0
    assert CustomerFeatures(**d0).SeniorCitizen == "No"

    d1 = valid_customer_dict.copy()
    d1["SeniorCitizen"] = 1
    assert CustomerFeatures(**d1).SeniorCitizen == "Yes"

    d_str = valid_customer_dict.copy()
    d_str["SeniorCitizen"] = "1"
    assert CustomerFeatures(**d_str).SeniorCitizen == "Yes"


@pytest.mark.parametrize(
    "field,invalid_val",
    [
        ("tenure", -5),
        ("tenure", 150),
        ("MonthlyCharges", -10.0),
        ("MonthlyCharges", 999.0),
        ("TotalCharges", -1.0),
        ("gender", "Unknown"),
        ("Contract", "Lifetime"),
        ("InternetService", "Satellite"),
        ("PaymentMethod", "Cash"),
        ("PaperlessBilling", "Maybe"),
    ],
)
def test_customer_features_invalid_inputs(
    valid_customer_dict: Dict[str, Any], field: str, invalid_val: Any
):
    """Verify out-of-range numericals and invalid categorical values raise ValidationError."""
    bad_dict = valid_customer_dict.copy()
    bad_dict[field] = invalid_val
    with pytest.raises(ValidationError):
        CustomerFeatures(**bad_dict)


def test_customer_features_missing_field(valid_customer_dict: Dict[str, Any]):
    """Verify omitting any required feature raises ValidationError."""
    bad_dict = valid_customer_dict.copy()
    del bad_dict["Contract"]
    with pytest.raises(ValidationError):
        CustomerFeatures(**bad_dict)


# ============================================================================
# 3. Prediction & Explanation Service Testing
# ============================================================================

def test_prediction_single_with_explanation(
    prediction_service: PredictionService, valid_customer_dict: Dict[str, Any]
):
    """Verify single customer prediction, probability, risk tier, and SHAP attribution."""
    req = PredictionRequest(
        customer=CustomerFeatures(**valid_customer_dict),
        threshold=0.26,
        include_explanation=True,
    )
    resp = prediction_service.predict_single(req, request_id="req-unit-1")

    assert resp.customer_id == "1069-XAIEM"
    assert 0.0 <= resp.churn_probability <= 1.0
    assert resp.churn_probability > 0.70  # Customer 1069-XAIEM is known high-risk (~85%)
    assert resp.churn_prediction == 1
    assert resp.churn_prediction_label == "Churn"
    assert resp.risk_tier == "High Risk"
    assert resp.request_id == "req-unit-1"

    # Explanation check
    expl = resp.explanation
    assert expl is not None
    assert expl.explanation_scale == "probability"
    assert expl.additivity_verified is True
    assert len(expl.positive_contributions) > 0
    assert len(expl.negative_contributions) > 0

    # Verify top contributor direction
    for c in expl.positive_contributions:
        assert c.contribution > 0
        assert c.direction == "Increases Risk"
    for c in expl.negative_contributions:
        assert c.contribution < 0
        assert c.direction == "Decreases Risk"


def test_threshold_override_behavior(
    prediction_service: PredictionService, valid_customer_dict: Dict[str, Any]
):
    """Verify custom decision threshold changes classification output correctly."""
    customer = CustomerFeatures(**valid_customer_dict)

    # High threshold (0.95): should classify as Stay even for high-risk customer
    req_high = PredictionRequest(customer=customer, threshold=0.95, include_explanation=False)
    resp_high = prediction_service.predict_single(req_high)
    assert resp_high.decision_threshold == 0.95
    assert resp_high.churn_prediction == 0
    assert resp_high.churn_prediction_label == "Stay"

    # Default threshold (0.26): classifies as Churn
    req_default = PredictionRequest(customer=customer, threshold=0.26, include_explanation=False)
    resp_default = prediction_service.predict_single(req_default)
    assert resp_default.decision_threshold == 0.26
    assert resp_default.churn_prediction == 1
    assert resp_default.churn_prediction_label == "Churn"


def test_batch_prediction(
    prediction_service: PredictionService, valid_customer_dict: Dict[str, Any]
):
    """Verify batch prediction processes multiple records with aggregated statistics."""
    cust1 = CustomerFeatures(**valid_customer_dict)
    d2 = valid_customer_dict.copy()
    d2["customerID"] = "SAFE-001"
    d2["tenure"] = 72
    d2["Contract"] = "Two year"
    d2["MonthlyCharges"] = 20.0
    cust2 = CustomerFeatures(**d2)

    batch_req = BatchPredictionRequest(
        customers=[cust1, cust2], threshold=0.26, include_explanation=False
    )
    batch_resp = prediction_service.predict_batch(batch_req, request_id="batch-123")

    assert batch_resp.batch_size == 2
    assert len(batch_resp.predictions) == 2
    assert batch_resp.churn_count == 1
    assert batch_resp.stay_count == 1
    assert batch_resp.predictions[0].churn_prediction == 1
    assert batch_resp.predictions[1].churn_prediction == 0
    assert batch_resp.request_id == "batch-123"


def test_batch_prediction_max_size_limit(
    prediction_service: PredictionService, valid_customer_dict: Dict[str, Any]
):
    """Verify batch prediction enforces max_batch_size."""
    cust = CustomerFeatures(**valid_customer_dict)
    # Temporarily set max_batch_size to 2
    original_max = prediction_service.settings.max_batch_size
    prediction_service.settings.max_batch_size = 2
    try:
        req = BatchPredictionRequest(customers=[cust, cust, cust])
        with pytest.raises(ValueError, match="exceeds maximum permitted limit"):
            prediction_service.predict_batch(req)
    finally:
        prediction_service.settings.max_batch_size = original_max


# ============================================================================
# 4. Route Handlers Integration Testing
# ============================================================================

def test_route_health(initialized_model_service: ModelService, settings: Settings):
    """Verify /health route returns healthy status and metadata."""
    resp = health.check_health(initialized_model_service, settings)
    assert resp.status == "healthy"
    assert resp.model_loaded is True
    assert resp.explainer_loaded is True
    assert resp.version == settings.api_version


def test_route_model_info(initialized_model_service: ModelService, settings: Settings):
    """Verify /model/info route returns complete model architecture and feature counts."""
    info = model.get_model_info(initialized_model_service, settings)
    assert info.model_name == "Tuned XGBoost"
    assert info.classifier_type == "XGBClassifier"
    assert info.total_input_features == 19
    assert info.total_encoded_features == 46
    assert info.default_threshold == 0.26
    assert info.alternative_threshold == 0.32
    assert info.status == "ready"


def test_route_predict_endpoint(
    prediction_service: PredictionService, valid_customer_dict: Dict[str, Any]
):
    """Verify POST /predict route handler integration."""
    payload = PredictionRequest(
        customer=CustomerFeatures(**valid_customer_dict),
        threshold=0.26,
        include_explanation=True,
    )
    req = DummyRequest()
    resp = prediction.predict_churn(payload, req, prediction_service)

    assert resp.customer_id == "1069-XAIEM"
    assert resp.churn_prediction == 1
    assert resp.risk_tier == "High Risk"
    assert resp.request_id == "test-request-id-123"


def test_route_predict_batch_endpoint(
    prediction_service: PredictionService, valid_customer_dict: Dict[str, Any]
):
    """Verify POST /predict/batch route handler integration."""
    payload = BatchPredictionRequest(
        customers=[CustomerFeatures(**valid_customer_dict)],
        threshold=0.26,
    )
    req = DummyRequest()
    resp = prediction.predict_churn_batch(payload, req, prediction_service)

    assert resp.batch_size == 1
    assert resp.churn_count == 1
    assert resp.request_id == "test-request-id-123"


# ============================================================================
# 5. OpenAPI Specification Verification
# ============================================================================

def test_openapi_schema_generation():
    """Verify complete OpenAPI specification generates with all endpoints and tags."""
    schema = app.openapi()
    assert schema["info"]["title"] == "Customer Churn Prediction API"
    assert schema["info"]["version"] == "1.0.0"

    paths = schema["paths"]
    assert "/health" in paths
    assert "/model/info" in paths
    assert "/predict" in paths
    assert "/predict/batch" in paths
    assert "/predictions" in paths
    assert "/predictions/{prediction_id}" in paths
    assert "/customers/{customer_id}/predictions" in paths

    # Verify HTTP methods
    assert "get" in paths["/health"]
    assert "get" in paths["/model/info"]
    assert "post" in paths["/predict"]
    assert "post" in paths["/predict/batch"]
    assert "get" in paths["/predictions"]
    assert "get" in paths["/predictions/{prediction_id}"]
    assert "get" in paths["/customers/{customer_id}/predictions"]
