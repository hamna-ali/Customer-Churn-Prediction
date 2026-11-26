"""Unit tests for dashboard/api_client.py with mocked HTTP transport."""

from __future__ import annotations

import json
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import httpx
import pytest

from dashboard.api_client import (
    APIClient,
    APIConnectionError,
    APIResponseError,
    APITimeoutError,
    get_api_client,
)


@pytest.fixture
def api_client() -> APIClient:
    """Fixture providing APIClient configured for testing."""
    return APIClient(base_url="http://test-server:8000", timeout=5.0)


@pytest.fixture
def sample_customer_features() -> Dict[str, Any]:
    """Sample 19-feature customer input."""
    return {
        "customerID": "TEST-1234",
        "gender": "Female",
        "SeniorCitizen": "No",
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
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
        "MonthlyCharges": 45.50,
        "TotalCharges": 546.00,
    }


def test_api_client_initialization(api_client: APIClient):
    """Verify base URL stripping and timeout initialization."""
    assert api_client.base_url == "http://test-server:8000"
    assert api_client.timeout == 5.0


def test_check_health_success(api_client: APIClient):
    """Verify GET /health executes and parses response correctly."""
    mock_payload = {
        "status": "healthy",
        "model_loaded": True,
        "explainer_loaded": True,
        "version": "1.0.0",
        "environment": "testing",
        "timestamp_utc": "2026-11-17T18:00:00Z",
    }
    mock_resp = httpx.Response(status_code=200, json=mock_payload)

    with patch.object(httpx.Client, "request", return_value=mock_resp) as mock_req:
        result = api_client.check_health()
        assert result["status"] == "healthy"
        assert result["model_loaded"] is True
        mock_req.assert_called_once_with(
            method="GET",
            url="http://test-server:8000/health",
            params={},
            json=None,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )


def test_get_model_info_success(api_client: APIClient):
    """Verify GET /model/info returns model architecture and thresholds."""
    mock_payload = {
        "model_name": "Tuned XGBoost",
        "classifier_type": "XGBClassifier",
        "pipeline_steps": ["preprocessor", "classifier"],
        "total_input_features": 19,
        "total_encoded_features": 46,
        "default_threshold": 0.26,
        "alternative_threshold": 0.32,
        "baseline_churn_probability": 0.2686,
        "feature_schema": {"numerical": ["tenure"], "categorical": ["Contract"]},
        "training_metrics": {"pr_auc": 0.6459, "roc_auc": 0.8504},
        "status": "ready",
    }
    mock_resp = httpx.Response(status_code=200, json=mock_payload)

    with patch.object(httpx.Client, "request", return_value=mock_resp) as mock_req:
        result = api_client.get_model_info()
        assert result["model_name"] == "Tuned XGBoost"
        assert result["default_threshold"] == 0.26
        mock_req.assert_called_once()


def test_predict_single_success(api_client: APIClient, sample_customer_features: Dict[str, Any]):
    """Verify POST /predict constructs accurate payload and returns PredictionResponse."""
    mock_payload = {
        "prediction_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
        "customer_id": "TEST-1234",
        "churn_probability": 0.7245,
        "churn_probability_pct": "72.45%",
        "decision_threshold": 0.26,
        "churn_prediction": 1,
        "churn_prediction_label": "Churn",
        "risk_tier": "High Risk",
        "explanation": {
            "baseline_probability": 0.2686,
            "predicted_churn_probability": 0.7245,
            "positive_contributions": [],
            "negative_contributions": [],
            "explanation_scale": "probability",
            "additivity_verified": True,
            "disclaimer": "SHAP notice",
        },
        "request_id": "req-xyz",
        "timestamp_utc": "2026-11-17T18:00:00Z",
    }
    mock_resp = httpx.Response(status_code=200, json=mock_payload)

    with patch.object(httpx.Client, "request", return_value=mock_resp) as mock_req:
        result = api_client.predict(
            customer_features=sample_customer_features,
            threshold=0.26,
            include_explanation=True,
        )

        assert result["prediction_id"] == "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d"
        assert result["churn_prediction"] == 1
        assert result["risk_tier"] == "High Risk"

        mock_req.assert_called_once_with(
            method="POST",
            url="http://test-server:8000/predict",
            params={},
            json={
                "customer": sample_customer_features,
                "threshold": 0.26,
                "include_explanation": True,
            },
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )


def test_predict_batch_success(api_client: APIClient, sample_customer_features: Dict[str, Any]):
    """Verify POST /predict/batch sends customer list and parses batch statistics."""
    mock_payload = {
        "predictions": [
            {
                "prediction_id": "uuid-1",
                "customer_id": "TEST-1234",
                "churn_probability": 0.72,
                "churn_prediction": 1,
                "risk_tier": "High Risk",
            }
        ],
        "batch_size": 1,
        "churn_count": 1,
        "stay_count": 0,
        "mean_churn_probability": 0.72,
        "decision_threshold": 0.26,
        "timestamp_utc": "2026-11-17T18:00:00Z",
    }
    mock_resp = httpx.Response(status_code=200, json=mock_payload)

    with patch.object(httpx.Client, "request", return_value=mock_resp) as mock_req:
        result = api_client.predict_batch(
            customers_list=[sample_customer_features],
            threshold=0.26,
        )
        assert result["batch_size"] == 1
        assert result["churn_count"] == 1


def test_get_predictions_filtering_and_pagination(api_client: APIClient):
    """Verify GET /predictions filters and pagination query parameters."""
    mock_payload = {
        "items": [],
        "total": 42,
        "page": 2,
        "page_size": 20,
        "total_pages": 3,
    }
    mock_resp = httpx.Response(status_code=200, json=mock_payload)

    with patch.object(httpx.Client, "request", return_value=mock_resp) as mock_req:
        result = api_client.get_predictions(
            page=2,
            page_size=20,
            customer_id="CUST-999",
            churn_prediction=1,
            risk_tier="High Risk",
            sort_order="asc",
        )
        assert result["total"] == 42
        assert result["page"] == 2

        mock_req.assert_called_once_with(
            method="GET",
            url="http://test-server:8000/predictions",
            params={
                "page": 2,
                "page_size": 20,
                "customer_id": "CUST-999",
                "churn_prediction": 1,
                "risk_tier": "High Risk",
                "sort_order": "asc",
            },
            json=None,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )


def test_get_prediction_by_id_success(api_client: APIClient):
    """Verify GET /predictions/{id} retrieves record by UUID."""
    rec_uuid = "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d"
    mock_payload = {
        "id": rec_uuid,
        "customer_id": "TEST-1",
        "churn_probability": 0.85,
    }
    mock_resp = httpx.Response(status_code=200, json=mock_payload)

    with patch.object(httpx.Client, "request", return_value=mock_resp):
        res = api_client.get_prediction_by_id(rec_uuid)
        assert res["id"] == rec_uuid


def test_get_customer_predictions_success(api_client: APIClient):
    """Verify GET /customers/{customer_id}/predictions retrieves timeline."""
    mock_payload = {"items": [], "total": 5, "page": 1, "page_size": 10, "total_pages": 1}
    mock_resp = httpx.Response(status_code=200, json=mock_payload)

    with patch.object(httpx.Client, "request", return_value=mock_resp) as mock_req:
        res = api_client.get_customer_predictions("CUST-100", page=1, page_size=10)
        assert res["total"] == 5
        mock_req.assert_called_once_with(
            method="GET",
            url="http://test-server:8000/customers/CUST-100/predictions",
            params={"page": 1, "page_size": 10},
            json=None,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )


def test_connection_error_handling(api_client: APIClient):
    """Verify APIConnectionError raised when server is down."""
    with patch.object(
        httpx.Client, "request", side_effect=httpx.ConnectError("Connection refused")
    ):
        with pytest.raises(APIConnectionError) as exc_info:
            api_client.check_health()
        assert "Unable to connect to FastAPI backend" in exc_info.value.message


def test_timeout_error_handling(api_client: APIClient):
    """Verify APITimeoutError raised upon HTTP timeout."""
    with patch.object(
        httpx.Client, "request", side_effect=httpx.TimeoutException("Read timeout")
    ):
        with pytest.raises(APITimeoutError) as exc_info:
            api_client.check_health()
        assert "timed out" in exc_info.value.message


def test_http_404_error_handling(api_client: APIClient):
    """Verify APIResponseError raised with 404 status code."""
    mock_resp = httpx.Response(status_code=404, json={"detail": "Prediction record not found"})
    with patch.object(httpx.Client, "request", return_value=mock_resp):
        with pytest.raises(APIResponseError) as exc_info:
            api_client.get_prediction_by_id("non-existent-uuid")
        assert exc_info.value.status_code == 404
        assert "Prediction record not found" in str(exc_info.value.detail)


def test_http_422_validation_error_handling(api_client: APIClient):
    """Verify APIResponseError raised with 422 status code on validation failure."""
    mock_resp = httpx.Response(status_code=422, json={"detail": "Input validation failed"})
    with patch.object(httpx.Client, "request", return_value=mock_resp):
        with pytest.raises(APIResponseError) as exc_info:
            api_client.predict(customer_features={})
        assert exc_info.value.status_code == 422


def test_singleton_get_api_client():
    """Verify get_api_client returns initialized singleton."""
    client1 = get_api_client()
    client2 = get_api_client()
    assert client1 is client2
