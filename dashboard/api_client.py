"""API client for communication between Streamlit frontend and FastAPI backend."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import httpx
import streamlit as st

from dashboard.config import (
    API_BASE_URL,
    CACHE_TTL_HEALTH,
    CACHE_TTL_METADATA,
    DEFAULT_TIMEOUT,
)

logger = logging.getLogger("churn.dashboard.api_client")


class APIClientError(Exception):
    """Base exception for API client operations."""

    def __init__(self, message: str, status_code: Optional[int] = None, detail: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.detail = detail


class APIConnectionError(APIClientError):
    """Raised when the backend server is unreachable or offline."""


class APITimeoutError(APIClientError):
    """Raised when an API request times out."""


class APIResponseError(APIClientError):
    """Raised when the API returns an HTTP 4xx or 5xx error status code."""


class APIClient:
    """Synchronous HTTP client consuming Customer Churn Prediction FastAPI endpoints."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.base_url = (base_url or API_BASE_URL).rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute HTTP request with robust error handling and structured logging."""
        url = f"{self.base_url}{path}"
        # Filter None params
        filtered_params = {k: v for k, v in (params or {}).items() if v is not None}

        logger.info(f"API Request: {method.upper()} {url}")

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.request(
                    method=method,
                    url=url,
                    params=filtered_params,
                    json=json_data,
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                )

            # Check status code
            if response.status_code >= 400:
                detail = None
                try:
                    err_json = response.json()
                    detail = err_json.get("detail") or err_json.get("message") or err_json
                except Exception:
                    detail = response.text

                logger.warning(
                    f"API Error Response [{response.status_code}] on {method} {path}: {detail}"
                )
                raise APIResponseError(
                    message=f"API request failed with status {response.status_code}: {detail}",
                    status_code=response.status_code,
                    detail=detail,
                )

            return response.json()

        except httpx.ConnectError as conn_err:
            logger.error(f"API Connection Error on {method} {url}: {conn_err}")
            raise APIConnectionError(
                f"Unable to connect to FastAPI backend at {self.base_url}. "
                "Please verify the server is running."
            ) from conn_err

        except httpx.TimeoutException as timeout_err:
            logger.error(f"API Timeout Error on {method} {url} after {self.timeout}s")
            raise APITimeoutError(
                f"Request to {path} timed out after {self.timeout:.1f} seconds."
            ) from timeout_err

        except APIClientError:
            raise

        except Exception as exc:
            logger.error(f"Unexpected error communicating with API: {exc}", exc_info=True)
            raise APIClientError(f"Unexpected error communicating with API: {str(exc)}") from exc

    def check_health(self) -> Dict[str, Any]:
        """Check FastAPI service readiness and model loading status."""
        return self._request("GET", "/health")

    def get_model_info(self) -> Dict[str, Any]:
        """Retrieve champion model metadata, feature schemas, and decision thresholds."""
        return self._request("GET", "/model/info")

    def predict(
        self,
        customer_features: Dict[str, Any],
        threshold: Optional[float] = None,
        include_explanation: bool = True,
    ) -> Dict[str, Any]:
        """Execute single customer inference with persistence and SHAP attribution."""
        payload = {
            "customer": customer_features,
            "threshold": threshold,
            "include_explanation": include_explanation,
        }
        return self._request("POST", "/predict", json_data=payload)

    def predict_batch(
        self,
        customers_list: List[Dict[str, Any]],
        threshold: Optional[float] = None,
        include_explanation: bool = False,
    ) -> Dict[str, Any]:
        """Execute vectorized batch customer inference with atomic DB persistence."""
        payload = {
            "customers": customers_list,
            "threshold": threshold,
            "include_explanation": include_explanation,
        }
        return self._request("POST", "/predict/batch", json_data=payload)

    def get_predictions(
        self,
        page: int = 1,
        page_size: int = 20,
        customer_id: Optional[str] = None,
        churn_prediction: Optional[int] = None,
        risk_tier: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        sort_order: str = "desc",
    ) -> Dict[str, Any]:
        """Retrieve paginated and filtered historical predictions."""
        params = {
            "page": page,
            "page_size": page_size,
            "customer_id": customer_id,
            "churn_prediction": churn_prediction,
            "risk_tier": risk_tier,
            "start_date": start_date,
            "end_date": end_date,
            "sort_order": sort_order,
        }
        return self._request("GET", "/predictions", params=params)

    def get_prediction_by_id(self, prediction_id: str) -> Dict[str, Any]:
        """Retrieve a single prediction record by UUID."""
        return self._request("GET", f"/predictions/{prediction_id}")

    def get_customer_predictions(
        self,
        customer_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Dict[str, Any]:
        """Retrieve prediction history for a specific customer sorted newest first."""
        params = {"page": page, "page_size": page_size}
        return self._request("GET", f"/customers/{customer_id}/predictions", params=params)


# Singleton instance helper
_client_instance: Optional[APIClient] = None


def get_api_client() -> APIClient:
    """Retrieve global API client instance."""
    global _client_instance
    if _client_instance is None:
        _client_instance = APIClient()
    return _client_instance


@st.cache_data(ttl=CACHE_TTL_HEALTH, show_spinner=False)
def cached_check_health() -> Dict[str, Any]:
    """Cached wrapper around health check endpoint."""
    return get_api_client().check_health()


@st.cache_data(ttl=CACHE_TTL_METADATA, show_spinner=False)
def cached_get_model_info() -> Dict[str, Any]:
    """Cached wrapper around model architecture metadata."""
    return get_api_client().get_model_info()
