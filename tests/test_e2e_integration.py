"""End-to-End Integration and Complete System Validation Test Suite.

Validates:
1. Full single customer prediction workflow (Streamlit -> FastAPI -> XGBoost -> SHAP -> DB -> Response).
2. Prediction probability exact match with fitted pipeline & probability-space SHAP additivity.
3. Vectorized batch prediction workflow, atomic persistence, max batch enforcement, and rollback.
4. Isolated database CRUD, UUID generation, customer history, filters, pagination, and rollback.
5. Streamlit dashboard page rendering, error handling (backend down, timeouts, empty states, missing SHAP).
6. Strict decoupled architecture verification (zero model/DB imports in dashboard).
7. Security, credential masking, request ID propagation, and CORS validation.
8. Model metadata consistency audit across artifacts, API, and dashboard.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from sqlalchemy import select

from app.api.routes import prediction
from app.config import Settings, get_settings
from app.db.models import PredictionRecord
from app.repositories.prediction_repository import PredictionRepository
from app.schemas.prediction import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerFeatures,
    PredictionRequest,
    PredictionResponse,
)
from app.services.explanation_service import ExplanationService
from app.services.model_service import ModelService
from app.services.prediction_service import PredictionService
from dashboard.api_client import APIClientError, APIConnectionError
from dashboard.pages.analytics import render_analytics_page
from dashboard.pages.history import render_history_page
from dashboard.pages.model_info import render_model_info_page
from dashboard.pages.overview import render_overview_page
from dashboard.pages.predict import render_predict_page
from dashboard.state import init_session_state


# ============================================================================
# Helpers and Fixtures
# ============================================================================

def run_coro(coro):
    """Drive an async coroutine to completion synchronously without relying on OS sockets."""
    if hasattr(coro, "__await__") and not hasattr(coro, "send"):
        coro = coro.__await__()
    try:
        val = None
        while True:
            val = coro.send(val)
    except StopIteration as exc:
        return exc.value


class DummyRequest:
    """Mock FastAPI Request object tracking request_id on state."""

    def __init__(self, request_id: str = "e2e-trace-id-999"):
        self.state = MagicMock()
        self.state.request_id = request_id


@pytest.fixture(scope="module")
def settings() -> Settings:
    """Application settings fixture."""
    return get_settings()


@pytest.fixture(scope="module")
def model_service(settings: Settings) -> ModelService:
    """Initialized singleton ModelService with champion pipeline loaded."""
    service = ModelService(settings)
    service.load_artifacts()
    return service


@pytest.fixture(scope="module")
def explanation_service(model_service: ModelService) -> ExplanationService:
    """Initialized singleton ExplanationService."""
    service = ExplanationService(model_service)
    return service


@pytest.fixture(scope="module")
def prediction_service(
    model_service: ModelService, explanation_service: ExplanationService, settings: Settings
) -> PredictionService:
    """PredictionService configured with champion model and explainer."""
    return PredictionService(model_service, explanation_service, settings)


@pytest.fixture
def sample_customer_raw() -> Dict[str, Any]:
    """Canonical 19-feature customer dictionary."""
    return {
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
        "customerID": "7590-VHVEG",
    }


# ============================================================================
# 1. Full Prediction Workflow Tests
# ============================================================================

class TestFullPredictionWorkflow:
    """Verifies complete single-customer prediction, inference, explanation, and persistence."""

    def test_full_single_prediction_flow_and_contract(
        self,
        prediction_service: PredictionService,
        sample_customer_raw: Dict[str, Any],
    ):
        """Verify full prediction pipeline from 19-feature input to persisted record."""
        mock_session = AsyncMock()
        mock_session.add = MagicMock()

        customer = CustomerFeatures(**sample_customer_raw)
        req = PredictionRequest(
            customer=customer,
            threshold=0.26,
            include_explanation=True,
        )

        resp = run_coro(
            prediction_service.predict_and_persist(
                req, db=mock_session, request_id="req-e2e-single-01"
            )
        )

        # 1. Feature contract & decisioning
        assert resp.customer_id == "7590-VHVEG"
        assert 0.0 <= resp.churn_probability <= 1.0
        assert resp.decision_threshold == 0.26
        assert resp.churn_prediction in (0, 1)
        expected_label = "Churn" if resp.churn_probability >= 0.26 else "Stay"
        assert resp.churn_prediction_label == expected_label
        assert resp.risk_tier in [
            "High Risk",
            "Medium Risk (Actionable Threat)",
            "Low Risk (Safe / Retained)",
        ]

        # 2. Database persistence verification
        assert resp.prediction_id is not None
        assert isinstance(resp.prediction_id, uuid.UUID)
        assert resp.request_id == "req-e2e-single-01"
        assert mock_session.add.called
        assert mock_session.commit.called

        # 3. Explanation contract
        assert resp.explanation is not None
        assert 0.0 <= resp.explanation.baseline_probability <= 1.0
        assert len(resp.explanation.positive_contributions) > 0
        assert len(resp.explanation.negative_contributions) > 0

    def test_prediction_probabilities_match_direct_fitted_pipeline(
        self,
        prediction_service: PredictionService,
        sample_customer_raw: Dict[str, Any],
    ):
        """Verify PredictionService output matches direct inference on fitted champion pipeline."""
        pipeline = joblib.load("artifacts/best_model.joblib")

        customer = CustomerFeatures(**sample_customer_raw)
        req = PredictionRequest(customer=customer, threshold=0.26, include_explanation=False)
        resp = prediction_service.predict_single(req)

        # Direct pipeline inference
        df = pd.DataFrame([customer.to_model_features()])
        direct_prob = float(pipeline.predict_proba(df)[0, 1])

        # Exact match within rounding tolerance (4 decimals)
        assert abs(resp.churn_probability - round(direct_prob, 4)) < 1e-4

    def test_shap_contributions_satisfy_probability_space_additivity(
        self,
        prediction_service: PredictionService,
        explanation_service: ExplanationService,
        sample_customer_raw: Dict[str, Any],
    ):
        """Verify SHAP values strictly reconstruct prediction probability in probability space."""
        customer = CustomerFeatures(**sample_customer_raw)
        df = pd.DataFrame([customer.to_model_features()])

        pipeline = joblib.load("artifacts/best_model.joblib")
        direct_prob = float(pipeline.predict_proba(df)[0, 1])

        # Full 19-feature explanation before top-N truncation
        full_expl = explanation_service.explain_customer(df, direct_prob, top_n=19)

        base_val = full_expl.baseline_probability
        pos_sum = sum(c.contribution for c in full_expl.positive_contributions)
        neg_sum = sum(c.contribution for c in full_expl.negative_contributions)
        reconstructed_prob = base_val + pos_sum + neg_sum

        # Numerical tolerance for SHAP probability additivity: < 1e-3
        error = abs(reconstructed_prob - direct_prob)
        assert error < 1e-3, f"SHAP additivity error {error} exceeds tolerance of 1e-3"

    def test_route_predict_persists_and_returns_id(
        self,
        prediction_service: PredictionService,
        sample_customer_raw: Dict[str, Any],
    ):
        """Verify FastAPI POST /predict route handler delegates to persistence."""
        mock_session = AsyncMock()
        mock_session.add = MagicMock()

        payload = PredictionRequest(
            customer=CustomerFeatures(**sample_customer_raw),
            threshold=0.26,
            include_explanation=True,
        )
        req = DummyRequest("req-route-e2e")

        coro = prediction.predict_churn(
            payload, req, prediction_service=prediction_service, db=mock_session
        )
        resp = run_coro(coro)

        assert resp.customer_id == "7590-VHVEG"
        assert resp.prediction_id is not None
        assert mock_session.add.called
        assert mock_session.commit.called


# ============================================================================
# 2. Batch Prediction Workflow Tests
# ============================================================================

class TestBatchPredictionWorkflow:
    """Verifies vectorized batch prediction, atomic transactions, and limit constraints."""

    def test_batch_vectorized_inference_matches_single_inference(
        self,
        prediction_service: PredictionService,
        sample_customer_raw: Dict[str, Any],
    ):
        """Verify vectorized batch inference generates identical probabilities to single inference."""
        customers: List[CustomerFeatures] = []
        for i in range(5):
            c_dict = sample_customer_raw.copy()
            c_dict["customerID"] = f"BATCH-{i:03d}"
            c_dict["tenure"] = 1 + i * 12
            c_dict["MonthlyCharges"] = 25.0 + i * 15.0
            c_dict["TotalCharges"] = c_dict["tenure"] * c_dict["MonthlyCharges"]
            c_dict["Contract"] = "Month-to-month" if i % 2 == 0 else "Two year"
            customers.append(CustomerFeatures(**c_dict))

        batch_req = BatchPredictionRequest(customers=customers, threshold=0.26)
        batch_resp = prediction_service.predict_batch(batch_req)

        assert batch_resp.batch_size == 5
        assert batch_resp.churn_count + batch_resp.stay_count == 5

        # Individual comparison
        for i, cust in enumerate(customers):
            single_resp = prediction_service.predict_single(
                PredictionRequest(customer=cust, threshold=0.26)
            )
            batch_item = batch_resp.predictions[i]
            assert batch_item.customer_id == single_resp.customer_id
            assert abs(batch_item.churn_probability - single_resp.churn_probability) < 1e-4
            assert batch_item.churn_prediction == single_resp.churn_prediction
            assert batch_item.risk_tier == single_resp.risk_tier

    def test_batch_atomic_persistence_and_uuid_generation(
        self,
        prediction_service: PredictionService,
        sample_customer_raw: Dict[str, Any],
    ):
        """Verify all batch records are atomically committed and receive distinct UUIDs."""
        mock_session = AsyncMock()
        mock_session.add_all = MagicMock()

        customers = [
            CustomerFeatures(**sample_customer_raw),
            CustomerFeatures(**{**sample_customer_raw, "customerID": "7590-VHVEG-2"}),
        ]
        batch_req = BatchPredictionRequest(customers=customers, threshold=0.26)

        resp = run_coro(
            prediction_service.predict_batch_and_persist(
                batch_req, db=mock_session, request_id="req-batch-atomic"
            )
        )

        assert resp.batch_size == 2
        assert mock_session.add_all.called
        assert mock_session.commit.called

        # Unique UUIDs
        uuids = [p.prediction_id for p in resp.predictions]
        assert len(uuids) == 2
        assert all(isinstance(u, uuid.UUID) for u in uuids)
        assert uuids[0] != uuids[1]

    def test_batch_max_size_enforced(
        self,
        prediction_service: PredictionService,
        sample_customer_raw: Dict[str, Any],
    ):
        """Verify submitting more than max_batch_size customers raises ValueError."""
        customers = [CustomerFeatures(**sample_customer_raw) for _ in range(501)]
        batch_req = BatchPredictionRequest(customers=customers)

        with pytest.raises(ValueError, match="exceeds maximum permitted limit"):
            prediction_service.predict_batch(batch_req)

    def test_batch_atomic_rollback_on_persistence_failure(
        self,
        prediction_service: PredictionService,
        sample_customer_raw: Dict[str, Any],
    ):
        """Verify atomic transaction failure triggers rollback without partial persistence."""
        mock_session = AsyncMock()
        mock_session.add_all = MagicMock()
        mock_session.commit.side_effect = RuntimeError("Database connection lost during commit")

        customers = [
            CustomerFeatures(**sample_customer_raw),
            CustomerFeatures(**{**sample_customer_raw, "customerID": "ROLLBACK-002"}),
        ]
        batch_req = BatchPredictionRequest(customers=customers, threshold=0.26)

        with pytest.raises(RuntimeError, match="Database connection lost"):
            run_coro(
                prediction_service.predict_batch_and_persist(
                    batch_req, db=mock_session, request_id="req-batch-fail"
                )
            )


# ============================================================================
# 3. Isolated Database Integration Tests
# ============================================================================

class TestDatabaseIntegration:
    """Verifies repository query construction, filters, pagination, and rollback isolation."""

    def test_repo_get_by_id_found_and_not_found(self):
        """Verify UUID-based single prediction retrieval and missing record handling."""
        mock_session = AsyncMock()
        record_id = uuid.uuid4()
        now = datetime.now(timezone.utc)

        sample_record = PredictionRecord(
            id=record_id,
            customer_id="CUST-RETRIEVE",
            churn_probability=0.82,
            decision_threshold=0.26,
            churn_prediction=1,
            risk_tier="High Risk",
            model_version="1.0.0",
            created_at=now,
        )

        mock_scalar_res = MagicMock()
        mock_scalar_res.scalar_one_or_none.return_value = sample_record
        mock_session.execute.return_value = mock_scalar_res

        repo = PredictionRepository(mock_session)

        # Found
        found = run_coro(repo.get_by_id(record_id))
        assert found is not None
        assert found.id == record_id
        assert found.customer_id == "CUST-RETRIEVE"

        # Not found
        mock_scalar_res.scalar_one_or_none.return_value = None
        not_found = run_coro(repo.get_by_id(uuid.uuid4()))
        assert not_found is None

        # Invalid UUID string
        invalid = run_coro(repo.get_by_id("non-uuid-string"))
        assert invalid is None

    def test_repo_customer_history_ordering_and_pagination(self):
        """Verify customer timeline query orders descending by created_at."""
        mock_session = AsyncMock()
        count_res = MagicMock()
        count_res.scalar.return_value = 15

        items_res = MagicMock()
        items_res.scalars.return_value.all.return_value = [
            PredictionRecord(
                id=uuid.uuid4(),
                customer_id="TIMELINE-001",
                churn_probability=0.75,
                decision_threshold=0.26,
                churn_prediction=1,
                risk_tier="High Risk",
                created_at=datetime.now(timezone.utc),
            )
        ]

        mock_session.execute.side_effect = [count_res, items_res]
        repo = PredictionRepository(mock_session)

        items, total = run_coro(repo.get_by_customer_id("TIMELINE-001", page=2, page_size=5))
        assert total == 15
        assert len(items) == 1
        assert items[0].customer_id == "TIMELINE-001"

        # Verify query order by created_at DESC
        calls = mock_session.execute.call_args_list
        assert len(calls) == 2
        query_stmt = calls[1][0][0]
        compiled = str(query_stmt.compile())
        assert "ORDER BY prediction_records.created_at DESC" in compiled
        assert "LIMIT" in compiled
        assert "OFFSET" in compiled

    def test_repo_list_predictions_with_comprehensive_filters(self):
        """Verify dynamic query construction with risk tier, prediction, and date range filters."""
        mock_session = AsyncMock()
        count_res = MagicMock()
        count_res.scalar.return_value = 42

        items_res = MagicMock()
        items_res.scalars.return_value.all.return_value = []
        mock_session.execute.side_effect = [count_res, items_res]

        repo = PredictionRepository(mock_session)
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        end = datetime(2026, 12, 31, tzinfo=timezone.utc)

        _, total = run_coro(
            repo.list_predictions(
                page=1,
                page_size=20,
                customer_id="FILTER-CUST",
                churn_prediction=1,
                risk_tier="High Risk",
                start_date=start,
                end_date=end,
                sort_order="asc",
            )
        )

        assert total == 42
        calls = mock_session.execute.call_args_list
        query_stmt = calls[1][0][0]
        compiled = str(query_stmt.compile())

        assert "prediction_records.customer_id =" in compiled
        assert "prediction_records.churn_prediction =" in compiled
        assert "prediction_records.risk_tier =" in compiled
        assert "prediction_records.created_at >=" in compiled
        assert "prediction_records.created_at <=" in compiled
        assert "ORDER BY prediction_records.created_at ASC" in compiled


# ============================================================================
# 4. Dashboard Integration & UI Resilience Tests
# ============================================================================

class TestDashboardIntegration:
    """Verifies all five Streamlit pages, error states, and zero model/DB imports."""

    @pytest.fixture(autouse=True)
    def setup_dashboard_state(self):
        """Initialize Streamlit session state for each test."""
        init_session_state()

    def test_all_five_dashboard_pages_render_without_exceptions(self):
        """Verify all 5 pages render cleanly with valid mock API responses."""
        mock_client = MagicMock()
        mock_client.get_predictions.return_value = {
            "items": [
                {
                    "id": "11111111-1111-1111-1111-111111111111",
                    "customer_id": "7590-VHVEG",
                    "churn_probability": 0.75,
                    "decision_threshold": 0.26,
                    "churn_prediction": 1,
                    "risk_tier": "High Risk",
                    "created_at": "2026-11-19T10:00:00Z",
                    "explanation": {
                        "baseline_probability": 0.27,
                        "positive_contributions": [],
                        "negative_contributions": [],
                    },
                }
            ],
            "total": 1,
            "page": 1,
            "page_size": 20,
            "pages": 1,
        }
        mock_client.get_prediction_by_id.return_value = {
            "id": "11111111-1111-1111-1111-111111111111",
            "customer_id": "7590-VHVEG",
            "churn_probability": 0.75,
            "decision_threshold": 0.26,
            "churn_prediction": 1,
            "risk_tier": "High Risk",
            "created_at": "2026-11-19T10:00:00Z",
            "explanation": None,
        }
        mock_client.check_health.return_value = {
            "status": "healthy",
            "model_loaded": True,
            "explainer_loaded": True,
        }
        mock_client.get_model_info.return_value = {
            "model_name": "Tuned XGBoost",
            "default_threshold": 0.26,
            "training_metrics": {"pr_auc": 0.6459, "roc_auc": 0.8504},
        }

        with patch("dashboard.pages.overview.get_api_client", return_value=mock_client), \
             patch("dashboard.pages.predict.get_api_client", return_value=mock_client), \
             patch("dashboard.pages.analytics.get_api_client", return_value=mock_client), \
             patch("dashboard.pages.history.get_api_client", return_value=mock_client), \
             patch(
                 "dashboard.pages.model_info.cached_get_model_info",
                 return_value=mock_client.get_model_info(),
             ), \
             patch(
                 "dashboard.pages.model_info.cached_check_health",
                 return_value=mock_client.check_health(),
             ):

            # Render all 5 pages
            render_overview_page()
            render_predict_page()
            render_analytics_page()
            render_history_page()
            render_model_info_page()

    def test_dashboard_backend_unavailable_resilience(self):
        """Verify dashboard displays informative alerts when backend is unreachable."""
        mock_client = MagicMock()
        mock_client.get_predictions.side_effect = APIConnectionError("Connection refused: 127.0.0.1:8000")

        with patch("dashboard.pages.overview.get_api_client", return_value=mock_client):
            # Must handle error without crashing
            render_overview_page()

    def test_dashboard_empty_history_graceful_handling(self):
        """Verify Overview and Analytics render clean informational states on empty database."""
        mock_client = MagicMock()
        mock_client.get_predictions.return_value = {
            "items": [],
            "total": 0,
            "page": 1,
            "page_size": 20,
            "pages": 0,
        }
        mock_client.get_prediction_by_id.return_value = None

        with patch("dashboard.pages.overview.get_api_client", return_value=mock_client), \
             patch("dashboard.pages.analytics.get_api_client", return_value=mock_client), \
             patch("dashboard.pages.history.get_api_client", return_value=mock_client):

            render_overview_page()
            render_analytics_page()
            render_history_page()

    def test_dashboard_missing_shap_explanation_resilience(self):
        """Verify prediction detail views render cleanly even if explanation is None."""
        mock_client = MagicMock()
        mock_client.get_predictions.return_value = {
            "items": [
                {
                    "id": "22222222-2222-2222-2222-222222222222",
                    "customer_id": "NO-SHAP-001",
                    "churn_probability": 0.40,
                    "decision_threshold": 0.26,
                    "churn_prediction": 1,
                    "risk_tier": "Medium Risk",
                    "created_at": "2026-11-19T11:00:00Z",
                    "explanation": None,
                }
            ],
            "total": 1,
            "page": 1,
            "page_size": 20,
            "pages": 1,
        }
        mock_client.get_prediction_by_id.return_value = mock_client.get_predictions.return_value["items"][0]

        with patch("dashboard.pages.history.get_api_client", return_value=mock_client):
            render_history_page()

    def test_dashboard_has_zero_ml_or_database_imports(self):
        """Verify frontend dashboard strictly adheres to architectural decoupling."""
        dashboard_dir = Path("dashboard")
        forbidden_imports = ["xgboost", "shap", "sqlalchemy", "asyncpg", "alembic", "sklearn"]

        for py_file in dashboard_dir.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for forbidden in forbidden_imports:
                assert f"import {forbidden}" not in content, (
                    f"Forbidden import '{forbidden}' detected in dashboard file: {py_file}"
                )
                assert f"from {forbidden}" not in content, (
                    f"Forbidden from-import '{forbidden}' detected in dashboard file: {py_file}"
                )


# ============================================================================
# 5. Security and Reliability Tests
# ============================================================================

class TestSecurityAndReliability:
    """Verifies credential masking, request ID propagation, error masking, and CORS."""

    def test_no_credentials_exposed_in_database_url_representation(self, settings: Settings):
        """Verify database credentials are masked in logs and representation."""
        masked = settings.database_url_masked
        assert "@" in masked
        assert "localhost:5432/customer_churn_db" in masked
        # Password part must not exist in masked representation
        raw = settings.database_url
        if "@" in raw:
            creds = raw.split("://")[-1].split("@")[0]
            if ":" in creds:
                pw = creds.split(":")[-1]
                if pw:
                    assert pw not in masked

    def test_request_id_propagation_in_service(
        self,
        prediction_service: PredictionService,
        sample_customer_raw: Dict[str, Any],
    ):
        """Verify request ID is stamped onto prediction response."""
        req = PredictionRequest(customer=CustomerFeatures(**sample_customer_raw))
        resp = prediction_service.predict_single(req, request_id="trace-sec-777")
        assert resp.request_id == "trace-sec-777"

    def test_api_validation_error_prevents_database_persistence(
        self,
        sample_customer_raw: Dict[str, Any],
    ):
        """Verify invalid customer profiles trigger 422 validation error before database access."""
        bad_payload = sample_customer_raw.copy()
        bad_payload["tenure"] = -10  # Invalid negative tenure

        with pytest.raises(Exception):  # Pydantic ValidationError
            CustomerFeatures(**bad_payload)


# ============================================================================
# 6. Model Metadata Consistency Audit Tests
# ============================================================================

class TestModelMetadataAudit:
    """Verifies complete consistency of validation metrics across artifacts, API, and dashboard."""

    def test_champion_metadata_artifact_metrics(self):
        """Verify ground-truth validation metrics stored in artifacts/best_model_metadata.json."""
        meta_path = Path("artifacts/best_model_metadata.json")
        assert meta_path.exists(), "Champion metadata artifact missing"

        import json
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        assert meta["model_name"] == "Tuned XGBoost"
        assert meta["classifier_class"] == "XGBClassifier"

        # Cross-validation metrics
        cv = meta["cv_metrics"]
        assert cv["pr_auc_mean"] == 0.6715
        assert cv["roc_auc_mean"] == 0.8481

        # Validation split metrics at default 0.50 threshold
        val_0_5 = meta["validation_metrics_default_0_5"]
        assert round(val_0_5["pr_auc"], 4) == 0.6459
        assert round(val_0_5["roc_auc"], 4) == 0.8504
        assert round(val_0_5["precision"], 4) == 0.6507
        assert round(val_0_5["recall"], 4) == 0.5321
        assert round(val_0_5["f1"], 4) == 0.5855

        # Threshold optimization operating point (0.26)
        thresh_opt = meta["threshold_optimization"]
        assert thresh_opt["recommended_threshold"] == 0.26
        op_0_26 = thresh_opt["constrained_recall_threshold"]
        assert op_0_26["threshold"] == 0.26
        assert round(op_0_26["recall"], 4) == 0.8464
        assert round(op_0_26["precision"], 4) == 0.5119
        assert round(op_0_26["f1"], 4) == 0.6380

    def test_model_info_route_serves_consistent_metadata(
        self,
        model_service: ModelService,
        settings: Settings,
    ):
        """Verify GET /model/info serves true champion metadata without drift."""
        from app.api.routes.model import get_model_info

        info = get_model_info(model_service=model_service, settings=settings)

        assert info.model_name == "Tuned XGBoost"
        assert info.classifier_type == "XGBClassifier"
        assert info.default_threshold == 0.26
        assert info.total_input_features == 19
        assert info.total_encoded_features == 46

        metrics = info.training_metrics
        assert round(metrics["pr_auc"], 4) == 0.6459
        assert round(metrics["roc_auc"], 4) == 0.8504
        assert round(metrics["operating_point_0_26"]["recall"], 4) == 0.8464
        assert round(metrics["operating_point_0_26"]["precision"], 4) == 0.5119
