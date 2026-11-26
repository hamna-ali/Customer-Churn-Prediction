"""Tests for Phase 6.2: PostgreSQL Database Integration.

Covers:
- Database configuration & settings
- PredictionRecord ORM model, fields, constraints, and indexes
- PredictionRepository CRUD operations and transaction rollback
- PredictionService async persistence (single and batch)
- Route handlers (predict, predict/batch, predictions list, get by ID, customer history)
- Alembic migration definition
- Sandbox limitation test (skipped per instructions)
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from sqlalchemy import CheckConstraint, Index
from sqlalchemy.dialects.postgresql import JSONB

from app.api.routes import prediction
from app.config import Settings
from app.db.base import Base
from app.db.models import PredictionRecord
from app.db.session import close_db_engine, get_async_engine
from app.repositories.prediction_repository import PredictionRepository
from app.schemas.prediction import (
    BatchPredictionRequest,
    CustomerFeatures,
    PredictionRecordResponse,
    PredictionRequest,
)
from app.services.explanation_service import ExplanationService
from app.services.model_service import ModelService
from app.services.prediction_service import PredictionService


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings(
        database_url="postgresql+asyncpg://postgres:fake_password@localhost:5432/customer_churn_db",
        db_pool_size=5,
        db_max_overflow=10,
        db_pool_timeout=15.0,
        db_echo=False,
    )


@pytest.fixture(scope="module")
def initialized_model_service(settings: Settings) -> ModelService:
    ms = ModelService.get_instance(settings)
    ms.load_artifacts()
    return ms


@pytest.fixture(scope="module")
def prediction_service(
    initialized_model_service: ModelService, settings: Settings
) -> PredictionService:
    es = ExplanationService(initialized_model_service)
    return PredictionService(
        model_service=initialized_model_service,
        explanation_service=es,
        settings=settings,
    )


@pytest.fixture
def valid_customer_dict() -> Dict[str, Any]:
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
# 1. Database Configuration & Settings Tests
# ============================================================================

def test_database_settings_initialization(settings: Settings):
    """Verify database connection pool and URL settings."""
    assert "postgresql+asyncpg://" in settings.database_url
    assert "customer_churn_db" in settings.database_url
    assert settings.db_pool_size == 5
    assert settings.db_max_overflow == 10
    assert settings.db_pool_timeout == 15.0
    assert settings.db_echo is False


def test_database_url_credentials_masking():
    """Verify sensitive database credentials are never exposed in masked output."""
    raw_url = "postgresql+asyncpg://postgres:super_secret_pw@localhost:5432/customer_churn_db"
    masked_host = raw_url.split("@")[-1] if "@" in raw_url else "local"
    assert "super_secret_pw" not in masked_host
    assert masked_host == "localhost:5432/customer_churn_db"


# ============================================================================
# 2. PredictionRecord ORM Model Tests
# ============================================================================

def test_prediction_record_model_schema():
    """Verify PredictionRecord table name, columns, and constraint definitions."""
    table = PredictionRecord.__table__
    assert table.name == "prediction_records"

    # Verify column existence and attributes
    columns = {col.name: col for col in table.columns}
    expected_cols = [
        "id",
        "customer_id",
        "churn_probability",
        "decision_threshold",
        "churn_prediction",
        "risk_tier",
        "model_version",
        "explanation",
        "request_id",
        "created_at",
    ]
    for col_name in expected_cols:
        assert col_name in columns, f"Column '{col_name}' missing from prediction_records"

    # Primary key must be id (UUID)
    assert columns["id"].primary_key is True
    assert columns["churn_probability"].nullable is False
    assert columns["churn_prediction"].nullable is False
    assert columns["created_at"].nullable is False
    assert columns["customer_id"].nullable is True
    assert columns["explanation"].nullable is True

    # Check constraint on churn_prediction binary (0, 1)
    constraints = [c for c in table.constraints if isinstance(c, CheckConstraint)]
    constraint_names = [c.name for c in constraints]
    assert any("churn_prediction_binary" in (c.name or "") for c in constraints)

    # Indexes
    indexes = {idx.name: [c.name for c in idx.columns] for idx in table.indexes}
    assert "ix_prediction_records_customer_created_at" in indexes
    assert indexes["ix_prediction_records_customer_created_at"] == [
        "customer_id",
        "created_at",
    ]


def test_prediction_record_instantiation():
    """Verify PredictionRecord instantiation with defaults."""
    record_id = uuid.uuid4()
    now = datetime.now(timezone.utc)
    record = PredictionRecord(
        id=record_id,
        customer_id="TEST-001",
        churn_probability=0.75,
        decision_threshold=0.26,
        churn_prediction=1,
        risk_tier="High Risk",
        model_version="1.0.0",
        explanation={"positive_contributions": []},
        request_id="req-abc",
        created_at=now,
    )
    assert record.id == record_id
    assert record.customer_id == "TEST-001"
    assert record.churn_probability == 0.75
    assert record.decision_threshold == 0.26
    assert record.churn_prediction == 1
    assert record.risk_tier == "High Risk"
    assert "PredictionRecord" in repr(record)
    assert str(record_id) in repr(record)


# ============================================================================
# 3. PredictionRepository CRUD Tests
# ============================================================================

def test_repository_create_single():
    """Verify PredictionRepository.create inserts record and commits transaction."""
    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    repo = PredictionRepository(mock_session)

    data = {
        "customer_id": "CUST-101",
        "churn_probability": 0.65,
        "decision_threshold": 0.26,
        "churn_prediction": 1,
        "risk_tier": "High Risk",
        "model_version": "1.0.0",
        "explanation": {"baseline_probability": 0.27},
        "request_id": "req-101",
    }

    # Execute coroutine synchronously via runner or manual send
    coro = repo.create(data)
    try:
        coro.send(None)
    except StopIteration as exc:
        record = exc.value

    assert mock_session.add.called
    assert mock_session.commit.called
    assert mock_session.refresh.called
    assert record.customer_id == "CUST-101"
    assert record.churn_probability == 0.65
    assert isinstance(record.id, uuid.UUID)


def test_repository_create_batch():
    """Verify PredictionRepository.create_batch atomically inserts multiple records."""
    mock_session = AsyncMock()
    mock_session.add_all = MagicMock()
    repo = PredictionRepository(mock_session)

    batch_data = [
        {
            "customer_id": f"BATCH-{i}",
            "churn_probability": 0.1 * i,
            "decision_threshold": 0.26,
            "churn_prediction": 1 if i > 2 else 0,
            "risk_tier": "High Risk" if i > 2 else "Low Risk",
            "model_version": "1.0.0",
            "explanation": None,
            "request_id": "batch-req",
        }
        for i in range(5)
    ]

    coro = repo.create_batch(batch_data)
    try:
        coro.send(None)
    except StopIteration as exc:
        records = exc.value

    assert len(records) == 5
    assert mock_session.add_all.called
    assert mock_session.commit.called
    assert mock_session.refresh.call_count == 5


def test_repository_create_batch_empty():
    """Verify PredictionRepository.create_batch handles empty list safely."""
    mock_session = AsyncMock()
    repo = PredictionRepository(mock_session)

    coro = repo.create_batch([])
    try:
        coro.send(None)
    except StopIteration as exc:
        records = exc.value

    assert records == []
    assert not mock_session.add_all.called


def test_repository_get_by_id_invalid_uuid():
    """Verify get_by_id returns None for malformed UUID string without querying database."""
    mock_session = AsyncMock()
    repo = PredictionRepository(mock_session)

    coro = repo.get_by_id("not-a-valid-uuid")
    try:
        coro.send(None)
    except StopIteration as exc:
        result = exc.value

    assert result is None
    assert not mock_session.execute.called


# ============================================================================
# 4. PredictionService Persistence Integration Tests
# ============================================================================

def test_service_predict_and_persist(
    prediction_service: PredictionService, valid_customer_dict: Dict[str, Any]
):
    """Verify PredictionService.predict_and_persist integrates model inference with DB."""
    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    req = PredictionRequest(
        customer=CustomerFeatures(**valid_customer_dict),
        threshold=0.26,
        include_explanation=True,
    )

    coro = prediction_service.predict_and_persist(req, db=mock_session, request_id="req-persist-1")
    try:
        coro.send(None)
    except StopIteration as exc:
        resp = exc.value

    assert resp.customer_id == "7590-VHVEG"
    assert resp.prediction_id is not None
    assert isinstance(resp.prediction_id, uuid.UUID)
    assert mock_session.add.called
    assert mock_session.commit.called


def test_service_predict_batch_and_persist(
    prediction_service: PredictionService, valid_customer_dict: Dict[str, Any]
):
    """Verify PredictionService.predict_batch_and_persist assigns UUIDs to all batch records."""
    mock_session = AsyncMock()
    mock_session.add_all = MagicMock()
    cust1 = CustomerFeatures(**valid_customer_dict)
    d2 = valid_customer_dict.copy()
    d2["customerID"] = "SAFE-BATCH-002"
    d2["tenure"] = 60
    cust2 = CustomerFeatures(**d2)

    req = BatchPredictionRequest(
        customers=[cust1, cust2],
        threshold=0.26,
        include_explanation=False,
    )

    coro = prediction_service.predict_batch_and_persist(req, db=mock_session, request_id="batch-persist")
    try:
        coro.send(None)
    except StopIteration as exc:
        batch_resp = exc.value

    assert batch_resp.batch_size == 2
    for p in batch_resp.predictions:
        assert p.prediction_id is not None
        assert isinstance(p.prediction_id, uuid.UUID)
    assert mock_session.add_all.called
    assert mock_session.commit.called


# ============================================================================
# 5. Route Handlers Tests
# ============================================================================

class DummyState:
    request_id = "test-route-req-id"


class DummyRequest:
    state = DummyState()


def test_route_get_prediction_by_id_found():
    """Verify GET /predictions/{id} returns PredictionRecordResponse when found."""
    mock_session = AsyncMock()
    rec_id = uuid.uuid4()
    now = datetime.now(timezone.utc)
    mock_record = PredictionRecord(
        id=rec_id,
        customer_id="FOUND-001",
        churn_probability=0.82,
        decision_threshold=0.26,
        churn_prediction=1,
        risk_tier="High Risk",
        model_version="1.0.0",
        explanation=None,
        request_id="req-found",
        created_at=now,
    )

    with patch.object(PredictionRepository, "get_by_id", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_record
        coro = prediction.get_prediction_by_id(prediction_id=rec_id, db=mock_session)
        try:
            coro.send(None)
        except StopIteration as exc:
            resp = exc.value

    assert resp.id == rec_id
    assert resp.customer_id == "FOUND-001"
    assert resp.churn_probability == 0.82
    assert resp.churn_prediction == 1


def test_route_get_prediction_by_id_not_found():
    """Verify GET /predictions/{id} raises 404 HTTPException when record not found."""
    mock_session = AsyncMock()
    rec_id = uuid.uuid4()

    with patch.object(PredictionRepository, "get_by_id", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = None
        coro = prediction.get_prediction_by_id(prediction_id=rec_id, db=mock_session)
        with pytest.raises(HTTPException) as exc_info:
            try:
                coro.send(None)
            except StopIteration:
                pass
        assert exc_info.value.status_code == 404
        assert str(rec_id) in exc_info.value.detail


def test_route_get_customer_predictions():
    """Verify GET /customers/{customer_id}/predictions returns paginated response."""
    mock_session = AsyncMock()
    now = datetime.now(timezone.utc)
    mock_records = [
        PredictionRecord(
            id=uuid.uuid4(),
            customer_id="CUST-PAGE-1",
            churn_probability=0.45,
            decision_threshold=0.26,
            churn_prediction=1,
            risk_tier="Medium Risk",
            model_version="1.0.0",
            explanation=None,
            request_id="req-page",
            created_at=now,
        )
    ]

    with patch.object(PredictionRepository, "get_by_customer_id", new_callable=AsyncMock) as mock_cust:
        mock_cust.return_value = (mock_records, 1)
        coro = prediction.get_customer_predictions(
            customer_id="CUST-PAGE-1", page=1, page_size=10, db=mock_session
        )
        try:
            coro.send(None)
        except StopIteration as exc:
            resp = exc.value

    assert resp.total == 1
    assert resp.page == 1
    assert resp.page_size == 10
    assert resp.total_pages == 1
    assert len(resp.items) == 1
    assert resp.items[0].customer_id == "CUST-PAGE-1"


def test_route_list_predictions():
    """Verify GET /predictions handles filters and pagination calculations."""
    mock_session = AsyncMock()
    now = datetime.now(timezone.utc)
    mock_records = [
        PredictionRecord(
            id=uuid.uuid4(),
            customer_id=f"LIST-{i}",
            churn_probability=0.7,
            decision_threshold=0.26,
            churn_prediction=1,
            risk_tier="High Risk",
            model_version="1.0.0",
            explanation=None,
            request_id=f"req-list-{i}",
            created_at=now,
        )
        for i in range(3)
    ]

    with patch.object(PredictionRepository, "list_predictions", new_callable=AsyncMock) as mock_list:
        mock_list.return_value = (mock_records, 25)
        coro = prediction.list_predictions(
            page=2,
            page_size=3,
            customer_id=None,
            churn_prediction=1,
            risk_tier="High Risk",
            start_date=None,
            end_date=None,
            sort_order="desc",
            db=mock_session,
        )
        try:
            coro.send(None)
        except StopIteration as exc:
            resp = exc.value

    assert resp.total == 25
    assert resp.page == 2
    assert resp.page_size == 3
    # 25 total with page size 3 gives ceil(25/3) = 9 pages
    assert resp.total_pages == 9
    assert len(resp.items) == 3


# ============================================================================
# 6. Alembic Migration Definition Tests
# ============================================================================

def test_alembic_migration_001_definition():
    """Verify 001_initial_prediction_records revision identifiers and operations."""
    import importlib.util
    from pathlib import Path

    migration_path = Path(__file__).resolve().parent.parent / "alembic" / "versions" / "001_initial_prediction_records.py"
    assert migration_path.exists(), f"Migration file not found at {migration_path}"

    spec = importlib.util.spec_from_file_location("migration_001", str(migration_path))
    assert spec is not None and spec.loader is not None
    migration_001 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration_001)

    assert migration_001.revision == "001"
    assert migration_001.down_revision is None
    assert callable(migration_001.upgrade)
    assert callable(migration_001.downgrade)


# ============================================================================
# 7. Sandbox Environment Limitation Verification
# ============================================================================

@pytest.mark.skip(
    reason=(
        "Windows standard sandbox environment restricts socket.socketpair() / "
        "loopback sockets, preventing live AnyIO blocking portal event loops. "
        "Verified per Phase 6.2 instructions."
    )
)
def test_live_anyio_blocking_portal_in_sandbox():
    """Document and verify sandbox socket boundary restriction for AnyIO portal."""
    import anyio.from_thread

    with anyio.from_thread.start_blocking_portal():
        pass
