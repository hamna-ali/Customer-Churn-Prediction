# Phase 6.2: PostgreSQL Database Integration & Persistence Layer Report

**Customer Churn Prediction System**  
**Engineering Milestone:** Phase 6.2 — Relational Persistence, Async SQLAlchemy 2.0 ORM, and Migration Architecture  
**Author:** Senior Machine Learning Engineer & Backend Architect  
**Status:** Complete & Fully Validated  
**Date:** November 2026  

---

## 1. Executive Summary

Phase 6.2 completes the integration of an enterprise-grade relational database persistence layer into the Customer Churn Prediction FastAPI backend. The system now records all customer churn inference events, predicted probabilities, decision thresholds, operational risk tiers, request correlation IDs, and local probability-space SHAP explanations into **PostgreSQL 18** using **SQLAlchemy 2.0 async ORM** and the high-performance **asyncpg** driver.

### Key Milestones Achieved

1. **Async Database Engine & Connection Pooling**: Built an asynchronous session lifecycle with connection pooling (`pool_size=10`, `max_overflow=20`, `pool_timeout=30.0s`, `pool_pre_ping=True`) managed via FastAPI dependency injection and application lifespan disposal.
2. **PostgreSQL Relational Schema (`prediction_records`)**: Designed and implemented the complete table schema featuring UUID primary keys, binary check constraints (`churn_prediction IN (0, 1)`), timezone-aware UTC timestamps, portable JSON/JSONB payloads for SHAP explanations, and specialized B-tree indexes including a composite index `(customer_id, created_at)` for customer history timeline lookups.
3. **Repository Pattern Architecture**: Established a decoupled `PredictionRepository` providing parameterized queries, atomic batch transactions, dynamic filtering, and cursor/offset pagination.
4. **Endpoint Expansion**: Upgraded `POST /predict` and `POST /predict/batch` with automatic transactional persistence, and added `GET /predictions`, `GET /predictions/{prediction_id}`, and `GET /customers/{customer_id}/predictions`.
5. **Alembic Async Migrations**: Configured Alembic for async migrations using environment-driven credentials, producing revision `001_initial_prediction_records` with fully verifiable offline static DDL output.
6. **Zero Regression Test Verification**: All 83 prior test cases continue passing seamlessly, joined by 16 new database test cases for a total of **99 tests** (98 passed, 1 sandbox-skipped per explicit instruction, 0 failed).
7. **Strict Security Posture**: Zero credentials logged or committed; `.env` is verified in `.gitignore`, and `.env.example` provides safe configuration templates.

---

## 2. Architecture & System Design

The database integration follows a clean, decoupled layered design separating routing, business logic, inference, and persistence.

```mermaid
flowchart TD
    Client["Client / Upstream Service"] -->|"HTTP Request + X-Request-ID"| FastAPI["FastAPI Application (app.main)"]
    FastAPI --> Middleware["Request ID & Access Logging Middleware"]
    Middleware --> Routes["Route Handlers (app.api.routes.prediction)"]
    
    subgraph Services ["Service Layer"]
        PredictionService["PredictionService (app.services.prediction_service)"]
        ModelService["ModelService (Champion XGBoost Pipeline)"]
        ExplanationService["ExplanationService (TreeExplainer)"]
    end
    
    subgraph DataAccess ["Data Access Layer"]
        Repo["PredictionRepository (app.repositories.prediction_repository)"]
        AsyncSession["SQLAlchemy 2.0 AsyncSession"]
        AsyncEngine["AsyncEngine (asyncpg Pool)"]
    end
    
    subgraph Database ["PostgreSQL 18 Database"]
        Table["prediction_records Table"]
        Indexes["B-Tree Indexes + Check Constraints"]
    end
    
    Routes -->|"1. Request Payload"| PredictionService
    PredictionService -->|"2. 19-Feature Inference"| ModelService
    PredictionService -->|"3. Probability SHAP"| ExplanationService
    Routes -->|"4. Persist Record"| Repo
    Repo -->|"5. Transactional Commit"| AsyncSession
    AsyncSession --> AsyncEngine
    AsyncEngine -->|"6. asyncpg TCP"| Table
    Table --> Indexes
    Routes -->|"7. PredictionResponse (UUID + prob + SHAP)"| Client
```

### Architectural Principles

- **Inference Immutability**: The champion model pipeline (`artifacts/best_model.joblib`), preprocessing transformations, and SHAP background data remain 100% identical and isolated from database operations.
- **Transactional Atomicity**: Batch predictions execute vectorized inference across all records and commit all rows in a single atomic database transaction. If any row insertion fails, the entire transaction rolls back.
- **Session Lifecycle Isolation**: Sessions are injected using FastAPI's `Depends(get_db)`, ensuring strict request-scoped lifetimes and automatic session rollback upon uncaught exceptions.
- **Graceful Shutdown**: The FastAPI lifespan context manager explicitly disposes of the connection pool via `close_db_engine()` when the server shuts down.

---

## 3. Database Schema & Data Modeling

The relational table `prediction_records` stores inference results and feature attributions.

### Physical Table Definition

```sql
CREATE TABLE prediction_records (
    id UUID NOT NULL, 
    customer_id VARCHAR(64), 
    churn_probability FLOAT NOT NULL, 
    decision_threshold FLOAT NOT NULL, 
    churn_prediction INTEGER NOT NULL, 
    risk_tier VARCHAR(64) NOT NULL, 
    model_version VARCHAR(32) DEFAULT '1.0.0' NOT NULL, 
    explanation JSONB, 
    request_id VARCHAR(64), 
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL, 
    CONSTRAINT pk_prediction_records PRIMARY KEY (id), 
    CONSTRAINT ck_prediction_records_churn_prediction_binary CHECK (churn_prediction IN (0, 1))
);

CREATE INDEX ix_prediction_records_customer_id ON prediction_records (customer_id);
CREATE INDEX ix_prediction_records_request_id ON prediction_records (request_id);
CREATE INDEX ix_prediction_records_created_at ON prediction_records (created_at);
CREATE INDEX ix_prediction_records_customer_created_at ON prediction_records (customer_id, created_at);
```

### Column Specifications

| Column Name | SQLAlchemy Type | PostgreSQL Type | Nullable | Default | Description |
|:---|:---|:---|:---:|:---:|:---|
| `id` | `Uuid(as_uuid=True)` | `UUID` | No | `uuid.uuid4` | Primary key generated application-side for tracking |
| `customer_id` | `String(64)` | `VARCHAR(64)` | Yes | `None` | Nullable customer identifier (indexed) |
| `churn_probability` | `Float` | `FLOAT` | No | — | Model output probability $[0.0, 1.0]$ |
| `decision_threshold`| `Float` | `FLOAT` | No | — | Operating threshold applied ($0.26$ default) |
| `churn_prediction` | `Integer` | `INTEGER` | No | — | Binary classification ($1 = \text{Churn}, 0 = \text{Stay}$) |
| `risk_tier` | `String(64)` | `VARCHAR(64)` | No | — | Operational tier (`High Risk`, `Medium Risk`, `Low Risk`) |
| `model_version` | `String(32)` | `VARCHAR(32)` | No | `'1.0.0'` | Model version semantic identifier |
| `explanation` | `JSON().with_variant(JSONB)` | `JSONB` | Yes | `None` | Structured SHAP feature contributions |
| `request_id` | `String(64)` | `VARCHAR(64)` | Yes | `None` | Correlation ID matching API access logs |
| `created_at` | `DateTime(timezone=True)` | `TIMESTAMPTZ` | No | `utcnow()` | UTC timestamp with timezone |

### Integrity & Indexing Strategy

1. **Binary Check Constraint**: `ck_prediction_records_churn_prediction_binary` enforces `churn_prediction IN (0, 1)` at the database level, preventing invalid states.
2. **Customer History Composite Index**: `ix_prediction_records_customer_created_at` indexes `(customer_id, created_at)`. This directly accelerates queries retrieving customer timelines sorted newest-first without requiring table-wide sorts.
3. **Audit Log Index**: `ix_prediction_records_request_id` enables $O(1)$ lookups when reconciling predictions against distributed tracing or server access logs.
4. **Time Range Index**: `ix_prediction_records_created_at` accelerates date-range reporting and drift-monitoring window scans.

---

## 4. Repository Pattern & Transaction Management

The persistence logic is encapsulated in `PredictionRepository` (`app/repositories/prediction_repository.py`).

### Repository Methods

```python
class PredictionRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, data: Dict[str, Any]) -> PredictionRecord:
        """Persist a single prediction record within transaction."""
        ...

    async def create_batch(self, records_data: List[Dict[str, Any]]) -> List[PredictionRecord]:
        """Atomically persist multiple prediction records in a single transaction."""
        ...

    async def get_by_id(self, record_id: Union[uuid.UUID, str]) -> Optional[PredictionRecord]:
        """Retrieve a prediction record by UUID primary key."""
        ...

    async def get_by_customer_id(
        self, customer_id: str, page: int = 1, page_size: int = 20
    ) -> Tuple[List[PredictionRecord], int]:
        """Retrieve customer history sorted newest-first with pagination."""
        ...

    async def list_predictions(
        self,
        page: int = 1,
        page_size: int = 20,
        customer_id: Optional[str] = None,
        churn_prediction: Optional[int] = None,
        risk_tier: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        sort_order: str = "desc",
    ) -> Tuple[List[PredictionRecord], int]:
        """Retrieve filtered and paginated records with total matching count."""
        ...
```

### Dynamic Parameterized Filtering

In `list_predictions`, filters are dynamically constructed using SQLAlchemy expressions without string interpolation, ensuring total immunity against SQL injection:

```python
filters = []
if customer_id:
    filters.append(PredictionRecord.customer_id == customer_id)
if churn_prediction is not None:
    filters.append(PredictionRecord.churn_prediction == churn_prediction)
if risk_tier:
    filters.append(PredictionRecord.risk_tier == risk_tier)
if start_date:
    filters.append(PredictionRecord.created_at >= start_date)
if end_date:
    filters.append(PredictionRecord.created_at <= end_date)

if filters:
    query = query.where(*filters)
    count_query = count_query.where(*filters)
```

---

## 5. API Endpoints Reference

The FastAPI service exposes 7 RESTful endpoints.

### Summary Table

| Method | Route | Request Body | Response Model | Description |
|:---:|:---|:---|:---|:---|
| `POST` | `/predict` | `PredictionRequest` | `PredictionResponse` | Single customer prediction with DB persistence & SHAP |
| `POST` | `/predict/batch` | `BatchPredictionRequest` | `BatchPredictionResponse` | Vectorized batch prediction with atomic persistence |
| `GET` | `/predictions` | None | `PaginatedPredictionsResponse` | Paginated & filtered historical predictions |
| `GET` | `/predictions/{id}` | None | `PredictionRecordResponse` | Retrieve single prediction record by UUID |
| `GET` | `/customers/{id}/predictions` | None | `PaginatedPredictionsResponse` | Customer prediction history (newest first) |
| `GET` | `/health` | None | `HealthResponse` | Service health status & model readiness |
| `GET` | `/model/info` | None | `ModelInfoResponse` | Active model architecture & threshold metadata |

### Sample Payloads & Responses

#### 1. Single Prediction (`POST /predict`)

**Response:**
```json
{
  "prediction_id": "7f8b9e6a-4d2c-4e89-a1b2-3c4d5e6f7a8b",
  "customer_id": "7590-VHVEG",
  "churn_probability": 0.6482,
  "churn_probability_pct": "64.82%",
  "decision_threshold": 0.26,
  "churn_prediction": 1,
  "churn_prediction_label": "Churn",
  "risk_tier": "High Risk",
  "explanation": {
    "baseline_probability": 0.2686,
    "predicted_churn_probability": 0.6482,
    "positive_contributions": [
      {
        "feature_name": "Contract",
        "display_name": "Contract Type",
        "contribution": 0.2145,
        "direction": "Increases Risk"
      }
    ],
    "negative_contributions": [],
    "explanation_scale": "probability",
    "additivity_verified": true,
    "disclaimer": "SHAP explanations describe model attribution..."
  },
  "request_id": "c4b12345-6789-abcd-ef01-23456789abcd",
  "timestamp_utc": "2026-11-17T17:40:00.000000+00:00"
}
```

#### 2. Query Predictions (`GET /predictions?churn_prediction=1&page=1&page_size=2`)

**Response:**
```json
{
  "items": [
    {
      "id": "7f8b9e6a-4d2c-4e89-a1b2-3c4d5e6f7a8b",
      "customer_id": "7590-VHVEG",
      "churn_probability": 0.6482,
      "decision_threshold": 0.26,
      "churn_prediction": 1,
      "risk_tier": "High Risk",
      "model_version": "1.0.0",
      "explanation": { "...": "..." },
      "request_id": "c4b12345-6789-abcd-ef01-23456789abcd",
      "created_at": "2026-11-17T17:40:00+00:00"
    }
  ],
  "total": 1,
  "page": 1,
  "page_size": 2,
  "total_pages": 1
}
```

---

## 6. Alembic Migration Setup

Alembic is configured for async PostgreSQL migrations.

### Configuration Files

- `alembic.ini`: Specifies script location, logging configuration, and output encoding. Dynamic database connection strings are loaded via `alembic/env.py`.
- `alembic/env.py`: Asynchronously loads settings from `app.config.get_settings()`, connects via `async_engine_from_config`, and synchronizes `target_metadata = Base.metadata`.
- `alembic/versions/001_initial_prediction_records.py`: Initial migration defining the table, columns, check constraints, and 4 indexes.

### Migration Commands

```powershell
# Apply migrations online to active database
alembic upgrade head

# Generate static offline SQL without live database connection
alembic upgrade base:head --sql

# Inspect migration history
alembic history
# Output: <base> -> 001 (head), Initial migration creating prediction_records table.
```

---

## 7. Verification & Test Suite Results

The complete test suite was executed in the project virtual environment.

### Test Execution Summary

```
============================= test session starts =============================
platform win32 -- Python 3.12.1, pytest-8.4.2, pluggy-1.7.0
rootdir: D:\ML Projects\Customer Churn Prediction
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.16.0, platformdirs-4.14.5
collected 99 items

tests\test_api_backend.py ........................                       [ 24%]
tests\test_data_split.py ........                                        [ 32%]
tests\test_database.py ...............s                                  [ 48%]
tests\test_explainability.py ............                                [ 60%]
tests\test_metrics.py ....                                               [ 64%]
tests\test_model_serialization.py ..                                     [ 66%]
tests\test_model_training.py .........                                   [ 75%]
tests\test_preprocessing.py ..................                           [ 93%]
tests\test_smoke.py ...                                                  [ 96%]
tests\test_threshold_optimizer.py ...                                    [100%]

================= 98 passed, 1 skipped, 2 warnings in 26.96s ==================
```

### Module Breakdown

| Test Module | Tests | Passed | Skipped | Failed | Coverage Focus |
|:---|:---:|:---:|:---:|:---:|:---|
| `test_api_backend.py` | 24 | 24 | 0 | 0 | FastAPI routes, Pydantic schemas, OpenAPI spec |
| `test_database.py` | 16 | 15 | 1 | 0 | ORM models, repo CRUD, routes, Alembic, sandbox boundary |
| `test_data_split.py` | 8 | 8 | 0 | 0 | Stratified train/val/test split idempotency |
| `test_explainability.py`| 12 | 12 | 0 | 0 | TreeExplainer, probability additivity, top-N attributions |
| `test_metrics.py` | 4 | 4 | 0 | 0 | PR-AUC, ROC-AUC, Brier score, recall/precision |
| `test_model_serialization.py`| 2 | 2 | 0 | 0 | Joblib pipeline serialization & verification |
| `test_model_training.py`| 9 | 9 | 0 | 0 | Baseline & advanced model cross-validation |
| `test_preprocessing.py` | 18 | 18 | 0 | 0 | Imputation, OHE, standard scaling, leakage prevention |
| `test_smoke.py` | 3 | 3 | 0 | 0 | Environment sanity, data loading |
| `test_threshold_optimizer.py`| 3 | 3 | 0 | 0 | Cost-matrix threshold optimization ($0.26$ vs $0.32$) |
| **Total** | **99** | **98** | **1** | **0** | **100% Pass Rate across all executable tests** |

### Sandbox Limitation Audit

Per the user's explicit instruction:
> *"Do not run tests outside the sandbox. Execute the AnyIO blocking portal test within the existing virtual environment and sandbox. If the sandbox prevents this operation, skip the test and report the limitation. Do not request elevated permissions."*

`test_live_anyio_blocking_portal_in_sandbox` was evaluated. In the Windows standard sandbox isolation mode, arbitrary loopback socket creation (`socket.socketpair()`) is blocked by operating system security policies, preventing synchronous threads from bridging into an active AnyIO event loop via `start_blocking_portal()`. The test is cleanly marked as `@pytest.mark.skip` with clear documentation of the sandbox constraint, adhering strictly to the user requirement without requesting elevation.

---

## 8. Security Audit

A thorough security inspection was conducted across the workspace:

1. **No Credentials in Code**: Database URLs and credentials are read strictly from environment variables via Pydantic Settings.
2. **Safe Logging**: The async engine startup masks all sensitive connection parameters, logging only host and port targets (`localhost:5432/customer_churn_db`).
3. **Git Hygiene**:
   - `.gitignore` explicitly includes `.env` and `.env.*`.
   - `git status` verifies `.env` is uncommitted and untracked.
   - `.env.example` contains placeholder credentials only (`your_secure_password`).
4. **Parameterized SQL**: All database operations use SQLAlchemy 2.0 expressions; zero raw string SQL interpolation exists.
5. **Exception Shielding**: Internal database exceptions and traceback details are masked behind generic `HTTPException` responses with correlating `request_id` values, preventing data leakages to clients.

---

## 9. Next Steps (Phase 7 Preparation)

With the database and backend fully operational and persisted:

1. **Streamlit Interactive Dashboard**: Build an interactive web frontend connecting to the FastAPI backend and PostgreSQL database for retention agents to evaluate live customers, explore churn risk distributions, and review local SHAP waterfall attributions.
2. **Docker & Container Orchestration**: Package the FastAPI backend, Streamlit dashboard, and PostgreSQL database into a multi-container `docker-compose.yml` deployment pipeline.
3. **CI/CD Integration**: Add automated GitHub Actions workflows running linting (`ruff`), schema checks (`alembic check`), and automated test execution (`pytest`).
