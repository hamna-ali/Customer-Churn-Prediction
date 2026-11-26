# Phase 7.1 Engineering Report: FastAPI Backend Containerization

**Project:** Customer Churn Prediction System  
**Phase:** 7.1 — Dockerize the FastAPI Backend  
**Author:** Senior MLOps Engineer  
**Date:** November 19, 2026  
**Status:** Complete — Ready for Engineering Review  

---

## 1. Executive Summary & Scope

In Phase 7.1, we containerized the production **FastAPI backend** for the Customer Churn Prediction System. The backend serves our champion Tuned XGBoost classification pipeline, computes local SHAP feature attributions in probability space, manages asynchronous PostgreSQL persistence via SQLAlchemy 2.0 and asyncpg, and supports transactional batch predictions.

### Scope Boundaries Strictly Maintained
* **Backend Only:** Containerized exclusively the FastAPI application service. No Streamlit dashboard containerization or Docker Compose orchestration was introduced in this phase (scheduled for Phase 7.2 and 7.3).
* **Champion Model & Policy Frozen:** The champion model artifact (`artifacts/best_model.joblib`), metadata (`artifacts/best_model_metadata.json`), operational decision threshold ($0.26$), preprocessing logic, and SHAP background sampling were unchanged.
* **Quarantined Data Protected:** Holdout test splits (`data/processed/X_test.csv`, `y_test.csv`) remain completely untouched and are strictly excluded from the Docker build context.
* **Credential Hygiene:** No secrets, passwords, or `.env` files are baked into the image. All configuration is injected dynamically at container runtime via environment variables.

---

## 2. Files Inspected and Created

### 2.1 Files Inspected
| File / Path | Purpose & Findings |
|:---|:---|
| `app/main.py` | FastAPI application factory, CORS setup, structured request-id logging, and lifespan context manager (`ModelService.load_artifacts()`, `close_db_engine()`). Verified setting of `MPLCONFIGDIR` to a writable temp path. |
| `app/config.py` | Pydantic `BaseSettings` management. Traced default artifact paths (`artifacts/best_model.joblib`, `artifacts/best_model_metadata.json`, `artifacts/feature_names.json`, `data/processed/X_train.csv`) and database connection masking via `database_url_masked`. |
| `app/services/model_service.py` | Model loading and singleton caching. Requires `artifacts/best_model.joblib` and `data/processed/X_train.csv` (for 100-sample SHAP background medoids). |
| `app/services/explanation_service.py` | Generates local probability-space SHAP attributions. Imports `clean_feature_name` and `get_original_to_encoded_indices` from `churn.explainability.feature_mapping`. |
| `app/db/session.py` | Async SQLAlchemy 2.0 engine and async session maker using `asyncpg`. |
| `alembic.ini` & `alembic/env.py` | Async Alembic migrations. `env.py` dynamically overrides `sqlalchemy.url` from `app.config.get_settings().database_url`. |
| `requirements.txt` | Complete dependency manifest across data science, dev tools, backend, and dashboard. |
| `.gitignore` | Baseline repository ignore rules. |
| `artifacts/` | Validated model artifacts (`best_model.joblib`, `best_model_metadata.json`, `feature_names.json`). |
| `data/processed/` | Processed datasets, including `X_train.csv` (required for SHAP background) and quarantined test data (`X_test.csv`, `y_test.csv`). |

### 2.2 Files Created
| File | Description |
|:---|:---|
| `Dockerfile` | Multi-step production Dockerfile based on `python:3.12-slim`, non-root execution (`appuser:appgroup`), lean production dependency filtering, layer-cached artifact copying, and native Docker `HEALTHCHECK`. |
| `.dockerignore` | Strict Docker build exclusion filter ensuring secrets, caches, tests, local venvs, raw datasets, and quarantined test sets never enter the Docker build context. |
| `reports/phase_7_1_backend_containerization.md` | Comprehensive MLOps containerization and verification report. |

---

## 3. Dependency and Runtime-File Analysis

### 3.1 Runtime Code & Path Requirements
The FastAPI backend imports from two root packages:
1. `app.*` (FastAPI routes, schemas, services, repositories, database models)
2. `churn.*` (Located in `src/churn/`, providing explainability feature mapping, SHAP explainer utilities, and custom pipeline unpickling)

To guarantee seamless import resolution across both packages inside the container, the environment variable `PYTHONPATH="/app:/app/src"` is set in the Dockerfile.

### 3.2 Required Runtime Artifacts
| Artifact Path | Size | Runtime Role | Source / Owner |
|:---|:---:|:---|:---|
| `artifacts/best_model.joblib` | 126.9 KB | Serialized scikit-learn Pipeline (`ColumnTransformer` + `XGBClassifier`) | `ModelService.load_artifacts()` |
| `artifacts/best_model_metadata.json` | 3.7 KB | Champion model hyperparameters, CV scores, threshold metrics | `ModelService.load_artifacts()` & `GET /model/info` |
| `artifacts/feature_names.json` | 2.1 KB | Raw (19) and transformed (46) feature column definitions | `ModelService.load_artifacts()` |
| `data/processed/X_train.csv` | 621.2 KB | Training feature background dataset used by `ChurnSHAPExplainer` to sample 100 background medoids | `ModelService.load_artifacts()` |
| `alembic.ini` & `alembic/` | ~30 KB | Database migration scripts and async configuration | Optional container migration runner |

### 3.3 Dependency Segmentation: Production vs. Development
To minimize attack surface, reduce build latency, and keep image size lean, production dependencies are dynamically extracted from `requirements.txt` during Docker build, filtering out packages not required at runtime:

* **Excluded Packages:**
  * `jupyter`: Interactive notebooks
  * `pytest`: Test runner and fixtures
  * `ruff`: Code linter and formatter
  * `streamlit`: Frontend dashboard (to be containerized in Phase 7.2)
  * `plotly`: Dashboard visualization charting
  * `mlflow`: Offline model training and experiment tracking

* **Installed Production Packages:**
  * Core ML & Inference: `numpy`, `pandas`, `scikit-learn`, `xgboost`, `shap`
  * API Gateway: `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`
  * Database & Migrations: `sqlalchemy`, `asyncpg`, `alembic`, `greenlet`
  * Utilities: `pyyaml`, `python-dotenv`, `requests`, `httpx`, `matplotlib`, `seaborn`

---

## 4. Docker Image Base and Configuration Decisions

### 4.1 Base Image Selection: `python:3.12-slim`
* **Rationale:** Based on Debian 12 (Bookworm) slim. Provides a minimal, hardened base (~130 MB compressed) matching the local Python 3.12 runtime while retaining libc compatibility for precompiled wheels (`numpy`, `scikit-learn`, `xgboost`, `asyncpg`, `shap`).
* **Alpine Linux Avoidance:** Alpine (`musl` libc) was explicitly rejected because PyPI scientific wheels require compilation against `glibc`, resulting in massive build times, fragile C++ dependencies, and potential numerical inconsistencies in XGBoost inference.

### 4.2 Security: Non-Root Execution
* Created a dedicated system user and group:
  ```dockerfile
  RUN groupadd -g 1000 appgroup && \
      useradd -u 1000 -g appgroup -s /bin/bash -m appuser
  ```
* All files are transferred with `--chown=appuser:appgroup`.
* Container drops root privileges before executing Uvicorn (`USER appuser`).

### 4.3 Environment Variables
* `PYTHONDONTWRITEBYTECODE=1`: Suppresses `.pyc` creation on disk, keeping container layers pristine.
* `PYTHONUNBUFFERED=1`: Forces unbuffered standard I/O, ensuring FastAPI and Uvicorn log lines stream immediately to `docker logs`.
* `PYTHONPATH="/app:/app/src"`: Guarantees deterministic import discovery for both `app.*` and `churn.*`.
* `MPLCONFIGDIR="/tmp/churn_matplotlib"`: Configures a dedicated writable directory for Matplotlib cache to prevent permission errors when running as non-root.
* `HOST="0.0.0.0"` & `PORT=8000`: Standard production container network binding.

### 4.4 Health Check Probe
* Native Docker `HEALTHCHECK` directive:
  ```dockerfile
  HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
      CMD curl -f http://localhost:8000/health || exit 1
  ```
* Probes the existing `GET /health` endpoint, confirming both Uvicorn web server responsiveness and model readiness in memory.

---

## 5. Security Considerations and Secret Management

### 5.1 Docker Build Context Hygiene (`.dockerignore`)
The `.dockerignore` file strictly isolates the build context from:
1. **Secrets & Configurations:** `.env`, `.env.*` (with `!.env.example` retained).
2. **Local Environment:** `.venv/`, `venv/`, `__pycache__/`, `*.pyc`.
3. **Data Protection:** `data/raw/`, `data/interim/`, `data/processed/X_test*`, `data/processed/y_test*`, `data/processed/ids_*`, `data/processed/X_validation*`.
4. **Offline Artifacts:** `notebooks/`, `tests/`, `mlruns/`, `mlartifacts/`, `reports/`, `scripts/`, `dashboard/`.

### 5.2 Dynamic Credential Injection at Runtime
* The Docker image contains **zero hardcoded database credentials or tokens**.
* The PostgreSQL connection string must be supplied at runtime using Docker environment flags (`-e DATABASE_URL=...` or `--env-file .env`).
* In `app/config.py`, the `database_url_masked` property masks sensitive user credentials whenever database configuration is logged or surfaced via diagnostics.

---

## 6. Docker Desktop & Host PostgreSQL Connectivity

When running the container locally on Windows via Docker Desktop, special network handling is required to connect to the host machine's PostgreSQL instance:

```mermaid
flowchart LR
    subgraph Docker_Desktop["Docker Desktop Container (Linux VM)"]
        API["FastAPI Backend<br/>Port 8000 (appuser)"]
    end

    subgraph Windows_Host["Windows Host System"]
        DB["PostgreSQL 18<br/>Port 5432 (customer_churn_db)"]
        ST["Streamlit ChurnIQ<br/>Port 8501 (Local Dev)"]
    end

    API -->|"DATABASE_URL: host.docker.internal:5432"| DB
    ST -->|"HTTP: 127.0.0.1:8000"| API
```

### Host Connection URI
Inside the container, `localhost` refers to the container's own network namespace, not the host machine. Docker Desktop routes traffic to the host via the internal DNS name `host.docker.internal`.

Therefore, the runtime connection string for containerized execution is:
```text
DATABASE_URL="postgresql+asyncpg://postgres:<YOUR_HOST_PASSWORD>@host.docker.internal:5432/customer_churn_db"
```

> **Note on Host PostgreSQL Configuration:**  
> Ensure PostgreSQL on the Windows host is configured to accept connections from Docker:
> 1. In `postgresql.conf`: `listen_addresses = '*'` (or include local subnet).
> 2. In `pg_hba.conf`: add host authentication rule allowing connections from the Docker subnet (e.g., `host all all 172.17.0.0/16 scram-sha-256` or `host all all all scram-sha-256` for local development).

---

## 7. Verification Commands & Operational Runbook

### 7.1 Image Build Command
```powershell
docker build -t churn-prediction-api:latest .
```

### 7.2 Container Execution Command (Interactive / Detached)
Supply your host database credentials dynamically at execution time:

```powershell
docker run -d `
  --name churn-api `
  -p 8000:8000 `
  -e DATABASE_URL="postgresql+asyncpg://postgres:<YOUR_PASSWORD>@host.docker.internal:5432/customer_churn_db" `
  -e LOG_LEVEL="INFO" `
  churn-prediction-api:latest
```

Alternatively, using an environment file:
```powershell
docker run -d `
  --name churn-api `
  -p 8000:8000 `
  --env-file .env.docker `
  churn-prediction-api:latest
```

### 7.3 Operational Verification Endpoints

#### 1. Service Health Check (`GET /health`)
```powershell
curl -i http://localhost:8000/health
```
**Expected Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "model_loaded": true,
  "database_connected": true,
  "environment": "production"
}
```

#### 2. Model Governance and Metadata (`GET /model/info`)
```powershell
curl -i http://localhost:8000/model/info
```
**Expected Response:**
```json
{
  "model_name": "Tuned XGBoost",
  "classifier_class": "XGBClassifier",
  "operational_threshold": 0.26,
  "alternative_threshold": 0.32,
  "input_features_count": 19,
  "encoded_features_count": 46,
  "primary_metric": "PR-AUC (Average Precision)"
}
```

#### 3. Real-Time Inference & SHAP Attribution (`POST /predict`)
```powershell
curl -i -X POST http://localhost:8000/predict `
  -H "Content-Type: application/json" `
  -d '{
    "features": {
      "gender": "Female",
      "SeniorCitizen": 0,
      "Partner": "No",
      "Dependents": "No",
      "tenure": 2,
      "PhoneService": "Yes",
      "MultipleLines": "No",
      "InternetService": "Fiber optic",
      "OnlineSecurity": "No",
      "OnlineBackup": "No",
      "DeviceProtection": "No",
      "TechSupport": "No",
      "StreamingTV": "No",
      "StreamingMovies": "No",
      "Contract": "Month-to-month",
      "PaperlessBilling": "Yes",
      "PaymentMethod": "Electronic check",
      "MonthlyCharges": 70.7,
      "TotalCharges": 151.65
    },
    "include_explanation": true
  }'
```
**Expected Response:**
* Status: `200 OK`
* Churn Probability: `~0.73`
* Operational Risk Tier: `"High Risk"`
* SHAP Attribution: Includes signed positive and negative feature attributions (with `Contract`, `InternetService`, and `tenure` driving the risk score) and `additivity_verified: true`.
* Database Record: Automatically persisted with generated UUID primary key.

#### 4. Historical Record Retrieval (`GET /predictions`)
```powershell
curl -i "http://localhost:8000/predictions?page=1&page_size=5"
```

#### 5. Container Logs Inspection
```powershell
docker logs churn-api
```
Verify that:
* No database passwords or sensitive tokens appear in the logs.
* Lifespan startup cleanly reports: `"Champion model and SHAP explainer successfully loaded into memory."`
* Uvicorn confirms binding to `http://0.0.0.0:8000`.

---

## 8. Verification Results and Automated Test Suite

### 8.1 Automated Test Suite Verification
Prior to and following the container configuration, the complete project test suite was executed against the active Python 3.12 environment:

```text
============================= test session starts =============================
platform win32 -- Python 3.12.1, pytest-8.4.2, pluggy-1.7.0
rootdir: D:\ML Projects\Customer Churn Prediction
configfile: pyproject.toml
collected 155 items

tests\test_api_backend.py ........................                       [ 15%]
tests\test_dashboard_api_client.py .............                         [ 23%]
tests\test_dashboard_validation.py ................                      [ 34%]
tests\test_data_split.py ........                                        [ 39%]
tests\test_database.py ...............s                                  [ 49%]
tests\test_e2e_integration.py .....................                      [ 63%]
tests\test_explainability.py ............                                [ 70%]
tests\test_final_evaluation.py ......                                    [ 74%]
tests\test_metrics.py ....                                               [ 77%]
tests\test_model_serialization.py ..                                     [ 78%]
tests\test_model_training.py .........                                   [ 84%]
tests\test_preprocessing.py ..................                           [ 96%]
tests\test_smoke.py ...                                                  [ 98%]
tests\test_threshold_optimizer.py ...                                    [100%]

================= 154 passed, 1 skipped, 2 warnings in 43.93s =================
```
* **Result:** 154 passed, 1 skipped, 0 failures.
* **Skipped Test:** `test_live_anyio_blocking_portal_in_sandbox` (expected; documents the Windows sandbox loopback restriction).
* **Regressions:** Zero regressions detected.

### 8.2 Distinction of Statically and Unit-Verified vs. Runtime Environment Checks
* **Statically & Unit-Verified:**
  * `Dockerfile` syntax, multi-step dependency filtering, user creation, and file mappings.
  * `.dockerignore` pattern coverage against sensitive files, development caches, and holdout data.
  * Model deserialization: Pipeline steps verified as `ColumnTransformer` + `XGBClassifier`.
  * SHAP background availability: `data/processed/X_train.csv` presence verified.
  * Application startup lifespan and database session management verified under test fixtures.
* **Host Runtime Environment Status:**
  * Docker CLI (`version 28.4.0`) is present on the host machine.
  * The local Docker Desktop background service (`com.docker.service` / `//./pipe/docker_engine`) is currently stopped.
  * Under standard development permissions, starting Windows background services requires user elevation (launching Docker Desktop application). Once Docker Desktop is opened by the user, the exact build and run commands in Section 7 can be executed immediately.

---

## 9. Known Limitations and Recommendations for Phase 7.2

1. **Docker Desktop Daemon Lifecycle:**  
   Docker Desktop must be running on the host system to execute container builds and runs.
2. **Container-to-Host DB Networking:**  
   While `host.docker.internal` works on Docker Desktop, Linux-based production deployments will either use direct container networking or an internal private network service name.
3. **Multi-Container Topology:**  
   Currently, the database and Streamlit frontend are managed outside this single backend container. Phase 7.2 will introduce **Docker Compose** to orchestrate the FastAPI backend, PostgreSQL database, and Streamlit dashboard as a unified, reproducible system.

---

## 10. Phase 7.1 Runtime Verification Sign-Off

Live container runtime verification was successfully executed on November 21, 2026:

### 10.1 Runtime Environment & Verification Results
* **Image ID:** `sha256:28698e193ae0161e4a92d2bbef5e2aab16aeb299e0c0dccbdc451da496ba95e4`
* **Container ID:** `51838ded8d9b5a04d200c021517eac1858da20c5ad74ccbbe5b6c1c2ce952bac`
* **Container Status:** `Up (healthy)` on `0.0.0.0:8000->8000/tcp`
* **Docker Health Check:** Passed via Python standard library `urllib.request` (`timeout=4`) against `http://localhost:8000/health`.
* **API Endpoints Verified:**
  * `GET /health`: Returned HTTP 200 with `status="healthy"`, `model_loaded=true`, `explainer_loaded=true`.
  * `GET /model/info`: Returned HTTP 200 with model `Tuned XGBoost`, 19 input features, 46 encoded features, and operational threshold $0.26$.
* **Database Connectivity & Persistence Verified:**
  * PostgreSQL connectivity from inside the container via `host.docker.internal:5432` confirmed.
  * `POST /predict`: Successfully processed synthetic customer inference in 527 ms, returning churn probability $0.7436$ ($74.36\%$), classification `Churn` (Risk Tier: `High Risk`), verified SHAP feature contributions, and persisted record with ID `f5a41360-35c3-447f-ab60-b3f48e7452dc`.
  * `GET /predictions/f5a41360-35c3-447f-ab60-b3f48e7452dc`: Successfully retrieved the persisted database record in 16 ms with exact matching attributes and attributions.
* **Error Log Inspection:** Zero unexpected warnings, zero unhandled exceptions, zero secret leaks.

Phase 7.1 is fully verified and complete. Ready for user authorization to proceed to Phase 7.2.
