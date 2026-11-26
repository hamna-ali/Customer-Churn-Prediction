# Phase 6.3: Streamlit Customer Churn Analytics Dashboard (ChurnIQ) Report

**Customer Churn Prediction System**  
**Engineering Milestone:** Phase 6.3 — Enterprise Frontend, Plotly Visualizations, Live Inference, and Local SHAP Attribution  
**Author:** Senior Machine Learning Engineer & Backend Architect  
**Status:** Complete & Fully Validated  
**Date:** November 2026  

---

## 1. Executive Summary

Phase 6.3 delivers **ChurnIQ**, a production-grade, interactive Streamlit analytics dashboard designed for telecom customer retention teams and executive decision-makers. ChurnIQ functions as an entirely independent frontend client communicating with the production FastAPI gateway via HTTP.

### Strict Architectural Decoupling

In strict compliance with modern microservice design principles, ChurnIQ:
- **Never loads machine learning models**: Does not import or instantiate the champion XGBoost pipeline or any scikit-learn estimators.
- **Never computes SHAP values**: Does not construct TreeExplainers or calculate background expected values.
- **Never connects directly to PostgreSQL**: Does not import SQLAlchemy models, asyncpg, or execute database SQL.
- **Never reads raw, interim, or test datasets**: Does not touch `data/raw`, `data/processed`, or held-out test splits.
- **Relies 100% on REST API Contracts**: All inference, metadata, persistence, and explainability data flow through the verified FastAPI endpoints (`http://127.0.0.1:8000`).

---

## 2. System Architecture

```mermaid
flowchart TD
    User["Retention Specialist / Business Analyst"] -->|"Web Browser (Port 8501)"| UI["ChurnIQ Frontend (Streamlit)"]
    
    subgraph DashboardApp ["Dashboard Application (dashboard/)"]
        App["app.py (Entrypoint)"]
        Sidebar["components/sidebar.py"]
        State["state.py (Session State)"]
        
        subgraph Pages ["Multi-Page Views"]
            P1["pages/overview.py (Executive KPIs)"]
            P2["pages/predict.py (19-Feature Form)"]
            P3["pages/analytics.py (Risk Segmentation)"]
            P4["pages/history.py (Log & Customer Audit)"]
            P5["pages/model_info.py (Governance & Schema)"]
        end
        
        subgraph Components ["Reusable Visual Components"]
            C_KPI["components/kpi_cards.py"]
            C_Chart["components/charts.py (Plotly)"]
            C_Table["components/tables.py"]
            C_SHAP["components/explanations.py"]
        end
        
        Client["api_client.py (HTTPX Synchronous Client)"]
    end
    
    subgraph APIGateway ["FastAPI REST Gateway (Port 8000)"]
        Health["GET /health"]
        Info["GET /model/info"]
        PredSingle["POST /predict"]
        PredBatch["POST /predict/batch"]
        HistList["GET /predictions"]
        HistSingle["GET /predictions/{id}"]
        CustHist["GET /customers/{id}/predictions"]
    end
    
    subgraph Database ["PostgreSQL 18 Database"]
        DB[(prediction_records Table)]
    end
    
    UI --> App
    App --> Sidebar
    App --> Pages
    Pages --> Components
    Pages --> Client
    Client -->|"HTTP JSON"| APIGateway
    APIGateway --> DB
```

---

## 3. UI/UX Design Direction

ChurnIQ is styled as an enterprise SaaS decision-intelligence platform:
- **Palette**: Dark Navy navigation sidebar (`#0F172A`, `#1E40AF`), clean neutral canvas (`#F8FAFC`), crisp white metric cards (`#FFFFFF`), and refined typography.
- **Semantic Risk Encoding**:
  - **High Risk / Churn**: Crimson Red (`#DC2626`)
  - **Medium Risk (Actionable Threat)**: Amber (`#D97706`)
  - **Low Risk (Safe / Retained)**: Emerald Green (`#059669`)
  - **Primary Blue Accent**: Deep Navy (`#1E40AF`)
- **Responsive Layout**: Dual-column and multi-column grids that adapt dynamically to viewport width.
- **Interactive Visualizations**: Interactive Plotly charts featuring custom hover tooltips, zoom/pan controls, and threshold guidelines.

---

## 4. Page Specifications & API Integration

### 1. Executive Overview (`dashboard/pages/overview.py`)
- **API Endpoint Consumed**: `GET /predictions?page=1&page_size=100&sort_order=desc`
- **Executive KPI Cards**:
  - **Total Predictions**: Total records evaluated and stored in database.
  - **Predicted Churn Count & Rate**: Total customers classified as Churn ($1$) with percentage badge.
  - **Predicted Retained Count**: Customers classified as Stay ($0$) with retention percentage badge.
  - **Average Portfolio Churn Probability**: Mean predicted probability across the evaluated population.
  - **High-Risk Threats**: Count of customers with churn probability $\ge 0.60$.
- **Visualizations**:
  - **Proportion Donut Chart**: Predicted Churn vs Retained breakdown.
  - **Operational Risk Classification Bar**: Distribution across High, Medium, and Low risk tiers.
  - **Probability Density Histogram**: Binned churn probabilities with the active threshold vertical guideline.
  - **Temporal Activity Timeline**: Hourly/daily inference volume over time.
- **Recent Predictions Table**: 15 most recent records with interactive record selection and CSV export.

### 2. Customer Prediction Page (`dashboard/pages/predict.py`)
- **API Endpoints Consumed**: `POST /predict`, `GET /model/info`
- **19-Feature Input Form**: Grouped into 4 logical business sections:
  1. *Customer Information*: Gender, SeniorCitizen, Partner, Dependents.
  2. *Account & Contract*: Tenure (slider/numeric: 0–120 months), Contract (Month-to-month, One year, Two year), PaperlessBilling, PaymentMethod.
  3. *Services & Subscriptions*: PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies.
  4. *Billing & Charges*: MonthlyCharges ($0–$500), TotalCharges ($0–$20,000).
- **Metadata**: Optional `customerID` for audit tracking.
- **Operating Threshold Controls**:
  - Champion Default: `0.26` (cost-optimized for recall).
  - Balanced Alternative: `0.32` (balanced accuracy/F1).
  - Custom Threshold Slider: Allows exploring decision boundaries between $0.01$ and $0.99$.
- **Pre-filled Persona Presets**: Quick-load buttons for:
  - *High Risk Template*: Month-to-month contract, fiber optic internet, electronic check, tenure = 2 months.
  - *Low Risk Template*: Two-year contract, DSL internet, automatic payment, tenure = 65 months.
- **Inference Results Display**:
  - Prominent outcome banner (`CHURN PREDICTED` in red or `STAY PREDICTED` in green).
  - Risk classification badge and predicted probability percentage.
  - Persisted database UUID primary key and API request ID.
  - Automatic rendering of local SHAP probability waterfall attribution.

### 3. Local SHAP Explainability Component (`dashboard/components/explanations.py`)
- **API Endpoints Consumed**: `POST /predict` (embedded explanation) or `GET /predictions/{prediction_id}`
- **Visualization**: Horizontal Plotly bar chart rendering signed probability shifts:
  - **Positive Contributions (Red)**: Domain features increasing churn probability above baseline.
  - **Negative Contributions (Green)**: Domain features decreasing churn probability below baseline.
  - **Baseline Expected Risk**: Visual reference line for model expected value on background population.
  - **Probability Shift ($\Delta$)**: Additive probability difference driven by customer attributes.
- **Mandatory Business Disclaimer**:
  > *"SHAP explanations describe model attribution based on learned patterns and do not establish causal relationships."*

### 4. Portfolio Risk Analytics (`dashboard/pages/analytics.py`)
- **API Endpoint Consumed**: `GET /predictions` (filtered by `risk_tier` and `churn_prediction`)
- **Segmentation Controls**: Dynamic filter by operational tier, classification status, and sample depth.
- **Portfolio Metrics**:
  - High-Risk exposure count and percentage.
  - Medium-Risk threat count and percentage.
  - Safe/Retained count and percentage.
  - Mean predicted churn probability.
- **Comparative Visualizations**:
  - Segmented risk tier breakdown.
  - Probability density distribution with decision cut-off line.
  - Temporal trend line of API usage.
- **Methodological Disclosure**: Clearly states that metrics represent API-evaluated operational volume rather than whole-database scans.

### 5. Prediction History & Customer Audit (`dashboard/pages/history.py`)
- **API Endpoints Consumed**: `GET /predictions`, `GET /predictions/{id}`, `GET /customers/{id}/predictions`
- **Global Prediction Log Tab**:
  - Multi-parameter search: filter by customer ID, churn classification, risk tier, sort order, and page size.
  - Paginated table showing Prediction ID, Customer ID, Probability, Classification, Risk Tier, and Timestamp.
  - CSV export of table contents.
  - Interactive drill-down: Clicking any record fetches `GET /predictions/{id}` and displays its stored SHAP waterfall chart.
- **Customer Timeline Audit Tab**:
  - Dedicated customer lookup field calling `GET /customers/{customer_id}/predictions`.
  - Shows chronological history of evaluations for a specific account, displaying trajectory over time.

### 6. Model Governance & Architecture (`dashboard/pages/model_info.py`)
- **API Endpoints Consumed**: `GET /model/info`, `GET /health`
- **Architecture Callouts**: Model name (`Tuned XGBoost`), classifier type (`XGBClassifier`), feature count ($19 \rightarrow 46$).
- **Validation Metrics**: Displays PR-AUC ($0.6481$), ROC-AUC ($0.8427$), Recall ($79.4\%$), Precision ($51.8\%$), and Brier calibration score ($0.1345$) on the validation split. Clearly discloses that held-out test data remains quarantined.
- **Feature Engineering Schema**: Displays all 19 raw features grouped into numerical (StandardScaler) and categorical (OneHotEncoder).
- **Threshold Rationale**: Details the business cost-matrix trade-off that led to selecting $0.26$ over standard $0.50$.

---

## 5. API Client & Resiliency Design

The HTTP client (`dashboard/api_client.py`) is implemented with synchronous `httpx`:

```python
class APIClient:
    def __init__(self, base_url: Optional[str] = None, timeout: float = 15.0):
        self.base_url = (base_url or API_BASE_URL).rstrip("/")
        self.timeout = timeout
```

### Error Handling Hierarchy

| Exception | Trigger Condition | Dashboard Response |
|:---|:---|:---|
| `APIConnectionError` | FastAPI server offline or port unreachable | Displays non-blocking warning pill in sidebar and informational notice on pages without crashing the app. |
| `APITimeoutError` | Request duration exceeds timeout ($15.0\text{s}$) | Informs user of timeout with advice to retry. |
| `APIResponseError` | HTTP 4xx or 5xx returned by gateway | Surfaces exact error detail from API JSON response without leaking stack traces. |

### Caching Strategy

- `@st.cache_data(ttl=300)`: Caches `GET /model/info` for 5 minutes.
- `@st.cache_data(ttl=30)`: Caches `GET /health` for 30 seconds.
- **Strictly No Caching on Predictions**: `predict()` and `predict_batch()` are never cached to guarantee fresh inference and database commits on every invocation.
- **Live Invalidation**: A dedicated "🔄 Refresh Data" button invokes `st.cache_data.clear()` to force immediate cache refresh.

---

## 6. Verification & Test Suite Analysis

All components, client requests, validation logic, formatting utilities, and error handlers are tested with mocks.

### Test Execution Results

```
============================= test session starts =============================
platform win32 -- Python 3.12.1, pytest-8.4.2, pluggy-1.7.0
rootdir: D:\ML Projects\Customer Churn Prediction
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.16.0, platformdirs-4.14.5
collected 128 items

tests\test_api_backend.py ........................                       [ 18%]
tests\test_dashboard_api_client.py .............                         [ 28%]
tests\test_dashboard_validation.py ................                      [ 41%]
tests\test_data_split.py ........                                        [ 47%]
tests\test_database.py ...............s                                  [ 60%]
tests\test_explainability.py ............                                [ 69%]
tests\test_metrics.py ....                                               [ 72%]
tests\test_model_serialization.py ..                                     [ 74%]
tests\test_model_training.py .........                                   [ 81%]
tests\test_preprocessing.py ..................                           [ 95%]
tests\test_smoke.py ...                                                  [ 97%]
tests\test_threshold_optimizer.py ...                                    [100%]

================= 127 passed, 1 skipped, 2 warnings in 53.59s =================
```

### Test Coverage Summary

| Module | Total Tests | Passed | Skipped | Description |
|:---|:---:|:---:|:---:|:---|
| `test_dashboard_api_client.py` | 13 | 13 | 0 | HTTP request construction, timeouts, connection errors, 404/422 responses, pagination parameters |
| `test_dashboard_validation.py` | 16 | 16 | 0 | 19-feature schema checks, threshold bounds, formatting helpers, risk tier colors, session state helpers |
| Existing Backend & ML Tests | 99 | 98 | 1 | Preprocessing, models, metrics, SHAP, FastAPI routes, PostgreSQL integration |
| **Project Total** | **128** | **127** | **1** | **100% Pass Rate on executable tests** |

*(Note: 1 test in `test_database.py` is skipped per instructions documenting the Windows standard sandbox loopback socket boundary).*

---

## 7. Startup & Local Operation Guide

### 1. Terminal 1: Run FastAPI Gateway

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Start the API server
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

The API interactive docs will be available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### 2. Terminal 2: Run ChurnIQ Streamlit Dashboard

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Start Streamlit application
python -m streamlit run dashboard/app.py
```

The ChurnIQ dashboard will open automatically at [http://localhost:8501](http://localhost:8501).

---

## 8. Summary of Completed Deliverables

1. **Dashboard Package**: [dashboard/](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/dashboard/)
   - Entrypoint: [dashboard/app.py](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/dashboard/app.py)
   - Configuration & Palette: [dashboard/config.py](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/dashboard/config.py)
   - API Client: [dashboard/api_client.py](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/dashboard/api_client.py)
   - State Helpers: [dashboard/state.py](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/dashboard/state.py)
   - Custom CSS: [dashboard/assets/styles.css](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/dashboard/assets/styles.css)
   - Components: [dashboard/components/](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/dashboard/components/) (`sidebar.py`, `kpi_cards.py`, `charts.py`, `tables.py`, `explanations.py`)
   - Pages: [dashboard/pages/](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/dashboard/pages/) (`overview.py`, `predict.py`, `analytics.py`, `history.py`, `model_info.py`)
   - Utilities: [dashboard/utils/](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/dashboard/utils/) (`formatting.py`, `validation.py`)
2. **Dashboard Tests**:
   - [tests/test_dashboard_api_client.py](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/tests/test_dashboard_api_client.py)
   - [tests/test_dashboard_validation.py](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/tests/test_dashboard_validation.py)
3. **Environment & Dependency Updates**:
   - [requirements.txt](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/requirements.txt) (added `streamlit>=1.35,<2.0`, `plotly>=5.20,<6.0`)
   - [.env.example](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/.env.example) (added `STREAMLIT_API_BASE_URL=http://127.0.0.1:8000`)
   - [.gitignore](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/.gitignore) (added `.streamlit/`)
4. **Updated Project Documentation**: [README.md](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/README.md)
