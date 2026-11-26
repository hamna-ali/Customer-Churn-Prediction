# Phase 6.1: Production FastAPI Backend Report

## 1. Executive Summary & Architecture Overview

Phase 6.1 establishes a production-grade, modular **FastAPI** backend for the Customer Churn Prediction System. The architecture strictly isolates HTTP routing, Pydantic validation, business orchestration, and model inference/explainability into decoupled software layers.

### Architectural Layout:
```
app/
├── __init__.py
├── main.py                     # FastAPI application factory, lifespan context, and middleware
├── config.py                   # Pydantic Settings (environment variables, thresholds, paths)
├── schemas/
│   ├── __init__.py
│   └── prediction.py           # Strictly typed request/response schemas & 19-feature validation
├── api/
│   ├── __init__.py
│   ├── deps.py                 # Dependency injection providers for services
│   └── routes/
│       ├── __init__.py
│       ├── health.py           # GET /health
│       ├── model.py            # GET /model/info
│       └── prediction.py       # POST /predict and POST /predict/batch
├── services/
│   ├── __init__.py
│   ├── model_service.py        # Singleton model pipeline & SHAP explainer lifecycle
│   ├── prediction_service.py   # Vectorized inference & threshold decisioning
│   └── explanation_service.py  # Local signed probability-space SHAP aggregation
└── utils/
    ├── __init__.py
    └── logging.py              # Structured JSON logging & contextvar Request ID propagation
```

---

## 2. Model & Explainer Lifecycle Management

- **Singleton Pattern**: The champion `Pipeline` (`artifacts/best_model.joblib`) is loaded into memory **exactly once** during application startup using FastAPI's asynchronous `lifespan` context manager.
- **Verification on Startup**:
  - Encapsulated `preprocessor` (`ColumnTransformer`) verifying 19 raw feature inputs mapped into 46 encoded features.
  - Encapsulated `classifier` verifying `XGBClassifier` estimator with tuned hyperparameters.
  - Warmup inference verification with sample input.
- **SHAP Explainer Loading**:
  - Initialized strictly from training data (`data/processed/X_train.csv`) using 100 representative samples (`random_state=42`).
  - Configured in **probability space** (`model_output="probability"`, `feature_perturbation="interventional"`).
  - Held-out test set (`data/processed/X_test.csv`) was **never accessed or exposed**.

---

## 3. API Endpoints Specification

### 3.1 `GET /health`
- **Purpose**: Liveness and readiness probe for Kubernetes / cloud load balancers.
- **Response**:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "explainer_loaded": true,
  "version": "1.0.0",
  "environment": "development",
  "timestamp_utc": "2026-11-17T16:40:05.123456+00:00"
}
```

### 3.2 `GET /model/info`
- **Purpose**: Exposes active model architecture, metadata, feature schema, and decision thresholds.
- **Response**:
```json
{
  "model_name": "Tuned XGBoost",
  "classifier_type": "XGBClassifier",
  "pipeline_steps": [
    "preprocessor",
    "classifier"
  ],
  "total_input_features": 19,
  "total_encoded_features": 46,
  "default_threshold": 0.26,
  "alternative_threshold": 0.32,
  "baseline_churn_probability": 0.274,
  "feature_schema": {
    "numerical_features": ["tenure", "MonthlyCharges", "TotalCharges"],
    "categorical_features": [
      "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
      "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
      "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
      "Contract", "PaperlessBilling", "PaymentMethod"
    ]
  },
  "training_metrics": {
    "pr_auc": 0.6459,
    "roc_auc": 0.8504,
    "f1": 0.5855,
    "recall": 0.5321,
    "precision": 0.6507,
    "accuracy": 0.8002
  },
  "status": "ready"
}
```

---

### 3.3 `POST /predict`
- **Purpose**: Single customer churn prediction with optional signed SHAP probability attribution.
- **Customer ID Handling**: `customerID` (or `customer_id`) is accepted as optional metadata, echoed back in the response for upstream tracing, but **strictly stripped** before passing data to the 19-feature model pipeline.

#### Example Request:
```json
{
  "customer": {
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
    "TotalCharges": 85.05
  },
  "threshold": 0.26,
  "include_explanation": true
}
```

#### Example Response:
```json
{
  "customer_id": "1069-XAIEM",
  "churn_probability": 0.8539,
  "churn_probability_pct": "85.39%",
  "decision_threshold": 0.26,
  "churn_prediction": 1,
  "churn_prediction_label": "Churn",
  "risk_tier": "High Risk",
  "explanation": {
    "baseline_probability": 0.274,
    "predicted_churn_probability": 0.8539,
    "positive_contributions": [
      {
        "feature_name": "tenure",
        "display_name": "Tenure (months)",
        "contribution": 0.17266,
        "direction": "Increases Risk"
      },
      {
        "feature_name": "Contract",
        "display_name": "Contract",
        "contribution": 0.11365,
        "direction": "Increases Risk"
      },
      {
        "feature_name": "OnlineSecurity",
        "display_name": "OnlineSecurity",
        "contribution": 0.05324,
        "direction": "Increases Risk"
      },
      {
        "feature_name": "TotalCharges",
        "display_name": "Total Charges ($)",
        "contribution": 0.04387,
        "direction": "Increases Risk"
      },
      {
        "feature_name": "TechSupport",
        "display_name": "TechSupport",
        "contribution": 0.03339,
        "direction": "Increases Risk"
      }
    ],
    "negative_contributions": [
      {
        "feature_name": "StreamingTV",
        "display_name": "StreamingTV",
        "contribution": -0.00376,
        "direction": "Decreases Risk"
      },
      {
        "feature_name": "gender",
        "display_name": "gender",
        "contribution": -0.00076,
        "direction": "Decreases Risk"
      }
    ],
    "explanation_scale": "probability",
    "additivity_verified": true,
    "disclaimer": "SHAP explanations describe model attribution based on learned patterns and do not establish causal relationships."
  },
  "request_id": "9d906152-3a5c-4d89-9a25-2e6178a9c288",
  "timestamp_utc": "2026-11-17T16:40:05.987654+00:00"
}
```

---

### 3.4 `POST /predict/batch`
- **Purpose**: High-throughput vectorized batch predictions with configurable maximum batch size limit (`max_batch_size = 500`).
- **Response**: Aggregates batch size, churn count, stay count, and mean churn probability across all records.

---

## 4. SHAP Additivity & Feature Aggregation Protocol

In individual explanations, one-hot encoded dummy variables are aggregated back into their original domain features using signed summation:
$$\phi_{i, F} = \sum_{f \in F} \phi_{i, f}$$
Because summation is linear:
$$\text{baseline} + \sum_{F=1}^{19} \phi_{i, F} = \text{baseline} + \sum_{j=1}^{46} \phi_{i, j} \approx P(\text{Churn}=1 \mid \mathbf{x}_i)$$
- Discrepancy is verified on every request with `include_explanation=True`.
- Reconstructed probabilities match model `predict_proba` within numerical tolerance ($10^{-5}$), and `additivity_verified: true` is asserted.

---

## 5. Security & Reliability Highlights

1. **Information Leakage Prevention**: Centralized exception handlers catch all unhandled errors, log the complete stack trace internally with request ID, and return a clean, sanitized HTTP 500 payload (`{"error": "InternalServerError", "message": "An unexpected error occurred while processing the request.", "request_id": "..."}`) with no internal file paths or tracebacks exposed.
2. **Strict Schema Constraints**:
   - `tenure` restricted to integers $[0, 120]$.
   - `MonthlyCharges` restricted to $[0.0, 500.0]$.
   - `TotalCharges` restricted to $[0.0, 50000.0]$.
   - Exact `Literal` type checking on all 16 categorical fields.
   - SeniorCitizen coerces `0/1`, `"0"/"1"` gracefully to `"No"/"Yes"`.
   - `extra="forbid"` on `CustomerFeatures` prevents injection of unauthorized payload fields.
3. **Contextual Observability**: Request IDs are propagated through `contextvars` and injected into every log message and response header (`X-Request-ID`).

---

## 6. Test Suite Verification

A dedicated suite of **24 unit and integration tests** was implemented in `tests/test_api_backend.py`. The full project test suite now comprises **83 passing tests**:

```
============================= test session starts =============================
platform win32 -- Python 3.12.1, pytest-8.4.2, pluggy-1.7.0
rootdir: D:\ML Projects\Customer Churn Prediction
configfile: pyproject.toml
testpaths: tests
collected 83 items

tests/test_api_backend.py ........................                       [ 28%]
tests/test_data_split.py ........                                        [ 38%]
tests/test_explainability.py ............                               [ 53%]
tests/test_metrics.py ....                                               [ 57%]
tests/test_model_serialization.py ..                                     [ 60%]
tests/test_model_training.py .........                                   [ 71%]
tests/test_preprocessing.py .................                            [ 91%]
tests/test_smoke.py ...                                                  [ 95%]
tests/test_threshold_optimizer.py ...                                    [100%]

======================= 83 passed, 2 warnings in 24.58s =======================
```

---

## 7. How to Run the Application Locally

### Starting the Uvicorn Server:
```powershell
# From the project root with the virtual environment activated:
.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Accessing Interactive Documentation:
- **Swagger UI**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
- **OpenAPI Schema**: [reports/openapi.json](file:///d:/ML%20Projects/Customer%20Churn%20Prediction/reports/openapi.json)

---

## 8. Known Limitations & Recommendations

1. **Environment Sandbox Boundary**: Under restricted Windows sandbox policies where loopback socket pairing is blocked, synchronous Starlette `TestClient` should not be used as it blocks on `anyio.from_thread.start_blocking_portal()`. All backend route handlers and services were tested directly and deterministically in pure Python without network socket overhead.
2. **In-Memory Model Concurrency**: The current implementation loads the model into Python application memory. For horizontal scaling across multiple worker processes (`uvicorn --workers 4`), memory usage scales linearly ($\sim 180\text{ MB}$ per worker due to XGBoost and background dataset).
3. **Database & UI Decoupling**: In accordance with milestone instructions, PostgreSQL persistence, Streamlit UI, and Docker containerization remain intentionally deferred to subsequent sub-phases.
