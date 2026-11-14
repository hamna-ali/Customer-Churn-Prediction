# Customer Churn Prediction System

An end-to-end, production-oriented machine learning system that predicts customer churn for a telecom provider using the **IBM Telco Customer Churn** dataset.

> **Status:** Phase 1 — project initialization. No model has been trained yet.

---

## 1. Business Problem

Getting a new customer typically costs more than keeping an existing one. A telecom operator loses recurring revenue each time a subscriber cancels ("churns"). If the business can spot customers who are **likely to churn** before they leave, the retention team can step in with targeted offers, better contracts or service fixes, focusing its effort and budget where the return is highest.

**Key question:** *Given a customer's demographics, account details and subscribed services, how likely are they to churn?*

## 2. Project Objectives

1. Build a reproducible data pipeline (ingestion → validation → cleaning → feature engineering).
2. Train and compare interpretable baselines and stronger tree-based models.
3. Evaluate with business-relevant metrics (recall/precision on churners, PR-AUC, cost-based thresholding), not just accuracy, because the classes are imbalanced.
4. Explain predictions (global and per-customer) so the retention team can act on them.
5. Serve predictions through a REST API, packaged with Docker.
6. Apply MLOps practices: experiment tracking, testing, CI, and monitoring hooks.

## 3. Technology Stack

| Layer | Current (Phase 1) | Planned |
|---|---|---|
| Language | Python 3.12 | — |
| Data | pandas, NumPy | Pandera (schema validation) |
| ML | scikit-learn | XGBoost / LightGBM, imbalanced-learn |
| Explainability | — | SHAP |
| Experiment tracking | — | MLflow |
| Serving | — | FastAPI + Pydantic, Uvicorn |
| Packaging / deploy | pyproject (editable install) | Docker, docker-compose |
| Quality | pytest, ruff | pre-commit, GitHub Actions CI |
| EDA | Jupyter, matplotlib, seaborn | — |

Dependencies are added **only when the phase that needs them begins**, so the environment stays lean.

## 4. System Architecture Overview

```mermaid
flowchart LR
    A["IBM Telco CSV (GitHub)"] --> B["Ingestion<br/>download + checksum + schema"]
    B --> C["data/raw (immutable)"]
    C --> D["Cleaning & Validation"]
    D --> E["Feature Engineering<br/>sklearn Pipeline"]
    E --> F["Training & Evaluation<br/>MLflow tracking"]
    F --> G["Model Artifact<br/>models/"]
    G --> H["FastAPI Inference Service"]
    H --> I["Clients / Retention Dashboard"]
    H --> J["Monitoring<br/>drift and performance"]
```

### Repository Layout

```
├── configs/config.yaml     # Non-secret configuration (paths, URL, seed, schema)
├── data/{raw,interim,processed}/   # Git-ignored; reproducible via scripts
├── docs/dataset.md         # Dataset documentation
├── models/                 # Serialized models (git-ignored)
├── notebooks/              # Exploration only — no production logic
├── reports/figures/
├── scripts/download_data.py
├── src/churn/
│   ├── config.py           # Config loading and path resolution
│   ├── logger.py           # Central logging
│   ├── data/ingestion.py   # Download, checksum, schema validation
│   ├── features/           # (Phase 3)
│   ├── models/             # (Phase 4)
│   └── api/                # (Phase 6)
└── tests/
```

## 5. Development Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Project setup, environment, data ingestion, documentation | ✅ Done |
| 2 | Exploratory data analysis and data-quality report | ⏳ |
| 3 | Data cleaning and feature-engineering pipeline | ⏳ |
| 4 | Baseline and advanced models, cross-validation, experiment tracking | ⏳ |
| 5 | Evaluation, threshold tuning against business cost, SHAP explainability | ⏳ |
| 6 | FastAPI inference service with input validation | ⏳ |
| 7 | Docker, CI (lint + tests), model registry | ⏳ |
| 8 | Monitoring (data drift, performance) and documentation polish | ⏳ |

## 6. Setup

**Prerequisites:** Python 3.12, Git.

```powershell
# Windows (PowerShell)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
copy .env.example .env          # optional; never commit .env

python scripts/download_data.py # downloads to data/raw and validates the schema
pytest                          # smoke tests
ruff check .                    # lint
```

```bash
# macOS / Linux
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python scripts/download_data.py && pytest
```

## 7. Engineering Decisions & Assumptions

- **`src/` layout with an installable package** (`churn`): clean imports, and tests run against the installed code.
- **Raw data is immutable and git-ignored.** It is reproduced from the source URL, and a SHA-256 checksum is written next to the file for traceability.
- **Configuration lives in YAML; secrets go only in environment variables** (`.env`, which is git-ignored). The project currently needs no credentials.
- **Data source:** the IBM-hosted GitHub copy of the dataset was chosen over Kaggle so no API key is needed. The URL can be overridden with `CHURN_DATA_URL`.
- **Version ranges, not exact pins,** in `requirements.txt` for now. A lock file will be added before deployment (Phase 7).
- **Assumption:** the dataset is a single snapshot with no time column, so the split strategy will be stratified random splitting, not time-based.

See [docs/dataset.md](docs/dataset.md) for dataset details.
