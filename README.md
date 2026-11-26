
# Customer Churn Prediction System

## Overview

The Customer Churn Prediction System is an end-to-end machine learning application that predicts the likelihood of a telecommunications customer leaving a service. It combines a tuned XGBoost model with explainable AI, a FastAPI backend, PostgreSQL persistence, and a Streamlit dashboard to support churn analysis and customer-risk assessment.

The system is containerized with Docker and orchestrated using Docker Compose, with the dashboard communicating with the backend through REST APIs.

## Problem Statement

Customer churn can affect revenue, customer retention, and long-term business growth. Identifying customers who may leave is challenging when customer data contains multiple behavioral and service-related attributes.

Businesses need a reliable way to estimate churn risk, understand the factors influencing model predictions, and review prediction history. A useful solution must also provide consistent inference, traceable records, and an accessible interface for exploring results.

## Proposed Solution

The Customer Churn Prediction System uses the IBM Telco Customer Churn dataset to train and evaluate a machine learning pipeline that estimates customer churn probability.

A tuned XGBoost classifier generates predictions, while SHAP provides feature-level explanations of the model’s output. FastAPI exposes inference and history endpoints, PostgreSQL stores prediction records, and Streamlit provides an interactive dashboard for predictions, analytics, and model information.

The system uses a validation-selected decision threshold of **0.26**, chosen to prioritize churn recall while maintaining validation precision of at least 0.50. The model’s final holdout evaluation is reported separately from model selection.

## Features

- **Churn Prediction:** Estimates a customer’s churn probability and classifies the prediction using the configured decision threshold.
- **Risk Classification:** Assigns risk tiers to help users review customers who may need attention.
- **Explainable AI:** Uses SHAP to show feature contributions to individual predictions and support model transparency. Explanations describe model attribution, not causal relationships.
- **Customer Prediction Dashboard:** Provides an interface for submitting customer information and reviewing prediction results.
- **Risk Analytics:** Displays churn-related analytics and prediction summaries.
- **Prediction History:** Stores and retrieves prediction records, including customer identifiers, probabilities, classifications, request IDs, timestamps, and explanations.
- **Model Governance:** Presents model information and evaluation metrics to support review of model performance.
- **Batch Inference:** Supports predictions for multiple customer records through the backend API.
- **Containerized Deployment:** Runs the FastAPI backend and Streamlit dashboard as separate Docker Compose services.
- **Database Persistence:** Stores prediction records in PostgreSQL for retrieval and audit-oriented review.

## Technologies

- **Machine Learning:** Python, XGBoost, Scikit-learn
- **Model Explainability:** SHAP
- **Data Processing:** NumPy, Pandas
- **Backend:** FastAPI, Pydantic, Uvicorn
- **Database:** PostgreSQL, SQLAlchemy, asyncpg
- **Database Migrations:** Alembic
- **Frontend / Dashboard:** Streamlit, Plotly
- **Containerization & Orchestration:** Docker, Docker Compose
- **Testing:** pytest
- **Tools:** Git, GitHub, Postman, Swagger UI

## Model Evaluation

The final holdout test set contained **1,057 customers**, including 281 churners and 776 retained customers. At the selected threshold of 0.26, the model achieved:

- **PR-AUC:** 0.6730
- **ROC-AUC:** 0.8442
- **Churn Recall:** 78.65%
- **Precision:** 51.52%
- **F1-score:** 0.6225
- **Accuracy:** 74.65%

The threshold was selected using validation data before the final holdout evaluation. These results measure predictive performance; they do not establish that contacting flagged customers will prevent churn.

## Use Cases

- **Customer Retention:** Identify customers with elevated predicted churn risk for further review.
- **Customer Risk Analysis:** Explore churn probabilities and model-attributed factors across customer records.
- **Prediction Auditing:** Retrieve historical predictions and their associated explanations.
- **Model Review:** Inspect model information and evaluation metrics through the dashboard.
- **Application Integration:** Use REST API endpoints to integrate prediction and history functionality into other systems.

## System Architecture

The application is organized into two Docker Compose services:

- **FastAPI Backend:** Loads the trained model and SHAP explainer, handles prediction requests, and persists results to PostgreSQL.
- **Streamlit Dashboard:** Provides the user interface and communicates with FastAPI over HTTP.
- **PostgreSQL:** Stores prediction records and supports historical retrieval.
- **Docker Compose:** Runs the API and dashboard on a shared bridge network, with the dashboard waiting for the API health check before starting.

The dashboard does not load the model or access the database directly; those responsibilities remain in the backend.
