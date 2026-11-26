"""Prediction service for single and batch customer churn inference."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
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

logger = logging.getLogger("churn.api.prediction_service")


class PredictionService:
    """Service executing customer churn inference and threshold-based decisioning."""

    def __init__(
        self,
        model_service: ModelService,
        explanation_service: ExplanationService,
        settings: Optional[Settings] = None,
    ) -> None:
        self.model_service = model_service
        self.explanation_service = explanation_service
        self.settings = settings or get_settings()

    def _determine_risk_tier(self, probability: float, threshold: float) -> str:
        """Classify churn probability into business operational risk tiers."""
        if probability >= 0.60:
            return "High Risk"
        elif probability >= threshold:
            return "Medium Risk (Actionable Threat)"
        else:
            return "Low Risk (Safe / Retained)"

    def predict_single(
        self,
        request: PredictionRequest,
        request_id: Optional[str] = None,
    ) -> PredictionResponse:
        """Execute prediction for a single customer profile."""
        threshold = (
            request.threshold
            if request.threshold is not None
            else self.settings.default_threshold
        )

        customer = request.customer
        # Extract features dictionary strictly excluding customer_id
        feature_dict = customer.to_model_features()
        df = pd.DataFrame([feature_dict])

        # Execute model pipeline
        pipeline = self.model_service.get_model()
        prob = float(pipeline.predict_proba(df)[0, 1])
        prediction = int(prob >= threshold)
        pred_label = "Churn" if prediction == 1 else "Stay"
        risk_tier = self._determine_risk_tier(prob, threshold)

        # Optional SHAP explanation
        explanation = None
        if request.include_explanation:
            explanation = self.explanation_service.explain_customer(
                customer_df=df,
                predicted_prob=prob,
                top_n=5,
            )

        now_utc = datetime.now(timezone.utc).isoformat()
        return PredictionResponse(
            customer_id=customer.customer_id,
            churn_probability=round(prob, 4),
            churn_probability_pct=f"{prob * 100:.2f}%",
            decision_threshold=round(threshold, 4),
            churn_prediction=prediction,
            churn_prediction_label=pred_label,
            risk_tier=risk_tier,
            explanation=explanation,
            request_id=request_id,
            timestamp_utc=now_utc,
        )

    def predict_batch(
        self,
        request: BatchPredictionRequest,
        request_id: Optional[str] = None,
    ) -> BatchPredictionResponse:
        """Execute vectorized batch prediction for multiple customer profiles."""
        customers: List[CustomerFeatures] = request.customers
        if len(customers) > self.settings.max_batch_size:
            raise ValueError(
                f"Batch size {len(customers)} exceeds maximum permitted limit "
                f"of {self.settings.max_batch_size}."
            )

        threshold = (
            request.threshold
            if request.threshold is not None
            else self.settings.default_threshold
        )

        # Convert to DataFrame strictly with the 19 features
        records = [c.to_model_features() for c in customers]
        df = pd.DataFrame(records)

        pipeline = self.model_service.get_model()
        probabilities = pipeline.predict_proba(df)[:, 1]

        predictions: List[PredictionResponse] = []
        now_utc = datetime.now(timezone.utc).isoformat()

        for idx, (customer, prob_val) in enumerate(zip(customers, probabilities)):
            prob = float(prob_val)
            pred = int(prob >= threshold)
            pred_label = "Churn" if pred == 1 else "Stay"
            risk_tier = self._determine_risk_tier(prob, threshold)

            explanation = None
            if request.include_explanation:
                single_df = df.iloc[[idx]]
                explanation = self.explanation_service.explain_customer(
                    customer_df=single_df,
                    predicted_prob=prob,
                    top_n=5,
                )

            predictions.append(
                PredictionResponse(
                    customer_id=customer.customer_id,
                    churn_probability=round(prob, 4),
                    churn_probability_pct=f"{prob * 100:.2f}%",
                    decision_threshold=round(threshold, 4),
                    churn_prediction=pred,
                    churn_prediction_label=pred_label,
                    risk_tier=risk_tier,
                    explanation=explanation,
                    request_id=request_id,
                    timestamp_utc=now_utc,
                )
            )

        churn_count = sum(p.churn_prediction for p in predictions)
        stay_count = len(predictions) - churn_count
        mean_prob = float(np.mean(probabilities))

        return BatchPredictionResponse(
            predictions=predictions,
            batch_size=len(predictions),
            churn_count=churn_count,
            stay_count=stay_count,
            mean_churn_probability=round(mean_prob, 4),
            decision_threshold=round(threshold, 4),
            request_id=request_id,
            timestamp_utc=now_utc,
        )

    async def predict_and_persist(
        self,
        request: PredictionRequest,
        db: AsyncSession,
        request_id: Optional[str] = None,
    ) -> PredictionResponse:
        """Execute inference and persist record within database transaction."""
        resp = self.predict_single(request, request_id=request_id)
        repo = PredictionRepository(db)
        explanation_dict = resp.explanation.model_dump() if resp.explanation else None
        record_data = {
            "customer_id": resp.customer_id,
            "churn_probability": resp.churn_probability,
            "decision_threshold": resp.decision_threshold,
            "churn_prediction": resp.churn_prediction,
            "risk_tier": resp.risk_tier,
            "model_version": getattr(self.settings, "api_version", "1.0.0"),
            "explanation": explanation_dict,
            "request_id": resp.request_id,
        }
        record = await repo.create(record_data)
        resp.prediction_id = record.id
        return resp

    async def predict_batch_and_persist(
        self,
        request: BatchPredictionRequest,
        db: AsyncSession,
        request_id: Optional[str] = None,
    ) -> BatchPredictionResponse:
        """Execute vectorized batch inference and atomically persist records."""
        batch_resp = self.predict_batch(request, request_id=request_id)
        repo = PredictionRepository(db)
        records_data = []
        for p in batch_resp.predictions:
            explanation_dict = p.explanation.model_dump() if p.explanation else None
            records_data.append({
                "customer_id": p.customer_id,
                "churn_probability": p.churn_probability,
                "decision_threshold": p.decision_threshold,
                "churn_prediction": p.churn_prediction,
                "risk_tier": p.risk_tier,
                "model_version": getattr(self.settings, "api_version", "1.0.0"),
                "explanation": explanation_dict,
                "request_id": p.request_id,
            })
        records = await repo.create_batch(records_data)
        for p, rec in zip(batch_resp.predictions, records):
            p.prediction_id = rec.id
        return batch_resp
