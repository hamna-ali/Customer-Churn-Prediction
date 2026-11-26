"""Dependency injection providers for FastAPI route handlers."""

from __future__ import annotations

from fastapi import Depends

from app.config import Settings, get_settings
from app.services.explanation_service import ExplanationService
from app.services.model_service import ModelService
from app.services.prediction_service import PredictionService


def get_model_service(settings: Settings = Depends(get_settings)) -> ModelService:
    """Provide initialized singleton ModelService instance."""
    return ModelService.get_instance(settings)


def get_explanation_service(
    model_service: ModelService = Depends(get_model_service),
) -> ExplanationService:
    """Provide ExplanationService instance."""
    return ExplanationService(model_service)


def get_prediction_service(
    model_service: ModelService = Depends(get_model_service),
    explanation_service: ExplanationService = Depends(get_explanation_service),
    settings: Settings = Depends(get_settings),
) -> PredictionService:
    """Provide PredictionService instance."""
    return PredictionService(
        model_service=model_service,
        explanation_service=explanation_service,
        settings=settings,
    )
