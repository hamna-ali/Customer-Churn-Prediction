"""Health check and service status endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from fastapi import APIRouter, Depends, status

from app.api.deps import get_model_service
from app.config import Settings, get_settings
from app.schemas.prediction import HealthResponse
from app.services.model_service import ModelService

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Service Health Check",
    description="Returns service readiness and loaded model artifact status.",
)
def check_health(
    model_service: ModelService = Depends(get_model_service),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Evaluate application health and model readiness."""
    is_ready = model_service.is_ready
    now_utc = datetime.now(timezone.utc).isoformat()

    return HealthResponse(
        status="healthy" if is_ready else "degraded",
        model_loaded=model_service.model is not None,
        explainer_loaded=model_service.explainer is not None,
        version=settings.api_version,
        environment=settings.environment,
        timestamp_utc=now_utc,
    )
