"""Model metadata, architectural specifications, and schema info endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import get_model_service
from app.config import Settings, get_settings
from app.schemas.prediction import ModelInfoResponse
from app.services.model_service import ModelService

router = APIRouter(prefix="/model", tags=["Model Information"])


@router.get(
    "/info",
    response_model=ModelInfoResponse,
    status_code=status.HTTP_200_OK,
    summary="Champion Model Metadata",
    description="Returns detailed specifications, feature schemas, and validation metrics for the champion model.",
)
def get_model_info(
    model_service: ModelService = Depends(get_model_service),
    settings: Settings = Depends(get_settings),
) -> ModelInfoResponse:
    """Retrieve metadata and schema information for the deployed champion model."""
    if not model_service.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not yet initialized.",
        )

    pipeline = model_service.get_model()
    classifier = pipeline.named_steps["classifier"]
    preprocessor = pipeline.named_steps["preprocessor"]

    meta = model_service.metadata
    base_val = 0.2740
    if model_service.explainer:
        base_val = float(model_service.explainer.explainer.expected_value)

    training_metrics = dict(meta.get("validation_metrics_default_0_5", {}))
    if "threshold_optimization" in meta:
        training_metrics["threshold_optimization"] = meta["threshold_optimization"]
        rec_opt = meta["threshold_optimization"].get("constrained_recall_threshold", {})
        training_metrics["operating_point_0_26"] = rec_opt

    return ModelInfoResponse(
        model_name=meta.get("model_name", "Tuned XGBoost"),
        classifier_type=type(classifier).__name__,
        pipeline_steps=[name for name, _ in pipeline.steps],
        total_input_features=len(meta.get("feature_schema", {}).get("numerical_features", []))
        + len(meta.get("feature_schema", {}).get("categorical_features", [])),
        total_encoded_features=len(preprocessor.get_feature_names_out()),
        default_threshold=settings.default_threshold,
        alternative_threshold=settings.alternative_threshold,
        baseline_churn_probability=round(base_val, 4),
        feature_schema=model_service.feature_schema,
        training_metrics=training_metrics,
        status="ready",
    )
