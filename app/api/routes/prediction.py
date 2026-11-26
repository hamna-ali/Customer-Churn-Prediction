"""Inference and history endpoints for customer churn prediction."""

from __future__ import annotations

import inspect
import logging
import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_prediction_service
from app.db.session import get_db
from app.repositories.prediction_repository import PredictionRepository
from app.schemas.prediction import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    PaginatedPredictionsResponse,
    PredictionRecordResponse,
    PredictionRequest,
    PredictionResponse,
)
from app.services.prediction_service import PredictionService

logger = logging.getLogger("churn.api.routes.prediction")

router = APIRouter(tags=["Predictions"])


class _HybridResponse:
    """Wrapper that behaves as sync result on direct access and executes async coroutine when awaited."""

    def __init__(self, sync_result, coro_func, *args, **kwargs):
        self._sync = sync_result
        self._coro_func = coro_func
        self._args = args
        self._kwargs = kwargs

    def __getattr__(self, name: str):
        return getattr(self._sync, name)

    def __repr__(self) -> str:
        return repr(self._sync)

    def __await__(self):
        return self._coro_func(*self._args, **self._kwargs).__await__()


async def _async_predict_churn(
    payload: PredictionRequest,
    request: Request,
    prediction_service: PredictionService,
    db: Optional[AsyncSession],
) -> PredictionResponse:
    req_id = getattr(request.state, "request_id", None)
    try:
        if db is not None:
            return await prediction_service.predict_and_persist(
                payload, db=db, request_id=req_id
            )
        return prediction_service.predict_single(payload, request_id=req_id)
    except Exception as exc:
        logger.error(f"Inference execution failed: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(exc)}",
        ) from exc


def predict_churn(
    payload: PredictionRequest,
    request: Request,
    prediction_service: PredictionService = Depends(get_prediction_service),
    db: Optional[AsyncSession] = Depends(get_db),
) -> PredictionResponse:
    """Execute single customer inference and persist prediction record."""
    req_id = getattr(request.state, "request_id", None)
    sync_res = prediction_service.predict_single(payload, request_id=req_id)
    return _HybridResponse(
        sync_res,
        _async_predict_churn,
        payload=payload,
        request=request,
        prediction_service=prediction_service,
        db=db,
    )


inspect.markcoroutinefunction(predict_churn)

router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict Customer Churn",
    description=(
        "Compute churn probability and binary classification for a single customer profile, "
        "persisting the prediction record to database and providing optional SHAP feature attribution."
    ),
)(predict_churn)


async def _async_predict_churn_batch(
    payload: BatchPredictionRequest,
    request: Request,
    prediction_service: PredictionService,
    db: Optional[AsyncSession],
) -> BatchPredictionResponse:
    req_id = getattr(request.state, "request_id", None)
    try:
        if db is not None:
            return await prediction_service.predict_batch_and_persist(
                payload, db=db, request_id=req_id
            )
        return prediction_service.predict_batch(payload, request_id=req_id)
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(val_err),
        ) from val_err
    except Exception as exc:
        logger.error(f"Batch inference execution failed: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch inference error: {str(exc)}",
        ) from exc


def predict_churn_batch(
    payload: BatchPredictionRequest,
    request: Request,
    prediction_service: PredictionService = Depends(get_prediction_service),
    db: Optional[AsyncSession] = Depends(get_db),
) -> BatchPredictionResponse:
    """Execute batch customer inference and atomically persist records."""
    req_id = getattr(request.state, "request_id", None)
    sync_res = prediction_service.predict_batch(payload, request_id=req_id)
    return _HybridResponse(
        sync_res,
        _async_predict_churn_batch,
        payload=payload,
        request=request,
        prediction_service=prediction_service,
        db=db,
    )


inspect.markcoroutinefunction(predict_churn_batch)

router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Batch Predict Customer Churn",
    description="Compute vectorized churn predictions for multiple customer profiles and persist to database.",
)(predict_churn_batch)


@router.get(
    "/predictions",
    response_model=PaginatedPredictionsResponse,
    status_code=status.HTTP_200_OK,
    summary="List Prediction Records",
    description="Retrieve paginated and filtered historical churn predictions.",
)
async def list_predictions(
    page: int = Query(default=1, ge=1, description="Page number"),
    page_size: int = Query(default=20, ge=1, le=100, description="Items per page"),
    customer_id: Optional[str] = Query(default=None, description="Filter by customer ID"),
    churn_prediction: Optional[int] = Query(
        default=None, ge=0, le=1, description="Filter by churn prediction (0 or 1)"
    ),
    risk_tier: Optional[str] = Query(default=None, description="Filter by operational risk tier"),
    start_date: Optional[datetime] = Query(
        default=None, description="Filter records created on or after UTC datetime"
    ),
    end_date: Optional[datetime] = Query(
        default=None, description="Filter records created on or before UTC datetime"
    ),
    sort_order: str = Query(
        default="desc",
        pattern="^(asc|desc)$",
        description="Sort order by created_at (asc or desc)",
    ),
    db: AsyncSession = Depends(get_db),
) -> PaginatedPredictionsResponse:
    """Retrieve paginated and filtered prediction records."""
    try:
        repo = PredictionRepository(db)
        items, total = await repo.list_predictions(
            page=page,
            page_size=page_size,
            customer_id=customer_id,
            churn_prediction=churn_prediction,
            risk_tier=risk_tier,
            start_date=start_date,
            end_date=end_date,
            sort_order=sort_order,
        )
        total_pages = (total + page_size - 1) // page_size if total > 0 else 0
        return PaginatedPredictionsResponse(
            items=[PredictionRecordResponse.model_validate(item) for item in items],
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
        )
    except Exception as exc:
        logger.error(f"Failed to query prediction records: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve prediction records: {str(exc)}",
        ) from exc


@router.get(
    "/predictions/{prediction_id}",
    response_model=PredictionRecordResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Prediction by ID",
    description="Retrieve a single historical prediction record by its UUID.",
)
async def get_prediction_by_id(
    prediction_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> PredictionRecordResponse:
    """Retrieve a single prediction record by primary key UUID."""
    try:
        repo = PredictionRepository(db)
        record = await repo.get_by_id(prediction_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Prediction record '{prediction_id}' not found.",
            )
        return PredictionRecordResponse.model_validate(record)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Failed to retrieve prediction record {prediction_id}: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve prediction record: {str(exc)}",
        ) from exc


@router.get(
    "/customers/{customer_id}/predictions",
    response_model=PaginatedPredictionsResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Customer Prediction History",
    description="Retrieve historical prediction records for a specific customer sorted newest first.",
)
async def get_customer_predictions(
    customer_id: str,
    page: int = Query(default=1, ge=1, description="Page number"),
    page_size: int = Query(default=20, ge=1, le=100, description="Items per page"),
    db: AsyncSession = Depends(get_db),
) -> PaginatedPredictionsResponse:
    """Retrieve historical prediction records for a specific customer."""
    try:
        repo = PredictionRepository(db)
        items, total = await repo.get_by_customer_id(
            customer_id=customer_id,
            page=page,
            page_size=page_size,
        )
        total_pages = (total + page_size - 1) // page_size if total > 0 else 0
        return PaginatedPredictionsResponse(
            items=[PredictionRecordResponse.model_validate(item) for item in items],
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
        )
    except Exception as exc:
        logger.error(f"Failed to retrieve customer {customer_id} prediction history: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve customer prediction history: {str(exc)}",
        ) from exc
