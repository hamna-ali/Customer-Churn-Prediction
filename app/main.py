"""Production FastAPI application entrypoint for Customer Churn Prediction."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Ensure Matplotlib uses a writable local cache directory to avoid warnings and delays
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "churn_matplotlib"))

import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import health, model, prediction
from app.config import get_settings
from app.db.session import close_db_engine
from app.services.model_service import ModelService
from app.utils.logging import request_id_ctx_var, setup_logging

settings = get_settings()
logger = setup_logging(log_level=settings.log_level)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan context manager: loads model artifacts once at startup."""
    logger.info("Initializing Customer Churn Prediction FastAPI application...")
    try:
        model_service = ModelService.get_instance(settings)
        model_service.load_artifacts()
        logger.info("Champion model and SHAP explainer successfully loaded into memory.")
    except Exception as exc:
        logger.critical(f"FATAL: Failed to initialize model artifacts on startup: {exc}", exc_info=True)
        raise

    yield

    logger.info("Shutting down Customer Churn Prediction FastAPI application...")
    try:
        await close_db_engine()
        logger.info("Database connection engine disposed successfully.")
    except Exception as exc:
        logger.warning(f"Error during database engine shutdown: {exc}")


def create_app() -> FastAPI:
    """FastAPI Application Factory."""
    application = FastAPI(
        title=settings.api_title,
        version=settings.api_version,
        description=settings.api_description,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # 1. CORS Configuration
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # 2. Contextual Request ID & Access Logging Middleware
    @application.middleware("http")
    async def request_id_and_logging_middleware(
        request: Request, call_next
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id
        token = request_id_ctx_var.set(req_id)

        start_time = time.perf_counter()
        logger.info(f"Incoming request: {request.method} {request.url.path}")

        try:
            response = await call_next(request)
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            response.headers["X-Request-ID"] = req_id
            logger.info(
                f"Completed request: {request.method} {request.url.path} "
                f"Status: {response.status_code} [{duration_ms:.2f}ms]"
            )
            return response
        except Exception as exc:
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            logger.error(
                f"Uncaught exception on {request.method} {request.url.path} [{duration_ms:.2f}ms]: {exc}",
                exc_info=True,
            )
            raise
        finally:
            request_id_ctx_var.reset(token)

    # 3. Centralized Exception Handlers (Security: no internal stack traces leaked)
    @application.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": "HTTPException",
                "detail": exc.detail,
                "request_id": req_id,
            },
            headers={"X-Request-ID": req_id} if req_id else {},
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        logger.warning(f"Validation error on {request.url.path}: {exc.errors()}")
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "ValidationError",
                "message": "Input validation failed. Please inspect input features.",
                "details": exc.errors(),
                "request_id": req_id,
            },
            headers={"X-Request-ID": req_id} if req_id else {},
        )

    @application.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        logger.error(f"Internal server error: {exc}", exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "InternalServerError",
                "message": "An unexpected error occurred while processing the request.",
                "request_id": req_id,
            },
            headers={"X-Request-ID": req_id} if req_id else {},
        )

    # 4. Include Routers
    application.include_router(health.router)
    application.include_router(model.router)
    application.include_router(prediction.router)

    return application


app = create_app()
