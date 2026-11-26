"""MLflow tracking integration for experiment parameter, metric, and artifact logging."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.pipeline import Pipeline

from churn.config import PROJECT_ROOT
from churn.logger import get_logger

logger = get_logger(__name__)

DEFAULT_EXPERIMENT_NAME = "customer-churn-prediction"
DEFAULT_TRACKING_DIR = PROJECT_ROOT / "mlruns"


def setup_mlflow(
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_dir: Path = DEFAULT_TRACKING_DIR,
) -> str:
    """Configure local MLflow tracking directory and active experiment.

    Returns
    -------
    str
        Experiment ID.
    """
    tracking_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = tracking_dir.as_uri()
    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(experiment_name)
    else:
        experiment_id = experiment.experiment_id

    mlflow.set_experiment(experiment_name)
    logger.info("MLflow configured at %s | Experiment: %s (ID: %s)", tracking_uri, experiment_name, experiment_id)
    return experiment_id


def log_experiment_run(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    model: Pipeline | None = None,
    artifacts: list[Path] | None = None,
    tags: dict[str, str] | None = None,
) -> str:
    """Log an MLflow run with sanitized parameters, numerical metrics, and artifacts.

    Returns
    -------
    str
        MLflow run ID.
    """
    setup_mlflow()

    with mlflow.start_run(run_name=run_name) as run:
        # Sanitize parameters (MLflow limits param value length to 500 chars and requires scalar/string)
        clean_params: dict[str, Any] = {}
        for k, v in params.items():
            if isinstance(v, (int, float, str, bool)):
                clean_params[str(k)] = v
            else:
                clean_params[str(k)] = str(v)[:250]
        if clean_params:
            mlflow.log_params(clean_params)

        # Log metrics (must be numeric, ignoring NaNs and infinities)
        clean_metrics: dict[str, float] = {}
        for k, v in metrics.items():
            try:
                val = float(v)
                if not (math.isnan(val) or math.isinf(val)):
                    clean_metrics[str(k)] = val
            except (ValueError, TypeError):
                continue
        if clean_metrics:
            mlflow.log_metrics(clean_metrics)

        # Log custom tags
        if tags:
            mlflow.set_tags(tags)

        # Log artifacts (e.g. plot images, reports)
        if artifacts:
            for art in artifacts:
                if art.exists():
                    mlflow.log_artifact(str(art))

        # Log model pipeline
        if model is not None:
            try:
                mlflow.sklearn.log_model(model, artifact_path="model")
            except Exception as e:
                logger.warning("Could not log model via mlflow.sklearn: %s", e)

        run_id = run.info.run_id
        logger.info("Logged MLflow run '%s' (Run ID: %s)", run_name, run_id)
        return run_id
