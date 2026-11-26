"""Hyperparameter tuning for classification pipelines using stratified cross-validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from churn.data.prepare_data import FeatureSpec, get_feature_spec
from churn.logger import get_logger
from churn.models.model_factory import compute_scale_pos_weight, create_pipeline

logger = get_logger(__name__)


def get_tuning_search_spaces(
    scale_pos_weight: float = 1.0,
) -> dict[str, tuple[BaseEstimator, dict[str, list[Any]]]]:
    """Return base estimators and search parameter grids for the four model architectures."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {
                "classifier__C": [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0],
                "classifier__class_weight": [None, "balanced"],
                "classifier__penalty": ["l2"],
                "classifier__solver": ["lbfgs"],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=42),
            {
                "classifier__max_depth": [3, 4, 5, 6, 8, 10, None],
                "classifier__min_samples_split": [2, 5, 10, 20],
                "classifier__min_samples_leaf": [1, 2, 4, 10, 20],
                "classifier__criterion": ["gini", "entropy"],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                "classifier__n_estimators": [50, 100, 150],
                "classifier__max_depth": [4, 6, 8, 10, None],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__max_features": ["sqrt", "log2", None],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
            {
                "classifier__n_estimators": [50, 100, 150],
                "classifier__max_depth": [3, 4, 5, 6],
                "classifier__learning_rate": [0.02, 0.05, 0.1, 0.2],
                "classifier__subsample": [0.7, 0.8, 1.0],
                "classifier__colsample_bytree": [0.7, 0.8, 1.0],
                "classifier__scale_pos_weight": [1.0, scale_pos_weight],
                "classifier__reg_lambda": [0.1, 1.0, 5.0, 10.0],
            },
        ),
    }


def tune_pipeline(
    pipeline: Pipeline,
    param_distributions: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    n_iter: int = 20,
    cv_splits: int = 5,
    scoring: str = "average_precision",
    random_state: int = 42,
    n_jobs: int = -1,
) -> RandomizedSearchCV:
    """Execute randomized search cross-validation on an unfitted pipeline.

    Parameters
    ----------
    pipeline : Pipeline
        Complete unfitted Pipeline with 'preprocessor' and 'classifier' steps.
    param_distributions : dict
        Hyperparameter search space prefixed with step name.
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series or np.ndarray
        Training labels.
    n_iter : int, default=20
        Number of parameter settings sampled.
    cv_splits : int, default=5
        Number of StratifiedKFold splits.
    scoring : str, default='average_precision'
        Primary optimization metric (PR-AUC).
    random_state : int, default=42
        Deterministic random seed.
    n_jobs : int, default=-1
        Number of parallel workers.

    Returns
    -------
    RandomizedSearchCV
        Fitted search object containing best_estimator_, best_params_, and best_score_.
    """
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        random_state=random_state,
        n_jobs=n_jobs,
        refit=True,
        error_score="raise",
    )
    search.fit(X_train, np.asarray(y_train).ravel())
    return search


def tune_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    feature_spec: FeatureSpec | None = None,
    n_iter: int = 20,
    random_state: int = 42,
) -> dict[str, dict[str, Any]]:
    """Tune all four model architectures (LR, DT, RF, XGB) on training data.

    Returns
    -------
    dict[str, dict[str, Any]]
        Dictionary with tuned pipelines, best parameters, and best CV PR-AUC scores.
    """
    if feature_spec is None:
        feature_spec = get_feature_spec()

    scale_pos_weight = compute_scale_pos_weight(y_train)
    spaces = get_tuning_search_spaces(scale_pos_weight=scale_pos_weight)

    results: dict[str, dict[str, Any]] = {}
    for name, (classifier, param_dist) in spaces.items():
        logger.info("Tuning %s (PR-AUC optimization)...", name)
        pipe = create_pipeline(classifier, feature_spec=feature_spec)
        search = tune_pipeline(
            pipeline=pipe,
            param_distributions=param_dist,
            X_train=X_train,
            y_train=y_train,
            n_iter=n_iter,
            random_state=random_state,
        )
        logger.info(
            "Tuned %s: Best CV PR-AUC = %.4f | Best params: %s",
            name,
            search.best_score_,
            search.best_params_,
        )
        results[name] = {
            "best_pipeline": search.best_estimator_,
            "best_params": search.best_params_,
            "best_cv_pr_auc": float(search.best_score_),
            "search_object": search,
        }

    return results
