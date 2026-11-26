"""Factory functions for classifier instances and preprocessing + classifier pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from churn.data.prepare_data import FeatureSpec, get_feature_spec
from churn.features.preprocessing import build_preprocessor


def compute_scale_pos_weight(y_train: pd.Series | np.ndarray) -> float:
    """Calculate scale_pos_weight from training labels only.

    Formula: number of negative training samples / number of positive training samples.
    """
    y_arr = np.asarray(y_train).ravel()
    neg_count = float((y_arr == 0).sum())
    pos_count = float((y_arr == 1).sum())
    if pos_count == 0:
        return 1.0
    return round(neg_count / pos_count, 4)


def create_pipeline(
    classifier: BaseEstimator,
    feature_spec: FeatureSpec | None = None,
) -> Pipeline:
    """Wrap an unfitted classifier and unfitted preprocessor into a single scikit-learn Pipeline.

    Ensures that preprocessing is fitted exclusively inside training folds during
    cross-validation, preventing data leakage across folds.
    """
    if feature_spec is None:
        feature_spec = get_feature_spec()

    preprocessor = build_preprocessor(feature_spec.numerical, feature_spec.categorical)
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def get_candidate_models(
    scale_pos_weight: float = 1.0, random_state: int = 42
) -> dict[str, BaseEstimator]:
    """Instantiate the standard catalog of baseline and comparison classification models.

    Parameters
    ----------
    scale_pos_weight : float, default=1.0
        Ratio of negative to positive samples in training set for XGBoost imbalance weighting.
    random_state : int, default=42
        Deterministic random seed.

    Returns
    -------
    dict[str, BaseEstimator]
        Dictionary mapping model descriptor names to unfitted estimators.
    """
    return {
        "Baseline (Dummy Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression (Unweighted)": LogisticRegression(
            penalty="l2",
            C=1.0,
            max_iter=1000,
            random_state=random_state,
        ),
        "Logistic Regression (Balanced)": LogisticRegression(
            penalty="l2",
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        ),
        "Decision Tree (Unweighted)": DecisionTreeClassifier(
            max_depth=6,
            random_state=random_state,
        ),
        "Decision Tree (Balanced)": DecisionTreeClassifier(
            max_depth=6,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random Forest (Unweighted)": RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Random Forest (Balanced)": RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost (Unweighted)": XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            scale_pos_weight=1.0,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost (Weighted)": XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
    }
