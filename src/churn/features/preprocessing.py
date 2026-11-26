"""Leakage-safe scikit-learn preprocessing pipeline and artifact persistence."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    numerical: Sequence[str], categorical: Sequence[str]
) -> ColumnTransformer:
    """Create an *unfitted* ColumnTransformer.

    - numerical: median imputation -> standard scaling
    - categorical: most-frequent imputation -> one-hot (unknown categories ignored)

    Imputers are a safety net for inference; the cleaned training data contains no NaNs.
    """
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, list(numerical)),
            ("cat", categorical_pipe, list(categorical)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Output feature names of a fitted preprocessor."""
    return [str(n) for n in preprocessor.get_feature_names_out()]


def save_preprocessor(preprocessor: ColumnTransformer, path: Path) -> Path:
    """Persist a fitted preprocessor with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)
    return path


def load_preprocessor(path: Path) -> ColumnTransformer:
    """Load a preprocessor saved by :func:`save_preprocessor`."""
    return joblib.load(path)
