"""Stratified train/validation/test splitting with integrity checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class DataSplits:
    """Container for the three splits plus customer IDs for traceability."""

    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series
    ids_train: pd.Series
    ids_validation: pd.Series
    ids_test: pd.Series

    def items(self) -> dict[str, tuple[pd.DataFrame, pd.Series, pd.Series]]:
        return {
            "train": (self.X_train, self.y_train, self.ids_train),
            "validation": (self.X_validation, self.y_validation, self.ids_validation),
            "test": (self.X_test, self.y_test, self.ids_test),
        }


def stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    ids: pd.Series,
    train_size: float = 0.7,
    validation_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> DataSplits:
    """Two-stage stratified split: train vs temp, then temp into validation/test."""
    if abs((train_size + validation_size + test_size) - 1.0) > 1e-9:
        raise ValueError("Split sizes must sum to 1.0")

    X_train, X_tmp, y_train, y_tmp, id_train, id_tmp = train_test_split(
        X,
        y,
        ids,
        test_size=validation_size + test_size,
        stratify=y,
        random_state=random_state,
    )

    rel_test = test_size / (validation_size + test_size)
    X_val, X_test, y_val, y_test, id_val, id_test = train_test_split(
        X_tmp,
        y_tmp,
        id_tmp,
        test_size=rel_test,
        stratify=y_tmp,
        random_state=random_state,
    )

    splits = DataSplits(
        X_train=X_train,
        X_validation=X_val,
        X_test=X_test,
        y_train=y_train,
        y_validation=y_val,
        y_test=y_test,
        ids_train=id_train,
        ids_validation=id_val,
        ids_test=id_test,
    )
    validate_splits(splits, n_total=len(X))
    return splits


def validate_splits(splits: DataSplits, n_total: int, tolerance: float = 0.01) -> None:
    """Check sizes add up, IDs/indices are disjoint and class ratios are preserved."""
    parts = splits.items()
    sizes = {k: len(v[0]) for k, v in parts.items()}
    if sum(sizes.values()) != n_total:
        raise AssertionError(f"Split sizes {sizes} do not sum to {n_total}")

    for name, (X, y, ids) in parts.items():
        if not (len(X) == len(y) == len(ids)):
            raise AssertionError(f"{name}: X/y/ids length mismatch")
        if not (X.index.equals(y.index) and X.index.equals(ids.index)):
            raise AssertionError(f"{name}: X/y/ids index mismatch")

    id_sets = {k: set(v[2]) for k, v in parts.items()}
    names = list(id_sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if id_sets[a] & id_sets[b]:
                raise AssertionError(f"Customer IDs overlap between {a} and {b}")

    overall = pd.concat([v[1] for v in parts.values()]).mean()
    for name, (_, y, _) in parts.items():
        if abs(y.mean() - overall) > tolerance:
            raise AssertionError(f"{name} churn rate {y.mean():.4f} deviates from {overall:.4f}")


def split_summary(splits: DataSplits) -> dict[str, dict[str, float | int]]:
    """Rows, churn counts and churn rates per split."""
    out: dict[str, dict[str, float | int]] = {}
    for name, (X, y, _) in splits.items().items():
        out[name] = {
            "rows": int(len(X)),
            "columns": int(X.shape[1]),
            "churn_1": int(y.sum()),
            "churn_0": int((y == 0).sum()),
            "churn_rate": round(float(y.mean()), 4),
        }
    return out
