"""Deterministic, stateless data cleaning for the Telco churn dataset.

Every step here is row-wise and uses no statistics computed from the data, so it can be
applied to the full dataset before splitting without introducing leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from churn.config import load_config
from churn.logger import get_logger

logger = get_logger(__name__)

EXPECTED_STRUCTURAL_MISSING = 11
TARGET_MAPPING: dict[str, int] = {"No": 0, "Yes": 1}
SENIOR_MAPPING: dict[int, str] = {0: "No", 1: "Yes"}


class DataQualityError(ValueError):
    """Raised when the data violates an assumption established during EDA."""


@dataclass(frozen=True)
class FeatureSpec:
    """Column roles used throughout the pipeline."""

    id_column: str
    target: str
    numerical: tuple[str, ...]
    categorical: tuple[str, ...]

    @property
    def features(self) -> list[str]:
        return list(self.numerical) + list(self.categorical)


def get_feature_spec(cfg: dict[str, Any] | None = None) -> FeatureSpec:
    """Build the feature specification from ``configs/config.yaml``."""
    if cfg is None:
        cfg = load_config()
    return FeatureSpec(
        id_column=cfg["data"]["id_column"],
        target=cfg["data"]["target_column"],
        numerical=tuple(cfg["features"]["numerical"]),
        categorical=tuple(cfg["features"]["categorical"]),
    )


def clean_total_charges(
    df: pd.DataFrame, expected_missing: int | None = EXPECTED_STRUCTURAL_MISSING
) -> pd.DataFrame:
    """Convert ``TotalCharges`` to float and fill structural blanks with 0.

    Blank values are only accepted for customers with ``tenure == 0`` (not yet billed).
    Any other non-numeric value, or a missing count different from ``expected_missing``
    (skipped when ``None``), raises :class:`DataQualityError`.
    """
    out = df.copy()
    stripped = out["TotalCharges"].astype("string").str.strip()
    blank = stripped.isna() | stripped.eq("")
    numeric = pd.to_numeric(stripped.mask(blank), errors="coerce")

    unparseable = numeric.isna() & ~blank
    if unparseable.any():
        bad = stripped[unparseable].unique().tolist()[:5]
        raise DataQualityError(f"TotalCharges has non-numeric values: {bad}")

    missing = numeric.isna()
    n_missing = int(missing.sum())
    if expected_missing is not None and n_missing != expected_missing:
        raise DataQualityError(
            f"Expected exactly {expected_missing} missing TotalCharges, found {n_missing}"
        )

    unexpected = missing & out["tenure"].ne(0)
    if unexpected.any():
        raise DataQualityError(
            f"{int(unexpected.sum())} missing TotalCharges belong to customers with tenure > 0"
        )

    out["TotalCharges"] = numeric.fillna(0.0).astype(float)
    logger.info("TotalCharges: filled %d structural blanks (tenure == 0) with 0", n_missing)
    return out


def encode_senior_citizen(df: pd.DataFrame) -> pd.DataFrame:
    """Map SeniorCitizen 0/1 to categorical 'No'/'Yes' strings."""
    out = df.copy()
    if not out["SeniorCitizen"].isin(SENIOR_MAPPING).all():
        raise DataQualityError("SeniorCitizen contains values other than 0/1")
    out["SeniorCitizen"] = out["SeniorCitizen"].map(SENIOR_MAPPING)
    return out


def encode_target(series: pd.Series) -> pd.Series:
    """Map Churn 'Yes'/'No' to 1/0, raising on any other label."""
    mapped = series.map(TARGET_MAPPING)
    if mapped.isna().any():
        bad = series[mapped.isna()].unique().tolist()
        raise DataQualityError(f"Unexpected target labels: {bad}")
    return mapped.astype(int)


def validate_columns(df: pd.DataFrame, spec: FeatureSpec) -> None:
    """Ensure all id, target and feature columns are present."""
    required = [spec.id_column, spec.target] + spec.features
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataQualityError(f"Missing expected columns: {missing}")


def clean_data(
    raw: pd.DataFrame, expected_missing: int | None = EXPECTED_STRUCTURAL_MISSING
) -> pd.DataFrame:
    """Apply all stateless cleaning steps. The input frame is never mutated."""
    spec = get_feature_spec()
    validate_columns(raw, spec)
    df = clean_total_charges(raw, expected_missing=expected_missing)
    return encode_senior_citizen(df)


def separate_features(
    df: pd.DataFrame, spec: FeatureSpec | None = None
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Split a cleaned frame into ``X`` (features only), encoded ``y`` and customer IDs."""
    if spec is None:
        spec = get_feature_spec()
    validate_columns(df, spec)
    X = df[spec.features].copy()
    y = encode_target(df[spec.target]).rename(spec.target)
    ids = df[spec.id_column].copy()
    assert spec.id_column not in X.columns and spec.target not in X.columns
    return X, y, ids
