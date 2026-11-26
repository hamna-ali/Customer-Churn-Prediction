"""End-to-end Phase 3 preprocessing: clean -> split -> fit on train -> transform -> persist."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, issparse, save_npz
import sklearn

from churn.config import PROJECT_ROOT, load_config, resolve_path
from churn.data.ingestion import load_raw_data, raw_data_path, sha256_of
from churn.data.prepare_data import clean_data, get_feature_spec, separate_features
from churn.data.split import DataSplits, split_summary, stratified_split
from churn.features.preprocessing import (
    build_preprocessor,
    get_feature_names,
    save_preprocessor,
)
from churn.logger import get_logger

logger = get_logger(__name__)


def feature_engineering_diagnostics(
    X_train: pd.DataFrame, y_train: pd.Series
) -> dict[str, Any]:
    """Training-data-only diagnostics informing (not applying) feature engineering."""
    tc = X_train["TotalCharges"]
    ten = X_train["tenure"]
    mc = X_train["MonthlyCharges"]
    approx = ten * mc
    billed = ten > 0
    tenure_groups = pd.cut(
        ten, bins=[-1, 6, 12, 24, 48, 72], labels=["0-6", "7-12", "13-24", "25-48", "49-72"]
    )
    return {
        "pearson_tenure_totalcharges": round(float(ten.corr(tc)), 4),
        "pearson_monthly_totalcharges": round(float(mc.corr(tc)), 4),
        "pearson_tenure_monthly": round(float(ten.corr(mc)), 4),
        "pearson_tenure_x_monthly_vs_totalcharges": round(float(approx.corr(tc)), 4),
        "ratio_total_to_tenure_x_monthly_median": round(
            float((tc[billed] / approx[billed]).median()), 4
        ),
        "skew_totalcharges": round(float(tc.skew()), 4),
        "skew_log1p_totalcharges": round(float(np.log1p(tc).skew()), 4),
        "pointbiserial_churn_totalcharges": round(float(y_train.corr(tc)), 4),
        "pointbiserial_churn_log1p_totalcharges": round(
            float(y_train.corr(np.log1p(tc))), 4
        ),
        "pointbiserial_churn_tenure": round(float(y_train.corr(ten)), 4),
        "churn_rate_by_tenure_group": {
            str(k): round(float(v), 4)
            for k, v in y_train.groupby(tenure_groups, observed=True).mean().items()
        },
    }


def _save_splits(splits: DataSplits, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, (X, y, ids) in splits.items().items():
        for frame, stem in [
            (X, f"X_{name}"),
            (y.to_frame(), f"y_{name}"),
            (ids.to_frame(), f"ids_{name}"),
        ]:
            p = out_dir / f"{stem}.csv"
            frame.to_csv(p, index=False)
            paths.append(p)
    return paths


def run_preprocessing() -> dict[str, Any]:
    """Run Phase 3 and write processed data, artifacts and metadata. Returns the metadata."""
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    spec = get_feature_spec()
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    artifacts_dir = resolve_path(cfg["artifacts"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_data_path()
    sha_before = sha256_of(raw_path)
    raw = load_raw_data()
    df = clean_data(raw)
    X, y, ids = separate_features(df, spec)

    s = cfg["split"]
    splits = stratified_split(
        X,
        y,
        ids,
        train_size=float(s["train_size"]),
        validation_size=float(s["validation_size"]),
        test_size=float(s["test_size"]),
        random_state=seed,
    )

    preprocessor = build_preprocessor(spec.numerical, spec.categorical)
    preprocessor.fit(splits.X_train)
    feature_names = get_feature_names(preprocessor)

    transformed: dict[str, list[int]] = {}
    for name, (Xs, _, _) in splits.items().items():
        Xt = preprocessor.transform(Xs)
        data_to_check = Xt.data if issparse(Xt) else Xt
        if not np.all(np.isfinite(data_to_check)):
            raise ValueError(f"Non-finite values in transformed {name} matrix")
        save_npz(
            processed_dir / f"X_{name}_transformed.npz",
            Xt.tocsr() if issparse(Xt) else csr_matrix(Xt),
        )
        transformed[name] = list(Xt.shape)

    saved = _save_splits(splits, processed_dir)
    save_preprocessor(preprocessor, artifacts_dir / "preprocessor.joblib")
    (artifacts_dir / "feature_names.json").write_text(
        json.dumps(
            {
                "input_numerical": list(spec.numerical),
                "input_categorical": list(spec.categorical),
                "output_features": feature_names,
            },
            indent=2,
        )
    )

    sha_after = sha256_of(raw_path)
    if sha_before != sha_after:
        raise RuntimeError("Raw dataset changed during preprocessing")

    metadata: dict[str, Any] = {
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "random_state": seed,
        "split_sizes": {
            "train_size": float(s["train_size"]),
            "validation_size": float(s["validation_size"]),
            "test_size": float(s["test_size"]),
        },
        "stratified_on": spec.target,
        "raw_data": {
            "path": raw_path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": sha_after,
            "rows": len(raw),
            "columns": raw.shape[1],
        },
        "n_numerical": len(spec.numerical),
        "n_categorical": len(spec.categorical),
        "n_encoded_features": len(feature_names),
        "overall_churn_rate": round(float(y.mean()), 4),
        "splits": split_summary(splits),
        "transformed_shapes": transformed,
        "total_charges_structural_fills": int(
            (raw["TotalCharges"].astype(str).str.strip() == "").sum()
        ),
        "fe_diagnostics_train_only": feature_engineering_diagnostics(
            splits.X_train, splits.y_train
        ),
        "versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
        },
        "files": [p.relative_to(PROJECT_ROOT).as_posix() for p in saved],
    }
    (artifacts_dir / "split_metadata.json").write_text(json.dumps(metadata, indent=2))
    logger.info("Preprocessing complete: %d encoded features", len(feature_names))
    return metadata
