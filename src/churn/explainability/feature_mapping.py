"""Feature mapping and encoded-to-original attribution aggregation."""

from __future__ import annotations

from collections.abc import Sequence
import numpy as np
import pandas as pd

# The 19 original customer feature names (excluding customerID and target Churn)
ORIGINAL_FEATURE_NAMES: list[str] = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def clean_feature_name(name: str) -> str:
    """Strip pipeline prefix (num__ or cat__) for human-readable display.

    Example:
        'cat__Contract_Month-to-month' -> 'Contract: Month-to-month'
        'num__tenure' -> 'Tenure (months)'
    """
    if name.startswith("num__"):
        clean = name[5:]
        if clean == "tenure":
            return "Tenure (months)"
        if clean == "MonthlyCharges":
            return "Monthly Charges ($)"
        if clean == "TotalCharges":
            return "Total Charges ($)"
        return clean
    if name.startswith("cat__"):
        clean = name[5:]
        if "_" in clean:
            prefix, rest = clean.split("_", 1)
            return f"{prefix}: {rest}"
        return clean
    return name


def get_encoded_to_original_mapping(
    encoded_feature_names: Sequence[str],
    original_feature_names: Sequence[str] | None = None,
) -> dict[str, str]:
    """Map each encoded ColumnTransformer feature name back to its original column.

    Parameters
    ----------
    encoded_feature_names : Sequence[str]
        Encoded feature names, e.g. ['num__tenure', 'cat__Contract_Month-to-month', ...]
    original_feature_names : Sequence[str], optional
        Known original feature names. If None, defaults to ORIGINAL_FEATURE_NAMES.

    Returns
    -------
    dict[str, str]
        Mapping from encoded feature name to original feature name.
    """
    if original_feature_names is None:
        original_feature_names = ORIGINAL_FEATURE_NAMES

    # Sort original names by descending length so longer prefixes match first
    sorted_orig = sorted(original_feature_names, key=len, reverse=True)

    mapping: dict[str, str] = {}
    for feat in encoded_feature_names:
        if feat.startswith("num__"):
            raw = feat[5:]
            mapping[feat] = raw if raw in original_feature_names else feat
        elif feat.startswith("cat__"):
            raw = feat[5:]
            matched = False
            for orig in sorted_orig:
                if raw.startswith(orig + "_"):
                    mapping[feat] = orig
                    matched = True
                    break
            if not matched:
                mapping[feat] = raw
        else:
            # Fallback direct lookup
            matched = False
            for orig in sorted_orig:
                if feat.startswith(orig):
                    mapping[feat] = orig
                    matched = True
                    break
            if not matched:
                mapping[feat] = feat
    return mapping


def get_original_to_encoded_indices(
    encoded_feature_names: Sequence[str],
    original_feature_names: Sequence[str] | None = None,
) -> dict[str, list[int]]:
    """Get the column indices of encoded features belonging to each original feature.

    Returns
    -------
    dict[str, list[int]]
        Mapping from original feature name to list of integer indices in the encoded array.
    """
    mapping = get_encoded_to_original_mapping(encoded_feature_names, original_feature_names)
    orig_to_idx: dict[str, list[int]] = {}
    for idx, enc_name in enumerate(encoded_feature_names):
        orig_name = mapping[enc_name]
        orig_to_idx.setdefault(orig_name, []).append(idx)
    return orig_to_idx


def compute_encoded_feature_importance(
    shap_values: np.ndarray,
    encoded_feature_names: Sequence[str],
) -> pd.DataFrame:
    """Compute mean absolute SHAP value for each individual encoded feature.

    Parameters
    ----------
    shap_values : np.ndarray
        Array of SHAP values with shape (n_samples, n_encoded_features).
    encoded_feature_names : Sequence[str]
        Names of the encoded features.

    Returns
    -------
    pd.DataFrame
        Sorted DataFrame with columns ['rank', 'encoded_feature', 'display_name',
        'original_feature', 'mean_abs_shap', 'importance_pct', 'cumulative_pct'].
    """
    if shap_values.ndim != 2:
        raise ValueError(f"Expected 2D shap_values, got shape {shap_values.shape}")
    if shap_values.shape[1] != len(encoded_feature_names):
        raise ValueError(
            f"Shape mismatch: shap_values has {shap_values.shape[1]} columns, "
            f"but {len(encoded_feature_names)} feature names provided."
        )

    mapping = get_encoded_to_original_mapping(encoded_feature_names)
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    total_importance = np.sum(mean_abs)

    df = pd.DataFrame(
        {
            "encoded_feature": list(encoded_feature_names),
            "display_name": [clean_feature_name(n) for n in encoded_feature_names],
            "original_feature": [mapping[n] for n in encoded_feature_names],
            "mean_abs_shap": mean_abs,
        }
    )
    df.sort_values(by="mean_abs_shap", ascending=False, inplace=True)
    df.reset_index(drop=True, inplace=True)
    df["rank"] = df.index + 1
    if total_importance > 0:
        df["importance_pct"] = (df["mean_abs_shap"] / total_importance) * 100.0
    else:
        df["importance_pct"] = 0.0
    df["cumulative_pct"] = df["importance_pct"].cumsum()

    # Reorder columns
    cols = [
        "rank",
        "encoded_feature",
        "display_name",
        "original_feature",
        "mean_abs_shap",
        "importance_pct",
        "cumulative_pct",
    ]
    return df[cols]


def aggregate_shap_by_original_feature(
    shap_values: np.ndarray,
    encoded_feature_names: Sequence[str],
    original_feature_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Aggregate encoded SHAP values back to their original domain features.

    Methodology:
    For each observation i, calculate the total absolute contribution of all encoded
    columns belonging to original feature F:
        Phi_{i, F} = sum_{f in F} |phi_{i, f}|
    Then calculate the mean absolute impact across all N observations:
        Mean_Abs_SHAP(F) = (1 / N) sum_{i=1}^N Phi_{i, F}

    Parameters
    ----------
    shap_values : np.ndarray
        Array of SHAP values with shape (n_samples, n_encoded_features).
    encoded_feature_names : Sequence[str]
        Names of the 46 encoded features.
    original_feature_names : Sequence[str], optional
        List of original features to include. If None, derived from mapping.

    Returns
    -------
    pd.DataFrame
        Sorted DataFrame with columns ['rank', 'original_feature', 'display_name',
        'encoded_column_count', 'mean_abs_shap', 'importance_pct', 'cumulative_pct'].
    """
    if shap_values.ndim != 2:
        raise ValueError(f"Expected 2D shap_values, got shape {shap_values.shape}")
    if shap_values.shape[1] != len(encoded_feature_names):
        raise ValueError(
            f"Shape mismatch: shap_values has {shap_values.shape[1]} columns, "
            f"but {len(encoded_feature_names)} feature names provided."
        )

    orig_to_idx = get_original_to_encoded_indices(encoded_feature_names, original_feature_names)

    records = []
    n_samples = shap_values.shape[0]

    for orig_name, indices in orig_to_idx.items():
        sub_shap = shap_values[:, indices]
        # Sum absolute contributions per observation, then take mean across observations
        sample_abs_sum = np.sum(np.abs(sub_shap), axis=1)  # shape: (n_samples,)
        mean_abs = float(np.mean(sample_abs_sum))

        records.append(
            {
                "original_feature": orig_name,
                "display_name": clean_feature_name(f"num__{orig_name}")
                if orig_name in ("tenure", "MonthlyCharges", "TotalCharges")
                else orig_name,
                "encoded_column_count": len(indices),
                "mean_abs_shap": mean_abs,
            }
        )

    df = pd.DataFrame(records)
    df.sort_values(by="mean_abs_shap", ascending=False, inplace=True)
    df.reset_index(drop=True, inplace=True)
    df["rank"] = df.index + 1

    total_importance = df["mean_abs_shap"].sum()
    if total_importance > 0:
        df["importance_pct"] = (df["mean_abs_shap"] / total_importance) * 100.0
    else:
        df["importance_pct"] = 0.0
    df["cumulative_pct"] = df["importance_pct"].cumsum()

    cols = [
        "rank",
        "original_feature",
        "display_name",
        "encoded_column_count",
        "mean_abs_shap",
        "importance_pct",
        "cumulative_pct",
    ]
    return df[cols]
