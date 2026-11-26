"""Feature dependence, interaction analysis, and plotting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import shap

from churn.explainability.feature_mapping import (
    clean_feature_name,
    get_encoded_to_original_mapping,
)


def plot_dependence(
    explanation: shap.Explanation,
    primary_feature: str,
    interaction_feature: str | None,
    output_path: Path | str,
    title_suffix: str = "",
) -> Path:
    """Generate and save a SHAP dependence scatter plot.

    Parameters
    ----------
    explanation : shap.Explanation
        Fitted SHAP explanation object (with feature_names attached).
    primary_feature : str
        Encoded feature name for the x-axis.
    interaction_feature : str | None
        Encoded feature name used for scatter color mapping (or None for automatic).
    output_path : Path | str
        Output file path.
    title_suffix : str
        Optional extra text for chart title.

    Returns
    -------
    Path
        Saved image path.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as err:
        raise ImportError(
            "Matplotlib is required for plot_dependence(). "
            "Please install matplotlib to use plotting functions."
        ) from err

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))

    color_arg = None
    if interaction_feature is not None and interaction_feature in explanation.feature_names:
        color_arg = explanation[:, interaction_feature]

    shap.plots.scatter(
        explanation[:, primary_feature],
        color=color_arg,
        ax=ax,
        show=False,
    )

    clean_primary = clean_feature_name(primary_feature)
    clean_inter = clean_feature_name(interaction_feature) if interaction_feature else "Auto"

    ax.set_title(
        f"SHAP Dependence: {clean_primary}\n"
        f"Interaction Color: {clean_inter} {title_suffix}",
        fontsize=11,
        fontweight="bold",
        pad=15,
    )
    ax.set_ylabel("SHAP Value (Impact on Churn Probability)", fontsize=10)
    ax.set_xlabel(f"{clean_primary} (Feature Value)", fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close("all")
    return output_path


def compute_top_tree_interactions(
    interaction_values: np.ndarray,
    feature_names: Sequence[str],
    top_n: int = 10,
) -> pd.DataFrame:
    """Calculate the top pairwise feature interactions from Lundberg tree interaction tensor.

    Parameters
    ----------
    interaction_values : np.ndarray
        3D array of shape (n_samples, n_features, n_features).
    feature_names : Sequence[str]
        Names of the encoded features.
    top_n : int
        Number of top interaction pairs to return.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['rank', 'feature_1', 'feature_2', 'display_1',
        'display_2', 'mean_abs_interaction', 'original_1', 'original_2'].
    """
    if interaction_values.ndim != 3:
        raise ValueError(
            f"Expected 3D interaction tensor, got shape {interaction_values.shape}"
        )

    n_features = len(feature_names)
    mapping = get_encoded_to_original_mapping(feature_names)

    # Average absolute interaction across all samples
    mean_abs_tensor = np.mean(np.abs(interaction_values), axis=0)  # shape (n_feat, n_feat)

    records = []
    # Loop over upper triangle excluding main diagonal (j < k)
    for j in range(n_features):
        for k in range(j + 1, n_features):
            val = float(mean_abs_tensor[j, k])
            if val > 1e-6:
                feat1 = feature_names[j]
                feat2 = feature_names[k]
                records.append(
                    {
                        "feature_1": feat1,
                        "feature_2": feat2,
                        "display_1": clean_feature_name(feat1),
                        "display_2": clean_feature_name(feat2),
                        "original_1": mapping[feat1],
                        "original_2": mapping[feat2],
                        "mean_abs_interaction": val,
                    }
                )

    df = pd.DataFrame(records)
    if not df.empty:
        df.sort_values(by="mean_abs_interaction", ascending=False, inplace=True)
        df.reset_index(drop=True, inplace=True)
        df["rank"] = df.index + 1
        cols = [
            "rank",
            "feature_1",
            "feature_2",
            "display_1",
            "display_2",
            "original_1",
            "original_2",
            "mean_abs_interaction",
        ]
        return df[cols].head(top_n)
    return pd.DataFrame(
        columns=[
            "rank",
            "feature_1",
            "feature_2",
            "display_1",
            "display_2",
            "original_1",
            "original_2",
            "mean_abs_interaction",
        ]
    )
