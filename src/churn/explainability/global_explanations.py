"""Global SHAP explainability visualizations, distributions, and summary tables."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import shap

from churn.explainability.feature_mapping import (
    aggregate_shap_by_original_feature,
    clean_feature_name,
    compute_encoded_feature_importance,
)


def plot_beeswarm(
    explanation: shap.Explanation,
    output_path: Path | str,
    max_display: int = 15,
) -> Path:
    """Generate and save standard SHAP summary beeswarm plot.

    Parameters
    ----------
    explanation : shap.Explanation
        Fitted SHAP explanation object.
    output_path : Path | str
        Output file path for the figure.
    max_display : int
        Maximum number of top features to show.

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
            "Matplotlib is required for plot_beeswarm(). "
            "Please install matplotlib to use plotting functions."
        ) from err

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Use cleaned display names for chart clarity
    exp_copy = shap.Explanation(
        values=explanation.values,
        base_values=explanation.base_values,
        data=explanation.data,
        feature_names=[clean_feature_name(n) for n in explanation.feature_names],
    )

    fig = plt.figure(figsize=(10, 8))
    shap.plots.beeswarm(exp_copy, max_display=max_display, show=False)
    plt.title(
        f"SHAP Summary Beeswarm (Top {max_display} Features)\n"
        "Impact on Predicted Churn Probability",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("SHAP Value (Change in Predicted Churn Probability)", fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close("all")
    return output_path


def plot_global_importance(
    explanation: shap.Explanation,
    output_path: Path | str,
    max_display: int = 15,
) -> Path:
    """Generate and save global feature importance bar chart of encoded features."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as err:
        raise ImportError(
            "Matplotlib is required for plot_global_importance(). "
            "Please install matplotlib to use plotting functions."
        ) from err

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    exp_copy = shap.Explanation(
        values=explanation.values,
        base_values=explanation.base_values,
        data=explanation.data,
        feature_names=[clean_feature_name(n) for n in explanation.feature_names],
    )

    fig = plt.figure(figsize=(10, 7))
    shap.plots.bar(exp_copy, max_display=max_display, show=False)
    plt.title(
        f"Global Feature Importance — Top {max_display} Encoded Features\n"
        "(Mean Absolute SHAP Value across Validation Set)",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Mean |SHAP Value| (Average Probability Shift)", fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close("all")
    return output_path


def plot_aggregated_importance(
    aggregated_df: pd.DataFrame,
    output_path: Path | str,
    max_display: int = 15,
) -> Path:
    """Plot horizontal bar chart of aggregated domain-level features."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError as err:
        raise ImportError(
            "Matplotlib and Seaborn are required for plot_aggregated_importance(). "
            "Please install matplotlib and seaborn to use plotting functions."
        ) from err

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    top_df = aggregated_df.head(max_display).copy()
    top_df.sort_values(by="mean_abs_shap", ascending=True, inplace=True)

    plt.figure(figsize=(10, 7))
    colors = sns.color_palette("viridis", len(top_df))
    bars = plt.barh(top_df["display_name"], top_df["mean_abs_shap"], color=colors)

    # Annotate percentage on bars
    for bar, pct in zip(bars, top_df["importance_pct"]):
        plt.text(
            bar.get_width() + 0.001,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="semibold",
        )

    plt.title(
        f"Aggregated Domain Feature Importance (Top {max_display} Features)\n"
        "(Sum of absolute SHAP contributions per customer, averaged over validation set)",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Mean Absolute SHAP Attribution (Probability Space)", fontsize=10)
    plt.xlim(0, max(top_df["mean_abs_shap"]) * 1.15)
    plt.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close("all")
    return output_path


def plot_feature_contribution_distributions(
    explanation: shap.Explanation,
    top_features: Sequence[str],
    output_path: Path | str,
) -> Path:
    """Generate distribution ridge/violin or box plots of top SHAP contributions."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError as err:
        raise ImportError(
            "Matplotlib and Seaborn are required for plot_feature_contribution_distributions(). "
            "Please install matplotlib and seaborn to use plotting functions."
        ) from err

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    feat_names = list(explanation.feature_names)
    indices = [feat_names.index(f) for f in top_features if f in feat_names]
    selected_names = [clean_feature_name(feat_names[i]) for i in indices]

    sub_shap = explanation.values[:, indices]
    df_plot = pd.DataFrame(sub_shap, columns=selected_names)

    plt.figure(figsize=(11, 6))
    sns.boxplot(data=df_plot, orient="h", palette="coolwarm")
    plt.axvline(0, color="red", linestyle="--", linewidth=1.2, alpha=0.8, label="Zero Effect")
    plt.title(
        "Distribution of SHAP Contributions for Key Features\n"
        "(Negative shifts decrease churn risk; Positive shifts increase churn risk)",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("SHAP Contribution to Churn Probability", fontsize=10)
    plt.legend(loc="lower right")
    plt.grid(axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close("all")
    return output_path


def generate_global_importance_reports(
    explanation: shap.Explanation,
    encoded_csv_path: Path | str,
    aggregated_csv_path: Path | str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute and persist both encoded and aggregated feature importance tables."""
    encoded_csv_path = Path(encoded_csv_path)
    aggregated_csv_path = Path(aggregated_csv_path)
    encoded_csv_path.parent.mkdir(parents=True, exist_ok=True)
    aggregated_csv_path.parent.mkdir(parents=True, exist_ok=True)

    shap_vals = np.asarray(explanation.values)
    feat_names = list(explanation.feature_names)

    # 1. Encoded importance
    df_encoded = compute_encoded_feature_importance(shap_vals, feat_names)
    df_encoded.to_csv(encoded_csv_path, index=False)

    # 2. Aggregated importance
    df_aggregated = aggregate_shap_by_original_feature(shap_vals, feat_names)
    df_aggregated.to_csv(aggregated_csv_path, index=False)

    return df_encoded, df_aggregated
