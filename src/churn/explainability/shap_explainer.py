"""SHAP TreeExplainer integration for customer churn XGBoost pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


class ChurnSHAPExplainer:
    """Production-grade SHAP explainer for the Customer Churn prediction system.

    Encapsulates:
    1. Preprocessor extraction and feature transformation.
    2. TreeExplainer initialization with representative training background.
    3. Probability-space explanations (interventional feature perturbation).
    4. Exact additivity and reconstruction verification.
    5. Tree interaction value computation.
    """

    def __init__(
        self,
        pipeline: Pipeline | Path | str,
        background_data: pd.DataFrame | np.ndarray | None = None,
        background_size: int = 100,
        model_output: str = "probability",
        random_state: int = 42,
    ) -> None:
        """Initialize ChurnSHAPExplainer.

        Parameters
        ----------
        pipeline : Pipeline | Path | str
            Trained scikit-learn Pipeline (with 'preprocessor' and 'classifier' steps),
            or a filesystem path to the serialized joblib artifact.
        background_data : pd.DataFrame | np.ndarray | None
            Training features from which to sample the background dataset.
            If None, must provide background before computing probability SHAP values.
        background_size : int
            Number of representative training background samples (default 100).
        model_output : str
            Explanation space: 'probability' (recommended) or 'raw' (log-odds margin).
        random_state : int
            Reproducibility seed.
        """
        self.random_state = random_state
        self.model_output = model_output
        self.background_size = background_size

        # 1. Load pipeline if path provided
        if isinstance(pipeline, (str, Path)):
            self.pipeline_path = Path(pipeline)
            self.pipeline: Pipeline = joblib.load(self.pipeline_path)
        elif isinstance(pipeline, Pipeline):
            self.pipeline_path = None
            self.pipeline = pipeline
        else:
            raise TypeError(f"Expected Pipeline or path, got {type(pipeline)}")

        # 2. Extract preprocessor and classifier
        if "preprocessor" not in self.pipeline.named_steps:
            raise KeyError("Pipeline is missing 'preprocessor' step.")
        if "classifier" not in self.pipeline.named_steps:
            raise KeyError("Pipeline is missing 'classifier' step.")

        self.preprocessor = self.pipeline.named_steps["preprocessor"]
        self.classifier: XGBClassifier = self.pipeline.named_steps["classifier"]

        if not isinstance(self.classifier, XGBClassifier):
            raise TypeError(
                f"Expected XGBClassifier in pipeline, got {type(self.classifier).__name__}"
            )

        # 3. Extract feature names
        self.feature_names = [str(n) for n in self.preprocessor.get_feature_names_out()]

        # 4. Prepare background dataset if provided
        self.background_transformed: np.ndarray | None = None
        if background_data is not None:
            if isinstance(background_data, pd.DataFrame):
                bg_trans = self.preprocessor.transform(background_data)
            else:
                bg_trans = np.asarray(background_data)

            if len(bg_trans) > background_size:
                self.background_transformed = shap.sample(
                    bg_trans, background_size, random_state=self.random_state
                )
            else:
                self.background_transformed = bg_trans

        # 5. Initialize TreeExplainer
        self.explainer: shap.TreeExplainer = self._build_explainer(model_output=self.model_output)

        # Lazy raw margin explainer for Lundberg interaction matrix
        self._raw_explainer: shap.TreeExplainer | None = None

    def _build_explainer(self, model_output: str) -> shap.TreeExplainer:
        """Construct the underlying shap.TreeExplainer instance."""
        if model_output == "probability":
            if self.background_transformed is None:
                raise ValueError(
                    "Probability-space TreeExplainer requires a background dataset. "
                    "Provide background_data from training set."
                )
            return shap.TreeExplainer(
                self.classifier,
                data=self.background_transformed,
                model_output="probability",
                feature_perturbation="interventional",
            )
        elif model_output == "raw":
            return shap.TreeExplainer(
                self.classifier,
                model_output="raw",
                feature_perturbation="tree_path_dependent",
            )
        else:
            raise ValueError(
                f"Unsupported model_output: {model_output}. Choose 'probability' or 'raw'."
            )

    def transform_features(self, X_raw: pd.DataFrame) -> np.ndarray:
        """Transform raw tabular features using the fitted preprocessor without fitting."""
        return self.preprocessor.transform(X_raw)

    def explain(self, X_raw: pd.DataFrame | np.ndarray) -> shap.Explanation:
        """Generate SHAP explanations for input samples.

        Parameters
        ----------
        X_raw : pd.DataFrame | np.ndarray
            Raw features DataFrame (19 columns) or pre-transformed matrix (46 columns).

        Returns
        -------
        shap.Explanation
            SHAP explanation object populated with values, base_values, and feature names.
        """
        if isinstance(X_raw, pd.DataFrame):
            X_trans = self.transform_features(X_raw)
        else:
            X_trans = np.asarray(X_raw)

        explanation = self.explainer(X_trans)

        # Ensure feature_names attribute is attached
        explanation.feature_names = list(self.feature_names)
        return explanation

    def verify_additivity(
        self,
        explanation: shap.Explanation,
        X_raw: pd.DataFrame,
        tolerance: float = 1e-4,
    ) -> dict[str, float]:
        """Verify SHAP additivity: base_value + sum(shap_values) == model_output.

        Parameters
        ----------
        explanation : shap.Explanation
            Computed SHAP explanations.
        X_raw : pd.DataFrame
            Original raw features matching the explanation rows.
        tolerance : float
            Maximum allowable absolute discrepancy.

        Returns
        -------
        dict[str, float]
            Verification metrics: 'max_abs_diff', 'mean_abs_diff', 'pass_verification'.
        """
        shap_values = np.asarray(explanation.values)
        base_values = np.asarray(explanation.base_values)

        if base_values.ndim == 0:
            base_values = np.full(shap_values.shape[0], float(base_values))
        elif len(base_values) != shap_values.shape[0]:
            base_values = np.full(shap_values.shape[0], float(base_values[0]))

        reconstructed = base_values + np.sum(shap_values, axis=1)

        X_trans = self.transform_features(X_raw)
        if self.model_output == "probability":
            # Target positive class churn probability
            target_output = self.classifier.predict_proba(X_trans)[:, 1]
        else:
            target_output = self.classifier.predict(X_trans, output_margin=True)

        diff = np.abs(reconstructed - target_output)
        max_diff = float(np.max(diff))
        mean_diff = float(np.mean(diff))

        is_valid = max_diff <= tolerance
        if not is_valid:
            raise ValueError(
                f"SHAP additivity verification failed! Max discrepancy {max_diff:.6e} "
                f"exceeds tolerance {tolerance:.6e}."
            )

        return {
            "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff,
            "pass_verification": 1.0 if is_valid else 0.0,
            "sample_count": float(len(diff)),
        }

    def compute_interaction_values(
        self,
        X_raw: pd.DataFrame | np.ndarray,
    ) -> np.ndarray:
        """Compute Lundberg tree interaction values in margin (log-odds) space.

        Returns
        -------
        np.ndarray
            3D array of shape (n_samples, n_features, n_features).
        """
        if self._raw_explainer is None:
            self._raw_explainer = shap.TreeExplainer(
                self.classifier,
                model_output="raw",
                feature_perturbation="tree_path_dependent",
            )

        if isinstance(X_raw, pd.DataFrame):
            X_trans = self.transform_features(X_raw)
        else:
            X_trans = np.asarray(X_raw)

        return self._raw_explainer.shap_interaction_values(X_trans)

    def save_artifacts(
        self,
        explanation: shap.Explanation,
        output_npz_path: Path | str,
        metadata_path: Path | str,
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        """Persist SHAP values and comprehensive metadata."""
        output_npz_path = Path(output_npz_path)
        metadata_path = Path(metadata_path)
        output_npz_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)

        # Save numpy archive
        base_vals = np.asarray(explanation.base_values)
        if base_vals.ndim == 0:
            base_vals = np.array([float(base_vals)])

        np.savez_compressed(
            output_npz_path,
            values=np.asarray(explanation.values, dtype=np.float32),
            base_values=base_vals.astype(np.float32),
            data=np.asarray(explanation.data, dtype=np.float32),
            feature_names=np.array(self.feature_names, dtype=str),
        )

        # Save metadata JSON
        meta = {
            "shap_version": shap.__version__,
            "model_type": type(self.classifier).__name__,
            "model_output": self.model_output,
            "background_size": self.background_size,
            "random_state": self.random_state,
            "encoded_feature_count": len(self.feature_names),
            "sample_count": len(explanation.values),
            "expected_base_value": float(np.mean(base_vals)),
            "npz_artifact_path": str(output_npz_path),
        }
        if extra_metadata:
            meta.update(extra_metadata)

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
