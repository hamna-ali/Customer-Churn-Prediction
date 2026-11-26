"""Model and Explainer singleton lifecycle management service."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from app.config import Settings, get_settings
from churn.explainability.shap_explainer import ChurnSHAPExplainer

logger = logging.getLogger("churn.api.model_service")


class ModelService:
    """Thread-safe singleton managing the serialized champion model and SHAP explainer."""

    _instance: Optional[ModelService] = None

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.model: Optional[Pipeline] = None
        self.explainer: Optional[ChurnSHAPExplainer] = None
        self.metadata: Dict[str, Any] = {}
        self.feature_schema: Dict[str, Any] = {}
        self._is_initialized = False

    @classmethod
    def get_instance(cls, settings: Optional[Settings] = None) -> ModelService:
        """Singleton accessor."""
        if cls._instance is None:
            cls._instance = cls(settings)
        return cls._instance

    def load_artifacts(self) -> None:
        """Load and verify model pipeline, metadata, and SHAP explainer."""
        if self._is_initialized:
            logger.info("Model artifacts already loaded; skipping initialization.")
            return

        logger.info(f"Loading champion model pipeline from {self.settings.model_path}...")
        if not self.settings.model_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {self.settings.model_path}")

        # 1. Load pipeline
        self.model = joblib.load(self.settings.model_path)
        if not isinstance(self.model, Pipeline):
            raise TypeError(f"Expected scikit-learn Pipeline, got {type(self.model)}")

        # 2. Verify steps
        if "preprocessor" not in self.model.named_steps:
            raise KeyError("Pipeline is missing 'preprocessor' ColumnTransformer step.")
        if "classifier" not in self.model.named_steps:
            raise KeyError("Pipeline is missing 'classifier' step.")

        classifier = self.model.named_steps["classifier"]
        if not isinstance(classifier, XGBClassifier):
            raise TypeError(f"Expected XGBClassifier, got {type(classifier)}")

        preprocessor = self.model.named_steps["preprocessor"]
        encoded_features = preprocessor.get_feature_names_out()
        if len(encoded_features) != 46:
            raise ValueError(f"Expected 46 encoded features, got {len(encoded_features)}")

        # 3. Load metadata
        if self.settings.model_metadata_path.exists():
            with open(self.settings.model_metadata_path, encoding="utf-8") as f:
                self.metadata = json.load(f)
            logger.info("Loaded best model metadata successfully.")
        else:
            logger.warning(f"Metadata file not found at {self.settings.model_metadata_path}")

        # 4. Load feature names schema
        if self.settings.feature_names_path.exists():
            with open(self.settings.feature_names_path, encoding="utf-8") as f:
                self.feature_schema = json.load(f)
        else:
            self.feature_schema = {
                "input_numerical": ["tenure", "MonthlyCharges", "TotalCharges"],
                "input_categorical": [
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
                ],
            }

        # 5. Initialize SHAP Explainer using training background only
        logger.info(
            f"Initializing SHAP TreeExplainer from training data {self.settings.train_data_path} "
            f"with background size {self.settings.shap_background_size}..."
        )
        if not self.settings.train_data_path.exists():
            raise FileNotFoundError(
                f"Training data not found at {self.settings.train_data_path} for SHAP background."
            )

        X_train = pd.read_csv(self.settings.train_data_path)
        self.explainer = ChurnSHAPExplainer(
            pipeline=self.model,
            background_data=X_train,
            background_size=self.settings.shap_background_size,
            model_output="probability",
            random_state=self.settings.shap_random_state,
        )

        # 6. Verify prediction interface with a dummy sample
        dummy_row = X_train.iloc[[0]]
        test_pred = self.model.predict_proba(dummy_row)[:, 1]
        logger.info(
            f"Model interface verification passed. Sample prediction: {float(test_pred[0]):.4f}"
        )

        self._is_initialized = True
        logger.info("ModelService initialization complete.")

    @property
    def is_ready(self) -> bool:
        """Check if both model and explainer are initialized."""
        return self._is_initialized and self.model is not None and self.explainer is not None

    def get_model(self) -> Pipeline:
        """Return the loaded pipeline."""
        if not self.is_ready or self.model is None:
            raise RuntimeError("ModelService is not initialized. Call load_artifacts() first.")
        return self.model

    def get_explainer(self) -> ChurnSHAPExplainer:
        """Return the loaded SHAP explainer."""
        if not self.is_ready or self.explainer is None:
            raise RuntimeError("ModelService is not initialized. Call load_artifacts() first.")
        return self.explainer
