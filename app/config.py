"""Application configuration and settings management using Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Production settings for Customer Churn Prediction FastAPI service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # API Metadata
    api_title: str = "Customer Churn Prediction API"
    api_version: str = "1.0.0"
    api_description: str = (
        "Production-grade REST API serving XGBoost customer churn predictions "
        "and SHAP explainability."
    )
    environment: str = Field(
        default="development",
        description="Runtime environment: development | testing | production",
    )

    # Server Configuration
    host: str = "127.0.0.1"
    port: int = 8000
    debug: bool = False

    # Database Configuration (PostgreSQL 18+ asyncpg)
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/customer_churn_db",
        alias="DATABASE_URL",
        description="Async PostgreSQL connection string using asyncpg driver",
    )
    db_pool_size: int = Field(default=10, ge=1, le=100)
    db_max_overflow: int = Field(default=20, ge=0, le=100)
    db_pool_timeout: float = Field(default=30.0, ge=1.0)
    db_echo: bool = False

    @property
    def database_url_masked(self) -> str:
        """Return the database URL with user credentials completely masked."""
        raw = self.database_url
        if "@" in raw:
            scheme_and_auth, host_and_db = raw.split("@", 1)
            scheme = scheme_and_auth.split("://")[0] if "://" in scheme_and_auth else "postgresql+asyncpg"
            return f"{scheme}://***:***@{host_and_db}"
        return "postgresql+asyncpg://***:***@localhost/customer_churn_db"

    # Model & Artifact Paths
    base_dir: Path = Path(__file__).resolve().parent.parent
    model_path: Path = Field(default=Path("artifacts/best_model.joblib"))
    model_metadata_path: Path = Field(default=Path("artifacts/best_model_metadata.json"))
    feature_names_path: Path = Field(default=Path("artifacts/feature_names.json"))
    train_data_path: Path = Field(default=Path("data/processed/X_train.csv"))

    # Operational Decision Thresholds
    default_threshold: float = Field(
        default=0.26,
        ge=0.01,
        le=0.99,
        description="Operating threshold balancing recall (84.64%) with precision >= 50%",
    )
    alternative_threshold: float = Field(
        default=0.32,
        ge=0.01,
        le=0.99,
        description="Maximum F1-score threshold (F1=0.6529)",
    )

    # SHAP Explainability Settings
    shap_background_size: int = Field(default=100, ge=10, le=1000)
    shap_random_state: int = 42

    # Batch Processing Limits
    max_batch_size: int = Field(default=500, ge=1, le=10000)

    # Security & CORS
    cors_origins: List[str] = Field(
        default=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        description="List of origins allowed to access the API via CORS",
    )

    # Logging
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Retrieve cached application settings instance."""
    return Settings()
