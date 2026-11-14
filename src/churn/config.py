"""Configuration loading and project path resolution."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

load_dotenv(PROJECT_ROOT / ".env")


@lru_cache(maxsize=1)
def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the YAML config, applying supported environment-variable overrides."""
    with open(path, encoding="utf-8") as fh:
        config: dict[str, Any] = yaml.safe_load(fh)

    if url_override := os.getenv("CHURN_DATA_URL"):
        config["data"]["source_url"] = url_override
    return config


def resolve_path(relative: str) -> Path:
    """Resolve a config path relative to the project root."""
    return PROJECT_ROOT / relative
