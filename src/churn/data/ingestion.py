"""Raw dataset ingestion: download, checksum and schema validation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import requests

from churn.config import load_config, resolve_path
from churn.logger import get_logger

logger = get_logger(__name__)

_TIMEOUT_SECONDS = 60


class SchemaValidationError(ValueError):
    """Raised when the raw dataset does not match the expected schema."""


def raw_data_path() -> Path:
    cfg = load_config()["data"]
    return resolve_path(cfg["raw_dir"]) / cfg["raw_filename"]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_raw_data(force: bool = False) -> Path:
    """Download the raw dataset to data/raw/. Skips if already present unless forced."""
    cfg = load_config()["data"]
    destination = raw_data_path()
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not force:
        logger.info("Raw data already exists at %s (use force=True to re-download)", destination)
        return destination

    logger.info("Downloading dataset from %s", cfg["source_url"])
    response = requests.get(cfg["source_url"], timeout=_TIMEOUT_SECONDS)
    response.raise_for_status()
    destination.write_bytes(response.content)

    checksum = sha256_of(destination)
    destination.with_suffix(".sha256").write_text(f"{checksum}  {destination.name}\n")
    logger.info("Saved %s (sha256=%s)", destination, checksum)
    return destination


def validate_schema(df: pd.DataFrame) -> None:
    """Ensure the dataframe contains exactly the expected columns."""
    expected = load_config()["data"]["expected_columns"]
    missing = set(expected) - set(df.columns)
    unexpected = set(df.columns) - set(expected)
    if missing or unexpected:
        raise SchemaValidationError(f"missing={sorted(missing)} unexpected={sorted(unexpected)}")


def load_raw_data() -> pd.DataFrame:
    """Load the raw CSV as-is (no cleaning) and validate its schema."""
    df = pd.read_csv(raw_data_path())
    validate_schema(df)
    return df
