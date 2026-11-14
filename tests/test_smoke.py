"""Smoke tests verifying the project initializes correctly."""

import pytest

import churn
from churn.config import PROJECT_ROOT, load_config
from churn.data.ingestion import load_raw_data, raw_data_path


def test_package_imports():
    assert churn.__version__


def test_config_loads():
    cfg = load_config()
    assert cfg["data"]["target_column"] == "Churn"
    assert (PROJECT_ROOT / "configs" / "config.yaml").exists()


@pytest.mark.skipif(not raw_data_path().exists(), reason="Run scripts/download_data.py first")
def test_raw_data_schema():
    df = load_raw_data()
    assert not df.empty
    assert set(df["Churn"].unique()) <= {"Yes", "No"}
