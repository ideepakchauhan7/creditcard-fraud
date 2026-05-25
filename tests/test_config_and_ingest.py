"""Tests for configuration and raw data validation."""

from __future__ import annotations

import pytest

from src.ingest import dataset_stats, validate_schema
from src.utils import ProjectError, load_config


def test_config_loads_project_metadata() -> None:
    """Config should expose the required project metadata."""

    config = load_config("config.yaml")
    assert config["project"]["intern_id"] == "CITS1758"
    assert config["paths"]["raw_data"] == "data/raw/creditcard.csv"


def test_validate_schema_accepts_required_columns(
    synthetic_transactions,
    test_config,
) -> None:
    """Schema validation should pass for required columns and binary target."""

    validate_schema(synthetic_transactions, test_config)
    stats = dataset_stats(synthetic_transactions, test_config)
    assert stats["rows"] == 40
    assert stats["fraud_cases"] == 4


def test_validate_schema_rejects_missing_columns(
    synthetic_transactions,
    test_config,
) -> None:
    """Schema validation should fail clearly when required columns are missing."""

    with pytest.raises(ProjectError, match="Missing required columns"):
        validate_schema(synthetic_transactions.drop(columns=["V2"]), test_config)
