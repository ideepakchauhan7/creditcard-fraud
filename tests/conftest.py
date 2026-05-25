"""Pytest fixtures for fraud detection tests."""

from __future__ import annotations

from copy import deepcopy

import pandas as pd
import pytest

from src.utils import load_config


@pytest.fixture()
def test_config() -> dict:
    """Return a small test configuration compatible with synthetic data."""

    config = deepcopy(load_config("config.yaml"))
    config["data"]["numeric_features"] = ["Time", "Amount", "V1", "V2"]
    config["data"]["pca_features"] = ["V1", "V2"]
    config["preprocess"]["test_size"] = 0.25
    config["preprocess"]["resampling"]["sampling_strategy"] = 1.0
    config["preprocess"]["resampling"]["k_neighbors"] = 1
    return config


@pytest.fixture()
def synthetic_transactions() -> pd.DataFrame:
    """Create a deterministic imbalanced transaction dataset."""

    rows = []
    for index in range(40):
        is_fraud = 1 if index in {3, 11, 19, 31} else 0
        rows.append(
            {
                "Time": float(index * 120),
                "Amount": float(10 + index),
                "V1": float(index % 5),
                "V2": float((index % 7) - 3),
                "Class": is_fraud,
            }
        )
    return pd.DataFrame(rows)
