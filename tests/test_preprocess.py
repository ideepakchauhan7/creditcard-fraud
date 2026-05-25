"""Tests for preprocessing and train-only resampling."""

from __future__ import annotations

import pytest

from src.preprocess import resample_training_data, split_and_scale


def test_stratified_split_preserves_fraud_presence(
    synthetic_transactions,
    test_config,
) -> None:
    """Both train and test splits should contain fraud examples."""

    pytest.importorskip("sklearn")
    train, test, _, feature_columns = split_and_scale(
        synthetic_transactions,
        test_config,
    )
    assert "Class" in train.columns
    assert "Class" in test.columns
    assert train["Class"].sum() > 0
    assert test["Class"].sum() > 0
    assert set(feature_columns) <= set(train.columns)


def test_resampling_expands_training_data_only(
    synthetic_transactions,
    test_config,
) -> None:
    """SMOTE should operate on the supplied training frame only."""

    pytest.importorskip("sklearn")
    pytest.importorskip("imblearn")
    train, test, _, _ = split_and_scale(synthetic_transactions, test_config)
    original_test_rows = len(test)
    resampled = resample_training_data(train, test_config, "smote")
    assert len(resampled) > len(train)
    assert len(test) == original_test_rows
    assert resampled["Class"].value_counts()[1] >= train["Class"].value_counts()[1]
