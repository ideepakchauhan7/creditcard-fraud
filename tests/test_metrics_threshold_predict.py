"""Tests for metrics, threshold tuning, and prediction validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluate import calculate_metrics
from src.predict import prepare_transactions, required_input_columns
from src.threshold import tune_threshold
from src.utils import ProjectError


def test_threshold_tuning_returns_valid_threshold() -> None:
    """Threshold tuning should select a value from the score range."""

    pytest.importorskip("sklearn")
    result = tune_threshold(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.2, 0.8, 0.9]),
        min_recall=0.5,
    )
    assert 0.0 <= result["threshold"] <= 1.0
    assert result["f1"] > 0


def test_metric_calculation_contains_fraud_metrics() -> None:
    """Evaluation should include PR-AUC, ROC-AUC, F1, and MCC."""

    pytest.importorskip("sklearn")
    result = calculate_metrics(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.4, 0.7, 0.9]),
        threshold=0.5,
    )
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert "pr_auc" in result
    assert "mcc" in result


def test_prediction_requires_all_payload_columns(test_config) -> None:
    """Prediction preparation should reject incomplete raw payloads."""

    columns = required_input_columns(test_config)
    assert columns == ["Time", "Amount", "V1", "V2"]
    incomplete = pd.DataFrame([{"Time": 1.0, "Amount": 2.0, "V1": 0.0}])
    with pytest.raises(ProjectError, match="Missing required columns"):
        prepare_transactions(incomplete, test_config, processed=False)
