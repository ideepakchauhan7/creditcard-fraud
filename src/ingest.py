"""Data ingestion and validation for the Kaggle fraud dataset."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import (
    MissingDatasetError,
    ProjectError,
    ensure_directories,
    load_config,
    require_columns,
    require_dataset,
    setup_logging,
)


LOGGER = logging.getLogger(__name__)


def expected_columns(config: dict[str, Any]) -> list[str]:
    """Return the expected Kaggle dataset schema."""

    return config["data"]["numeric_features"] + [config["data"]["target_column"]]


def load_raw_data(config: dict[str, Any]) -> pd.DataFrame:
    """Load the raw Kaggle CSV after confirming it exists."""

    raw_path = require_dataset(config)
    LOGGER.info("Loading raw dataset from %s", raw_path)
    return pd.read_csv(raw_path)


def validate_schema(df: pd.DataFrame, config: dict[str, Any]) -> None:
    """Validate required columns, target labels, and missing values."""

    target = config["data"]["target_column"]
    require_columns(expected_columns(config), df.columns)

    labels = set(df[target].dropna().unique())
    if not labels.issubset({0, 1}):
        raise ProjectError(
            f"Target column '{target}' must contain only 0 and 1 labels; "
            f"found {sorted(labels)}."
        )

    null_counts = df[expected_columns(config)].isna().sum()
    null_counts = null_counts[null_counts > 0]
    if not null_counts.empty:
        raise ProjectError(
            "Dataset contains missing values in required columns: "
            f"{null_counts.to_dict()}"
        )


def dataset_stats(df: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Compute fraud-specific summary statistics."""

    target = config["data"]["target_column"]
    rows = int(len(df))
    frauds = int(df[target].sum())
    fraud_rate = float(frauds / rows) if rows else 0.0
    stats = {
        "rows": rows,
        "columns": int(df.shape[1]),
        "fraud_cases": frauds,
        "legitimate_cases": int(rows - frauds),
        "fraud_rate": fraud_rate,
        "amount_min": float(df["Amount"].min()),
        "amount_median": float(df["Amount"].median()),
        "amount_max": float(df["Amount"].max()),
        "time_min": float(df["Time"].min()),
        "time_max": float(df["Time"].max()),
    }
    return stats


def validate_dataset(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, validate, and summarize the raw dataset."""

    ensure_directories(config)
    df = load_raw_data(config)
    validate_schema(df, config)
    stats = dataset_stats(df, config)

    expected_rows = config["data"].get("expected_rows")
    expected_frauds = config["data"].get("expected_frauds")
    if expected_rows and stats["rows"] != expected_rows:
        LOGGER.warning(
            "Expected %s rows but found %s. Continuing because schema is valid.",
            expected_rows,
            stats["rows"],
        )
    if expected_frauds and stats["fraud_cases"] != expected_frauds:
        LOGGER.warning(
            "Expected %s fraud cases but found %s. Continuing because schema is valid.",
            expected_frauds,
            stats["fraud_cases"],
        )

    LOGGER.info("Dataset validation passed: %s", stats)
    return df, stats


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to the project YAML configuration.",
    )
    return parser


def main() -> int:
    """Run ingestion validation from the command line."""

    setup_logging()
    args = build_parser().parse_args()
    try:
        config = load_config(args.config)
        _, stats = validate_dataset(config)
    except MissingDatasetError as exc:
        LOGGER.error("%s", exc)
        return 2
    except ProjectError as exc:
        LOGGER.error("Validation failed: %s", exc)
        return 1

    LOGGER.info("Validation complete. Rows=%s Fraud=%s Rate=%.4f%%",
                stats["rows"], stats["fraud_cases"], stats["fraud_rate"] * 100)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
