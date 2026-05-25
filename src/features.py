"""Exploratory plots and feature analysis for fraud detection."""

from __future__ import annotations

import argparse
import logging
from typing import Any

import pandas as pd

from src.ingest import validate_dataset
from src.preprocess import add_engineered_features
from src.utils import (
    MissingDatasetError,
    ProjectError,
    ensure_directories,
    load_config,
    project_path,
    require_dependency,
    setup_logging,
)


LOGGER = logging.getLogger(__name__)


def save_class_distribution(df: pd.DataFrame, config: dict[str, Any]) -> None:
    """Save a class distribution bar chart."""

    plt = require_dependency("matplotlib.pyplot", "matplotlib")
    sns = require_dependency("seaborn")
    target = config["data"]["target_column"]
    output = project_path(config["paths"]["figures_dir"]) / "class_distribution.png"
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x=target)
    plt.title("Class Distribution")
    plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
    plt.ylabel("Transaction Count")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()
    LOGGER.info("Saved %s", output)


def save_correlation_matrix(df: pd.DataFrame, config: dict[str, Any]) -> None:
    """Save a feature correlation heatmap."""

    plt = require_dependency("matplotlib.pyplot", "matplotlib")
    sns = require_dependency("seaborn")
    output = project_path(config["paths"]["figures_dir"]) / "correlation_matrix.png"
    corr = df.corr(numeric_only=True)
    plt.figure(figsize=(14, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.1)
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()
    LOGGER.info("Saved %s", output)


def save_amount_analysis(df: pd.DataFrame, config: dict[str, Any]) -> None:
    """Save amount distribution by class."""

    plt = require_dependency("matplotlib.pyplot", "matplotlib")
    sns = require_dependency("seaborn")
    target = config["data"]["target_column"]
    output = project_path(config["paths"]["figures_dir"]) / "amount_by_class.png"
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x=target, y="Amount", showfliers=False)
    plt.title("Transaction Amount by Class")
    plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
    plt.ylabel("Amount")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()
    LOGGER.info("Saved %s", output)


def save_time_patterns(df: pd.DataFrame, config: dict[str, Any]) -> None:
    """Save hourly fraud-rate analysis."""

    plt = require_dependency("matplotlib.pyplot", "matplotlib")
    sns = require_dependency("seaborn")
    target = config["data"]["target_column"]
    output = project_path(config["paths"]["figures_dir"]) / "hourly_fraud_rate.png"
    hourly = df.groupby("Hour")[target].mean().reset_index()
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=hourly, x="Hour", y=target, marker="o")
    plt.title("Fraud Rate by Hour")
    plt.xlabel("Hour")
    plt.ylabel("Fraud Rate")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()
    LOGGER.info("Saved %s", output)


def save_pca_variance(df: pd.DataFrame, config: dict[str, Any]) -> None:
    """Save PCA explained variance diagnostics for V1-V28."""

    plt = require_dependency("matplotlib.pyplot", "matplotlib")
    decomposition = require_dependency("sklearn.decomposition", "scikit-learn")
    pca_features = config["data"]["pca_features"]
    output = project_path(config["paths"]["figures_dir"]) / "pca_variance.png"
    pca = decomposition.PCA(random_state=config["preprocess"]["random_state"])
    pca.fit(df[pca_features])
    explained = pca.explained_variance_ratio_.cumsum()

    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(explained) + 1), explained, marker="o")
    plt.title("Cumulative Explained Variance for V1-V28")
    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()
    LOGGER.info("Saved %s", output)


def run_feature_analysis(config: dict[str, Any]) -> None:
    """Generate all EDA and feature-analysis plots."""

    ensure_directories(config)
    df, _ = validate_dataset(config)
    df = add_engineered_features(df)
    save_class_distribution(df, config)
    save_correlation_matrix(df, config)
    save_amount_analysis(df, config)
    save_time_patterns(df, config)
    save_pca_variance(df, config)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    return parser


def main() -> int:
    """Run feature analysis from the command line."""

    setup_logging()
    args = build_parser().parse_args()
    try:
        config = load_config(args.config)
        run_feature_analysis(config)
    except MissingDatasetError as exc:
        LOGGER.error("%s", exc)
        return 2
    except ProjectError as exc:
        LOGGER.error("Feature analysis failed: %s", exc)
        return 1

    LOGGER.info("Feature analysis complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
