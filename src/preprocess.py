"""Preprocessing, scaling, splitting, and resampling utilities."""

from __future__ import annotations

import argparse
import logging
from typing import Any

import numpy as np
import pandas as pd

from src.ingest import validate_dataset, validate_schema
from src.utils import (
    MissingDatasetError,
    ProjectError,
    ensure_directories,
    get_feature_columns,
    load_config,
    project_path,
    require_dependency,
    save_json,
    save_pickle,
    setup_logging,
)


LOGGER = logging.getLogger(__name__)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lightweight fraud-domain features.

    ``Time`` is seconds elapsed from the first transaction in the dataset.
    Converting it to an hour-of-day proxy helps expose daily fraud patterns,
    while log-transforming ``Amount`` reduces the impact of extreme purchases.
    """

    output = df.copy()
    output["Hour"] = (output["Time"] // 3600) % 24
    output["Amount_Log"] = np.log1p(output["Amount"].clip(lower=0))
    return output


def build_scaler(config: dict[str, Any]) -> Any:
    """Create the configured scikit-learn scaler."""

    preprocessing = require_dependency("sklearn.preprocessing", "scikit-learn")
    scaler_name = config.get("preprocess", {}).get("scaler", "robust").lower()
    if scaler_name == "standard":
        return preprocessing.StandardScaler()
    if scaler_name == "robust":
        return preprocessing.RobustScaler()
    raise ProjectError(f"Unsupported scaler '{scaler_name}'. Use robust or standard.")


def split_and_scale(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, Any, list[str]]:
    """Create stratified train/test splits and scale model features."""

    model_selection = require_dependency("sklearn.model_selection", "scikit-learn")
    target = config["data"]["target_column"]

    if config.get("preprocess", {}).get("add_engineered_features", True):
        df = add_engineered_features(df)

    feature_columns = get_feature_columns(config)
    validate_schema(df[config["data"]["numeric_features"] + [target]], config)

    x_train, x_test, y_train, y_test = model_selection.train_test_split(
        df[feature_columns],
        df[target],
        test_size=config["preprocess"]["test_size"],
        random_state=config["preprocess"]["random_state"],
        stratify=df[target],
    )

    scaler = build_scaler(config)
    x_train_scaled = pd.DataFrame(
        scaler.fit_transform(x_train),
        columns=feature_columns,
        index=x_train.index,
    )
    x_test_scaled = pd.DataFrame(
        scaler.transform(x_test),
        columns=feature_columns,
        index=x_test.index,
    )

    train = x_train_scaled.copy()
    train[target] = y_train.to_numpy()
    test = x_test_scaled.copy()
    test[target] = y_test.to_numpy()
    return train, test, scaler, feature_columns


def resample_training_data(
    train: pd.DataFrame,
    config: dict[str, Any],
    method: str,
) -> pd.DataFrame:
    """Apply SMOTE or ADASYN to training data only."""

    over_sampling = require_dependency("imblearn.over_sampling", "imbalanced-learn")
    target = config["data"]["target_column"]
    x_train = train.drop(columns=[target])
    y_train = train[target]
    settings = config["preprocess"]["resampling"]
    common_args = {
        "sampling_strategy": settings.get("sampling_strategy", 0.1),
        "random_state": config["preprocess"]["random_state"],
        "n_neighbors": settings.get("k_neighbors", 5),
    }

    if method == "smote":
        sampler = over_sampling.SMOTE(
            sampling_strategy=common_args["sampling_strategy"],
            random_state=common_args["random_state"],
            k_neighbors=common_args["n_neighbors"],
        )
    elif method == "adasyn":
        sampler = over_sampling.ADASYN(
            sampling_strategy=common_args["sampling_strategy"],
            random_state=common_args["random_state"],
            n_neighbors=common_args["n_neighbors"],
        )
    else:
        raise ProjectError(f"Unknown resampling method '{method}'.")

    LOGGER.info("Applying %s to training split only", method.upper())
    x_resampled, y_resampled = sampler.fit_resample(x_train, y_train)
    output = pd.DataFrame(x_resampled, columns=x_train.columns)
    output[target] = y_resampled
    return output


def preprocess_data(config: dict[str, Any]) -> dict[str, str]:
    """Run the full preprocessing workflow and save artifacts."""

    ensure_directories(config)
    df, _ = validate_dataset(config)
    train, test, scaler, feature_columns = split_and_scale(df, config)
    paths = config["paths"]

    train_path = project_path(paths["train_data"])
    test_path = project_path(paths["test_data"])
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    save_pickle(scaler, paths["scaler"])
    save_json(feature_columns, paths["feature_columns"])
    LOGGER.info("Saved train split to %s", train_path)
    LOGGER.info("Saved test split to %s", test_path)

    outputs = {
        "train": str(train_path),
        "test": str(test_path),
        "scaler": str(project_path(paths["scaler"])),
    }

    if config["preprocess"]["resampling"].get("enabled", True):
        for method in config["preprocess"]["resampling"].get("methods", []):
            resampled = resample_training_data(train, config, method)
            path_key = f"{method}_train"
            output_path = project_path(paths.get(path_key, paths["train_resampled"]))
            resampled.to_csv(output_path, index=False)
            outputs[method] = str(output_path)
            LOGGER.info("Saved %s training data to %s", method.upper(), output_path)

        default_source = config["training"].get("default_resampled_source", "smote")
        if default_source in outputs:
            default_df = pd.read_csv(outputs[default_source])
            default_df.to_csv(project_path(paths["train_resampled"]), index=False)
            outputs["train_resampled"] = str(project_path(paths["train_resampled"]))

    return outputs


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    return parser


def main() -> int:
    """Run preprocessing from the command line."""

    setup_logging()
    args = build_parser().parse_args()
    try:
        config = load_config(args.config)
        outputs = preprocess_data(config)
    except MissingDatasetError as exc:
        LOGGER.error("%s", exc)
        return 2
    except ProjectError as exc:
        LOGGER.error("Preprocessing failed: %s", exc)
        return 1

    LOGGER.info("Preprocessing complete: %s", outputs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
