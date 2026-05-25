"""Train fraud detection models with imbalance-aware strategies."""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.preprocess import preprocess_data, resample_training_data
from src.threshold import tune_threshold
from src.utils import (
    MissingDatasetError,
    ProjectError,
    ensure_directories,
    get_feature_columns,
    load_config,
    model_filename,
    project_path,
    require_dependency,
    save_json,
    save_pickle,
    setup_logging,
)


LOGGER = logging.getLogger(__name__)
SUPERVISED_MODELS = [
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
]
UNSUPERVISED_MODELS = ["isolation_forest", "autoencoder"]
ALL_MODELS = SUPERVISED_MODELS + UNSUPERVISED_MODELS


def gpu_available() -> bool:
    """Return True when ``nvidia-smi`` succeeds."""

    executable = shutil.which("nvidia-smi")
    if not executable:
        return False
    result = subprocess.run(
        [executable],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def load_training_frame(config: dict[str, Any]) -> pd.DataFrame:
    """Load the processed training split, creating it if needed."""

    train_path = project_path(config["paths"]["train_data"])
    if not train_path.exists():
        LOGGER.info("Processed training data missing; running preprocessing.")
        preprocess_data(config)
    return pd.read_csv(train_path)


def split_validation(
    train: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a validation split from processed training data."""

    model_selection = require_dependency("sklearn.model_selection", "scikit-learn")
    target = config["data"]["target_column"]
    feature_columns = [col for col in train.columns if col != target]
    x_train, x_valid, y_train, y_valid = model_selection.train_test_split(
        train[feature_columns],
        train[target],
        test_size=config["training"]["validation_size"],
        random_state=config["preprocess"]["random_state"],
        stratify=train[target],
    )
    max_rows = config["training"].get("max_train_rows")
    if max_rows and len(x_train) > max_rows:
        sample = x_train.sample(
            n=max_rows,
            random_state=config["preprocess"]["random_state"],
        ).index
        x_train = x_train.loc[sample]
        y_train = y_train.loc[sample]
    return x_train, x_valid, y_train, y_valid


def score_model(model: Any, x_values: pd.DataFrame) -> np.ndarray:
    """Return fraud scores for classifiers with common sklearn-like APIs."""

    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x_values)[:, 1])
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(x_values))
        return normalize_scores(scores)
    predictions = np.asarray(model.predict(x_values))
    return predictions.astype(float)


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Min-max normalize arbitrary anomaly scores to a 0-1 range."""

    scores = np.asarray(scores, dtype=float)
    minimum = np.min(scores)
    maximum = np.max(scores)
    if maximum == minimum:
        return np.zeros_like(scores)
    return (scores - minimum) / (maximum - minimum)


def build_supervised_model(
    model_name: str,
    config: dict[str, Any],
    y_train: pd.Series,
    strategy: str,
) -> Any:
    """Instantiate a supervised model with strategy-specific imbalance settings."""

    settings = config["training"]["models"][model_name]
    random_state = config["preprocess"]["random_state"]

    if model_name == "logistic_regression":
        linear_model = require_dependency("sklearn.linear_model", "scikit-learn")
        return linear_model.LogisticRegression(
            max_iter=settings.get("max_iter", 1000),
            solver=settings.get("solver", "liblinear"),
            class_weight=(
                settings.get("class_weight", "balanced")
                if strategy == "weighted"
                else None
            ),
            random_state=random_state,
        )

    if model_name == "random_forest":
        ensemble = require_dependency("sklearn.ensemble", "scikit-learn")
        return ensemble.RandomForestClassifier(
            n_estimators=settings.get("n_estimators", 200),
            max_depth=settings.get("max_depth"),
            min_samples_leaf=settings.get("min_samples_leaf", 2),
            n_jobs=settings.get("n_jobs", -1),
            class_weight=(
                settings.get("class_weight", "balanced_subsample")
                if strategy == "weighted"
                else None
            ),
            random_state=random_state,
        )

    if model_name == "xgboost":
        xgboost = require_dependency("xgboost")
        negatives = max(int((y_train == 0).sum()), 1)
        positives = max(int((y_train == 1).sum()), 1)
        params = {
            "n_estimators": settings.get("n_estimators", 300),
            "max_depth": settings.get("max_depth", 4),
            "learning_rate": settings.get("learning_rate", 0.05),
            "subsample": settings.get("subsample", 0.9),
            "colsample_bytree": settings.get("colsample_bytree", 0.9),
            "eval_metric": settings.get("eval_metric", "aucpr"),
            "random_state": random_state,
            "n_jobs": -1,
        }
        if strategy == "weighted":
            params["scale_pos_weight"] = negatives / positives
        if config["training"].get("use_gpu_if_available", True) and gpu_available():
            params["device"] = "cuda"
            params["tree_method"] = "hist"
        return xgboost.XGBClassifier(**params)

    if model_name == "lightgbm":
        lightgbm = require_dependency("lightgbm")
        return lightgbm.LGBMClassifier(
            n_estimators=settings.get("n_estimators", 300),
            num_leaves=settings.get("num_leaves", 31),
            learning_rate=settings.get("learning_rate", 0.05),
            subsample=settings.get("subsample", 0.9),
            colsample_bytree=settings.get("colsample_bytree", 0.9),
            class_weight=(
                settings.get("class_weight", "balanced")
                if strategy == "weighted"
                else None
            ),
            random_state=random_state,
            n_jobs=-1,
        )

    raise ProjectError(f"Unsupported model '{model_name}'.")


def resample_for_strategy(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict[str, Any],
    strategy: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Apply the requested imbalance strategy to a training fold."""

    if strategy == "weighted":
        return x_train, y_train

    target = config["data"]["target_column"]
    frame = x_train.copy()
    frame[target] = y_train.to_numpy()
    resampled = resample_training_data(frame, config, strategy)
    return resampled.drop(columns=[target]), resampled[target]


def build_sampler(config: dict[str, Any], strategy: str) -> Any:
    """Create a sampler for cross-validation pipelines."""

    over_sampling = require_dependency("imblearn.over_sampling", "imbalanced-learn")
    settings = config["preprocess"]["resampling"]
    if strategy == "smote":
        return over_sampling.SMOTE(
            sampling_strategy=settings.get("sampling_strategy", 0.1),
            random_state=config["preprocess"]["random_state"],
            k_neighbors=settings.get("k_neighbors", 5),
        )
    if strategy == "adasyn":
        return over_sampling.ADASYN(
            sampling_strategy=settings.get("sampling_strategy", 0.1),
            random_state=config["preprocess"]["random_state"],
            n_neighbors=settings.get("k_neighbors", 5),
        )
    raise ProjectError(f"Unknown sampler strategy '{strategy}'.")


def cross_validate_strategy(
    model_name: str,
    strategy: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict[str, Any],
) -> list[float]:
    """Run average-precision cross-validation for a model strategy."""

    model_selection = require_dependency("sklearn.model_selection", "scikit-learn")
    cv_folds = int(config["training"].get("cv_folds", 3))
    min_class_count = int(y_train.value_counts().min())
    if cv_folds < 2 or min_class_count < cv_folds:
        LOGGER.warning(
            "Skipping CV for %s/%s; not enough minority rows for %s folds.",
            model_name,
            strategy,
            cv_folds,
        )
        return []

    estimator = build_supervised_model(model_name, config, y_train, strategy)
    if strategy in {"smote", "adasyn"}:
        pipeline = require_dependency("imblearn.pipeline", "imbalanced-learn")
        estimator = pipeline.Pipeline(
            [
                ("sampler", build_sampler(config, strategy)),
                ("model", estimator),
            ]
        )

    cv = model_selection.StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=config["preprocess"]["random_state"],
    )
    scores = model_selection.cross_val_score(
        estimator,
        x_train,
        y_train,
        cv=cv,
        scoring=config["training"].get("scoring", "average_precision"),
        n_jobs=1,
    )
    return [float(score) for score in scores]


def train_supervised_model(
    model_name: str,
    train: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Train a supervised model across weighted, SMOTE, and ADASYN variants."""

    metrics = require_dependency("sklearn.metrics", "scikit-learn")
    x_train, x_valid, y_train, y_valid = split_validation(train, config)
    strategies = ["weighted"] + config["preprocess"]["resampling"].get("methods", [])
    best_result: dict[str, Any] | None = None

    for strategy in strategies:
        LOGGER.info("Training %s with %s strategy", model_name, strategy)
        cv_scores = cross_validate_strategy(
            model_name,
            strategy,
            x_train,
            y_train,
            config,
        )
        x_fit, y_fit = resample_for_strategy(x_train, y_train, config, strategy)
        model = build_supervised_model(model_name, config, y_fit, strategy)
        model.fit(x_fit, y_fit)
        scores = score_model(model, x_valid)
        average_precision = metrics.average_precision_score(y_valid, scores)
        threshold = tune_threshold(
            y_valid,
            scores,
            strategy=config["threshold"].get("strategy", "max_f1"),
            min_recall=config["threshold"].get("min_recall"),
            default=config["threshold"].get("default", 0.5),
        )
        result = {
            "model": model,
            "strategy": strategy,
            "average_precision": float(average_precision),
            "cv_average_precision": float(np.mean(cv_scores)) if cv_scores else None,
            "cv_scores": cv_scores,
            "threshold": threshold,
        }
        if best_result is None or average_precision > best_result["average_precision"]:
            best_result = result

    assert best_result is not None
    final_strategy = best_result["strategy"]
    feature_columns = [col for col in train.columns if col != config["data"]["target_column"]]
    x_full = train[feature_columns]
    y_full = train[config["data"]["target_column"]]
    x_fit, y_fit = resample_for_strategy(x_full, y_full, config, final_strategy)
    final_model = build_supervised_model(model_name, config, y_fit, final_strategy)
    final_model.fit(x_fit, y_fit)
    best_result["model"] = final_model
    return best_result


def train_isolation_forest(train: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Train an Isolation Forest on legitimate transactions only."""

    ensemble = require_dependency("sklearn.ensemble", "scikit-learn")
    metrics = require_dependency("sklearn.metrics", "scikit-learn")
    target = config["data"]["target_column"]
    x_train, x_valid, y_train, y_valid = split_validation(train, config)
    normal_rows = x_train[y_train == 0]
    settings = config["training"]["models"]["isolation_forest"]
    model = ensemble.IsolationForest(
        n_estimators=settings.get("n_estimators", 300),
        contamination=settings.get("contamination", "auto"),
        n_jobs=settings.get("n_jobs", -1),
        random_state=config["preprocess"]["random_state"],
    )
    model.fit(normal_rows)
    scores = normalize_scores(-model.decision_function(x_valid))
    threshold = tune_threshold(
        y_valid,
        scores,
        strategy=config["threshold"].get("strategy", "max_f1"),
        min_recall=config["threshold"].get("min_recall"),
        default=config["threshold"].get("default", 0.5),
    )
    final_model = ensemble.IsolationForest(
        n_estimators=settings.get("n_estimators", 300),
        contamination=settings.get("contamination", "auto"),
        n_jobs=settings.get("n_jobs", -1),
        random_state=config["preprocess"]["random_state"],
    )
    final_model.fit(train.loc[train[target] == 0].drop(columns=[target]))
    return {
        "model": final_model,
        "strategy": "anomaly_detection",
        "average_precision": float(metrics.average_precision_score(y_valid, scores)),
        "threshold": threshold,
    }


def build_autoencoder(input_dim: int, config: dict[str, Any]) -> Any:
    """Build a compact Keras autoencoder."""

    tf = require_dependency("tensorflow")
    keras = tf.keras
    settings = config["training"]["models"]["autoencoder"]
    encoding_dim = settings.get("encoding_dim", 14)

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(input_dim,)),
            keras.layers.Dense(encoding_dim * 2, activation="relu"),
            keras.layers.Dense(encoding_dim, activation="relu"),
            keras.layers.Dense(encoding_dim * 2, activation="relu"),
            keras.layers.Dense(input_dim, activation="linear"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=settings.get("learning_rate", 0.001),
        ),
        loss="mse",
    )
    return model


def train_autoencoder(train: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Train a Keras autoencoder on legitimate transactions only."""

    metrics = require_dependency("sklearn.metrics", "scikit-learn")
    target = config["data"]["target_column"]
    x_train, x_valid, y_train, y_valid = split_validation(train, config)
    normal_rows = x_train[y_train == 0]
    settings = config["training"]["models"]["autoencoder"]
    model = build_autoencoder(x_train.shape[1], config)
    model.fit(
        normal_rows,
        normal_rows,
        epochs=settings.get("epochs", 25),
        batch_size=settings.get("batch_size", 256),
        validation_split=settings.get("validation_split", 0.1),
        verbose=1,
    )
    reconstructed = model.predict(x_valid, verbose=0)
    scores = normalize_scores(np.mean(np.square(x_valid.to_numpy() - reconstructed), axis=1))
    threshold = tune_threshold(
        y_valid,
        scores,
        strategy=config["threshold"].get("strategy", "max_f1"),
        min_recall=config["threshold"].get("min_recall"),
        default=config["threshold"].get("default", 0.5),
    )
    full_normal = train.loc[train[target] == 0].drop(columns=[target])
    final_model = build_autoencoder(full_normal.shape[1], config)
    final_model.fit(
        full_normal,
        full_normal,
        epochs=settings.get("epochs", 25),
        batch_size=settings.get("batch_size", 256),
        validation_split=settings.get("validation_split", 0.1),
        verbose=1,
    )
    return {
        "model": final_model,
        "strategy": "autoencoder_reconstruction",
        "average_precision": float(metrics.average_precision_score(y_valid, scores)),
        "threshold": threshold,
    }


def save_model(model_name: str, model: Any, config: dict[str, Any]) -> Path:
    """Save a trained model to the required artifact location."""

    output_path = project_path(config["paths"]["model_dir"]) / model_filename(model_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if model_name == "autoencoder":
        model.save(output_path)
    else:
        save_pickle(model, output_path)
    return output_path


def train_models(
    config: dict[str, Any],
    selected_models: list[str] | None = None,
) -> dict[str, Any]:
    """Train selected models and save artifacts."""

    ensure_directories(config)
    selected = selected_models or ALL_MODELS
    unknown = sorted(set(selected) - set(ALL_MODELS))
    if unknown:
        raise ProjectError(f"Unknown models requested: {', '.join(unknown)}")

    train = load_training_frame(config)
    feature_columns = [col for col in train.columns if col != config["data"]["target_column"]]
    save_json(feature_columns, config["paths"]["feature_columns"])
    thresholds: dict[str, Any] = {}
    summary: dict[str, Any] = {}

    for model_name in selected:
        if model_name in SUPERVISED_MODELS:
            result = train_supervised_model(model_name, train, config)
        elif model_name == "isolation_forest":
            result = train_isolation_forest(train, config)
        elif model_name == "autoencoder":
            result = train_autoencoder(train, config)
        else:
            raise ProjectError(f"Unsupported model '{model_name}'.")

        path = save_model(model_name, result["model"], config)
        thresholds[model_name] = result["threshold"]
        summary[model_name] = {
            "path": str(path),
            "strategy": result["strategy"],
            "validation_average_precision": result["average_precision"],
            "cv_average_precision": result.get("cv_average_precision"),
            "cv_scores": result.get("cv_scores", []),
            "threshold": result["threshold"],
        }
        LOGGER.info("Saved %s model to %s", model_name, path)

    save_json(thresholds, config["paths"]["threshold_report"])
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS,
        help="Optional subset of models to train.",
    )
    return parser


def main() -> int:
    """Run model training from the command line."""

    setup_logging()
    args = build_parser().parse_args()
    try:
        config = load_config(args.config)
        summary = train_models(config, args.models)
    except MissingDatasetError as exc:
        LOGGER.error("%s", exc)
        return 2
    except ProjectError as exc:
        LOGGER.error("Training failed: %s", exc)
        return 1

    LOGGER.info("Training complete: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
