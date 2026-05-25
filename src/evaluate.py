"""Evaluate trained fraud detection models on the held-out test set."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.train import ALL_MODELS, normalize_scores
from src.utils import (
    ProjectError,
    load_config,
    load_json,
    load_pickle,
    model_filename,
    project_path,
    require_dependency,
    save_json,
    setup_logging,
)


LOGGER = logging.getLogger(__name__)


def load_test_data(config: dict[str, Any]) -> pd.DataFrame:
    """Load the processed test split."""

    path = project_path(config["paths"]["test_data"])
    if not path.exists():
        raise ProjectError(
            "Processed test data not found. Run `python -m src.preprocess` first."
        )
    return pd.read_csv(path)


def load_model_artifact(model_name: str, config: dict[str, Any]) -> Any:
    """Load a trained model artifact."""

    path = project_path(config["paths"]["model_dir"]) / model_filename(model_name)
    if not path.exists():
        raise ProjectError(f"Model artifact not found for {model_name}: {path}")
    if model_name == "autoencoder":
        tf = require_dependency("tensorflow")
        return tf.keras.models.load_model(path, compile=False)
    return load_pickle(path)


def model_scores(model_name: str, model: Any, x_values: pd.DataFrame) -> np.ndarray:
    """Generate fraud scores for supervised and anomaly models."""

    if model_name == "autoencoder":
        reconstructed = model.predict(x_values, verbose=0)
        errors = np.mean(np.square(x_values.to_numpy() - reconstructed), axis=1)
        return normalize_scores(errors)
    if model_name == "isolation_forest":
        return normalize_scores(-model.decision_function(x_values))
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x_values)[:, 1])
    if hasattr(model, "decision_function"):
        return normalize_scores(np.asarray(model.decision_function(x_values)))
    return np.asarray(model.predict(x_values), dtype=float)


def calculate_metrics(
    y_true: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    threshold: float,
) -> dict[str, float]:
    """Calculate fraud-specific classification metrics."""

    metrics = require_dependency("sklearn.metrics", "scikit-learn")
    y_array = np.asarray(y_true)
    score_array = np.asarray(scores)
    predictions = (score_array >= threshold).astype(int)

    output = {
        "precision": float(
            metrics.precision_score(y_array, predictions, zero_division=0)
        ),
        "recall": float(metrics.recall_score(y_array, predictions, zero_division=0)),
        "f1": float(metrics.f1_score(y_array, predictions, zero_division=0)),
        "mcc": float(metrics.matthews_corrcoef(y_array, predictions)),
        "threshold": float(threshold),
    }

    if len(np.unique(y_array)) > 1:
        output["roc_auc"] = float(metrics.roc_auc_score(y_array, score_array))
        output["pr_auc"] = float(metrics.average_precision_score(y_array, score_array))
    else:
        output["roc_auc"] = 0.0
        output["pr_auc"] = 0.0
    return output


def save_confusion_matrix(
    y_true: np.ndarray | pd.Series,
    predictions: np.ndarray,
    model_name: str,
    config: dict[str, Any],
) -> None:
    """Save a confusion matrix plot."""

    metrics = require_dependency("sklearn.metrics", "scikit-learn")
    plt = require_dependency("matplotlib.pyplot", "matplotlib")
    sns = require_dependency("seaborn")
    matrix = metrics.confusion_matrix(y_true, predictions)
    output = project_path(config["paths"]["figures_dir"]) / (
        f"{model_name}_confusion_matrix.png"
    )
    plt.figure(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def save_curve_plots(
    y_true: np.ndarray | pd.Series,
    scores: np.ndarray,
    model_name: str,
    config: dict[str, Any],
) -> None:
    """Save ROC and precision-recall curves."""

    metrics = require_dependency("sklearn.metrics", "scikit-learn")
    plt = require_dependency("matplotlib.pyplot", "matplotlib")
    figures_dir = project_path(config["paths"]["figures_dir"])

    if len(np.unique(y_true)) < 2:
        LOGGER.warning("Skipping curve plots for %s; only one class present.", model_name)
        return

    fpr, tpr, _ = metrics.roc_curve(y_true, scores)
    precision, recall, _ = metrics.precision_recall_curve(y_true, scores)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=model_name)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{model_name} ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / f"{model_name}_roc_curve.png", dpi=160)
    plt.close()

    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=model_name)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{model_name} Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / f"{model_name}_pr_curve.png", dpi=160)
    plt.close()


def evaluate_models(
    config: dict[str, Any],
    selected_models: list[str] | None = None,
) -> pd.DataFrame:
    """Evaluate trained models and save a comparison table."""

    test = load_test_data(config)
    target = config["data"]["target_column"]
    x_test = test.drop(columns=[target])
    y_test = test[target]
    thresholds = load_json(config["paths"]["threshold_report"], default={}) or {}
    selected = selected_models or ALL_MODELS
    rows: list[dict[str, Any]] = []

    for model_name in selected:
        try:
            model = load_model_artifact(model_name, config)
        except ProjectError as exc:
            LOGGER.warning("Skipping %s: %s", model_name, exc)
            continue

        scores = model_scores(model_name, model, x_test)
        threshold = thresholds.get(model_name, {}).get(
            "threshold",
            config["prediction"].get("threshold", 0.5),
        )
        row = calculate_metrics(y_test, scores, threshold)
        row["model"] = model_name
        predictions = (scores >= threshold).astype(int)
        save_confusion_matrix(y_test, predictions, model_name, config)
        save_curve_plots(y_test, scores, model_name, config)
        rows.append(row)

    if not rows:
        raise ProjectError("No trained model artifacts were found to evaluate.")

    comparison = pd.DataFrame(rows)
    comparison = comparison[
        [
            "model",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
            "mcc",
            "threshold",
        ]
    ].sort_values("pr_auc", ascending=False)
    output = project_path(config["paths"]["metrics"])
    output.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output, index=False)
    save_json(comparison.to_dict(orient="records"), Path("reports") / "metrics.json")
    LOGGER.info("Saved model comparison to %s", output)
    return comparison


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS,
        help="Optional subset of models to evaluate.",
    )
    return parser


def main() -> int:
    """Run evaluation from the command line."""

    setup_logging()
    args = build_parser().parse_args()
    try:
        config = load_config(args.config)
        comparison = evaluate_models(config, args.models)
    except ProjectError as exc:
        LOGGER.error("Evaluation failed: %s", exc)
        return 1

    LOGGER.info("Evaluation complete:\n%s", comparison)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
