"""Model explainability with SHAP and feature importance plots."""

from __future__ import annotations

import argparse
import logging
from typing import Any

import numpy as np
import pandas as pd

from src.evaluate import load_model_artifact, load_test_data
from src.train import ALL_MODELS
from src.utils import (
    ProjectError,
    load_config,
    project_path,
    require_dependency,
    setup_logging,
)


LOGGER = logging.getLogger(__name__)


def sample_features(
    config: dict[str, Any],
    sample_size: int,
) -> pd.DataFrame:
    """Load a sample from the processed test set for explanation."""

    target = config["data"]["target_column"]
    test = load_test_data(config)
    x_values = test.drop(columns=[target])
    if len(x_values) <= sample_size:
        return x_values
    return x_values.sample(
        n=sample_size,
        random_state=config["preprocess"]["random_state"],
    )


def save_feature_importance(
    model_name: str,
    model: Any,
    feature_names: list[str],
    config: dict[str, Any],
) -> bool:
    """Save model-native feature importance when available."""

    plt = require_dependency("matplotlib.pyplot", "matplotlib")
    importance = None
    if hasattr(model, "feature_importances_"):
        importance = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        importance = np.abs(np.asarray(model.coef_)).ravel()

    if importance is None:
        LOGGER.info("No native feature importance available for %s", model_name)
        return False

    order = np.argsort(importance)[-20:]
    output = project_path(config["paths"]["figures_dir"]) / (
        f"{model_name}_feature_importance.png"
    )
    plt.figure(figsize=(8, 7))
    plt.barh(np.asarray(feature_names)[order], importance[order])
    plt.title(f"{model_name} Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()
    LOGGER.info("Saved %s", output)
    return True


def save_shap_summary(
    model_name: str,
    model: Any,
    x_sample: pd.DataFrame,
    config: dict[str, Any],
) -> bool:
    """Save a SHAP summary plot for supported models."""

    shap = require_dependency("shap")
    plt = require_dependency("matplotlib.pyplot", "matplotlib")
    output = project_path(config["paths"]["figures_dir"]) / f"{model_name}_shap.png"

    if model_name in {"random_forest", "xgboost", "lightgbm"}:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(x_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]
    elif model_name == "logistic_regression":
        explainer = shap.LinearExplainer(model, x_sample)
        shap_values = explainer.shap_values(x_sample)
    else:
        LOGGER.info("Skipping SHAP for %s; not a primary SHAP target.", model_name)
        return False

    shap.summary_plot(shap_values, x_sample, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(output, dpi=160, bbox_inches="tight")
    plt.close()
    LOGGER.info("Saved %s", output)
    return True


def explain_models(
    config: dict[str, Any],
    selected_models: list[str] | None = None,
    sample_size: int = 1000,
) -> dict[str, list[str]]:
    """Generate feature importance and SHAP plots for selected models."""

    selected = selected_models or [
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
    ]
    x_sample = sample_features(config, sample_size)
    outputs: dict[str, list[str]] = {}

    for model_name in selected:
        try:
            model = load_model_artifact(model_name, config)
        except ProjectError as exc:
            LOGGER.warning("Skipping %s: %s", model_name, exc)
            continue

        created = []
        if save_feature_importance(model_name, model, list(x_sample.columns), config):
            created.append("feature_importance")
        if save_shap_summary(model_name, model, x_sample, config):
            created.append("shap")
        outputs[model_name] = created

    if not outputs:
        raise ProjectError("No explanation artifacts were generated.")
    return outputs


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS)
    parser.add_argument("--sample-size", type=int, default=1000)
    return parser


def main() -> int:
    """Run explainability from the command line."""

    setup_logging()
    args = build_parser().parse_args()
    try:
        config = load_config(args.config)
        outputs = explain_models(config, args.models, args.sample_size)
    except ProjectError as exc:
        LOGGER.error("Explainability failed: %s", exc)
        return 1

    LOGGER.info("Explainability complete: %s", outputs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
