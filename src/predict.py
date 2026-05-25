"""Inference utilities for trained fraud detection models."""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import pandas as pd

from src.evaluate import load_model_artifact, model_scores
from src.preprocess import add_engineered_features
from src.utils import (
    ProjectError,
    get_feature_columns,
    load_config,
    load_json,
    load_pickle,
    project_path,
    require_columns,
    save_json,
    setup_logging,
)


LOGGER = logging.getLogger(__name__)


def required_input_columns(config: dict[str, Any]) -> list[str]:
    """Return raw transaction columns required for prediction."""

    return list(config["data"]["numeric_features"])


def prepare_transactions(
    transactions: pd.DataFrame,
    config: dict[str, Any],
    processed: bool = False,
) -> pd.DataFrame:
    """Validate and transform transactions into model-ready features."""

    target = config["data"]["target_column"]
    frame = transactions.copy()
    if target in frame.columns:
        frame = frame.drop(columns=[target])

    if processed:
        feature_columns = load_json(
            config["paths"]["feature_columns"],
            default=get_feature_columns(config),
        )
        require_columns(feature_columns, frame.columns)
        return frame[feature_columns]

    require_columns(required_input_columns(config), frame.columns)
    frame = add_engineered_features(frame)
    feature_columns = load_json(
        config["paths"]["feature_columns"],
        default=get_feature_columns(config),
    )
    scaler = load_pickle(config["paths"]["scaler"])
    transformed = scaler.transform(frame[feature_columns])
    return pd.DataFrame(transformed, columns=feature_columns)


def risk_band(score: float, config: dict[str, Any]) -> str:
    """Convert a probability-like score to a readable risk band."""

    bands = config["prediction"]["risk_bands"]
    if score >= bands["high"]:
        return "high"
    if score >= bands["medium"]:
        return "medium"
    if score >= bands["low"]:
        return "low"
    return "minimal"


def predict_frame(
    transactions: pd.DataFrame,
    config: dict[str, Any],
    model_name: str | None = None,
    threshold: float | None = None,
    processed: bool = False,
) -> pd.DataFrame:
    """Predict fraud risk for a batch of transactions."""

    chosen_model = model_name or config["prediction"]["default_model"]
    model = load_model_artifact(chosen_model, config)
    x_values = prepare_transactions(transactions, config, processed=processed)
    scores = model_scores(chosen_model, model, x_values)
    thresholds = load_json(config["paths"]["threshold_report"], default={}) or {}
    chosen_threshold = threshold
    if chosen_threshold is None:
        chosen_threshold = thresholds.get(chosen_model, {}).get(
            "threshold",
            config["prediction"].get("threshold", 0.5),
        )

    results = transactions.copy()
    results["fraud_probability"] = scores
    results["risk_score"] = (scores * 100).round(2)
    results["threshold"] = float(chosen_threshold)
    results["prediction"] = (scores >= chosen_threshold).astype(int)
    results["risk_band"] = [risk_band(float(score), config) for score in scores]
    results["model"] = chosen_model
    return results


def predict_one(
    transaction: dict[str, Any],
    config: dict[str, Any],
    model_name: str | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Predict fraud risk for one raw transaction dictionary."""

    frame = pd.DataFrame([transaction])
    result = predict_frame(frame, config, model_name=model_name, threshold=threshold)
    return result.iloc[0].to_dict()


def load_input(path: str | None, json_payload: str | None) -> pd.DataFrame:
    """Load prediction input from CSV or inline JSON."""

    if path:
        input_path = project_path(path)
        if not input_path.exists():
            raise ProjectError(f"Input file not found: {input_path}")
        return pd.read_csv(input_path)
    if json_payload:
        payload = json.loads(json_payload)
        if isinstance(payload, dict):
            payload = [payload]
        return pd.DataFrame(payload)
    raise ProjectError("Provide --input-csv or --json.")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", help="Model name to use for prediction.")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--input-csv", help="CSV file with transactions.")
    parser.add_argument("--json", help="Inline JSON object or array of transactions.")
    parser.add_argument("--processed", action="store_true", help="Input is already scaled.")
    parser.add_argument("--output", help="Optional CSV path for predictions.")
    return parser


def main() -> int:
    """Run prediction from the command line."""

    setup_logging()
    args = build_parser().parse_args()
    try:
        config = load_config(args.config)
        data = load_input(args.input_csv, args.json)
        predictions = predict_frame(
            data,
            config,
            model_name=args.model,
            threshold=args.threshold,
            processed=args.processed,
        )
        if args.output:
            output_path = project_path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            predictions.to_csv(output_path, index=False)
            LOGGER.info("Saved predictions to %s", output_path)
        else:
            LOGGER.info("Predictions:\n%s", predictions.to_string(index=False))
            save_json(
                predictions.to_dict(orient="records"),
                "reports/latest_predictions.json",
            )
    except (json.JSONDecodeError, ProjectError) as exc:
        LOGGER.error("Prediction failed: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
