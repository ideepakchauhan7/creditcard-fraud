"""Threshold tuning for fraud probability scores."""

from __future__ import annotations

import argparse
import logging
from typing import Any

import numpy as np
import pandas as pd

from src.utils import (
    ProjectError,
    load_config,
    project_path,
    require_dependency,
    save_json,
    setup_logging,
)


LOGGER = logging.getLogger(__name__)


def tune_threshold(
    y_true: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    strategy: str = "max_f1",
    min_recall: float | None = None,
    default: float = 0.5,
) -> dict[str, float]:
    """Choose a classification threshold from a precision-recall curve."""

    metrics = require_dependency("sklearn.metrics", "scikit-learn")
    y_array = np.asarray(y_true)
    score_array = np.asarray(scores)

    if len(np.unique(y_array)) < 2:
        return {
            "threshold": float(default),
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    precision, recall, thresholds = metrics.precision_recall_curve(
        y_array,
        score_array,
    )
    if len(thresholds) == 0:
        return {
            "threshold": float(default),
            "precision": float(precision[0]),
            "recall": float(recall[0]),
            "f1": 0.0,
        }

    precision = precision[:-1]
    recall = recall[:-1]
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )

    candidates = np.arange(len(thresholds))
    if min_recall is not None:
        candidates = candidates[recall >= min_recall]

    if len(candidates) == 0:
        candidates = np.arange(len(thresholds))

    if strategy == "max_precision":
        best_idx = candidates[np.argmax(precision[candidates])]
    elif strategy == "max_recall":
        best_idx = candidates[np.argmax(recall[candidates])]
    elif strategy == "max_f1":
        best_idx = candidates[np.argmax(f1[candidates])]
    else:
        raise ProjectError(
            f"Unsupported threshold strategy '{strategy}'. "
            "Use max_f1, max_precision, or max_recall."
        )

    return {
        "threshold": float(thresholds[best_idx]),
        "precision": float(precision[best_idx]),
        "recall": float(recall[best_idx]),
        "f1": float(f1[best_idx]),
    }


def tune_from_scores(
    scores_path: str,
    config: dict[str, Any],
    score_column: str = "score",
    target_column: str | None = None,
) -> dict[str, float]:
    """Tune a threshold from a CSV containing target labels and scores."""

    path = project_path(scores_path)
    if not path.exists():
        raise ProjectError(f"Scores file not found: {path}")

    target = target_column or config["data"]["target_column"]
    df = pd.read_csv(path)
    if target not in df.columns or score_column not in df.columns:
        raise ProjectError(
            f"Scores file must contain '{target}' and '{score_column}' columns."
        )

    settings = config["threshold"]
    result = tune_threshold(
        df[target],
        df[score_column],
        strategy=settings.get("strategy", "max_f1"),
        min_recall=settings.get("min_recall"),
        default=settings.get("default", 0.5),
    )
    save_json({"custom_scores": result}, config["paths"]["threshold_report"])
    return result


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--scores",
        required=True,
        help="CSV file containing labels and model scores.",
    )
    parser.add_argument("--score-column", default="score")
    parser.add_argument("--target-column")
    return parser


def main() -> int:
    """Run threshold tuning from the command line."""

    setup_logging()
    args = build_parser().parse_args()
    try:
        config = load_config(args.config)
        result = tune_from_scores(
            args.scores,
            config,
            score_column=args.score_column,
            target_column=args.target_column,
        )
    except ProjectError as exc:
        LOGGER.error("Threshold tuning failed: %s", exc)
        return 1

    LOGGER.info("Best threshold: %s", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
