"""Data drift monitoring with Evidently AI."""

from __future__ import annotations

import argparse
import logging
from typing import Any

import pandas as pd

from src.utils import (
    ProjectError,
    load_config,
    project_path,
    require_dependency,
    setup_logging,
)


LOGGER = logging.getLogger(__name__)


def load_reference_data(config: dict[str, Any]) -> pd.DataFrame:
    """Load processed training data as the drift reference set."""

    path = project_path(config["paths"]["train_data"])
    if not path.exists():
        raise ProjectError(
            "Reference data not found. Run `python -m src.preprocess` first."
        )
    return pd.read_csv(path)


def load_current_data(path: str) -> pd.DataFrame:
    """Load current production or batch data for drift comparison."""

    current_path = project_path(path)
    if not current_path.exists():
        raise ProjectError(f"Current drift dataset not found: {current_path}")
    return pd.read_csv(current_path)


def run_drift_report(
    config: dict[str, Any],
    current_data_path: str,
    output_path: str | None = None,
) -> str:
    """Generate an Evidently HTML data drift report."""

    try:
        evidently_report = require_dependency("evidently.report", "evidently")
        evidently_presets = require_dependency(
            "evidently.metric_preset",
            "evidently",
        )
    except ProjectError:
        evidently_report = require_dependency("evidently.legacy.report", "evidently")
        evidently_presets = require_dependency(
            "evidently.legacy.metric_preset",
            "evidently",
        )
    reference = load_reference_data(config)
    current = load_current_data(current_data_path)
    target = config["data"]["target_column"]
    if target in current.columns and target in reference.columns:
        current = current[reference.columns]
    elif target in reference.columns:
        reference = reference.drop(columns=[target])

    report = evidently_report.Report(metrics=[evidently_presets.DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    output = project_path(output_path or config["paths"]["drift_report"])
    output.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(output))
    LOGGER.info("Saved drift report to %s", output)
    return str(output)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--current-data",
        required=True,
        help="CSV file containing current production/batch observations.",
    )
    parser.add_argument("--output", help="Optional HTML report path.")
    return parser


def main() -> int:
    """Run drift monitoring from the command line."""

    setup_logging()
    args = build_parser().parse_args()
    try:
        config = load_config(args.config)
        output = run_drift_report(config, args.current_data, args.output)
    except ProjectError as exc:
        LOGGER.error("Drift monitoring failed: %s", exc)
        return 1

    LOGGER.info("Drift report complete: %s", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
