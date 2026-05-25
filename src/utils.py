"""Shared utilities for the fraud detection project.

The helpers in this module keep path handling, logging, configuration loading,
and optional dependency failures consistent across command-line scripts, the API,
and the Streamlit dashboard.
"""

from __future__ import annotations

import json
import logging
import pickle
from importlib import import_module
from pathlib import Path
from typing import Any, Iterable

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class ProjectError(RuntimeError):
    """Base exception for expected project-level failures."""


class MissingDatasetError(ProjectError):
    """Raised when the Kaggle dataset is not available locally."""


class OptionalDependencyError(ProjectError):
    """Raised when a required optional dependency is not installed."""


def project_path(path: str | Path) -> Path:
    """Return an absolute path rooted at the project directory."""

    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML project configuration.

    Parameters
    ----------
    config_path:
        Optional path to a YAML configuration file. Relative paths are resolved
        against the project root.
    """

    path = project_path(config_path or DEFAULT_CONFIG_PATH)
    if not path.exists():
        raise ProjectError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    return config


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure project logging and return the root project logger."""

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger("fraud_detection")


def ensure_directories(config: dict[str, Any]) -> None:
    """Create output directories used by the project."""

    paths = config.get("paths", {})
    directory_keys = [
        "processed_dir",
        "model_dir",
        "reports_dir",
        "figures_dir",
    ]
    for key in directory_keys:
        if key in paths:
            project_path(paths[key]).mkdir(parents=True, exist_ok=True)


def require_dataset(config: dict[str, Any]) -> Path:
    """Return the raw dataset path or raise a helpful missing-file error."""

    raw_path = project_path(config["paths"]["raw_data"])
    if not raw_path.exists():
        raise MissingDatasetError(
            "Kaggle dataset not found. Download 'creditcard.csv' from the "
            "Kaggle Credit Card Fraud Detection dataset and place it at "
            f"{raw_path}."
        )
    return raw_path


def require_columns(columns: Iterable[str], available: Iterable[str]) -> None:
    """Validate that all required columns are present."""

    missing = sorted(set(columns) - set(available))
    if missing:
        raise ProjectError(f"Missing required columns: {', '.join(missing)}")


def require_dependency(module_name: str, install_name: str | None = None) -> Any:
    """Import a dependency or raise an actionable installation message."""

    try:
        module = import_module(module_name)
    except ImportError as exc:
        package = install_name or module_name
        raise OptionalDependencyError(
            f"Missing optional dependency '{package}'. Install project "
            "dependencies with: pip install -r requirements.txt"
        ) from exc
    return module


def save_pickle(obj: Any, path: str | Path) -> Path:
    """Persist a Python object using pickle."""

    output_path = project_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(obj, handle)
    return output_path


def load_pickle(path: str | Path) -> Any:
    """Load a pickle artifact from disk."""

    input_path = project_path(path)
    if not input_path.exists():
        raise ProjectError(f"Artifact not found: {input_path}")
    with input_path.open("rb") as handle:
        return pickle.load(handle)


def save_json(payload: Any, path: str | Path) -> Path:
    """Save a JSON artifact with stable indentation."""

    output_path = project_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return output_path


def load_json(path: str | Path, default: Any | None = None) -> Any:
    """Load JSON, returning ``default`` when the file does not exist."""

    input_path = project_path(path)
    if not input_path.exists():
        return default
    with input_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def model_filename(model_name: str) -> str:
    """Map logical model names to the required artifact filenames."""

    mapping = {
        "logistic_regression": "logistic_regression.pkl",
        "random_forest": "random_forest.pkl",
        "xgboost": "xgboost_model.pkl",
        "lightgbm": "lightgbm_model.pkl",
        "isolation_forest": "isolation_forest.pkl",
        "autoencoder": "autoencoder.h5",
    }
    return mapping.get(model_name, f"{model_name}.pkl")


def get_feature_columns(config: dict[str, Any]) -> list[str]:
    """Return the canonical model input feature order."""

    columns = list(config["data"]["numeric_features"])
    if config.get("preprocess", {}).get("add_engineered_features", True):
        columns.extend(["Hour", "Amount_Log"])
    return columns


def has_nvidia_gpu() -> bool:
    """Best-effort check for an NVIDIA GPU visible to Python."""

    nvidia_smi = Path("/usr/bin/nvidia-smi")
    return nvidia_smi.exists()
