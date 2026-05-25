"""FastAPI inference service for credit card fraud detection."""

from __future__ import annotations

from typing import Any

from fastapi import Body, FastAPI, HTTPException

from src.predict import predict_frame, required_input_columns
from src.train import ALL_MODELS
from src.utils import ProjectError, load_config


app = FastAPI(
    title="Credit Card Fraud Detection API",
    version="1.0.0",
    description="Real-time fraud prediction API for Kaggle-style transactions.",
)


def get_config() -> dict[str, Any]:
    """Load config for each request so local config edits are picked up."""

    return load_config("config.yaml")


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health."""

    return {"status": "ok"}


@app.get("/metadata")
def metadata() -> dict[str, Any]:
    """Return model and payload metadata."""

    config = get_config()
    return {
        "project": config["project"],
        "default_model": config["prediction"]["default_model"],
        "available_models": ALL_MODELS,
        "required_columns": required_input_columns(config),
    }


@app.post("/predict")
async def predict(
    payload: dict[str, Any] = Body(...),
    model: str | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Predict fraud risk for one transaction."""

    config = get_config()
    try:
        import pandas as pd

        result = predict_frame(
            pd.DataFrame([payload]),
            config,
            model_name=model,
            threshold=threshold,
        )
    except ProjectError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.iloc[0].to_dict()


@app.post("/predict-batch")
async def predict_batch(
    payload: list[dict[str, Any]] = Body(...),
    model: str | None = None,
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Predict fraud risk for multiple transactions."""

    config = get_config()
    try:
        import pandas as pd

        result = predict_frame(
            pd.DataFrame(payload),
            config,
            model_name=model,
            threshold=threshold,
        )
    except ProjectError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.to_dict(orient="records")
