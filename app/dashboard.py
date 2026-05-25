"""Streamlit dashboard for real-time fraud prediction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import predict_frame, required_input_columns
from src.train import ALL_MODELS
from src.utils import ProjectError, load_config, project_path


st.set_page_config(
    page_title="Credit Card Fraud Detection",
    layout="wide",
)


@st.cache_data
def cached_config() -> dict:
    """Load Streamlit-cached project configuration."""

    return load_config("config.yaml")


def default_transaction(config: dict) -> dict[str, float]:
    """Create a zero-centered transaction payload for manual input."""

    return {column: 0.0 for column in required_input_columns(config)}


def prediction_panel(config: dict) -> None:
    """Render manual real-time prediction controls."""

    st.subheader("Real-Time Fraud Prediction")
    model = st.selectbox(
        "Model",
        ALL_MODELS,
        index=ALL_MODELS.index(config["prediction"]["default_model"]),
    )
    threshold = st.slider("Decision threshold", 0.0, 1.0, 0.5, 0.01)

    with st.form("transaction_form"):
        base = default_transaction(config)
        col_time, col_amount = st.columns(2)
        base["Time"] = col_time.number_input("Time", value=0.0)
        base["Amount"] = col_amount.number_input("Amount", value=0.0)

        with st.expander("PCA features V1-V28", expanded=False):
            columns = st.columns(4)
            for index in range(1, 29):
                key = f"V{index}"
                base[key] = columns[(index - 1) % 4].number_input(key, value=0.0)

        submitted = st.form_submit_button("Predict")

    if submitted:
        try:
            result = predict_frame(
                pd.DataFrame([base]),
                config,
                model_name=model,
                threshold=threshold,
            )
        except ProjectError as exc:
            st.error(str(exc))
            return

        row = result.iloc[0]
        score = float(row["risk_score"])
        st.metric("Risk score", f"{score:.2f}/100", row["risk_band"])
        st.progress(min(max(score / 100, 0.0), 1.0))
        st.dataframe(result, use_container_width=True)


def batch_panel(config: dict) -> None:
    """Render CSV upload batch scoring."""

    st.subheader("Batch Scoring")
    uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])
    model = st.selectbox("Batch model", ALL_MODELS, key="batch_model")
    threshold = st.slider("Batch threshold", 0.0, 1.0, 0.5, 0.01)

    if uploaded is None:
        return

    data = pd.read_csv(uploaded)
    st.write(f"Rows: {len(data):,}")
    try:
        predictions = predict_frame(
            data,
            config,
            model_name=model,
            threshold=threshold,
        )
    except ProjectError as exc:
        st.error(str(exc))
        return

    st.dataframe(predictions, use_container_width=True)
    st.download_button(
        "Download predictions",
        data=predictions.to_csv(index=False),
        file_name="fraud_predictions.csv",
        mime="text/csv",
    )


def reports_panel(config: dict) -> None:
    """Render saved model reports when available."""

    st.subheader("Reports")
    metrics_path = project_path(config["paths"]["metrics"])
    if metrics_path.exists():
        st.dataframe(pd.read_csv(metrics_path), use_container_width=True)
    else:
        st.info("Run evaluation to generate reports/model_comparison.csv.")

    figures_dir = project_path(config["paths"]["figures_dir"])
    figures = sorted(Path(figures_dir).glob("*.png"))
    if figures:
        selected = st.selectbox("Figure", [figure.name for figure in figures])
        st.image(str(figures_dir / selected), use_container_width=True)


def main() -> None:
    """Run the Streamlit dashboard."""

    config = cached_config()
    st.title("Credit Card Fraud Detection")
    tabs = st.tabs(["Predict", "Batch", "Reports"])
    with tabs[0]:
        prediction_panel(config)
    with tabs[1]:
        batch_panel(config)
    with tabs[2]:
        reports_panel(config)


if __name__ == "__main__":
    main()
