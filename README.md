# Credit Card Fraud Detection using Machine Learning

Intern ID: `CITS1758`

This project is an end-to-end credit card fraud detection system built with Python, scikit-learn, XGBoost, LightGBM, Keras, SHAP, imbalanced-learn, FastAPI, Streamlit, Docker, and Evidently AI.

## Project Overview

Credit card fraud detection is a high-stakes binary classification problem where fraudulent transactions are rare, expensive, and constantly changing. The goal is to identify fraud with strong recall while controlling false positives so legitimate customers are not unnecessarily blocked.

Fraud detection is challenging because:

- Fraud cases are extremely rare, creating severe class imbalance.
- Fraud behavior evolves as attackers react to detection rules.
- ROC-AUC can look strong even when the model misses fraud, so PR-AUC, recall, precision, F1, and MCC are critical.
- Business thresholds matter because the best probability cutoff is rarely the default `0.5`.

`[Raw Data] -> [EDA] -> [Preprocessing & SMOTE] -> [Model Training] -> [Threshold Tuning] -> [Evaluation] -> [Explainability] -> [Prediction]`

## Dataset

- Source: Kaggle Credit Card Fraud Detection
- File expected at: `data/raw/creditcard.csv`
- Size: 284,807 transactions | 492 fraud cases (0.172%)
- Features: `V1`-`V28` are PCA-transformed, plus `Time`, `Amount`, and `Class`
- Target: `Class` where `0` means legitimate and `1` means fraud

The dataset is not committed to this repository. Download it from Kaggle and place `creditcard.csv` in `data/raw/`.

## Class Imbalance Strategy

The training pipeline compares three imbalance approaches:

- Class weights: keeps the original data distribution and increases the cost of fraud mistakes during model training.
- SMOTE: creates synthetic minority fraud examples from nearest neighbors.
- ADASYN: creates synthetic examples adaptively, focusing more on difficult minority regions.

SMOTE and ADASYN are applied only to training folds or training splits. Test data is never resampled.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

GPU acceleration is optional. XGBoost uses CUDA only when `nvidia-smi` succeeds, and TensorFlow/Keras uses GPU automatically when the runtime exposes one.

## Usage

1. Download the Kaggle dataset and place it at `data/raw/creditcard.csv`.
2. Validate the data:

   ```bash
   python -m src.ingest
   ```

3. Preprocess, scale, split, and resample training data:

   ```bash
   python -m src.preprocess
   ```

4. Generate EDA and feature-analysis figures:

   ```bash
   python -m src.features
   ```

5. Train all models:

   ```bash
   python -m src.train
   ```

6. Evaluate trained models:

   ```bash
   python -m src.evaluate
   ```

7. Tune a threshold from a custom score file:

   ```bash
   python -m src.threshold --scores reports/some_scores.csv --score-column score
   ```

8. Generate SHAP and feature importance plots:

   ```bash
   python -m src.explain
   ```

9. Predict new transactions:

   ```bash
   python -m src.predict --input-csv new_transactions.csv --model xgboost --output reports/latest_predictions.csv
   ```

## Models

The project trains and compares:

- Logistic Regression baseline
- Random Forest Classifier
- XGBoost Classifier
- LightGBM Classifier
- Isolation Forest anomaly detector
- Keras Autoencoder reconstruction anomaly detector

Saved artifacts are written to `models/` using the required filenames where applicable.

## Evaluation

The evaluation script writes:

- `reports/model_comparison.csv`
- confusion matrices in `reports/figures/`
- ROC curves in `reports/figures/`
- precision-recall curves in `reports/figures/`
- JSON metrics in `reports/metrics.json`

Latest held-out model comparison:

| Model               | Precision | Recall | F1   | ROC-AUC | PR-AUC |
|---------------------|-----------|--------|------|---------|--------|
| Logistic Regression | 0.716     | 0.847  | 0.776 | 0.967   | 0.748  |
| Random Forest       | 0.920     | 0.827  | 0.871 | 0.981   | 0.884  |
| XGBoost             | 0.907     | 0.796  | 0.848 | 0.979   | 0.855  |
| LightGBM            | 0.871     | 0.827  | 0.848 | 0.980   | 0.873  |
| Isolation Forest    | 0.044     | 0.816  | 0.083 | 0.954   | 0.119  |
| Autoencoder         | 0.359     | 0.816  | 0.498 | 0.920   | 0.627  |

These values were generated from the local Kaggle dataset run on May 26, 2026. The complete table, including MCC and tuned thresholds, is saved in `reports/model_comparison.csv`.

## Key Findings

- Random Forest is the recommended model from this run because it achieved the best PR-AUC (`0.884`), best F1 (`0.871`), and strongest MCC (`0.872`) on the held-out test set.
- LightGBM is the closest alternative, with similar recall (`0.827`) and PR-AUC (`0.873`) at a lower model size.
- Isolation Forest and Autoencoder are useful anomaly-detection baselines, but their precision is much lower than the supervised models on this labeled dataset.
- Tuned thresholds materially improve fraud-oriented decisions; the best Random Forest threshold was `0.658`, not the default `0.5`.

## API

Start the REST API:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /health`
- `GET /metadata`
- `POST /predict`
- `POST /predict-batch`

Prediction payloads require `Time`, `Amount`, and `V1`-`V28`. Responses include fraud probability, risk score, prediction, threshold, risk band, and model name.

## Streamlit Dashboard

Run the dashboard:

```bash
streamlit run app/dashboard.py
```

The dashboard supports manual real-time prediction, batch CSV scoring, risk score display, threshold control, and report previews.

## Docker

Build and run both API and dashboard:

```bash
docker compose up --build
```

Services:

- API: `http://localhost:8000`
- Dashboard: `http://localhost:8501`

The compose setup mounts `data/`, `models/`, and `reports/` so trained artifacts and reports persist outside the containers.

## Drift Monitoring

Generate an Evidently data drift report:

```bash
python -m src.drift --current-data data/processed/test.csv
```

The report is saved to `reports/drift_report.html` by default.

## Notebooks

- `notebooks/eda.ipynb`: exploratory data analysis
- `notebooks/modeling.ipynb`: training and comparison workflow
- `notebooks/explainability.ipynb`: SHAP and feature importance workflow

Scripts are the source of truth for repeatable execution; notebooks mirror the same workflow for review and experimentation.

## Troubleshooting

- Missing dataset: download `creditcard.csv` and place it in `data/raw/`.
- Missing dependencies: run `pip install -r requirements.txt`.
- No GPU detected: training falls back to CPU.
- No model artifacts: run preprocessing and training before evaluation, prediction, API, or dashboard usage.
- Empty reports: run `python -m src.evaluate` and `python -m src.explain`.

## Technologies Used

scikit-learn, XGBoost, LightGBM, Keras, TensorFlow, SHAP, imbalanced-learn, Pandas, NumPy, Matplotlib, Seaborn, PyYAML, FastAPI, Streamlit, Docker, Docker Compose, Evidently AI, and pytest.
