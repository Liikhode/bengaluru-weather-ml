# Bengaluru Weather AI (`bengaluru-weather-ml`)

Machine learning project that predicts Bengaluru's daily temperature (°C) using a `RandomForestRegressor` trained on historical daily weather data, served via an interactive Streamlit dashboard.

## Project Structure

- `dataset/weather_bengaluru.csv` — Daily Bengaluru weather records (`2021-12-09` to `2026-12-08`, 1,826 rows) with temperature, min/max temperature, humidity, rainfall, and wind speed.
- `train_model.py` — Feature engineering, chronological 80/20 train-test split, Random Forest training, evaluation, and artifact export.
- `weather_model.joblib` — Compressed trained model artifact (`model`, `features`, `target`, `metrics`, `feature_importances`).
- `actual_vs_predicted.csv` — Test-set predictions with dates for evaluation.
- `predict.py` — CLI script for single-day temperature prediction.
- `app.py` — Hosted Streamlit dashboard (`streamlit run app.py`).
- `tests/test_pipeline.py` — Automated `pytest` checks for data, artifact, and prediction sanity.

## Setup & Usage

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Train the Model
```bash
python train_model.py
```

### Run CLI Prediction
```bash
python predict.py
```

### Launch the Streamlit Dashboard
```bash
streamlit run app.py
```

### Run Tests
```bash
pytest -v
```
