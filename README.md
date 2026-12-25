# Weather Pattern Analysis & Temperature Forecasting — Bengaluru

End-to-end weather analytics and 7-day daily temperature forecasting (Mean, High, and Low) for Bengaluru (`12.9716°N, 77.5946°E`) using 15 years of daily Open-Meteo data, Plotly visualizations, `scikit-learn` multi-output models, and a Brutalist Radar dark-mode Streamlit dashboard.

## Project Structure

```text
bengaluru-weather-ml/
├── .streamlit/config.toml           # Dark-mode theme & headless server config
├── assets/styles.css                # Extracted Brutalist Radar HUD stylesheet
├── dataset/weather_bengaluru_15y.csv # 15-year daily Open-Meteo dataset (5,476 rows)
├── docs/report_notes.md             # Structured notes for ~5-page project report
├── models/
│   ├── forecast_bundle.joblib       # Compressed bundle (models, scaler, High/Low models)
│   ├── metrics.json                 # Validation & 2-year holdout test metrics
│   └── test_predictions.csv         # Day-1 test actual vs predicted values
├── tests/test_pipeline.py           # Automated pytest & data-leakage checks
├── analysis.py                      # 6 dark-mode Plotly EDA charts + findings
├── app.py                           # 4-tab Streamlit dashboard
├── data.py                          # Open-Meteo Archive + Forecast gap-fill pipeline
├── train.py                         # Shared causal features & 7-day model training
└── requirements.txt                 # Pinned dependencies
```

## Method

1. **Data Pipeline (`data.py`)**: Fetches 15 years of daily weather from the Open-Meteo Historical Weather API (`Asia/Kolkata`), patches archive lag via the Forecast API (`past_days=10`), excludes today's incomplete data, and falls back to the saved CSV if offline.
2. **Pattern Analysis (`analysis.py`)**: Generates 6 dark-mode Plotly charts with computed plain-English findings (long-term trend, seasonal averages, year-by-month heatmap, rainfall pattern, correlation matrix, and unusual hot/cold days).
3. **7-Day Forecasting (`train.py`)**: Uses 54 strictly causal features (`<= t`, shared with `app.py` via `build_causal_features()`), chronological train/val/test splits (`4,344` / `365` / `731` rows), and `StandardScaler` fit on training data only. Trains 5 daily-mean approaches plus auxiliary `Ridge` models for Daily High (`max_temperature`) and Daily Low (`min_temperature`).

## Local Setup

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python data.py
python train.py
streamlit run app.py
```

## Run Tests

```bash
pytest -v
```

## Deploy on Streamlit Community Cloud

1. Push to GitHub `main`.
2. Open [share.streamlit.io](https://share.streamlit.io) → **Create app** → select `Liikhode/bengaluru-weather-ml`, branch `main`, main file `app.py`.
3. Under **Advanced settings**, select **Python 3.12** and click **Deploy**.
