# Weather Pattern Analysis & Temperature Forecasting — Bengaluru

End-to-end weather analytics and 7-day daily mean temperature forecasting for Bengaluru (`12.9716°N, 77.5946°E`) using 15 years of daily Open-Meteo data, Plotly visualizations, `scikit-learn` multi-output models, and a dark-mode Streamlit dashboard.

## Method

1. **Data Pipeline (`data.py`)**:
   - Fetches 15 years of daily weather (`temperature_2m_mean`, `temperature_2m_max`, `temperature_2m_min`, `precipitation_sum`, `relative_humidity_2m_mean`, `wind_speed_10m_max`, `surface_pressure_mean`) from the Open-Meteo Historical Weather API (`Asia/Kolkata` timezone).
   - Patches the recent archive lag (2–5 days) using the Open-Meteo Forecast API (`past_days=10`), excludes today's incomplete day, interpolates small gaps, and saves to `dataset/weather_bengaluru_15y.csv`.
   - Falls back automatically to the saved CSV if the API is unreachable.
2. **Pattern Analysis (`analysis.py`)**:
   - Generates 6 dark-mode Plotly charts with data-computed plain-English findings: long-term trend, monthly/seasonal averages, year-by-month heatmap, rainfall pattern, correlation matrix, and unusual hot/cold days.
3. **7-Day Forecasting (`train.py`)**:
   - Uses strictly causal features (`<= t`): lagged weather values (`0, 1, 2, 3, 6, 13, 29` days), 7-day & 30-day rolling mean/std, and cyclical `sin/cos` of day of year.
   - Chronological split (never shuffled): **last 2 years (731 days) = Test**, **prior 1 year (365 days) = Validation**, **earlier (4,344 days) = Train**.
   - Fits `StandardScaler` on training data only and saves models, scaler, and metrics to `models/`.

## 7-Day Forecast Test Results (2-Year Holdout)

| Model | Test MAE (°C) | Test RMSE (°C) | Day 1 MAE | Day 7 MAE |
|---|---:|---:|---:|---:|
| **Linear Regression (Ridge)** | **0.823** | **1.031** | **0.52** | 0.97 |
| Random Forest | 0.824 | 1.037 | 0.56 | **0.94** |
| Persistence Baseline | 0.913 | 1.180 | 0.53 | 1.14 |
| Neural Net (MLP) | 0.924 | 1.182 | 0.72 | 1.04 |
| Seasonal Average Baseline | 1.095 | 1.397 | 1.09 | 1.09 |

## Limitations

- Multi-day temperature forecasts degrade smoothly with horizon (from `~0.52 °C` MAE on Day 1 to `~0.97 °C` on Day 7) because synoptic weather shifts beyond a few days cannot be inferred solely from local single-station surface history.
- The local environment uses Python 3.14 and `scikit-learn` (`MLPRegressor` with early stopping) rather than TensorFlow/Keras LSTM.
- Open-Meteo reanalysis/modelled historical grids may differ slightly from individual ground weather stations during localized convective storms.

## Local Setup

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python data.py
python train.py
streamlit run app.py
```

## Deploy on Streamlit Community Cloud (Python 3.12)

1. Push the repository (including `dataset/weather_bengaluru_15y.csv`, `models/`, and `requirements.txt`) to GitHub `main`.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **Create app** → **Deploy a public app from GitHub**.
3. Select repository `Liikhode/bengaluru-weather-ml`, branch `main`, and main file path `app.py`.
4. Open **Advanced settings** and set **Python version** to **`3.12`**.
5. Click **Deploy**.
