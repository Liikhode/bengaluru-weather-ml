# Report Notes — Bengaluru Weather Pattern Analysis & 7-Day Temperature Forecasting

> **Target length**: ~5 pages (college project report)  
> **Repository**: `bengaluru-weather-ml` (`https://github.com/Liikhode/bengaluru-weather-ml`)  
> **Live App**: `https://bengaluru-weather-ml-37256vd2be2wxcwmiy9p4w.streamlit.app/`  
> **Data & Metrics Source**: `dataset/weather_bengaluru_15y.csv` and `models/metrics.json` (no estimated or invented figures).

---

## 1. Background (~0.75 page)

- Urban temperature variability in **Bengaluru (`12.9716°N, 77.5946°E`, ~920 m elevation, timezone `Asia/Kolkata`)** directly affects electricity demand, urban planning, agriculture in surrounding districts, and daily public comfort.
- While commercial weather applications rely on large numerical weather prediction (NWP) systems combining satellite, radar, and upper-atmosphere soundings, understanding how far **historical surface datasets alone** can explain seasonal patterns and forecast short-term temperatures provides a transparent, reproducible machine learning benchmark.
- This project analyzes **15 years of daily Bengaluru weather telemetry** (`2011-12-15` to `2026-12-11`, **5,476 daily records**) and compares classical statistical baselines against supervised machine learning models for **7-day ahead daily mean temperature forecasting** (plus auxiliary daily High and Low range forecasts), delivered through an interactive dark-mode Streamlit dashboard.

---

## 2. Objectives (~0.25 page)

1. **Historical Weather Data Pipeline & Pattern Analysis**: Build a reliable, reproducible pipeline using the Open-Meteo APIs (with offline CSV fallback) to collect 15 years of daily Bengaluru weather data and uncover long-term temperature trends, seasonal averages, rainfall patterns, variable correlations, and anomalous hot/cold days.
2. **Leakage-Free 7-Day Temperature Forecasting**: Train and compare five forecasting approaches—two baselines (`Persistence`, `Seasonal Average`) and three ML models (`Linear Regression / Ridge`, `Random Forest`, `Neural Net / MLP`)—using strictly causal features and chronological train/validation/test splits, plus auxiliary Ridge models for daily maximum (`max_temperature`) and minimum (`min_temperature`) temperature.
3. **Interactive Deployment & Error Transparency**: Deploy the trained models (without retraining inside the app) in a responsive Streamlit dashboard that visualizes recent actuals, 7-day forecasts with Low–High ranges and validation error bands, per-day estimated hourly curves, and full holdout model comparisons.

---

## 3. Methodology (~1.75 pages)

### 3.1 Data Source (`data.py`)
- **Primary source**: Open-Meteo Historical Weather Archive API (`https://archive-api.open-meteo.com/v1/archive`) for Bengaluru (`12.9716°N, 77.5946°E`, `Asia/Kolkata`).
- **Gap filling**: Because the archive API lags by 2–5 days, recent days are patched using the Open-Meteo Forecast API (`https://api.open-meteo.com/v1/forecast`, `past_days=10`, `forecast_days=1`).
- **Incomplete-day exclusion**: Today's incomplete calendar date in `Asia/Kolkata` is excluded (`date < today`).
- **Saved dataset**: `dataset/weather_bengaluru_15y.csv` — **5,476 daily rows**, covering **`2011-12-15` to `2026-12-11`**.
- **Variables collected (7 numeric + date)**:
  - `temperature` (`temperature_2m_mean`, °C)
  - `max_temperature` (`temperature_2m_max`, °C)
  - `min_temperature` (`temperature_2m_min`, °C)
  - `rainfall` (`precipitation_sum`, mm)
  - `humidity` (`relative_humidity_2m_mean`, %)
  - `wind_speed` (`wind_speed_10m_max`, km/h)
  - `pressure` (`surface_pressure_mean`, hPa)
- **Resilience**: On API errors, `load_or_fetch_weather()` gracefully falls back to the saved CSV.

### 3.2 Preprocessing
- Parse `date` to datetime (stripping any whitespace in CSV headers defensively in `data.py`, `analysis.py`, and `train.py`).
- Sort chronologically and deduplicate by `date` (keeping the Forecast API record for overlapping lag days).
- Coerce numeric columns with `errors="coerce"`, drop rows missing `date` or core `temperature`, and linearly interpolate small gaps (`limit_direction="both"`).
- **Verified data quality**: **0 missing values** after cleaning in `dataset/weather_bengaluru_15y.csv`.

### 3.3 Feature Engineering (`train.py` — Strictly Causal, `<= t`)
Every input feature uses only data available on or before anchor day `t` (no future leakage):
- **Cyclical calendar encoding**: `sin_doy = sin(2π × day_of_year / 365.25)` and `cos_doy = cos(2π × day_of_year / 365.25)`.
- **Lagged weather features**: For all 7 weather variables (`temperature`, `max_temperature`, `min_temperature`, `humidity`, `rainfall`, `wind_speed`, `pressure`), lag offsets `[0, 1, 2, 3, 6, 13, 29]` days (49 features, covering a 30-day lookback window).
- **Rolling temperature statistics**: `temp_roll_mean_7`, `temp_roll_mean_30`, and `temp_roll_std_7` computed strictly up to day `t`.
- **Total features**: `2 + 49 + 3 = 54` features.
- **Targets**: Direct multi-output 7-day forecast — `temperature` at `t+1, t+2, ..., t+7`. Separate auxiliary 7-day Ridge models predict `max_temperature` (Daily High) and `min_temperature` (Daily Low) using the same 54 causal features.
- **Scaling**: `StandardScaler` fit **strictly on training data only**, then applied to validation and test sets for scaled models (`Linear Regression`, `Neural Net (MLP)`, and High/Low `Ridge`).
- **Leakage verification**: Automated unit test `test_no_data_leakage` in `tests/test_pipeline.py` asserts all lag offsets are `>= 0` and splits have strictly non-overlapping dates.

### 3.4 Time-Based Chronological Split (Never Shuffled)
From `models/metrics.json`:
- **Training set**: **4,344 rows** (earlier ~12 years)
- **Validation set**: **365 rows** (the 1 year immediately preceding the test set)
- **Test set**: **731 rows** (the final 2 years — holdout evaluation)
- **Reproducibility**: Random seed fixed to `42` (`random.seed(42)` and `np.random.seed(42)`).

### 3.5 Models Compared
1. **Persistence Baseline**: Predicts all 7 future days (`t+1..t+7`) equal to today's mean temperature (`temperature_lag_0`).
2. **Seasonal Average Baseline**: Predicts each target day `t+h` using the training-set historical mean temperature for that target day of the year.
3. **Linear Regression (Ridge)**: Multi-output `Ridge(alpha=1.0, random_state=42)` trained on standardized features.
4. **Random Forest**: Multi-output `RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1)` trained on unscaled features.
5. **Neural Net (MLP)**: Multi-output `MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, validation_fraction=0.15, n_iter_no_change=15, random_state=42)` trained on standardized features. *(Chosen in place of TensorFlow/Keras LSTM because the local environment runs Python 3.14.)*
6. **Auxiliary Daily High / Low Models**: Separate multi-output `Ridge(alpha=1.0, random_state=42)` models predicting `max_temperature` and `min_temperature` for Days 1–7 to display phone-style Low–High ranges and estimated diurnal hourly curves in the dashboard.

### 3.6 Evaluation Metrics
- **Mean Absolute Error (MAE, °C)**: Average absolute forecast error; directly interpretable in degrees Celsius.
- **Root Mean Squared Error (RMSE, °C)**: Square root of mean squared error; penalizes larger sudden errors more heavily than MAE.
- Both metrics are computed **per forecast horizon (Day 1 through Day 7)** and **overall across all 7 days** on both validation and test sets.

---

## 4. Results and Discussion (~2.0 pages)

### 4.1 Model Comparison Table — 7-Day Daily Mean Temperature (`models/metrics.json`)

#### Test Set (2-Year Holdout, `n = 731`)

| Model | Overall Test MAE (°C) | Overall Test RMSE (°C) | D1 MAE | D2 MAE | D3 MAE | D4 MAE | D5 MAE | D6 MAE | D7 MAE | D1 RMSE | D7 RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | **0.822** | 1.036 | 0.559 | 0.721 | **0.812** | **0.871** | **0.918** | **0.935** | **0.939** | 0.707 | **1.185** |
| **Linear Regression (Ridge)** | 0.823 | **1.031** | **0.520** | **0.712** | 0.821 | 0.873 | 0.921 | 0.945 | 0.970 | **0.668** | 1.195 |
| Persistence Baseline | 0.913 | 1.180 | 0.532 | 0.741 | 0.887 | 0.966 | 1.031 | 1.091 | 1.142 | 0.699 | 1.437 |
| Neural Net (MLP) | 0.927 | 1.179 | 0.732 | 0.843 | 0.919 | 0.964 | 0.981 | 1.010 | 1.041 | 0.936 | 1.300 |
| Seasonal Average Baseline | 1.095 | 1.397 | 1.095 | 1.095 | 1.095 | 1.095 | 1.095 | 1.094 | 1.094 | 1.397 | 1.397 |

#### Validation Set (`n = 365`)

| Model | Overall Val MAE (°C) | Overall Val RMSE (°C) | Day 1 Val MAE | Day 7 Val MAE |
|---|---:|---:|---:|---:|
| **Linear Regression (Ridge)** | **0.696** | **0.890** | **0.440** | 0.851 |
| Random Forest | 0.723 | 0.962 | 0.521 | **0.848** |
| Persistence Baseline | 0.755 | 0.970 | 0.451 | 0.976 |
| Neural Net (MLP) | 0.836 | 1.113 | 0.727 | 0.907 |
| Seasonal Average Baseline | 1.095 | 1.408 | 1.099 | 1.091 |

### 4.2 Auxiliary Daily High & Low Forecast Results (`Ridge`, `models/metrics.json`)

| Target | Val MAE (°C) | Val RMSE (°C) | Test MAE (°C) | Test RMSE (°C) | Test D1 MAE | Test D1 RMSE | Test D7 MAE | Test D7 RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Daily High (`max_temperature`)** | 1.125 | 1.463 | 1.133 | 1.445 | 0.807 | 1.062 | 1.307 | 1.645 |
| **Daily Low (`min_temperature`)** | 0.767 | 0.994 | 0.735 | 0.958 | 0.526 | 0.678 | 0.814 | 1.050 |

*(Notice that Daily Low is easier to predict than Daily High, because daytime peaks respond strongly to cloud cover and sudden afternoon convection, while overnight lows vary more smoothly.)*

### 4.3 Honest Discussion: Which Model Won and Why
- **Overall Test MAE winner (virtual tie)**: **Random Forest** achieved the lowest overall 2-year **Test MAE** at **0.822 °C**, beating **Linear Regression (Ridge)** (**0.823 °C**) by just **0.001 °C** (`best_overall: "Random Forest"` in `models/metrics.json`).
- **Validation & practical winner**: **Linear Regression (Ridge)** won **Validation MAE** (**0.696 °C** vs **0.723 °C**), **Validation RMSE** (**0.890 °C** vs **0.962 °C**), **Day 1 Test MAE** (**0.520 °C** vs **0.559 °C**), **Day 1 Test RMSE** (**0.668 °C** vs **0.707 °C**), and **overall Test RMSE** (**1.031 °C** vs **1.036 °C**). Because validation-set performance selects the default deployed model, `models/metrics.json` records `best_ml_model: "Linear Regression"`.
- **Complementary horizon strengths**:
  - **Days 1–2 (short horizon)**: Temperature is strongly autocorrelated with today's conditions; Ridge captures this smooth linear persistence cleanly without tree-splitting noise.
  - **Days 3–7 (longer horizon)**: Random Forest pulls slightly ahead on Test MAE (e.g., **0.939 °C** vs **0.970 °C** on Day 7), benefiting from mild non-linear seasonal interactions.
- **Why Neural Net (MLP) underperformed**: `MLPRegressor` scored **0.927 °C** Test MAE (behind even the `Persistence` baseline at **0.913 °C**). With strongly correlated tabular lag features and a modest training size (`4,344` rows), the default MLP configuration did not match regularized linear or tree-based models.
- **Why both ML models beat the baselines**: Over 7 days, Ridge (**0.823 °C**) and Random Forest (**0.822 °C**) cut MAE by **~0.09 °C (~10%)** versus Persistence (**0.913 °C**) and **~0.27 °C (~25%)** versus Seasonal Average (**1.095 °C**).
- **Distribution shift insight**: Notice that all models (even `Persistence`: Val **0.755 °C** vs Test **0.913 °C**) have higher error on the 2-year test set than on the validation set. This reflects real weather variability and non-stationarity between years rather than random shuffling leakage.

### 4.4 Limitations
1. **No synoptic / exogenous forecast inputs**: Models only observe historical single-location surface variables up to day `t`. They cannot foresee incoming weather fronts, cyclones, cloud bursts, or sudden convective storms that cause large single-day temperature drops.
2. **Error growth with forecast horizon**: As expected in weather forecasting, error rises steadily from Day 1 (Ridge: **0.520 °C** MAE) to Day 7 (Ridge: **0.970 °C** MAE; RF: **0.939 °C** MAE).
3. **Estimated hourly curve vs. true hourly forecasts**: The dashboard's 24-hour day timeline is synthesized mathematically from our daily model's predicted `Low`, `Mean`, and `High` (diurnal curve anchored around ~5:30 AM and ~2:30 PM)—it is **not** a direct hourly API forecast.
4. **Daily mean vs. live phone readings**: Midday phone weather apps display the current instantaneous afternoon temperature (closer to `max_temperature`), whereas the primary benchmark predicts the 24-hour average (`temperature_2m_mean`).
5. **No LSTM / deep sequence model included**: An `MLPRegressor` was used instead of a TensorFlow/Keras LSTM for compatibility with the local Python 3.14 environment and fast CPU deployment on Streamlit Community Cloud.
6. **Reanalysis grid vs. local stations**: Open-Meteo historical grid data may differ slightly from individual ground thermometers during localized urban heat-island or heavy-rain events.

---

## 5. Exact Screenshots to Take for the Report (~0.5 page)

Disable browser extensions like **Dark Reader** on `*.streamlit.app` before capturing, use a **1440×900+** desktop viewport, and capture these **7 screenshots**:

| # | Page / Tab | What Must Be Visible | Purpose in Report |
|---|---|---|---|
| **1** | Main App → **Overview** | Hero banner (`BLR // 12.9716°N 77.5946°E`), kinetic marquee ticker, all 4 KPI cards (`Latest Recorded Temp`, `Tomorrow's Forecast`, `15-Year Mean Temp`, `Best 7-Day Model: Random Forest`), and the `90D` **Current & Historical Temperature Range** chart with legend. | System overview & live UI (Introduction / Architecture). |
| **2** | Main App → **Overview** (`All 15Y`) | Toggle the range radio to **`All 15Y`** so the full 2011–2026 temperature band is visible. | Dataset coverage & long-term span (Methodology / Data). |
| **3** | Main App → **Patterns** (top half) | **Long-Term Temperature Trend (15 Years)** and **Monthly & Seasonal Temperature Averages** charts, including their computed one-line plain-English findings underneath. | Exploratory data analysis (EDA). |
| **4** | Main App → **Patterns** (middle/bottom) | **Year-by-Month Mean Temperature Heatmap**, **Average Monthly Rainfall Pattern**, **Weather Variable Correlation Matrix**, and **Unusual Hot & Cold Days** chart with findings. | Seasonal anomalies, monsoon rainfall & feature correlations (EDA). |
| **5** | Main App → **7-Day Forecast** (top) | All **7 forecast cards** in one row showing `Daily Mean`, comfort pills, `Low – High` swing, mini bar, `Error ±MAE`, with **Tomorrow** highlighted (or click another day's `Inspect` button to show dynamic highlighting) and **Compare with Model** dropdown open or populated. | Core forecasting output & UI interactivity. |
| **6** | Main App → **7-Day Forecast** (scrolled down) | **Inspect Day Timeline** radio, the 3 readouts (`Predicted Low`, `Predicted Daily Mean`, `Predicted High`), and the **Estimated Hourly Curve** Plotly chart with `LOW` / `HIGH` pins and dotted `Mean` line, plus the **Recent Actuals & 7-Day Forecast** chart. | User-friendly phone-style temperature timeline & Low–High band. |
| **7** | Main App → **Model Comparison** | Full **5-model comparison table**, **Test MAE by Forecast Horizon (Day 1 → Day 7)** chart, **Test Set: Actual vs. Predicted (Day 1)** chart, and **Test Set Residuals (Actual − Predicted)** bar chart. | Quantitative evaluation & model selection (Results & Discussion). |
