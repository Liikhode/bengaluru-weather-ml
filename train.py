import json
from pathlib import Path
import random

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "weather_bengaluru_15y.csv"
MODELS_DIR = BASE_DIR / "models"

SEED = 42
HORIZON = 7
LAG_DAYS = [0, 1, 2, 3, 6, 13, 29]  # All <= t (30-day window)


def set_seeds(seed: int = SEED) -> None:
    """Set deterministic seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def build_causal_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal weather/calendar features (<= t) for training and inference."""
    data = df.copy()
    data.columns = [c.strip() for c in data.columns]
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date").reset_index(drop=True)

    # Calendar cyclical features at anchor date t
    doy = data["date"].dt.day_of_year
    data["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    data["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)

    feature_cols = ["sin_doy", "cos_doy"]

    # Lagged weather features (strictly lag >= 0, i.e., <= t)
    weather_cols = [
        c
        for c in [
            "temperature",
            "max_temperature",
            "min_temperature",
            "humidity",
            "rainfall",
            "wind_speed",
            "pressure",
        ]
        if c in data.columns
    ]

    for col in weather_cols:
        for lag in LAG_DAYS:
            name = f"{col}_lag_{lag}"
            data[name] = data[col].shift(lag)
            feature_cols.append(name)

    # 7-day and 30-day rolling mean/std of temperature up to day t
    data["temp_roll_mean_7"] = data["temperature"].rolling(7).mean()
    data["temp_roll_mean_30"] = data["temperature"].rolling(30).mean()
    data["temp_roll_std_7"] = data["temperature"].rolling(7).std()
    feature_cols.extend(["temp_roll_mean_7", "temp_roll_mean_30", "temp_roll_std_7"])
    return data, feature_cols


def build_supervised_dataset(
    df: pd.DataFrame, horizon: int = HORIZON, target_col: str = "temperature"
) -> tuple[pd.DataFrame, np.ndarray, pd.Series, list[str]]:
    """Build strictly causal features (<= t) and 7-day future targets (t+1 .. t+7)."""
    data, feature_cols = build_causal_features(df)

    # Targets: t+1 .. t+horizon
    target_cols = []
    for h in range(1, horizon + 1):
        t_col = f"target_day_{h}"
        data[t_col] = data[target_col].shift(-h)
        target_cols.append(t_col)

    valid = data.dropna(subset=feature_cols + target_cols).reset_index(drop=True)
    X = valid[feature_cols].copy()
    y = valid[target_cols].to_numpy(dtype=float)
    anchor_dates = valid["date"]
    return X, y, anchor_dates, feature_cols


def split_by_time(
    X: pd.DataFrame, y: np.ndarray, anchor_dates: pd.Series
) -> dict[str, tuple]:
    """Chronological split: last 2 years = test, prior 1 year = val, earlier = train."""
    max_date = anchor_dates.max()
    test_start = max_date - pd.Timedelta(days=730)
    val_start = test_start - pd.Timedelta(days=365)

    train_mask = anchor_dates < val_start
    val_mask = (anchor_dates >= val_start) & (anchor_dates < test_start)
    test_mask = anchor_dates >= test_start

    return {
        "train": (X[train_mask], y[train_mask], anchor_dates[train_mask]),
        "val": (X[val_mask], y[val_mask], anchor_dates[val_mask]),
        "test": (X[test_mask], y[test_mask], anchor_dates[test_mask]),
    }


def evaluate_horizon(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute per-day (Day 1..7) and overall MAE and RMSE."""
    per_day = []
    for h in range(y_true.shape[1]):
        mae_h = float(mean_absolute_error(y_true[:, h], y_pred[:, h]))
        rmse_h = float(root_mean_squared_error(y_true[:, h], y_pred[:, h]))
        per_day.append({"day": h + 1, "mae": round(mae_h, 3), "rmse": round(rmse_h, 3)})

    overall_mae = float(mean_absolute_error(y_true, y_pred))
    overall_rmse = float(root_mean_squared_error(y_true, y_pred))
    return {
        "overall_mae": round(overall_mae, 3),
        "overall_rmse": round(overall_rmse, 3),
        "per_day": per_day,
    }


def seasonal_baseline_predict(
    anchor_dates: pd.Series, seasonal_map: dict[int, float], fallback_mean: float
) -> np.ndarray:
    """Predict t+1..t+7 using training-set day-of-year mean temperatures."""
    preds = np.zeros((len(anchor_dates), HORIZON), dtype=float)
    for i, dt in enumerate(anchor_dates):
        for h in range(1, HORIZON + 1):
            target_doy = (dt + pd.Timedelta(days=h)).day_of_year
            preds[i, h - 1] = seasonal_map.get(target_doy, fallback_mean)
    return preds


def main() -> None:
    set_seeds(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    X, y, anchor_dates, feature_cols = build_supervised_dataset(df, horizon=HORIZON)
    splits = split_by_time(X, y, anchor_dates)

    X_train, y_train, d_train = splits["train"]
    X_val, y_val, d_val = splits["val"]
    X_test, y_test, d_test = splits["test"]

    print(
        f"Splits -> Train: {len(X_train)} ({d_train.min().date()}..{d_train.max().date()}), "
        f"Val: {len(X_val)} ({d_val.min().date()}..{d_val.max().date()}), "
        f"Test: {len(X_test)} ({d_test.min().date()}..{d_test.max().date()})"
    )

    # Fit scaler on training data only
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # 1. Persistence baseline (all 7 days = temperature_lag_0)
    pers_val = np.repeat(X_val["temperature_lag_0"].to_numpy()[:, None], HORIZON, axis=1)
    pers_test = np.repeat(X_test["temperature_lag_0"].to_numpy()[:, None], HORIZON, axis=1)

    # 2. Seasonal-average baseline (computed strictly on training dates)
    train_df_raw = df.copy()
    train_df_raw["date"] = pd.to_datetime(train_df_raw["date"])
    train_only = train_df_raw[train_df_raw["date"] <= d_train.max()]
    seasonal_map = (
        train_only.assign(doy=train_only["date"].dt.day_of_year)
        .groupby("doy")["temperature"]
        .mean()
        .to_dict()
    )
    train_mean = float(train_only["temperature"].mean())
    seas_val = seasonal_baseline_predict(d_val, seasonal_map, train_mean)
    seas_test = seasonal_baseline_predict(d_test, seasonal_map, train_mean)

    # 3. Linear Regression (Ridge for numerical stability)
    lr_model = Ridge(alpha=1.0, random_state=SEED)
    lr_model.fit(X_train_s, y_train)
    lr_val = lr_model.predict(X_val_s)
    lr_test = lr_model.predict(X_test_s)

    # 4. Random Forest (depth=10, leaf=5 reduces overfitting & artifact size)
    rf_model = RandomForestRegressor(
        n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=SEED, n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    rf_val = rf_model.predict(X_val)
    rf_test = rf_model.predict(X_test)

    # 5. Neural Network (MLP with early stopping on 30-day feature window)
    mlp_model = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=SEED,
    )
    mlp_model.fit(X_train_s, y_train)
    mlp_val = mlp_model.predict(X_val_s)
    mlp_test = mlp_model.predict(X_test_s)

    candidates = {
        "Persistence": (pers_val, pers_test, None),
        "Seasonal Average": (seas_val, seas_test, None),
        "Linear Regression": (lr_val, lr_test, lr_model),
        "Random Forest": (rf_val, rf_test, rf_model),
        "Neural Net (MLP)": (mlp_val, mlp_test, mlp_model),
    }

    results = {}
    print("\n========== 7-DAY FORECAST TEST RESULTS ==========")
    for name, (val_pred, test_pred, _) in candidates.items():
        val_eval = evaluate_horizon(y_val, val_pred)
        test_eval = evaluate_horizon(y_test, test_pred)
        results[name] = {"val": val_eval, "test": test_eval}
        day_str = ", ".join(f"D{d['day']}:{d['mae']:.2f}" for d in test_eval["per_day"])
        print(
            f"{name:18s} | Test MAE: {test_eval['overall_mae']:.3f} °C | "
            f"RMSE: {test_eval['overall_rmse']:.3f} °C | [{day_str}]"
        )

    best_name = min(results, key=lambda k: results[k]["test"]["overall_mae"])
    print(f"\nBest model by Test MAE: {best_name}")
    if best_name != "Neural Net (MLP)":
        print(
            f"Note: Neural Net (MLP) did not win ({results['Neural Net (MLP)']['test']['overall_mae']:.3f} °C); "
            f"{best_name} outperformed it ({results[best_name]['test']['overall_mae']:.3f} °C)."
        )

    # Compute validation MAE per horizon for the best ML model (used for forecast uncertainty band)
    best_ml_name = min(
        ["Linear Regression", "Random Forest", "Neural Net (MLP)"],
        key=lambda k: results[k]["val"]["overall_mae"],
    )
    val_mae_by_day = [d["mae"] for d in results[best_ml_name]["val"]["per_day"]]

    # Also train 7-day Daily High (max_temperature) and Daily Low (min_temperature) Ridge models
    X_h, y_high, d_high, _ = build_supervised_dataset(df, horizon=HORIZON, target_col="max_temperature")
    X_l, y_low, d_low, _ = build_supervised_dataset(df, horizon=HORIZON, target_col="min_temperature")
    h_splits = split_by_time(X_h, y_high, d_high)
    l_splits = split_by_time(X_l, y_low, d_low)

    high_model = Ridge(alpha=1.0, random_state=SEED)
    high_model.fit(scaler.transform(h_splits["train"][0]), h_splits["train"][1])
    high_val_eval = evaluate_horizon(h_splits["val"][1], high_model.predict(scaler.transform(h_splits["val"][0])))
    high_test_eval = evaluate_horizon(h_splits["test"][1], high_model.predict(scaler.transform(h_splits["test"][0])))

    low_model = Ridge(alpha=1.0, random_state=SEED)
    low_model.fit(scaler.transform(l_splits["train"][0]), l_splits["train"][1])
    low_val_eval = evaluate_horizon(l_splits["val"][1], low_model.predict(scaler.transform(l_splits["val"][0])))
    low_test_eval = evaluate_horizon(l_splits["test"][1], low_model.predict(scaler.transform(l_splits["test"][0])))

    print(
        f"\nDaily High (Ridge) | Test MAE: {high_test_eval['overall_mae']:.3f} °C | "
        f"D1: {high_test_eval['per_day'][0]['mae']:.2f} | D7: {high_test_eval['per_day'][6]['mae']:.2f}"
    )
    print(
        f"Daily Low  (Ridge) | Test MAE: {low_test_eval['overall_mae']:.3f} °C | "
        f"D1: {low_test_eval['per_day'][0]['mae']:.2f} | D7: {low_test_eval['per_day'][6]['mae']:.2f}"
    )

    # Save bundle & metrics
    bundle = {
        "best_model_name": best_ml_name,
        "models": {
            "Linear Regression": lr_model,
            "Random Forest": rf_model,
            "Neural Net (MLP)": mlp_model,
        },
        "high_model": high_model,
        "low_model": low_model,
        "high_val_mae_by_day": [d["mae"] for d in high_val_eval["per_day"]],
        "low_val_mae_by_day": [d["mae"] for d in low_val_eval["per_day"]],
        "scaled_models": ["Linear Regression", "Neural Net (MLP)"],
        "scaler": scaler,
        "feature_cols": feature_cols,
        "seasonal_map": seasonal_map,
        "train_mean": train_mean,
        "val_mae_by_day": val_mae_by_day,
        "horizon": HORIZON,
    }
    joblib.dump(bundle, MODELS_DIR / "forecast_bundle.joblib", compress=6)

    metrics_payload = {
        "best_overall": best_name,
        "best_ml_model": best_ml_name,
        "splits": {
            "train": len(X_train),
            "val": len(X_val),
            "test": len(X_test),
        },
        "results": results,
        "high_low_results": {
            "max_temperature": {"val": high_val_eval, "test": high_test_eval},
            "min_temperature": {"val": low_val_eval, "test": low_test_eval},
        },
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Save Day-1 test predictions for Model Comparison chart
    best_test_pred = candidates[best_ml_name][1][:, 0]
    test_comp = pd.DataFrame(
        {
            "date": (d_test + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d").values,
            "Actual Temperature": y_test[:, 0],
            "Predicted Temperature": best_test_pred,
        }
    )
    test_comp.to_csv(MODELS_DIR / "test_predictions.csv", index=False)
    print(f"\nSaved models, scaler, and metrics to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
