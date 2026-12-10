from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def load_and_prepare_data(dataset_dir: Path) -> tuple[pd.DataFrame, str, str, list[str]]:
    """Load the first CSV in dataset_dir and engineer calendar and lag features."""
    csv_files = sorted(dataset_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV file found inside {dataset_dir}!")

    df = pd.read_csv(csv_files[0])
    print("Dataset loaded successfully!")
    print("Columns:", df.columns.tolist())

    date_col = next(
        (c for c in df.columns if "date" in c.lower() or "time" in c.lower()),
        None,
    )
    temp_col = next(
        (c for c in df.columns if c.lower() in ["temperature", "temp", "temperature_2m"]),
        None,
    )
    if date_col is None or temp_col is None:
        raise ValueError("Check your date and temperature column names!")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[temp_col] = pd.to_numeric(df[temp_col], errors="coerce")
    df = df.dropna(subset=[date_col, temp_col])
    df = df.sort_values(date_col).reset_index(drop=True)

    # Calendar features
    df["month"] = df[date_col].dt.month
    df["day"] = df[date_col].dt.day
    df["day_of_year"] = df[date_col].dt.day_of_year

    # Lagged temperature features
    df["previous_temp"] = df[temp_col].shift(1)
    df["previous_2_temp"] = df[temp_col].shift(2)
    df["previous_3_temp"] = df[temp_col].shift(3)

    features = [
        "month",
        "day",
        "day_of_year",
        "previous_temp",
        "previous_2_temp",
        "previous_3_temp",
    ]

    for col in df.columns:
        if any(word in col.lower() for word in ["humidity", "wind_speed", "rainfall"]):
            df[col] = pd.to_numeric(df[col], errors="coerce")
            features.append(col)

    df = df.dropna(subset=features + [temp_col]).reset_index(drop=True)
    return df, date_col, temp_col, features


def main() -> None:
    """Train the Random Forest temperature model and export artifacts."""
    base_dir = Path(__file__).resolve().parent
    dataset_dir = base_dir / "dataset"

    df, date_col, temp_col, features = load_and_prepare_data(dataset_dir)

    X = df[features]
    y = df[temp_col]

    # Chronological 80/20 train-test split
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    dates_train, dates_test = df[date_col].iloc[:split], df[date_col].iloc[split:]

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Not enough data to train and test!")

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
    )

    print("\nTraining model...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    print("\n========== MODEL RESULTS ==========")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 3))

    artifact = {
        "model": model,
        "features": features,
        "target": temp_col,
        "metrics": {
            "mae": round(mae, 3),
            "rmse": round(rmse, 3),
            "r2": round(r2, 3),
        },
        "feature_importances": {
            feat: round(float(imp), 4)
            for feat, imp in zip(features, model.feature_importances_)
        },
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "train_date_range": (
            dates_train.iloc[0].strftime("%Y-%m-%d"),
            dates_train.iloc[-1].strftime("%Y-%m-%d"),
        ),
        "test_date_range": (
            dates_test.iloc[0].strftime("%Y-%m-%d"),
            dates_test.iloc[-1].strftime("%Y-%m-%d"),
        ),
        "sklearn_version": sklearn.__version__,
    }

    joblib.dump(artifact, base_dir / "weather_model.joblib", compress=3)

    comparison = pd.DataFrame(
        {
            "date": dates_test.dt.strftime("%Y-%m-%d").values,
            "Actual Temperature": y_test.values,
            "Predicted Temperature": y_pred,
        }
    )
    comparison.to_csv(base_dir / "actual_vs_predicted.csv", index=False)

    print("\nModel saved successfully to weather_model.joblib!")
    print("Comparison data saved successfully to actual_vs_predicted.csv!")


if __name__ == "__main__":
    main()
