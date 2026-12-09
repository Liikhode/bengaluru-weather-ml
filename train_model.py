
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Locate and load dataset
BASE_DIR = Path(__file__).resolve().parent
dataset_dir = BASE_DIR / "dataset"

csv_files = list(dataset_dir.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV file found inside dataset folder!")

df = pd.read_csv(csv_files[0])

print("Dataset loaded successfully!")
print("Columns:", df.columns.tolist())

# 2. Identify date and temperature columns
date_col = next(
    (c for c in df.columns if "date" in c.lower() or "time" in c.lower()),
    None
)

temp_col = next(
    (c for c in df.columns if c.lower() in ["temperature", "temp", "temperature_2m"]),
    None
)

if date_col is None or temp_col is None:
    raise ValueError("Check your date and temperature column names!")

# 3. Convert date and temperature
df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
df[temp_col] = pd.to_numeric(df[temp_col], errors="coerce")

df = df.dropna(subset=[date_col, temp_col])
df = df.sort_values(date_col).reset_index(drop=True)

# 4. Create useful date features
df["month"] = df[date_col].dt.month
df["day"] = df[date_col].dt.day
df["day_of_year"] = df[date_col].dt.dayofyear

# 5. Create previous-day temperature features
df["previous_temp"] = df[temp_col].shift(1)
df["previous_2_temp"] = df[temp_col].shift(2)
df["previous_3_temp"] = df[temp_col].shift(3)

df = df.dropna().reset_index(drop=True)

# 6. Select features and target
features = [
    "month",
    "day",
    "day_of_year",
    "previous_temp",
    "previous_2_temp",
    "previous_3_temp"
]

# Include humidity and wind speed if available
for col in df.columns:
    if any(word in col.lower() for word in ["humidity", "wind_speed", "rainfall"]):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        features.append(col)

df = df.dropna(subset=features + [temp_col])

X = df[features]
y = df[temp_col]

# 7. Chronological train-test split
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

if len(X_train) == 0 or len(X_test) == 0:
    raise ValueError("Not enough data to train and test!")

# 8. Train Random Forest model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

print("\nTraining model...")

model.fit(X_train, y_train)

# 9. Make predictions
predictions = model.predict(X_test)

# 10. Evaluate model
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n========== MODEL RESULTS ==========")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("R2 Score:", round(r2, 3))

# 11. Save model
artifact = {
    "model": model,
    "features": features,
    "target": temp_col
}

joblib.dump(artifact, BASE_DIR / "weather_model.joblib")

print("\nModel saved successfully!")
print("File: weather_model.joblib")

# 9. Evaluate the model
y_pred = model.predict(X_test)
comparison = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

comparison.to_csv("actual_vs_predicted.csv", index=False)

print("Comparison CSV saved!")

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("R2 Score:", round(r2, 3))

# 10. Save model
joblib.dump(
    {
        "model": model,
        "features": features,
        "target": temp_col
    },
    BASE_DIR / "weather_model.joblib"
)

# 11. Save actual vs predicted values
comparison = pd.DataFrame({
    "Actual Temperature": y_test.values,
    "Predicted Temperature": y_pred
})

comparison.to_csv(
    BASE_DIR / "actual_vs_predicted.csv",
    index=False
)

print("\nModel saved successfully!")
print("Comparison data saved successfully!")

