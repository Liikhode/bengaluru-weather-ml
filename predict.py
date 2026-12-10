import argparse
from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent


def load_latest_defaults(csv_path: Path) -> dict[str, float | int]:
    """Read the latest 3 days of weather data as default prediction inputs."""
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    target_date = (df["date"].iloc[-1] + timedelta(days=1)).date()
    return {
        "month": target_date.month,
        "day": target_date.day,
        "day_of_year": target_date.timetuple().tm_yday,
        "previous_temp": float(df["temperature"].iloc[-1]),
        "previous_2_temp": float(df["temperature"].iloc[-2]),
        "previous_3_temp": float(df["temperature"].iloc[-3]),
        "humidity": float(df["humidity"].iloc[-1]),
        "rainfall": float(df["rainfall"].iloc[-1]),
        "wind_speed": float(df["wind_speed"].iloc[-1]),
    }


def parse_args(defaults: dict[str, float | int]) -> argparse.Namespace:
    """Parse optional CLI overrides for weather prediction inputs."""
    parser = argparse.ArgumentParser(description="Predict Bengaluru temperature (°C).")
    parser.add_argument("--date", type=date.fromisoformat, help="Target date (YYYY-MM-DD)")
    parser.add_argument("--prev-temp", type=float, default=defaults["previous_temp"])
    parser.add_argument("--prev2-temp", type=float, default=defaults["previous_2_temp"])
    parser.add_argument("--prev3-temp", type=float, default=defaults["previous_3_temp"])
    parser.add_argument("--humidity", type=float, default=defaults["humidity"])
    parser.add_argument("--rainfall", type=float, default=defaults["rainfall"])
    parser.add_argument("--wind-speed", type=float, default=defaults["wind_speed"])
    return parser.parse_args()


def main() -> None:
    """Load the trained model artifact and print a single temperature prediction."""
    artifact = joblib.load(BASE_DIR / "weather_model.joblib")
    model = artifact["model"]
    features = artifact["features"]

    defaults = load_latest_defaults(BASE_DIR / "dataset" / "weather_bengaluru.csv")
    args = parse_args(defaults)

    if args.date is not None:
        month = args.date.month
        day = args.date.day
        day_of_year = args.date.timetuple().tm_yday
    else:
        month = defaults["month"]
        day = defaults["day"]
        day_of_year = defaults["day_of_year"]

    new_data = pd.DataFrame(
        [
            {
                "month": month,
                "day": day,
                "day_of_year": day_of_year,
                "previous_temp": args.prev_temp,
                "previous_2_temp": args.prev2_temp,
                "previous_3_temp": args.prev3_temp,
                "humidity": args.humidity,
                "rainfall": args.rainfall,
                "wind_speed": args.wind_speed,
            }
        ]
    )[features]

    prediction = float(model.predict(new_data)[0])

    print("\nWeather Prediction")
    print("------------------")
    print(f"Predicted temperature: {prediction:.2f} °C")


if __name__ == "__main__":
    main()
