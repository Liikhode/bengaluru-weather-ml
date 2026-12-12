from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "weather_bengaluru_15y.csv"

BENGALURU_LAT = 12.9716
BENGALURU_LON = 77.5946
TIMEZONE = "Asia/Kolkata"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

DAILY_VARS = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
    "surface_pressure_mean",
]

COLUMN_RENAME = {
    "time": "date",
    "temperature_2m_mean": "temperature",
    "temperature_2m_max": "max_temperature",
    "temperature_2m_min": "min_temperature",
    "precipitation_sum": "rainfall",
    "relative_humidity_2m_mean": "humidity",
    "wind_speed_10m_max": "wind_speed",
    "surface_pressure_mean": "pressure",
}


def today_in_bengaluru() -> date:
    """Return today's calendar date in Asia/Kolkata."""
    return datetime.now(ZoneInfo(TIMEZONE)).date()


def _fetch_daily(url: str, params: dict) -> pd.DataFrame:
    """Call an Open-Meteo daily endpoint and return a cleaned DataFrame."""
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    if "daily" not in payload:
        raise ValueError(f"Unexpected Open-Meteo response: {payload}")
    df = pd.DataFrame(payload["daily"]).rename(columns=COLUMN_RENAME)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def fetch_15y_weather(years: int = 15) -> pd.DataFrame:
    """Fetch 15 years of daily Bengaluru weather, filling archive lag from Forecast API."""
    today = today_in_bengaluru()
    yesterday = today - timedelta(days=1)
    start_date = yesterday - timedelta(days=365 * years)

    common = {
        "latitude": BENGALURU_LAT,
        "longitude": BENGALURU_LON,
        "daily": ",".join(DAILY_VARS),
        "timezone": TIMEZONE,
    }

    archive_df = _fetch_daily(
        ARCHIVE_URL,
        {
            **common,
            "start_date": start_date.isoformat(),
            "end_date": yesterday.isoformat(),
        },
    )

    # Archive API can lag by 2-5 days; patch recent days with Forecast API past_days
    forecast_df = _fetch_daily(
        FORECAST_URL,
        {
            **common,
            "past_days": 10,
            "forecast_days": 1,
        },
    )

    # Combine, preferring Forecast API for the most recent lag days, and exclude today
    combined = pd.concat([archive_df, forecast_df], ignore_index=True)
    combined = combined[combined["date"] < today]
    combined = combined.drop_duplicates(subset=["date"], keep="last")
    combined = combined.sort_values("date").reset_index(drop=True)
    return combined


def clean_weather_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Handle missing values and return cleaned DataFrame + quality stats."""
    missing_before = df.isna().sum().to_dict()
    numeric_cols = [c for c in df.columns if c != "date"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows where core temperature is missing, interpolate small gaps in other cols
    df = df.dropna(subset=["date", "temperature"]).reset_index(drop=True)
    df[numeric_cols] = df[numeric_cols].interpolate(method="linear", limit_direction="both")

    summary = {
        "rows": len(df),
        "start_date": str(df["date"].min()),
        "end_date": str(df["date"].max()),
        "missing_before": {k: int(v) for k, v in missing_before.items() if v > 0},
        "missing_after": int(df.isna().sum().sum()),
        "temp_min": round(float(df["temperature"].min()), 2),
        "temp_max": round(float(df["temperature"].max()), 2),
    }
    return df, summary


def load_or_fetch_weather(
    csv_path: Path = DATA_PATH, refresh: bool = False
) -> tuple[pd.DataFrame, str]:
    """Load saved CSV or fetch fresh data from Open-Meteo with graceful fallback."""
    if refresh or not csv_path.exists():
        try:
            raw_df = fetch_15y_weather()
            clean_df, _ = clean_weather_data(raw_df)
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            clean_df.to_csv(csv_path, index=False)
            return clean_df, "live"
        except Exception as exc:
            if csv_path.exists():
                fallback_df = pd.read_csv(csv_path)
                fallback_df["date"] = pd.to_datetime(fallback_df["date"]).dt.date
                return fallback_df, f"fallback ({exc})"
            raise RuntimeError(f"Failed to fetch Open-Meteo data and no CSV exists: {exc}") from exc

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df, "cached_csv"


def main() -> None:
    """Fetch 15 years of Bengaluru weather, save to CSV, and print quality summary."""
    try:
        raw_df = fetch_15y_weather()
    except Exception as exc:
        print(f"API fetch failed: {exc}")
        if DATA_PATH.exists():
            print(f"Falling back to existing CSV at {DATA_PATH}")
            return
        raise

    clean_df, summary = clean_weather_data(raw_df)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(DATA_PATH, index=False)

    print("========== DATA QUALITY SUMMARY ==========")
    print(f"Saved to      : {DATA_PATH}")
    print(f"Rows          : {summary['rows']}")
    print(f"Date range    : {summary['start_date']} -> {summary['end_date']}")
    print(f"Temp range    : {summary['temp_min']} °C -> {summary['temp_max']} °C")
    print(f"Missing before: {summary['missing_before'] or 'None'}")
    print(f"Missing after : {summary['missing_after']}")


if __name__ == "__main__":
    main()
