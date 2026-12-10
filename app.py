from datetime import timedelta
import json
from pathlib import Path
import urllib.request

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
OPEN_METEO_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=12.9716&longitude=77.5946"
    "&daily=temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_max"
    "&past_days=3&forecast_days=1&timezone=Asia%2FKolkata"
)

st.set_page_config(
    page_title="Bengaluru Weather AI",
    page_icon="🌦️",
    layout="wide",
)


@st.cache_resource
def load_artifact() -> dict:
    """Load the trained model artifact from disk once per server process."""
    return joblib.load(BASE_DIR / "weather_model.joblib")


@st.cache_data
def load_weather_data() -> pd.DataFrame:
    """Load and sort historical Bengaluru weather data."""
    df = pd.read_csv(BASE_DIR / "dataset" / "weather_bengaluru.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


@st.cache_data
def load_comparison_data() -> pd.DataFrame:
    """Load test-set actual vs predicted temperature data."""
    df = pd.read_csv(BASE_DIR / "actual_vs_predicted.csv")
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def fetch_latest_open_meteo() -> dict[str, float]:
    """Fetch the last 3 days of Bengaluru weather from Open-Meteo."""
    with urllib.request.urlopen(OPEN_METEO_URL, timeout=5) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    daily = payload["daily"]
    temps = daily["temperature_2m_mean"]
    return {
        "previous_temp": float(temps[-2]),
        "previous_2_temp": float(temps[-3]),
        "previous_3_temp": float(temps[-4]),
        "humidity": float(daily["relative_humidity_2m_mean"][-1]),
        "rainfall": float(daily["precipitation_sum"][-1]),
        "wind_speed": float(daily["wind_speed_10m_max"][-1]),
    }


artifact = load_artifact()
model = artifact["model"]
features = artifact["features"]
metrics = artifact.get("metrics", {})
feature_importances = artifact.get("feature_importances", {})

weather_data = load_weather_data()
comparison = load_comparison_data()

latest_row = weather_data.iloc[-1]
default_target_date = (latest_row["date"] + timedelta(days=1)).date()

# Initialize session state defaults from the latest dataset rows
csv_defaults = {
    "previous_temp": float(weather_data["temperature"].iloc[-1]),
    "previous_2_temp": float(weather_data["temperature"].iloc[-2]),
    "previous_3_temp": float(weather_data["temperature"].iloc[-3]),
    "humidity": int(round(float(latest_row["humidity"]))),
    "rainfall": float(latest_row["rainfall"]),
    "wind_speed": float(latest_row["wind_speed"]),
}
for key, val in csv_defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# Header & KPIs
st.title("🌦️ Bengaluru Weather AI")
st.caption("Random Forest temperature estimator trained on daily Bengaluru weather data.")

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric(
    "Dataset Records",
    f"{len(weather_data):,}",
    f"{weather_data['date'].min().strftime('%Y-%m-%d')} → {weather_data['date'].max().strftime('%Y-%m-%d')}",
)
kpi2.metric(
    "Latest Recorded Temp",
    f"{latest_row['temperature']:.1f} °C",
    latest_row["date"].strftime("%Y-%m-%d"),
)
kpi3.metric(
    "Test MAE",
    f"{metrics['mae']:.3f} °C" if "mae" in metrics else "N/A",
)
kpi4.metric(
    "Test R² Score",
    f"{metrics['r2']:.3f}" if "r2" in metrics else "N/A",
)

# Sidebar Inputs
st.sidebar.header("Weather Inputs")

if st.sidebar.button("Fetch Latest Bengaluru Weather", use_container_width=True):
    try:
        live = fetch_latest_open_meteo()
        st.session_state["previous_temp"] = round(live["previous_temp"], 1)
        st.session_state["previous_2_temp"] = round(live["previous_2_temp"], 1)
        st.session_state["previous_3_temp"] = round(live["previous_3_temp"], 1)
        st.session_state["humidity"] = int(round(live["humidity"]))
        st.session_state["rainfall"] = round(live["rainfall"], 1)
        st.session_state["wind_speed"] = round(live["wind_speed"], 1)
        st.sidebar.success("Updated inputs from Open-Meteo!")
    except Exception as exc:
        st.sidebar.warning(f"Could not fetch live weather ({exc}). Using local defaults.")

target_date = st.sidebar.date_input("Target Date", value=default_target_date)
month = target_date.month
day = target_date.day
day_of_year = target_date.timetuple().tm_yday

previous_temp = st.sidebar.number_input(
    "Yesterday's Temperature (°C)", key="previous_temp", step=0.1
)
previous_2_temp = st.sidebar.number_input(
    "Temperature 2 Days Ago (°C)", key="previous_2_temp", step=0.1
)
previous_3_temp = st.sidebar.number_input(
    "Temperature 3 Days Ago (°C)", key="previous_3_temp", step=0.1
)

st.sidebar.subheader("Target-Day Conditions")
humidity = st.sidebar.slider("Humidity (%)", 0, 100, key="humidity")
rainfall = st.sidebar.number_input("Rainfall (mm)", min_value=0.0, key="rainfall", step=0.1)
wind_speed = st.sidebar.number_input("Wind Speed (km/h)", min_value=0.0, key="wind_speed", step=0.1)

# Tabs
tab_predict, tab_history, tab_performance = st.tabs(
    ["Predict Temperature", "Historical Trends", "Model Performance"]
)

with tab_predict:
    st.subheader("Machine Learning Temperature Prediction")
    st.write(
        f"Forecasting for **{target_date.strftime('%Y-%m-%d')}** "
        f"(day {day_of_year} of the year) using the past 3 days' temperatures and target-day conditions."
    )

    if st.button("Predict Temperature", type="primary"):
        input_data = {
            "month": month,
            "day": day,
            "day_of_year": day_of_year,
            "previous_temp": previous_temp,
            "previous_2_temp": previous_2_temp,
            "previous_3_temp": previous_3_temp,
            "humidity": humidity,
            "rainfall": rainfall,
            "wind_speed": wind_speed,
        }
        input_df = pd.DataFrame([input_data])[features]
        prediction = float(model.predict(input_df)[0])
        delta = prediction - previous_temp

        st.success("Prediction generated successfully!")
        st.metric(
            label="Estimated Temperature",
            value=f"{prediction:.2f} °C",
            delta=f"{delta:+.2f} °C vs yesterday",
        )

with tab_history:
    st.subheader("Historical Temperature Trends")
    min_d = weather_data["date"].min().date()
    max_d = weather_data["date"].max().date()
    date_range = st.slider(
        "Select Date Range",
        min_value=min_d,
        max_value=max_d,
        value=(min_d, max_d),
    )
    rolling_window = st.selectbox(
        "Smoothing",
        options=["None (Daily)", "7-Day Rolling Mean", "30-Day Rolling Mean"],
    )

    filtered = weather_data[
        (weather_data["date"].dt.date >= date_range[0])
        & (weather_data["date"].dt.date <= date_range[1])
    ].set_index("date")

    series = filtered[["temperature"]].copy()
    if rolling_window == "7-Day Rolling Mean":
        series["7-Day Mean"] = series["temperature"].rolling(7).mean()
    elif rolling_window == "30-Day Rolling Mean":
        series["30-Day Mean"] = series["temperature"].rolling(30).mean()

    st.line_chart(series)

with tab_performance:
    st.subheader("Actual vs Predicted Temperature (Test Set)")
    if "date" in comparison.columns:
        chart_df = comparison.set_index("date")[["Actual Temperature", "Predicted Temperature"]]
    else:
        chart_df = comparison[["Actual Temperature", "Predicted Temperature"]]
    st.line_chart(chart_df)

    if metrics:
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"{metrics.get('mae', 0):.3f} °C")
        m2.metric("RMSE", f"{metrics.get('rmse', 0):.3f} °C")
        m3.metric("R² Score", f"{metrics.get('r2', 0):.3f}")

    if feature_importances:
        st.subheader("Feature Importances")
        imp_df = pd.DataFrame(
            {
                "Feature": list(feature_importances.keys()),
                "Importance": list(feature_importances.values()),
            }
        ).sort_values("Importance", ascending=False).set_index("Feature")
        st.bar_chart(imp_df)

st.divider()
st.caption("Bengaluru Weather AI | Academic Machine Learning Project")
