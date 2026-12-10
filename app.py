from datetime import date, timedelta
import json
from pathlib import Path
import urllib.request

import altair as alt
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
OPEN_METEO_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=12.9716&longitude=77.5946"
    "&current=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m"
    "&daily=temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_max"
    "&past_days=3&forecast_days=1&timezone=Asia%2FKolkata"
)

st.set_page_config(
    page_title="Bengaluru Weather AI",
    page_icon="🌦️",
    layout="wide",
)

# Subtle dark-only polish for metric cards and spacing
st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifact() -> dict:
    """Load the trained model artifact once per server process."""
    return joblib.load(BASE_DIR / "weather_model.joblib")


@st.cache_data
def load_weather_data() -> pd.DataFrame:
    """Load and sort historical Bengaluru weather data."""
    df = pd.read_csv(BASE_DIR / "dataset" / "weather_bengaluru.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


@st.cache_data
def load_comparison_data() -> pd.DataFrame:
    """Load test-set actual vs predicted temperature data with residuals."""
    df = pd.read_csv(BASE_DIR / "actual_vs_predicted.csv")
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    df["Residual (°C)"] = df["Actual Temperature"] - df["Predicted Temperature"]
    return df


@st.cache_data
def compute_monthly_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Precompute seasonal monthly temperature averages across all years."""
    monthly = (
        df.assign(month_num=df["date"].dt.month, month_name=df["date"].dt.strftime("%b"))
        .groupby(["month_num", "month_name"], as_index=False)[
            ["temperature", "min_temperature", "max_temperature"]
        ]
        .mean()
        .sort_values("month_num")
    )
    return monthly


@st.cache_data(ttl=600)
def fetch_live_open_meteo() -> dict[str, float | str]:
    """Fetch current & recent 3-day Bengaluru weather from Open-Meteo (cached 10 min)."""
    with urllib.request.urlopen(OPEN_METEO_URL, timeout=5) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    current = payload.get("current", {})
    daily = payload["daily"]
    temps = daily["temperature_2m_mean"]
    return {
        "observed_at": str(current.get("time", "")),
        "current_temp": float(current.get("temperature_2m", temps[-1])),
        "current_humidity": float(
            current.get("relative_humidity_2m", daily["relative_humidity_2m_mean"][-1])
        ),
        "current_rain": float(current.get("precipitation", daily["precipitation_sum"][-1])),
        "current_wind": float(current.get("wind_speed_10m", daily["wind_speed_10m_max"][-1])),
        "previous_temp": float(temps[-2]),
        "previous_2_temp": float(temps[-3]),
        "previous_3_temp": float(temps[-4]),
        "humidity": float(daily["relative_humidity_2m_mean"][-1]),
        "rainfall": float(daily["precipitation_sum"][-1]),
        "wind_speed": float(daily["wind_speed_10m_max"][-1]),
    }


def forecast_7_days(
    model,
    features: list[str],
    start_date: date,
    prev_t1: float,
    prev_t2: float,
    prev_t3: float,
    humidity: float,
    rainfall: float,
    wind_speed: float,
) -> pd.DataFrame:
    """Generate a recursive 7-day temperature forecast."""
    t1, t2, t3 = prev_t1, prev_t2, prev_t3
    rows = []
    for offset in range(7):
        d = start_date + timedelta(days=offset)
        row_features = {
            "month": d.month,
            "day": d.day,
            "day_of_year": d.timetuple().tm_yday,
            "previous_temp": t1,
            "previous_2_temp": t2,
            "previous_3_temp": t3,
            "humidity": humidity,
            "rainfall": rainfall,
            "wind_speed": wind_speed,
        }
        pred = float(model.predict(pd.DataFrame([row_features])[features])[0])
        rows.append({"date": pd.Timestamp(d), "Predicted (°C)": round(pred, 2)})
        t3, t2, t1 = t2, t1, pred
    return pd.DataFrame(rows)


def style_dark_chart(chart: alt.Chart, height: int = 300) -> alt.Chart:
    """Apply consistent dark-mode styling to Altair charts."""
    return (
        chart.properties(height=height)
        .configure(background="transparent")
        .configure_axis(
            gridColor="#1f2937",
            domainColor="#374151",
            tickColor="#374151",
            labelColor="#9ca3af",
            titleColor="#d1d5db",
        )
        .configure_legend(labelColor="#d1d5db", titleColor="#f3f4f6", orient="top")
        .configure_view(strokeWidth=0)
    )


# Load cached resources & data
artifact = load_artifact()
model = artifact["model"]
features = artifact["features"]
metrics = artifact.get("metrics", {})
feature_importances = artifact.get("feature_importances", {})

weather_data = load_weather_data()
comparison = load_comparison_data()
monthly_avg = compute_monthly_averages(weather_data)

latest_row = weather_data.iloc[-1]
default_target_date = (latest_row["date"] + timedelta(days=1)).date()

# Initialize session state defaults from latest dataset rows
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

# Sidebar Controls
st.sidebar.header("Forecast Controls")

if st.sidebar.button("Auto-fill from Open-Meteo", use_container_width=True):
    try:
        fetch_live_open_meteo.clear()
        live = fetch_live_open_meteo()
        st.session_state["previous_temp"] = round(live["previous_temp"], 1)
        st.session_state["previous_2_temp"] = round(live["previous_2_temp"], 1)
        st.session_state["previous_3_temp"] = round(live["previous_3_temp"], 1)
        st.session_state["humidity"] = int(round(live["humidity"]))
        st.session_state["rainfall"] = round(live["rainfall"], 1)
        st.session_state["wind_speed"] = round(live["wind_speed"], 1)
        st.sidebar.success("Synced with Open-Meteo!")
    except Exception as exc:
        st.sidebar.warning(f"Live fetch unavailable ({exc}).")

target_date = st.sidebar.date_input("Forecast Start Date", value=default_target_date)
previous_temp = st.sidebar.number_input("Yesterday's Temp (°C)", key="previous_temp", step=0.1)
previous_2_temp = st.sidebar.number_input("2 Days Ago Temp (°C)", key="previous_2_temp", step=0.1)
previous_3_temp = st.sidebar.number_input("3 Days Ago Temp (°C)", key="previous_3_temp", step=0.1)

st.sidebar.subheader("Target-Day Conditions")
humidity = st.sidebar.slider("Humidity (%)", 0, 100, key="humidity")
rainfall = st.sidebar.number_input("Rainfall (mm)", min_value=0.0, key="rainfall", step=0.1)
wind_speed = st.sidebar.number_input("Wind Speed (km/h)", min_value=0.0, key="wind_speed", step=0.1)

# Compute 7-day forecast immediately (fast <5ms)
forecast_df = forecast_7_days(
    model=model,
    features=features,
    start_date=target_date,
    prev_t1=previous_temp,
    prev_t2=previous_2_temp,
    prev_t3=previous_3_temp,
    humidity=humidity,
    rainfall=rainfall,
    wind_speed=wind_speed,
)
next_day_pred = float(forecast_df["Predicted (°C)"].iloc[0])

# Header & Live Weather Banner
st.title("🌦️ Bengaluru Weather AI")
st.caption("Dark-mode analytics & forecasting dashboard powered by Random Forest + Open-Meteo.")

live_data = None
try:
    live_data = fetch_live_open_meteo()
except Exception:
    live_data = None

if live_data:
    st.info(
        f"**Live Bengaluru (Open-Meteo · {live_data['observed_at']})**: "
        f"{live_data['current_temp']:.1f} °C  |  "
        f"Humidity: {live_data['current_humidity']:.0f}%  |  "
        f"Rain: {live_data['current_rain']:.1f} mm  |  "
        f"Wind: {live_data['current_wind']:.1f} km/h"
    )
else:
    st.caption(
        f"Offline mode — showing latest dataset observation ({latest_row['date'].strftime('%Y-%m-%d')})."
    )

# Top KPI Row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Next-Day Prediction",
    f"{next_day_pred:.2f} °C",
    f"{next_day_pred - previous_temp:+.2f} °C vs yesterday",
)
k2.metric(
    "Latest Dataset Temp",
    f"{latest_row['temperature']:.1f} °C",
    latest_row["date"].strftime("%Y-%m-%d"),
)
k3.metric("Test MAE", f"{metrics.get('mae', 0):.3f} °C")
k4.metric("Test RMSE", f"{metrics.get('rmse', 0):.3f} °C")
k5.metric("Test R²", f"{metrics.get('r2', 0):.3f}")

st.divider()

# 1. Prediction & 7-Day Multi-Step Forecast
st.subheader("7-Day Temperature Forecast & Recent Trajectory")
recent_actuals = weather_data.tail(14)[["date", "temperature"]].rename(
    columns={"temperature": "Temperature (°C)"}
)
recent_actuals["Series"] = "Recent Actual"

forecast_plot = forecast_df.rename(columns={"Predicted (°C)": "Temperature (°C)"}).copy()
forecast_plot["Series"] = "7-Day Forecast"

combined_traj = pd.concat([recent_actuals, forecast_plot], ignore_index=True)

traj_chart = (
    alt.Chart(combined_traj)
    .mark_line(point=True, strokeWidth=2.5)
    .encode(
        x=alt.X("date:T", title="Date"),
        y=alt.Y("Temperature (°C):Q", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "Series:N",
            scale=alt.Scale(domain=["Recent Actual", "7-Day Forecast"], range=["#60a5fa", "#22d3ee"]),
        ),
        strokeDash=alt.condition(
            alt.datum.Series == "7-Day Forecast", alt.value([5, 3]), alt.value([0])
        ),
        tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), "Series:N", "Temperature (°C):Q"],
    )
)

col_traj, col_table = st.columns([2, 1])
with col_traj:
    st.altair_chart(style_dark_chart(traj_chart, height=300), use_container_width=True)
with col_table:
    display_fc = forecast_df.copy()
    display_fc["date"] = display_fc["date"].dt.strftime("%Y-%m-%d")
    st.dataframe(display_fc, hide_index=True, use_container_width=True, height=245)
    st.download_button(
        "Download 7-Day Forecast CSV",
        data=display_fc.to_csv(index=False).encode("utf-8"),
        file_name="bengaluru_7day_forecast.csv",
        mime="text/csv",
        use_container_width=True,
    )

st.divider()

# 2. Current & Historical Weather Data (Default 90D for zero lag)
hdr_col, range_col, dl_col = st.columns([2, 1.2, 1])
with hdr_col:
    st.subheader("Historical Weather & Temperature Range")
with range_col:
    window = st.radio(
        "Window",
        options=["90D", "1Y", "All 5Y"],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
    )

max_dt = weather_data["date"].max()
if window == "90D":
    filtered_weather = weather_data[weather_data["date"] >= max_dt - pd.Timedelta(days=90)]
elif window == "1Y":
    filtered_weather = weather_data[weather_data["date"] >= max_dt - pd.Timedelta(days=365)]
else:
    filtered_weather = weather_data

with dl_col:
    st.download_button(
        f"Export {window} Data CSV",
        data=filtered_weather.to_csv(index=False).encode("utf-8"),
        file_name=f"bengaluru_weather_{window.replace(' ', '_').lower()}.csv",
        mime="text/csv",
        use_container_width=True,
    )

band = (
    alt.Chart(filtered_weather)
    .mark_area(opacity=0.22, color="#38bdf8")
    .encode(
        x=alt.X("date:T", title="Date"),
        y=alt.Y("min_temperature:Q", title="Temperature (°C)", scale=alt.Scale(zero=False)),
        y2="max_temperature:Q",
        tooltip=[
            alt.Tooltip("date:T", format="%Y-%m-%d"),
            alt.Tooltip("min_temperature:Q", title="Min (°C)"),
            alt.Tooltip("temperature:Q", title="Mean (°C)"),
            alt.Tooltip("max_temperature:Q", title="Max (°C)"),
        ],
    )
)
mean_line = (
    alt.Chart(filtered_weather)
    .mark_line(color="#38bdf8", strokeWidth=2)
    .encode(x="date:T", y="temperature:Q")
)
st.altair_chart(style_dark_chart(band + mean_line, height=300), use_container_width=True)

c_hw, c_rain = st.columns(2)
with c_hw:
    st.caption("Humidity (%) & Wind Speed (km/h)")
    hw_melted = filtered_weather[["date", "humidity", "wind_speed"]].melt(
        "date", var_name="Metric", value_name="Value"
    )
    hw_chart = (
        alt.Chart(hw_melted)
        .mark_line(strokeWidth=1.8)
        .encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y("Value:Q", title="Value"),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(domain=["humidity", "wind_speed"], range=["#a78bfa", "#34d399"]),
            ),
            tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), "Metric:N", "Value:Q"],
        )
    )
    st.altair_chart(style_dark_chart(hw_chart, height=230), use_container_width=True)

with c_rain:
    st.caption("Daily Rainfall (mm)")
    rain_chart = (
        alt.Chart(filtered_weather)
        .mark_bar(color="#60a5fa", opacity=0.85)
        .encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y("rainfall:Q", title="Rainfall (mm)"),
            tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), "rainfall:Q"],
        )
    )
    st.altair_chart(style_dark_chart(rain_chart, height=230), use_container_width=True)

st.divider()

# 3. Actual vs. Predicted Comparison & Residuals
st.subheader("Model Evaluation: Actual vs. Predicted & Residuals")
comp_col, res_col = st.columns(2)

with comp_col:
    st.caption("Actual vs. Predicted Temperature (Test Set)")
    comp_long = comparison[["date", "Actual Temperature", "Predicted Temperature"]].melt(
        "date", var_name="Series", value_name="Temperature (°C)"
    )
    comp_chart = (
        alt.Chart(comp_long)
        .mark_line(strokeWidth=1.8)
        .encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y("Temperature (°C):Q", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    domain=["Actual Temperature", "Predicted Temperature"],
                    range=["#f59e0b", "#38bdf8"],
                ),
            ),
            tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), "Series:N", "Temperature (°C):Q"],
        )
    )
    st.altair_chart(style_dark_chart(comp_chart, height=280), use_container_width=True)

with res_col:
    st.caption("Prediction Error / Residuals (Actual − Predicted °C)")
    res_chart = (
        alt.Chart(comparison)
        .mark_bar(opacity=0.8)
        .encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y("Residual (°C):Q"),
            color=alt.condition(
                alt.datum["Residual (°C)"] >= 0, alt.value("#34d399"), alt.value("#f87171")
            ),
            tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), "Residual (°C):Q"],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#9ca3af").encode(y="y:Q")
    st.altair_chart(style_dark_chart(res_chart + zero_rule, height=280), use_container_width=True)

st.divider()

# 4. Seasonal Monthly Averages & Feature Importances
sea_col, imp_col = st.columns(2)

with sea_col:
    st.subheader("Seasonal Monthly Averages")
    monthly_long = monthly_avg.melt(
        id_vars=["month_num", "month_name"],
        value_vars=["min_temperature", "temperature", "max_temperature"],
        var_name="Metric",
        value_name="Temperature (°C)",
    )
    sea_chart = (
        alt.Chart(monthly_long)
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=alt.X("month_name:N", sort=list(monthly_avg["month_name"]), title="Month"),
            y=alt.Y("Temperature (°C):Q", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    domain=["min_temperature", "temperature", "max_temperature"],
                    range=["#60a5fa", "#22d3ee", "#f59e0b"],
                ),
            ),
            tooltip=["month_name:N", "Metric:N", alt.Tooltip("Temperature (°C):Q", format=".2f")],
        )
    )
    st.altair_chart(style_dark_chart(sea_chart, height=260), use_container_width=True)

with imp_col:
    st.subheader("Model Feature Importances")
    if feature_importances:
        imp_df = pd.DataFrame(
            {
                "Feature": list(feature_importances.keys()),
                "Importance": list(feature_importances.values()),
            }
        ).sort_values("Importance", ascending=False)
        imp_chart = (
            alt.Chart(imp_df)
            .mark_bar(color="#38bdf8", cornerRadiusEnd=4)
            .encode(
                x=alt.X("Importance:Q"),
                y=alt.Y("Feature:N", sort="-x", title=""),
                tooltip=["Feature:N", alt.Tooltip("Importance:Q", format=".4f")],
            )
        )
        st.altair_chart(style_dark_chart(imp_chart, height=260), use_container_width=True)

st.divider()
st.caption("Bengaluru Weather AI | Dark-Mode Analytics & Forecasting")
