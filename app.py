
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Bengaluru Weather AI",
    page_icon="🌦️",
    layout="wide"
)

# Load trained model
BASE_DIR = Path(__file__).resolve().parent
artifact = joblib.load(BASE_DIR / "weather_model.joblib")

model = artifact["model"]
features = artifact["features"]

# Dashboard title
st.title("🌦️ Bengaluru Weather AI")

st.subheader("Historical Temperature Trends")

import pandas as pd

csv_path = BASE_DIR / "dataset" / "weather_bengaluru.csv"
weather_data = pd.read_csv(csv_path)

weather_data["date"] = pd.to_datetime(weather_data["date"])

st.line_chart(
    weather_data.set_index("date")["temperature"]
)

# Actual vs Predicted Graph
st.subheader("Actual vs Predicted Temperature")

comparison_path = BASE_DIR / "actual_vs_predicted.csv"
comparison = pd.read_csv(comparison_path)

st.line_chart(
    comparison[["Actual Temperature", "Predicted Temperature"]]
)


st.subheader("Machine Learning Temperature Prediction")

st.write("Enter weather information to generate a temperature estimate.")

# Input section
st.sidebar.header("Weather Inputs")

month = st.sidebar.slider("Month", 1, 12, 12)
day = st.sidebar.slider("Day", 1, 31, 10)
day_of_year = st.sidebar.slider("Day of Year", 1, 366, 344)

previous_temp = st.sidebar.number_input(
    "Yesterday's Temperature (°C)", value=21.9
)

previous_2_temp = st.sidebar.number_input(
    "Temperature 2 Days Ago (°C)", value=21.2
)

previous_3_temp = st.sidebar.number_input(
    "Temperature 3 Days Ago (°C)", value=21.1
)

humidity = st.sidebar.slider("Humidity (%)", 0, 100, 80)
rainfall = st.sidebar.number_input("Rainfall (mm)", min_value=0.0, value=0.5)
wind_speed = st.sidebar.number_input("Wind Speed", min_value=0.0, value=11.4)

# Prediction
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
        "wind_speed": wind_speed
    }

    input_df = pd.DataFrame([input_data])[features]

    prediction = model.predict(input_df)[0]

    st.success("Prediction generated successfully!")

    st.metric(
        label="Estimated Temperature",
        value=f"{prediction:.2f} °C"
    )

st.divider()

st.caption(
    "Bengaluru Weather AI | Academic Machine Learning Project"
)

st.subheader("Actual vs Predicted Temperature")

comparison_path = BASE_DIR / "actual_vs_predicted.csv"
comparison = pd.read_csv(comparison_path)

st.line_chart(
    comparison[["Actual Temperature", "Predicted Temperature"]]
)

