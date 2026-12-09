
import joblib
import pandas as pd

# Load trained model
data = joblib.load("weather_model.joblib")

model = data["model"]
features = data["features"]

# Example weather inputs
new_data = pd.DataFrame([{
    "month": 12,
    "day": 10,
    "day_of_year": 344,
    "previous_temp": 21.9,
    "previous_2_temp": 21.2,
    "previous_3_temp": 21.1,
    "humidity": 80,
    "rainfall": 0.5,
    "wind_speed": 11.4
}])

new_data = new_data[features]

prediction = model.predict(new_data)

print("\nWeather Prediction")
print("------------------")
print("Predicted temperature:", round(prediction[0], 2), "°C")


