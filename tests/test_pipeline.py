from pathlib import Path
import sys

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from train_model import load_and_prepare_data


def test_dataset_loads_and_has_required_features() -> None:
    df, date_col, temp_col, features = load_and_prepare_data(BASE_DIR / "dataset")
    assert len(df) > 1000
    assert date_col == "date"
    assert temp_col == "temperature"
    assert not df[features + [temp_col]].isna().any().any()


def test_model_artifact_schema_and_prediction() -> None:
    artifact = joblib.load(BASE_DIR / "weather_model.joblib")
    for key in ["model", "features", "target", "metrics", "feature_importances"]:
        assert key in artifact

    features = artifact["features"]
    sample = pd.DataFrame(
        [
            {
                "month": 12,
                "day": 10,
                "day_of_year": 344,
                "previous_temp": 22.8,
                "previous_2_temp": 22.2,
                "previous_3_temp": 22.5,
                "humidity": 65,
                "rainfall": 0.0,
                "wind_speed": 9.5,
            }
        ]
    )[features]

    pred = float(artifact["model"].predict(sample)[0])
    assert 5.0 <= pred <= 45.0


def test_actual_vs_predicted_csv_schema() -> None:
    df = pd.read_csv(BASE_DIR / "actual_vs_predicted.csv")
    assert {"date", "Actual Temperature", "Predicted Temperature"}.issubset(df.columns)
    assert len(df) > 100


def test_streamlit_app_renders_and_predicts() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # Click the primary "Predict Temperature" button
    predict_btn = next(b for b in at.button if b.label == "Predict Temperature")
    predict_btn.click().run()
    assert not at.exception
    assert any("Prediction generated successfully!" in s.value for s in at.success)
