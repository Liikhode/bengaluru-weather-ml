import json
from pathlib import Path
import sys

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import analysis
from train import build_causal_features, build_supervised_dataset, split_by_time


def test_no_data_leakage() -> None:
    """Verify strictly causal features and chronological non-overlapping splits."""
    df = pd.read_csv(BASE_DIR / "dataset" / "weather_bengaluru_15y.csv")
    X, y, anchor_dates, feature_cols = build_supervised_dataset(df, horizon=7)

    # Shared feature builder produces identical columns
    _, shared_cols = build_causal_features(df.tail(60))
    assert shared_cols == feature_cols

    # Every lagged feature must have lag >= 0 (no negative/future shifts)
    for col in feature_cols:
        if "_lag_" in col:
            lag = int(col.rsplit("_lag_", 1)[1])
            assert lag >= 0, f"Future lag detected in {col}"

    splits = split_by_time(X, y, anchor_dates)
    _, _, d_train = splits["train"]
    _, _, d_val = splits["val"]
    _, _, d_test = splits["test"]

    assert d_train.max() < d_val.min()
    assert d_val.max() < d_test.min()
    assert len(d_val) >= 360
    assert len(d_test) >= 720


def test_analysis_charts_and_findings() -> None:
    df = pd.read_csv(BASE_DIR / "dataset" / "weather_bengaluru_15y.csv")
    for fn in [
        analysis.long_term_trend,
        analysis.monthly_seasonal_averages,
        analysis.year_by_month_heatmap,
        analysis.rainfall_pattern,
        analysis.correlation_matrix,
        analysis.unusual_temp_days,
    ]:
        fig, finding = fn(df)
        assert len(fig.data) >= 1
        assert isinstance(finding, str) and len(finding) > 15
        assert fig.layout.plot_bgcolor == "#0a0e14"
        assert fig.layout.paper_bgcolor == "#05070a"


def test_saved_models_and_metrics() -> None:
    bundle = joblib.load(BASE_DIR / "models" / "forecast_bundle.joblib")
    assert {
        "best_model_name",
        "models",
        "high_model",
        "low_model",
        "scaler",
        "feature_cols",
        "val_mae_by_day",
    }.issubset(bundle.keys())
    assert len(bundle["val_mae_by_day"]) == 7

    metrics = json.loads((BASE_DIR / "models" / "metrics.json").read_text(encoding="utf-8"))
    assert len(metrics["results"]) == 5
    assert "high_low_results" in metrics

    preds = pd.read_csv(BASE_DIR / "models" / "test_predictions.csv")
    assert {"date", "Actual Temperature", "Predicted Temperature"}.issubset(preds.columns)
    assert len(preds) >= 700


def test_streamlit_app_renders_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=25)
    at.run()
    assert not at.exception
    assert any(m.label == "Tomorrow's Forecast" for m in at.metric)


def test_streamlit_forecast_model_comparison() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=25)
    at.run()
    assert not at.exception

    compare_widget = at.multiselect(key="forecast_compare_models")
    assert compare_widget is not None
    assert len(compare_widget.options) >= 1

    compare_widget.set_value([compare_widget.options[0]]).run()
    assert not at.exception
