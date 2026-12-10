import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analysis
from data import DATA_PATH, load_or_fetch_weather
from train import build_supervised_dataset

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="Bengaluru Weather AI",
    page_icon="🌦️",
    layout="wide",
)

# Dark-only UI polish: concentric border radius, staggered card entry,
# rolling number feel, skeleton shimmer, hover grow, and prefers-reduced-motion.
st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-radius: 14px;
        padding: 12px 16px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: scale(1.02);
        border-color: #38bdf8;
    }

    .forecast-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
        gap: 12px;
        margin: 12px 0 20px 0;
    }
    .forecast-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 16px;
        padding: 14px;
        text-align: center;
        transform-origin: center;
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
        animation: cardEnter 0.45s ease both;
    }
    .forecast-card:hover {
        transform: scale(1.04);
        border-color: #38bdf8;
        box-shadow: 0 8px 24px rgba(56, 189, 248, 0.16);
    }
    .forecast-card.tomorrow {
        border: 1.5px solid #22d3ee;
        background: linear-gradient(160deg, #0f172a 0%, #111827 100%);
        box-shadow: 0 0 20px rgba(34, 211, 238, 0.14);
    }
    .forecast-inner {
        background: rgba(11, 15, 25, 0.55);
        border-radius: 10px;
        padding: 10px 8px;
        margin-top: 8px;
    }
    .forecast-badge {
        display: inline-block;
        font-size: 11px;
        font-weight: 600;
        color: #0b0f19;
        background: #22d3ee;
        border-radius: 999px;
        padding: 2px 8px;
        margin-bottom: 4px;
    }
    .forecast-day {
        font-size: 13px;
        font-weight: 600;
        color: #e5e7eb;
    }
    .forecast-date {
        font-size: 11px;
        color: #9ca3af;
    }
    .forecast-temp {
        font-size: 24px;
        font-weight: 700;
        color: #38bdf8;
        animation: numRoll 0.5s ease both;
    }
    .forecast-band {
        font-size: 11px;
        color: #9ca3af;
        margin-top: 4px;
    }
    .skeleton-line {
        height: 12px;
        border-radius: 6px;
        background: linear-gradient(90deg, #1f2937 25%, #374151 50%, #1f2937 75%);
        background-size: 200% 100%;
        animation: shimmer 1.4s infinite;
    }

    @keyframes cardEnter {
        from { opacity: 0; transform: translateY(10px) scale(0.98); }
        to   { opacity: 1; transform: translateY(0) scale(1); }
    }
    @keyframes numRoll {
        from { opacity: 0; transform: translateY(6px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes shimmer {
        0% { background-position: 200% 0; }
        100% { background-position: -200% 0; }
    }

    @media (prefers-reduced-motion: reduce) {
        .forecast-card, .forecast-temp, [data-testid="stMetric"], .skeleton-line {
            animation: none !important;
            transition: none !important;
        }
        .forecast-card:hover, [data-testid="stMetric"]:hover {
            transform: none !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle() -> dict:
    """Load saved models, scaler, and metadata once per server process."""
    return joblib.load(MODELS_DIR / "forecast_bundle.joblib")


@st.cache_data
def load_metrics() -> dict:
    """Load saved evaluation metrics JSON."""
    return json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))


@st.cache_data
def load_test_predictions() -> pd.DataFrame:
    """Load saved test-set actual vs predicted values."""
    df = pd.read_csv(MODELS_DIR / "test_predictions.csv")
    df["date"] = pd.to_datetime(df["date"])
    df["Residual (°C)"] = df["Actual Temperature"] - df["Predicted Temperature"]
    return df


@st.cache_data(ttl=1800)
def get_weather_data(refresh: bool = False) -> tuple[pd.DataFrame, str]:
    """Load 15-year weather CSV or refresh from Open-Meteo with fallback."""
    df, source = load_or_fetch_weather(DATA_PATH, refresh=refresh)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True), source


def predict_next_7_days(
    bundle: dict, df: pd.DataFrame, model_name: str
) -> pd.DataFrame:
    """Build causal features from the latest 30+ days and predict t+1..t+7."""
    # Build features on the tail so we have >= 30 days of lag/rolling history
    recent = df.tail(60).copy().reset_index(drop=True)
    # Build features without dropping the latest anchor row (shift(-7) only used for training)
    doy = recent["date"].dt.day_of_year
    recent["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    recent["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)

    weather_cols = [
        c
        for c in [
            "temperature",
            "max_temperature",
            "min_temperature",
            "humidity",
            "rainfall",
            "wind_speed",
            "pressure",
        ]
        if c in recent.columns
    ]
    for col in weather_cols:
        for lag in [0, 1, 2, 3, 6, 13, 29]:
            recent[f"{col}_lag_{lag}"] = recent[col].shift(lag)

    recent["temp_roll_mean_7"] = recent["temperature"].rolling(7).mean()
    recent["temp_roll_mean_30"] = recent["temperature"].rolling(30).mean()
    recent["temp_roll_std_7"] = recent["temperature"].rolling(7).std()

    feature_cols = bundle["feature_cols"]
    latest_X = recent[feature_cols].iloc[[-1]]

    model = bundle["models"][model_name]
    if model_name in bundle["scaled_models"]:
        latest_X = bundle["scaler"].transform(latest_X)

    preds = model.predict(latest_X)[0]
    anchor_date = recent["date"].iloc[-1]
    val_mae = bundle["val_mae_by_day"]

    rows = []
    for h in range(len(preds)):
        d = anchor_date + pd.Timedelta(days=h + 1)
        err = float(val_mae[h])
        p = float(preds[h])
        rows.append(
            {
                "date": d,
                "day_label": "Tomorrow" if h == 0 else d.strftime("%a"),
                "Predicted (°C)": round(p, 2),
                "Lower (°C)": round(p - err, 2),
                "Upper (°C)": round(p + err, 2),
                "Error (±°C)": round(err, 2),
            }
        )
    return pd.DataFrame(rows)


# Load artifacts
bundle = load_bundle()
metrics_data = load_metrics()
test_preds = load_test_predictions()

# Sidebar controls
st.sidebar.header("Data & Model Controls")
refresh_clicked = st.sidebar.button("Refresh Live Open-Meteo Data", use_container_width=True)
if refresh_clicked:
    get_weather_data.clear()

weather_df, data_source = get_weather_data(refresh=refresh_clicked)

model_choices = list(bundle["models"].keys())
default_idx = model_choices.index(bundle["best_model_name"])
selected_model = st.sidebar.selectbox("Forecast Model", options=model_choices, index=default_idx)

st.sidebar.caption(f"Data source: `{data_source}`")
st.sidebar.caption(
    f"Coverage: {weather_df['date'].min().strftime('%Y-%m-%d')} → "
    f"{weather_df['date'].max().strftime('%Y-%m-%d')} ({len(weather_df):,} days)"
)

# Compute 7-day forecast from latest saved/live data
forecast_df = predict_next_7_days(bundle, weather_df, selected_model)
latest_row = weather_df.iloc[-1]
best_overall = metrics_data["best_overall"]
best_mae = metrics_data["results"][best_overall]["test"]["overall_mae"]

# Header
st.title("🌦️ Bengaluru Weather AI")
st.caption(
    "15-Year Weather Pattern Analysis & 7-Day Temperature Forecasting (Open-Meteo + scikit-learn + Plotly)."
)

tab_overview, tab_patterns, tab_forecast, tab_models = st.tabs(
    ["Overview", "Patterns", "7-Day Forecast", "Model Comparison"]
)

with tab_overview:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Latest Recorded Temp",
        f"{latest_row['temperature']:.1f} °C",
        latest_row["date"].strftime("%Y-%m-%d"),
    )
    k2.metric(
        "Tomorrow's Forecast",
        f"{forecast_df['Predicted (°C)'].iloc[0]:.1f} °C",
        f"{forecast_df['Predicted (°C)'].iloc[0] - latest_row['temperature']:+.1f} °C vs latest",
    )
    k3.metric("15-Year Mean Temp", f"{weather_df['temperature'].mean():.1f} °C", f"{len(weather_df):,} days")
    k4.metric("Best 7-Day Model", best_overall, f"Test MAE: {best_mae:.3f} °C")

    c_hdr, c_win, c_dl = st.columns([2, 1.2, 1])
    with c_hdr:
        st.subheader("Current & Historical Temperature Range")
    with c_win:
        window = st.radio(
            "Range", options=["90D", "1Y", "All 15Y"], index=0, horizontal=True, label_visibility="collapsed"
        )

    max_dt = weather_df["date"].max()
    if window == "90D":
        view_df = weather_df[weather_df["date"] >= max_dt - pd.Timedelta(days=90)]
    elif window == "1Y":
        view_df = weather_df[weather_df["date"] >= max_dt - pd.Timedelta(days=365)]
    else:
        view_df = weather_df

    with c_dl:
        st.download_button(
            f"Export {window} CSV",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name=f"bengaluru_weather_{window.replace(' ', '_').lower()}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    fig_ov = go.Figure()
    fig_ov.add_trace(
        go.Scatter(
            x=view_df["date"],
            y=view_df["max_temperature"],
            name="Max Temp",
            line=dict(width=0),
            showlegend=False,
        )
    )
    fig_ov.add_trace(
        go.Scatter(
            x=view_df["date"],
            y=view_df["min_temperature"],
            name="Min–Max Range",
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.18)",
            line=dict(width=0),
        )
    )
    fig_ov.add_trace(
        go.Scatter(
            x=view_df["date"],
            y=view_df["temperature"],
            name="Mean Temp",
            line=dict(color="#38bdf8", width=2.2),
        )
    )
    fig_ov.update_layout(yaxis_title="°C", **analysis.DARK_LAYOUT)
    st.plotly_chart(fig_ov, use_container_width=True)

with tab_patterns:
    st.subheader("15-Year Weather Pattern Analysis")
    chart_fns = [
        analysis.long_term_trend,
        analysis.monthly_seasonal_averages,
        analysis.year_by_month_heatmap,
        analysis.rainfall_pattern,
        analysis.correlation_matrix,
        analysis.unusual_temp_days,
    ]
    for idx in range(0, len(chart_fns), 2):
        col_a, col_b = st.columns(2)
        for col, fn in zip([col_a, col_b], chart_fns[idx : idx + 2]):
            with col:
                fig, finding = fn(weather_df)
                st.plotly_chart(fig, use_container_width=True)
                st.info(finding)

with tab_forecast:
    st.subheader(f"7-Day Temperature Forecast ({selected_model})")

    cards_html = ['<div class="forecast-grid">']
    for i, row in forecast_df.iterrows():
        is_tomorrow = i == 0
        cls = "forecast-card tomorrow" if is_tomorrow else "forecast-card"
        badge = '<div class="forecast-badge">TOMORROW</div>' if is_tomorrow else ""
        delay = i * 60
        cards_html.append(
            f'<div class="{cls}" style="animation-delay:{delay}ms;">'
            f"{badge}"
            f'<div class="forecast-day">{row["day_label"]}</div>'
            f'<div class="forecast-date">{row["date"].strftime("%b %d, %Y")}</div>'
            f'<div class="forecast-inner">'
            f'<div class="forecast-temp">{row["Predicted (°C)"]:.1f}°C</div>'
            f'<div class="forecast-band">±{row["Error (±°C)"]:.2f}°C ({row["Lower (°C)"]:.1f}–{row["Upper (°C)"]:.1f})</div>'
            f"</div></div>"
        )
    cards_html.append("</div>")
    st.markdown("".join(cards_html), unsafe_allow_html=True)

    recent_21 = weather_df.tail(21)
    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(
            x=recent_21["date"],
            y=recent_21["temperature"],
            name="Recent Actual",
            mode="lines+markers",
            line=dict(color="#60a5fa", width=2.2),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["Upper (°C)"],
            name="Upper Error Band",
            line=dict(width=0),
            showlegend=False,
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["Lower (°C)"],
            name="Validation Error Range",
            fill="tonexty",
            fillcolor="rgba(34, 211, 238, 0.2)",
            line=dict(width=0),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["Predicted (°C)"],
            name="7-Day Forecast",
            mode="lines+markers",
            line=dict(color="#22d3ee", width=2.8, dash="dash"),
        )
    )
    fig_fc.update_layout(
        title="Recent Actuals & 7-Day Forecast with Validation Error Band",
        yaxis_title="°C",
        **analysis.DARK_LAYOUT,
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    st.download_button(
        "Download 7-Day Forecast CSV",
        data=forecast_df.assign(date=forecast_df["date"].dt.strftime("%Y-%m-%d"))
        .to_csv(index=False)
        .encode("utf-8"),
        file_name="bengaluru_7day_forecast.csv",
        mime="text/csv",
    )

with tab_models:
    st.subheader("Model Comparison (2-Year Holdout Test Set)")

    summary_rows = []
    horizon_rows = []
    for name, res in metrics_data["results"].items():
        test_res = res["test"]
        row = {
            "Model": name,
            "Test MAE (°C)": test_res["overall_mae"],
            "Test RMSE (°C)": test_res["overall_rmse"],
        }
        for d in test_res["per_day"]:
            row[f"Day {d['day']} MAE"] = d["mae"]
            horizon_rows.append({"Model": name, "Forecast Day": f"Day {d['day']}", "MAE (°C)": d["mae"]})
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values("Test MAE (°C)")
    st.dataframe(summary_df, hide_index=True, use_container_width=True)

    horizon_df = pd.DataFrame(horizon_rows)
    fig_hor = go.Figure()
    for name in summary_df["Model"]:
        sub = horizon_df[horizon_df["Model"] == name]
        fig_hor.add_trace(
            go.Scatter(x=sub["Forecast Day"], y=sub["MAE (°C)"], name=name, mode="lines+markers")
        )
    fig_hor.update_layout(title="Test MAE by Forecast Horizon (Day 1 → Day 7)", yaxis_title="MAE (°C)", **analysis.DARK_LAYOUT)
    st.plotly_chart(fig_hor, use_container_width=True)

    c_act, c_res = st.columns(2)
    with c_act:
        fig_act = go.Figure()
        fig_act.add_trace(
            go.Scatter(
                x=test_preds["date"],
                y=test_preds["Actual Temperature"],
                name="Actual",
                line=dict(color="#f59e0b", width=1.8),
            )
        )
        fig_act.add_trace(
            go.Scatter(
                x=test_preds["date"],
                y=test_preds["Predicted Temperature"],
                name=f"Predicted ({metrics_data['best_ml_model']})",
                line=dict(color="#38bdf8", width=1.8),
            )
        )
        fig_act.update_layout(title="Test Set: Actual vs. Predicted (Day 1)", yaxis_title="°C", **analysis.DARK_LAYOUT)
        st.plotly_chart(fig_act, use_container_width=True)

    with c_res:
        colors = ["#34d399" if v >= 0 else "#f87171" for v in test_preds["Residual (°C)"]]
        fig_res = go.Figure(
            go.Bar(x=test_preds["date"], y=test_preds["Residual (°C)"], marker_color=colors, name="Residual")
        )
        fig_res.add_hline(y=0, line_color="#9ca3af")
        fig_res.update_layout(title="Test Set Residuals (Actual − Predicted)", yaxis_title="°C", **analysis.DARK_LAYOUT)
        st.plotly_chart(fig_res, use_container_width=True)
