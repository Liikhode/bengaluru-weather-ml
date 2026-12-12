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
# NumberFlow-style per-digit wheel reels, comfort pills, mini error range bar,
# skeleton shimmer, hover grow, and prefers-reduced-motion.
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

    /* Keep Plotly plot/legend backgrounds dark without covering stacked SVG layers */
    .js-plotly-plot .plotly .bglayer rect.bg,
    .js-plotly-plot .plotly .legend rect.bg {
        fill: #111827 !important;
    }
    .js-plotly-plot .plotly .legend rect.bg {
        stroke: #1f2937 !important;
    }
    [data-testid="stRadio"] label,
    [data-testid="stRadio"] p {
        color: #e5e7eb !important;
    }
    .forecast-sublabel {
        font-size: 9px;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #6b7280;
        margin-bottom: 2px;
    }
    .forecast-hl {
        font-size: 12px;
        font-weight: 600;
        color: #e5e7eb;
        margin-top: 6px;
    }

    [role="tablist"] {
        gap: 6px;
        border-bottom: 1px solid #1f2937;
    }
    [role="tab"] {
        background-color: transparent;
        border-radius: 10px 10px 0 0;
        padding: 8px 14px;
        color: #9ca3af;
        transition: color 0.18s ease, background-color 0.18s ease;
    }
    [role="tab"]:hover {
        color: #f3f4f6;
        background-color: rgba(31, 41, 55, 0.5);
    }
    [role="tab"][aria-selected="true"] {
        color: #38bdf8;
        background-color: rgba(17, 24, 39, 0.85);
    }

    [data-testid="stMetricValue"] {
        font-size: clamp(1.2rem, 1.55vw, 1.75rem);
        white-space: nowrap;
    }

    .forecast-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
        gap: 10px;
        margin: 12px 0 20px 0;
    }
    .forecast-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 16px;
        padding: 12px 10px;
        text-align: center;
        transform-origin: center;
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
        animation: cardEnter 0.48s cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .forecast-card:hover {
        transform: scale(1.04);
        border-color: #38bdf8;
        box-shadow: 0 8px 24px rgba(56, 189, 248, 0.18);
    }
    .forecast-card.tomorrow {
        border: 1.5px solid #22d3ee;
        background: linear-gradient(160deg, #0f172a 0%, #111827 100%);
        box-shadow: 0 0 24px rgba(34, 211, 238, 0.2), inset 0 0 12px rgba(34, 211, 238, 0.06);
    }
    .forecast-inner {
        background: rgba(11, 15, 25, 0.65);
        border: 1px solid rgba(31, 41, 55, 0.8);
        border-radius: 10px;
        padding: 10px 8px;
        margin-top: 8px;
    }
    .forecast-badge {
        display: inline-block;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #0b0f19;
        background: #22d3ee;
        border-radius: 999px;
        padding: 2px 9px;
        margin-bottom: 5px;
    }
    .forecast-day {
        font-size: 13px;
        font-weight: 600;
        color: #f3f4f6;
    }
    .forecast-date {
        font-size: 11px;
        color: #9ca3af;
    }

    /* NumberFlow-style per-digit vertical wheel */
    .forecast-temp {
        display: inline-flex;
        align-items: baseline;
        justify-content: center;
        font-variant-numeric: tabular-nums;
        font-size: 26px;
        font-weight: 700;
        color: #38bdf8;
        line-height: 1.15;
    }
    .nf-digit-mask {
        display: inline-block;
        height: 1.15em;
        line-height: 1.15em;
        overflow: hidden;
        vertical-align: bottom;
        -webkit-mask-image: linear-gradient(to bottom, transparent 0%, #000 14%, #000 86%, transparent 100%);
        mask-image: linear-gradient(to bottom, transparent 0%, #000 14%, #000 86%, transparent 100%);
    }
    .nf-digit-reel {
        display: flex;
        flex-direction: column;
        transform: translateY(calc(-1 * var(--digit, 0) * 1.15em));
        animation: nfDigitSlide 0.75s cubic-bezier(0.22, 1, 0.36, 1) var(--digit-delay, 0ms) both;
        will-change: transform;
    }
    .nf-digit-reel span {
        display: block;
        height: 1.15em;
        line-height: 1.15em;
    }
    .nf-sep, .nf-unit {
        display: inline-block;
        line-height: 1.15em;
    }
    .nf-unit {
        font-size: 16px;
        font-weight: 600;
        margin-left: 2px;
        color: #7dd3fc;
    }

    /* Comfort pills */
    .comfort-pill {
        display: inline-block;
        font-size: 10px;
        font-weight: 600;
        letter-spacing: 0.03em;
        border-radius: 999px;
        padding: 2px 8px;
        margin-top: 6px;
    }
    .comfort-cool {
        background: rgba(56, 189, 248, 0.14);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.35);
    }
    .comfort-pleasant {
        background: rgba(52, 211, 153, 0.14);
        color: #6ee7b7;
        border: 1px solid rgba(52, 211, 153, 0.35);
    }
    .comfort-warm {
        background: rgba(251, 191, 36, 0.14);
        color: #fcd34d;
        border: 1px solid rgba(251, 191, 36, 0.35);
    }

    .forecast-band {
        font-size: 11px;
        color: #9ca3af;
        margin-top: 6px;
    }

    /* Mini error range bar */
    .error-bar-track {
        position: relative;
        height: 6px;
        background: #1f2937;
        border-radius: 999px;
        margin: 8px 4px 2px 4px;
        overflow: hidden;
    }
    .error-bar-fill {
        position: absolute;
        top: 0;
        bottom: 0;
        background: linear-gradient(90deg, rgba(56, 189, 248, 0.45), rgba(34, 211, 238, 0.85));
        border-radius: 999px;
    }
    .error-bar-dot {
        position: absolute;
        top: 50%;
        width: 6px;
        height: 6px;
        background: #f8fafc;
        border-radius: 50%;
        transform: translate(-50%, -50%);
        box-shadow: 0 0 4px rgba(255, 255, 255, 0.7);
    }

    /* Skeleton shimmer */
    .skeleton-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 16px;
        padding: 14px;
    }
    .skeleton-inner {
        background: rgba(11, 15, 25, 0.55);
        border-radius: 10px;
        padding: 12px 10px;
        margin-top: 10px;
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
    @keyframes nfDigitSlide {
        from { transform: translateY(calc(-1 * var(--start-digit, 0) * 1.15em)); }
        to   { transform: translateY(calc(-1 * var(--digit, 0) * 1.15em)); }
    }
    @keyframes shimmer {
        0% { background-position: 200% 0; }
        100% { background-position: -200% 0; }
    }

    @media (prefers-reduced-motion: reduce) {
        .forecast-card,
        .nf-digit-reel,
        [data-testid="stMetric"],
        .skeleton-line {
            animation: none !important;
            transition: none !important;
        }
        .forecast-card:hover,
        [data-testid="stMetric"]:hover {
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

    # Predict Daily High (max_temperature) and Daily Low (min_temperature) if available
    high_preds = None
    low_preds = None
    if "high_model" in bundle and "low_model" in bundle:
        scaled_latest_X = bundle["scaler"].transform(recent[feature_cols].iloc[[-1]])
        high_preds = bundle["high_model"].predict(scaled_latest_X)[0]
        low_preds = bundle["low_model"].predict(scaled_latest_X)[0]

    rows = []
    for h in range(len(preds)):
        d = anchor_date + pd.Timedelta(days=h + 1)
        err = float(val_mae[h])
        p = float(preds[h])
        hi = float(high_preds[h]) if high_preds is not None else p + err
        lo = float(low_preds[h]) if low_preds is not None else p - err
        # Ensure sensible Low <= Mean <= High ordering
        lo = min(lo, p)
        hi = max(hi, p)
        rows.append(
            {
                "date": d,
                "day_label": "Tomorrow" if h == 0 else d.strftime("%a"),
                "Predicted (°C)": round(p, 2),
                "Low (°C)": round(lo, 1),
                "High (°C)": round(hi, 1),
                "Lower (°C)": round(p - err, 2),
                "Upper (°C)": round(p + err, 2),
                "Error (±°C)": round(err, 2),
            }
        )
    return pd.DataFrame(rows)


def get_comfort_pill(temp: float) -> tuple[str, str]:
    """Return comfort label and CSS class for a predicted temperature."""
    if temp < 22.0:
        return "Cool", "comfort-cool"
    if temp <= 23.0:
        return "Pleasant", "comfort-pleasant"
    return "Warm", "comfort-warm"


def render_numberflow_temp(temp: float, base_delay_ms: int = 0) -> str:
    """Render a NumberFlow-style per-digit vertical wheel temperature readout."""
    digits_spans = "".join(f"<span>{d}</span>" for d in range(10))
    parts = ['<div class="forecast-temp">']
    for idx, ch in enumerate(f"{temp:.1f}"):
        if ch.isdigit():
            digit = int(ch)
            start_digit = 9 if digit == 0 else 0
            delay_ms = base_delay_ms + idx * 55
            parts.append(
                '<span class="nf-digit-mask">'
                f'<span class="nf-digit-reel" style="--digit:{digit};--start-digit:{start_digit};--digit-delay:{delay_ms}ms;">'
                f"{digits_spans}"
                "</span></span>"
            )
        else:
            parts.append(f'<span class="nf-sep">{ch}</span>')
    parts.append('<span class="nf-unit">°C</span></div>')
    return "".join(parts)


def render_skeleton_cards(count: int = 7) -> str:
    """Render a 7-card skeleton shimmer grid while refreshing live weather data."""
    cards = ['<div class="forecast-grid">']
    for _ in range(count):
        cards.append(
            '<div class="skeleton-card">'
            '<div class="skeleton-line" style="width:55%;margin:0 auto 6px auto;"></div>'
            '<div class="skeleton-line" style="width:70%;height:10px;margin:0 auto;"></div>'
            '<div class="skeleton-inner">'
            '<div class="skeleton-line" style="width:65%;height:24px;margin:0 auto 10px auto;"></div>'
            '<div class="skeleton-line" style="width:85%;height:10px;margin:0 auto 8px auto;"></div>'
            '<div class="skeleton-line" style="width:100%;height:6px;margin:0 auto;"></div>'
            "</div></div>"
        )
    cards.append("</div>")
    return "".join(cards)


# Load artifacts
bundle = load_bundle()
metrics_data = load_metrics()
test_preds = load_test_predictions()

# Sidebar controls
st.sidebar.header("Data & Model Controls")
refresh_clicked = st.sidebar.button("Refresh Live Open-Meteo Data", use_container_width=True)
skeleton_slot = st.empty()
if refresh_clicked:
    get_weather_data.clear()
    skeleton_slot.markdown(render_skeleton_cards(), unsafe_allow_html=True)

weather_df, data_source = get_weather_data(refresh=refresh_clicked)
skeleton_slot.empty()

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
    k1, k2, k3, k4 = st.columns([1, 1, 1, 1.35])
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
    st.plotly_chart(fig_ov, use_container_width=True, theme=None)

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
                st.plotly_chart(fig, use_container_width=True, theme=None)
                st.info(finding)

with tab_forecast:
    c_fc_hdr, c_fc_cmp = st.columns([1.5, 1.5])
    with c_fc_hdr:
        st.subheader(f"7-Day Temperature Forecast ({selected_model})")
    with c_fc_cmp:
        other_models = [m for m in model_choices if m != selected_model]
        compare_models = st.multiselect(
            "Compare with Model",
            options=other_models,
            default=[],
            key="forecast_compare_models",
            help="Overlay additional saved models on the 7-day forecast chart.",
        )

    st.caption(
        "Card headlines show the **24-hour Daily Mean** (cool nights + warm afternoons, lower than midday phone readings). "
        "The **Low – High** range is the predicted overnight-to-afternoon swing; **Error ±MAE** is the model's validation uncertainty."
    )

    global_min = float(forecast_df["Low (°C)"].min())
    global_max = float(forecast_df["High (°C)"].max())
    span = max(global_max - global_min, 0.5)

    cards_html = ['<div class="forecast-grid">']
    for i, row in forecast_df.iterrows():
        is_tomorrow = i == 0
        cls = "forecast-card tomorrow" if is_tomorrow else "forecast-card"
        badge = '<div class="forecast-badge">TOMORROW</div>' if is_tomorrow else ""
        delay = i * 65
        comfort_label, comfort_cls = get_comfort_pill(row["Predicted (°C)"])
        temp_html = render_numberflow_temp(row["Predicted (°C)"], base_delay_ms=delay)
        left_pct = max(0.0, ((row["Low (°C)"] - global_min) / span) * 100.0)
        width_pct = max(8.0, ((row["High (°C)"] - row["Low (°C)"]) / span) * 100.0)
        dot_pct = min(100.0, max(0.0, ((row["Predicted (°C)"] - global_min) / span) * 100.0))

        cards_html.append(
            f'<div class="{cls}" style="animation-delay:{delay}ms;">'
            f"{badge}"
            f'<div class="forecast-day">{row["day_label"]}</div>'
            f'<div class="forecast-date">{row["date"].strftime("%b %d, %Y")}</div>'
            f'<div class="forecast-inner">'
            f'<div class="forecast-sublabel">Daily Mean</div>'
            f"{temp_html}"
            f'<span class="comfort-pill {comfort_cls}">{comfort_label}</span>'
            f'<div class="forecast-hl">{row["Low (°C)"]:.1f}° – {row["High (°C)"]:.1f}°C</div>'
            f'<div class="error-bar-track" title="Predicted Low–High: {row["Low (°C)"]:.1f}–{row["High (°C)"]:.1f} °C">'
            f'<div class="error-bar-fill" style="left:{left_pct:.1f}%;width:{width_pct:.1f}%;"></div>'
            f'<div class="error-bar-dot" style="left:{dot_pct:.1f}%;"></div>'
            f"</div>"
            f'<div class="forecast-band">Error ±{row["Error (±°C)"]:.2f}°C</div>'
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
            name="Recent Actual Mean",
            mode="lines+markers",
            line=dict(color="#60a5fa", width=2.2),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["High (°C)"],
            name="Predicted High",
            line=dict(color="rgba(245, 158, 11, 0.7)", width=1.2, dash="dot"),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["Low (°C)"],
            name="Predicted Low–High Range",
            fill="tonexty",
            fillcolor="rgba(245, 158, 11, 0.14)",
            line=dict(color="rgba(96, 165, 250, 0.7)", width=1.2, dash="dot"),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["Predicted (°C)"],
            name=f"{selected_model} Mean",
            mode="lines+markers",
            line=dict(color="#22d3ee", width=2.8, dash="dash"),
        )
    )

    compare_palette = ["#f59e0b", "#a78bfa", "#34d399", "#fb7185"]
    compare_table = pd.DataFrame(
        {
            "Date": forecast_df["date"].dt.strftime("%Y-%m-%d"),
            "Day": forecast_df["day_label"],
            f"{selected_model} (°C)": forecast_df["Predicted (°C)"],
        }
    )
    for idx, cmp_model in enumerate(compare_models):
        cmp_df = predict_next_7_days(bundle, weather_df, cmp_model)
        color = compare_palette[idx % len(compare_palette)]
        fig_fc.add_trace(
            go.Scatter(
                x=cmp_df["date"],
                y=cmp_df["Predicted (°C)"],
                name=f"{cmp_model} Forecast",
                mode="lines+markers",
                line=dict(color=color, width=2.4, dash="dot"),
            )
        )
        compare_table[f"{cmp_model} (°C)"] = cmp_df["Predicted (°C)"]

    fig_fc.update_layout(
        title="Recent Actuals & 7-Day Forecast with Predicted Low–High Range",
        yaxis_title="°C",
        **analysis.DARK_LAYOUT,
    )
    st.plotly_chart(fig_fc, use_container_width=True, theme=None)

    if compare_models:
        st.caption("Side-by-Side Model Forecast Comparison")
        st.dataframe(compare_table, hide_index=True, use_container_width=True)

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
    st.plotly_chart(fig_hor, use_container_width=True, theme=None)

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
        st.plotly_chart(fig_act, use_container_width=True, theme=None)

    with c_res:
        colors = ["#34d399" if v >= 0 else "#f87171" for v in test_preds["Residual (°C)"]]
        fig_res = go.Figure(
            go.Bar(x=test_preds["date"], y=test_preds["Residual (°C)"], marker_color=colors, name="Residual")
        )
        fig_res.add_hline(y=0, line_color="#9ca3af")
        fig_res.update_layout(title="Test Set Residuals (Actual − Predicted)", yaxis_title="°C", **analysis.DARK_LAYOUT)
        st.plotly_chart(fig_res, use_container_width=True, theme=None)
