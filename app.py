import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import analysis
from data import DATA_PATH, load_or_fetch_weather

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="BLR // WEATHER RADAR",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Brutalist Radar / Flight-Deck HUD CSS:
# - Obsidian #05070a canvas with subtle drifting radar grid backdrop
# - Hidden default Streamlit chrome for full-bleed HUD presence
# - Kinetic horizontal marquee ticker (pauses on hover)
# - Animated conic-gradient radar sweep dial
# - Aggressive spring-slam card entrances + 3D perspective hover tilt
# - NumberFlow-style per-digit vertical wheel reels
# - Strict prefers-reduced-motion compliance
st.markdown(
    """
    <style>
    :root, html, body {
        color-scheme: dark;
        scroll-behavior: smooth;
    }

    /* Strip default Streamlit chrome */
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    #MainMenu,
    footer {
        display: none !important;
    }

    .stApp {
        background-color: #05070a !important;
        color: #e2e8f0;
        font-family: 'JetBrains Mono', 'IBM Plex Mono', Consolas, 'SFMono-Regular', Menlo, monospace;
        overflow-x: hidden;
    }

    /* Subtle drifting atmospheric radar grid backdrop */
    .stApp::before {
        content: "";
        position: fixed;
        inset: -64px;
        pointer-events: none;
        z-index: 0;
        background-image:
            linear-gradient(rgba(198, 255, 0, 0.035) 1px, transparent 1px),
            linear-gradient(90deg, rgba(198, 255, 0, 0.035) 1px, transparent 1px);
        background-size: 48px 48px;
        animation: gridDrift 28s linear infinite;
    }
    .block-container {
        position: relative;
        z-index: 1;
        padding-top: 1.1rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1440px !important;
    }

    /* Keep Plotly plot/legend dark without covering stacked SVG layers */
    .js-plotly-plot .plotly .bglayer rect.bg,
    .js-plotly-plot .plotly .legend rect.bg {
        fill: #0a0e14 !important;
    }
    .js-plotly-plot .plotly .legend rect.bg {
        stroke: #1e293b !important;
    }
    [data-testid="stRadio"] label,
    [data-testid="stRadio"] p {
        color: #e2e8f0 !important;
        font-family: inherit !important;
        font-size: 12px !important;
        letter-spacing: 0.06em;
    }

    /* Brutalist HUD Hero Banner */
    .hud-hero {
        position: relative;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 20px;
        background: linear-gradient(125deg, #070b10 0%, #0b1118 65%, #0e1612 100%);
        border: 1px solid #1e293b;
        border-left: 4px solid #c6ff00;
        border-radius: 2px;
        padding: 18px 24px;
        margin-bottom: 0;
        overflow: hidden;
        animation: hudPanIn 0.55s cubic-bezier(0.16, 1.28, 0.3, 1) both;
    }
    .hud-hero::after {
        content: "";
        position: absolute;
        inset: 0;
        background: repeating-linear-gradient(
            0deg,
            transparent,
            transparent 3px,
            rgba(198, 255, 0, 0.015) 4px
        );
        pointer-events: none;
    }
    .hud-station {
        font-size: 11px;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: #c6ff00;
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 6px;
    }
    .hud-pulse {
        display: inline-block;
        width: 8px;
        height: 8px;
        background: #c6ff00;
        box-shadow: 0 0 12px #c6ff00;
        animation: radarPulse 1.6s ease-in-out infinite;
    }
    .hud-title {
        font-size: clamp(1.7rem, 3.2vw, 2.75rem);
        font-weight: 800;
        letter-spacing: -0.04em;
        line-height: 1.02;
        color: #f8fafc;
        text-transform: uppercase;
        margin: 0;
    }
    .hud-sub {
        font-size: 12px;
        color: #94a3b8;
        margin-top: 6px;
        letter-spacing: 0.04em;
    }

    /* Fixed clockwise radar sweep dial with leading-edge beam & pulsing blips */
    .radar-dial {
        flex-shrink: 0;
        width: 88px;
        height: 88px;
        border-radius: 50%;
        border: 1px solid rgba(198, 255, 0, 0.5);
        position: relative;
        background:
            radial-gradient(circle, transparent 28%, rgba(198, 255, 0, 0.2) 29%, transparent 30%),
            radial-gradient(circle, transparent 58%, rgba(198, 255, 0, 0.2) 59%, transparent 60%),
            linear-gradient(rgba(198, 255, 0, 0.16) 1px, transparent 1px) center / 100% 1px no-repeat,
            linear-gradient(90deg, rgba(198, 255, 0, 0.16) 1px, transparent 1px) center / 1px 100% no-repeat,
            #05070a;
        overflow: hidden;
        box-shadow: 0 0 26px rgba(198, 255, 0, 0.1), inset 0 0 18px rgba(198, 255, 0, 0.08);
    }
    .radar-dial::before {
        content: "";
        position: absolute;
        inset: 0;
        border-radius: 50%;
        /* Fade trails BEHIND the leading bright beam at 72deg for accurate clockwise sweep */
        background: conic-gradient(
            from 0deg,
            transparent 0deg,
            rgba(198, 255, 0, 0.04) 22deg,
            rgba(198, 255, 0, 0.18) 54deg,
            rgba(198, 255, 0, 0.42) 69.5deg,
            rgba(198, 255, 0, 0.96) 71deg,
            transparent 72deg
        );
        animation: radarSweep 3.2s linear infinite;
    }
    .radar-dial::after {
        content: "";
        position: absolute;
        top: 50%;
        left: 50%;
        width: 6px;
        height: 6px;
        border-radius: 50%;
        transform: translate(-50%, -50%);
        background: #c6ff00;
        box-shadow: 0 0 10px #c6ff00;
        z-index: 3;
    }
    .radar-blip {
        position: absolute;
        width: 5px;
        height: 5px;
        border-radius: 50%;
        background: #c6ff00;
        box-shadow: 0 0 8px #c6ff00;
        z-index: 2;
        animation: blipPing 3.2s ease-out infinite;
    }
    .radar-blip.b1 { top: 26%; left: 66%; animation-delay: 0.2s; }
    .radar-blip.b2 { top: 68%; left: 32%; animation-delay: 1.8s; }

    /* Smooth animated dropdowns (BaseWeb popovers & listboxes) */
    [data-baseweb="select"] > div {
        transition: border-color 0.22s ease, box-shadow 0.22s ease !important;
        border-radius: 2px !important;
    }
    [data-baseweb="select"] > div:hover {
        border-color: rgba(198, 255, 0, 0.55) !important;
    }
    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"] {
        border-radius: 2px !important;
        animation: dropdownReveal 0.24s cubic-bezier(0.22, 1, 0.36, 1) both !important;
        transform-origin: top center !important;
    }
    [role="option"] {
        transition: background-color 0.16s ease, color 0.16s ease, padding-left 0.16s ease !important;
    }
    [role="option"]:hover {
        padding-left: 18px !important;
    }

    /* Smooth horizontal kinetic marquee ticker */
    .hud-ticker-wrap {
        border: 1px solid #1e293b;
        border-top: none;
        background: #0a0e14;
        overflow: hidden;
        white-space: nowrap;
        margin-bottom: 14px;
        padding: 7px 0;
    }
    .hud-ticker {
        display: inline-block;
        animation: tickerPan 34s linear infinite;
        will-change: transform;
    }
    .hud-ticker-wrap:hover .hud-ticker {
        animation-play-state: paused;
    }
    .ticker-item {
        display: inline-block;
        font-size: 11px;
        letter-spacing: 0.1em;
        color: #94a3b8;
        margin-right: 36px;
        text-transform: uppercase;
    }
    .ticker-val {
        color: #c6ff00;
        font-weight: 700;
    }
    .ticker-amber {
        color: #ff9f0a;
        font-weight: 700;
    }
    .ticker-cyan {
        color: #00e5ff;
        font-weight: 700;
    }

    /* Brutalist sharp KPI metric boxes */
    [data-testid="stMetric"] {
        background: #0a0e14;
        border: 1px solid #1e293b;
        border-top: 2px solid #334155;
        border-radius: 2px;
        padding: 14px 16px;
        transition: transform 0.2s cubic-bezier(0.16, 1.35, 0.3, 1), border-color 0.2s ease, box-shadow 0.2s ease;
        animation: hudSlam 0.5s cubic-bezier(0.16, 1.35, 0.3, 1) both;
    }
    [data-testid="stMetric"]:hover {
        transform: perspective(700px) translateY(-3px) scale(1.025);
        border-top-color: #c6ff00;
        border-color: rgba(198, 255, 0, 0.55);
        box-shadow: 0 10px 28px rgba(198, 255, 0, 0.08);
    }
    [data-testid="stMetricLabel"] p {
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 10px !important;
        color: #94a3b8 !important;
    }
    [data-testid="stMetricValue"] {
        font-size: clamp(1.25rem, 1.6vw, 1.85rem);
        font-weight: 800;
        color: #f8fafc;
        white-space: nowrap;
        letter-spacing: -0.02em;
    }

    /* Sharp HUD tabs */
    [role="tablist"] {
        gap: 4px;
        border-bottom: 1px solid #1e293b;
        margin-bottom: 12px;
    }
    [role="tab"] {
        background: transparent;
        border: 1px solid transparent;
        border-bottom: none;
        border-radius: 2px 2px 0 0;
        padding: 9px 16px;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 11px;
        font-weight: 700;
        transition: color 0.18s ease, background 0.18s ease, border-color 0.18s ease;
    }
    [role="tab"]:hover {
        color: #e2e8f0;
        background: rgba(198, 255, 0, 0.05);
    }
    [role="tab"][aria-selected="true"] {
        color: #c6ff00 !important;
        background: #0a0e14;
        border-color: #1e293b;
        border-top: 2px solid #c6ff00;
    }

    /* Sharp buttons & inputs */
    .stButton > button, .stDownloadButton > button {
        border-radius: 2px !important;
        border: 1px solid #334155 !important;
        background: #0a0e14 !important;
        color: #e2e8f0 !important;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-size: 11px !important;
        font-weight: 700 !important;
        transition: border-color 0.18s ease, color 0.18s ease, transform 0.18s ease !important;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #c6ff00 !important;
        color: #c6ff00 !important;
        transform: translateY(-1px);
    }

    /* 7-Day Forecast Flight-Deck Strip (spring-slam + 3D perspective hover tilt) */
    .forecast-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(128px, 1fr));
        gap: 10px;
        margin: 14px 0 22px 0;
        perspective: 1100px;
    }
    .forecast-card {
        position: relative;
        background: #0a0e14;
        border: 1px solid #1e293b;
        border-radius: 2px;
        padding: 13px 10px;
        text-align: center;
        transform-style: preserve-3d;
        transform-origin: center;
        transition:
            transform 0.28s cubic-bezier(0.16, 1.35, 0.3, 1),
            border-color 0.2s ease,
            box-shadow 0.24s ease;
        animation: hudSlam 0.56s cubic-bezier(0.16, 1.35, 0.3, 1) both;
    }
    .forecast-card::before,
    .forecast-card::after {
        content: "";
        position: absolute;
        width: 9px;
        height: 9px;
        border-color: #334155;
        border-style: solid;
        transition: border-color 0.2s ease;
    }
    .forecast-card::before {
        top: -1px;
        left: -1px;
        border-width: 2px 0 0 2px;
    }
    .forecast-card::after {
        bottom: -1px;
        right: -1px;
        border-width: 0 2px 2px 0;
    }
    .forecast-card:hover {
        transform: perspective(900px) rotateX(4deg) rotateY(-4deg) translateZ(14px) scale(1.045);
        border-color: #c6ff00;
        box-shadow: 0 14px 32px rgba(198, 255, 0, 0.14);
        z-index: 4;
    }
    .forecast-card:hover::before,
    .forecast-card:hover::after {
        border-color: #c6ff00;
    }
    .forecast-card.selected {
        border: 1px solid #c6ff00;
        background: linear-gradient(165deg, #0c1410 0%, #0a0e14 65%);
        box-shadow: 0 0 24px rgba(198, 255, 0, 0.16), inset 0 0 18px rgba(198, 255, 0, 0.06);
    }
    .forecast-card.selected::before,
    .forecast-card.selected::after {
        border-color: #c6ff00;
    }
    .forecast-badge-subtle {
        display: inline-block;
        font-size: 9px;
        font-weight: 700;
        letter-spacing: 0.14em;
        color: #c6ff00;
        border: 1px solid rgba(198, 255, 0, 0.45);
        background: rgba(198, 255, 0, 0.08);
        padding: 1px 7px;
        margin-bottom: 5px;
    }
    .forecast-inner {
        background: rgba(5, 7, 10, 0.85);
        border: 1px solid #16202e;
        border-radius: 0px;
        padding: 10px 7px;
        margin-top: 8px;
    }
    .forecast-badge {
        display: inline-block;
        font-size: 9px;
        font-weight: 800;
        letter-spacing: 0.14em;
        color: #05070a;
        background: #c6ff00;
        border-radius: 0px;
        padding: 2px 8px;
        margin-bottom: 5px;
    }
    .forecast-day {
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #f8fafc;
    }
    .forecast-date {
        font-size: 10px;
        letter-spacing: 0.06em;
        color: #64748b;
    }
    .forecast-sublabel {
        font-size: 9px;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #64748b;
        margin-bottom: 2px;
    }

    /* NumberFlow-style per-digit vertical wheel */
    .forecast-temp {
        display: inline-flex;
        align-items: baseline;
        justify-content: center;
        font-variant-numeric: tabular-nums;
        font-size: 26px;
        font-weight: 800;
        color: #c6ff00;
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
        animation: nfDigitSlide 0.8s cubic-bezier(0.16, 1.25, 0.3, 1) var(--digit-delay, 0ms) both;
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
        font-size: 13px;
        font-weight: 700;
        margin-left: 2px;
        color: #94a3b8;
    }

    .comfort-pill {
        display: inline-block;
        font-size: 9px;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        border-radius: 0px;
        padding: 2px 7px;
        margin-top: 5px;
    }
    .comfort-cool {
        color: #00e5ff;
        border: 1px solid rgba(0, 229, 255, 0.45);
        background: rgba(0, 229, 255, 0.08);
    }
    .comfort-pleasant {
        color: #c6ff00;
        border: 1px solid rgba(198, 255, 0, 0.45);
        background: rgba(198, 255, 0, 0.08);
    }
    .comfort-warm {
        color: #ff9f0a;
        border: 1px solid rgba(255, 159, 10, 0.5);
        background: rgba(255, 159, 10, 0.1);
    }

    .forecast-hl {
        font-size: 11px;
        font-weight: 700;
        color: #f1f5f9;
        margin-top: 6px;
        letter-spacing: 0.02em;
    }
    .forecast-band {
        font-size: 9px;
        color: #64748b;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-top: 5px;
    }
    .error-bar-track {
        position: relative;
        height: 4px;
        background: #16202e;
        margin-top: 6px;
        overflow: visible;
    }
    .error-bar-fill {
        position: absolute;
        top: 0;
        height: 100%;
        background: linear-gradient(90deg, #00e5ff, #c6ff00, #ff9f0a);
    }
    .error-bar-dot {
        position: absolute;
        top: -3px;
        width: 3px;
        height: 10px;
        transform: translateX(-50%);
        background: #f8fafc;
        box-shadow: 0 0 8px #c6ff00;
    }

    /* Skeleton loader */
    .skeleton-card {
        background: #0a0e14;
        border: 1px solid #1e293b;
        padding: 13px 10px;
    }
    .skeleton-inner {
        border: 1px solid #16202e;
        padding: 10px 7px;
        margin-top: 8px;
    }
    .skeleton-line {
        height: 10px;
        background: linear-gradient(90deg, #0f172a 25%, #1e293b 50%, #0f172a 75%);
        background-size: 200% 100%;
        animation: shimmer 1.2s infinite;
    }

    /* Keyframes */
    @keyframes gridDrift {
        0%   { transform: translate(0, 0); }
        100% { transform: translate(48px, 48px); }
    }
    @keyframes radarSweep {
        0%   { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    @keyframes radarPulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50%      { opacity: 0.35; transform: scale(0.75); }
    }
    @keyframes tickerPan {
        0%   { transform: translateX(0%); }
        100% { transform: translateX(-50%); }
    }
    @keyframes hudPanIn {
        from { opacity: 0; transform: translateX(-18px); }
        to   { opacity: 1; transform: translateX(0); }
    }
    @keyframes hudSlam {
        0%   { opacity: 0; transform: translateY(22px) scale(0.92); }
        70%  { opacity: 1; transform: translateY(-3px) scale(1.015); }
        100% { opacity: 1; transform: translateY(0) scale(1); }
    }
    @keyframes nfDigitSlide {
        from { transform: translateY(calc(-1 * var(--start-digit, 0) * 1.15em)); }
        to   { transform: translateY(calc(-1 * var(--digit, 0) * 1.15em)); }
    }
    @keyframes shimmer {
        0%   { background-position: 200% 0; }
        100% { background-position: -200% 0; }
    }

    @keyframes blipPing {
        0%   { opacity: 0; transform: scale(0.5); }
        18%  { opacity: 1; transform: scale(1.25); }
        70%  { opacity: 0.25; transform: scale(1); }
        100% { opacity: 0; transform: scale(0.8); }
    }
    @keyframes dropdownReveal {
        from { opacity: 0; transform: translateY(-6px) scaleY(0.95); }
        to   { opacity: 1; transform: translateY(0) scaleY(1); }
    }
    @media (prefers-reduced-motion: reduce) {
        .stApp::before,
        .radar-dial::before,
        .radar-blip,
        .hud-pulse,
        .hud-hero,
        .hud-ticker,
        .forecast-card,
        .nf-digit-reel,
        [data-baseweb="popover"],
        [data-baseweb="menu"],
        [role="listbox"],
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
    recent = df.tail(60).copy().reset_index(drop=True)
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


def build_hourly_timeline(low_c: float, mean_c: float, high_c: float) -> pd.DataFrame:
    """Build an estimated 24-hour diurnal curve anchored to predicted Low, Mean, and High."""
    hours = np.arange(24, dtype=float)
    t_min = 5.5   # ~5:30 AM coolest point
    t_max = 14.5  # ~2:30 PM warmest point

    norm = np.zeros_like(hours)
    for idx, h in enumerate(hours):
        if t_min <= h <= t_max:
            # Warming phase (9 hours): smooth half-sine ramp from 0 -> 1
            frac = (h - t_min) / (t_max - t_min)
            norm[idx] = 0.5 - 0.5 * np.cos(np.pi * frac)
        else:
            # Cooling phase (15 hours): smooth cosine decay from 1 -> 0
            elapsed = h - t_max if h > t_max else (24.0 - t_max) + h
            frac = elapsed / (24.0 - (t_max - t_min))
            norm[idx] = 0.5 + 0.5 * np.cos(np.pi * frac)

    # Gently tune curve shape so 24h average aligns closely with predicted Daily Mean
    span = max(high_c - low_c, 0.1)
    target_norm_mean = float(np.clip((mean_c - low_c) / span, 0.25, 0.75))
    best_gamma = 1.0
    best_err = 999.0
    for gamma in np.linspace(0.55, 1.85, 27):
        err = abs(float(np.mean(np.power(np.clip(norm, 0.0, 1.0), gamma))) - target_norm_mean)
        if err < best_err:
            best_err = err
            best_gamma = float(gamma)

    temps = low_c + span * np.power(np.clip(norm, 0.0, 1.0), best_gamma)
    labels = [
        f"{12 if h % 12 == 0 else int(h % 12)} {'AM' if h < 12 else 'PM'}"
        for h in hours
    ]
    return pd.DataFrame({"hour": hours.astype(int), "label": labels, "temp": np.round(temps, 1)})


def get_comfort_pill(temp: float) -> tuple[str, str]:
    """Return comfort label and CSS class for a predicted temperature."""
    if temp < 22.0:
        return "COOL", "comfort-cool"
    if temp <= 23.0:
        return "PLEASANT", "comfort-pleasant"
    return "WARM", "comfort-warm"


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
            '<div class="skeleton-line" style="width:70%;height:8px;margin:0 auto;"></div>'
            '<div class="skeleton-inner">'
            '<div class="skeleton-line" style="width:65%;height:24px;margin:0 auto 10px auto;"></div>'
            '<div class="skeleton-line" style="width:85%;height:8px;margin:0 auto 8px auto;"></div>'
            '<div class="skeleton-line" style="width:100%;height:4px;margin:0 auto;"></div>'
            "</div></div>"
        )
    cards.append("</div>")
    return "".join(cards)


# Load artifacts
bundle = load_bundle()
metrics_data = load_metrics()
test_preds = load_test_predictions()

# Prepare state for data refresh skeleton
model_choices = list(bundle["models"].keys())
default_idx = model_choices.index(bundle["best_model_name"])
selected_model = st.session_state.get("hud_model_select", model_choices[default_idx])

refresh_clicked = st.session_state.get("_trigger_refresh", False)
if refresh_clicked:
    get_weather_data.clear()
    st.session_state["_trigger_refresh"] = False

weather_df, data_source = get_weather_data(refresh=refresh_clicked)
forecast_df = predict_next_7_days(bundle, weather_df, selected_model)
latest_row = weather_df.iloc[-1]
best_overall = metrics_data["best_overall"]
best_mae = metrics_data["results"][best_overall]["test"]["overall_mae"]

# Hero Banner
signal_label = "LIVE SYNC" if data_source == "live" else "ARCHIVE CSV"
st.markdown(
    f"""
    <div class="hud-hero">
      <div>
        <div class="hud-station">
          <span class="hud-pulse"></span>
          <span>BLR // 12.9716°N 77.5946°E // ALT 920M // SIGNAL: {signal_label}</span>
        </div>
        <h1 class="hud-title">Bengaluru Weather Radar</h1>
        <div class="hud-sub">
          15-YEAR TELEMETRY ARCHIVE ({weather_df['date'].min().strftime('%Y-%m-%d')} → {weather_df['date'].max().strftime('%Y-%m-%d')})
          · {len(weather_df):,} DAILY RECORDS · ZERO-LEAKAGE 7-DAY FORECAST
        </div>
      </div>
      <div class="radar-dial" aria-hidden="true">
        <span class="radar-blip b1"></span>
        <span class="radar-blip b2"></span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Kinetic Horizontal Marquee Ticker
ticker_items = [
    f'<span class="ticker-item">LATEST <span class="ticker-val">{latest_row["temperature"]:.1f}°C</span> ({latest_row["date"].strftime("%Y-%m-%d")})</span>',
    f'<span class="ticker-item">TOMORROW MEAN <span class="ticker-val">{forecast_df["Predicted (°C)"].iloc[0]:.1f}°C</span></span>',
    f'<span class="ticker-item">SWING <span class="ticker-cyan">{forecast_df["Low (°C)"].iloc[0]:.1f}°</span>–<span class="ticker-amber">{forecast_df["High (°C)"].iloc[0]:.1f}°C</span></span>',
    f'<span class="ticker-item">HUMIDITY <span class="ticker-cyan">{latest_row["humidity"]:.0f}%</span></span>',
    f'<span class="ticker-item">WIND <span class="ticker-val">{latest_row["wind_speed"]:.1f} KM/H</span></span>',
    f'<span class="ticker-item">PRESSURE <span class="ticker-val">{latest_row.get("pressure", 912.0):.1f} HPA</span></span>',
    f'<span class="ticker-item">15Y RECORD <span class="ticker-cyan">{weather_df["temperature"].min():.1f}°C</span> / <span class="ticker-amber">{weather_df["temperature"].max():.1f}°C</span></span>',
    f'<span class="ticker-item">BEST MODEL <span class="ticker-val">{best_overall.upper()} ({best_mae:.3f}°C MAE)</span></span>',
]
ticker_html = "".join(ticker_items) * 2
st.markdown(
    f'<div class="hud-ticker-wrap"><div class="hud-ticker">{ticker_html}</div></div>',
    unsafe_allow_html=True,
)

# Compact Inline HUD Control Strip
ctrl1, ctrl2, ctrl3 = st.columns([1.8, 1.0, 2.2])
with ctrl1:
    selected_model = st.selectbox(
        "Forecast Model",
        options=model_choices,
        index=default_idx,
        key="hud_model_select",
        label_visibility="collapsed",
    )
    forecast_df = predict_next_7_days(bundle, weather_df, selected_model)
with ctrl2:
    if st.button("↻ Sync Live Open-Meteo", use_container_width=True):
        st.session_state["_trigger_refresh"] = True
        st.rerun()
with ctrl3:
    st.caption(
        f"ACTIVE ENGINE: **{selected_model.upper()}** · SOURCE: `{data_source}` · "
        f"CHECKPOINT: `{latest_row['date'].strftime('%Y-%m-%d')}`"
    )

# Tabs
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
        st.subheader("CURRENT & HISTORICAL TEMPERATURE RANGE")
    with c_win:
        window = st.radio(
            "Range",
            options=["90D", "1Y", "All 15Y"],
            index=0,
            horizontal=True,
            label_visibility="collapsed",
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
            line=dict(color="rgba(255, 159, 10, 0.35)", width=1),
            showlegend=False,
        )
    )
    fig_ov.add_trace(
        go.Scatter(
            x=view_df["date"],
            y=view_df["min_temperature"],
            name="Min–Max Range",
            fill="tonexty",
            fillcolor="rgba(198, 255, 0, 0.10)",
            line=dict(color="rgba(0, 229, 255, 0.35)", width=1),
        )
    )
    fig_ov.add_trace(
        go.Scatter(
            x=view_df["date"],
            y=view_df["temperature"],
            name="Mean Temp",
            line=dict(color="#c6ff00", width=2.4),
        )
    )
    fig_ov.update_layout(yaxis_title="°C", **analysis.DARK_LAYOUT)
    st.plotly_chart(fig_ov, use_container_width=True, theme=None)

with tab_patterns:
    st.subheader("15-YEAR WEATHER PATTERN ANALYSIS")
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
        st.subheader(f"7-DAY TELEMETRY FORECAST // {selected_model.upper()}")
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
        "Headlines show the **24-hour Daily Mean** (cool nights + warm afternoons, lower than midday phone readings). "
        "**Low – High** is the predicted overnight-to-afternoon swing; **ERROR ±MAE** is the validation uncertainty."
    )

    global_min = float(forecast_df["Low (°C)"].min())
    global_max = float(forecast_df["High (°C)"].max())
    span = max(global_max - global_min, 0.5)

    day_options = [
        f"{row['day_label']} · {row['date'].strftime('%b %d')}"
        for _, row in forecast_df.iterrows()
    ]
    if (
        "forecast_timeline_idx" not in st.session_state
        or st.session_state["forecast_timeline_idx"] >= len(day_options)
    ):
        st.session_state["forecast_timeline_idx"] = 0
    if st.session_state.get("forecast_timeline_day") not in day_options:
        st.session_state["forecast_timeline_day"] = day_options[
            st.session_state["forecast_timeline_idx"]
        ]

    def _select_day_idx(idx: int) -> None:
        st.session_state["forecast_timeline_idx"] = idx
        st.session_state["forecast_timeline_day"] = day_options[idx]
        st.session_state["_scroll_to_timeline"] = True

    def _sync_from_radio() -> None:
        st.session_state["forecast_timeline_idx"] = day_options.index(
            st.session_state["forecast_timeline_day"]
        )

    day_idx = int(st.session_state["forecast_timeline_idx"])

    card_cols = st.columns(7, gap="small")
    for i, row in forecast_df.iterrows():
        is_tomorrow = i == 0
        is_selected = i == day_idx
        cls = "forecast-card selected" if is_selected else "forecast-card"
        if is_tomorrow and is_selected:
            badge = '<div class="forecast-badge">TOMORROW</div>'
        elif is_tomorrow:
            badge = '<div class="forecast-badge-subtle">TOMORROW</div>'
        else:
            badge = ""
        delay = i * 55
        comfort_label, comfort_cls = get_comfort_pill(row["Predicted (°C)"])
        temp_html = render_numberflow_temp(row["Predicted (°C)"], base_delay_ms=delay)
        left_pct = max(0.0, ((row["Low (°C)"] - global_min) / span) * 100.0)
        width_pct = max(8.0, ((row["High (°C)"] - row["Low (°C)"]) / span) * 100.0)
        dot_pct = min(100.0, max(0.0, ((row["Predicted (°C)"] - global_min) / span) * 100.0))

        with card_cols[i]:
            st.markdown(
                f'<div class="{cls}" style="animation-delay:{delay}ms;margin-bottom:6px;">'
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
                f"</div></div>",
                unsafe_allow_html=True,
            )
            btn_label = "● Active" if is_selected else "Inspect"
            st.button(
                btn_label,
                key=f"select_fc_day_{i}",
                on_click=_select_day_idx,
                args=(i,),
                use_container_width=True,
            )

    # Day-specific Estimated Hourly Temperature Timeline
    st.markdown(
        '<div id="timeline-section" style="scroll-margin-top: 16px;"></div>'
        '<hr style="border:none;border-top:1px solid #1e293b;margin:14px 0 18px 0;" />',
        unsafe_allow_html=True,
    )
    if st.session_state.pop("_scroll_to_timeline", False):
        components.html(
            """
            <script>
            setTimeout(() => {
              const target = window.parent.document.getElementById("timeline-section");
              if (target) {
                const reduce = window.parent.matchMedia("(prefers-reduced-motion: reduce)").matches;
                target.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
              }
            }, 120);
            </script>
            """,
            height=0,
        )
    selected_day_label = st.radio(
        "Inspect Day Timeline",
        options=day_options,
        horizontal=True,
        key="forecast_timeline_day",
        on_change=_sync_from_radio,
    )
    day_row = forecast_df.iloc[day_idx]

    tm1, tm2, tm3 = st.columns(3)
    tm1.metric("Predicted Low (~5:30 AM)", f"{day_row['Low (°C)']:.1f} °C")
    tm2.metric("Predicted Daily Mean", f"{day_row['Predicted (°C)']:.1f} °C")
    tm3.metric("Predicted High (~2:30 PM)", f"{day_row['High (°C)']:.1f} °C")

    hourly_df = build_hourly_timeline(
        float(day_row["Low (°C)"]),
        float(day_row["Predicted (°C)"]),
        float(day_row["High (°C)"]),
    )
    fig_hr = go.Figure()
    fig_hr.add_trace(
        go.Scatter(
            x=hourly_df["label"],
            y=hourly_df["temp"],
            name="Estimated Temp",
            mode="lines+markers",
            line=dict(color="#c6ff00", width=2.8, shape="spline"),
            marker=dict(size=6, color="#c6ff00"),
            fill="tozeroy",
            fillcolor="rgba(198, 255, 0, 0.08)",
            hovertemplate="%{x}: <b>%{y:.1f} °C</b><extra></extra>",
        )
    )
    lo_pt = hourly_df.loc[hourly_df["temp"].idxmin()]
    hi_pt = hourly_df.loc[hourly_df["temp"].idxmax()]
    fig_hr.add_trace(
        go.Scatter(
            x=[lo_pt["label"]],
            y=[lo_pt["temp"]],
            name=f"Low ({lo_pt['temp']:.1f}°C)",
            mode="markers+text",
            text=[f"LOW {lo_pt['temp']:.1f}°"],
            textposition="bottom center",
            marker=dict(size=10, color="#00e5ff", line=dict(color="#05070a", width=1.5)),
            textfont=dict(color="#00e5ff", size=11),
        )
    )
    fig_hr.add_trace(
        go.Scatter(
            x=[hi_pt["label"]],
            y=[hi_pt["temp"]],
            name=f"High ({hi_pt['temp']:.1f}°C)",
            mode="markers+text",
            text=[f"HIGH {hi_pt['temp']:.1f}°"],
            textposition="top center",
            marker=dict(size=10, color="#ff9f0a", line=dict(color="#05070a", width=1.5)),
            textfont=dict(color="#ff9f0a", size=11),
        )
    )
    fig_hr.add_hline(
        y=float(day_row["Predicted (°C)"]),
        line_dash="dot",
        line_color="rgba(148, 163, 184, 0.45)",
        annotation_text=f"Mean {day_row['Predicted (°C)']:.1f}°C",
        annotation_font_color="#94a3b8",
    )
    fig_hr.update_layout(
        title=f"ESTIMATED HOURLY CURVE // {selected_day_label.upper()} (FROM MODEL LOW / MEAN / HIGH)",
        yaxis_title="°C",
        xaxis_title="Local Time (IST)",
        yaxis=dict(
            range=[float(day_row["Low (°C)"]) - 1.5, float(day_row["High (°C)"]) + 1.5],
            gridcolor="#16202e",
            linecolor="#334155",
            zerolinecolor="#334155",
        ),
        **{k: v for k, v in analysis.DARK_LAYOUT.items() if k != "yaxis"},
    )
    st.plotly_chart(fig_hr, use_container_width=True, theme=None)
    st.caption(
        "Estimated hourly timeline synthesized from the daily model's predicted Low (~5:30 AM), Mean, and High (~2:30 PM) — not direct hourly API readings."
    )
    st.markdown("---")

    recent_21 = weather_df.tail(21)
    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(
            x=recent_21["date"],
            y=recent_21["temperature"],
            name="Recent Actual Mean",
            mode="lines+markers",
            line=dict(color="#00e5ff", width=2.2),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["High (°C)"],
            name="Predicted High",
            line=dict(color="rgba(255, 159, 10, 0.75)", width=1.4, dash="dot"),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["Low (°C)"],
            name="Predicted Low–High Range",
            fill="tonexty",
            fillcolor="rgba(198, 255, 0, 0.12)",
            line=dict(color="rgba(0, 229, 255, 0.75)", width=1.4, dash="dot"),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["Predicted (°C)"],
            name=f"{selected_model} Mean",
            mode="lines+markers",
            line=dict(color="#c6ff00", width=2.8, dash="dash"),
        )
    )

    compare_palette = ["#ff9f0a", "#ff3b30", "#a78bfa", "#38bdf8"]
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
        title="RECENT ACTUALS & 7-DAY FORECAST // LOW–HIGH RANGE",
        yaxis_title="°C",
        **analysis.DARK_LAYOUT,
    )
    st.plotly_chart(fig_fc, use_container_width=True, theme=None)

    if compare_models:
        st.caption("SIDE-BY-SIDE MODEL COMPARISON")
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
    st.subheader("MODEL COMPARISON // 2-YEAR HOLDOUT TEST SET")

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
    fig_hor.update_layout(
        title="TEST MAE BY FORECAST HORIZON (DAY 1 → DAY 7)",
        yaxis_title="MAE (°C)",
        **analysis.DARK_LAYOUT,
    )
    st.plotly_chart(fig_hor, use_container_width=True, theme=None)

    c_act, c_res = st.columns(2)
    with c_act:
        fig_act = go.Figure()
        fig_act.add_trace(
            go.Scatter(
                x=test_preds["date"],
                y=test_preds["Actual Temperature"],
                name="Actual",
                line=dict(color="#ff9f0a", width=1.8),
            )
        )
        fig_act.add_trace(
            go.Scatter(
                x=test_preds["date"],
                y=test_preds["Predicted Temperature"],
                name=f"Predicted ({metrics_data['best_ml_model']})",
                line=dict(color="#c6ff00", width=1.8),
            )
        )
        fig_act.update_layout(
            title="TEST SET: ACTUAL VS. PREDICTED (DAY 1)",
            yaxis_title="°C",
            **analysis.DARK_LAYOUT,
        )
        st.plotly_chart(fig_act, use_container_width=True, theme=None)

    with c_res:
        colors = ["#c6ff00" if v >= 0 else "#ff3b30" for v in test_preds["Residual (°C)"]]
        fig_res = go.Figure(
            go.Bar(x=test_preds["date"], y=test_preds["Residual (°C)"], marker_color=colors, name="Residual")
        )
        fig_res.add_hline(y=0, line_color="#64748b")
        fig_res.update_layout(
            title="TEST SET RESIDUALS (ACTUAL − PREDICTED)",
            yaxis_title="°C",
            **analysis.DARK_LAYOUT,
        )
        st.plotly_chart(fig_res, use_container_width=True, theme=None)
