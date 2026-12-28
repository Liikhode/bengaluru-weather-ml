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
from train import build_causal_features

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
STYLES_PATH = BASE_DIR / "assets" / "styles.css"
PLOTLY_CONFIG = {"displayModeBar": False}

st.set_page_config(
    page_title="BLR // WEATHER RADAR",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def load_css() -> str:
    """Load the external Brutalist HUD stylesheet once."""
    return STYLES_PATH.read_text(encoding="utf-8")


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


@st.cache_data
def get_pattern_figures(df: pd.DataFrame) -> list[tuple[go.Figure, str]]:
    """Precompute and cache all 6 pattern-analysis Plotly figures."""
    chart_fns = [
        analysis.long_term_trend,
        analysis.monthly_seasonal_averages,
        analysis.year_by_month_heatmap,
        analysis.rainfall_pattern,
        analysis.correlation_matrix,
        analysis.unusual_temp_days,
    ]
    return [fn(df) for fn in chart_fns]


def predict_next_7_days(
    bundle: dict, df: pd.DataFrame, model_name: str
) -> pd.DataFrame:
    """Predict t+1..t+7 using the shared causal feature builder from train.py."""
    recent, _ = build_causal_features(df.tail(60))
    feature_cols = bundle["feature_cols"]
    latest_raw_X = recent[feature_cols].iloc[[-1]]

    model = bundle["models"][model_name]
    model_X = bundle["scaler"].transform(latest_raw_X) if model_name in bundle["scaled_models"] else latest_raw_X
    preds = model.predict(model_X)[0]

    high_preds = None
    low_preds = None
    if "high_model" in bundle and "low_model" in bundle:
        scaled_X = bundle["scaler"].transform(latest_raw_X)
        high_preds = bundle["high_model"].predict(scaled_X)[0]
        low_preds = bundle["low_model"].predict(scaled_X)[0]

    anchor_date = recent["date"].iloc[-1]
    val_mae = bundle["val_mae_by_day"]

    rows = []
    for h, pred in enumerate(preds):
        d = anchor_date + pd.Timedelta(days=h + 1)
        err = float(val_mae[h])
        p = float(pred)
        hi = max(float(high_preds[h]) if high_preds is not None else p + err, p)
        lo = min(float(low_preds[h]) if low_preds is not None else p - err, p)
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
    t_min, t_max = 5.5, 14.5  # ~5:30 AM low, ~2:30 PM high

    norm = np.where(
        (hours >= t_min) & (hours <= t_max),
        0.5 - 0.5 * np.cos(np.pi * (hours - t_min) / (t_max - t_min)),
        0.5
        + 0.5
        * np.cos(
            np.pi
            * np.where(hours > t_max, hours - t_max, (24.0 - t_max) + hours)
            / (24.0 - (t_max - t_min))
        ),
    )

    span = max(high_c - low_c, 0.1)
    target_norm_mean = float(np.clip((mean_c - low_c) / span, 0.25, 0.75))
    gammas = np.linspace(0.55, 1.85, 27)
    gamma_means = np.mean(np.power(np.clip(norm, 0.0, 1.0)[None, :], gammas[:, None]), axis=1)
    best_gamma = float(gammas[int(np.argmin(np.abs(gamma_means - target_norm_mean)))])

    temps = low_c + span * np.power(np.clip(norm, 0.0, 1.0), best_gamma)
    labels = [f"{12 if h % 12 == 0 else int(h % 12)} {'AM' if h < 12 else 'PM'}" for h in hours]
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


# Inject cached stylesheet & load artifacts
st.markdown(f"<style>{load_css()}</style>", unsafe_allow_html=True)

bundle = load_bundle()
metrics_data = load_metrics()
test_preds = load_test_predictions()

model_choices = list(bundle["models"].keys())
default_idx = model_choices.index(bundle["best_model_name"])
if st.session_state.get("hud_model_select") not in model_choices:
    st.session_state["hud_model_select"] = model_choices[default_idx]

refresh_clicked = st.session_state.pop("_trigger_refresh", False)
if refresh_clicked:
    get_weather_data.clear()
    get_pattern_figures.clear()

weather_df, data_source = get_weather_data(refresh=refresh_clicked)
latest_row = weather_df.iloc[-1]
best_overall = metrics_data["best_overall"]
best_mae = metrics_data["results"][best_overall]["test"]["overall_mae"]

# Compute forecast once for the currently selected model
selected_model = st.session_state["hud_model_select"]
forecast_df = predict_next_7_days(bundle, weather_df, selected_model)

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
st.markdown(
    f'<div class="hud-ticker-wrap"><div class="hud-ticker">{"".join(ticker_items) * 2}</div></div>',
    unsafe_allow_html=True,
)

# Compact Inline HUD Control Strip
ctrl1, ctrl2, ctrl3 = st.columns([1.6, 1.0, 2.4])
with ctrl1:
    st.selectbox(
        "Forecast Model",
        options=model_choices,
        key="hud_model_select",
        label_visibility="collapsed",
    )
with ctrl2:
    if st.button("↻ Sync Live Open-Meteo", use_container_width=True):
        st.session_state["_trigger_refresh"] = True
        st.rerun()
with ctrl3:
    st.caption(
        f"ENGINE: **{selected_model.upper()}** · DATA: `{data_source}` · "
        f"`{latest_row['date'].strftime('%Y-%m-%d')}`"
    )

# Tabs
tab_overview, tab_patterns, tab_forecast, tab_models = st.tabs(
    ["Overview", "Patterns", "7-Day Forecast", "Model Comparison"]
)

with tab_overview:
    k1, k2, k3, k4 = st.columns([1, 1, 1, 1.35])
    k1.metric("Latest Recorded Temp", f"{latest_row['temperature']:.1f} °C", latest_row["date"].strftime("%Y-%m-%d"))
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
    st.plotly_chart(fig_ov, use_container_width=True, theme=None, config=PLOTLY_CONFIG)

with tab_patterns:
    st.subheader("15-YEAR WEATHER PATTERN ANALYSIS")
    cached_patterns = get_pattern_figures(weather_df)
    for idx in range(0, len(cached_patterns), 2):
        col_a, col_b = st.columns(2)
        for col, (fig, finding) in zip([col_a, col_b], cached_patterns[idx : idx + 2]):
            with col:
                st.plotly_chart(fig, use_container_width=True, theme=None, config=PLOTLY_CONFIG)
                st.markdown(
                    f'<div class="hud-finding"><span class="hud-finding-tag">FINDING //</span>{finding}</div>',
                    unsafe_allow_html=True,
                )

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

    day_options = [f"{r['day_label']} · {r['date'].strftime('%b %d')}" for _, r in forecast_df.iterrows()]
    if (
        "forecast_timeline_idx" not in st.session_state
        or st.session_state["forecast_timeline_idx"] >= len(day_options)
    ):
        st.session_state["forecast_timeline_idx"] = 0
    if st.session_state.get("forecast_timeline_day") not in day_options:
        st.session_state["forecast_timeline_day"] = day_options[st.session_state["forecast_timeline_idx"]]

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
            st.button(
                "▸ Active" if is_selected else "↓ Timeline",
                key=f"select_fc_day_{i}",
                on_click=_select_day_idx,
                args=(i,),
                type="primary" if is_selected else "secondary",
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
    st.plotly_chart(fig_hr, use_container_width=True, theme=None, config=PLOTLY_CONFIG)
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
        fig_fc.add_trace(
            go.Scatter(
                x=cmp_df["date"],
                y=cmp_df["Predicted (°C)"],
                name=f"{cmp_model} Forecast",
                mode="lines+markers",
                line=dict(color=compare_palette[idx % len(compare_palette)], width=2.4, dash="dot"),
            )
        )
        compare_table[f"{cmp_model} (°C)"] = cmp_df["Predicted (°C)"]

    fig_fc.update_layout(
        title="RECENT ACTUALS & 7-DAY FORECAST // LOW–HIGH RANGE",
        yaxis_title="°C",
        **analysis.DARK_LAYOUT,
    )
    st.plotly_chart(fig_fc, use_container_width=True, theme=None, config=PLOTLY_CONFIG)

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

    best_val_name = metrics_data["best_ml_model"]
    overall_res = metrics_data["results"][best_overall]["test"]
    val_win_res = metrics_data["results"][best_val_name]["test"]
    val_win_val = metrics_data["results"][best_val_name]["val"]
    st.markdown(
        f'<div class="hud-winner">'
        f'<div>'
        f'<div class="hud-winner-title">VERDICT // HOLDOUT BENCHMARK</div>'
        f'<div class="hud-winner-body">'
        f'<strong>{best_overall}</strong> leads overall Test MAE (<strong>{overall_res["overall_mae"]:.3f} °C</strong>), '
        f'while <strong>{best_val_name}</strong> leads Validation MAE (<strong>{val_win_val["overall_mae"]:.3f} °C</strong>), '
        f'Day 1 Test MAE (<strong>{val_win_res["per_day"][0]["mae"]:.3f} °C</strong>), '
        f'and overall Test RMSE (<strong>{val_win_res["overall_rmse"]:.3f} °C</strong>).'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )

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
        fig_hor.add_trace(go.Scatter(x=sub["Forecast Day"], y=sub["MAE (°C)"], name=name, mode="lines+markers"))
    fig_hor.update_layout(
        title="TEST MAE BY FORECAST HORIZON (DAY 1 → DAY 7)",
        yaxis_title="MAE (°C)",
        **analysis.DARK_LAYOUT,
    )
    st.plotly_chart(fig_hor, use_container_width=True, theme=None, config=PLOTLY_CONFIG)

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
        st.plotly_chart(fig_act, use_container_width=True, theme=None, config=PLOTLY_CONFIG)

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
        st.plotly_chart(fig_res, use_container_width=True, theme=None, config=PLOTLY_CONFIG)

# Compact Zero-Leakage Architecture Footer Strip
splits_info = metrics_data["splits"]
st.markdown(
    f'<div class="hud-footer">'
    f'<span><strong>BLR //</strong> 15Y Open-Meteo · {len(bundle["feature_cols"])} Causal Features · Zero Future Leakage</span>'
    f'<span>SPLIT: <strong>{splits_info["train"]:,}</strong> Train / <strong>{splits_info["val"]:,}</strong> Val / <strong>{splits_info["test"]:,}</strong> Test</span>'
    f'</div>',
    unsafe_allow_html=True,
)
