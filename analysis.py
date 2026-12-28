import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

DARK_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#05070a",
    plot_bgcolor="#0a0e14",
    font=dict(color="#e2e8f0", family="Consolas, 'SFMono-Regular', Menlo, monospace"),
    hovermode="x unified",
    hoverlabel=dict(
        bgcolor="#0a0e14",
        bordercolor="#c6ff00",
        font=dict(color="#f8fafc", family="Consolas, 'SFMono-Regular', Menlo, monospace", size=11),
    ),
    legend=dict(
        bgcolor="#0a0e14",
        bordercolor="#1e293b",
        borderwidth=1,
        font=dict(color="#e2e8f0", size=11),
    ),
    xaxis=dict(gridcolor="#16202e", linecolor="#334155", zerolinecolor="#334155"),
    yaxis=dict(gridcolor="#16202e", linecolor="#334155", zerolinecolor="#334155"),
    margin=dict(l=44, r=20, t=48, b=40),
)

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [c.strip() for c in out.columns]
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values("date").reset_index(drop=True)


def long_term_trend(df: pd.DataFrame) -> tuple[go.Figure, str]:
    """Long-term daily temperature with 365-day rolling mean and linear trend."""
    data = _prep(df)
    data["rolling_365"] = data["temperature"].rolling(365, min_periods=90).mean()

    x_days = (data["date"] - data["date"].iloc[0]).dt.days.to_numpy(dtype=float)
    slope_per_day, intercept = np.polyfit(x_days, data["temperature"].to_numpy(dtype=float), 1)
    data["trend"] = intercept + slope_per_day * x_days
    change_per_decade = slope_per_day * 3652.5

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["date"],
            y=data["temperature"],
            name="Daily Mean",
            mode="lines",
            line=dict(color="rgba(96,165,250,0.28)", width=1),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data["date"],
            y=data["rolling_365"],
            name="365-Day Mean",
            mode="lines",
            line=dict(color="#22d3ee", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data["date"],
            y=data["trend"],
            name="Linear Trend",
            mode="lines",
            line=dict(color="#f59e0b", width=2, dash="dash"),
        )
    )
    fig.update_layout(title="Long-Term Temperature Trend (15 Years)", yaxis_title="°C", **DARK_LAYOUT)

    direction = "warming" if change_per_decade > 0 else "cooling"
    finding = (
        f"Bengaluru shows a {direction} trend of {change_per_decade:+.2f} °C per decade "
        f"(overall 15-year mean: {data['temperature'].mean():.1f} °C)."
    )
    return fig, finding


def monthly_seasonal_averages(df: pd.DataFrame) -> tuple[go.Figure, str]:
    """Monthly average mean, min, and max temperatures."""
    data = _prep(df)
    data["month_num"] = data["date"].dt.month
    data["month_name"] = data["date"].dt.strftime("%b")

    monthly = (
        data.groupby(["month_num", "month_name"], as_index=False)[
            ["min_temperature", "temperature", "max_temperature"]
        ]
        .mean()
        .sort_values("month_num")
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly["month_name"],
            y=monthly["max_temperature"],
            name="Avg Max",
            line=dict(color="#f59e0b", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["month_name"],
            y=monthly["temperature"],
            name="Avg Mean",
            line=dict(color="#22d3ee", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["month_name"],
            y=monthly["min_temperature"],
            name="Avg Min",
            line=dict(color="#60a5fa", width=2),
        )
    )
    fig.update_layout(title="Monthly & Seasonal Temperature Averages", yaxis_title="°C", **DARK_LAYOUT)

    hottest = monthly.loc[monthly["temperature"].idxmax()]
    coolest = monthly.loc[monthly["temperature"].idxmin()]
    finding = (
        f"{hottest['month_name']} is the warmest month ({hottest['temperature']:.1f} °C avg), "
        f"while {coolest['month_name']} is the coolest ({coolest['temperature']:.1f} °C avg)."
    )
    return fig, finding


def year_by_month_heatmap(df: pd.DataFrame) -> tuple[go.Figure, str]:
    """Year-by-month mean temperature heatmap."""
    data = _prep(df)
    data["year"] = data["date"].dt.year
    data["month_name"] = data["date"].dt.strftime("%b")

    pivot = data.pivot_table(index="year", columns="month_name", values="temperature", aggfunc="mean")
    pivot = pivot.reindex(columns=[m for m in MONTH_ORDER if m in pivot.columns])

    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="Turbo",
        labels=dict(x="Month", y="Year", color="Temp (°C)"),
        title="Year-by-Month Mean Temperature Heatmap",
    )
    fig.update_layout(**DARK_LAYOUT)

    stacked = pivot.stack()
    peak_year, peak_month = stacked.idxmax()
    peak_val = float(stacked.max())
    finding = f"The warmest month on record was {peak_month} {peak_year} at {peak_val:.1f} °C."
    return fig, finding


def rainfall_pattern(df: pd.DataFrame) -> tuple[go.Figure, str]:
    """Monthly average rainfall pattern across the year."""
    data = _prep(df)
    data["month_num"] = data["date"].dt.month
    data["month_name"] = data["date"].dt.strftime("%b")

    yearly_monthly = (
        data.assign(year=data["date"].dt.year)
        .groupby(["year", "month_num", "month_name"], as_index=False)["rainfall"]
        .sum()
    )
    avg_monthly = (
        yearly_monthly.groupby(["month_num", "month_name"], as_index=False)["rainfall"]
        .mean()
        .sort_values("month_num")
    )

    fig = px.bar(
        avg_monthly,
        x="month_name",
        y="rainfall",
        title="Average Monthly Rainfall Pattern",
        labels={"month_name": "Month", "rainfall": "Avg Rainfall (mm)"},
        color="rainfall",
        color_continuous_scale="Blues",
    )
    fig.update_layout(coloraxis_showscale=False, **DARK_LAYOUT)

    wettest = avg_monthly.loc[avg_monthly["rainfall"].idxmax()]
    total_annual = avg_monthly["rainfall"].sum()
    monsoon_share = (
        avg_monthly[avg_monthly["month_num"].isin([6, 7, 8, 9, 10])]["rainfall"].sum()
        / total_annual
        * 100
        if total_annual > 0
        else 0.0
    )
    finding = (
        f"{wettest['month_name']} is the wettest month ({wettest['rainfall']:.0f} mm avg); "
        f"June–October accounts for {monsoon_share:.0f}% of annual rainfall ({total_annual:.0f} mm/yr)."
    )
    return fig, finding


def correlation_matrix(df: pd.DataFrame) -> tuple[go.Figure, str]:
    """Correlation heatmap across weather variables."""
    data = _prep(df)
    cols = [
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
        if c in data.columns
    ]
    corr = data[cols].corr().round(2)

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Weather Variable Correlation Matrix",
    )
    fig.update_layout(**DARK_LAYOUT)

    non_temp = corr["temperature"].drop(
        labels=[c for c in ["temperature", "max_temperature", "min_temperature"] if c in corr.index]
    )
    strongest_col = non_temp.abs().idxmax()
    strongest_val = float(non_temp[strongest_col])
    finding = (
        f"Among non-temperature variables, {strongest_col.replace('_', ' ')} has the strongest "
        f"correlation with daily mean temperature (r = {strongest_val:+.2f})."
    )
    return fig, finding


def unusual_temp_days(df: pd.DataFrame) -> tuple[go.Figure, str]:
    """Identify unusually hot or cold days relative to day-of-year normal."""
    data = _prep(df)
    data["doy"] = data["date"].dt.day_of_year
    normal = data.groupby("doy")["temperature"].transform("mean")
    data["anomaly"] = data["temperature"] - normal

    threshold = 2.0 * float(data["anomaly"].std())
    hot = data[data["anomaly"] >= threshold]
    cold = data[data["anomaly"] <= -threshold]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["date"],
            y=data["anomaly"],
            name="Daily Anomaly",
            mode="lines",
            line=dict(color="rgba(156,163,175,0.45)", width=1),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hot["date"],
            y=hot["anomaly"],
            name=f"Unusually Hot (>= +{threshold:.1f}°C)",
            mode="markers",
            marker=dict(color="#f87171", size=6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cold["date"],
            y=cold["anomaly"],
            name=f"Unusually Cold (<= -{threshold:.1f}°C)",
            mode="markers",
            marker=dict(color="#38bdf8", size=6),
        )
    )
    fig.add_hline(y=0, line_dash="dot", line_color="#6b7280")
    fig.update_layout(
        title="Unusual Hot & Cold Days (vs. Day-of-Year Normal)",
        yaxis_title="Anomaly (°C)",
        **DARK_LAYOUT,
    )

    hottest_day = data.loc[data["anomaly"].idxmax()]
    coldest_day = data.loc[data["anomaly"].idxmin()]
    finding = (
        f"Found {len(hot)} unusually hot and {len(cold)} unusually cold days (±{threshold:.1f} °C); "
        f"extremes were {hottest_day['anomaly']:+.1f} °C on {hottest_day['date'].strftime('%Y-%m-%d')} "
        f"and {coldest_day['anomaly']:+.1f} °C on {coldest_day['date'].strftime('%Y-%m-%d')}."
    )
    return fig, finding
