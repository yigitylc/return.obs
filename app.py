"""
Return Observations Analysis - Streamlit App

Analyzes return distributions, volatility (Rolling/EWMA), z-scores,
and consecutive periods without large drops for selected tickers.
"""

import warnings
warnings.filterwarnings("ignore")

import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import datetime as dt
from dateutil.relativedelta import relativedelta
import yfinance as yf
import streamlit as st

# -----------------------
# Page Config
# -----------------------
st.set_page_config(
    page_title="Return Observations",
    page_icon="",
    layout="wide",
)

st.title("Return Observations Analysis")
st.markdown("Analyze return distributions, volatility, z-scores, and streak metrics.")

# -----------------------
# Helpers
# -----------------------
def parse_tickers(raw: str) -> list:
    """Parse comma/space/semicolon separated tickers."""
    toks = re.split(r"[,\s;]+", (raw or "").strip().upper())
    return [t for t in toks if t]


def fetch_adj_close(tickers: list, start, end) -> pd.DataFrame:
    """Fetch adjusted close prices from Yahoo Finance."""
    if not tickers:
        return pd.DataFrame()
    df = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=False)
    if df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        if "Adj Close" in df.columns.get_level_values(0):
            px = df["Adj Close"].copy()
        else:
            px = df.xs("Adj Close", axis=1, level=0)
    else:
        if "Adj Close" in df.columns:
            px = df[["Adj Close"]].copy()
            col = tickers[0] if isinstance(tickers, (list, tuple)) and tickers else str(tickers).upper()
            px.columns = [col]
        else:
            return pd.DataFrame()

    try:
        px.index = px.index.tz_localize(None)
    except Exception:
        pass
    return px.dropna(how="all").sort_index(axis=1)


def resample_prices_to_freq(prices: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Resample prices to the selected frequency."""
    if freq == "Daily":
        return prices.asfreq("B").ffill()
    elif freq == "Weekly":
        return prices.resample("W-FRI").last()
    elif freq == "Monthly":
        return prices.resample("M").last()
    raise ValueError("Unsupported frequency.")


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute percentage returns."""
    return prices.pct_change().dropna()


def periods_per_year(freq: str) -> int:
    """Return number of periods per year for annualization."""
    return {"Daily": 252, "Weekly": 52, "Monthly": 12}[freq]


# --- Volatility estimators & z-scores ---
def rolling_sigma(ret_s: pd.Series, window: int = 20, center_mean: bool = True):
    """Compute rolling standard deviation and z-scores."""
    r = ret_s.dropna()
    mu = r.rolling(window).mean() if center_mean else 0.0
    sig = r.rolling(window).std(ddof=1)
    z = (r - mu) / sig
    return sig, z


def ewma_sigma(ret_s: pd.Series, lam: float = 0.94, center_mean: bool = False):
    """Compute EWMA volatility and z-scores."""
    r = ret_s.dropna()
    x = r - r.ewm(alpha=(1 - lam), adjust=False).mean() if center_mean else r
    sig = x.ewm(alpha=(1 - lam), adjust=False).std(bias=False)
    z = x / sig
    return sig, z


def zpanel_kpis(z: pd.Series, sig: pd.Series, freq: str, est_label: str) -> pd.DataFrame:
    """Generate volatility and z-score KPIs."""
    if z is None or z.empty or sig is None or sig.dropna().empty:
        return pd.DataFrame({"Value": [np.nan]}, index=["No z/sigma available"])
    per = periods_per_year(freq)
    last_sig = float(sig.dropna().iloc[-1])
    ann_sig = last_sig * np.sqrt(per)
    cur_z = float(z.dropna().iloc[-1]) if not z.dropna().empty else np.nan
    kpis = {
        "Estimator": est_label,
        "Last sigma (per-period, %)": last_sig * 100,
        "Last sigma (annualized, %)": ann_sig * 100,
        "Current z": cur_z,
        "Exceed |z|>1 (count)": int((z.abs() > 1).sum()),
        "Exceed |z|>2 (count)": int((z.abs() > 2).sum()),
        "Exceed |z|>3 (count)": int((z.abs() > 3).sum()),
    }
    return pd.DataFrame(kpis, index=["Vol/Z KPIs"]).T


# --- Returns bar chart ---
def make_returns_chart(returns_1d: pd.Series, title_prefix: str) -> go.Figure:
    """Create returns bar chart with mean/sigma reference lines."""
    if returns_1d.empty:
        return go.Figure(layout=dict(title=f"No data to display for {title_prefix}."))

    mu = returns_1d.mean()
    sigma = returns_1d.std(ddof=1)
    x, y = returns_1d.index, returns_1d.values * 100.0

    fig = go.Figure()
    fig.add_bar(x=x, y=y, name="Return (%)")

    levels = [
        ("Mean", mu),
        ("+1s", mu + sigma),
        ("-1s", mu - sigma),
        ("+2s", mu + 2 * sigma),
        ("-2s", mu - 2 * sigma),
        ("+3s", mu + 3 * sigma),
        ("-3s", mu - 3 * sigma),
    ]
    x0, x1 = x.min(), x.max()
    for label, lvl in levels:
        fig.add_shape(
            type="line",
            x0=x0,
            x1=x1,
            y0=lvl * 100.0,
            y1=lvl * 100.0,
            line=dict(width=1, dash="dash"),
        )
        fig.add_annotation(
            x=x1,
            y=lvl * 100.0,
            xanchor="left",
            yanchor="middle",
            text=f"{label}: {lvl * 100:.2f}%",
            showarrow=False,
            font=dict(size=10),
            bgcolor="rgba(255,255,255,0.6)",
        )
    fig.add_shape(type="line", x0=x0, x1=x1, y0=0, y1=0, line=dict(width=1))
    fig.update_layout(
        title=title_prefix,
        bargap=0.1,
        showlegend=False,
        hovermode="x unified",
        margin=dict(l=50, r=30, t=60, b=40),
        yaxis_title="Return (%)",
        xaxis_title="Date",
    )
    return fig


# --- Streak logic (no <= -X% drops) ---
def streak_series_and_mean(returns_1d: pd.Series, threshold_pct: float):
    """Calculate consecutive periods without a drop <= -threshold%."""
    if returns_1d.empty:
        return pd.Series(dtype=int), 0.0, 0
    thr = -abs(threshold_pct) / 100.0
    drop = returns_1d <= thr
    g = drop.cumsum()
    streak = (~drop).astype(int).groupby(g).cumsum()
    run_lengths = (~drop).astype(int).groupby(g).sum()
    run_lengths = run_lengths[run_lengths > 0]
    mean_run = float(run_lengths.mean()) if not run_lengths.empty else 0.0
    current_streak = int(streak.iloc[-1]) if not streak.empty else 0
    return streak, mean_run, current_streak


def make_streak_chart(
    streak: pd.Series,
    mean_run: float,
    ticker: str,
    freq: str,
    threshold_pct: float,
    current_streak: int,
) -> go.Figure:
    """Create streak chart showing consecutive periods without large drops."""
    if streak.empty:
        return go.Figure(layout=dict(title="No streak data."))
    x, y = streak.index, streak.values
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name=f"Periods Since <= -{threshold_pct:.1f}% Drop",
        )
    )
    x0, x1 = x.min(), x.max()
    fig.add_shape(
        type="line",
        x0=x0,
        x1=x1,
        y0=mean_run,
        y1=mean_run,
        line=dict(width=2, dash="dash"),
    )
    fig.add_annotation(
        x=x1,
        y=mean_run,
        xanchor="left",
        yanchor="middle",
        text=f"Mean run: {mean_run:.0f}",
        showarrow=False,
        font=dict(size=10),
        bgcolor="rgba(255,255,255,0.6)",
    )
    fig.update_layout(
        title=f"{ticker} - Consecutive {freq} Periods Without <= -{threshold_pct:.1f}% Drop (Current: {current_streak})",
        hovermode="x unified",
        margin=dict(l=50, r=30, t=60, b=40),
        yaxis_title="Consecutive Periods",
        xaxis_title="Date",
        showlegend=False,
    )
    return fig


# --- Z-score chart ---
def make_z_chart(z: pd.Series, est_label: str) -> go.Figure:
    """Create z-score chart with reference lines."""
    if z is None or z.empty:
        return go.Figure(layout=dict(title="Z-score panel - insufficient data"))
    x, y = z.index, z.values
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="z-score"))
    x0, x1 = x.min(), x.max()
    for level in [0, 1, -1, 2, -2, 3, -3]:
        fig.add_shape(
            type="line",
            x0=x0,
            x1=x1,
            y0=level,
            y1=level,
            line=dict(width=1, dash="dash"),
        )
        fig.add_annotation(
            x=x1,
            y=level,
            xanchor="left",
            yanchor="middle",
            text=f"{level:+.0f}s" if level != 0 else "0",
            showarrow=False,
            font=dict(size=10),
            bgcolor="rgba(255,255,255,0.6)",
        )
    fig.update_layout(
        title=f"Standardized Returns (z) - {est_label}",
        hovermode="x unified",
        margin=dict(l=50, r=30, t=60, b=40),
        yaxis_title="z",
        xaxis_title="Date",
        showlegend=False,
    )
    return fig


# -----------------------
# Sidebar Inputs
# -----------------------
st.sidebar.header("Parameters")

default_end = dt.date.today()
default_start = default_end - relativedelta(years=3)

tickers_input = st.sidebar.text_input("Tickers (comma/space separated)", value="SPY")
freq = st.sidebar.selectbox("Frequency", ["Daily", "Weekly", "Monthly"], index=0)
start_date = st.sidebar.date_input("Start Date", value=default_start)
end_date = st.sidebar.date_input("End Date", value=default_end)

st.sidebar.markdown("---")
st.sidebar.subheader("Streak Analysis")
threshold_pct = st.sidebar.slider("Drop Threshold (%)", min_value=0.5, max_value=5.0, value=2.0, step=0.1)

st.sidebar.markdown("---")
st.sidebar.subheader("Volatility Estimator")
estimator = st.sidebar.selectbox("Estimator", ["Rolling", "EWMA"], index=0)

if estimator == "Rolling":
    roll_window = st.sidebar.slider("Rolling Window", min_value=5, max_value=252, value=20, step=1)
    lam = 0.94  # default, not used
else:
    roll_window = 20  # default, not used
    lam = st.sidebar.slider("Lambda (EWMA)", min_value=0.80, max_value=0.995, value=0.94, step=0.005)

demean = st.sidebar.checkbox("De-mean in sigma/z calculation", value=False)

# -----------------------
# Main Logic
# -----------------------
tickers = parse_tickers(tickers_input)

if not tickers:
    st.warning("Please enter at least one ticker.")
    st.stop()

if start_date >= end_date:
    st.error("Start date must be before End date.")
    st.stop()

with st.spinner(f"Fetching data for {', '.join(tickers)}..."):
    px = fetch_adj_close(tickers, start_date, end_date)

if px.empty:
    st.error("No data returned for the selection.")
    st.stop()

px_freq = resample_prices_to_freq(px, freq)
rets = compute_returns(px_freq).loc[str(start_date) : str(end_date)]

if rets.empty:
    st.error("No return observations for this selection.")
    st.stop()

# Ticker selector for charts
if isinstance(rets, pd.DataFrame) and len(rets.columns) > 1:
    cols = list(rets.columns)
    selected_ticker = st.selectbox("Select Ticker for Charts", cols, index=0)
    series = rets[selected_ticker]
    tlabel = selected_ticker
else:
    if isinstance(rets, pd.DataFrame):
        series = rets.iloc[:, 0]
        tlabel = rets.columns[0]
    else:
        series = rets
        tlabel = tickers[0]

# === Chart 1: Returns distribution ===
st.subheader(f"{tlabel} - {freq} Returns")
fig_returns = make_returns_chart(series, f"{tlabel} - {freq} Returns")
st.plotly_chart(fig_returns, use_container_width=True)

# === Chart 2: Consecutive periods without large drop ===
st.subheader("Consecutive Periods Without Large Drop")
streak, mean_run, current_streak = streak_series_and_mean(series, threshold_pct)
fig_streak = make_streak_chart(streak, mean_run, tlabel, freq, threshold_pct, current_streak)
st.plotly_chart(fig_streak, use_container_width=True)

# === Volatility/Z calculation ===
if estimator == "Rolling":
    sig, z = rolling_sigma(series, window=roll_window, center_mean=demean)
    est_label = f"Rolling (W={roll_window}, de-mean={demean})"
else:
    sig, z = ewma_sigma(series, lam=lam, center_mean=demean)
    est_label = f"EWMA (lambda={lam:.3f}, de-mean={demean})"

# === Chart 3: Z-score ===
st.subheader("Standardized Returns (z-scores)")
fig_z = make_z_chart(z, est_label)
st.plotly_chart(fig_z, use_container_width=True)

# === Summary Tables ===
st.subheader("Summary Statistics")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Return Statistics**")
    stats_df = pd.DataFrame(
        {
            "Observations": [len(series)],
            "Mean (%)": [series.mean() * 100],
            "Std Dev (%)": [series.std(ddof=1) * 100],
            "Skew": [series.skew()],
            "Kurtosis": [series.kurtosis()],
            "Min (%)": [series.min() * 100],
            "Max (%)": [series.max() * 100],
        },
        index=["Value"],
    ).T.round(4)
    st.dataframe(stats_df)

with col2:
    st.markdown("**Volatility / Z-Score KPIs**")
    kp = zpanel_kpis(z, sig, freq, est_label)
    st.dataframe(kp)

# === Status summary ===
cur_z = float(z.dropna().iloc[-1]) if z is not None and not z.dropna().empty else np.nan
st.success(
    f"Observations: {len(series)} | "
    f"Current streak (no <= -{threshold_pct:.1f}% {freq.lower()} drop): {current_streak} | "
    f"Current z ({est_label}): {cur_z:.2f}"
)
