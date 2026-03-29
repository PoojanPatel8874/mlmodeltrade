# ==============================================================================
#  NIFTY 50 ALGO TRADING DASHBOARD — Streamlit App
#  MBA Dissertation: AI-Driven Algorithmic Trading System
# ------------------------------------------------------------------------------
#  Run: streamlit run 03_streamlit_app.py
#  Install: pip install streamlit plotly pandas
# ==============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from datetime import datetime

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NIFTY 50 Algo Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #1e1e2e;
        border-radius: 10px;
        padding: 16px;
        border: 1px solid #333;
        text-align: center;
    }
    .signal-STRONG\ BUY  { color: #00ff88; font-weight: bold; font-size: 1.4rem; }
    .signal-BUY          { color: #88ff00; font-weight: bold; font-size: 1.4rem; }
    .signal-NEUTRAL\/HOLD{ color: #ffcc00; font-weight: bold; font-size: 1.4rem; }
    .signal-SELL         { color: #ff6644; font-weight: bold; font-size: 1.4rem; }
    .signal-STRONG\ SELL { color: #ff0044; font-weight: bold; font-size: 1.4rem; }
    .stSelectbox > div   { font-size: 1.1rem; }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# DATA LOADING — cached for performance
# ==============================================================================

@st.cache_data(ttl=3600)
def load_data():
    data = {}
    files = {
        "signals":    "02_data/latest_signals_summary.csv",
        "ml":         "02_data/ml_forecasts.csv",
        "indicators": "02_data/nifty50_with_indicators.csv",
        "backtest":   "02_data/backtest_results.csv",
    }
    for key, path in files.items():
        if os.path.exists(path):
            data[key] = pd.read_csv(path, parse_dates=["date"] if key in ("indicators",) else False)
        else:
            data[key] = pd.DataFrame()
    return data

data       = load_data()
signals_df = data["signals"]
ml_df      = data["ml"]
ind_df     = data["indicators"]
bt_df      = data["backtest"]


# ==============================================================================
# SIDEBAR
# ==============================================================================

st.sidebar.title("📊 NIFTY 50 Dashboard")
st.sidebar.markdown("---")

# Stock selector — sort by signal score (best first)
if not signals_df.empty:
    sorted_symbols = signals_df.sort_values("score", ascending=False)["symbol"].tolist()
else:
    sorted_symbols = ["RELIANCE"]

symbol = st.sidebar.selectbox("🔍 Select Stock", sorted_symbols)

# Chart settings
candles = st.sidebar.slider("📅 Candles to show", 60, 500, 120, step=20)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📐 Your Trading Rules")
st.sidebar.markdown("""
- **Capital**: ₹1,00,000
- **Per trade**: 20% = ₹20,000
- **Max trades**: 2 at once
- **RR Ratio**: 1:2
- **Style**: Equity delivery swing
- **No shorting**
""")

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔧 Indicators Used")
st.sidebar.markdown("""
1. RSI (14) — 60/40 levels
2. SMA 20 & 50 — crossover
3. SMA 200 — trend baseline
4. OBV — volume confirmation
5. Bollinger Bands — volatility
""")

st.sidebar.markdown("---")
st.sidebar.markdown("### 🤖 ML Models")
st.sidebar.markdown("""
- **ARIMA** — price trend
- **Prophet** — seasonality
- **XGBoost** — indicator patterns
- **Consensus** — median of 3
""")


# ==============================================================================
# MAIN HEADER
# ==============================================================================

col_title, col_refresh = st.columns([5, 1])
with col_title:
    st.title(f"📈 {symbol} — Technical Analysis + ML Forecast")
with col_refresh:
    if st.button("🔄 Refresh"):
        st.cache_data.clear()
        st.rerun()

st.markdown(f"*Last updated: {datetime.now().strftime('%d %b %Y %H:%M')}*")
st.markdown("---")


# ==============================================================================
# SIGNAL OVERVIEW — top metrics row
# ==============================================================================

if not signals_df.empty and symbol in signals_df["symbol"].values:
    sig = signals_df[signals_df["symbol"] == symbol].iloc[0]

    c1, c2, c3, c4, c5, c6 = st.columns(6)

    signal_colors = {
        "STRONG BUY": "green", "BUY": "green",
        "NEUTRAL/HOLD": "orange",
        "SELL": "red", "STRONG SELL": "red"
    }
    color = signal_colors.get(str(sig.get("signal", "")), "gray")

    c1.metric("Signal",     str(sig.get("signal", "N/A")))
    c2.metric("Score",      str(sig.get("score", "N/A")))
    c3.metric("Price",      f"₹{sig.get('close', 0):,.2f}")
    c4.metric("RSI",        f"{sig.get('rsi', 0):.1f}")
    c5.metric("OBV",        "↑ Rising" if sig.get("obv_rising") else "↓ Falling")
    c6.metric("Trend",      str(sig.get("long_term_trend", "N/A")))


# ==============================================================================
# TRADE PLAN (show only for BUY signals)
# ==============================================================================

if not signals_df.empty and symbol in signals_df["symbol"].values:
    sig = signals_df[signals_df["symbol"] == symbol].iloc[0]
    if str(sig.get("signal", "")) in ("BUY", "STRONG BUY"):
        st.markdown("---")
        st.subheader("💰 Trade Plan")
        tp1, tp2, tp3, tp4, tp5 = st.columns(5)
        tp1.metric("Entry",       f"₹{sig.get('entry', 0):,}")
        tp2.metric("Stop Loss",   f"₹{sig.get('stop_loss', 0):,}  ({sig.get('sl_pct','')})")
        tp3.metric("Target",      f"₹{sig.get('target', 0):,}  ({sig.get('upside_pct','')})")
        tp4.metric("Qty",         str(sig.get("qty", "N/A")))
        tp5.metric("Position",    str(sig.get("position_value", "N/A")))

        st.info(f"📅 **Hold duration**: {sig.get('hold_duration', 'N/A')}")

        # ML confirmation
        if "ml_swing_verdict" in sig and sig["ml_swing_verdict"]:
            st.success(f"🤖 **ML Verdict**: {sig['ml_swing_verdict']}")


# ==============================================================================
# MAIN INTERACTIVE CHART
# Candlestick + SMA 20/50/200 + Bollinger Bands + ML Forecast
# ==============================================================================

st.markdown("---")
st.subheader("📊 Price Chart + Indicators + ML Forecast")

if not ind_df.empty and symbol in ind_df["symbol"].values:
    s_df = ind_df[ind_df["symbol"] == symbol].tail(candles).copy()

    # Build subplots: price (60%) | RSI (20%) | OBV (20%)
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.60, 0.20, 0.20],
        subplot_titles=[f"{symbol} — Daily Candles", "RSI (14)", "OBV"]
    )

    # ── Candlestick ──────────────────────────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=s_df["date"], open=s_df["open"], high=s_df["high"],
        low=s_df["low"], close=s_df["close"],
        name="Price",
        increasing_line_color="#26a69a",
        decreasing_line_color="#ef5350",
    ), row=1, col=1)

    # ── SMA 20 ───────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=s_df["date"], y=s_df["MA_20"],
        name="SMA 20", line=dict(color="#ff9800", width=1.5)
    ), row=1, col=1)

    # ── SMA 50 ───────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=s_df["date"], y=s_df["MA_50"],
        name="SMA 50", line=dict(color="#2196f3", width=1.5)
    ), row=1, col=1)

    # ── SMA 200 ──────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=s_df["date"], y=s_df["MA_200"],
        name="SMA 200", line=dict(color="#ff4444", width=1.5, dash="dot")
    ), row=1, col=1)

    # ── Bollinger Bands ──────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=s_df["date"], y=s_df["BB_Upper"],
        name="BB Upper", line=dict(color="rgba(150,150,150,0.5)", width=1, dash="dash"),
        showlegend=True
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=s_df["date"], y=s_df["BB_Lower"],
        name="BB Lower", line=dict(color="rgba(150,150,150,0.5)", width=1, dash="dash"),
        fill="tonexty",
        fillcolor="rgba(150,150,150,0.05)",
        showlegend=False
    ), row=1, col=1)

    # ── ML Forecast (dotted lines extending from last candle) ─────────────
    if not ml_df.empty and symbol in ml_df["symbol"].values:
        ml_row      = ml_df[ml_df["symbol"] == symbol].iloc[0]
        last_date   = s_df["date"].max()
        last_close  = s_df["close"].iloc[-1]
        future_dates = pd.bdate_range(last_date, periods=6)[1:]  # next 5 business days

        model_styles = [
            ("arima",   "#9c27b0", "dot",    "ARIMA"),
            ("prophet", "#00bcd4", "dash",   "Prophet"),
            ("xgb",     "#ff9800", "dashdot","XGBoost"),
        ]

        for prefix, color, dash, label in model_styles:
            d_cols = [f"{prefix}_d{d}" for d in range(1, 6)]
            vals   = [ml_row.get(c, np.nan) for c in d_cols]
            if all(pd.isna(v) for v in vals):
                continue

            # Connect from last actual close
            x_line = [last_date] + list(future_dates[:len(vals)])
            y_line = [last_close] + [v for v in vals if not pd.isna(v)]

            fig.add_trace(go.Scatter(
                x=x_line, y=y_line,
                name=f"{label} forecast",
                line=dict(color=color, width=2, dash=dash),
                mode="lines+markers",
                marker=dict(size=5),
            ), row=1, col=1)

        # Consensus line (thicker)
        cons_cols = [c for c in [f"arima_d{d}" for d in range(1,6)]
                     if c in ml_row.index]
        if cons_cols:
            arima_v   = [ml_row.get(f"arima_d{d}", np.nan) for d in range(1,6)]
            prophet_v = [ml_row.get(f"prophet_d{d}", np.nan) for d in range(1,6)]
            xgb_v     = [ml_row.get(f"xgb_d{d}", np.nan) for d in range(1,6)]
            consensus = []
            for a, p, x in zip(arima_v, prophet_v, xgb_v):
                vals = [v for v in [a, p, x] if not pd.isna(v)]
                consensus.append(float(np.median(vals)) if vals else np.nan)

            x_cons = [last_date] + list(future_dates[:5])
            y_cons = [last_close] + consensus
            fig.add_trace(go.Scatter(
                x=x_cons, y=y_cons,
                name="Consensus (median)",
                line=dict(color="#ffffff", width=3, dash="solid"),
                mode="lines+markers",
                marker=dict(size=7, symbol="diamond"),
            ), row=1, col=1)

    # ── RSI ──────────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=s_df["date"], y=s_df["RSI"],
        name="RSI", line=dict(color="#e91e63", width=1.5)
    ), row=2, col=1)

    # RSI reference lines (60 and 40)
    for level, color, label in [(60, "rgba(255,100,100,0.4)", "60"),
                                  (40, "rgba(100,255,100,0.4)", "40")]:
        fig.add_hline(y=level, line_dash="dot",
                      line_color=color, row=2, col=1)
        fig.add_annotation(x=s_df["date"].min(), y=level,
                           text=label, showarrow=False,
                           xref="x2", yref="y2",
                           font=dict(color=color, size=10), row=2, col=1)

    # ── OBV ──────────────────────────────────────────────────────────────────
    if "OBV" in s_df.columns:
        obv_color = ["#26a69a" if r else "#ef5350"
                     for r in s_df["OBV_Rising"].fillna(False)]
        fig.add_trace(go.Bar(
            x=s_df["date"], y=s_df["OBV"],
            name="OBV",
            marker_color=obv_color,
            showlegend=True,
        ), row=3, col=1)

    # ── Layout ───────────────────────────────────────────────────────────────
    fig.update_layout(
        height          = 750,
        template        = "plotly_dark",
        plot_bgcolor    = "#0e1117",
        paper_bgcolor   = "#0e1117",
        font            = dict(color="#fafafa"),
        xaxis_rangeslider_visible = False,
        legend          = dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1,
            bgcolor="rgba(0,0,0,0.5)",
        ),
        margin=dict(l=0, r=0, t=30, b=0),
    )
    fig.update_yaxes(gridcolor="#1e1e2e")
    fig.update_xaxes(gridcolor="#1e1e2e")

    st.plotly_chart(fig, use_container_width=True)

else:
    st.warning(f"No indicator data found for {symbol}. Run 02_ml_model.py first.")


# ==============================================================================
# SIGNAL DETAILS
# ==============================================================================

if not signals_df.empty and symbol in signals_df["symbol"].values:
    sig = signals_df[signals_df["symbol"] == symbol].iloc[0]

    st.markdown("---")
    col_sig, col_ml = st.columns(2)

    with col_sig:
        st.subheader("📋 Signal Breakdown")
        details = str(sig.get("signal_details", "")).split(" | ")
        for d in details:
            if not d.strip():
                continue
            if "+" in d:
                st.success(f"✅ {d}")
            elif "-" in d and "(-" in d:
                st.error(f"❌ {d}")
            else:
                st.info(f"ℹ️ {d}")

    with col_ml:
        st.subheader("🤖 ML Price Forecasts (next 5 days)")
        if not ml_df.empty and symbol in ml_df["symbol"].values:
            ml_row = ml_df[ml_df["symbol"] == symbol].iloc[0]
            last_close = float(sig.get("close", 0))

            forecast_table = []
            for d in range(1, 6):
                row_data = {"Day": f"D+{d}"}
                vals_for_consensus = []
                for prefix, label in [("arima", "ARIMA"), ("prophet", "Prophet"), ("xgb", "XGBoost")]:
                    col = f"{prefix}_d{d}"
                    val = ml_row.get(col, np.nan)
                    if not pd.isna(val):
                        row_data[label] = f"₹{val:,.2f}"
                        chg = (val - last_close) / last_close * 100
                        row_data[f"{label} %"] = f"{chg:+.2f}%"
                        vals_for_consensus.append(val)
                    else:
                        row_data[label] = "N/A"
                if vals_for_consensus:
                    med = np.median(vals_for_consensus)
                    chg = (med - last_close) / last_close * 100
                    row_data["Consensus"] = f"₹{med:,.2f}  ({chg:+.2f}%)"
                forecast_table.append(row_data)

            st.dataframe(
                pd.DataFrame(forecast_table).set_index("Day"),
                use_container_width=True
            )
        else:
            st.warning("No ML forecasts found. Run 02_ml_model.py first.")


# ==============================================================================
# BACKTEST RESULTS
# ==============================================================================

if not bt_df.empty:
    st.markdown("---")
    st.subheader("📊 Backtest Results (last 6 months)")

    # Overall stats
    total    = len(bt_df)
    wins     = (bt_df["outcome"] == "WIN").sum()
    losses   = (bt_df["outcome"] == "LOSS").sum()
    win_rate = wins / total * 100 if total > 0 else 0
    total_pnl= bt_df["pnl"].sum()

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Total Signals", total)
    b2.metric("Win Rate",      f"{win_rate:.1f}%")
    b3.metric("Wins / Losses", f"{wins} / {losses}")
    b4.metric("Total P&L",     f"₹{total_pnl:,.2f}",
              delta=f"₹{bt_df['pnl'].mean():,.2f} avg")

    # Per-symbol backtest
    sym_bt = bt_df[bt_df["symbol"] == symbol]
    if not sym_bt.empty:
        st.subheader(f"  {symbol} — Historical Signal Performance")
        st.dataframe(
            sym_bt[["date", "signal", "score", "entry", "sl", "tp",
                     "outcome", "days_held", "qty", "pnl"]].tail(20),
            use_container_width=True
        )

    # P&L chart across all stocks
    pnl_by_sym = bt_df.groupby("symbol")["pnl"].sum().sort_values(ascending=True)
    fig_bt = go.Figure(go.Bar(
        x=pnl_by_sym.values, y=pnl_by_sym.index,
        orientation="h",
        marker_color=["#26a69a" if v >= 0 else "#ef5350" for v in pnl_by_sym.values],
    ))
    fig_bt.update_layout(
        title="Total P&L by Stock (backtest)",
        height=500, template="plotly_dark",
        plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
        margin=dict(l=100, r=20, t=40, b=0),
    )
    st.plotly_chart(fig_bt, use_container_width=True)


# ==============================================================================
# ALL STOCKS SIGNALS TABLE
# ==============================================================================

st.markdown("---")
st.subheader("📋 All 50 Stocks — Current Signals")

if not signals_df.empty:
    show_cols = ["symbol", "close", "signal", "score", "rsi", "rsi_zone",
                 "cross_type", "long_term_trend",
                 "arima_d1" if "arima_d1" in signals_df.columns else "entry",
                 "ml_consensus_d1" if "ml_consensus_d1" in signals_df.columns else "target"]
    show_cols = [c for c in show_cols if c in signals_df.columns]

    def color_signal(val):
        colors = {
            "STRONG BUY":   "background-color: #003300; color: #00ff88",
            "BUY":          "background-color: #002200; color: #88ff44",
            "NEUTRAL/HOLD": "background-color: #332200; color: #ffcc00",
            "SELL":         "background-color: #330011; color: #ff6644",
            "STRONG SELL":  "background-color: #220000; color: #ff0044",
        }
        return colors.get(val, "")

    styled = (signals_df[show_cols]
              .style
              .map(color_signal, subset=["signal"])
              .format({
                  "close": "₹{:,.2f}",
                  "score": "{:+d}",
                  "rsi":   "{:.1f}",
              }, na_rep="N/A"))
    st.dataframe(styled, use_container_width=True, height=600)


# ==============================================================================
# FOOTER
# ==============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; font-size: 0.85rem;'>
MBA Dissertation — AI-Driven Algorithmic Trading System | SVNIT Surat<br>
NIFTY 50 | Equity Delivery Swing Trading | Capital: ₹1,00,000 | RR 1:2 | No Shorting<br>
Models: ARIMA + Prophet + XGBoost | Indicators: RSI · SMA20/50/200 · OBV · Bollinger Bands
</div>
""", unsafe_allow_html=True)
