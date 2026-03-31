# ==============================================================================
#  NIFTY 50 ALGO TRADING DASHBOARD  [v2 — Fixed + 3-Month Swing Forecast]
#  MBA Dissertation: AI-Driven Algorithmic Trading System
# ------------------------------------------------------------------------------
#  Run:     streamlit run 03_streamlit_app.py
#  Install: pip install streamlit plotly pandas numpy
# ==============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from datetime import datetime

st.set_page_config(
    page_title="NIFTY 50 Algo Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
div[data-testid="metric-container"] {
    background-color: #1a1a2e; border: 1px solid #333355;
    border-radius: 10px; padding: 12px 16px;
}
</style>
""", unsafe_allow_html=True)

INDICATORS_CSV   = "02_data/nifty50_with_indicators.csv"
SIGNALS_CSV      = "02_data/latest_signals_summary.csv"
ML_FORECASTS_CSV = "02_data/ml_forecasts.csv"
BACKTEST_CSV     = "02_data/backtest_results.csv"
MASTER_CSV       = "02_data/nifty50_historical_master.csv"
ML_FORECAST_DAYS = 60

ALL_50 = [
    "ADANIENT","ADANIPORTS","APOLLOHOSP","ASIANPAINT","AXISBANK",
    "BAJAJ-AUTO","BAJFINANCE","BAJAJFINSV","BEL","BHARTIARTL",
    "CIPLA","COALINDIA","DRREDDY","EICHERMOT","ETERNAL",
    "GRASIM","HCLTECH","HDFCBANK","HDFCLIFE","HINDALCO",
    "HINDUNILVR","ICICIBANK","ITC","INFY","INDIGO",
    "JSWSTEEL","JIOFIN","KOTAKBANK","LT","M&M",
    "MARUTI","MAXHEALTH","NESTLEIND","NTPC","ONGC",
    "POWERGRID","RELIANCE","SBILIFE","SHRIRAMFIN","SBIN",
    "SUNPHARMA","TCS","TATACONSUM","TATAMOTORS","TATASTEEL",
    "TECHM","TITAN","TRENT","ULTRACEMCO","WIPRO",
]

@st.cache_data(ttl=1800)
def load_csv(path, date_col=None):
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        if date_col and date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col])
        return df
    except Exception:
        return pd.DataFrame()

ind_df     = load_csv(INDICATORS_CSV, "date")
signals_df = load_csv(SIGNALS_CSV)
ml_df      = load_csv(ML_FORECASTS_CSV)
bt_df      = load_csv(BACKTEST_CSV)
master_df  = load_csv(MASTER_CSV, "date")

has_ind  = not ind_df.empty
has_sig  = not signals_df.empty
has_ml   = not ml_df.empty
has_bt   = not bt_df.empty

def get_symbols():
    if has_sig and "symbol" in signals_df.columns:
        return signals_df.sort_values("score", ascending=False)["symbol"].tolist()
    if has_ind and "symbol" in ind_df.columns:
        return sorted(ind_df["symbol"].unique().tolist())
    if not master_df.empty and "symbol" in master_df.columns:
        return sorted(master_df["symbol"].unique().tolist())
    return ALL_50

symbols = get_symbols()

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
st.sidebar.title("📊 NIFTY 50 Dashboard")
st.sidebar.caption(f"Updated: {datetime.now():%d %b %Y %H:%M}")
st.sidebar.divider()

default_idx = symbols.index("RELIANCE") if "RELIANCE" in symbols else 0
symbol = st.sidebar.selectbox("🔍 Select Stock  (all 50 loaded)", symbols, index=default_idx)

st.sidebar.divider()
hist_candles  = st.sidebar.slider("📅 Historical candles", 60, 500, 180, 20)
show_forecast = st.sidebar.checkbox("📈 Show 3-month ML forecast", True)
show_bb       = st.sidebar.checkbox("Show Bollinger Bands", True)
show_sma200   = st.sidebar.checkbox("Show SMA 200", True)

st.sidebar.divider()
st.sidebar.markdown("""
**💰 Trading Rules**
| | |
|---|---|
| Capital | ₹1,00,000 |
| Per trade | 20% = ₹20,000 |
| Max trades | 2 simultaneous |
| RR | 1 : 2 |
| Style | Equity delivery swing |
| Shorting | ❌ Never |
""")

st.sidebar.divider()
st.sidebar.markdown("""
**🔧 5 Indicators**
1. RSI 14 — 60/40 zones
2. SMA 20/50 — crossover
3. SMA 200 — trend baseline
4. OBV — volume confirmation
5. Bollinger Bands — volatility

**🤖 ML Models (3 = odd)**
- ARIMA — close only
- Prophet — close+RSI+volume
- XGBoost — all 13 features
- **Consensus** = median of 3
""")

# ── STATUS BANNER ─────────────────────────────────────────────────────────────
if not has_ind or not has_sig:
    st.error("""
⚠️ **Data files missing.  Run these two commands first:**

```
python 01_data_updater.py    # downloads NIFTY 50 data from 2001
python 02_ml_model.py        # calculates indicators + runs ML models
```

The app will show all 50 stocks once those files are generated.
""")

# ── TITLE ─────────────────────────────────────────────────────────────────────
c_title, c_refresh = st.columns([6, 1])
with c_title:
    st.title(f"📈 {symbol} — Technical Analysis + 3-Month ML Forecast")
with c_refresh:
    st.write("")
    if st.button("🔄 Refresh"):
        st.cache_data.clear()
        st.rerun()

st.divider()

# ── SIGNAL METRICS ────────────────────────────────────────────────────────────
if has_sig and symbol in signals_df["symbol"].values:
    sig = signals_df[signals_df["symbol"] == symbol].iloc[0]
    signal_val = str(sig.get("signal","N/A"))
    rsi_val    = sig.get("rsi", np.nan)
    obv_val    = sig.get("obv_rising", False)

    sig_icons = {"STRONG BUY":"🟢","BUY":"🟩","NEUTRAL/HOLD":"🟡","SELL":"🔴","STRONG SELL":"🚨"}
    c1,c2,c3,c4,c5,c6,c7 = st.columns(7)
    c1.metric("Signal",      f"{sig_icons.get(signal_val,'')} {signal_val}")
    c2.metric("Score",       f"{sig.get('score','N/A')}")
    c3.metric("Price",       f"₹{sig.get('close',0):,.2f}")
    c4.metric("RSI",         f"{rsi_val:.1f}" if not pd.isna(rsi_val) else "N/A",
              delta="Oversold" if not pd.isna(rsi_val) and rsi_val<40 else
                    "Overbought" if not pd.isna(rsi_val) and rsi_val>60 else None,
              delta_color="normal" if not pd.isna(rsi_val) and rsi_val<40 else "inverse")
    c5.metric("OBV",         "↑ Rising" if obv_val else "↓ Falling")
    c6.metric("Trend",       f"{'🐂' if sig.get('long_term_trend')=='BULL' else '🐻'} {sig.get('long_term_trend','N/A')}")
    c7.metric("MA Cross",    str(sig.get("cross_type","NONE")).replace("_"," "))

    if signal_val in ("BUY","STRONG BUY"):
        st.divider()
        st.subheader("💰 Trade Plan  (20% capital = ₹20,000 per position)")
        t1,t2,t3,t4,t5,t6 = st.columns(6)
        t1.metric("Entry",       f"₹{sig.get('entry',0):,}")
        t2.metric("Stop Loss",   f"₹{sig.get('stop_loss',0):,}", delta=str(sig.get("sl_pct","")), delta_color="inverse")
        t3.metric("Target",      f"₹{sig.get('target',0):,}",   delta=str(sig.get("upside_pct","")))
        t4.metric("Qty",         str(sig.get("qty","N/A")))
        t5.metric("Position",    str(sig.get("position_value","₹20,000")))
        t6.metric("Max Loss",    str(sig.get("max_loss","N/A")))
        if sig.get("hold_duration"):
            st.info(f"📅 **Hold**: {sig['hold_duration']}")
        verdict = str(sig.get("ml_swing_verdict",""))
        if verdict and verdict != "nan":
            st.success(f"🤖 **ML Verdict**: {verdict}")

elif has_ind and symbol in ind_df["symbol"].values:
    latest = ind_df[ind_df["symbol"] == symbol].iloc[-1]
    c1,c2,c3 = st.columns(3)
    c1.metric("Price", f"₹{latest['close']:,.2f}")
    c2.metric("RSI",   f"{latest.get('RSI',np.nan):.1f}" if not pd.isna(latest.get('RSI',np.nan)) else "N/A")
    c3.metric("Data rows", f"{len(ind_df[ind_df['symbol']==symbol]):,} trading days from 2001")
    st.warning("Signals not computed yet — run `python 02_ml_model.py`")

st.divider()

# ── MAIN CHART ────────────────────────────────────────────────────────────────
st.subheader(f"📊 {symbol} — Daily Chart + Indicators + 3-Month ML Forecast")
st.caption("SMA 20 orange · SMA 50 blue · SMA 200 red · BB gray · ARIMA purple · Prophet cyan · XGBoost orange · Consensus white")

# Get chart data
if has_ind and symbol in ind_df["symbol"].values:
    chart_df = ind_df[ind_df["symbol"] == symbol].tail(hist_candles).copy()
elif not master_df.empty and symbol in master_df["symbol"].values:
    chart_df = master_df[master_df["symbol"] == symbol].tail(hist_candles).copy()
else:
    chart_df = pd.DataFrame()

if chart_df.empty:
    st.warning(f"No price data for {symbol}. Run `python 01_data_updater.py` first.")
else:
    has_rsi_col = "RSI" in chart_df.columns
    has_obv_col = "OBV" in chart_df.columns
    n_rows      = 3 if (has_rsi_col and has_obv_col) else 1

    fig = make_subplots(
        rows=n_rows, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=[0.65, 0.20, 0.15] if n_rows==3 else [1.0],
        subplot_titles=(
            [f"{symbol} — Daily OHLCV (last {hist_candles} days + 3-month forecast)",
             "RSI 14  [40=oversold · 60=overbought]",
             "OBV — On-Balance Volume"]
            if n_rows==3 else [f"{symbol}"]
        ),
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=chart_df["date"], open=chart_df["open"],
        high=chart_df["high"], low=chart_df["low"], close=chart_df["close"],
        name="Price",
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ), row=1, col=1)

    # SMA 20
    if "MA_20" in chart_df.columns:
        fig.add_trace(go.Scatter(x=chart_df["date"], y=chart_df["MA_20"],
            name="SMA 20", line=dict(color="#ff9800", width=1.5)), row=1, col=1)
    # SMA 50
    if "MA_50" in chart_df.columns:
        fig.add_trace(go.Scatter(x=chart_df["date"], y=chart_df["MA_50"],
            name="SMA 50", line=dict(color="#2196f3", width=1.5)), row=1, col=1)
    # SMA 200
    if show_sma200 and "MA_200" in chart_df.columns:
        fig.add_trace(go.Scatter(x=chart_df["date"], y=chart_df["MA_200"],
            name="SMA 200", line=dict(color="#ff4444", width=1.5, dash="dot")), row=1, col=1)
    # BB
    if show_bb and "BB_Upper" in chart_df.columns:
        fig.add_trace(go.Scatter(x=chart_df["date"], y=chart_df["BB_Upper"],
            name="BB Upper", line=dict(color="rgba(180,180,180,0.4)", width=1, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=chart_df["date"], y=chart_df["BB_Lower"],
            name="BB Lower", line=dict(color="rgba(180,180,180,0.4)", width=1, dash="dash"),
            fill="tonexty", fillcolor="rgba(150,150,150,0.05)", showlegend=False), row=1, col=1)

    # ── ML 60-day forecast ────────────────────────────────────────────────────
    if show_forecast and has_ml and symbol in ml_df["symbol"].values:
        ml_row     = ml_df[ml_df["symbol"] == symbol].iloc[0]
        last_date  = pd.to_datetime(chart_df["date"].max())
        last_close = float(chart_df["close"].iloc[-1])
        fut_dates  = pd.bdate_range(last_date, periods=ML_FORECAST_DAYS+1)[1:]

        consensus_vals = [[] for _ in range(ML_FORECAST_DAYS)]

        for prefix, color, dash, label in [
            ("arima",  "#9c27b0","dot",    "ARIMA"),
            ("prophet","#00bcd4","dash",   "Prophet"),
            ("xgb",    "#ff9800","dashdot","XGBoost"),
        ]:
            vals = [ml_row.get(f"{prefix}_d{d}", np.nan) for d in range(1, ML_FORECAST_DAYS+1)]
            vals = [float(v) if not pd.isna(v) else np.nan for v in vals]
            valid = [v for v in vals if not np.isnan(v)]
            if len(valid) < 5:
                continue
            fig.add_trace(go.Scatter(
                x=[last_date]+list(fut_dates[:len(vals)]),
                y=[last_close]+vals,
                name=f"{label} (3M)",
                line=dict(color=color, width=1.8, dash=dash),
                mode="lines", opacity=0.85,
            ), row=1, col=1)
            for i, v in enumerate(vals):
                if i < len(consensus_vals) and not np.isnan(v):
                    consensus_vals[i].append(v)

        if any(consensus_vals):
            cons = [float(np.median(d)) if d else np.nan for d in consensus_vals]
            lo   = [float(min(d)) if d else np.nan for d in consensus_vals]
            hi   = [float(max(d)) if d else np.nan for d in consensus_vals]
            x_c  = [last_date]+list(fut_dates[:len(cons)])
            y_c  = [last_close]+cons

            fig.add_trace(go.Scatter(
                x=x_c, y=y_c,
                name="Consensus (median)",
                line=dict(color="#ffffff", width=3),
                mode="lines+markers", marker=dict(size=4),
            ), row=1, col=1)

            x_band = list(fut_dates[:len(hi)])
            fig.add_trace(go.Scatter(x=x_band, y=hi, showlegend=False,
                line=dict(color="rgba(255,255,255,0)", width=0)), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_band, y=lo,
                name="Forecast range", line=dict(color="rgba(255,255,255,0)", width=0),
                fill="tonexty", fillcolor="rgba(255,255,255,0.05)"), row=1, col=1)

        fig.add_vline(x=str(last_date.date()),
            line_width=1, line_dash="solid", line_color="rgba(255,255,255,0.25)", row=1, col=1)
        fig.add_annotation(x=str(last_date.date()), y=0.98, yref="paper",
            text="▶ Forecast", showarrow=False,
            font=dict(color="rgba(255,255,255,0.4)", size=10), xanchor="left")

    # RSI
    if n_rows >= 2 and has_rsi_col:
        fig.add_trace(go.Scatter(x=chart_df["date"], y=chart_df["RSI"],
            name="RSI", line=dict(color="#e91e63", width=1.5),
            fill="tozeroy", fillcolor="rgba(233,30,99,0.07)"), row=2, col=1)
        for lvl, col, lbl in [(60,"rgba(255,80,80,0.4)","60"),(40,"rgba(80,255,80,0.4)","40")]:
            fig.add_hline(y=lvl, line_dash="dot", line_color=col,
                annotation_text=lbl, annotation_font_size=10, row=2, col=1)

    # OBV
    if n_rows == 3 and has_obv_col:
        obv_c = ["#26a69a" if r else "#ef5350" for r in chart_df["OBV_Rising"].fillna(False)]
        fig.add_trace(go.Bar(x=chart_df["date"], y=chart_df["OBV"],
            name="OBV", marker_color=obv_c), row=3, col=1)

    fig.update_layout(
        height=820, template="plotly_dark",
        plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
        font=dict(color="#e0e0e0", size=11),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01,
                    xanchor="right", x=1, bgcolor="rgba(0,0,0,0.4)"),
        margin=dict(l=10, r=10, t=60, b=10),
        hovermode="x unified",
    )
    fig.update_yaxes(gridcolor="#1a1a2e", zeroline=False)
    fig.update_xaxes(gridcolor="#1a1a2e")
    st.plotly_chart(fig, use_container_width=True)

# ── ML FORECAST TABLE ─────────────────────────────────────────────────────────
if has_ml and symbol in ml_df["symbol"].values:
    st.divider()
    st.subheader("🤖 Swing Trade Forecast — Key Checkpoints")
    st.caption("Models trained on 2001→present daily data. Consensus = median of 3 models (odd number, no tie possible).")

    ml_row = ml_df[ml_df["symbol"] == symbol].iloc[0]
    last_close = (float(signals_df[signals_df["symbol"]==symbol]["close"].iloc[0])
                  if has_sig and symbol in signals_df["symbol"].values
                  else (float(chart_df["close"].iloc[-1]) if not chart_df.empty else 0))

    chkpts = [("D+1 (tomorrow)",1),("W+1 (1 week)",5),("W+2 (2 weeks)",10),
              ("M+1 (1 month)",20),("M+2 (2 months)",40),("M+3 (3 months)",60)]
    rows = []
    for lbl, day in chkpts:
        r = {"Period": lbl}
        vals = []
        for pfx, mlabel in [("arima","ARIMA"),("prophet","Prophet"),("xgb","XGBoost")]:
            v = ml_row.get(f"{pfx}_d{day}", np.nan)
            if not pd.isna(v):
                v = float(v)
                chg = (v - last_close)/last_close*100
                r[mlabel]         = f"₹{v:,.2f}"
                r[f"{mlabel} %"]  = f"{chg:+.1f}%"
                vals.append(v)
            else:
                r[mlabel]        = "N/A"
                r[f"{mlabel} %"] = "—"
        if vals:
            med  = float(np.median(vals))
            chg  = (med-last_close)/last_close*100
            r["Consensus"]   = f"₹{med:,.2f}"
            r["Consensus %"] = f"{chg:+.1f}%"
            r["Direction"]   = "🟢 UP" if med > last_close else "🔴 DOWN"
        else:
            r["Consensus"] = r["Consensus %"] = r["Direction"] = "—"
        rows.append(r)

    tbl = pd.DataFrame(rows).set_index("Period")

    def color_pct(val):
        try:
            v = float(str(val).replace("%",""))
            return "color:#26a69a" if v > 0 else ("color:#ef5350" if v < 0 else "")
        except: return ""

    def color_dir(val):
        if "UP"   in str(val): return "color:#26a69a;font-weight:bold"
        if "DOWN" in str(val): return "color:#ef5350;font-weight:bold"
        return ""

    st.dataframe(tbl.style.map(color_dir, subset=["Direction"])
                           .map(color_pct, subset=["ARIMA %","Prophet %","XGBoost %","Consensus %"]),
                 use_container_width=True)

    m3 = [r for r in rows if "3 months" in r["Period"]]
    if m3:
        st.info(f"📊 **3-Month Consensus**: {symbol} → {m3[0]['Consensus']}  "
                f"({m3[0]['Consensus %']} from current ₹{last_close:,.2f})  {m3[0]['Direction']}")

# ── SIGNAL BREAKDOWN ──────────────────────────────────────────────────────────
if has_sig and symbol in signals_df["symbol"].values:
    st.divider()
    st.subheader("📋 Signal Breakdown")
    sig     = signals_df[signals_df["symbol"] == symbol].iloc[0]
    details = [d for d in str(sig.get("signal_details","")).split(" | ") if d.strip()]
    ca, cb  = st.columns(2)
    for i, d in enumerate(details):
        col = ca if i%2==0 else cb
        if "(+" in d: col.success(f"✅ {d}")
        elif "(-" in d: col.error(f"❌ {d}")
        else: col.info(f"ℹ️ {d}")

# ── BACKTEST ──────────────────────────────────────────────────────────────────
if has_bt:
    st.divider()
    st.subheader("📊 Backtest Results — Last 6 Months")
    st.caption("Replay of BUY signals using your SL = BB_Width/2, TP = BB_Width, max hold 40 days")
    total = len(bt_df)
    wins  = (bt_df["outcome"]=="WIN").sum()
    losses= (bt_df["outcome"]=="LOSS").sum()
    wr    = wins/total*100 if total else 0
    pnl   = bt_df["pnl"].sum()
    b1,b2,b3,b4,b5 = st.columns(5)
    b1.metric("Signals", total); b2.metric("Win Rate", f"{wr:.1f}%")
    b3.metric("Wins", wins); b4.metric("Losses", losses)
    b5.metric("Total P&L", f"₹{pnl:,.0f}", delta=f"₹{bt_df['pnl'].mean():,.0f} avg")

    pnl_s = bt_df.groupby("symbol")["pnl"].sum().sort_values()
    fig_bt = go.Figure(go.Bar(
        x=pnl_s.values, y=pnl_s.index, orientation="h",
        marker_color=["#26a69a" if v>=0 else "#ef5350" for v in pnl_s.values],
        text=[f"₹{v:,.0f}" for v in pnl_s.values], textposition="outside",
    ))
    fig_bt.update_layout(height=600, template="plotly_dark",
        plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
        margin=dict(l=120,r=80,t=20,b=0))
    st.plotly_chart(fig_bt, use_container_width=True)

    sym_bt = bt_df[bt_df["symbol"]==symbol]
    if not sym_bt.empty:
        st.subheader(f"{symbol} — Trade History")
        st.dataframe(sym_bt[["date","signal","score","entry","sl","tp",
                              "outcome","days_held","qty","pnl"]].tail(20),
                     use_container_width=True)

# ── ALL 50 SIGNALS TABLE ──────────────────────────────────────────────────────
st.divider()
st.subheader("📋 All 50 Stocks — Current Signals")

if has_sig:
    cols = ["symbol","close","signal","score","rsi","rsi_zone","cross_type","long_term_trend"]
    for c in ["ml_consensus_d1","ml_upside_pct"]:
        if c in signals_df.columns: cols.append(c)
    cols = [c for c in cols if c in signals_df.columns]

    def csig(val):
        p = {"STRONG BUY":"background-color:#003322;color:#00ff88",
             "BUY":"background-color:#002211;color:#66ff44",
             "NEUTRAL/HOLD":"background-color:#332200;color:#ffcc00",
             "SELL":"background-color:#330011;color:#ff6644",
             "STRONG SELL":"background-color:#220000;color:#ff0044"}
        return p.get(str(val),"")

    fmt = {c:v for c,v in {"close":"₹{:,.2f}","score":"{:+d}","rsi":"{:.1f}"}.items() if c in cols}
    st.dataframe(signals_df[cols].style.map(csig, subset=["signal"]).format(fmt, na_rep="N/A"),
                 use_container_width=True, height=700)

elif has_ind:
    latest = ind_df.sort_values("date").groupby("symbol").tail(1)
    bc = [c for c in ["symbol","date","close","RSI","RSI_Zone","Cross_Type","Long_Term_Trend"]
          if c in latest.columns]
    st.dataframe(latest[bc].sort_values("symbol"), use_container_width=True, height=700)
    st.warning("Run `python 02_ml_model.py` for signal scores.")
else:
    st.error("No data. Run `python 01_data_updater.py` then `python 02_ml_model.py`.")

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""<p style='text-align:center;color:#555;font-size:0.8rem;'>
MBA Dissertation — AI-Driven Algorithmic Trading System · SVNIT Surat<br>
NIFTY 50 · Equity Delivery Swing · Capital ₹1,00,000 · RR 1:2 · No Shorting · 3-Month Forecast Horizon<br>
Models trained on data from 2001 · ARIMA + Prophet + XGBoost · RSI · SMA20/50/200 · OBV · Bollinger Bands
</p>""", unsafe_allow_html=True)
