# NIFTY 50 Algo Trading System — Setup Guide
MBA Dissertation | SVNIT Surat | Business Analytics

---

## Project Structure

```
your_project_folder/
├── 01_data_updater.py        ← FIXED (TATAMOTORS bug)
├── 02_ml_model.py            ← REWRITTEN (XGBoost replaces LSTM)
├── 03_streamlit_app.py       ← NEW (interactive dashboard)
├── requirements.txt          ← NEW (all dependencies)
└── 02_data/                  ← auto-created on first run
    ├── individual_stocks/    ← one CSV per stock
    ├── nifty50_historical_master.csv
    ├── nifty50_with_indicators.csv
    ├── latest_signals_summary.csv
    ├── ml_forecasts.csv
    ├── backtest_results.csv
    └── ml_models/            ← cached XGBoost .json models
```

---

## Step 1 — Install dependencies (run once)

```bash
pip install yfinance pandas numpy pmdarima prophet xgboost scikit-learn streamlit plotly
```

---

## Step 2 — Changes made to 01_data_updater.py

### CHANGE 1: TATAMOTORS ticker fixed (line 90)

**Before (WRONG):**
```python
("TMPV.NS",  "TATAMOTORS"),  # This was Tata Motors Passenger Vehicles — wrong entity
```

**After (FIXED):**
```python
("TATAMOTORS.NS",  "TATAMOTORS"),  # Correct NSE ticker
```

**Why this matters:** TATAMOTORS had only 111 rows of data instead of ~6000.
Prophet skipped it entirely. All indicators were wrong.

### ACTION: Delete old TATAMOTORS CSV and re-download
```bash
# Delete old wrong data
del 02_data\individual_stocks\TATAMOTORS.csv   # Windows
# OR
rm 02_data/individual_stocks/TATAMOTORS.csv    # Mac/Linux
```

Then run:
```bash
python 01_data_updater.py
```

---

## Step 3 — Changes made to 02_ml_model.py

### CHANGE 1: LSTM removed, XGBoost added

**Why LSTM was removed:**
- MAPE = inf% on every stock — completely invalid predictions
- Gave prices like -26.93 and 0.04 instead of real stock prices
- Root cause: cached .keras models trained with different scaler → mismatch
- 200+ seconds per stock on CPU = 2-3 hours for all 50 stocks

**Why XGBoost:**
- Trains in 2-5 seconds per stock
- Uses closing price + ALL 12 of your indicators as features
- Creates 20-day lag features → model sees last 20 days of RSI, OBV, BB, etc.
- This directly encodes your manual trading logic (RSI<40 + OBV rising + near BB_Lower = bullish)
- Gives valid MAPE (typically 1-3% for stable stocks)

### CHANGE 2: Feature set — WHY close + indicators (not close alone)

```
Close alone:      model sees → 1348.10
                  No context. Cannot tell if this is a top or a bottom.

Close + indicators: model sees →
  close=1348, RSI=37 (oversold), MA20>MA50 (bullish cross), 
  Price<MA200 (bear trend), OBV_Rising=True, BB_Pct=0.1 (near lower band)
  
  This is EXACTLY what your eyes look for on a chart.
  XGBoost learns: "when these combinations appear, price tends to go up"
```

**13 features used:**
```python
FEATURES = [
    "close",                               # target series
    "RSI",                                 # momentum (your indicator 1)
    "MA_20", "MA_50", "MA_200",            # trend (your indicators 2 & 3)
    "OBV_Rising", "Volume_Ratio",          # volume (your indicator 4)
    "BB_Pct", "BB_Width",                  # volatility (your indicator 5)
    "Daily_Return", "Return_5d",           # momentum returns
    "MA_20_above_50", "Price_Above_MA200"  # crossover flags (0 or 1)
]
```

### CHANGE 3: Consensus = MEDIAN of 3 models (not mean)

**Why 3 models (odd number):**
- Avoids 50/50 tie
- If one model gives a bad forecast, the middle value (median) is unaffected
- Example: ARIMA=1350, Prophet=1380, XGBoost=1355 → Median=1355 (XGBoost wins, outlier Prophet ignored)

**Why median not mean:**
- Mean: (1350+1380+1355)/3 = 1361 (pulled toward Prophet outlier)
- Median: 1355 (middle value, robust)

### CHANGE 4: Backtesting added (Step 7)

Replays last 6 months of your signals and checks:
- Did BUY signals reach the TP within 40 days? → WIN
- Did they hit SL first? → LOSS
- Still open after 40 days? → TIMEOUT
- Uses YOUR exact SL/TP formula (BB_Width)

### CHANGE 5: Position sizing added to trade plan

```
Capital per trade = ₹1,00,000 × 20% = ₹20,000
Qty = ₹20,000 / entry_price
```

Now shows: Qty=14 shares, ₹19,965 position, ₹467 max loss

---

## Step 4 — How to run (in order)

### Run 1: Update data
```bash
python 01_data_updater.py
```
Expected output: 50 stocks updated, master CSV rebuilt

### Run 2: Run ML pipeline
```bash
# Option A: as Python script
python 02_ml_model.py

# Option B: as Jupyter notebook
# Copy contents of 02_ml_model.py into your .ipynb notebook cells
# Run all cells top to bottom
```

Expected output:
- Steps 1-4: indicators + signals in ~15 seconds
- Step 5A: ARIMA for 50 stocks ~5-8 minutes
- Step 5B: Prophet for 50 stocks ~2-3 minutes  
- Step 5C: XGBoost for 50 stocks ~3-5 minutes (first run, trains models)
         ~30 seconds (subsequent runs, loads cached .json models)
- Step 7: Backtest ~2-3 minutes

### Run 3: Launch Streamlit dashboard
```bash
streamlit run 03_streamlit_app.py
```
Opens in browser at: http://localhost:8501

---

## Step 5 — What to look for in the dashboard

**BUY signal checklist (your manual rules, automated):**
1. RSI < 40 (oversold) → score +25
2. 20SMA above 50SMA OR golden cross → score +15 to +30
3. Price above 200SMA (bull trend) → score +20
4. OBV Rising (volume confirms) → score +15
5. Price near BB Lower band → score +10
6. Total score ≥ 25 → BUY | ≥ 60 → STRONG BUY

**ML confirmation:**
- All 3 models predict price going up from entry
- Consensus (median) used as the single forecast
- "ML confirms TP likely by D+1" = strong conviction

---

## Step 6 — For your dissertation

### Chapter 5 (Research Methodology) — key points:
- **Sample**: All 50 NIFTY stocks, 2001–2026 (~6000 trading days per stock)
- **Feature engineering**: 5 technical indicators → 13 ML features
- **Models**: ARIMA (univariate baseline), Prophet (trend+seasonality), XGBoost (supervised pattern learning)
- **Why 3 models**: Odd number enables median consensus, no tie-breaking needed
- **Backtesting**: Last 6 months, SL=BB_Width/2, TP=BB_Width, Hold max 40 days
- **Capital constraints**: ₹20,000 per trade, max 2 simultaneous positions

### Chapter 6 (Data Analysis) — key outputs:
- Signal distribution across 50 stocks
- Model accuracy comparison (ARIMA vs Prophet vs XGBoost by MAPE)
- Backtest win rate and P&L
- Feature importance from XGBoost (shows which indicators matter most)

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: xgboost` | `pip install xgboost` |
| `ModuleNotFoundError: prophet` | `pip install prophet` |
| TATAMOTORS has only 111 rows | Delete old CSV, re-run 01_data_updater.py |
| Streamlit port busy | `streamlit run 03_streamlit_app.py --server.port 8502` |
| XGBoost gives bad predictions | Set `RETRAIN_XGB = True` to force retrain |
| Prophet convergence warning | Safe to ignore — LBFGS warnings are non-fatal |
