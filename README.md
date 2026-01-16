# Return Observations Analysis

Streamlit app for analyzing return distributions, volatility (Rolling/EWMA), z-scores, and consecutive periods without large drops.

## Features

- Multi-ticker support (comma/space separated)
- Frequency selection: Daily, Weekly, Monthly
- Return distribution chart with mean/sigma reference lines
- Streak analysis: consecutive periods without drops exceeding threshold
- Volatility estimation: Rolling or EWMA
- Z-score visualization with reference bands
- Summary statistics table

## Run Locally

```bash
cd streamlit_apps/return-obs
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
streamlit run app.py
```

The app will open at http://localhost:8501

## Deploy to Streamlit Community Cloud

1. Push this folder to a GitHub repository
2. Go to https://share.streamlit.io
3. Click "New app"
4. Select:
   - Repository: your-repo
   - Branch: main
   - Main file path: streamlit_apps/return-obs/app.py
5. Click "Deploy"

## Parameters

| Parameter | Description |
|-----------|-------------|
| Tickers | Comma or space separated ticker symbols (e.g., SPY, QQQ) |
| Frequency | Daily, Weekly, or Monthly returns |
| Start/End Date | Date range for analysis |
| Drop Threshold | Percentage threshold for streak analysis |
| Estimator | Rolling or EWMA volatility |
| Rolling Window | Window size for rolling volatility |
| Lambda | Decay factor for EWMA (higher = slower decay) |
| De-mean | Whether to subtract mean in volatility calculation |
