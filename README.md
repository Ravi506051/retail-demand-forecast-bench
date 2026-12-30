# Retail Demand Forecast Bench

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Time%20Series-150458)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E)

A time-series forecasting benchmark comparing a lag-feature Random Forest against a same-weekday-naive baseline on reproducible synthetic retail demand.

## Forecast design

- Daily calendar and cyclical weekday features
- Lagged demand at 1, 7, 14 and 28 days
- Shifted 7-day and 28-day rolling means
- Chronological 80/20 train/holdout split
- MAE, RMSE and symmetric MAPE comparison

## Run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

All demand values are simulated; the output demonstrates evaluation methodology, not expected real-store performance.
