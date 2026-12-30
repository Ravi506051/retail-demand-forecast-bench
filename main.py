"""Compare a lag-feature random forest with a weekly seasonal baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def make_sales(days: int = 900, seed: int = 59) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=days, freq="D")
    day = np.arange(days)
    weekly = 18 * np.sin(2 * np.pi * dates.day_of_week.to_numpy() / 7)
    yearly = 16 * np.sin(2 * np.pi * day / 365.25)
    trend = 0.035 * day
    campaign = ((day % 70) < 5).astype(float) * 14
    noise = rng.normal(0, 7, days)
    demand = np.maximum(8, 115 + weekly + yearly + trend + campaign + noise)
    return pd.DataFrame({"date": dates, "units": demand.round(1)})


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data["dow_sin"] = np.sin(2 * np.pi * data.date.dt.day_of_week / 7)
    data["dow_cos"] = np.cos(2 * np.pi * data.date.dt.day_of_week / 7)
    for lag in (1, 7, 14, 28):
        data[f"lag_{lag}"] = data.units.shift(lag)
    data["rolling_7"] = data.units.shift(1).rolling(7).mean()
    data["rolling_28"] = data.units.shift(1).rolling(28).mean()
    return data.dropna().reset_index(drop=True)


def smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.abs(actual) + np.abs(predicted)
    return float(np.mean(2 * np.abs(predicted - actual) / np.maximum(denominator, 1e-8)))


def main() -> None:
    data = make_features(make_sales())
    split = int(len(data) * 0.8)
    train, test = data.iloc[:split], data.iloc[split:]
    feature_names = [
        "dow_sin",
        "dow_cos",
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_7",
        "rolling_28",
    ]
    model = RandomForestRegressor(
        n_estimators=250, min_samples_leaf=3, random_state=59, n_jobs=-1
    )
    model.fit(train[feature_names], train["units"])
    prediction = model.predict(test[feature_names])
    actual = test["units"].to_numpy()
    seasonal = test["lag_7"].to_numpy()

    print(f"Daily synthetic observations: {len(data):,}")
    print(f"Chronological holdout: {len(test):,} days")
    print("                 MAE     RMSE    sMAPE")
    for name, values in (
        ("Random forest", prediction),
        ("7-day naive", seasonal),
    ):
        mae = mean_absolute_error(actual, values)
        rmse = np.sqrt(mean_squared_error(actual, values))
        print(f"{name:14} {mae:7.2f} {rmse:8.2f} {smape(actual, values):8.3f}")


if __name__ == "__main__":
    main()
