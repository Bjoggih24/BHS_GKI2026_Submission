"""Aggregate station readings directly from the competition archives."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from feature_utils import WEATHER_NUMERIC_COLS, WEATHER_OBS_COLS, forecast_runs


def main():
    data = ROOT / "data"
    forecasts = pd.read_csv(
        data / "weather_forecasts.zip",
        usecols=["date_time", "value_date", *WEATHER_NUMERIC_COLS],
    )
    runs = forecast_runs(forecasts)
    runs.to_csv(data / "forecast_runs.csv")
    print(f"Saved {len(runs)} forecast issue and target pairs")
    del forecasts, runs

    # Retain the original training aggregation across 500,000-row chunks.
    chunks = []
    for df in pd.read_csv(
        data / "weather_observations.zip",
        usecols=["timi", *WEATHER_OBS_COLS],
        chunksize=500000,
        low_memory=False,
    ):
        time = pd.to_datetime(
            df["timi"], format="mixed", errors="coerce", utc=True
        ).dt.tz_localize(None)
        values = df[WEATHER_OBS_COLS].apply(pd.to_numeric, errors="coerce")
        chunks.append(values.groupby(time.dt.floor("h")).mean())
    obs = pd.concat(chunks).groupby(level=0).mean()
    obs.to_csv(data / "weather_obs_agg.csv")
    print(f"Saved {len(obs)} observation hours")


if __name__ == "__main__":
    main()
