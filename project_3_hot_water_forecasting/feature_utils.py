"""
Feature building utilities for hot water demand forecasting.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HISTORY_LENGTH = 672
HORIZON = 72
N_SENSORS = 45

WEATHER_NUMERIC_COLS = [
    "temperature",
    "windspeed",
    "cloud_coverage",
    "dewpoint",
    "rain_accumulated",
]

WEATHER_OBS_COLS = ["t", "f", "r", "td", "rh", "p", "fg"]


def _normalize_hourly_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Normalize timestamps to hourly, UTC, tz-naive for safe alignment."""
    out = pd.DatetimeIndex(idx)
    if out.tz is not None:
        out = out.tz_convert("UTC").tz_localize(None)
    out = out.floor("h")
    return out


def build_horizon_times(forecast_start: str) -> pd.DatetimeIndex:
    """Return horizon timestamps for the next 72 hours."""
    start = pd.Timestamp(forecast_start)
    return pd.date_range(start=start, periods=HORIZON, freq="h")


def build_time_features(horizon_times: pd.DatetimeIndex) -> np.ndarray:
    """Cyclical time features from horizon timestamps."""
    hour = horizon_times.hour.to_numpy()
    dow = horizon_times.day_of_week.to_numpy()
    doy = horizon_times.day_of_year.to_numpy()

    hour_sin = np.sin(2 * np.pi * hour / 24.0)
    hour_cos = np.cos(2 * np.pi * hour / 24.0)
    dow_sin = np.sin(2 * np.pi * dow / 7.0)
    dow_cos = np.cos(2 * np.pi * dow / 7.0)
    doy_sin = np.sin(2 * np.pi * doy / 365.25)
    doy_cos = np.cos(2 * np.pi * doy / 365.25)

    return np.vstack([hour_sin, hour_cos, dow_sin, dow_cos, doy_sin, doy_cos]).T


def build_history_features(sensor_history_1d: np.ndarray) -> np.ndarray:
    """History-derived features for a single sensor, per horizon."""
    if sensor_history_1d.shape[0] != HISTORY_LENGTH:
        raise ValueError("sensor_history_1d must have length 672.")

    last_val = sensor_history_1d[-1]
    roll24 = sensor_history_1d[-24:]
    roll168 = sensor_history_1d[-168:]

    roll24_mean = np.nanmean(roll24)
    roll24_std = np.nanstd(roll24)
    roll168_mean = np.nanmean(roll168)
    roll168_std = np.nanstd(roll168)
    history_nan_frac = float(np.mean(np.isnan(sensor_history_1d)))

    def _slope(vals: np.ndarray) -> float:
        mask = ~np.isnan(vals)
        if mask.sum() < 2:
            return 0.0
        x = np.arange(vals.size)[mask]
        y = vals[mask]
        x_mean = x.mean()
        y_mean = y.mean()
        denom = np.sum((x - x_mean) ** 2)
        if denom < 1e-9:
            return 0.0
        return float(np.sum((x - x_mean) * (y - y_mean)) / denom)

    slope_24 = _slope(roll24)
    slope_168 = _slope(roll168)
    last_val_safe = np.nan_to_num(
        last_val, nan=roll24_mean if np.isfinite(roll24_mean) else 0.0
    )

    feats = []
    for h in range(HORIZON):
        # A lag relative to t+h is in the history only when lag > h.
        lags = [
            sensor_history_1d[HISTORY_LENGTH - lag + h] if lag > h else np.nan
            for lag in (1, 24, 48, 72, 168, 336, 504, 672)
        ]
        daily_vals = lags[1:4]
        weekly_vals = lags[4:]
        anchor_daily_mean = (
            np.nanmean(daily_vals) if np.any(~np.isnan(daily_vals)) else np.nan
        )
        anchor_weekly_mean = (
            np.nanmean(weekly_vals) if np.any(~np.isnan(weekly_vals)) else np.nan
        )
        delta_last_roll24 = last_val_safe - roll24_mean
        delta_last_roll168 = last_val_safe - roll168_mean

        feats.append(
            [
                last_val,
                *lags,
                roll24_mean,
                roll24_std,
                roll168_mean,
                roll168_std,
                anchor_daily_mean,
                anchor_weekly_mean,
                delta_last_roll24,
                delta_last_roll168,
                slope_24,
                slope_168,
                history_nan_frac,
            ]
        )

    return np.array(feats, dtype=np.float32)


FORECAST_COLS = [
    "date_time",
    "station_id",
    "temperature",
    "windspeed",
    "cloud_coverage",
    "gust",
    "humidity",
    "winddirection",
    "dewpoint",
    "rain_accumulated",
    "value_date",
]


def forecast_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Average stations within each issue and target time, keeping exact issue times."""
    issue = pd.to_datetime(
        df["value_date"], format="mixed", errors="coerce", utc=True
    ).dt.tz_localize(None)
    valid = (
        pd.to_datetime(df["date_time"], format="mixed", errors="coerce", utc=True)
        .dt.tz_localize(None)
        .dt.floor("h")
    )
    values = df[WEATHER_NUMERIC_COLS].apply(pd.to_numeric, errors="coerce")
    return values.groupby([issue, valid]).mean()


def select_run(runs: pd.DataFrame, hours: pd.DatetimeIndex):
    """Use the submitted coverage rule on the last 12 eligible issues."""
    issues = runs.index.levels[0]
    end = issues.searchsorted(hours[0], side="right")
    best = None
    best_fraction = -1
    for issue in reversed(issues[max(0, end - 12) : end]):
        run = runs.loc[issue]
        aligned = run.reindex(hours)
        fraction = np.isfinite(aligned.to_numpy()).mean()
        if fraction > best_fraction:
            best, best_run, best_fraction = aligned, run, fraction
        if fraction >= 0.8:
            break
    if best is not None and best_fraction < 0.5:
        best = best_run.reindex(hours, method="nearest", tolerance=pd.Timedelta("2h"))
        if np.isfinite(best.to_numpy()).mean() < 0.5:
            return None
    return best


def build_weather_features(horizon_times, weather_forecast=None, weather_agg=None):
    hours = _normalize_hourly_index(horizon_times)
    aligned = None
    if weather_forecast is not None and weather_forecast.size:
        if weather_forecast.shape == (HORIZON, len(WEATHER_NUMERIC_COLS)):
            return np.asarray(weather_forecast, dtype=np.float32)
        runs = forecast_runs(pd.DataFrame(weather_forecast, columns=FORECAST_COLS))
        aligned = select_run(runs, hours)
    if aligned is None and weather_agg is not None:
        aligned = select_run(weather_agg, hours)
    if aligned is None:
        return np.zeros((HORIZON, len(WEATHER_NUMERIC_COLS)), dtype=np.float32)
    return aligned.ffill().bfill().fillna(0).to_numpy(dtype=np.float32)


def build_weather_obs_summary_features(
    forecast_start: str,
    weather_history: np.ndarray | None,
    obs_agg: pd.DataFrame | None = None,
) -> np.ndarray:
    """
    Returns (72, n_obs_feats). Uses API weather_history if provided, else obs_agg fallback.
    Summary stats over the past window (last, mean24, mean168) for each obs variable.
    """
    t0 = pd.to_datetime(forecast_start, errors="coerce", utc=True).tz_localize(None)
    hist_index = pd.date_range(
        end=t0 - pd.Timedelta(hours=1), periods=HISTORY_LENGTH, freq="h"
    )

    if weather_history is not None and weather_history.size:
        if weather_history.shape[1] == len(WEATHER_OBS_COLS):
            mat = np.array(
                weather_history[-HISTORY_LENGTH:], dtype=np.float32, copy=True
            )
        else:
            df = pd.DataFrame(weather_history)
            hours = (
                pd.to_datetime(df.iloc[:, 1], format="mixed", errors="coerce", utc=True)
                .dt.floor("h")
                .dt.tz_localize(None)
            )
            # CSV positions for t, f, r, td, rh, p and fg, in checkpoint order.
            values = df.iloc[:, [7, 2, 13, 11, 10, 12, 3]].apply(
                pd.to_numeric, errors="coerce"
            )
            obs_agg = values.groupby(hours).mean()
            mat = (
                obs_agg.reindex(hist_index)
                .ffill()
                .bfill()
                .to_numpy(dtype=np.float32, copy=True)
            )
    elif obs_agg is not None:
        mat = (
            obs_agg[WEATHER_OBS_COLS]
            .reindex(hist_index)
            .ffill()
            .bfill()
            .to_numpy(dtype=np.float32, copy=True)
        )
    else:
        return np.zeros((HORIZON, len(WEATHER_OBS_COLS) * 3), dtype=np.float32)

    # Keep float32 reductions in the same order for CSV and API inputs.
    mat = np.ascontiguousarray(mat)
    # Fill missing measurements using only the reindexed history window.
    mat[:, np.isnan(mat).all(axis=0)] = 0
    col_means = np.nanmean(mat, axis=0)
    mat = np.where(np.isnan(mat), col_means, mat)
    last = mat[-1]
    mean24 = np.nanmean(mat[-24:], axis=0)
    mean168 = np.nanmean(mat[-168:], axis=0)

    # Final NaN cleanup
    last = np.nan_to_num(last, nan=0.0)
    mean24 = np.nan_to_num(mean24, nan=0.0)
    mean168 = np.nan_to_num(mean168, nan=0.0)

    feats_1d = np.concatenate([last, mean24, mean168], axis=0).astype(np.float32)

    return np.repeat(feats_1d[None, :], HORIZON, axis=0)


def load_weather(data_dir: Path):
    runs = pd.read_csv(
        data_dir / "forecast_runs.csv", index_col=[0, 1], parse_dates=[0, 1]
    ).sort_index()
    obs = pd.read_csv(data_dir / "weather_obs_agg.csv", index_col=0, parse_dates=[0])
    return runs[WEATHER_NUMERIC_COLS], obs[WEATHER_OBS_COLS]


def shared_features(
    timestamp, weather_forecast=None, weather_history=None, runs=None, observations=None
):
    """Time, weather and seasonal features shared by all 45 sensors."""
    hours = build_horizon_times(timestamp)
    weather = build_weather_features(hours, weather_forecast, runs)
    obs = build_weather_obs_summary_features(timestamp, weather_history, observations)
    angle = 2 * np.pi * hours[0].day_of_year / 365.25
    season = np.full((HORIZON, 2), [np.sin(angle), np.cos(angle)], dtype=np.float32)
    return build_time_features(hours), weather, obs, season


def sensor_features(history, shared):
    time, weather, obs, season = shared
    return np.hstack([time, build_history_features(history), weather, obs, season])


def normalize(features, mean, std):
    return np.nan_to_num((features - mean) / std, nan=0.0)
