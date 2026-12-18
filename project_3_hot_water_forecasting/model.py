"""Per-sensor LightGBM and ExtraTrees forecasts for the competition API."""

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from feature_utils import (
    HISTORY_LENGTH,
    HORIZON,
    N_SENSORS,
    load_weather,
    normalize,
    sensor_features,
    shared_features,
)

ROOT = Path(__file__).resolve().parent


def load_bundle(directory):
    models = joblib.load(directory / "models.joblib")
    if len(models) != N_SENSORS or any(not hasattr(m, "predict") for m in models):
        raise ValueError(f"Expected {N_SENSORS} fitted sensor models in {directory}")
    # Keep the original object dtype for historical bundles. Casting before
    # normalization changes how missing lags reach the fitted trees.
    with np.load(directory / "norm_stats.npz", allow_pickle=True) as stats:
        means = stats["feature_means"]
        stds = stats["feature_stds"]
    if (
        means.shape != (N_SENSORS, 54)
        or stds.shape != means.shape
        or not np.isfinite(means.astype(float)).all()
        or not np.isfinite(stds.astype(float)).all()
        or (stds <= 0).any()
    ):
        raise ValueError(f"Invalid sensor normalization in {directory}")
    return models, means, stds


@lru_cache(maxsize=1)
def load_ensemble():
    cfg = json.loads((ROOT / "configs/ensemble.json").read_text())
    if (
        cfg["models"] != ["lgbm", "extratrees"]
        or cfg["weights"] != [0.5, 0.5]
        or cfg["total_idx"] != 44
        or cfg["reconcile_beta"] != 0
    ):
        raise ValueError("Expected the submitted equal blend without reconciliation")
    return [
        (weight, load_bundle(ROOT / "artifacts" / name))
        for name, weight in zip(cfg["models"], cfg["weights"])
    ]


@lru_cache(maxsize=1)
def local_weather():
    return load_weather(ROOT / "data")


def predict(
    sensor_history: np.ndarray,
    timestamp: str,
    weather_forecast: np.ndarray | None = None,
    weather_history: np.ndarray | None = None,
) -> np.ndarray:
    """Predict 72 hours starting at timestamp, given the preceding 672 hours."""
    if sensor_history.shape != (HISTORY_LENGTH, N_SENSORS):
        raise ValueError(f"Expected ({HISTORY_LENGTH}, {N_SENSORS}) sensor history")
    ensemble = load_ensemble()
    runs = observations = None
    if (ROOT / "data/forecast_runs.csv").exists() and (
        ROOT / "data/weather_obs_agg.csv"
    ).exists():
        runs, observations = local_weather()
    shared = shared_features(
        timestamp, weather_forecast, weather_history, runs, observations
    )
    result = np.zeros((HORIZON, N_SENSORS), dtype=np.float32)
    for sensor in range(N_SENSORS):
        features = sensor_features(sensor_history[:, sensor], shared)
        for weight, (models, means, stds) in ensemble:
            x = normalize(features, means[sensor], stds[sensor])
            pred = np.asarray(models[sensor].predict(x), dtype=np.float32)
            if pred.shape != (HORIZON,) or not np.isfinite(pred).all():
                raise ValueError(f"Invalid predictions for sensor {sensor}")
            result[:, sensor] += weight * np.maximum(pred, 0)
    return result
