"""
Utility functions for hot water demand forecasting.
"""

import numpy as np
from feature_utils import HISTORY_LENGTH, HORIZON, N_SENSORS


def _ffill_1d(arr: np.ndarray) -> np.ndarray:
    out = arr.copy()
    mask = ~np.isnan(out)
    if not np.any(mask):
        return out
    idx = np.where(mask, np.arange(out.size), 0)
    np.maximum.accumulate(idx, out=idx)
    return out[idx]


def _bfill_1d(arr: np.ndarray) -> np.ndarray:
    return _ffill_1d(arr[::-1])[::-1]


def normalize_timestamps(timestamps: np.ndarray) -> np.ndarray:
    """
    Normalize timestamps to string array (bytes -> str, objects -> str).
    """
    if timestamps.dtype.kind in {"S", "O", "U"}:
        ts_list = []
        for ts in timestamps:
            if isinstance(ts, bytes):
                ts_list.append(ts.decode("utf-8"))
            else:
                ts_list.append(str(ts))
        return np.array(ts_list)
    return timestamps.astype(str)


def compute_baseline_predictions(X: np.ndarray) -> np.ndarray:
    """
    Generate baseline predictions using lag-72.

    Args:
        X: Input history, shape (n_samples, 672, 45) or (672, 45)

    Returns:
        Predictions, shape (n_samples, 72, 45) or (72, 45)
    """
    single_sample = X.ndim == 2
    if single_sample:
        X = X[np.newaxis, :]

    baseline = X[:, HISTORY_LENGTH - HORIZON : HISTORY_LENGTH, :].copy()

    sensor_means = np.nanmean(X, axis=(0, 1))
    sensor_means = np.where(np.isnan(sensor_means), 0.0, sensor_means)

    n_samples = baseline.shape[0]
    for i in range(n_samples):
        for s in range(N_SENSORS):
            v = baseline[i, :, s]
            if np.isnan(v).any():
                v = _ffill_1d(v)
                v = _bfill_1d(v)
                if np.isnan(v).any():
                    v = np.where(np.isnan(v), sensor_means[s], v)
                baseline[i, :, s] = v

    if single_sample:
        return baseline[0]
    return baseline


def compute_score(y_true: np.ndarray, y_pred: np.ndarray, X: np.ndarray) -> float:
    """
    Compute the competition score.

    The score is a weighted average of per-sensor skill scores.
    Skill = 1 - (RMSE_model / RMSE_baseline)

    Sensors are weighted by sqrt(mean_flow).

    Args:
        y_true: Ground truth, shape (n_samples, 72, 45)
        y_pred: Predictions, shape (n_samples, 72, 45)
        X: Input history, shape (n_samples, 672, 45)

    Returns:
        Score (0 = baseline performance, higher = better)
    """
    # Generate baseline predictions
    y_baseline = compute_baseline_predictions(X)

    # Flatten to (n_samples * horizon, n_sensors)
    y_true_flat = y_true.reshape(-1, N_SENSORS)
    y_pred_flat = y_pred.reshape(-1, N_SENSORS)
    y_baseline_flat = y_baseline.reshape(-1, N_SENSORS)

    # Compute weights based on sqrt of mean flow
    mean_flows = np.abs(y_true_flat).mean(axis=0)
    sqrt_flows = np.sqrt(mean_flows + 1e-6)
    weights = sqrt_flows / sqrt_flows.sum()

    # Compute skill per sensor
    skills = []
    for s in range(N_SENSORS):
        rmse_model = np.sqrt(np.mean((y_true_flat[:, s] - y_pred_flat[:, s]) ** 2))
        rmse_baseline = np.sqrt(
            np.mean((y_true_flat[:, s] - y_baseline_flat[:, s]) ** 2)
        )

        if (
            (not np.isfinite(rmse_model))
            or (not np.isfinite(rmse_baseline))
            or rmse_baseline <= 1e-6
        ):
            skill = 0.0
        else:
            skill = 1 - rmse_model / rmse_baseline

        skills.append(skill)

    skills = np.nan_to_num(np.array(skills), nan=0.0, posinf=0.0, neginf=0.0)
    score_raw = np.sum(skills * weights)
    if not np.isfinite(score_raw):
        score_raw = 0.0
    score = float(score_raw)

    return score
