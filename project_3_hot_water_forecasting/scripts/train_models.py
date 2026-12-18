"""Fit the two submitted tree ensembles with per-sensor normalization."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from feature_utils import (
    N_SENSORS,
    load_weather,
    normalize,
    sensor_features,
    shared_features,
)


def train(data, weather, output, configs):
    shared = [
        shared_features(str(ts), runs=weather[0], observations=weather[1])
        for ts in data["timestamps"]
    ]
    factories = {"lgbm": LGBMRegressor, "extratrees": ExtraTreesRegressor}
    models = {name: [] for name in configs}
    means, stds = [], []
    for sensor in range(N_SENSORS):
        print(f"Sensor {sensor + 1}/{N_SENSORS}", flush=True)
        features = np.vstack(
            [
                sensor_features(x[:, sensor], common)
                for x, common in zip(data["X"], shared, strict=True)
            ]
        )
        y = data["y"][:, :, sensor].reshape(-1)
        mean = np.nanmean(features, axis=0)
        std = np.nanstd(features, axis=0)
        std[std < 1e-6] = 1.0
        means.append(mean)
        stds.append(std)
        x = normalize(features, mean, std)
        for name, params in configs.items():
            model = factories[name](**params)
            models[name].append(model.fit(x, y))

    for name, bundle in models.items():
        directory = output / name
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, directory / "models.joblib")
        np.savez(directory / "norm_stats.npz", feature_means=means, feature_stds=stds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", type=Path, default=ROOT / "data/train_full.npz")
    args = parser.parse_args()
    configs = {
        name: json.loads((ROOT / "configs" / f"{name}.json").read_text())
        for name in ("lgbm", "extratrees")
    }
    with np.load(args.train_path) as data:
        train(dict(data), load_weather(ROOT / "data"), ROOT / "artifacts", configs)


if __name__ == "__main__":
    main()
