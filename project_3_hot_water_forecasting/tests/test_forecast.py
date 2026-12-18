"""Small synthetic windows and tree ensembles, independent of local artifacts."""

import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import joblib
import model
import numpy as np
import pandas as pd
from api import app
from feature_utils import FORECAST_COLS, forecast_runs, shared_features
from lightgbm import LGBMRegressor
from scripts.build_train_full import build_windows
from sklearn.ensemble import ExtraTreesRegressor


class ForecastTest(unittest.IsolatedAsyncioTestCase):
    def test_windows_and_weather_cutoffs(self):
        hours = pd.date_range("2024-01-01", periods=745, freq="h")
        df = pd.DataFrame(
            np.repeat(np.arange(745)[:, None], 45, axis=1),
            index=hours,
            columns=[f"M{i}" for i in range(44)] + ["FRAMRENNSLI_TOTAL"],
        )
        data = build_windows(df, hours[0], hours[-1], 24)
        np.testing.assert_array_equal(data["X"][0, :, 0], np.arange(672))
        np.testing.assert_array_equal(data["y"][0, :, 0], np.arange(672, 744))
        ts = data["timestamps"][0]
        rows = [
            [str(hour), 1, v, 2, 3, None, None, "A", 4, 5, str(issue)]
            for hour in hours[672:744]
            for issue, v in [
                (hours[670], 1),
                (hours[671], 6),
                (hours[672] + pd.Timedelta(minutes=1), 999),
            ]
        ]
        obs = [
            [1, str(hour), 2, 3, 0, 0, 0, v, 0, 0, 4, 5, 6, 7] + [None] * 7
            for hour, v in [(hours[671], 8), (hours[672], 999)]
        ]
        _, forecast, summary, _ = shared_features(
            ts, np.array(rows, dtype=object), np.array(obs, dtype=object)
        )
        np.testing.assert_array_equal(forecast[:, 0], 6)
        np.testing.assert_array_equal(summary[0], [8, 2, 7, 5, 4, 6, 3] * 3)
        runs = forecast_runs(pd.DataFrame(rows, columns=FORECAST_COLS))
        np.testing.assert_array_equal(shared_features(ts, runs=runs)[1], forecast)

    def test_observation_reductions_match_for_both_array_layouts(self):
        obs = np.random.default_rng(42).random((672, 7), dtype=np.float32)
        ts = "2024-01-01"
        np.testing.assert_array_equal(
            shared_features(ts, weather_history=obs)[2],
            shared_features(ts, weather_history=np.asfortranarray(obs))[2],
        )

    async def test_normalization_blend_and_api(self):
        model.load_ensemble.cache_clear()
        self.addCleanup(model.load_ensemble.cache_clear)
        x = np.zeros((672, 45))
        x[-1] = 9
        ts = "2024-01-01T00:00:00"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(model.ROOT / "configs", root / "configs")
            with patch.object(model, "ROOT", root):
                with self.assertRaises(FileNotFoundError):
                    model.predict(x, ts)
                features = np.zeros((100, 54))
                features[50:, 6] = 2
                # Only the standardized last reading (column 6) selects the low leaf.
                for name, net, low in [
                    (
                        "lgbm",
                        LGBMRegressor(
                            n_estimators=1, learning_rate=1, verbosity=-1, n_jobs=1
                        ),
                        -2,
                    ),
                    (
                        "extratrees",
                        ExtraTreesRegressor(n_estimators=2, random_state=42),
                        8,
                    ),
                ]:
                    directory = root / "artifacts" / name
                    directory.mkdir(parents=True)
                    net.fit(features, np.repeat([low, 30], 50))
                    joblib.dump([net] * 45, directory / "models.joblib")
                    with self.assertRaises(FileNotFoundError):
                        model.predict(x, ts)
                    np.savez(
                        directory / "norm_stats.npz",
                        feature_means=np.full((45, 54), 9.0),
                        feature_stds=np.full((45, 54), 2.0),
                    )
                output = model.predict(x, ts)
                self.assertEqual(output.shape, (72, 45))
                np.testing.assert_allclose(output, 4)
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as client:
                    response = await client.post(
                        "/predict", json={"sensor_history": x.tolist(), "timestamp": ts}
                    )
                self.assertEqual(response.status_code, 200)
                np.testing.assert_array_equal(response.json()["predictions"], output)
