"""Synthetic checkpoints for all four loading paths."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import joblib
import model
import numpy as np
import torch
from api import app
from config import CONFIG_DIR
from feature_utils import extract_tabular_features_v3
from lightgbm import LGBMClassifier
from networks import SmallCNN, build_mlp
from sklearn.ensemble import ExtraTreesClassifier
from utils import encode_patch


class HabitatTest(unittest.IsolatedAsyncioTestCase):
    async def test_checkpoint_recovery_and_api(self):
        model.load_ensemble.cache_clear()
        self.addCleanup(model.load_ensemble.cache_clear)
        torch.manual_seed(5)
        rng = np.random.default_rng(42)
        image = rng.random((15, 35, 35), dtype=np.float32)
        features = extract_tabular_features_v3(image)[None, :]
        self.assertEqual(features.shape, (1, 954))
        self.assertTrue(np.isfinite(features).all())
        x = rng.random((213, 954), dtype=np.float32)
        y = np.arange(len(x)) % 71
        with (
            TemporaryDirectory() as tmp,
            patch.object(model, "ARTIFACTS_DIR", Path(tmp)),
            patch.dict(os.environ, ENSEMBLE_CONFIG=""),
        ):
            root = Path(tmp)
            for name in ("extratrees", "lgbm", "small_cnn", "torch_mlp"):
                (root / name).mkdir()
            et = ExtraTreesClassifier(n_estimators=2, random_state=1).fit(x, y)
            gb = LGBMClassifier(n_estimators=1, verbosity=-1, n_jobs=1).fit(x, y)
            joblib.dump(et, root / "extratrees/model.joblib")
            joblib.dump(gb, root / "lgbm/model.joblib")
            params = json.loads((CONFIG_DIR / "torch_mlp.json").read_text())
            mlp = build_mlp(params, 954, 71).eval()
            torch.save(mlp.state_dict(), root / "torch_mlp/model.pt")
            (root / "torch_mlp/meta.json").write_text(
                json.dumps({"params_used": params})
            )
            np.savez(
                root / "torch_mlp/standardize.npz",
                mean=np.ones(954),
                std=np.full(954, 2),
            )
            cnn = SmallCNN(15, 71, 0.3).eval()
            np.savez(
                root / "small_cnn/norm.npz",
                mean=np.full(15, 2),
                std=np.full(15, 3),
                use_log1p=False,
            )
            with self.assertRaises(FileNotFoundError):
                model.predict(image)
            torch.save(cnn.state_dict(), root / "small_cnn/model.pt")
            with torch.no_grad():
                expected = (
                    0.25 * et.predict_proba(features)[0]
                    + 0.27714061737060547 * gb.predict_proba(features)[0]
                )
                expected += (
                    0.1559084802865982
                    * mlp(torch.from_numpy((features - 1) / 2)).softmax(1)[0].numpy()
                )
                expected += (
                    0.31695085763931274
                    * cnn(torch.from_numpy((image[None] - 2) / 3)).softmax(1)[0].numpy()
                )
            np.testing.assert_allclose(model.predict_proba(image), expected, atol=1e-7)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                response = await client.post(
                    "/predict", json={"patch": encode_patch(image)}
                )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"prediction": int(expected.argmax())})
