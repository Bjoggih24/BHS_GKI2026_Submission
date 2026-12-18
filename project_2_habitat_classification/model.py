"""Weighted habitat classification using three v3 tabular models and a 15-channel CNN."""

import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import torch
from config import ARTIFACTS_DIR, BASE_DIR
from feature_utils import extract_tabular_features_v3, normalize_patch
from networks import SmallCNN, build_mlp


def load_member(entry):
    path = ARTIFACTS_DIR / entry["model_path"]
    name = entry["name"]
    if name in {"extratrees", "lgbm"}:
        model = joblib.load(path)
        if not np.array_equal(model.classes_, np.arange(71)):
            raise ValueError(f"Expected 71 ordered class probabilities from {path}")
        return model, None
    if name == "small_cnn":
        with np.load(ARTIFACTS_DIR / entry["norm_path"]) as stats:
            norm = (
                stats["mean"].astype(np.float32),
                stats["std"].astype(np.float32),
                bool(stats.get("use_log1p", False)),
            )
        model = SmallCNN(15, 71, dropout=0.0)
    elif name == "torch_mlp":
        meta = json.loads(path.with_name("meta.json").read_text())
        with np.load(path.with_name("standardize.npz")) as stats:
            norm = (stats["mean"].astype(np.float32), stats["std"].astype(np.float32))
        model = build_mlp(meta.get("params_used") or meta["params"], len(norm[0]), 71)
    else:
        raise ValueError(f"Unsupported member {name}")
    if (
        not np.isfinite(norm[0]).all()
        or not np.isfinite(norm[1]).all()
        or (norm[1] <= 0).any()
    ):
        raise ValueError(f"Invalid normalization for {path}")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval(), norm


@lru_cache(maxsize=1)
def load_ensemble(path: Path):
    """Cache only a fully loaded ensemble. A failed load can be retried."""
    cfg = json.loads(path.read_text())
    entries = cfg["models"]
    weights = np.array([e["weight"] for e in entries])
    if (
        cfg["feature_version"] != "v3"
        or len(entries) != 4
        or {e["name"] for e in entries}
        != {"extratrees", "lgbm", "torch_mlp", "small_cnn"}
    ):
        raise ValueError("Expected the four submitted members and v3 features")
    if not np.isclose(weights.sum(), 1) or (weights < 0).any():
        raise ValueError("Expected non-negative ensemble weights summing to one")
    # Keep the original float32 summation order, tabular models first.
    return [
        (e["name"], e["weight"], *load_member(e))
        for e in sorted(entries, key=lambda e: e["name"] == "small_cnn")
    ]


@torch.no_grad()
def predict_proba(patch: np.ndarray) -> np.ndarray:
    path = BASE_DIR / (
        os.environ.get("ENSEMBLE_CONFIG", "").strip() or "configs/ensemble.json"
    )
    ensemble = load_ensemble(path)
    features = extract_tabular_features_v3(patch)[None, :]
    result = np.zeros(71, dtype=np.float32)
    for name, weight, model, norm in ensemble:
        if name == "small_cnn":
            x = normalize_patch(patch, *norm)
            logits = model(torch.from_numpy(x).unsqueeze(0))
            probs = torch.softmax(logits, dim=1).numpy()[0]
        elif name == "torch_mlp":
            mean, std = norm
            logits = model(torch.from_numpy((features - mean) / std))
            probs = torch.softmax(logits, dim=1).numpy()[0]
        else:
            probs = model.predict_proba(features)[0].astype(np.float32)
        result += probs * weight
    if not np.isfinite(result).all():
        raise ValueError("Non-finite probabilities")
    return result


def predict(patch: np.ndarray) -> int:
    return int(np.argmax(predict_proba(patch)))
