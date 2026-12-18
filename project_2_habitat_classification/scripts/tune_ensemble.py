#!/usr/bin/env python3
"""
Optionally tune the four validation probability weights with coordinate ascent.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ARTIFACTS_DIR, CONFIG_DIR, SPLIT_DIR
from scripts.eval_utils import load_split_indices, weighted_f1


def _blend_probs(probs_list: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    blended = np.zeros_like(probs_list[0], dtype=np.float32)
    for p, w in zip(probs_list, weights):
        blended += p.astype(np.float32) * float(w)
    return blended


def _score_probs(y_val: np.ndarray, probs: np.ndarray) -> float:
    preds = np.argmax(probs, axis=1)
    return float(weighted_f1(y_val, preds))


def _normalize(weights: np.ndarray) -> np.ndarray:
    total = float(weights.sum())
    if total <= 0:
        raise ValueError("Weights must sum to a positive value.")
    return weights / total


def coordinate_ascent(
    y_val: np.ndarray,
    probs_list: list[np.ndarray],
    init_weights: np.ndarray,
    step: float,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, float]:
    weights = _normalize(init_weights.copy())
    best_score = _score_probs(y_val, _blend_probs(probs_list, weights))
    print("\n== Coordinate ascent ==")
    print(f"  start wf1={best_score:.4f} | weights={weights.round(4).tolist()}")

    for iteration in range(1, max_iter + 1):
        improved = False
        for i in range(len(weights)):
            current = weights[i]
            candidates = np.clip(
                np.array([current - step, current, current + step]), 0.0, 1.0
            )

            best_local_score = best_score
            for cand in candidates:
                if len(weights) == 1:
                    trial = np.array([1.0], dtype=np.float32)
                else:
                    if current >= 1.0:
                        trial = weights.copy()
                    else:
                        scale = (1.0 - cand) / max(1e-12, 1.0 - current)
                        trial = weights.copy()
                        trial[i] = cand
                        for j in range(len(weights)):
                            if j != i:
                                trial[j] = trial[j] * scale
                    trial = _normalize(trial)
                score = _score_probs(y_val, _blend_probs(probs_list, trial))
                if score > best_local_score + tol:
                    best_local_score = score

                    best_trial = trial

            if best_local_score > best_score + tol:
                weights = best_trial
                best_score = best_local_score
                improved = True
        print(
            f"  iter {iteration:02d} | wf1={best_score:.4f} | weights={weights.round(4).tolist()}"
        )
        if not improved:
            print("  no improvement, stopping.")
            break

    return weights, best_score


def main():
    cfg = json.loads((CONFIG_DIR / "ensemble.json").read_text())
    _, val_idx = load_split_indices(SPLIT_DIR)
    y = np.load(ARTIFACTS_DIR / "features/y.npy")[val_idx]
    models = cfg["models"]
    probs = [np.load(ARTIFACTS_DIR / e["name"] / "val_probs.npy") for e in models]
    if any(p.shape != (len(y), 71) for p in probs):
        raise ValueError("Expected one probability vector per validation sample")
    submitted = np.array([e["weight"] for e in models], dtype=np.float32)
    print(
        "Local weighted F1 with submitted weights",
        _score_probs(y, _blend_probs(probs, submitted)),
    )
    weights, score = coordinate_ascent(
        y,
        probs,
        np.ones(len(models), dtype=np.float32),
        step=0.02,
        max_iter=25,
        tol=1e-5,
    )
    for entry, w in zip(models, weights):
        entry["weight"] = float(w)
    cfg.update(internal_weighted_f1=score, note="Local coordinate ascent")
    path = ARTIFACTS_DIR / "tuned_ensemble.json"
    path.write_text(json.dumps(cfg, indent=2))
    print(f"Saved local weights to {path}")


if __name__ == "__main__":
    main()
