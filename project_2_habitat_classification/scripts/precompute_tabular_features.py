#!/usr/bin/env python3
"""
Precompute tabular features for all samples.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ARTIFACTS_DIR, DATA_DIR, TRAIN_DIR
from feature_utils import extract_tabular_features_v3
from utils import load_labels


def main():
    patches = np.load(TRAIN_DIR / "patches.npy", mmap_mode="r")
    labels = load_labels(DATA_DIR)
    if len(patches) != len(labels):
        raise ValueError("Patch count does not match data/train.csv")
    features = np.stack([extract_tabular_features_v3(patch) for patch in patches])
    out = ARTIFACTS_DIR / "features"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "x_tabular_v3.npy", features)
    np.save(out / "y.npy", labels.astype(np.int64))
    print(f"Saved {features.shape} v3 features and labels to {out}")


if __name__ == "__main__":
    main()
