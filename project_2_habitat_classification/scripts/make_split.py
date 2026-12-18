#!/usr/bin/env python3
"""
Create a stratified train/val split with rare-class handling.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR, SPLIT_DIR
from utils import load_labels


def main():
    seed = 42
    val_frac = 0.15
    rare_threshold = 3

    labels = load_labels(DATA_DIR)
    rng = np.random.default_rng(seed)
    train_idx = []
    val_idx = []

    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0]
        rng.shuffle(cls_idx)
        n = len(cls_idx)

        if n < rare_threshold:
            train_idx.extend(cls_idx.tolist())
            continue

        n_val = max(1, round(n * val_frac))
        val_idx.extend(cls_idx[:n_val].tolist())
        train_idx.extend(cls_idx[n_val:].tolist())

    train_idx = np.array(train_idx, dtype=np.int64)
    val_idx = np.array(val_idx, dtype=np.int64)

    out_dir = SPLIT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "train_idx.npy", train_idx)
    np.save(out_dir / "val_idx.npy", val_idx)

    print(f"Saved train_idx.npy: {len(train_idx)}")
    print(f"Saved val_idx.npy: {len(val_idx)}")
    print(f"Output dir: {out_dir}")


if __name__ == "__main__":
    main()
