#!/usr/bin/env python3
"""
Prepare training data files required by the pipeline.

This script:
1) Extracts train_data_part1.zip and train_data_part2.zip into data/train/
2) Concatenates patches_part1.npy and patches_part2.npy into patches.npy
"""

import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR, TRAIN_DIR
from utils import load_labels


def main():
    labels = load_labels(DATA_DIR)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    parts = []
    for i in (1, 2):
        with zipfile.ZipFile(DATA_DIR / f"train_data_part{i}.zip") as archive:
            path = archive.extract(f"train/patches_part{i}.npy", DATA_DIR)
        parts.append(np.load(path, mmap_mode="r"))
    patches = np.concatenate(parts, axis=0)
    if patches.shape != (len(labels), 15, 35, 35) or patches.dtype != np.float32:
        raise ValueError(f"Unexpected patch array {patches.shape}, {patches.dtype}")
    out_path = TRAIN_DIR / "patches.npy"
    np.save(out_path, patches)

    print(f"Saved {out_path} with shape {patches.shape} and dtype {patches.dtype}")


if __name__ == "__main__":
    main()
