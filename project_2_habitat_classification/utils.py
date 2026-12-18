"""
Utility functions for habitat classification.
"""

import base64
from pathlib import Path

import numpy as np
import pandas as pd


def decode_patch(encoded: str) -> np.ndarray:
    """
    Decode base64 string to numpy array.

    Args:
        encoded: base64-encoded string representing a (15, 35, 35) float32 array

    Returns:
        numpy array of shape (15, 35, 35)
    """
    patch_bytes = base64.b64decode(encoded)
    patch = np.frombuffer(patch_bytes, dtype=np.float32)
    if patch.size != 15 * 35 * 35:
        raise ValueError(f"Invalid patch size: {patch.size}")
    return patch.reshape(15, 35, 35)


def encode_patch(patch: np.ndarray) -> str:
    """
    Encode numpy array to base64 string.

    Args:
        patch: numpy array of shape (15, 35, 35)

    Returns:
        base64-encoded string
    """
    patch_float32 = patch.astype(np.float32)
    return base64.b64encode(patch_float32.tobytes()).decode("utf-8")


def load_labels(data_dir: Path):
    """Rows in patches.npy follow sample_id, not the pre-split original_idx."""
    labels = pd.read_csv(data_dir / "train.csv")
    if not np.array_equal(labels["sample_id"], np.arange(len(labels))):
        raise ValueError("Expected consecutive sample_id values in archive order")
    y = labels["vistgerd_idx"].to_numpy()
    if not np.array_equal(np.unique(y), np.arange(71)):
        raise ValueError("Expected labels 0 through 70")
    return y
