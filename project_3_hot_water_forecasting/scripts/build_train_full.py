"""Build daily windows from hourly readings in the original sensor archive."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from feature_utils import HISTORY_LENGTH, HORIZON, N_SENSORS


def build_windows(df, min_date, max_date, stride):
    df = df.sort_index().asfreq("h")
    if len(df.columns) != N_SENSORS or df.columns[44] != "FRAMRENNSLI_TOTAL":
        raise ValueError("Expected 44 sensors followed by total flow")
    # Preserve the competition script's conservative end cutoff.
    first = max(pd.Timestamp(min_date).floor("h"), df.index[HISTORY_LENGTH])
    last = min(pd.Timestamp(max_date).floor("h"), df.index[-HORIZON - 1])
    values = df.to_numpy(dtype=np.float32)
    histories, targets, timestamps = [], [], []
    for start in pd.date_range(first, last, freq=f"{stride}h"):
        i = df.index.get_loc(start)
        target = values[i : i + HORIZON]
        if np.isnan(target).any():
            continue
        histories.append(values[i - HISTORY_LENGTH : i])
        targets.append(target)
        timestamps.append(start.isoformat())
    if not histories:
        raise ValueError("No complete target windows")
    return {
        "X": np.stack(histories),
        "y": np.stack(targets),
        "timestamps": np.array(timestamps),
        "sensor_names": np.array(list(df.columns)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, default=24)
    parser.add_argument("--min-date", default="2022-07-01")
    parser.add_argument("--max-date", default="2024-12-31")
    parser.add_argument("--output", type=Path, default=ROOT / "data/train_full.npz")
    args = parser.parse_args()
    df = pd.read_csv(
        ROOT / "data/sensors.zip", index_col="CTime", parse_dates=["CTime"]
    )
    data = build_windows(df, args.min_date, args.max_date, args.stride)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data)
    print(f"Saved {len(data['X'])} windows to {args.output}")


if __name__ == "__main__":
    main()
