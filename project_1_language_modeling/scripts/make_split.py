"""Create disjoint document splits after preparing the corpus."""

import json
import random
from pathlib import Path

from datasets import load_from_disk

DATA = Path(__file__).resolve().parents[1] / "data"


def make_split(n: int, output: Path):
    indices = list(range(n))
    random.Random(1337).shuffle(indices)
    test = int(n * 0.01)
    val = int(n * 0.02)
    splits = {
        "test": indices[:test],
        "val": indices[test : test + val],
        "train": indices[test + val :],
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, idx in splits.items():
        (output / f"{name}_idx.json").write_text(json.dumps(idx))
        print(f"{name} documents {len(idx)}")


if __name__ == "__main__":
    make_split(len(load_from_disk(str(DATA / "igc_full"))), DATA / "splits")
