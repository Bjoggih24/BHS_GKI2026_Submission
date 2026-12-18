from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAIN_DIR = DATA_DIR / "train"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
SPLIT_DIR = ARTIFACTS_DIR / "split_seed42"
CONFIG_DIR = BASE_DIR / "configs"
