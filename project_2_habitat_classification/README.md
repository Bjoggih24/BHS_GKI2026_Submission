# Icelandic habitat classification

Each 35 by 35 pixel patch has 12 Sentinel-2 bands plus elevation, slope and aspect. The task is to predict one of 71 habitat classes. My submission scored **0.3899 weighted F1 on validation and 0.39 on test** on the competition leaderboard.

The [submitted ensemble](configs/ensemble.json) averages class probabilities. ExtraTrees, LightGBM and a PyTorch MLP use 954 v3 features, including spectral indices, terrain statistics and pooled grids. The small CNN uses all 15 original channels, standardized on the training split, with no log transform or augmentation.

## Setup

Run from this directory with Python 3.12. The tests use synthetic checkpoints.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

## Data and training

```bash
python scripts/prepare_train_data.py
python scripts/make_split.py
python scripts/precompute_tabular_features.py
python scripts/train_tabular.py --model extratrees
python scripts/train_tabular.py --model lgbm
python scripts/train_tabular.py --model torch_mlp
python scripts/train_cnn.py
```

Preparation joins the two archives in order and checks the 5,186 patches against `sample_id` in [train.csv](data/train.csv). The seed 42 split keeps classes with fewer than three examples in training. The trainers read the [submitted settings](configs/) and report local validation F1. The CNN uses seed 5.

The original weights are untracked. Training writes directly to these inference locations. To use existing trusted artifacts, restore the same files.

| Directory | Required files |
| --- | --- |
| `artifacts/extratrees/` | `model.joblib` |
| `artifacts/lgbm/` | `model.joblib` |
| `artifacts/torch_mlp/` | `model.pt`, `meta.json`, `standardize.npz` |
| `artifacts/small_cnn/` | `model.pt`, `norm.npz` |

## Evaluation and API

The original internal tuning score was 0.4105493 weighted F1. This used the same validation split as weight selection. After training all four models, `python scripts/tune_ensemble.py` scores the submitted blend and writes optional new weights to `artifacts/tuned_ensemble.json`. It leaves the submitted weights unchanged.

Run `python api.py` on port 4321. To use the local weights, run `ENSEMBLE_CONFIG=artifacts/tuned_ensemble.json python api.py` instead. Relative configuration paths resolve from this directory.

`POST /predict` accepts a JSON field `patch` containing base64-encoded float32 bytes in shape `(15, 35, 35)`. Use [encode_patch](utils.py) to prepare it. The response field `prediction` is an integer from 0 to 70.
