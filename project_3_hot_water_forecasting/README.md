# Hot water demand forecasting

Forecast 72 hourly readings for 44 sensors and the network total from the preceding 672 hours and available weather data. My submission scored **0.34 skill on the competition test leaderboard**.

Each sensor has a LightGBM model and an ExtraTrees model. Both use time, lag, rolling, weather and seasonal features with per-sensor normalization. The [submitted ensemble](configs/ensemble.json) clips each forecast at zero and averages the two with equal weights. The total is at index 44 and reconciliation is off (`reconcile_beta = 0.0`).

## Setup

Run from this directory with Python 3.12. The tests use small synthetic fixtures.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

## Data and training

The preparation scripts read the three [competition archives](data/README.md) directly. The window builder starts on 1 July 2022, advances one day at a time and skips incomplete targets.

```bash
python scripts/build_weather_agg.py
python scripts/build_train_full.py
python scripts/train_models.py
```

The original training script pooled forecasts for each target hour across issue times. New runs keep the issue times and use the same selection rule as inference. Forecasts must have been issued by the first prediction hour. Observation summaries use only earlier hours. This correction can change the results of retraining.

The trainer reads [LightGBM](configs/lgbm.json) and [ExtraTrees](configs/extratrees.json) settings and writes `models.joblib` and `norm_stats.npz` under both `artifacts/lgbm/` and `artifacts/extratrees/`. The original weights are untracked. You can restore trusted bundles at those paths and skip training. Each bundle needs all 45 models and their normalization statistics.

## Evaluation and API

After preparation and training, run `python scripts/eval_quick.py --max-samples 10`. This is a **biased training-period sanity check**. It compares per-sensor RMSE with a lag-72 baseline and weights the skill scores by the square root of mean absolute flow.

Run `python api.py` on port 8080. The server loads both bundles at startup unless `MODEL_WARMUP=0` defers loading to the first prediction.

`POST /predict` accepts `sensor_history` of shape `(672, 45)` and an ISO 8601 `timestamp` for the first forecast hour. Optional `weather_forecast` and `weather_history` contain station rows in the [original column order](api.py), with 11 and 21 fields respectively. When weather is omitted the model uses prepared local aggregates where available and zeros for unavailable weather features. The response field `predictions` has shape `(72, 45)`.
