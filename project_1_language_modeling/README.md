# Byte-level language modeling

Given a sequence of UTF-8 bytes, predict the next byte. My submission scored **1.5478 bits per byte on validation and 1.51 on test** on the competition leaderboard.

The [submitted configuration](submission/gru_config.json) uses 256-dimensional embeddings, one GRU layer with 544 hidden units and up to 256 bytes of context. The cache weight is zero. Each weight tensor is stored as int8 values with a float16 scale. The standalone [evaluator](submission/model.py) runs on CPU.

## Setup

Run from this directory with Python 3.12. The tests train a tiny GRU on synthetic text without downloading the corpus.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

## Data and training

If you already have the original weights, put them in `submission/gru_weights.npz` alongside the matching configuration and skip to packaging.

For a new run, the first command downloads the full IGC-2024 corpus from Hugging Face. The second reserves 2% of documents for local validation and 1% for testing.

```bash
python scripts/create_dataset.py
python scripts/make_split.py
```

New runs select documents from `data/splits/train_idx.json` before applying the document limit. The competition training loader sampled directly from the dataset, so its local validation documents may have overlapped with training.

This example uses the submitted architecture. The original run lasted roughly 40 to 50 epochs. Training writes the weights and configuration to `submission/` and a checkpoint to `checkpoints/gru_ckpt.pt`.

```bash
python scripts/train_tiny_gru.py --max-docs 150000 --epochs 40 \
  --samples-per-epoch 1000000 --seq-len 256 --batch-size 256 \
  --embed-dim 256 --hidden-dim 544 --layers 1 --lr 6e-4 \
  --cache-weight 0 --device cuda --amp
```

For CPU training use `--device cpu` and omit `--amp`.

## Packaging and evaluation

```bash
python scripts/create_submission.py
python scripts/check_submission.py
```

Both commands use the original checker's limits of 1 MiB compressed and 50 MiB unpacked. The ZIP contains only `model.py`, `gru_config.json` and `gru_weights.npz`. The checker runs the extracted GRU on 1,024 contexts. Only check archives you trust.

With the dataset and splits available, run `python scripts/score_local.py` to estimate BPB at randomly sampled positions in local validation documents. This estimate is separate from the competition scores.
