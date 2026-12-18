#!/usr/bin/env python3
"""
Train tabular models from precomputed features.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ARTIFACTS_DIR, CONFIG_DIR, SPLIT_DIR
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from networks import build_mlp
from scripts.eval_utils import (
    load_split_indices,
    macro_f1,
    report_per_class_f1,
    weighted_f1,
)


def train_torch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    params: dict,
    class_weight: np.ndarray | None,
    seed: int,
):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    torch.set_num_threads(4)

    lr = float(params.get("lr", 1e-3))
    weight_decay = float(params.get("weight_decay", 1e-4))
    batch_size = int(params.get("batch_size", 128))
    epochs = int(params.get("epochs", 200))
    patience = int(params.get("patience", 20))
    label_smoothing = float(params.get("label_smoothing", 0.0))
    max_grad_norm = params.get("max_grad_norm", None)

    mean = X_train.mean(axis=0, dtype=np.float64)
    std = X_train.std(axis=0, dtype=np.float64)
    std = np.maximum(std, 1e-6)
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_train_t = torch.from_numpy(X_train.astype(np.float32, copy=False))
    y_train_t = torch.from_numpy(y_train.astype(np.int64, copy=False))
    X_val_t = torch.from_numpy(X_val.astype(np.float32, copy=False))

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    model = build_mlp(params, X_train.shape[1], num_classes)
    loss_kwargs = {"label_smoothing": label_smoothing}
    if class_weight is not None:
        loss_kwargs["weight"] = torch.from_numpy(class_weight.astype(np.float32))
    criterion = nn.CrossEntropyLoss(**loss_kwargs)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_wf1 = -1.0
    best_epoch = -1
    best_state = None
    patience_left = patience

    def eval_val():
        model.eval()
        with torch.no_grad():
            logits = model(X_val_t)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        pred = np.argmax(probs, axis=1)
        wf1 = weighted_f1(y_val, pred)
        mf1 = macro_f1(y_val, pred)
        return probs, wf1, mf1

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            if max_grad_norm:
                nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
            optimizer.step()

        _, wf1, _ = eval_val()
        if wf1 > best_wf1:
            best_wf1 = wf1
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    probs, wf1, mf1 = eval_val()
    return model, probs, wf1, mf1, best_epoch, mean, std


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["extratrees", "lgbm", "torch_mlp"], required=True
    )
    parser.add_argument("--params_json", type=Path)
    parser.add_argument("--split_dir", type=Path, default=SPLIT_DIR)
    parser.add_argument(
        "--features_path",
        type=Path,
        default=ARTIFACTS_DIR / "features/x_tabular_v3.npy",
    )
    parser.add_argument(
        "--labels_path", type=Path, default=ARTIFACTS_DIR / "features/y.npy"
    )
    parser.add_argument("--out_dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight_power", type=float, default=0.25)
    args = parser.parse_args()
    out = args.out_dir or ARTIFACTS_DIR / args.model
    path = args.params_json or CONFIG_DIR / f"{args.model}.json"
    params = json.loads(path.read_text())
    params.setdefault("random_state", args.seed)
    X_all = np.load(args.features_path)
    y_all = np.load(args.labels_path)
    train_idx, val_idx = load_split_indices(args.split_dir)
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    counts = np.bincount(y_train, minlength=71).astype(np.float32)
    class_weight = 1.0 / np.power(np.maximum(counts, 1.0), args.weight_power)
    out.mkdir(parents=True, exist_ok=True)
    if args.model == "torch_mlp":
        import torch

        if not params.get("standardize", True):
            raise ValueError("The submitted MLP requires standardization")
        model, probs, wf1, mf1, best, mean, std = train_torch_mlp(
            X_train, y_train, X_val, y_val, 71, params, class_weight, args.seed
        )
        torch.save(model.state_dict(), out / "model.pt")
        np.savez(
            out / "standardize.npz",
            mean=mean.astype(np.float32),
            std=std.astype(np.float32),
        )
    else:
        sample_weight = class_weight[y_train]
        sample_weight /= sample_weight.mean()
        fit_kwargs = {}
        if args.model == "lgbm":
            model = LGBMClassifier(**params)
            val_weight = class_weight[y_val]
            val_weight /= val_weight.mean()
            fit_kwargs = {
                "eval_set": [(X_val, y_val)],
                "eval_metric": "multi_logloss",
                "eval_sample_weight": [val_weight],
                "callbacks": [
                    early_stopping(50, verbose=False),
                    log_evaluation(period=50),
                ],
            }
        else:
            model = ExtraTreesClassifier(**params)
        model.fit(X_train, y_train, sample_weight=sample_weight, **fit_kwargs)
        probs = model.predict_proba(X_val)
        wf1 = weighted_f1(y_val, probs.argmax(1))
        mf1 = macro_f1(y_val, probs.argmax(1))
        best = getattr(model, "best_iteration_", None)
        joblib.dump(model, out / "model.joblib")
    np.save(out / "val_probs.npy", probs.astype(np.float32))
    meta = {
        "model": args.model,
        "params_used": params,
        "standardize": args.model == "torch_mlp",
        "feature_version": "v3",
        "weighted_f1": wf1,
        "macro_f1": mf1,
        "best_iteration": best,
        "worst_classes": report_per_class_f1(y_val, probs.argmax(1)),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{args.model} validation weighted F1 {wf1:.4f}, macro F1 {mf1:.4f}")


if __name__ == "__main__":
    main()
