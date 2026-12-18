"""Self-contained CPU evaluator for the quantized next-byte GRU."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class TinyGRU(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, layers: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, lengths=None):
        emb = self.embed(x)
        if lengths is not None:
            if int(lengths.min()) != x.size(1):
                emb = pack_padded_sequence(
                    emb, lengths.cpu(), batch_first=True, enforce_sorted=False
                )
            _, hidden = self.gru(emb)
            return self.fc(hidden[-1])
        out, _ = self.gru(emb)
        logits = self.fc(out)
        return logits


class Model:
    def __init__(self, submission_dir: Path):
        cfg = json.loads((submission_dir / "gru_config.json").read_text())
        model = TinyGRU(256, cfg["embed_dim"], cfg["hidden_dim"], cfg["layers"])
        with np.load(submission_dir / "gru_weights.npz") as weights:
            state = {}
            for key in model.state_dict():
                q = weights[key]
                scale = weights[key + "__scale"]
                if q.dtype != np.int8 or scale.dtype != np.float16 or scale.shape != ():
                    raise ValueError(f"Invalid quantized tensor {key}")
                state[key] = torch.from_numpy(q.astype(np.float32) * float(scale))
        model.load_state_dict(state)
        self.gru_model = model.eval()
        self.gru_config = cfg
        self.max_ctx_len = int(cfg.get("max_ctx_len", 256))
        self.cache_len = int(cfg.get("cache_len", 128))
        self.cache_weight = float(cfg.get("cache_weight", 0.0))
        print(
            f"Loaded GRU model (embed={cfg['embed_dim']}, hidden={cfg['hidden_dim']})"
        )

    def predict(self, contexts: list[list[int]]) -> list[list[float]]:
        if not contexts:
            return []

        max_len = self.max_ctx_len
        device = next(self.gru_model.parameters()).device
        batch_size = len(contexts)
        lengths = [min(len(c), max_len) for c in contexts]
        seq_len = max(lengths) if lengths else 1
        if seq_len == 0:
            seq_len = 1

        x = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
        for i, ctx in enumerate(contexts):
            tail = ctx[-max_len:] if max_len > 0 else []
            if not tail:
                continue
            x[i, : len(tail)] = torch.tensor(tail, dtype=torch.long, device=device)

        lengths_t = torch.tensor(
            [max(1, length) for length in lengths], dtype=torch.long, device=device
        )
        with torch.no_grad():
            raw_logits = self.gru_model(x, lengths_t)
            gru_logp = torch.log_softmax(raw_logits, dim=1)

        if self.cache_weight <= 0.0 or self.cache_len <= 0:
            return gru_logp.cpu().tolist()

        # Build cache counts tensor [B, 256]
        cache_len = self.cache_len
        w_cache = min(max(self.cache_weight, 0.0), 0.999)

        cache_lengths = [min(len(c), cache_len) for c in contexts]
        max_cache_len = max(cache_lengths) if cache_lengths else 1
        if max_cache_len == 0:
            return gru_logp.cpu().tolist()

        tail_tokens = torch.zeros(
            (batch_size, max_cache_len), dtype=torch.long, device=device
        )
        mask = torch.zeros(
            (batch_size, max_cache_len), dtype=torch.float32, device=device
        )
        for i, ctx in enumerate(contexts):
            if cache_lengths[i] == 0:
                continue
            tail = ctx[-cache_lengths[i] :]
            tail_tokens[i, : len(tail)] = torch.tensor(
                tail, dtype=torch.long, device=device
            )
            mask[i, : len(tail)] = 1.0

        counts = torch.zeros((batch_size, 256), dtype=torch.float32, device=device)
        counts.scatter_add_(1, tail_tokens, mask)

        alpha = 0.01
        denom = counts.sum(dim=1, keepdim=True) + alpha * 256.0
        cache_logp = torch.log((counts + alpha) / denom)

        log_w_cache = math.log(w_cache)
        log_w_gru = math.log(1.0 - w_cache)
        mixed = torch.logaddexp(gru_logp + log_w_gru, cache_logp + log_w_cache)
        return mixed.cpu().tolist()
