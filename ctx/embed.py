"""Sentence embeddings and cross-encoder scores. Notebooks 04 and 05 build both by hand."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

BI = "sentence-transformers/all-MiniLM-L6-v2"          # 22M parameters, 384 numbers
CROSS = "cross-encoder/ms-marco-MiniLM-L6-v2"          # 22M parameters, one score
STORE = Path(__file__).resolve().parent.parent / "data" / "embeddings"


def pick_device():
    import torch
    return ("mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available() else "cpu")


@lru_cache
def _load(name, cross):
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    cls = AutoModelForSequenceClassification if cross else AutoModel
    return AutoTokenizer.from_pretrained(name), cls.from_pretrained(name).to(pick_device()).eval()


def embed(texts, batch_size=64, store=False) -> np.ndarray:
    """Unit-length vectors, one row per text. store=True keeps them on disk."""
    import torch
    texts = list(texts)
    key = hashlib.sha256("\0".join([BI, *texts]).encode()).hexdigest()[:24]
    path = STORE / f"{key}.npy"
    if store and path.exists():
        return np.load(path)
    tok, model = _load(BI, False)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros((len(texts), model.config.hidden_size), np.float32)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=256,
                  return_tensors="pt").to(model.device)
        with torch.no_grad():
            h = model(**enc).last_hidden_state
        m = enc["attention_mask"][..., None]
        v = (h * m).sum(1) / m.sum(1)
        out[idx] = torch.nn.functional.normalize(v, dim=-1).cpu().numpy()
    if store:
        STORE.mkdir(parents=True, exist_ok=True)
        np.save(path, out)
    return out


def cross_scores(query, texts, batch_size=32) -> np.ndarray:
    """One relevance score per text. The model reads the query and the text together."""
    import torch
    tok, model = _load(CROSS, True)
    out = []
    for s in range(0, len(texts), batch_size):
        part = texts[s:s + batch_size]
        enc = tok([query] * len(part), part, padding=True, truncation=True, max_length=384,
                  return_tensors="pt").to(model.device)
        with torch.no_grad():
            out.append(model(**enc).logits[:, 0].cpu().numpy())
    return np.concatenate(out)
