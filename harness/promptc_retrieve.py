"""Off-the-shelf sentence retrievers for the budget arm.

Nothing custom: `rank_bm25` Okapi for lexical retrieval, and
`sentence-transformers/all-MiniLM-L6-v2` (or `BAAI/bge-small-en-v1.5`) encoded
with the standard sentence-transformers recipe - mean pooling over the token
embeddings under the attention mask, then L2 normalisation, score = cosine.

Both return one score per unit, higher is better.
"""

from __future__ import annotations

import re

import numpy as np

_WORD = re.compile(r"[a-z0-9]+")
MODELS = {"dense": "sentence-transformers/all-MiniLM-L6-v2",
          "bge": "BAAI/bge-small-en-v1.5"}
_cache: dict[str, tuple] = {}


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def bm25_scores(units: list[str], query: str) -> list[float]:
    from rank_bm25 import BM25Okapi
    corpus = [words(u) for u in units]
    bm = BM25Okapi(corpus)
    return [float(x) for x in bm.get_scores(words(query))]


def _encoder(kind: str):
    if kind in _cache:
        return _cache[kind]
    import torch
    from transformers import AutoModel, AutoTokenizer
    mid = MODELS[kind]
    tok = AutoTokenizer.from_pretrained(mid)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(mid).to(dev).eval()
    _cache[kind] = (tok, model, dev, torch)
    return _cache[kind]


def _embed(texts: list[str], kind: str = "dense", bs: int = 64) -> np.ndarray:
    tok, model, dev, torch = _encoder(kind)
    out_all = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True,
                      max_length=256, return_tensors="pt").to(dev)
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
            pooled = (out * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
            out_all.append(torch.nn.functional.normalize(pooled, dim=-1)
                           .float().cpu().numpy())
    return np.concatenate(out_all, 0) if out_all else np.zeros((0, 384), np.float32)


def dense_scores(units: list[str], query: str, kind: str = "dense") -> list[float]:
    u = _embed(units, kind)
    q = _embed([query], kind)[0]
    return [float(x) for x in (u @ q)]
