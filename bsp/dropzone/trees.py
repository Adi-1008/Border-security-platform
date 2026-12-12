"""Small in-house gradient-boosted trees (numpy for TRAINING, plain Python for inference). No ML library, no pickle.

A model is plain JSON: {"kind", "features", "base", "lr", "trees": [{"f","t","l","r","v"}...], "meta"}; its identity is
`model_id = <name>-<sha256(canonical json without 'id')[:12]>` and every prediction made with it should carry that id.
  * binary: logistic loss, Newton leaf values    -> `predict_proba`
  * regression: squared loss                     -> `predict`
Splits are exact greedy on sorted feature values; missing values (None / NaN) go LEFT at inference and are imputed with the
column median at training time (the median is stored in the model, so train and serve agree).
"""
from __future__ import annotations
import hashlib
import json
import math
from typing import Dict, List, Optional, Sequence

import numpy as np


def _fit_tree(X: np.ndarray, g: np.ndarray, h: np.ndarray, depth: int, min_leaf: int, lam: float,
              min_gain: float = 1e-7) -> dict:
    f, t, l, r, v = [], [], [], [], []

    def build(idx: np.ndarray, d: int) -> int:
        node = len(f)
        G, H = float(g[idx].sum()), float(h[idx].sum())
        f.append(-1), t.append(0.0), l.append(-1), r.append(-1), v.append(-G / (H + lam))
        if d >= depth or len(idx) < 2 * min_leaf:
            return node
        best, base = (min_gain, -1, 0.0), G * G / (H + lam)
        for j in range(X.shape[1]):
            xs = X[idx, j]
            order = np.argsort(xs, kind="stable")
            xs_s, gs, hs = xs[order], np.cumsum(g[idx][order]), np.cumsum(h[idx][order])
            n = len(xs_s)
            lo, hi = min_leaf - 1, n - min_leaf
            if hi <= lo:
                continue
            pos = np.arange(lo, hi)
            ok = xs_s[pos] < xs_s[pos + 1]                     # only split between distinct values
            if not ok.any():
                continue
            pos = pos[ok]
            GL, HL = gs[pos], hs[pos]
            gain = GL * GL / (HL + lam) + (G - GL) ** 2 / (H - HL + lam) - base
            k = int(np.argmax(gain))
            if gain[k] > best[0]:
                best = (float(gain[k]), j, float((xs_s[pos[k]] + xs_s[pos[k] + 1]) / 2.0))
        if best[1] < 0:
            return node
        j, thr = best[1], best[2]
        mask = X[idx, j] <= thr
        f[node], t[node] = j, thr
        l[node] = build(idx[mask], d + 1)
        r[node] = build(idx[~mask], d + 1)
        return node

    build(np.arange(len(g)), 0)
    return {"f": f, "t": t, "l": l, "r": r, "v": v}


def _tree_value(tree: dict, x: Sequence[float]) -> float:
    n, f, t, l, r = 0, tree["f"], tree["t"], tree["l"], tree["r"]
    while f[n] >= 0:
        xv = x[f[n]]
        n = l[n] if (xv is None or xv != xv or xv <= t[n]) else r[n]
    return tree["v"][n]


class Model:
    def __init__(self, d: dict):
        self.d = d

    # -- identity -----------------------------------------------------------------------------------------------
    @staticmethod
    def _digest(d: dict) -> str:
        body = {k: v for k, v in d.items() if k != "id"}
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]

    @property
    def model_id(self) -> str:
        return f"{self.d['name']}-{self._digest(self.d)}"

    def to_json(self) -> str:
        return json.dumps({**self.d, "id": self.model_id}, sort_keys=True, indent=0)

    @classmethod
    def from_json(cls, s: str) -> "Model":
        d = json.loads(s)
        m = cls({k: v for k, v in d.items() if k != "id"})
        if d.get("id") and d["id"] != m.model_id:
            raise ValueError(f"model hash mismatch: file says {d['id']}, content hashes to {m.model_id}")
        return m

    # -- inference ----------------------------------------------------------------------------------------------
    def _vec(self, row: Dict[str, Optional[float]]) -> List[float]:
        return [row.get(n) for n in self.d["features"]]

    def raw(self, row: Dict[str, Optional[float]]) -> float:
        x = self._vec(row)
        return self.d["base"] + self.d["lr"] * sum(_tree_value(tr, x) for tr in self.d["trees"])

    def predict_proba(self, row) -> float:
        z = self.raw(row)
        return 1.0 / (1.0 + math.exp(-z)) if z > -700 else 0.0

    predict = raw


def _matrix(rows: Sequence[Dict[str, Optional[float]]], features: Sequence[str], medians: Optional[List[float]] = None):
    X = np.array([[np.nan if r.get(n) is None else float(r[n]) for n in features] for r in rows], dtype=float)
    if medians is None:
        medians = [float(np.nanmedian(X[:, j])) if np.isfinite(X[:, j]).any() else 0.0 for j in range(X.shape[1])]
    for j, m in enumerate(medians):
        X[np.isnan(X[:, j]), j] = m
    return X, medians


def fit_binary(rows, y, features, name, n_trees=60, depth=3, lr=0.1, min_leaf=30, lam=1.0, weights=None, meta=None) -> Model:
    X, med = _matrix(rows, features)
    y = np.asarray(y, dtype=float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    p0 = float(np.clip((w * y).sum() / w.sum(), 1e-4, 1 - 1e-4))
    base = math.log(p0 / (1 - p0))
    F = np.full(len(y), base)
    trees = []
    for _ in range(n_trees):
        p = 1.0 / (1.0 + np.exp(-F))
        tr = _fit_tree(X, w * (p - y), w * np.maximum(p * (1 - p), 1e-6), depth, min_leaf, lam)
        trees.append(tr)
        F += lr * np.array([_tree_value(tr, x) for x in X])
    return Model({"name": name, "kind": "binary", "features": list(features), "medians": med, "base": base, "lr": lr,
                  "trees": trees, "meta": meta or {}})


def fit_regression(rows, y, features, name, n_trees=60, depth=3, lr=0.1, min_leaf=30, lam=1.0, meta=None) -> Model:
    X, med = _matrix(rows, features)
    y = np.asarray(y, dtype=float)
    base = float(y.mean())
    F = np.full(len(y), base)
    trees = []
    for _ in range(n_trees):
        tr = _fit_tree(X, F - y, np.ones(len(y)), depth, min_leaf, lam)
        trees.append(tr)
        F += lr * np.array([_tree_value(tr, x) for x in X])
    return Model({"name": name, "kind": "regression", "features": list(features), "medians": med, "base": base, "lr": lr,
                  "trees": trees, "meta": meta or {}})


def with_medians(model: Model, row: Dict[str, Optional[float]]) -> Dict[str, float]:
    """Impute missing features with the TRAIN medians stored in the model (serve-time == train-time)."""
    return {n: (m if row.get(n) is None or row.get(n) != row.get(n) else row[n])
            for n, m in zip(model.d["features"], model.d["medians"])}
