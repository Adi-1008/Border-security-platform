import math

import numpy as np
import pytest

from bsp.dropzone import trees


def _xor(n=600, seed=0):
    rng = np.random.default_rng(seed)
    a, b = rng.random(n), rng.random(n)
    rows = [{"a": float(x), "b": float(z)} for x, z in zip(a, b)]
    y = ((a > 0.5) ^ (b > 0.5)).astype(float)
    return rows, y


def test_binary_boosting_learns_an_interaction_a_linear_model_cannot():
    rows, y = _xor()
    m = trees.fit_binary(rows, y, ["a", "b"], "xor", n_trees=40, depth=3, min_leaf=10)
    te, yt = _xor(seed=1)
    acc = np.mean([(m.predict_proba(r) > 0.5) == bool(t) for r, t in zip(te, yt)])
    assert acc > 0.9


def test_regression_fits_a_step_and_a_slope():
    rng = np.random.default_rng(2)
    x = rng.random(500)
    rows = [{"x": float(v)} for v in x]
    y = np.where(x > 0.5, 10.0, 0.0) + 4 * x
    m = trees.fit_regression(rows, y, ["x"], "step", n_trees=60, depth=3, min_leaf=10)
    err = np.mean([abs(m.predict(r) - t) for r, t in zip(rows, y)])
    assert err < 1.0


def test_model_json_roundtrip_is_exact_and_hash_detects_tampering():
    rows, y = _xor(200)
    m = trees.fit_binary(rows, y, ["a", "b"], "xor", n_trees=10, depth=2, min_leaf=10)
    m2 = trees.Model.from_json(m.to_json())
    assert m2.model_id == m.model_id and m.model_id.startswith("xor-") and len(m.model_id) == len("xor-") + 12
    assert all(m.predict_proba(r) == m2.predict_proba(r) for r in rows[:50])
    bad = m.to_json().replace('"lr": 0.1', '"lr": 0.2')
    with pytest.raises(ValueError):
        trees.Model.from_json(bad)


def test_missing_values_are_imputed_with_the_stored_train_medians():
    rows = [{"a": float(i), "b": None if i % 5 == 0 else float(i)} for i in range(100)]
    y = [float(i > 50) for i in range(100)]
    m = trees.fit_binary(rows, y, ["a", "b"], "miss", n_trees=5, depth=2, min_leaf=5)
    assert len(m.d["medians"]) == 2 and math.isfinite(m.d["medians"][1])
    assert trees.with_medians(m, {"a": 3.0, "b": None})["b"] == m.d["medians"][1]
    assert 0.0 <= m.predict_proba({"a": 3.0, "b": None}) <= 1.0
