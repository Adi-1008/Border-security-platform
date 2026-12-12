"""N4 training driver (TRAIN seeds only; TEST is never read here):

    python -m bsp.dropzone.train --data ./dataset --features kinematic|hotspot [--residual]

1. candidate rows from the loose physics trigger on TRAIN seeds (`learned.build_candidates`)
2. seed-grouped 5-fold CV over a small grid (depth, trees) by out-of-fold log-loss
3. alert operating point (p_star, k_consec) from the OUT-OF-FOLD probabilities, by an emulated track-level alert:
      among settings whose emulated warned share >= (shipped physics baseline warned on TRAIN) - MAX_RECALL_LOSS,
      and bird alert share <= MAX_BIRD_SHARE, minimise the share of all non-dropper tracks that alert
4. final model on all TRAIN rows -> `bsp/dropzone/models/gate_<features>.json` (plain JSON, name + sha256 id)
5. optional landing-residual regressors (east / north) on the positive rows -> `residual_<features>_{e,n}.json`
"""
from __future__ import annotations
import argparse
import itertools
import json
import math
import os
from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np

from . import learned, physics, trees
from .evaluate import Dataset, evaluate

MAX_RECALL_LOSS = 0.02
MAX_BIRD_SHARE = 0.005
GRID = {"depth": (2, 3), "n_trees": (40, 100)}


def _logloss(y, p) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def oof_probs(rows: List[dict], features: Sequence[str], depth: int, n_trees: int, folds: int = 5) -> np.ndarray:
    seeds = sorted({r["seed"] for r in rows})
    fold_of = {s: i % folds for i, s in enumerate(seeds)}
    p = np.zeros(len(rows))
    for k in range(folds):
        tr = [r for r in rows if fold_of[r["seed"]] != k]
        idx = [i for i, r in enumerate(rows) if fold_of[r["seed"]] == k]
        m = trees.fit_binary(tr, [r["y_gate"] for r in tr], features, "cv", n_trees=n_trees, depth=depth, min_leaf=40)
        for i in idx:
            p[i] = m.predict_proba(trees.with_medians(m, rows[i]))
    return p


def emulate(rows: List[dict], p: np.ndarray, p_star: float, k: int, n_droppers: int, data: Dataset, seeds) -> dict:
    """Track-level alert emulation on candidate rows (same rule as LearnedPredictor: k consecutive rows >= p_star)."""
    by_track: Dict[tuple, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_track[(r["seed"], r["track_id"])].append(i)
    warned_seeds, cls_n, cls_a = set(), defaultdict(int), defaultdict(int)
    for (s, tid), ids in by_track.items():
        ids.sort(key=lambda i: rows[i]["t_ms"])
        run, fire = 0, None
        for i in ids:
            run = run + 1 if p[i] >= p_star else 0
            if run >= k:
                fire = rows[i]["t_ms"]
                break
        a, drop_t = rows[ids[0]]["y_actor"], rows[ids[0]]["y_drop_t_ms"]
        if a == "hostile_drone" and drop_t is not None:
            if fire is not None and fire < drop_t:
                warned_seeds.add(s)
            continue
        cls = "bird" if a == "bird" else "ghost" if a == "none" else "friendly" if a == "friendly_drone" else "nondropper_hostile"
        cls_a[cls] += fire is not None
    return {"warned": len(warned_seeds) / max(n_droppers, 1), "alerts": dict(cls_a)}


def train(data_dir: str, feature_set: str, residual: bool, out_dir: str = learned.MODEL_DIR, verbose: bool = True) -> dict:
    data = Dataset(data_dir)
    seeds = data.seeds("train")
    feats = learned.FEATURE_SETS[feature_set]
    rows = learned.build_candidates(data, seeds)
    y = np.array([r["y_gate"] for r in rows])
    n_droppers = sum(1 for s in seeds if s in data.drop_by_seed)
    base = evaluate(physics.factory(), data, seeds)
    base_warned = base["warned_before_release"]
    # ground-truth non-dropper track counts for the share denominators (from the harness's own tally)
    fa = base["false_alert_track_share"]
    n_nd = sum(v["tracks"] for c, v in fa.items() if c != "dropper_after_release")
    n_bird = fa["bird"]["tracks"]
    log = {"candidates": len(rows), "positives": int(y.sum()), "base_warned_train": base_warned, "grid": []}
    best = None
    for depth, n_trees in itertools.product(GRID["depth"], GRID["n_trees"]):
        ll = _logloss(y, oof_probs(rows, feats, depth, n_trees))
        log["grid"].append({"depth": depth, "n_trees": n_trees, "oof_logloss": round(ll, 4)})
        if best is None or ll < best[0]:
            best = (ll, depth, n_trees)
        if verbose:
            print("grid", log["grid"][-1], flush=True)
    _, depth, n_trees = best
    p = oof_probs(rows, feats, depth, n_trees)
    curve = []
    for p_star, k in itertools.product([x / 20 for x in range(2, 19)], (1, 2, 3)):
        e = emulate(rows, p, p_star, k, n_droppers, data, seeds)
        nd = sum(v for c, v in e["alerts"].items())
        curve.append({"p_star": p_star, "k": k, "warned": round(e["warned"], 3), "bird_share": round(e["alerts"].get("bird", 0) / max(n_bird, 1), 4),
                      "nondropper_alert_share": round(nd / max(n_nd, 1), 4), "alerts": e["alerts"]})
    ok = [c for c in curve if c["warned"] >= base_warned - MAX_RECALL_LOSS and c["bird_share"] <= MAX_BIRD_SHARE]
    pool = ok or curve
    pick = min(pool, key=lambda c: (c["nondropper_alert_share"], -c["warned"]))
    log.update({"chosen_depth": depth, "chosen_trees": n_trees, "operating_point": pick, "constraint_met": bool(ok),
                "curve_head": sorted(pool, key=lambda c: (c["nondropper_alert_share"], -c["warned"]))[:5]})
    gate = trees.fit_binary(rows, y, feats, f"gate-{feature_set}", n_trees=n_trees, depth=depth, min_leaf=40,
                            meta={"train_seeds": f"{len(seeds)} seeds, seed%10 not in 7,8,9", "candidates": len(rows),
                                  "horizon_s": learned.HORIZON_S, "p_star": pick["p_star"], "k_consec": pick["k"],
                                  "oof_logloss": best[0], "feature_set": feature_set,
                                  "disclosure": "SYNTHETIC data; the generator defines what is learnable"})
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"gate_{feature_set}.json")
    with open(path, "w") as f:
        f.write(gate.to_json())
    log["gate_model"] = gate.model_id
    if residual:
        pos = [r for r in rows if r["y_gate"] == 1.0]
        res = []
        for ax, (tk, pk) in zip("en", (("y_land_e", "phys_land_e"), ("y_land_n", "phys_land_n"))):
            m = trees.fit_regression(pos, [r[tk] - r[pk] for r in pos], feats, f"residual-{feature_set}-{ax}", n_trees=60, depth=3,
                                     min_leaf=40, meta={"target": f"true landing {ax} minus physics landing {ax}"})
            with open(os.path.join(out_dir, f"residual_{feature_set}_{ax}.json"), "w") as f:
                f.write(m.to_json())
            res.append(m.model_id)
        log["residual_models"] = res
    return log


def load_gate(feature_set: str, model_dir: str = learned.MODEL_DIR) -> trees.Model:
    with open(os.path.join(model_dir, f"gate_{feature_set}.json")) as f:
        return trees.Model.from_json(f.read())


def load_residual(feature_set: str, model_dir: str = learned.MODEL_DIR):
    try:
        out = []
        for ax in "en":
            with open(os.path.join(model_dir, f"residual_{feature_set}_{ax}.json")) as f:
                out.append(trees.Model.from_json(f.read()))
        return tuple(out)
    except FileNotFoundError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--features", choices=list(learned.FEATURE_SETS), default="kinematic")
    ap.add_argument("--residual", action="store_true")
    a = ap.parse_args()
    print(json.dumps(train(a.data, a.features, a.residual), indent=1, default=str))


if __name__ == "__main__":
    main()
