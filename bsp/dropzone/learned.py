"""N4 - learned drop-zone predictor: a boosted-tree GATE (and optional landing-residual regressors) on top of the physics trigger.

The physics trigger (`PhysicsPredictor`, loosened) proposes an alert on every row where a track looks like it is on the
decelerate-and-release approach. The gate model then estimates P(this track really releases within HORIZON_S) from kinematic
track features; an alert is issued only after the gate is above `p_star` for `k_consec` consecutive rows, and stays on until the
physics trigger ends. Models are plain JSON (`bsp/dropzone/trees.py`), versioned + hashed, and every Estimate carries the id.

Feature sets:  "kinematic"  track + approach kinematics only
               "hotspot"    + distance/bearing to the known synthetic seizure hotspots and release-point-to-hotspot distance
                            (the hotspot prior: in this simulator a MODEL THAT USES IT PARTLY LEARNS THE GENERATOR)
Excluded on purpose: n_sensor_types / sensors (a coverage artefact of the simulator), all `label_*` columns.
"""
from __future__ import annotations
import math
import os
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

from ..sim.hotspots import HOTSPOTS
from . import trees
from .evaluate import Dataset, Estimate
from .physics import PhysicsParams, PhysicsPredictor, load_params

HORIZON_S = 75.0        # a "real" alert is one where the release is at most this far ahead (slow leg is 25-65 s)
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

KINEMATIC = ["since_onset_s", "dist_since_onset_m", "speed_med", "fast_speed", "drop_mag", "remain_m", "est_ttr_s", "n_m", "e_m",
             "u_m", "vel_u", "age_s", "pos_sigma_m", "n_updates", "time_since_update_s", "d_alt_10s", "d_speed_5s",
             "speed_min_30s", "northward_frac"]
HOTSPOT = ["dist_to_nearest_hotspot_m", "hotspot_bearing_rel_deg", "release_to_hotspot_m"]
FEATURE_SETS = {"kinematic": KINEMATIC, "hotspot": KINEMATIC + HOTSPOT}


def loose_trigger(p: Optional[PhysicsParams] = None) -> PhysicsParams:
    """A deliberately permissive physics trigger: the gate (not the trigger) decides what to keep."""
    p = p or load_params()
    return replace(p, v_slow_mps=7.0, drop_min_mps=6.0, dwell_rows=3, alt_gate_m=100.0)


def candidate_features(pp: PhysicsPredictor, row: dict, est: Estimate) -> Dict[str, Optional[float]]:
    o = pp._onset
    done = math.hypot(row["e_m"] - o["e_m"], row["n_m"] - o["n_m"])
    remain = max(pp.p.slow_leg_m - done, 0.0)
    tot = sum(s for s, _ in pp._fast)
    f = {"since_onset_s": (row["t_ms"] - o["t_ms"]) / 1000.0, "dist_since_onset_m": done, "speed_med": pp._last_sm,
         "fast_speed": pp._last_fast, "drop_mag": pp._last_fast - pp._last_sm, "remain_m": remain,
         "est_ttr_s": (est.t_release_ms - row["t_ms"]) / 1000.0 if est.t_release_ms else None,
         "n_m": row["n_m"], "e_m": row["e_m"], "u_m": row["u_m"], "vel_u": row["vel_u"], "age_s": row["age_s"],
         "pos_sigma_m": row["pos_sigma_m"], "n_updates": row["n_updates"], "time_since_update_s": row["time_since_update_s"],
         "d_alt_10s": row["d_alt_10s"], "d_speed_5s": row["d_speed_5s"], "speed_min_30s": row["speed_min_30s"],
         "northward_frac": (sum(v for _, v in pp._fast) / tot) if tot > 0 else None,
         "dist_to_nearest_hotspot_m": row["dist_to_nearest_hotspot_m"], "hotspot_bearing_rel_deg": row["hotspot_bearing_rel_deg"],
         "release_to_hotspot_m": min(math.hypot(est.landing_e - hx, est.landing_n - hy) for hx, hy in HOTSPOTS)}
    return f


class LearnedPredictor:
    def __init__(self, gate: trees.Model, p_star: float, k_consec: int = 2, trigger: Optional[PhysicsParams] = None,
                 residual: Optional[Tuple[trees.Model, trees.Model]] = None, wind_hat=None):
        self.gate, self.p_star, self.k = gate, p_star, k_consec
        self.pp = PhysicsPredictor(trigger or loose_trigger(), wind_hat)
        self.res, self.n_ok, self.fired = residual, 0, False

    def update(self, row: dict) -> Optional[Estimate]:
        est = self.pp.update(row)
        if est is None:
            self.n_ok, self.fired = 0, False
            return None
        f = candidate_features(self.pp, row, est)
        if not self.fired:
            p = self.gate.predict_proba(trees.with_medians(self.gate, f))
            self.n_ok = self.n_ok + 1 if p >= self.p_star else 0
            if self.n_ok < self.k:
                return None
            self.fired = True
        le, ln = est.landing_e, est.landing_n
        if self.res is not None:
            fm = trees.with_medians(self.res[0], f)
            le, ln = le + self.res[0].predict(fm), ln + self.res[1].predict(fm)
        return Estimate(True, le, ln, est.t_release_ms, self.gate.model_id)


def shipped(model_dir: str = MODEL_DIR):
    """The shipped N4 predictor: kinematic gate (JSON, hash-checked) with its stored operating point. Estimates carry the model id."""
    with open(os.path.join(model_dir, "gate_kinematic.json")) as f:
        gate = trees.Model.from_json(f.read())
    m = gate.d["meta"]
    return factory(gate, m["p_star"], m["k_consec"]), gate


def factory(gate, p_star, k_consec=2, trigger=None, residual=None):
    return lambda wind_hat=None: LearnedPredictor(gate, p_star, k_consec, trigger, residual, wind_hat)


# ---- training data ---------------------------------------------------------------------------------------------------
def build_candidates(data: Dataset, seeds, trigger: Optional[PhysicsParams] = None) -> List[dict]:
    """Every row on which the (loose) physics trigger is alerting, with features and LABELS (label_* / y_* never become features)."""
    trig = trigger or loose_trigger()
    out = []
    for s in seeds:
        d = data.drop_by_seed.get(s)
        tracks: Dict[int, List[dict]] = {}
        for r in data.rows_by_seed.get(s, []):
            tracks.setdefault(r["track_id"], []).append(r)
        for tid, rows in tracks.items():
            rows.sort(key=lambda r: r["t_ms"])
            pp = PhysicsPredictor(trig)
            for r in rows:
                est = pp.update(r)
                if est is None:
                    continue
                f = candidate_features(pp, r, est)
                real = r["label_actor_id"] == "hostile_1" and d is not None and 0 < d["t_ms"] - r["t_ms"] <= HORIZON_S * 1000
                f.update({"seed": s, "track_id": tid, "t_ms": r["t_ms"], "y_gate": 1.0 if real else 0.0,
                          "y_actor": r["label_actor_type"], "y_drop_t_ms": d["t_ms"] if d else None,
                          "y_land_e": d["landing_e"] if (real and d) else None, "y_land_n": d["landing_n"] if (real and d) else None,
                          "phys_land_e": est.landing_e, "phys_land_n": est.landing_n})
                out.append(f)
    return out
