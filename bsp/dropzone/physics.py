"""N3 - physics baseline for drop-zone prediction (no ML, no training library, no pickle).

Pre-release: watch each fused track for the approach signature seen in the simulator: a sustained, sharp slow-down from
cruise to a creep north of the border. While in that phase, extrapolate straight along the current heading for the
REMAINING slow-phase distance (`slow_leg_m` minus distance covered since onset) to a release point, then add ballistic fall
and wind drift: landing = release + (v + wind) * sqrt(2h/g).
Post-release helper: `bsp.dropzone.evaluate.ballistic_landing` (same formula), used for the oracle-release-instant floor.

Infiltration-geometry gate (`require_inbound`, added 2026-12-12 to cut bird alerts): a track may only alert if it was SEEN SOUTH of
the border (min northing < -30 m) and its fast approach heads north (mean vel_n/speed >= 0.5). In the default simulator birds are
born 1-3.5 km inside the border and never cross, so this gate removes them almost completely (37% -> 0.5% of bird tracks); real
birds do cross. The `random_bc` stress variant (birds fly in from the south) gives the harder honest number (~4%).
Cost: droppers whose track was only born north of the border (late acquisition, or an ID switch after the crossing) are missed.

Honest limits (say so wherever results are quoted):
  * `slow_leg_m`, the thresholds and the dwell are FITTED on TRAIN seeds to the simulator's own approach profile, so
    this baseline encodes the generator's decelerate-then-release behaviour. It is a physics-informed rule, not a law.
  * Kinematics cannot tell a releasing drone from a "mimic" that slows the same way and never releases (by design of N1):
    expect those to alert.
  * Wind is unobservable from tracks: `wind_hat` is None (assume still air) unless the harness passes the true wind (oracle).
  * Altitude comes from the fused track; for bearing-only holds it rests on the tracker's assumed 40 +/- 60 m prior.
Parameters are plain JSON (`params.json` next to this file once fitted) and every prediction set carries `PARAMS_HASH`.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from collections import deque
from dataclasses import asdict, dataclass
from typing import Deque, Optional, Tuple

from .evaluate import Dataset, Estimate, evaluate, split_of

G = 9.81
PARAMS_FILE = os.path.join(os.path.dirname(__file__), "params.json")


@dataclass(frozen=True)
class PhysicsParams:
    v_slow_mps: float = 7.0          # smoothed speed below this = creeping
    v_fast_mps: float = 10.0         # ... after being at least this fast within `fast_window_s`
    fast_window_s: float = 25.0
    drop_min_mps: float = 3.0        # required speed loss: (fastest recent smoothed speed) - (current) >= this
    alt_gate_m: float = 100.0        # operational limit: no release alert above this track altitude (FITTED, generator-specific)
    dwell_rows: int = 3              # consecutive 1 Hz rows that must satisfy the slow-down condition
    max_heading_spread_deg: float = 360.0   # creeping drones fly a straight leg: circular std of heading over the dwell window
    max_creep_speed_std_mps: float = 99.0   # ... at a steady speed (birds' speed random-walks); 99 = check off
    require_inbound: bool = True     # infiltration geometry: the track must have been seen SOUTH of the border and flown north
    inbound_n_m: float = -30.0       # 'seen south': min northing seen on this track < this
    min_northward_frac: float = 0.5  # mean vel_n / speed over the fast phase before the slow-down (0 = check off)
    n_min_m: float = 500.0           # only north of the border strip + buffer
    min_age_s: float = 20.0
    slow_leg_m: float = 126.0        # remaining-distance prior (FITTED on train seeds)
    alt_min_m: float = 5.0
    alt_max_m: float = 100.0
    name: str = "physics-v1"

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


def load_params(path: str = PARAMS_FILE) -> PhysicsParams:
    if os.path.exists(path):
        with open(path) as f:
            return PhysicsParams(**json.load(f))
    return PhysicsParams()


class PhysicsPredictor:
    def __init__(self, params: PhysicsParams, wind_hat: Optional[Tuple[float, float]] = None):
        self.p, self.wind = params, wind_hat or (0.0, 0.0)
        self._sp: Deque[Tuple[int, float]] = deque()      # (t_ms, speed) raw
        self._smooth: Deque[Tuple[int, float]] = deque()  # (t_ms, 3-row median speed)
        self._vel: Deque[Tuple[float, float]] = deque(maxlen=5)
        self._win: Deque[Tuple[float, float, float]] = deque(maxlen=64)   # (smoothed speed, vel_e, vel_n) per row
        self._cand = 0
        self._min_n = float("inf")
        self._fast: Deque[Tuple[float, float]] = deque(maxlen=30)    # (speed, vel_n) of recent fast rows
        self._cand_first: Optional[dict] = None
        self._onset: Optional[dict] = None
        self._resume = 0

    def update(self, row: dict) -> Optional[Estimate]:
        p, t = self.p, row["t_ms"]
        self._sp.append((t, row["speed_mps"]))
        while len(self._sp) > 3:
            self._sp.popleft()
        sm = sorted(s for _, s in self._sp)[len(self._sp) // 2]
        self._smooth.append((t, sm))
        while self._smooth and self._smooth[0][0] < t - p.fast_window_s * 1000:
            self._smooth.popleft()
        self._vel.append((row["vel_e"], row["vel_n"]))
        self._win.append((sm, row["vel_e"], row["vel_n"]))
        fast_recent = max(s for _, s in self._smooth)
        self._last_sm, self._last_fast = sm, fast_recent      # exposed for the learned gate's features
        self._min_n = min(self._min_n, row["n_m"])
        if sm >= p.v_fast_mps:
            self._fast.append((sm, row["vel_n"]))
        if self._onset is None:
            # the sharp slow-down must be seen at the FIRST creeping row (latched); afterwards the drone only has to STAY slow
            # for dwell_rows (a long dwell must not demand a fast speed within the last fast_window_s)
            starts = (fast_recent >= p.v_fast_mps and fast_recent - sm >= p.drop_min_mps and row["age_s"] >= p.min_age_s
                      and self._inbound())
            ok = (sm < p.v_slow_mps and row["n_m"] > p.n_min_m and row["u_m"] <= p.alt_gate_m
                  and (self._cand > 0 or starts))
            if ok:
                self._cand += 1
                self._cand_first = self._cand_first or row
                if self._cand >= p.dwell_rows and self._straight_and_steady():
                    self._onset, self._resume = self._cand_first, 0
            else:
                self._cand, self._cand_first = 0, None
            if self._onset is None:
                return None
        else:
            self._resume = self._resume + 1 if sm >= p.v_fast_mps else 0
            if self._resume >= 2:                    # back to cruise / egress: alert over
                self._onset = self._cand_first = None
                self._cand = 0
                return None
        return self._estimate(row, sm)

    def _inbound(self) -> bool:
        p = self.p
        if not p.require_inbound:
            return True
        if self._min_n >= p.inbound_n_m:                 # never seen south of the border: not an infiltrator
            return False
        if p.min_northward_frac > 0.0:
            tot = sum(s for s, _ in self._fast)
            if tot <= 0.0 or sum(vn for _, vn in self._fast) / tot < p.min_northward_frac:
                return False
        return True

    def _straight_and_steady(self) -> bool:
        p = self.p
        w = list(self._win)[-max(3, min(p.dwell_rows, 6)):]      # post-transient window (first rows of a creep are EKF lag)
        if p.max_creep_speed_std_mps < 99.0:
            m = sum(s for s, _, _ in w) / len(w)
            if math.sqrt(sum((s - m) ** 2 for s, _, _ in w) / len(w)) > p.max_creep_speed_std_mps:
                return False
        if p.max_heading_spread_deg < 360.0:
            hs = [math.atan2(ve, vn) for _, ve, vn in w]
            R = math.hypot(sum(math.cos(h) for h in hs), sum(math.sin(h) for h in hs)) / len(hs)
            spread = math.degrees(math.sqrt(max(0.0, -2.0 * math.log(max(R, 1e-9)))))
            if spread > p.max_heading_spread_deg:
                return False
        return True

    def _estimate(self, row: dict, speed: float) -> Estimate:
        p = self.p
        ve = sum(v[0] for v in self._vel) / len(self._vel)
        vn = sum(v[1] for v in self._vel) / len(self._vel)
        norm = math.hypot(ve, vn) or 1.0
        ue, un = ve / norm, vn / norm                            # heading unit vector (track velocity direction)
        done = math.hypot(row["e_m"] - self._onset["e_m"], row["n_m"] - self._onset["n_m"])
        remain = max(p.slow_leg_m - done, 0.0)
        re, rn = row["e_m"] + ue * remain, row["n_m"] + un * remain      # extrapolated release point
        h = min(max(row["u_m"], p.alt_min_m), p.alt_max_m)
        T = math.sqrt(2.0 * h / G)
        le, ln = re + (ue * speed + self.wind[0]) * T, rn + (un * speed + self.wind[1]) * T
        return Estimate(True, le, ln, int(row["t_ms"] + 1000.0 * remain / max(speed, 1.0)))


def factory(params: Optional[PhysicsParams] = None):
    params = params or load_params()
    return lambda wind_hat=None: PhysicsPredictor(params, wind_hat)


FIT_GRID = {"v_slow_mps": (5.0, 6.0, 7.0), "v_fast_mps": (12.0,), "drop_min_mps": (7.0, 9.0, 11.0), "alt_gate_m": (70.0, 100.0),
            "dwell_rows": (3, 6)}
MAX_BIRD_ALERT_SHARE = 0.05   # owner priority (2026-12-12): bird alerts first; recall is maximised under this cap
MAX_FIRST_ALERT_CEP90_M = 200.0   # an alert that fires early on a track-speed dip is worse than none: cap first-alert CEP90


def fit(data: Dataset, grid: dict = FIT_GRID, max_bird_share: float = MAX_BIRD_ALERT_SHARE,
        max_first_cep90: float = MAX_FIRST_ALERT_CEP90_M) -> Tuple[PhysicsParams, list]:
    """Fit on TRAIN seeds only. For every grid point, `slow_leg_m` is set to the median distance from the detected onset to
    the true release point (train droppers), then the setting is scored on the train split. Selection (owner priority:
    fewer bird alerts first): among settings whose bird-track alert share is <= `max_bird_share` AND whose first-alert
    landing error CEP90 is <= `max_first_cep90` (early alerts on speed dips are penalised), pick the HIGHEST share of
    droppers warned, then the lowest share of all non-dropper tracks that alert, then the lowest median landing error at
    T-10 s. Returns (best, every candidate in that order; candidates over the bird cap are listed last)."""
    import itertools
    train = data.seeds("train")
    results = []
    keys = list(grid)
    for combo in itertools.product(*(grid[k] for k in keys)):
        kw = dict(zip(keys, combo))
        if kw["v_fast_mps"] <= kw["v_slow_mps"] or kw["drop_min_mps"] > kw["v_fast_mps"] - 1.0:
            continue
        base = PhysicsParams(slow_leg_m=0.0, **kw)
        legs = _onset_to_release_distances(data, train, base)
        if len(legs) < 20:
            continue
        cand = PhysicsParams(slow_leg_m=round(sorted(legs)[len(legs) // 2], 1), **kw)
        res = evaluate(factory(cand), data, train)
        ck = res["landing_error_before_release"]["T-10s"]["all"].get("median")
        fa = res["false_alert_track_share"]
        nd = sum(v["tracks"] for c, v in fa.items() if c != "dropper_after_release")
        na = sum(v["alerted"] for c, v in fa.items() if c != "dropper_after_release")
        if ck is None:
            continue
        results.append({**kw, "slow_leg_m": cand.slow_leg_m, "warned": res["warned_before_release"] or 0.0,
                        "lead_median_s": (res["lead_time_s"] or {}).get("median"), "median_T-10_m": ck,
                        "first_alert_cep90_m": res["landing_error_at_first_alert"]["all"].get("cep90", 1e9),
                        "bird_alert_share": fa.get("bird", {}).get("share") or 0.0,
                        "nondropper_alert_share": round(na / nd, 3) if nd else 0.0, "_p": cand})
    key = lambda r: (r["bird_alert_share"] > max_bird_share, r["first_alert_cep90_m"] > max_first_cep90, -r["warned"], r["nondropper_alert_share"], r["median_T-10_m"])
    results.sort(key=key)
    return results[0]["_p"], [{k: v for k, v in r.items() if k != "_p"} for r in results]


def _onset_to_release_distances(data: Dataset, seeds, params: PhysicsParams):
    out = []
    for s in seeds:
        d = data.drop_by_seed.get(s)
        if d is None:
            continue
        tr: dict = {}
        for r in data.rows_by_seed.get(s, []):
            if r["label_actor_id"] == "hostile_1" and r["t_ms"] <= d["t_ms"]:
                tr.setdefault(r["track_id"], []).append(r)
        for rows in tr.values():
            rows.sort(key=lambda r: r["t_ms"])
            pred = PhysicsPredictor(params)
            for r in rows:
                pred.update(r)
                if pred._onset is not None:
                    o = pred._onset
                    out.append(math.dist((o["e_m"], o["n_m"]), (d["release_e"], d["release_n"])))
                    break
    return out
