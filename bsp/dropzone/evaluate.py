"""N2 - drop-zone evaluation harness. Scores ANY predictor on the seeded dataset (`bsp/dataset.py`); truth is used only to score.

A predictor is a factory `make(wind_hat) -> TrackPredictor`; a TrackPredictor is fed ONE track's feature rows in time order
(only KEY_COLS + FEATURE_COLS: it never sees a `label_*` column) and returns, per row, an `Estimate` while it is alerting
(else None). `wind_hat` is None ("wind unknown to the tracker") or the run's true (east, north) wind (the "known wind"
ORACLE variant; the real system has no wind sensor).

Metrics (per split, per drop_kind):
  warning        share of droppers alerted BEFORE release, lead time (s, first alert -> true release): median / p10 / p90
  landing error  metres between estimated and true landing point: median, CEP50 (=median), CEP90, hit rate within R m, at
                 checkpoints "first alert" and 5 / 10 / 20 / 30 s before release (latest alerting estimate at that time)
  oracle-release landing error: ballistic landing computed from the fused track state AT the true release instant. This is
                 the floor set by tracking + physics alone (a real system would not know the release instant)
  false alerts   share of tracks that ever alert, by what they really are: bird, friendly, non-dropping hostile (mimic /
                 transit), ghost track, plus alerts on the real dropper only AFTER its release
Split BY SEED: `split_of(seed)`: seed % 10 in {7, 8, 9} is TEST (headline), the rest TRAIN/dev. Tune only on TRAIN.
Truth association (track -> actor) uses the dataset's `label_actor_id` and exists only here, never in a predictor.
"""
from __future__ import annotations
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import pyarrow.parquet as pq

from ..dataset import FEATURE_COLS, KEY_COLS

G = 9.81
CHECKPOINTS_S = (30, 20, 10, 5)
HIT_RADII_M = (25, 50, 100)
VISIBLE = tuple(KEY_COLS) + tuple(FEATURE_COLS)


@dataclass
class Estimate:
    alerting: bool
    landing_e: float
    landing_n: float
    t_release_ms: Optional[int] = None      # predicted release time (None if the predictor does not predict it)
    model: Optional[str] = None             # model id (name + content hash) for learned predictors


class TrackPredictor(Protocol):
    def update(self, row: dict) -> Optional[Estimate]: ...


Factory = Callable[[Optional[Tuple[float, float]]], TrackPredictor]


def split_of(seed: int) -> str:
    return "test" if seed % 10 in (7, 8, 9) else "train"


def ballistic_landing(e, n, u, ve, vn, wind=(0.0, 0.0)) -> Tuple[float, float]:
    """No-drag ballistic fall from height u with horizontal velocity (ve, vn) in wind: landing = pos + (v + wind) * T."""
    T = math.sqrt(2.0 * max(u, 0.0) / G)
    return e + (ve + wind[0]) * T, n + (vn + wind[1]) * T


class Dataset:
    def __init__(self, path: str):
        self.path = path
        self.rows_by_seed: Dict[int, List[dict]] = defaultdict(list)
        for r in pq.read_table(os.path.join(path, "track_rows.parquet")).to_pylist():
            self.rows_by_seed[r["seed"]].append(r)
        self.drop_by_seed: Dict[int, dict] = {}
        dpath = os.path.join(path, "drop_events.parquet")
        if os.path.exists(dpath):
            for d in pq.read_table(dpath).to_pylist():
                self.drop_by_seed.setdefault(d["seed"], d)
        with open(os.path.join(path, "manifest.json")) as f:
            self.meta = {int(k): v for k, v in json.load(f)["per_seed"].items()}

    def seeds(self, split: str = "all") -> List[int]:
        s = sorted(self.meta)
        return s if split == "all" else [x for x in s if split_of(x) == split]


def _pcts(xs: Sequence[float]) -> dict:
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(round(p * (len(s) - 1))))]
    return {"n": len(s), "median": round(statistics.median(s), 1), "cep90": round(q(0.9), 1),
            **{f"hit<{r}m": round(sum(x <= r for x in s) / len(s), 3) for r in HIT_RADII_M}}


def evaluate(factory: Factory, data: Dataset, seeds: Sequence[int], known_wind: bool = False) -> dict:
    lead, miss, n_dropper = [], 0, 0
    per_seed_warned: Dict[int, bool] = {}
    err_first: Dict[str, List[float]] = defaultdict(list)
    err_ck: Dict[Tuple[str, int], List[float]] = defaultdict(list)
    err_oracle: Dict[str, List[float]] = defaultdict(list)
    cat_n, cat_alert = Counter(), Counter()
    for seed in seeds:
        meta, rows = data.meta[seed], data.rows_by_seed.get(seed, [])
        kind, drop = meta.get("drop_kind"), data.drop_by_seed.get(seed)
        wind = (meta["wind_e"], meta["wind_n"]) if known_wind else None
        tracks: Dict[int, List[dict]] = defaultdict(list)
        for r in rows:
            tracks[r["track_id"]].append(r)
        series: Dict[int, List[Tuple[int, Estimate]]] = {}
        label: Dict[int, Tuple[Optional[str], str]] = {}
        for tid, trs in tracks.items():
            trs.sort(key=lambda r: r["t_ms"])
            pred = factory(wind)
            out = []
            for r in trs:
                est = pred.update({k: r[k] for k in VISIBLE})
                if est is not None and est.alerting:
                    out.append((r["t_ms"], est))
            series[tid] = out
            actors = Counter((r["label_actor_id"], r["label_actor_type"]) for r in trs)
            label[tid] = actors.most_common(1)[0][0]
        target = [tid for tid, (a, _) in label.items() if a == "hostile_1"]
        if drop is not None:
            n_dropper += 1
            t_rel = drop["t_ms"]
            land = (drop["landing_e"], drop["landing_n"])
            ests = sorted(((t, e) for tid in target for t, e in series[tid] if t <= t_rel), key=lambda x: x[0])
            # oracle-release landing: ballistic from the fused track state at the true release instant
            cand = [r for tid in target for r in tracks[tid] if r["t_ms"] <= t_rel and t_rel - r["t_ms"] <= 2000]
            if cand:
                r = max(cand, key=lambda r: r["t_ms"])
                w = (meta["wind_e"], meta["wind_n"]) if known_wind else (0.0, 0.0)
                le, ln = ballistic_landing(r["e_m"], r["n_m"], r["u_m"], r["vel_e"], r["vel_n"], w)
                err_oracle[kind].append(math.dist((le, ln), land))
            per_seed_warned[seed] = bool(ests)
            if not ests:
                miss += 1
            else:
                t_a, e_a = ests[0]
                lead.append((t_rel - t_a) / 1000.0)
                err_first[kind].append(math.dist((e_a.landing_e, e_a.landing_n), land))
                for k in CHECKPOINTS_S:
                    before = [(t, e) for t, e in ests if t <= t_rel - k * 1000]
                    if before:
                        t, e = before[-1]
                        err_ck[(kind, k)].append(math.dist((e.landing_e, e.landing_n), land))
        # false alerts, by what the track really is
        for tid, (a, atype) in label.items():
            if a == "hostile_1" and drop is not None:
                post = [1 for t, _ in series[tid] if t > drop["t_ms"]]
                cat_n["dropper_after_release"] += 1
                cat_alert["dropper_after_release"] += bool(post) and not any(t <= drop["t_ms"] for t, _ in series[tid])
                continue
            if a is None:
                cat = "ghost"
            elif atype == "bird":
                cat = "bird"
            elif atype == "friendly_drone":
                cat = "friendly"
            elif meta.get("mimic"):
                cat = "nondropper_mimic"
            else:
                cat = "nondropper_transit"
            cat_n[cat] += 1
            cat_alert[cat] += bool(series[tid])
    kinds = sorted({data.meta[s].get("drop_kind") for s in seeds} - {None, "none"})
    res = {"seeds": len(seeds), "droppers": n_dropper, "known_wind": known_wind, "per_seed_warned": per_seed_warned,
           "warned_before_release": round((n_dropper - miss) / n_dropper, 3) if n_dropper else None,
           "lead_time_s": ({"median": round(statistics.median(lead), 1), "p10": round(sorted(lead)[int(0.1 * (len(lead) - 1))], 1),
                            "p90": round(sorted(lead)[int(0.9 * (len(lead) - 1))], 1)} if lead else None),
           "oracle_release_ballistic": {k: _pcts(err_oracle[k]) for k in kinds} | {"all": _pcts(sum(err_oracle.values(), []))},
           "landing_error_at_first_alert": {k: _pcts(err_first[k]) for k in kinds} | {"all": _pcts(sum(err_first.values(), []))},
           "landing_error_before_release": {
               f"T-{k}s": {kk: _pcts(err_ck[(kk, k)]) for kk in kinds} | {"all": _pcts(sum((err_ck[(kk, k)] for kk in kinds), []))}
               for k in CHECKPOINTS_S},
           "false_alert_track_share": {c: {"alerted": cat_alert[c], "tracks": cat_n[c],
                                           "share": round(cat_alert[c] / cat_n[c], 3) if cat_n[c] else None}
                                       for c in sorted(cat_n)}}
    return res


def render_markdown(title: str, res: dict) -> str:
    def row(name, d):
        return f"| {name} | " + " | ".join(str(d.get(k, "")) for k in
                                         ("n", "median", "cep90", *(f"hit<{r}m" for r in HIT_RADII_M))) + " |"
    hdr = "| | n | median m | CEP90 m | hit<25m | hit<50m | hit<100m |\n|---|---|---|---|---|---|---|"
    out = [f"## {title}", "", f"{res['seeds']} seeds, {res['droppers']} droppers, wind {'KNOWN (oracle)' if res['known_wind'] else 'unknown'}.",
           f"Warned before release: {res['warned_before_release']}; lead time (s): {res['lead_time_s']}", "",
           "Landing error", hdr, row("oracle release instant (tracking + ballistics floor)", res["oracle_release_ballistic"]["all"]),
           row("at first alert", res["landing_error_at_first_alert"]["all"])]
    out += [row(k, v["all"]) for k, v in res["landing_error_before_release"].items()]
    out += ["", "False alerts (share of tracks that ever alert)", "| class | alerted | tracks | share |", "|---|---|---|---|"]
    out += [f"| {c} | {v['alerted']} | {v['tracks']} | {v['share']} |" for c, v in res["false_alert_track_share"].items()]
    return "\n".join(out) + "\n"
