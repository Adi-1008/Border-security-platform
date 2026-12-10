"""Truth-based scoring of fused tracks (EVALUATION ONLY - the tracker never sees truth).

At every emission tick, confirmed tracks are matched to truth actors by optimal assignment on 3-D distance
(gate `gate_m`). From that:
  completeness      per actor: share of its active seconds covered by a matched confirmed track
  time_to_first_s   per actor: seconds from the actor's first truth row to its first matched track
  rmse_pos_m        per actor: 3-D position error of matched tracks (also horizontal-only)
  id_switches       per actor: times the matched track id changes (fragmentation); n_track_ids = distinct ids
  false_track_share share of confirmed track-seconds matching no actor (ghosts / clutter tracks / off-target)
  ghost_track_ids   tracks that match no actor for more than half of their life
"""
from __future__ import annotations
import math
from collections import defaultdict
from typing import Dict, List

import numpy as np

from .. import config, geo
from ..fusion.assign import BIG, assign
from .labels import TruthIndex


def _enu(lat, lon, alt):
    s = config.settings
    return np.array(geo.lla_to_enu(lat, lon, alt, s.origin_lat, s.origin_lon, 0.0))


def evaluate_tracks(tracks: List[dict], truth: List[dict], gate_m: float = 250.0, step_ms: int = 1000) -> dict:
    idx = TruthIndex(truth)
    by_t: Dict[int, List[dict]] = defaultdict(list)
    for r in tracks:
        by_t[r["t_ms"]].append(r)
    all_t = [r["t_ms"] for r in truth]
    t0, t1 = (min(all_t), max(all_t)) if all_t else (0, -1)
    first = {a: idx.rows[a][0]["t_ms"] for a in idx.actors()}
    active_ticks: Dict[str, int] = defaultdict(int)
    matched: Dict[str, int] = defaultdict(int)
    err3: Dict[str, List[float]] = defaultdict(list)
    err2: Dict[str, List[float]] = defaultdict(list)
    ids: Dict[str, List[int]] = defaultdict(list)
    first_match: Dict[str, int] = {}
    track_secs = unmatched_secs = 0
    per_track_unmatched: Dict[int, int] = defaultdict(int)
    per_track_total: Dict[int, int] = defaultdict(int)

    t = (t0 // step_ms) * step_ms
    while t <= t1 + step_ms:
        actors = {a: idx.at(a, t) for a in idx.actors()}
        actors = {a: _enu(*p) for a, p in actors.items() if p is not None}
        for a in actors:
            active_ticks[a] += 1
        trs = by_t.get(t, [])
        track_secs += len(trs)
        for r in trs:
            per_track_total[r["track_id"]] += 1
        if trs and actors:
            names, tp = list(actors), [_enu(r["lat"], r["lon"], r["alt_m"]) for r in trs]
            cost = np.full((len(trs), len(names)), BIG)
            for i, p in enumerate(tp):
                for j, a in enumerate(names):
                    d = float(np.linalg.norm(p - actors[a]))
                    if d <= gate_m:
                        cost[i, j] = d
            hit = set()
            for i, j in assign(cost):
                a = names[j]
                hit.add(i)
                matched[a] += 1
                err3[a].append(cost[i, j])
                err2[a].append(float(np.linalg.norm((tp[i] - actors[a])[:2])))
                ids[a].append(trs[i]["track_id"])
                first_match.setdefault(a, t)
            for i in range(len(trs)):
                if i not in hit:
                    unmatched_secs += 1
                    per_track_unmatched[trs[i]["track_id"]] += 1
        else:
            unmatched_secs += len(trs)
            for r in trs:
                per_track_unmatched[r["track_id"]] += 1
        t += step_ms

    per_actor = {}
    for a in idx.actors():
        seq = ids[a]
        switches = sum(1 for x, y in zip(seq, seq[1:]) if x != y)
        e3, e2 = err3[a], err2[a]
        per_actor[a] = {
            "type": idx.actor_type(a), "active_s": active_ticks[a],
            "completeness": round(matched[a] / active_ticks[a], 3) if active_ticks[a] else 0.0,
            "time_to_first_s": round((first_match[a] - first[a]) / 1000.0, 1) if a in first_match else None,
            "rmse_pos_m": round(math.sqrt(sum(e * e for e in e3) / len(e3)), 1) if e3 else None,
            "rmse_horiz_m": round(math.sqrt(sum(e * e for e in e2) / len(e2)), 1) if e2 else None,
            "id_switches": switches, "n_track_ids": len(set(seq))}
    return {"per_actor": per_actor, "confirmed_track_seconds": track_secs,
            "false_track_share": round(unmatched_secs / track_secs, 4) if track_secs else 0.0,
            "ghost_track_ids": sorted(k for k, v in per_track_unmatched.items() if v / per_track_total[k] > 0.5),
            "n_track_ids": len({r["track_id"] for r in tracks}), "gate_m": gate_m}
