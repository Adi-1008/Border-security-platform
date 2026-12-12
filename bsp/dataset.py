"""N1 - seeded ML dataset generator: track-level feature rows + true drop events from many `random_incursion` seeds.

Each seed is its own simulation run through the in-process pipeline into its OWN lake directory (reports and
truth are keyed by actor id, so lakes are never shared between runs). Rows are extracted from the FUSED TRACKS
(what a deployed model would see) and joined with simulator truth as `label_*` columns only.

Columns
  keys      seed, track_id, t_ms
  features  e_m, n_m, u_m, vel_e, vel_n, vel_u, speed_mps, heading_deg, pos_sigma_m, age_s, n_updates,
            time_since_update_s, n_sensor_types, sensors, d_speed_5s, d_alt_10s, speed_min_30s,
            dist_to_nearest_hotspot_m, hotspot_bearing_rel_deg      (hotspots = the known synthetic seizure history)
  labels    label_* (truth/generator derived; NEVER model inputs): actor id/type, drop kind, dropped_already,
            time_to_drop_s, landing/release ENU, wind, hotspot index
Outputs (under --out)
  track_rows.parquet, drop_events.parquet, manifest.json (per-seed meta + realised mixture), dataset_card.md

DATASET CARD / DISCLOSURE (also written to dataset_card.md): everything here is SYNTHETIC. The generator DEFINES what
is learnable: drops are drawn from a stated mixture (55% around three seeded hotspots, 25% uniform off-hotspot, 20%
non-droppers), the physics is ballistic fall + constant wind with no drag, and launch points are tied to drop points.
A model that recovers the hotspot prior or the ballistic drift is recovering the generator. Seeds are NOT split here:
N2 splits train/test BY SEED. Realised mixture proportions vary by seed range (see manifest).
"""
from __future__ import annotations
import json
import math
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import config, geo
from .archiver.sinks import LocalSink
from .eval.labels import TruthIndex
from .lake import Lake
from .pipeline import run_local
from .sim import scenarios
from .sim.hotspots import HOTSPOTS

KEY_COLS = ("seed", "track_id", "t_ms")
FEATURE_COLS = ("e_m", "n_m", "u_m", "vel_e", "vel_n", "vel_u", "speed_mps", "heading_deg", "pos_sigma_m", "age_s",
                "n_updates", "time_since_update_s", "n_sensor_types", "sensors", "d_speed_5s", "d_alt_10s",
                "speed_min_30s", "dist_to_nearest_hotspot_m", "hotspot_bearing_rel_deg")
MATCH_GATE_M = 250.0     # track -> truth actor label gate (same as the tracker evaluation)


def _enu(lat, lon, alt) -> np.ndarray:
    s = config.settings
    return np.array(geo.lla_to_enu(lat, lon, alt, s.origin_lat, s.origin_lon, 0.0))


def _trailing(hist: List[Tuple[int, dict]], t_ms: int, back_s: float, key: str):
    """Value of `key` at the last history row at least back_s seconds before t_ms (None if the track is younger)."""
    tgt = t_ms - back_s * 1000
    best = None
    for t, r in hist:
        if t <= tgt:
            best = r[key]
        else:
            break
    return best


def extract_rows(seed: int, tracks: List[dict], truth: List[dict], meta: dict) -> Tuple[List[dict], List[dict]]:
    idx = TruthIndex(truth)
    drops = {}
    drop_rows = []
    for a in idx.actors():
        for r in idx.rows[a]:
            if r["drop_event"] and a not in drops:
                drops[a] = r
                rel = _enu(r["lat"], r["lon"], r["alt_m"])
                land = _enu(r["landing_lat"], r["landing_lon"], 0.0) if r["landing_lat"] is not None else None
                drop_rows.append({
                    "seed": seed, "actor_id": a, "t_ms": r["t_ms"], "release_e": float(rel[0]), "release_n": float(rel[1]),
                    "release_alt_m": float(rel[2]), "landing_e": float(land[0]) if land is not None else None,
                    "landing_n": float(land[1]) if land is not None else None,
                    "wind_e": meta.get("wind_e"), "wind_n": meta.get("wind_n"),
                    "drop_kind": meta.get("drop_kind"), "hotspot_idx": meta.get("hotspot_idx")})
    by_track: Dict[int, List[dict]] = defaultdict(list)
    for r in sorted(tracks, key=lambda r: (r["track_id"], r["t_ms"])):
        by_track[r["track_id"]].append(r)
    out: List[dict] = []
    for tid, rows in by_track.items():
        hist: List[Tuple[int, dict]] = []
        for r in rows:
            p = _enu(r["lat"], r["lon"], r["alt_m"])
            t = r["t_ms"]
            # label: nearest truth actor within the gate (None for ghost tracks)
            best, best_d = None, MATCH_GATE_M
            for a in idx.actors():
                pos = idx.at(a, t)
                if pos is not None:
                    d = float(np.linalg.norm(_enu(*pos) - p))
                    if d < best_d:
                        best, best_d = a, d
            sp5, alt10 = _trailing(hist, t, 5, "speed_mps"), _trailing(hist, t, 10, "alt_m")
            sp30 = [h["speed_mps"] for ht, h in hist if ht >= t - 30_000]
            dh = [(math.hypot(p[0] - hx, p[1] - hy), hx, hy) for hx, hy in HOTSPOTS]
            dmin, hx, hy = min(dh)
            brg = math.degrees(math.atan2(hx - p[0], hy - p[1])) % 360.0
            row = {"seed": seed, "track_id": tid, "t_ms": t,
                   "e_m": float(p[0]), "n_m": float(p[1]), "u_m": float(p[2]), "vel_e": r["vel_e_mps"],
                   "vel_n": r["vel_n_mps"], "vel_u": r["vel_u_mps"], "speed_mps": r["speed_mps"],
                   "heading_deg": r["heading_deg"], "pos_sigma_m": r["pos_sigma_m"], "age_s": r["age_s"],
                   "n_updates": r["n_updates"], "time_since_update_s": r["time_since_update_s"],
                   "n_sensor_types": len(r["sensors"].split(",")) if r["sensors"] else 0, "sensors": r["sensors"],
                   "d_speed_5s": None if sp5 is None else r["speed_mps"] - sp5,
                   "d_alt_10s": None if alt10 is None else r["alt_m"] - alt10,
                   "speed_min_30s": min(sp30 + [r["speed_mps"]]),
                   "dist_to_nearest_hotspot_m": dmin,
                   "hotspot_bearing_rel_deg": (brg - r["heading_deg"] + 180.0) % 360.0 - 180.0}
            lab = {"label_actor_id": best, "label_actor_type": idx.actor_type(best) if best else "none",
                   "label_drop_kind": meta.get("drop_kind"), "label_hotspot_idx": meta.get("hotspot_idx"),
                   "label_wind_e": meta.get("wind_e"), "label_wind_n": meta.get("wind_n"),
                   "label_dropped_already": None, "label_time_to_drop_s": None,
                   "label_landing_e": None, "label_landing_n": None, "label_release_e": None, "label_release_n": None}
            d = drops.get(best) if best else None
            if d is not None:
                lab["label_dropped_already"] = bool(d["t_ms"] <= t)
                lab["label_time_to_drop_s"] = (d["t_ms"] - t) / 1000.0 if d["t_ms"] > t else None
                land = _enu(d["landing_lat"], d["landing_lon"], 0.0)
                rel = _enu(d["lat"], d["lon"], d["alt_m"])
                lab.update(label_landing_e=float(land[0]), label_landing_n=float(land[1]),
                           label_release_e=float(rel[0]), label_release_n=float(rel[1]))
            elif best:
                lab["label_dropped_already"] = False
            out.append({**row, **lab})
            hist.append((t, r))
    return out, drop_rows


def run_seed(args) -> dict:
    seed, scenario, keep_dir = args
    work = os.path.join(keep_dir, f"seed_{seed}") if keep_dir else tempfile.mkdtemp(prefix=f"bsp_seed{seed}_")
    try:
        sc = scenarios.get(scenario, seed)
        meta = dict(sc.meta)
        sink = LocalSink(work)
        from .pipeline import build_sim
        run_local(sink, build_sim(scenario, seed))
        lake = Lake(sink)
        rows, drops = extract_rows(seed, lake.pylist("tracks"), lake.pylist("truth"), meta)
        return {"seed": seed, "meta": meta, "rows": rows, "drops": drops, "error": None}
    except Exception as e:  # noqa: BLE001  (one bad seed must not kill a 300-seed job; it is recorded in the manifest)
        return {"seed": seed, "meta": {}, "rows": [], "drops": [], "error": f"{type(e).__name__}: {e}"}
    finally:
        if not keep_dir:
            shutil.rmtree(work, ignore_errors=True)


def generate(seeds: List[int], out_dir: str, scenario: str = "random", workers: int = 1,
             keep_lakes: Optional[str] = None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    if keep_lakes:
        os.makedirs(keep_lakes, exist_ok=True)
    jobs = [(s, scenario, keep_lakes) for s in seeds]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(run_seed, jobs))
    else:
        results = [run_seed(j) for j in jobs]
    rows = [r for res in results for r in res["rows"]]
    drops = [d for res in results for d in res["drops"]]
    if rows:
        pq.write_table(pa.Table.from_pylist(rows), os.path.join(out_dir, "track_rows.parquet"), compression="zstd")
    if drops:
        pq.write_table(pa.Table.from_pylist(drops), os.path.join(out_dir, "drop_events.parquet"), compression="zstd")
    kinds = Counter(res["meta"].get("drop_kind") for res in results if res["error"] is None)
    manifest = {"scenario": scenario, "seeds": seeds, "n_seeds": len(seeds), "n_track_rows": len(rows),
                "n_drop_events": len(drops), "realised_drop_kind": dict(kinds),
                "errors": {res["seed"]: res["error"] for res in results if res["error"]},
                "per_seed": {res["seed"]: res["meta"] for res in results}}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    with open(os.path.join(out_dir, "dataset_card.md"), "w", encoding="utf-8") as f:
        f.write(_card(manifest))
    return manifest


def _card(m: dict) -> str:
    tot = max(sum(m["realised_drop_kind"].values()), 1)
    mix = ", ".join(f"{k}: {v} ({v / tot:.0%})" for k, v in sorted(m["realised_drop_kind"].items(), key=str))
    return f"""# Synthetic drop-zone dataset

**All data is SYNTHETIC. The generator defines what is learnable.**

- Scenario `{m['scenario']}`, seeds {m['seeds'][0]}..{m['seeds'][-1]} ({m['n_seeds']} runs), {m['n_track_rows']} track rows,
  {m['n_drop_events']} drop events. Failed seeds: {len(m['errors'])}.
- Realised hostile behaviour mixture: {mix}. Target mixture: 55% hotspot / 25% off-hotspot / 20% non-droppers.
- Physics: ballistic fall (no drag) + constant wind per run; drop altitude 15-60 m; launch points tied to drop points.
- Drops near hotspots are drawn from hotspots by construction: a model that "predicts" the hotspot learns the generator.
- Rows are FUSED-TRACK features (what a deployed model would see). Columns starting `label_` come from simulator truth /
  generator metadata and must NEVER be model inputs. `hotspot` features use the known synthetic seizure history.
- No train/test split is made here: split BY SEED (N2). Tune on some seeds, report on held-out seeds.
"""
