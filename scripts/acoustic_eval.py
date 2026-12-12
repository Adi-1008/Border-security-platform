"""Truth-scored evaluation of the simulated acoustic picket line (EVALUATION ONLY; reads sim.truth).

Reports, over the given seeds: detection probability vs node-to-target range, median/90th-percentile detection
range, spurious detections per node-hour, per-actor coverage vs the other sensors, and a sensitivity sweep over
ambient noise. All physics constants are ASSUMPTIONS (see bsp/sim/sensors.py AcousticNode): these numbers describe
the simulator, not a real device.

    python scripts/acoustic_eval.py --seeds 0 1 2 3
"""
from __future__ import annotations
import argparse
import json
import math
import statistics
from collections import defaultdict
from types import SimpleNamespace

from bsp import config
from bsp.bus import MemoryBus
from bsp.eval.labels import TruthIndex, label_angular
from bsp.gateway.gateway import Gateway
from bsp.gateway.registry import ACOUSTIC_NODES, load_registry
from bsp.schema import Measurement
from bsp.sim import scenarios
from bsp.sim.runner import Impairments, Simulation, publish
from bsp import geo

BINS = [(0, 100), (100, 200), (200, 300), (300, 400), (400, 600)]


def run(seed: int, ambient_db: float):
    sc = scenarios.demo_acoustic(seed, ambient_db)
    bus = MemoryBus()
    publish(Simulation(sc, seed=seed, impairments=Impairments.clean()), bus)
    Gateway(bus).run()
    meas = [Measurement.model_validate_json(v) for _, _, v in bus.subscribe([config.TOPIC_CANONICAL], "e")]
    truth = [json.loads(v) for _, _, v in bus.subscribe([config.TOPIC_TRUTH], "e")]
    return sc, meas, truth


def evaluate(seeds, ambient_db):
    reg = load_registry()
    opp, hit = defaultdict(int), defaultdict(int)
    det_ranges, spurious, node_s, chance = [], 0, 0.0, 0
    cover = defaultdict(lambda: defaultdict(set))      # actor -> sensor type -> set of seconds seen
    active = defaultdict(set)
    n_ac = 0
    for seed in seeds:
        sc, meas, truth = run(seed, ambient_db)
        idx = TruthIndex(truth)
        node_s += len(ACOUSTIC_NODES) * sc.duration_s
        ac = [m for m in meas if m.sensor_type.value == "acoustic"]
        n_ac += len(ac)
        seen = defaultdict(set)                         # (node, actor) -> truth seconds with a detection
        for m in ac:
            lab = label_angular(m, idx, k=3.0)
            if lab.actor_id is None:
                spurious += 1
                continue
            lat, lon, alt = idx.at(lab.actor_id, m.t_event_ms)
            x, y, z = geo.lla_to_enu(lat, lon, alt, m.sensor_lat, m.sensor_lon, m.sensor_alt_m)
            d = math.sqrt(x * x + y * y + z * z)
            if d > 700.0:       # beyond any plausible detection: a false alarm that matched a far actor by chance
                chance += 1
                continue
            det_ranges.append(d)
            seen[(m.sensor_id, lab.actor_id)].add(round(m.t_event_ms / 1000))
        for m in meas:
            if m.sensor_type.value in ("radar", "rf", "eo", "cuas", "acoustic"):
                lab = label_angular(SimpleNamespace(**m.model_dump()), idx) if m.kind.value != "range_az_el" else None
                if lab is not None and lab.actor_id and lab.n_candidates == 1:
                    cover[(seed, lab.actor_id)][m.sensor_type.value].add(round(m.t_event_ms / 1000))
        for a in idx.actors():
            for r in idx.rows[a]:
                if not r["t_ms"] or r["alt_m"] is None:
                    continue
                sec = round(r["t_ms"] / 1000)
                active[(seed, a)].add(sec)
                for sid, nx, ny, nz in ACOUSTIC_NODES:
                    info = reg[sid]
                    x, y, z = geo.lla_to_enu(r["lat"], r["lon"], r["alt_m"], info.lat, info.lon, info.alt_m)
                    d = math.sqrt(x * x + y * y + z * z)
                    for lo, hi in BINS:
                        if lo <= d < hi and idx.actor_type(a) != "bird":
                            opp[(lo, hi)] += 1
                            hit[(lo, hi)] += any(abs(sec - s) <= 1 for s in seen.get((sid, a), ()))
    spurious += chance
    pd = {f"{lo}-{hi} m": (round(hit[(lo, hi)] / opp[(lo, hi)], 3) if opp[(lo, hi)] else None, opp[(lo, hi)])
          for lo, hi in BINS}
    rng = sorted(det_ranges)
    return {"ambient_db": ambient_db, "n_acoustic_msgs": n_ac, "pd_by_range(pd, n_opportunities)": pd,
            "detection_range_m (matched, <700 m)": {"median": round(statistics.median(rng), 0) if rng else None,
                                  "p90": round(rng[int(0.9 * (len(rng) - 1))], 0) if rng else None},
            "spurious_per_node_hour": round(spurious / (node_s / 3600), 2),
            "_cover": cover, "_active": active}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    args = ap.parse_args()
    print(f"seeds {args.seeds} (none used to tune anything: constants are assumptions)\n")
    for amb in (40.0, 50.0, 60.0):
        r = evaluate(args.seeds, amb)
        cover, active = r.pop("_cover"), r.pop("_active")
        print(json.dumps(r, indent=1))
        if amb == 40.0:
            print("\nper-actor share of active seconds with >=1 unambiguous detection, by sensor (first seed only):")
            s0 = args.seeds[0]
            for (seed, a), secs in sorted(cover.items()):
                if seed != s0:
                    continue
                n = max(len(active[(seed, a)]), 1)
                print(f"  {a:12s} " + "  ".join(f"{k}={len(v) / n:.2f}" for k, v in sorted(secs.items())))
        print()


if __name__ == "__main__":
    main()
