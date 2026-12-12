"""Score the tracker on the N1a edge-case scenarios (truth-scored; evaluation only).

    python scripts/edge_eval.py --seeds 0 1 2
Prints, per scenario and seed, the hostile's track completeness, time-to-first-track, horizontal error, ID switches,
acoustic/RF/camera/radar detections of it, and the share of ghost track-seconds.
"""
import argparse
import tempfile
import time
from collections import Counter

from bsp.archiver.sinks import LocalSink
from bsp.eval.labels import TruthIndex, label_angular
from bsp.eval.track_eval import evaluate_tracks
from bsp.lake import Lake
from bsp.pipeline import run_local


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--scenarios", nargs="+", default=["edge_zero_rf_blind", "edge_tethered", "edge_long_loiter"])
    args = ap.parse_args()
    for name in args.scenarios:
        for seed in args.seeds:
            t0 = time.time()
            sink = LocalSink(tempfile.mkdtemp())
            run_local(sink, scenario=name, seed=seed)
            lake = Lake(sink)
            truth = lake.pylist("truth")
            ev = evaluate_tracks(lake.pylist("tracks"), truth)
            h = ev["per_actor"]["hostile_1"]
            idx = TruthIndex(truth)
            seen = Counter()
            for r in lake.pylist("gated"):
                from types import SimpleNamespace
                m = SimpleNamespace(**r)
                if r["kind"] == "range_az_el":
                    continue
                lab = label_angular(m, idx)
                if lab.actor_id == "hostile_1":
                    seen[r["sensor_type"]] += 1
            keep = {k: h.get(k) for k in ("completeness", "time_to_first_s", "rmse_horiz_m", "id_switches", "n_track_ids")}
            print(f"{name:20s} seed {seed}: {keep} bearing/angular detections of hostile_1 {dict(seen)} "
                  f"ghost_share={ev['false_track_share']} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
