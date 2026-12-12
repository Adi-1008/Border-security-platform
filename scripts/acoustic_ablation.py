"""Does feeding acoustic bearings to the tracker help or hurt? Same simulated world (same RNG stream) run twice:
acoustic bearings fused vs. acoustic messages dropped at the gateway. Truth-scored (evaluation only).

    python scripts/acoustic_ablation.py --seeds 0 1 2 3 4 5 6 7
"""
import argparse
import statistics
import tempfile

import bsp.gateway.gateway as gw
from bsp import config
from bsp.archiver.sinks import LocalSink
from bsp.eval.track_eval import evaluate_tracks
from bsp.lake import Lake
from bsp.pipeline import run_local

_orig = gw.build_adapters


def _without_acoustic(reg):
    a = _orig(reg)
    a.pop(config.TOPIC_RAW_ACOUSTIC)
    return a


def one(seed, use_acoustic, scenario="demo_acoustic"):
    gw.build_adapters = _orig if use_acoustic else _without_acoustic
    try:
        sink = LocalSink(tempfile.mkdtemp())
        run_local(sink, scenario=scenario, seed=seed)
        lake = Lake(sink)
        return evaluate_tracks(lake.pylist("tracks"), lake.pylist("truth"))
    finally:
        gw.build_adapters = _orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    args = ap.parse_args()
    rows = {"fused": [], "dropped": []}
    for s in args.seeds:
        for label, flag in (("fused", True), ("dropped", False)):
            ev = one(s, flag)
            h = ev["per_actor"]
            rows[label].append((ev["false_track_share"], *(h[a]["rmse_horiz_m"] for a in ("hostile_1", "hostile_2")),
                                *(h[a]["completeness"] for a in ("hostile_1", "hostile_2")),
                                sum(v["id_switches"] for v in h.values())))
        print(s, "fused", rows["fused"][-1], "dropped", rows["dropped"][-1], flush=True)
    names = ["false_track_share", "h1_rmse_m", "h2_rmse_m", "h1_compl", "h2_compl", "id_switches"]
    for label, r in rows.items():
        print(label, {n: round(statistics.mean(x for x in col if x is not None), 3) for n, col in zip(names, zip(*r))})


if __name__ == "__main__":
    main()
