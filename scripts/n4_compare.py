"""Compare the shipped physics baseline with the N4 learned gates on a dataset split (truth used only to score).
    python scripts/n4_compare.py --data ./dataset --split test"""
import argparse
import json

from bsp.dropzone import learned, physics
from bsp.dropzone.evaluate import Dataset, evaluate
from bsp.dropzone.train import load_gate, load_residual


def row(name, r):
    fa, f, t10, lead = r["false_alert_track_share"], r["landing_error_at_first_alert"]["all"], r["landing_error_before_release"]["T-10s"]["all"], r["lead_time_s"] or {}
    nd = sum(v["tracks"] for c, v in fa.items() if c != "dropper_after_release")
    na = sum(v["alerted"] for c, v in fa.items() if c != "dropper_after_release")
    g = lambda c, k="alerted": fa.get(c, {}).get(k)
    return (f"{name:34s} warned {r['warned_before_release']:.3f} lead {lead.get('median')} (p10 {lead.get('p10')}) | first-alert med {f.get('median')} cep90 {f.get('cep90')} "
            f"| T-10 med {t10.get('median')} cep90 {t10.get('cep90')} <100m {t10.get('hit<100m')} | alerts: bird {g('bird')}/{g('bird','tracks')} mimic {g('nondropper_mimic')}/{g('nondropper_mimic','tracks')} "
            f"transit {g('nondropper_transit')}/{g('nondropper_transit','tracks')} ghost {g('ghost')}/{g('ghost','tracks')} all-nondropper {na}/{nd} ({na / max(nd, 1):.3f})")


def paired(base, other):
    """Droppers warned by only one of the two predictors (same seeds): the honest way to size a recall difference."""
    b, o = base["per_seed_warned"], other["per_seed_warned"]
    return sum(b[s] and not o[s] for s in b), sum(o[s] and not b[s] for s in b), len(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    d = Dataset(a.data)
    seeds = d.seeds(a.split)
    print(f"{a.data} split={a.split} seeds={len(seeds)}")
    base = evaluate(physics.factory(), d, seeds)
    print(row("physics baseline", base))
    for fs in ("kinematic", "hotspot"):
        gate = load_gate(fs)
        m = gate.d["meta"]
        for res_name, res in (("", None), ("+residual", load_residual(fs))):
            f = learned.factory(gate, m["p_star"], m["k_consec"], residual=res)
            r = evaluate(f, d, seeds)
            bo, oo, n = paired(base, r)
            print(row(f"gate-{fs}{res_name}", r) + f" | droppers warned only by baseline {bo}, only by gate {oo} (of {n})")


if __name__ == "__main__":
    main()
