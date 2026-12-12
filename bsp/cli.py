"""Command line entry: python -m bsp.cli <command>

  dryrun        whole pipeline in-process (no Docker): sim -> gateway -> archiver -> local ./lake
  infra-init    create Kafka topics + MinIO bucket
  simulate      publish a scenario to Kafka (live infra)
  gateway       run the ingestion gateway against Kafka
  clean         run the Step-2 cleaner (dedupe + reorder) against Kafka
  gate          run the Step-2 radar gate (false alarms/outliers) against Kafka
  track         run the Step-3a fusion tracker (EKF + GNN) against Kafka -> fusion.tracks
  features      build labelled ML feature tables from the lake (labels from sim.truth)
  report        data-quality report: every cleaning stage scored against sim.truth
  archive       run the cold-path archiver against Kafka -> MinIO
  dataset       generate the seeded ML dataset (track rows + drop events) from many simulation runs
  dropzone      fit + score the drop-zone physics baseline on the seeded dataset (train/test split by seed)
  seed-postgis  load sensors, geofences, corridors, synthetic seizure history
"""
from __future__ import annotations
import argparse
import json
import logging
import sys

from . import config
from .archiver.archiver import Archiver
from .archiver.sinks import make_sink
from .clean.radar_gate import Gater
from .clean.stream import Cleaner
from .bus import KafkaBus, ensure_topics
from .gateway.gateway import Gateway
from .fusion.runner import FusionRunner
from .lake import Lake
from .pipeline import build_sim, run_local
from .sim.runner import publish


def _sim(args):
    return build_sim(args.scenario, args.seed, args.clean, args.eo_skew_s, args.radar_skew_s)


def cmd_dryrun(a):
    sink = make_sink("local", a.lake)
    print(json.dumps(run_local(sink, _sim(a), a.lateness_ms), indent=2))


def cmd_infra_init(a):
    s = config.settings
    ensure_topics(s.kafka_bootstrap, config.ALL_TOPICS)
    make_sink("s3")  # creates bucket if missing
    print("topics + bucket ready")


def cmd_simulate(a):
    bus = KafkaBus(config.settings.kafka_bootstrap)
    n = publish(_sim(a), bus, realtime_factor=a.speed)
    print(f"published {n} events")


def cmd_gateway(a):
    st = Gateway(KafkaBus(config.settings.kafka_bootstrap)).run(idle_stop_s=a.idle_stop)
    print(dict(st))


def cmd_clean(a):
    st = Cleaner(KafkaBus(config.settings.kafka_bootstrap), a.lateness_ms,
                estimate_skew=not a.no_skew_correction).run(idle_stop_s=a.idle_stop)
    print(st)


def cmd_gate(a):
    print(Gater(KafkaBus(config.settings.kafka_bootstrap)).run(idle_stop_s=a.idle_stop))


def cmd_track(a):
    topic = config.TOPIC_GATED if a.input == "gated" else config.TOPIC_CLEAN
    print(FusionRunner(KafkaBus(config.settings.kafka_bootstrap), topic).run(idle_stop_s=a.idle_stop))


def cmd_archive(a):
    st = Archiver(KafkaBus(config.settings.kafka_bootstrap), make_sink(a.sink, a.lake)).run(idle_stop_s=a.idle_stop)
    print(st)


def cmd_features(a):
    from .features.tables import write_features
    print(write_features(Lake(make_sink(a.sink, a.lake)), make_sink(a.sink, a.lake)))


def cmd_report(a):
    from .eval.report import build_report, render_markdown
    rep = build_report(Lake(make_sink(a.sink, a.lake)))
    md = render_markdown(rep)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(md)
        open(a.out.rsplit(".", 1)[0] + ".json", "w", encoding="utf-8").write(json.dumps(rep, indent=2))
        print(f"wrote {a.out} (+ .json)")
    else:
        print(md)


def cmd_dataset(a):
    from .dataset import generate
    seeds = list(range(a.seed_start, a.seed_end))
    m = generate(seeds, a.out, a.scenario, a.workers, a.keep_lakes)
    print(json.dumps({k: v for k, v in m.items() if k != "per_seed"}, indent=1))


def cmd_dropzone(a):
    from .dropzone.run import run
    print(run(a.data, a.fit, a.out, predictor=a.predictor))


def cmd_seed(a):
    from .seed import seed_postgis
    seed_postgis(a.seed)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    p = argparse.ArgumentParser(prog="bsp")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_sim(sp):
        sp.add_argument("--scenario", default="demo")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--clean", action="store_true", help="no packet loss/dups/malformed/jitter")
        sp.add_argument("--eo-skew-s", type=float, default=0.0, help="inject EO camera clock offset (s)")
        sp.add_argument("--radar-skew-s", type=float, default=0.0, help="inject radar clock offset (s)")

    sp = sub.add_parser("dryrun"); add_sim(sp); sp.add_argument("--lake", default="./lake")
    sp.add_argument("--lateness-ms", type=int, default=500); sp.set_defaults(f=cmd_dryrun)
    sub.add_parser("infra-init").set_defaults(f=cmd_infra_init)
    sp = sub.add_parser("simulate"); add_sim(sp)
    sp.add_argument("--speed", type=float, default=1.0, help="realtime factor; 0 = as fast as possible")
    sp.set_defaults(f=cmd_simulate)
    sp = sub.add_parser("gateway"); sp.add_argument("--idle-stop", type=float, default=None); sp.set_defaults(f=cmd_gateway)
    sp = sub.add_parser("clean"); sp.add_argument("--idle-stop", type=float, default=None)
    sp.add_argument("--no-skew-correction", action="store_true")
    sp.add_argument("--lateness-ms", type=int, default=500); sp.set_defaults(f=cmd_clean)
    sp = sub.add_parser("gate"); sp.add_argument("--idle-stop", type=float, default=None); sp.set_defaults(f=cmd_gate)
    sp = sub.add_parser("track"); sp.add_argument("--idle-stop", type=float, default=None)
    sp.add_argument("--input", choices=["clean", "gated"], default="clean"); sp.set_defaults(f=cmd_track)
    sp = sub.add_parser("archive"); sp.add_argument("--sink", choices=["s3", "local"], default="s3")
    sp.add_argument("--lake", default="./lake"); sp.add_argument("--idle-stop", type=float, default=None)
    sp.set_defaults(f=cmd_archive)
    sp = sub.add_parser("features"); sp.add_argument("--sink", choices=["s3", "local"], default="local")
    sp.add_argument("--lake", default="./lake"); sp.set_defaults(f=cmd_features)
    sp = sub.add_parser("report"); sp.add_argument("--sink", choices=["s3", "local"], default="local")
    sp.add_argument("--lake", default="./lake"); sp.add_argument("--out", default=None); sp.set_defaults(f=cmd_report)
    sp = sub.add_parser("dataset"); sp.add_argument("--seed-start", type=int, default=0)
    sp.add_argument("--seed-end", type=int, default=300, help="exclusive"); sp.add_argument("--out", default="./dataset")
    sp.add_argument("--scenario", default="random"); sp.add_argument("--workers", type=int, default=1)
    sp.add_argument("--keep-lakes", default=None, help="keep each run's lake under this dir (one subdir per seed)")
    sp.set_defaults(f=cmd_dataset)
    sp = sub.add_parser("dropzone"); sp.add_argument("--data", default="./dataset")
    sp.add_argument("--fit", action="store_true", help="refit the physics parameters on TRAIN seeds (writes params.json)")
    sp.add_argument("--predictor", choices=["physics", "learned"], default="learned")
    sp.add_argument("--out", default=None); sp.set_defaults(f=cmd_dropzone)
    sp = sub.add_parser("seed-postgis"); sp.add_argument("--seed", type=int, default=7); sp.set_defaults(f=cmd_seed)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    sys.exit(main())
