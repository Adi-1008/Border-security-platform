"""In-process pipeline (no Docker): sim -> gateway -> cleaner -> radar gate -> tracker -> archiver -> any Sink."""
from __future__ import annotations
from typing import Optional

from .archiver.archiver import Archiver
from .archiver.sinks import Sink
from .bus import MemoryBus
from .clean.radar_gate import Gater
from . import config
from .clean.stream import Cleaner
from .fusion.runner import FusionRunner
from .gateway.gateway import Gateway
from .sim import scenarios
from .sim.runner import Impairments, Simulation, publish


def build_sim(scenario: str = "demo", seed: int = 0, clean: bool = False, eo_skew_s: float = 0.0,
              radar_skew_s: float = 0.0) -> Simulation:
    sc = scenarios.get(scenario, seed)
    for s in sc.sensors:                       # optional injected clock skew (for testing Step 2c)
        if s.sensor_id.startswith("EO-"):
            s.clock_offset_s = eo_skew_s
        elif s.sensor_id.startswith("RDR-"):
            s.clock_offset_s = radar_skew_s
    return Simulation(sc, seed=seed, impairments=Impairments.clean() if clean else Impairments())


def run_local(sink: Sink, sim: Optional[Simulation] = None, lateness_ms: int = 500,
              fusion_input: str = config.TOPIC_CLEAN, **sim_kw) -> dict:
    sim = sim or build_sim(**sim_kw)
    bus = MemoryBus()
    n = publish(sim, bus)
    gstats = dict(Gateway(bus).run())
    cstats = Cleaner(bus, lateness_ms).run()
    rstats = Gater(bus).run()
    fstats = FusionRunner(bus, fusion_input).run()
    astats = Archiver(bus, sink).run(idle_stop_s=0.2)
    return {"sim_events": n, "gateway": gstats, "cleaner": cstats, "radar_gate": rstats, "fusion": fstats, "archived_rows": astats,
            "lake_files": len(sink.list())}
