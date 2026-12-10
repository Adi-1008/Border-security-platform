"""Simulation runner: steps physics, samples sensors, applies network impairments, emits events.

Output events are `(rx_ts_ms, topic, key, bytes)` sorted by RECEIVE time (so jitter can reorder
messages relative to their event time - exactly like a real network). Each raw message is wrapped in
an envelope {"rx_ts_ms": ..., "payload": {...}} emulating the transport layer's receive stamp.
"""
from __future__ import annotations
import json
import time
from dataclasses import dataclass
from typing import Iterator, List, Tuple

import numpy as np

from .. import config
from ..bus import Bus
from ..schema import TruthState
from .scenarios import Scenario
from .sensors import SimContext
from .. import geo


@dataclass
class Impairments:
    """Controlled data dirt. Set all to 0 for a clean feed."""
    drop_p: float = 0.005        # lost packets
    dup_p: float = 0.01          # duplicated packets (retransmits)
    malformed_p: float = 0.004   # corrupted payloads
    jitter_ms_max: float = 200   # random network delay -> out-of-order arrival
    base_latency_ms: float = 15

    @classmethod
    def clean(cls):
        return cls(0, 0, 0, 0, 5)


def _malform(raw: dict, rng) -> bytes:
    mode = int(rng.integers(0, 4))
    s = json.dumps({"rx_ts_ms": 0, "payload": raw})
    if mode == 0:
        return s[: int(len(s) * rng.uniform(0.3, 0.9))].encode()      # truncated JSON
    if mode == 1:
        d = {"payload": {k: v for k, v in raw.items() if rng.random() > 0.4}}   # missing fields
        return json.dumps(d).encode()
    if mode == 2:
        return b"\x00\xff\xfegarbage"
    return json.dumps({"payload": {**raw, "plots": "NaN"}}).encode()   # wrong types


class Simulation:
    def __init__(self, scenario: Scenario, seed: int = 0, impairments: Impairments | None = None,
                 t0_ms: int = 1_800_000_000_000, dt: float = 0.1):
        self.sc, self.seed = scenario, seed
        self.imp = impairments if impairments is not None else Impairments()
        self.t0_ms, self.dt = t0_ms, dt
        self.ctx = SimContext(t0_ms, config.settings.origin_lat, config.settings.origin_lon, scenario.wind)

    def events(self) -> Iterator[Tuple[int, str, str, bytes]]:
        rng = np.random.default_rng(self.seed)
        out: List[Tuple[int, str, str, bytes]] = []
        n = int(self.sc.duration_s / self.dt)
        next_truth = 0.0
        for i in range(n + 1):
            t = i * self.dt
            for a in self.sc.actors:
                a.step(t, self.dt, self.sc.wind, rng)
            for s in self.sc.sensors:
                if s.due(t):
                    for topic, key, raw, _t_ev in s.sample(t, self.sc.actors, rng, self.ctx):
                        out.extend(self._transmit(topic, key, raw, t, rng))
            # ground truth at 1 Hz + on every drop event
            dropping = any(a.drop_event for a in self.sc.actors)
            if t + 1e-9 >= next_truth or dropping:
                if t + 1e-9 >= next_truth:
                    next_truth += 1.0
                for a in self.sc.actors:
                    if a.active or a.drop_event:
                        out.append(self._truth(a, t))
        out.sort(key=lambda e: e[0])
        yield from out

    # -- internals ---------------------------------------------------------------------------
    def _transmit(self, topic, key, raw, t, rng):
        imp = self.imp
        if rng.random() < imp.drop_p:
            return []
        base_rx = int(self.t0_ms + t * 1000 + imp.base_latency_ms)
        copies = 2 if rng.random() < imp.dup_p else 1
        res = []
        for c in range(copies):
            rx = base_rx + int(rng.uniform(0, imp.jitter_ms_max) if imp.jitter_ms_max else 0) + c * 30
            if rng.random() < imp.malformed_p:
                res.append((rx, topic, key, _malform(raw, rng)))
            else:
                res.append((rx, topic, key, json.dumps({"rx_ts_ms": rx, "payload": raw}).encode()))
        return res

    def _truth(self, a, t):
        lat, lon, alt = self.ctx.lla(a.x, a.y, a.z)
        ll = None
        if a.drop_event and a.landing:
            ll = self.ctx.lla(a.landing[0], a.landing[1], 0.0)
        ts = TruthState(t_ms=int(self.t0_ms + t * 1000), actor_id=a.actor_id, actor_type=a.actor_type,
                        lat=lat, lon=lon, alt_m=alt, vel_e_mps=a.vx, vel_n_mps=a.vy, vel_u_mps=a.vz,
                        carrying_payload=bool(a.payload), drop_event=a.drop_event,
                        landing_lat=ll[0] if ll else None, landing_lon=ll[1] if ll else None)
        return (ts.t_ms, config.TOPIC_TRUTH, a.actor_id, ts.model_dump_json().encode())


def publish(sim: Simulation, bus: Bus, realtime_factor: float = 0.0) -> int:
    """Push all events to the bus. realtime_factor: 0 = as fast as possible, 1 = wall-clock, 5 = 5x."""
    n = 0
    start_wall = time.monotonic()
    first_ts = None
    for rx, topic, key, payload in sim.events():
        if realtime_factor > 0:
            first_ts = first_ts or rx
            due = (rx - first_ts) / 1000.0 / realtime_factor
            delay = due - (time.monotonic() - start_wall)
            if delay > 0:
                time.sleep(delay)
        bus.publish(topic, key, payload)
        n += 1
    bus.flush()
    return n
