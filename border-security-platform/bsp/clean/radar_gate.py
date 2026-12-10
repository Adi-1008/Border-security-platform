"""Step 2b - radar gating: reject false alarms and gross range outliers WITHOUT using ground truth.

Principle (scan-to-scan persistence): a real target leaves a trail, clutter and multipath outliers do
not. A radar plot is KEPT if some plot from the same radar in an adjacent scan lies within what a target
could plausibly have travelled, checked PER COMPONENT (range, azimuth, elevation):
|difference| <= max_speed * dt + n_sigma * sqrt(2) * sigma. Per-component matters: angular noise grows with
range (1 deg ~ 140 m at 8 km) and would hide 300-900 m range outliers in a Euclidean gate, whereas range
noise is only ~15 m. Otherwise the plot is REJECTED (archived
on telemetry.rejected, never deleted). Isolated true detections are kept if EITHER neighbour scan
supports them, so a single missed detection does not kill a track (low-probability-of-detection birds
leave gaps, hence the 2.5 s lookahead = up to 2 scans either side).

Cost: a plot is only decided once `lookahead_ms` of later data has arrived, so radar reports on
telemetry.gated lag by ~2.5 s (1.5 s kept 91% of true plots, 2.5 s keeps ~99%, same rejection). Fusion that needs the lowest latency can consume telemetry.clean directly
and treat radar as tentative; the gated stream is what ML/analytics/training data should use.

Weak spot (be honest in demos): a false alarm that happens to fall near a real track in an adjacent scan
passes; a target appearing for exactly one scan is rejected. Non-radar measurements pass through.
"""
from __future__ import annotations
import collections
import math
from collections import Counter, deque
from typing import Deque, List, Optional, Tuple

from pydantic import ValidationError

from .. import config, geo
from ..bus import Bus
from ..schema import MeasKind, Measurement


class RadarGate:
    """Pure core. Input must be event-time ordered (the output of StreamCleaner)."""

    def __init__(self, lookahead_ms: int = 2500, max_speed_mps: float = 35.0, n_sigma: float = 3.0):
        self.lookahead, self.vmax, self.nsig = lookahead_ms, max_speed_mps, n_sigma
        self.stats: Counter = Counter()
        self._window: Deque[Measurement] = deque()   # recent radar plots (decided + pending)
        self._pending: Deque[Measurement] = deque()  # radar plots awaiting a decision
        self._T = 0

    # -- public ---------------------------------------------------------------------------------
    def push(self, m: Measurement) -> Tuple[List[Measurement], List[Measurement]]:
        if m.kind != MeasKind.RANGE_AZ_EL:
            self.stats["passthrough"] += 1
            return [m], []
        self._T = max(self._T, m.t_event_ms)
        self._window.append(m)
        self._pending.append(m)
        out = self._decide(self._T - self.lookahead)
        while self._window and self._window[0].t_event_ms < self._T - 2 * self.lookahead:
            self._window.popleft()
        return out

    def flush(self):
        return self._decide(None)

    # -- internals ------------------------------------------------------------------------------
    def _decide(self, upto: Optional[int]):
        acc, rej = [], []
        while self._pending and (upto is None or self._pending[0].t_event_ms <= upto):
            p = self._pending.popleft()
            (acc if self._supported(p) else rej).append(p)
        self.stats["accepted"] += len(acc)
        self.stats["rejected"] += len(rej)
        return acc, rej

    def _supported(self, p: Measurement) -> bool:
        for q in self._window:
            dt = abs(q.t_event_ms - p.t_event_ms)
            if q.sensor_id != p.sensor_id or dt == 0 or dt > self.lookahead:
                continue
            if self._compatible(p, q, dt / 1000.0):
                return True
        return False

    def _compatible(self, p: Measurement, q: Measurement, dt_s: float) -> bool:
        """Per-component gate in the radar's own (range, azimuth, elevation) space."""
        move = self.vmax * dt_s                       # max distance a target can travel between the two plots
        r = 0.5 * (p.range_m + q.range_m)
        k = self.nsig * math.sqrt(2.0)                # sigma of a difference of two noisy measurements
        if abs(p.range_m - q.range_m) > move + k * p.sigma_range_m:
            return False
        daz = abs(geo.wrap_deg(p.azimuth_deg - q.azimuth_deg))
        if r * math.radians(daz) > move + k * r * math.radians(p.sigma_az_deg):
            return False
        del_ = abs(p.elevation_deg - q.elevation_deg)
        return r * math.radians(del_) <= move + k * r * math.radians(p.sigma_el_deg)


class Gater:
    """Bus runner: telemetry.clean -> telemetry.gated | telemetry.rejected."""

    def __init__(self, bus: Bus, lookahead_ms: int = 2500):
        self.bus, self.core, self.invalid = bus, RadarGate(lookahead_ms), 0

    def _emit(self, topic, ms):
        for m in ms:
            self.bus.publish(topic, m.sensor_id, m.model_dump_json(exclude_none=True).encode())

    def run(self, group: str = "gater", idle_stop_s: Optional[float] = None):
        kw = {"idle_stop_s": idle_stop_s} if idle_stop_s is not None else {}
        for _t, _k, value in self.bus.subscribe([config.TOPIC_CLEAN], group, **kw):
            try:
                m = Measurement.model_validate_json(value)
            except ValidationError:
                self.invalid += 1
                continue
            acc, rej = self.core.push(m)
            self._emit(config.TOPIC_GATED, acc)
            self._emit(config.TOPIC_REJECTED, rej)
        acc, rej = self.core.flush()
        self._emit(config.TOPIC_GATED, acc)
        self._emit(config.TOPIC_REJECTED, rej)
        self.bus.flush()
        return {**self.core.stats, "invalid": self.invalid}
