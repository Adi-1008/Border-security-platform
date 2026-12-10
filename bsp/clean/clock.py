"""Step 2c - per-sensor clock-skew estimation and correction (streaming, no ground truth).

Observable: d = t_ingest - t_event = (network latency) - (sensor clock offset). Latency is >= its physical
floor and only ever ADDS jitter, so a sliding-window MINIMUM of d sits at that floor (the one-way-delay floor
estimator, same idea as the MAVLink boot-clock estimate in the gateway):

    offset_hat = nominal_latency - min_window(d)          (offset = sensor clock minus true time)
    corrected t_event = t_event - offset_hat

What this does NOT give you (say so in demos): absolute truth. It aligns every sensor to the INGEST clock and
assumes all sensors share the same network latency floor (`nominal_latency_ms`). For ordering/association
across sensors, inter-sensor consistency is what matters and this delivers it; a sensor whose real network
path is much slower than the others would look "slow-clocked". Other limits: the sliding window (60 s)
tracks slow drift but takes up to a window to follow a sudden backwards clock step; a sensor needs a few
messages before its estimate is tight (error <= jitter on the first, ~20 ms after ~10).

Corrections inside `deadband_ms` (default 250) are NOT applied: they are indistinguishable from jitter and
the cleaner's lateness buffer absorbs them. MAVLink is excluded: its adapter already derives event time from
the receive stamp, so skew is not observable (or meaningful) there.
"""
from __future__ import annotations
from collections import deque
from typing import Deque, Dict, Optional, Tuple

from ..schema import Measurement, SensorType


class ClockSkewEstimator:
    def __init__(self, nominal_latency_ms: float = 15.0, window_ms: int = 60_000, deadband_ms: float = 250.0,
                 exclude=(SensorType.MAVLINK,)):
        self.nominal, self.window, self.deadband, self.exclude = nominal_latency_ms, window_ms, deadband_ms, exclude
        self._win: Dict[str, Deque[Tuple[int, int]]] = {}   # sensor -> monotonic deque of (t_ingest, d), d increasing
        self._n: Dict[str, int] = {}
        self.estimates: Dict[str, float] = {}               # latest raw estimate per sensor (ms)

    def apply(self, m: Measurement) -> Measurement:
        if m.sensor_type in self.exclude:
            return m
        d = m.t_ingest_ms - m.t_event_ms
        w = self._win.setdefault(m.sensor_id, deque())
        while w and w[-1][1] >= d:                          # keep only candidates that can still be the minimum
            w.pop()
        w.append((m.t_ingest_ms, d))
        while w[0][0] < m.t_ingest_ms - self.window:
            w.popleft()
        self._n[m.sensor_id] = self._n.get(m.sensor_id, 0) + 1
        est = self.nominal - w[0][1]
        self.estimates[m.sensor_id] = est
        if abs(est) <= self.deadband:
            return m
        return m.model_copy(update={"t_event_ms": m.t_event_ms - round(est), "clock_offset_ms": est})
