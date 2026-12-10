"""Step 2a - streaming cleaner: dedupe by msg_id + event-time reordering with a watermark.

telemetry.canonical (arrival order, duplicated, jittered)
    -> telemetry.clean  (unique, globally non-decreasing in t_event_ms)
    -> telemetry.late   (arrived after the watermark had passed them; kept, never silently dropped)

Watermark = (max t_event seen) - allowed_lateness. A buffered measurement is released once its
t_event <= watermark, i.e. once we are confident nothing older is still in flight. allowed_lateness
must exceed the worst network jitter (+ residual sensor clock skew, estimated in a later step); the
trade-off is latency added to the hot path versus the number of measurements declared late.
"""
from __future__ import annotations
import heapq
import itertools
import logging
from collections import Counter
from typing import Dict, List, Optional, Tuple

from pydantic import ValidationError

from .. import config
from ..bus import Bus
from ..schema import Measurement
from .clock import ClockSkewEstimator

log = logging.getLogger("bsp.clean")


class StreamCleaner:
    """Pure, bus-agnostic core (easy to unit test). push() returns (released_in_order, late)."""

    def __init__(self, allowed_lateness_ms: int = 500, dedupe_horizon_ms: int = 60_000,
                 max_future_ms: int = 1_000):
        self.lateness, self.horizon, self.max_future = allowed_lateness_ms, dedupe_horizon_ms, max_future_ms
        self.stats: Counter = Counter()
        self._heap: List[Tuple[int, int, Measurement]] = []
        self._seq = itertools.count()          # tie-break so Measurements are never compared
        self._seen: Dict[str, int] = {}        # msg_id -> t_event_ms (bounded by horizon)
        self._max_t: Optional[int] = None
        self.watermark: Optional[int] = None

    def push(self, m: Measurement) -> Tuple[List[Measurement], List[Measurement]]:
        self.stats["in"] += 1
        if m.msg_id in self._seen:
            self.stats["duplicate"] += 1
            return [], []
        self._seen[m.msg_id] = m.t_event_ms
        if self.watermark is not None and m.t_event_ms < self.watermark:
            self.stats["late"] += 1            # watermark already passed it: cannot be placed in order
            return [], [m]
        heapq.heappush(self._heap, (m.t_event_ms, next(self._seq), m))
        if m.t_event_ms > m.t_ingest_ms + self.max_future:
            # stamped later than it was received => sensor clock runs fast. Don't let it drag the watermark
            # (and make every healthy sensor look late); it is released once real time catches up.
            self.stats["future_stamped"] += 1
        else:
            self._max_t = m.t_event_ms if self._max_t is None else max(self._max_t, m.t_event_ms)
        if self._max_t is None:
            return [], []
        wm = self._max_t - self.lateness
        self.watermark = wm if self.watermark is None else max(self.watermark, wm)
        out = self._release(self.watermark)
        if self.stats["in"] % 5000 == 0:
            self._evict()
        return out, []

    def flush(self) -> List[Measurement]:
        """End of stream: release everything still buffered, in order."""
        return self._release(None)

    def _release(self, upto: Optional[int]) -> List[Measurement]:
        out = []
        while self._heap and (upto is None or self._heap[0][0] <= upto):
            out.append(heapq.heappop(self._heap)[2])
        self.stats["out"] += len(out)
        return out

    def _evict(self):
        if self.watermark is None:
            return
        cut = self.watermark - self.horizon
        self._seen = {k: t for k, t in self._seen.items() if t >= cut}


class Cleaner:
    """Bus runner: telemetry.canonical -> telemetry.clean / telemetry.late."""

    def __init__(self, bus: Bus, allowed_lateness_ms: int = 500, estimate_skew: bool = True):
        self.bus = bus
        self.core = StreamCleaner(allowed_lateness_ms)
        self.skew = ClockSkewEstimator() if estimate_skew else None
        self.invalid = 0

    def _emit(self, topic, ms):
        for m in ms:
            self.bus.publish(topic, m.sensor_id, m.model_dump_json(exclude_none=True).encode())

    def run(self, group: str = "cleaner", idle_stop_s: Optional[float] = None):
        kw = {"idle_stop_s": idle_stop_s} if idle_stop_s is not None else {}
        for _topic, _key, value in self.bus.subscribe([config.TOPIC_CANONICAL], group, **kw):
            try:
                m = Measurement.model_validate_json(value)
            except ValidationError:
                self.invalid += 1
                continue
            if self.skew:
                m = self.skew.apply(m)          # fix sensor clock skew BEFORE reordering
            out, late = self.core.push(m)
            self._emit(config.TOPIC_CLEAN, out)
            self._emit(config.TOPIC_LATE, late)
        self._emit(config.TOPIC_CLEAN, self.core.flush())
        self.bus.flush()
        res = {**self.core.stats, "invalid": self.invalid}
        if self.skew:
            res["clock_offset_est_ms"] = {k: round(v, 1) for k, v in sorted(self.skew.estimates.items())}
        return res
