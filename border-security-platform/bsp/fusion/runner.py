"""Bus runner for the tracker: telemetry.clean (or telemetry.gated) -> fusion.tracks.

telemetry.gated is NOT event-time ordered (radar plots are released ~2.5 s late), so for that input a reorder
buffer (lateness_ms, default 3000) is applied first. telemetry.clean is already ordered and adds no latency."""
from __future__ import annotations
from typing import Optional

from pydantic import ValidationError

from .. import config
from ..bus import Bus
from ..clean.stream import StreamCleaner
from ..schema import Measurement
from .tracker import Tracker


class FusionRunner:
    def __init__(self, bus: Bus, input_topic: str = config.TOPIC_CLEAN, lateness_ms: Optional[int] = None,
                 tracker: Optional[Tracker] = None):
        self.bus, self.topic = bus, input_topic
        if lateness_ms is None:
            lateness_ms = 3000 if input_topic == config.TOPIC_GATED else 0
        self.reorder = StreamCleaner(allowed_lateness_ms=lateness_ms) if lateness_ms > 0 else None
        self.tracker = tracker or Tracker()
        self.invalid = 0

    def _feed(self, ms):
        for m in ms:
            for st in self.tracker.push(m):
                self.bus.publish(config.TOPIC_TRACKS, str(st.track_id), st.model_dump_json(exclude_none=True).encode())

    def run(self, group: str = "tracker", idle_stop_s: Optional[float] = None):
        kw = {"idle_stop_s": idle_stop_s} if idle_stop_s is not None else {}
        for _t, _k, value in self.bus.subscribe([self.topic], group, **kw):
            try:
                m = Measurement.model_validate_json(value)
            except ValidationError:
                self.invalid += 1
                continue
            if self.reorder:
                out, _late = self.reorder.push(m)
                self._feed(out)
            else:
                self._feed([m])
        if self.reorder:
            self._feed(self.reorder.flush())
        for st in self.tracker.flush():
            self.bus.publish(config.TOPIC_TRACKS, str(st.track_id), st.model_dump_json(exclude_none=True).encode())
        self.bus.flush()
        res = dict(self.tracker.stats)
        res["invalid"] = self.invalid
        if self.reorder:
            res["reorder_late"] = self.reorder.stats["late"]
        return res
