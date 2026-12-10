"""Ingestion & normalisation gateway: raw.* -> telemetry.canonical (hot path) | telemetry.deadletter.

The cold-path archiver subscribes to the SAME canonical topic with its own consumer group, so the hot
path (fusion) and cold path (lake) are fully decoupled: a slow disk never delays a track update.
"""
from __future__ import annotations
import json
import logging
from collections import Counter
from typing import Optional

from pydantic import ValidationError

from .. import config
from ..bus import Bus
from .adapters import AdapterError, build_adapters
from .registry import load_registry

log = logging.getLogger("bsp.gateway")


class Gateway:
    def __init__(self, bus: Bus):
        self.bus = bus
        self.adapters = build_adapters(load_registry())
        self.stats: Counter = Counter()

    def handle(self, topic: str, key: Optional[str], value: bytes) -> int:
        """Process one raw message. Returns number of canonical measurements published."""
        self.stats[f"in.{topic}"] += 1
        try:
            env = json.loads(value)
            payload = env["payload"]
            if not isinstance(payload, dict):
                raise AdapterError("payload is not an object")
            # The transport layer stamps every envelope. A missing stamp means a corrupted message; never
            # substitute wall-clock time (it would poison per-platform clock-offset estimators downstream).
            if not env.get("rx_ts_ms"):
                raise AdapterError("missing rx_ts_ms")
            rx = int(env["rx_ts_ms"])
            ms = self.adapters[topic].adapt(payload, rx)
        except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError, AdapterError,
                ValidationError, ValueError) as e:
            self._deadletter(topic, value, f"{type(e).__name__}: {str(e)[:200]}")
            return 0
        for m in ms:
            self.bus.publish(config.TOPIC_CANONICAL, m.sensor_id, m.model_dump_json(exclude_none=True).encode())
        self.stats["out.canonical"] += len(ms)
        return len(ms)

    def _deadletter(self, topic, value: bytes, reason: str):
        self.stats["deadletter"] += 1
        rec = {"src_topic": topic, "reason": reason, "raw": value[:2000].decode("utf-8", "replace")}
        self.bus.publish(config.TOPIC_DEADLETTER, topic, json.dumps(rec).encode())

    def run(self, group: str = "gateway", idle_stop_s: Optional[float] = None):
        kw = {"idle_stop_s": idle_stop_s} if idle_stop_s is not None else {}
        for topic, key, value in self.bus.subscribe(config.RAW_TOPICS, group, **kw):
            self.handle(topic, key, value)
        self.bus.flush()
        return self.stats
