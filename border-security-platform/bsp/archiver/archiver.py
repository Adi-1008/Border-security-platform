"""Cold path: archive everything to the data lake, partitioned by dt/hour (event time).

Layout (Hive-style, so Spark/DuckDB/pandas can prune partitions):
  canonical/dt=YYYY-MM-DD/hour=HH/part-<ts>-<id>.parquet   <- as normalised by the gateway (dups, disorder)
  clean/dt=.../hour=.../part-*.parquet                     <- Step 2: deduped + event-time ordered
  late/dt=.../hour=.../part-*.jsonl.gz                     <- Step 2: arrived after the watermark
  gated/dt=.../hour=.../part-*.parquet                     <- Step 2: + radar false alarms/outliers removed
  rejected/dt=.../hour=.../part-*.jsonl.gz                 <- Step 2: radar plots that failed the gate
  tracks/dt=.../hour=.../part-*.parquet                    <- Step 3a: fused tracks (TrackState)
  truth/dt=.../hour=.../part-*.parquet                     <- sim ground truth (labels)
  raw/<topic>/dt=.../hour=.../part-*.jsonl.gz              <- untouched packets for forensics/replay
  deadletter/dt=.../hour=.../part-*.jsonl.gz
"""
from __future__ import annotations
import gzip
import io
import json
import logging
import time
import typing
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, Optional

import pyarrow as pa
import pyarrow.parquet as pq

from .. import config
from ..bus import Bus
from ..schema import Measurement, TrackState, TruthState
from .sinks import Sink

log = logging.getLogger("bsp.archiver")


def _arrow_type(ann) -> pa.DataType:
    if typing.get_origin(ann) is typing.Union:
        ann = next(a for a in typing.get_args(ann) if a is not type(None))
    if isinstance(ann, type) and issubclass(ann, Enum):
        return pa.string()
    return {str: pa.string(), int: pa.int64(), float: pa.float64(), bool: pa.bool_()}[ann]


def arrow_schema(model) -> pa.Schema:
    return pa.schema([(n, _arrow_type(f.annotation)) for n, f in model.model_fields.items()])


MEAS_SCHEMA = arrow_schema(Measurement)
TRUTH_SCHEMA = arrow_schema(TruthState)
TRACK_SCHEMA = arrow_schema(TrackState)


def _part(ts_ms: int):
    d = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
    return f"dt={d:%Y-%m-%d}/hour={d:%H}"


class Archiver:
    def __init__(self, bus: Bus, sink: Sink, batch_rows: int = 2000):
        self.bus, self.sink, self.batch_rows = bus, sink, batch_rows
        self._buf: Dict[tuple, list] = defaultdict(list)
        self.stats = defaultdict(int)
        self._n = 0   # monotonic part counter: file-name order == flush order, even within one millisecond

    # -- routing ------------------------------------------------------------------------------
    def handle(self, topic: str, key, value: bytes):
        now = int(time.time() * 1000)
        if topic == config.TOPIC_CANONICAL:
            row = json.loads(value)
            self._add(("canonical", _part(row["t_event_ms"])), row)
        elif topic == config.TOPIC_CLEAN:
            row = json.loads(value)
            self._add(("clean", _part(row["t_event_ms"])), row)
        elif topic == config.TOPIC_TRACKS:
            row = json.loads(value)
            self._add(("tracks", _part(row["t_ms"])), row)
        elif topic == config.TOPIC_GATED:
            row = json.loads(value)
            self._add(("gated", _part(row["t_event_ms"])), row)
        elif topic == config.TOPIC_REJECTED:
            row = json.loads(value)
            self._add(("rejected", _part(row["t_event_ms"])), row)
        elif topic == config.TOPIC_LATE:
            row = json.loads(value)
            self._add(("late", _part(row["t_event_ms"])), row)
        elif topic == config.TOPIC_TRUTH:
            row = json.loads(value)
            self._add(("truth", _part(row["t_ms"])), row)
        elif topic == config.TOPIC_DEADLETTER:
            self._add(("deadletter", _part(now)), json.loads(value))
        else:  # raw.*  (keep bytes verbatim, even if malformed)
            try:
                ts = json.loads(value).get("rx_ts_ms") or now
            except Exception:  # noqa: BLE001
                ts = now
            self._add((f"raw/{topic}", _part(int(ts))), {"k": key, "v": value.decode("utf-8", "replace")})

    def _add(self, bucket, row):
        self._buf[bucket].append(row)
        self.stats[bucket[0]] += 1
        if len(self._buf[bucket]) >= self.batch_rows:
            self._flush_bucket(bucket)

    # -- flushing -----------------------------------------------------------------------------
    def _flush_bucket(self, bucket):
        rows = self._buf.pop(bucket, [])
        if not rows:
            return
        kind, part = bucket
        self._n += 1
        name = f"part-{int(time.time() * 1000)}-{self._n:06d}-{uuid.uuid4().hex[:6]}"
        if kind in ("canonical", "clean", "gated", "truth", "tracks"):
            schema = TRUTH_SCHEMA if kind == "truth" else TRACK_SCHEMA if kind == "tracks" else MEAS_SCHEMA
            cols = {f.name: [r.get(f.name) for r in rows] for f in schema}
            buf = io.BytesIO()
            pq.write_table(pa.table(cols, schema=schema), buf, compression="zstd")
            self.sink.put(f"{kind}/{part}/{name}.parquet", buf.getvalue())
        else:
            payload = "\n".join(json.dumps(r) for r in rows).encode()
            self.sink.put(f"{kind}/{part}/{name}.jsonl.gz", gzip.compress(payload))

    def flush(self):
        for b in list(self._buf):
            self._flush_bucket(b)

    def run(self, group: str = "archiver", idle_stop_s: Optional[float] = None):
        topics = config.RAW_TOPICS + [config.TOPIC_CANONICAL, config.TOPIC_CLEAN, config.TOPIC_LATE,
                                  config.TOPIC_GATED, config.TOPIC_REJECTED, config.TOPIC_TRACKS,
                                  config.TOPIC_DEADLETTER, config.TOPIC_TRUTH]
        kw = {"idle_stop_s": idle_stop_s} if idle_stop_s is not None else {}
        last_flush = time.monotonic()
        try:
            for topic, key, value in self.bus.subscribe(topics, group, **kw):
                self.handle(topic, key, value)
                if time.monotonic() - last_flush > 10:   # time-based flush bounds data-at-risk
                    self.flush()
                    last_flush = time.monotonic()
        finally:
            self.flush()
        return dict(self.stats)
