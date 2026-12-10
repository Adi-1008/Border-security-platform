"""Read access to the data lake (any Sink: local folder or S3/SeaweedFS), exposed through DuckDB.

Files are fetched through the Sink and registered as Arrow tables, so this works identically on a local
folder and on object storage without DuckDB's httpfs extension (no internet/extension download needed).

Tables (Parquet):  canonical, clean, gated, truth, tracks, features/<name>
Tables (JSONL.gz): late, rejected, deadletter, raw/<topic>
`connect()` returns a DuckDB connection with each available table registered as a view of the same name
(features/radar -> features_radar), so analysts can just write SQL.
"""
from __future__ import annotations
import gzip
import io
import json
from typing import Dict, List

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .archiver.archiver import MEAS_SCHEMA, TRACK_SCHEMA, TRUTH_SCHEMA
from .archiver.sinks import Sink

_SCHEMAS = {"canonical": MEAS_SCHEMA, "clean": MEAS_SCHEMA, "gated": MEAS_SCHEMA, "truth": TRUTH_SCHEMA,
            "tracks": TRACK_SCHEMA}


class Lake:
    def __init__(self, sink: Sink):
        self.sink = sink
        self._tables: Dict[str, pa.Table] = {}
        self._rows: Dict[str, List[dict]] = {}

    def table(self, name: str) -> pa.Table:
        """All Parquet parts under `name/`, concatenated in file (= emission) order."""
        if name not in self._tables:
            keys = [k for k in self.sink.list(name + "/") if k.endswith(".parquet")]
            parts = [pq.read_table(io.BytesIO(self.sink.get(k))) for k in sorted(keys)]
            if parts:
                self._tables[name] = pa.concat_tables(parts)
            else:
                self._tables[name] = _SCHEMAS[name].empty_table() if name in _SCHEMAS else pa.table({})
        return self._tables[name]

    def rows(self, name: str) -> List[dict]:
        """All JSONL.gz parts under `name/` as dicts (late, rejected, deadletter, raw/<topic>)."""
        if name not in self._rows:
            out: List[dict] = []
            for k in sorted(k for k in self.sink.list(name + "/") if k.endswith(".jsonl.gz")):
                for line in gzip.decompress(self.sink.get(k)).decode().splitlines():
                    if line.strip():
                        out.append(json.loads(line))
            self._rows[name] = out
        return self._rows[name]

    def pylist(self, name: str) -> List[dict]:
        return self.table(name).to_pylist()

    def connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect()
        for name in ("canonical", "clean", "gated", "truth", "tracks"):
            con.register(name, self.table(name))
        for name in ("late", "rejected", "deadletter"):
            rows = self.rows(name)
            if rows:
                con.register(name, pa.Table.from_pylist(rows))
        for key in {k.split("/")[1] for k in self.sink.list("features/")}:
            t = self.table(f"features/{key}")
            if t.num_columns:
                con.register(f"features_{key}", t)
        return con
