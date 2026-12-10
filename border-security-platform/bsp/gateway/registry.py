"""Sensor registry: static installation poses + nominal accuracy. In production this is loaded from a
site-survey file; here it mirrors the simulator's default suite (a test enforces they stay in sync)."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict

from .. import config, geo


@dataclass(frozen=True)
class SensorInfo:
    sensor_id: str
    lat: float
    lon: float
    alt_m: float


def _mk(sid, x, y, z) -> SensorInfo:
    s = config.settings
    lat, lon, alt = geo.enu_to_lla(x, y, z, s.origin_lat, s.origin_lon, 0.0)
    return SensorInfo(sid, lat, lon, alt)


def load_registry() -> Dict[str, SensorInfo]:
    items = [_mk("RDR-01", 0.0, 3000.0, 20.0), _mk("RF-01", -2500.0, 2000.0, 5.0),
             _mk("EO-01", -300.0, 2800.0, 15.0), _mk("CUAS-01", 1500.0, 2500.0, 10.0),
             _mk("MAV-LINK-01", 0.0, 0.0, 0.0)]
    return {i.sensor_id: i for i in items}
