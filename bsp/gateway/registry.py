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


# Acoustic picket line (static survey): 13 cheap nodes 400 m apart along y=+100 m, just inside the border.
# 400 m spacing vs an assumed ~250 m detection range gives overlapping coverage. Used by the demo_acoustic scenario.
ACOUSTIC_NODES = [(f"ACU-{i + 1:02d}", -2400.0 + 400.0 * i, 100.0, 3.0) for i in range(13)]


def _mk(sid, x, y, z) -> SensorInfo:
    s = config.settings
    lat, lon, alt = geo.enu_to_lla(x, y, z, s.origin_lat, s.origin_lon, 0.0)
    return SensorInfo(sid, lat, lon, alt)


def load_registry() -> Dict[str, SensorInfo]:
    items = [_mk("RDR-01", 0.0, 3000.0, 20.0), _mk("RF-01", -2500.0, 2000.0, 5.0),
             _mk("EO-01", -300.0, 2800.0, 15.0), _mk("CUAS-01", 1500.0, 2500.0, 10.0),
             _mk("MAV-LINK-01", 0.0, 0.0, 0.0)]
    items += [_mk(*n) for n in ACOUSTIC_NODES]
    return {i.sensor_id: i for i in items}
