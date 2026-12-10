"""Small-area geodesy helpers (ENU <-> WGS84) accurate to well under 1 m within ~50 km.

ENU axes: x = East, y = North, z = Up, in metres, relative to an origin (lat0, lon0, alt0).
Bearings/azimuths are degrees clockwise from true north.
"""
from __future__ import annotations
import math

R_EARTH = 6_378_137.0  # WGS84 equatorial radius (m)


def enu_to_lla(x: float, y: float, z: float, lat0: float, lon0: float, alt0: float = 0.0):
    lat = lat0 + math.degrees(y / R_EARTH)
    lon = lon0 + math.degrees(x / (R_EARTH * math.cos(math.radians(lat0))))
    return lat, lon, alt0 + z


def lla_to_enu(lat: float, lon: float, alt: float, lat0: float, lon0: float, alt0: float = 0.0):
    y = math.radians(lat - lat0) * R_EARTH
    x = math.radians(lon - lon0) * R_EARTH * math.cos(math.radians(lat0))
    return x, y, alt - alt0


def az_el_range(dx: float, dy: float, dz: float):
    """Vector from sensor to target (ENU) -> (azimuth_deg [0,360), elevation_deg, range_m)."""
    horiz = math.hypot(dx, dy)
    rng = math.sqrt(horiz * horiz + dz * dz)
    az = math.degrees(math.atan2(dx, dy)) % 360.0
    el = math.degrees(math.atan2(dz, horiz))
    return az, el, rng


def polar_to_enu(az_deg: float, el_deg: float, rng: float):
    az, el = math.radians(az_deg), math.radians(el_deg)
    h = rng * math.cos(el)
    return h * math.sin(az), h * math.cos(az), rng * math.sin(el)


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0
