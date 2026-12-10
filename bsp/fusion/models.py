"""Measurement models for the EKF: native sensor measurement -> (z, h(x), H, R) in the common ENU frame.

State x = [E, N, U, vE, vN, vU] (metres, m/s) relative to BSP_ORIGIN. Each model returns the measurement vector
z, its covariance R, and a function x -> (h(x), H(x)). Angle residuals must be wrapped (see `residual`).

  RANGE_AZ_EL  radar: [range, az, el] (+ radial speed when reported; + = receding)
  DETECTION_2D camera: [az, el]
  BEARING_ONLY RF direction finder: [az]
  ALERT        third-party C-UAS: [az] (+ [range] when the alert carries a distance)
  SELF_REPORT  friendly blue-force: [E, N, U, vE, vN, vU] (linear)
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from .. import config, geo
from ..schema import MeasKind, Measurement

SIGMA_VR = 1.0           # m/s - radial speed noise (sim noise is 0.5; inflated slightly for robustness)
SIGMA_SELF_POS = 3.0     # m   - blue-force position report
SIGMA_SELF_VEL = 0.5     # m/s
CHI2_999 = {1: 10.83, 2: 13.82, 3: 16.27, 4: 18.47, 6: 22.46}   # 99.9% gate per measurement dimension


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def sensor_enu(m: Measurement) -> np.ndarray:
    s = config.settings
    return np.array(geo.lla_to_enu(m.sensor_lat, m.sensor_lon, m.sensor_alt_m, s.origin_lat, s.origin_lon, 0.0))


@dataclass
class MeasModel:
    kind: MeasKind
    dof: int
    z: np.ndarray
    R: np.ndarray
    angle_rows: Tuple[int, ...]                       # rows of z that are angles (azimuth) and need wrapping
    fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]

    def residual(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h, H = self.fn(x)
        y = self.z - h
        for i in self.angle_rows:
            y[i] = wrap_pi(y[i])
        return y, H


def _polar(x: np.ndarray, s: np.ndarray):
    d = x[:3] - s
    dx, dy, dz = d
    hz2 = dx * dx + dy * dy
    hz = math.sqrt(hz2)
    r2 = hz2 + dz * dz
    r = math.sqrt(r2)
    return d, dx, dy, dz, hz2, hz, r2, r


def _rows(names: List[str], s: np.ndarray, with_v: bool):
    def fn(x: np.ndarray):
        d, dx, dy, dz, hz2, hz, r2, r = _polar(x, s)
        h, H = [], []
        for n in names:
            row = np.zeros(6)
            if n == "r":
                h.append(r)
                row[:3] = d / r
            elif n == "az":
                h.append(math.atan2(dx, dy))
                row[0], row[1] = dy / hz2, -dx / hz2
            elif n == "el":
                h.append(math.atan2(dz, hz))
                row[0], row[1], row[2] = -dx * dz / (r2 * hz), -dy * dz / (r2 * hz), hz / r2
            elif n == "vr":
                v = x[3:6]
                vr = float(d @ v) / r
                h.append(vr)
                row[:3] = (v - vr * d / r) / r
                row[3:6] = d / r
            H.append(row)
        return np.array(h), np.array(H)
    return fn


def build_model(m: Measurement) -> Optional[MeasModel]:
    k = m.kind
    s = sensor_enu(m)
    rad = math.radians
    if k == MeasKind.RANGE_AZ_EL:
        names, z, sig = ["r", "az", "el"], [m.range_m, rad(m.azimuth_deg), rad(m.elevation_deg)], \
            [m.sigma_range_m, rad(m.sigma_az_deg), rad(m.sigma_el_deg)]
        if m.radial_speed_mps is not None:
            names.append("vr"), z.append(m.radial_speed_mps), sig.append(SIGMA_VR)
        return MeasModel(k, len(z), np.array(z), np.diag(np.square(sig)), (1,), _rows(names, s, True))
    if k == MeasKind.DETECTION_2D:
        return MeasModel(k, 2, np.array([rad(m.azimuth_deg), rad(m.elevation_deg)]),
                         np.diag([rad(m.sigma_az_deg) ** 2, rad(m.sigma_el_deg) ** 2]), (0,), _rows(["az", "el"], s, False))
    if k in (MeasKind.BEARING_ONLY, MeasKind.ALERT):
        names, z, sig = ["az"], [rad(m.azimuth_deg)], [rad(m.sigma_az_deg)]
        if k == MeasKind.ALERT and m.range_m is not None:
            names.append("r"), z.append(m.range_m), sig.append(m.sigma_range_m or 60.0)
        return MeasModel(k, len(z), np.array(z), np.diag(np.square(sig)), (0,), _rows(names, s, False))
    if k == MeasKind.SELF_REPORT:
        o = config.settings
        x, y, zz = geo.lla_to_enu(m.lat, m.lon, m.alt_m, o.origin_lat, o.origin_lon, 0.0)
        z = np.array([x, y, zz, m.vel_e_mps, m.vel_n_mps, m.vel_u_mps])
        R = np.diag([SIGMA_SELF_POS ** 2] * 3 + [SIGMA_SELF_VEL ** 2] * 3)
        return MeasModel(k, 6, z, R, (), lambda xx: (xx.copy(), np.eye(6)))
    return None


def init_state(m: Measurement, model: MeasModel, v_sigma: float = 15.0) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Initial (x, P) from ONE measurement, or None when it cannot fix a 3-D position (bearing-only).
    Radar: full position from polar + radial velocity from Doppler. C-UAS alert with range: position from
    bearing+range with an assumed altitude prior. Self-report: exact state."""
    s = sensor_enu(m)
    if m.kind == MeasKind.SELF_REPORT:
        return model.z.copy(), model.R.copy()
    if m.kind == MeasKind.RANGE_AZ_EL:
        r, az, el = m.range_m, math.radians(m.azimuth_deg), math.radians(m.elevation_deg)
        sr, saz, sel = m.sigma_range_m, math.radians(m.sigma_az_deg), math.radians(m.sigma_el_deg)
        ce, se, ca, sa = math.cos(el), math.sin(el), math.cos(az), math.sin(az)
        pos = s + np.array([r * ce * sa, r * ce * ca, r * se])
        J = np.array([[ce * sa, r * ce * ca, -r * se * sa],
                      [ce * ca, -r * ce * sa, -r * se * ca],
                      [se, 0.0, r * ce]])
        Ppos = J @ np.diag([sr ** 2, saz ** 2, sel ** 2]) @ J.T
        u = (pos - s) / np.linalg.norm(pos - s)
        v = (m.radial_speed_mps or 0.0) * u
        Pv = v_sigma ** 2 * (np.eye(3) - np.outer(u, u)) + SIGMA_VR ** 2 * np.outer(u, u)
    elif m.kind == MeasKind.ALERT and m.range_m is not None:
        az, r = math.radians(m.azimuth_deg), m.range_m
        z0, sz = 40.0, 40.0                                   # altitude prior (unknown elevation)
        horiz = math.sqrt(max(r * r - (z0 - s[2]) ** 2, 0.0))
        pos = s + np.array([horiz * math.sin(az), horiz * math.cos(az), z0 - s[2]])
        sa, ca = math.sin(az), math.cos(az)
        along, cross = (m.sigma_range_m or 60.0), horiz * math.radians(m.sigma_az_deg)
        Rrot = np.array([[sa, ca, 0.0], [ca, -sa, 0.0], [0.0, 0.0, 1.0]])   # columns: along-range, cross-range, up
        Ppos = Rrot @ np.diag([along ** 2, cross ** 2, sz ** 2]) @ Rrot.T
        v, Pv = np.zeros(3), np.eye(3) * v_sigma ** 2
    else:
        return None
    x = np.concatenate([pos, v])
    P = np.zeros((6, 6))
    P[:3, :3], P[3:, 3:] = Ppos, Pv
    return x, P
