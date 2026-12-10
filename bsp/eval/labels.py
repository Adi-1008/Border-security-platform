"""Ground-truth labelling of measurements, for EVALUATION and ML labels only
(never used by the gateway, cleaner, gate, fusion or IFF).

Radar plots are compared with every truth actor in the radar's own (range, azimuth, elevation) space, in units
of the measurement's sigmas:
  target       : all three residuals < 5 sigma for SOME actor (normal noise essentially never exceeds that)
  range_outlier: no actor matches fully, but angles agree with one (< 3 sigma) and range is off by
                 5 sigma .. 1000 m (multipath / bad return; the 1 km cap stops clutter that merely shares a
                 bearing from being counted)
  false_alarm  : anything else (clutter)
All actors are checked before deciding, so a target is never mislabelled just because another actor sits in
the same angular cone at a different range.

Angular sensors (EO, RF, C-UAS alerts) are matched on azimuth (+ elevation when the sensor reports it) against
truth INTERPOLATED to the measurement time; the closest actor within k sigma wins. Bearing-only matches can be
ambiguous when actors share a bearing - the label is then "closest in angle", not proof of origin.
"""
from __future__ import annotations
import bisect
from collections import defaultdict
from typing import Dict, Iterable, List, NamedTuple, Optional, Tuple

from .. import geo

TOL_MS = 500          # nearest-truth tolerance for radar plots
MAX_GAP_MS = 2000     # do not interpolate across truth gaps longer than this


class RadarLabel(NamedTuple):
    label: str                 # target | range_outlier | false_alarm
    actor_id: Optional[str]
    actor_type: Optional[str]


class AngularLabel(NamedTuple):
    actor_id: Optional[str]
    actor_type: str            # hostile_drone | friendly_drone | bird | none
    az_err_deg: Optional[float]
    n_candidates: int = 0      # actors within k sigma; > 1 means the label is ambiguous (bearing-only sensors)


class TruthIndex:
    def __init__(self, truth: Iterable[dict]):
        self.rows: Dict[str, List[dict]] = defaultdict(list)
        for r in truth:
            self.rows[r["actor_id"]].append(r)
        for v in self.rows.values():
            v.sort(key=lambda r: r["t_ms"])
        self._t = {a: [r["t_ms"] for r in v] for a, v in self.rows.items()}

    def actors(self):
        return list(self.rows)

    def actor_type(self, actor: str) -> str:
        return self.rows[actor][0]["actor_type"]

    def at(self, actor: str, t_ms: int, tol_ms: int = TOL_MS) -> Optional[Tuple[float, float, float]]:
        """(lat, lon, alt) of `actor` at t_ms: linear interpolation between neighbouring truth rows,
        nearest row if only one side exists within tol_ms, None if the actor was not active then."""
        rows, ts = self.rows[actor], self._t[actor]
        i = bisect.bisect_left(ts, t_ms)
        lo, hi = (rows[i - 1] if i > 0 else None), (rows[i] if i < len(rows) else None)
        if lo and hi and hi["t_ms"] - lo["t_ms"] <= MAX_GAP_MS:
            if hi["t_ms"] == lo["t_ms"]:
                return hi["lat"], hi["lon"], hi["alt_m"]
            f = (t_ms - lo["t_ms"]) / (hi["t_ms"] - lo["t_ms"])
            return tuple(lo[k] + f * (hi[k] - lo[k]) for k in ("lat", "lon", "alt_m"))  # type: ignore[return-value]
        near = min([r for r in (lo, hi) if r], key=lambda r: abs(r["t_ms"] - t_ms), default=None)
        if near is not None and abs(near["t_ms"] - t_ms) <= tol_ms:
            return near["lat"], near["lon"], near["alt_m"]
        return None


def _polar_to(m, pos):
    x, y, z = geo.lla_to_enu(pos[0], pos[1], pos[2], m.sensor_lat, m.sensor_lon, m.sensor_alt_m)
    return geo.az_el_range(x, y, z)


def label_radar(m, idx: TruthIndex) -> RadarLabel:
    best = RadarLabel("false_alarm", None, None)
    for a in idx.actors():
        pos = idx.at(a, m.t_event_ms)
        if pos is None:
            continue
        az, el, rng = _polar_to(m, pos)
        ez = abs(geo.wrap_deg(m.azimuth_deg - az)) / m.sigma_az_deg
        ee = abs(m.elevation_deg - el) / m.sigma_el_deg
        dr = abs(m.range_m - rng)
        if ez < 5 and ee < 5 and dr / m.sigma_range_m < 5:
            return RadarLabel("target", a, idx.actor_type(a))
        if ez < 3 and ee < 3 and dr <= 1000.0:
            best = RadarLabel("range_outlier", a, idx.actor_type(a))   # keep looking: another actor may match fully
    return best


def label_radar_plots(meas: Iterable, truth: Iterable[dict], origin=None) -> List[str]:
    idx = TruthIndex(truth)
    return [label_radar(m, idx).label for m in meas]


def label_angular(m, idx: TruthIndex, k: float = 3.0, default_sigma_az: float = 3.0) -> AngularLabel:
    sig_az = m.sigma_az_deg or default_sigma_az
    sig_el = m.sigma_el_deg
    best: Optional[Tuple[float, str, float]] = None
    n = 0
    for a in idx.actors():
        pos = idx.at(a, m.t_event_ms)
        if pos is None:
            continue
        az, el, _ = _polar_to(m, pos)
        daz = abs(geo.wrap_deg(m.azimuth_deg - az))
        score = daz / sig_az
        if m.elevation_deg is not None and sig_el:
            dele = abs(m.elevation_deg - el)
            if dele / sig_el > k:
                continue
            score = max(score, dele / sig_el)
        if score <= k:
            n += 1
            if best is None or score < best[0]:
                best = (score, a, daz)
    if best is None:
        return AngularLabel(None, "none", None, 0)
    return AngularLabel(best[1], idx.actor_type(best[1]), best[2], n)
