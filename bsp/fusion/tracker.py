"""Step 3a - multi-sensor track fusion: EKF + global-nearest-neighbour association + track management.

Input : event-time-ordered Measurements (telemetry.clean, or telemetry.gated behind a reorder buffer).
Output: TrackState records, 1 Hz per CONFIRMED track (telemetry never contains ground truth).

Pipeline per time stamp, per sensor batch (one radar scan / camera frame / RF fix):
  predict all tracks to t -> gate by Mahalanobis distance -> optimal (Hungarian) assignment ->
  EKF update -> unassigned measurements may START tracks -> lifecycle (confirm / merge / delete).

Who can start a track: radar plots, C-UAS alerts that carry a range, blue-force self-reports (exact state).
Bearing-only measurements (RF, camera) cannot fix a 3-D position alone: they only UPDATE existing tracks. So a
target seen only by RF/camera needs a radar plot or a ranged C-UAS alert to be acquired, and is then held by
the bearing sensors. (Bearing-only triangulation initiation is a possible later extension.)

Honest limits: constant-velocity model (hard manoeuvres lag), GNN not JPDA (dense crossings can swap IDs),
tentative tracks from radar clutter exist briefly but are never emitted.
"""
from __future__ import annotations
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .. import config, geo
from ..schema import MeasKind, Measurement, TrackState
from .assign import BIG, assign
from .ekf import Q_H, Q_V, innovation, predict, update
from .models import CHI2_999, MeasModel, build_model, init_state

VERTICAL_SENSORS = {"radar", "eo", "mavlink"}    # sensor types that observe elevation/altitude directly

CHI2_6_MERGE = 20.0     # two tracks closer than this (6-D Mahalanobis, covariances summed) are the same target


@dataclass
class Track:
    id: int
    x: np.ndarray
    P: np.ndarray
    t: int
    created: int
    last_update: int
    status: str = "tentative"
    n_hits: int = 0
    n_range_hits: int = 0          # updates from sensors that fix range/position (radar, ranged alert, self-report)
    last_vertical: int = 0         # last update from a vertical-capable sensor
    last_prior: int = 0
    sensors: set = field(default_factory=set)
    platform_id: Optional[str] = None

    def pos_sigma(self) -> float:
        return math.sqrt(max(float(np.trace(self.P[:3, :3])), 0.0) / 3.0)


class Tracker:
    def __init__(self, confirm_hits: int = 4, confirm_span_ms: int = 2000, tentative_ttl_ms: int = 3000,
                 confirmed_ttl_ms: int = 10_000, max_pos_sigma_m: float = 1500.0, emit_every_ms: int = 1000,
                 alt_prior: Optional[tuple] = (40.0, 60.0), vertical_stale_ms: int = 3000,
                 q_h: float = Q_H, q_v: float = Q_V):
        # alt_prior = (mean_m, sigma_m): ASSUMPTION that targets fly low. Applied once per second, only to tracks
        # with no vertical-capable update for vertical_stale_ms (altitude is unobservable from bearing + range
        # alone and would otherwise random-walk). Set to None to disable.
        self.alt_prior, self.vertical_stale = alt_prior, vertical_stale_ms
        self.q_h, self.q_v = q_h, q_v
        self.confirm_hits, self.confirm_span = confirm_hits, confirm_span_ms
        self.tent_ttl, self.conf_ttl, self.max_sigma = tentative_ttl_ms, confirmed_ttl_ms, max_pos_sigma_m
        self.emit_every = emit_every_ms
        self.tracks: Dict[int, Track] = {}
        self._next_id = 1
        self._bucket_t: Optional[int] = None
        self._bucket: List[Measurement] = []
        self._next_tick: Optional[int] = None
        self.stats: Counter = Counter()

    # -- public ------------------------------------------------------------------------------------------------
    def push(self, m: Measurement) -> List[TrackState]:
        self.stats["measurements"] += 1
        out: List[TrackState] = []
        if self._bucket_t is not None and m.t_event_ms > self._bucket_t:
            out += self._flush_bucket()
        if self._bucket_t is None:
            self._bucket_t = m.t_event_ms
        elif m.t_event_ms < self._bucket_t:
            self.stats["out_of_order"] += 1      # tolerated: processed with the current bucket
        self._bucket.append(m)
        return out

    def flush(self) -> List[TrackState]:
        return self._flush_bucket() if self._bucket else []

    # -- bucket processing -------------------------------------------------------------------------------------
    def _flush_bucket(self) -> List[TrackState]:
        t, ms = self._bucket_t, self._bucket
        self._bucket, self._bucket_t = [], None
        out = self._emit_ticks_upto(t)
        by_sensor: Dict[str, List[Measurement]] = defaultdict(list)
        for m in ms:
            by_sensor[m.sensor_id].append(m)
        for batch in by_sensor.values():
            self._process_batch(t, batch)
        self._apply_alt_prior(t)
        self._lifecycle(t)
        return out

    def _process_batch(self, t: int, batch: List[Measurement]):
        models = [(m, build_model(m)) for m in batch]
        models = [(m, md) for m, md in models if md is not None]
        for tr in self.tracks.values():
            if t > tr.t:
                tr.x, tr.P = predict(tr.x, tr.P, (t - tr.t) / 1000.0, self.q_h, self.q_v)
                tr.t = t
        tracks = list(self.tracks.values())
        used_t, used_m = set(), set()
        pairs: List[tuple] = []

        # blue-force self-reports bind to the track that already carries their platform_id
        for j, (m, md) in enumerate(models):
            if m.kind == MeasKind.SELF_REPORT and m.platform_id:
                for i, tr in enumerate(tracks):
                    if tr.platform_id == m.platform_id and i not in used_t:
                        pairs.append((i, j))
                        used_t.add(i), used_m.add(j)
                        break

        if tracks and models:
            cost = np.full((len(tracks), len(models)), BIG)
            for i, tr in enumerate(tracks):
                if i in used_t:
                    continue
                for j, (m, md) in enumerate(models):
                    if j in used_m:
                        continue
                    _, _, _, d2, nll = innovation(tr.x, tr.P, md)
                    if d2 <= CHI2_999[md.dof]:
                        cost[i, j] = nll
            pairs += [(i, j) for i, j in assign(cost)]

        for i, j in pairs:
            tr, (m, md) = tracks[i], models[j]
            tr.x, tr.P, _ = update(tr.x, tr.P, md)
            tr.last_update = t
            tr.n_hits += 1
            if self._is_ranging(m):
                tr.n_range_hits += 1
            if m.sensor_type.value in VERTICAL_SENSORS:
                tr.last_vertical = t
            tr.sensors.add(m.sensor_type.value)
            if m.kind == MeasKind.SELF_REPORT and m.platform_id:
                tr.platform_id = m.platform_id
            used_m.add(j)
            self.stats[f"update.{m.sensor_type.value}"] += 1

        for j, (m, md) in enumerate(models):          # leftovers: try to start tracks
            if j in used_m:
                continue
            st = init_state(m, md)
            if st is None:
                self.stats["unassociated_bearing_only"] += 1
                continue
            x, P = st
            if m.kind != MeasKind.SELF_REPORT and self._near_existing(x, P):
                self.stats["init_suppressed_near_track"] += 1
                continue
            tr = Track(self._next_id, x, P, t, t, t, n_hits=1, n_range_hits=1,
                       last_vertical=t if m.sensor_type.value in VERTICAL_SENSORS else 0, last_prior=t,
                       sensors={m.sensor_type.value},
                       platform_id=m.platform_id if m.kind == MeasKind.SELF_REPORT else None)
            self.tracks[tr.id] = tr
            self._next_id += 1
            self.stats["tracks_started"] += 1

    @staticmethod
    def _is_ranging(m: Measurement) -> bool:
        return m.kind in (MeasKind.RANGE_AZ_EL, MeasKind.SELF_REPORT) or (m.kind == MeasKind.ALERT and m.range_m is not None)

    def _apply_alt_prior(self, t: int):
        if not self.alt_prior:
            return
        mean, sig = self.alt_prior
        H = np.zeros((1, 6))
        H[0, 2] = 1.0
        md = MeasModel(MeasKind.SELF_REPORT, 1, np.array([mean]), np.array([[sig * sig]]), (), lambda x: (x[2:3].copy(), H))
        for tr in self.tracks.values():
            if t - tr.last_vertical > self.vertical_stale and t - tr.last_prior >= 1000:
                tr.x, tr.P, _ = update(tr.x, tr.P, md)
                tr.last_prior = t
                self.stats["alt_prior_applied"] += 1

    def _near_existing(self, x: np.ndarray, P: np.ndarray) -> bool:
        for tr in self.tracks.values():
            d = x[:3] - tr.x[:3]
            S = P[:3, :3] + tr.P[:3, :3]
            if float(d @ np.linalg.inv(S) @ d) < CHI2_999[3] * 2:
                return True
        return False

    # -- lifecycle ----------------------------------------------------------------------------------------------
    def _lifecycle(self, t: int):
        for tr in list(self.tracks.values()):
            idle = t - tr.last_update
            if tr.status == "tentative":
                if idle > self.tent_ttl:
                    del self.tracks[tr.id]
                    self.stats["tentative_dropped"] += 1
                elif tr.n_range_hits >= self.confirm_hits and t - tr.created >= self.confirm_span:
                    if self._duplicate_of_confirmed(tr):
                        del self.tracks[tr.id]
                        self.stats["merged_at_confirm"] += 1
                    else:
                        tr.status = "confirmed"
                        self.stats["confirmed"] += 1
            elif idle > self.conf_ttl or tr.pos_sigma() > self.max_sigma:
                del self.tracks[tr.id]
                self.stats["confirmed_dropped"] += 1

    def _same_target(self, a: Track, b: Track) -> bool:
        d = a.x - b.x
        return float(d @ np.linalg.inv(a.P + b.P) @ d) < CHI2_6_MERGE

    def _duplicate_of_confirmed(self, tr: Track) -> bool:
        return any(o.status == "confirmed" and o.id != tr.id and self._same_target(tr, o) for o in self.tracks.values())

    def _merge_confirmed(self):
        conf = sorted((t for t in self.tracks.values() if t.status == "confirmed"), key=lambda t: t.id)
        for i, a in enumerate(conf):
            for b in conf[i + 1:]:
                if a.id in self.tracks and b.id in self.tracks and self._same_target(a, b):
                    if b.platform_id and not a.platform_id:
                        a.platform_id = b.platform_id
                    a.sensors |= b.sensors
                    del self.tracks[b.id]                 # keep the older track
                    self.stats["merged"] += 1

    # -- output --------------------------------------------------------------------------------------------------
    def _emit_ticks_upto(self, t: int) -> List[TrackState]:
        if self._next_tick is None:
            self._next_tick = (t // self.emit_every + 1) * self.emit_every
        out: List[TrackState] = []
        while self._next_tick <= t:
            self._merge_confirmed()
            out += [self._state(tr, self._next_tick) for tr in self.tracks.values() if tr.status == "confirmed"]
            self._next_tick += self.emit_every
        self.stats["emitted"] += len(out)
        return out

    def _state(self, tr: Track, t: int) -> TrackState:
        x, P = predict(tr.x, tr.P, max(0, t - tr.t) / 1000.0, self.q_h, self.q_v)   # predicted copy; track itself untouched
        s = config.settings
        lat, lon, alt = geo.enu_to_lla(x[0], x[1], x[2], s.origin_lat, s.origin_lon, 0.0)
        vE, vN, vU = x[3:6]
        sig = math.sqrt(max(float(np.trace(P[:3, :3])), 0.0) / 3.0)
        return TrackState(track_id=tr.id, t_ms=t, lat=lat, lon=lon, alt_m=alt, vel_e_mps=float(vE),
                          vel_n_mps=float(vN), vel_u_mps=float(vU), speed_mps=float(np.linalg.norm(x[3:6])),
                          heading_deg=float(math.degrees(math.atan2(vE, vN)) % 360.0), pos_sigma_m=sig,
                          age_s=(t - tr.created) / 1000.0, n_updates=tr.n_hits,
                          time_since_update_s=max(0, t - tr.last_update) / 1000.0,
                          sensors=",".join(sorted(tr.sensors)), platform_id=tr.platform_id)
