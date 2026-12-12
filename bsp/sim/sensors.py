"""Sensor models. Each emits RAW, vendor-flavoured dicts (deliberately inconsistent units/frames/time
formats) so the gateway adapters have real normalisation work to do.

`sample(t, actors, rng, ctx)` returns a list of (topic, key, raw_dict, t_event_s).
`t_event_s` is the sensor's own timestamp INCLUDING its clock offset (injectable skew).
"""
from __future__ import annotations
import math
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Tuple
import numpy as np

from .. import config, geo
from .actors import Actor

RawOut = Tuple[str, str, dict, float]


@dataclass
class SimContext:
    t0_ms: int
    origin_lat: float
    origin_lon: float
    wind: Tuple[float, float]

    def lla(self, x, y, z):
        return geo.enu_to_lla(x, y, z, self.origin_lat, self.origin_lon, 0.0)


def _iso(t_s: float) -> str:
    return datetime.fromtimestamp(t_s, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Sensor:
    rate_hz = 1.0

    def __init__(self, sensor_id: str, pos_enu, clock_offset_s: float = 0.0):
        self.sensor_id, self.pos, self.clock_offset_s = sensor_id, pos_enu, clock_offset_s
        self._next_t = 0.0

    def due(self, t: float) -> bool:
        if t + 1e-9 >= self._next_t:
            self._next_t += 1.0 / self.rate_hz
            return True
        return False

    def rel(self, a: Actor):
        return a.x - self.pos[0], a.y - self.pos[1], a.z - self.pos[2]

    def ts(self, ctx: SimContext, t: float) -> float:
        return ctx.t0_ms / 1000.0 + t + self.clock_offset_s


class Radar(Sensor):
    """Scanning radar, 1 Hz. Reports one message per scan containing a list of plots (polar)."""
    rate_hz = 1.0
    max_range_m = 8000.0

    def __init__(self, sensor_id, pos_enu, clock_offset_s=0.0, false_alarm_per_scan=0.3,
                 outlier_p=0.005):
        super().__init__(sensor_id, pos_enu, clock_offset_s)
        self.fa, self.outlier_p = false_alarm_per_scan, outlier_p

    def sample(self, t, actors, rng, ctx) -> List[RawOut]:
        plots = []
        for a in actors:
            if not a.active:
                continue
            az, el, r = geo.az_el_range(*self.rel(a))
            if r > self.max_range_m or el < 0.5:
                continue
            pd = 0.93 * a.rcs_factor ** 0.5 * (1 - (r / self.max_range_m) ** 2)
            if rng.random() > pd:
                continue
            rr = r + rng.normal(0, 15)
            if rng.random() < self.outlier_p:      # gross outlier (multipath / bad return)
                rr += rng.choice([-1, 1]) * rng.uniform(300, 900)
            az_m = (az + rng.normal(0, 0.5)) % 360
            el_m = el + rng.normal(0, 1.0)
            # radial speed from truth
            ux, uy, uz = [c / r for c in self.rel(a)]
            vr = a.vx * ux + a.vy * uy + a.vz * uz
            plots.append({"rng_km": round(rr / 1000.0, 5), "azm_deg": round(az_m, 3),
                          "elv_deg": round(el_m, 3), "doppler_mps": round(vr + rng.normal(0, 0.5), 2),
                          "snr_db": round(float(rng.normal(14 * a.rcs_factor ** 0.5, 2)), 1)})
        for _ in range(rng.poisson(self.fa)):      # clutter / false alarms
            plots.append({"rng_km": round(rng.uniform(0.5, 8.0), 5), "azm_deg": round(rng.uniform(0, 360), 3),
                          "elv_deg": round(rng.uniform(0.5, 10), 3),
                          "doppler_mps": round(rng.normal(0, 3), 2), "snr_db": round(float(rng.normal(8, 2)), 1)})
        if not plots:
            return []
        msg = {"vendor": "RDR-X", "radar_id": self.sensor_id, "scan_ts": round(self.ts(ctx, t), 3),
               "plots": plots}
        return [(config.TOPIC_RAW_RADAR, self.sensor_id, msg, self.ts(ctx, t))]


class RFDirectionFinder(Sensor):
    """Passive RF DF: bearing + frequency + RSSI for emitters. Zero-RF actors are invisible to it."""
    rate_hz = 2.0
    max_range_m = 6000.0

    def sample(self, t, actors, rng, ctx):
        out = []
        for a in actors:
            if not a.active or a.rf is None:
                continue
            az, el, r = geo.az_el_range(*self.rel(a))
            if r > self.max_range_m:
                continue
            fspl = 20 * math.log10(max(r, 1.0)) + 20 * math.log10(a.rf.freq_mhz) - 27.55
            rssi = a.rf.tx_power_dbm - fspl + rng.normal(0, 2)
            if rssi < -95:
                continue
            msg = {"sensor": self.sensor_id, "ts_us": int(self.ts(ctx, t) * 1e6),
                   "bearing_deg": round((az + rng.normal(0, 3.0)) % 360, 2),
                   "freq_hz": int(a.rf.freq_mhz * 1e6 + rng.normal(0, 2e4)),
                   "power_dbm": round(rssi, 1), "sig": a.rf.signature}
            out.append((config.TOPIC_RAW_RF, self.sensor_id, msg, self.ts(ctx, t)))
        return out


class EOCamera(Sensor):
    """Fixed-pointing EO/thermal camera running its own on-board detector. Emits pixel bboxes."""
    rate_hz = 5.0
    max_range_m = 3500.0

    def __init__(self, sensor_id, pos_enu, pan_deg=180.0, tilt_deg=5.0, hfov=40.0, vfov=22.5,
                 w=1920, h=1080, clock_offset_s=0.0):
        super().__init__(sensor_id, pos_enu, clock_offset_s)
        self.pan, self.tilt, self.hfov, self.vfov, self.w, self.h = pan_deg, tilt_deg, hfov, vfov, w, h

    def sample(self, t, actors, rng, ctx):
        dets = []
        for a in actors:
            if not a.active:
                continue
            az, el, r = geo.az_el_range(*self.rel(a))
            if r > self.max_range_m:
                continue
            daz = geo.wrap_deg(az - self.pan)
            dtl = el - self.tilt
            if abs(daz) > self.hfov / 2 or abs(dtl) > self.vfov / 2:
                continue
            if rng.random() > 0.85 * (1 - 0.5 * r / self.max_range_m):
                continue
            u = self.w / 2 + (daz + rng.normal(0, 0.15)) / self.hfov * self.w
            v = self.h / 2 - (dtl + rng.normal(0, 0.15)) / self.vfov * self.h
            pix = max(6.0, (a.size_m / r) * self.w / math.radians(self.hfov))
            truth_is_drone = a.actor_type != "bird"
            confused = rng.random() < 0.12
            label = "drone" if (truth_is_drone != confused) else "bird"
            score = float(np.clip(rng.normal(0.82 if not confused else 0.55, 0.08), 0.2, 0.99))
            payload_seen = bool(getattr(a, "payload", False) and r < 1500 and rng.random() < 0.6)
            dets.append({"bbox": [round(u - pix, 1), round(v - pix / 2, 1), round(u + pix, 1), round(v + pix / 2, 1)],
                         "label": label, "score": round(score, 3), "payload": payload_seen})
        if not dets:
            return []
        msg = {"cam_id": self.sensor_id, "frame_ts": _iso(self.ts(ctx, t)),
               "pose": {"pan_deg": self.pan, "tilt_deg": self.tilt, "hfov_deg": self.hfov,
                        "vfov_deg": self.vfov, "img_w": self.w, "img_h": self.h},
               "detections": dets}
        return [(config.TOPIC_RAW_EO, self.sensor_id, msg, self.ts(ctx, t))]


class AcousticNode(Sensor):
    """Cheap passive microphone-array node (ASSUMED physics, not validated against any real device).

    Detection SNR = source level - spreading loss - air absorption - ambient noise + processing gain. Ambient noise
    rises with wind, so range shrinks in wind/farm noise (nominal ~250 m at 40 dB ambient and 3 m/s wind). Birds are
    quiet and non-tonal (source level far below drones). It needs no RF link and no GPS, so zero-RF drones are
    visible to it. Reports direction of arrival only (no range, no elevation); sigma 6 deg.
    Constants below are assumptions to be replaced by field data.
    """
    rate_hz = 1.0
    SL_DB = {"hostile_drone": 80.0, "friendly_drone": 78.0, "bird": 50.0}   # source level at 1 m, dB(A)
    PAYLOAD_DB = 3.0                # a loaded drone's rotors work harder
    ABSORPTION_DB_PER_M = 0.01
    PROCESSING_GAIN_DB = 18.0       # narrowband tonal detection gain
    DETECT_SNR_DB = 6.0

    def __init__(self, sensor_id, pos_enu, ambient_db: float = 40.0, false_alarm_per_s: float = 0.004,
                 clock_offset_s: float = 0.0):
        super().__init__(sensor_id, pos_enu, clock_offset_s)
        self.ambient_db, self.fa = ambient_db, false_alarm_per_s

    def _msg(self, ctx, t, az, snr, f0):
        return {"node": self.sensor_id, "t_ms": int(self.ts(ctx, t) * 1000), "doa_rad": round(math.radians(az), 4),
                "snr_db": round(float(snr), 1), "f0_hz": round(float(f0), 1)}

    def sample(self, t, actors, rng, ctx):
        out = []
        wind = math.hypot(*ctx.wind)
        noise = self.ambient_db + 1.5 * wind
        for a in actors:
            if not a.active:
                continue
            az, el, r = geo.az_el_range(*self.rel(a))
            sl = self.SL_DB.get(a.actor_type, 60.0) + (self.PAYLOAD_DB if getattr(a, "payload", False) else 0.0)
            spl = sl - 20 * math.log10(max(r, 1.0)) - self.ABSORPTION_DB_PER_M * r
            snr = spl - noise + self.PROCESSING_GAIN_DB + rng.normal(0, 2.0)
            if rng.random() > 1.0 / (1.0 + math.exp(-(snr - self.DETECT_SNR_DB) / 2.0)):
                continue
            f0 = 120.0 + zlib.crc32(a.actor_id.encode()) % 100 + rng.normal(0, 2.0)   # stable per-airframe tone
            out.append((config.TOPIC_RAW_ACOUSTIC, self.sensor_id,
                        self._msg(ctx, t, (az + rng.normal(0, 6.0)) % 360, snr, f0), self.ts(ctx, t)))
        for _ in range(rng.poisson(self.fa)):      # wind gusts / vehicles / animals
            out.append((config.TOPIC_RAW_ACOUSTIC, self.sensor_id,
                        self._msg(ctx, t, float(rng.uniform(0, 360)), rng.normal(self.DETECT_SNR_DB + 0.5, 1.0),
                                  rng.uniform(80, 300)), self.ts(ctx, t)))
        return out


class MavlinkLink(Sensor):
    """Friendly UAV MAVLink GLOBAL_POSITION_INT (msgid 33) @1 Hz. Integers / cm / cdeg like the real thing."""
    rate_hz = 1.0

    def __init__(self, sensor_id="MAV-LINK-01", pos_enu=(0, 0, 0), clock_offset_s=0.0):
        super().__init__(sensor_id, pos_enu, clock_offset_s)

    def sample(self, t, actors, rng, ctx):
        out = []
        for a in actors:
            if not a.active or not a.mavlink:
                continue
            lat, lon, alt = ctx.lla(a.x, a.y, a.z)
            hdg = math.degrees(math.atan2(a.vx, a.vy)) % 360
            msg = {"msgid": 33, "sysid": int(a.actor_id.split("_")[-1]) + 1,
                   "platform": a.actor_id,
                   "time_boot_ms": int((t - a.start_t) * 1000),
                   "lat": int(lat * 1e7), "lon": int(lon * 1e7),
                   "alt": int((alt + 200) * 1000), "relative_alt": int(alt * 1000),
                   "vx": int(a.vy * 100), "vy": int(a.vx * 100), "vz": int(-a.vz * 100),  # N, E, Down (cm/s)
                   "hdg": int(hdg * 100)}
            out.append((config.TOPIC_RAW_MAVLINK, a.actor_id, msg, self.ts(ctx, t)))
        return out


class ThirdPartyCUAS(Sensor):
    """Existing anti-drone system integrated as a black box: emits alerts with bearing (+ range)."""
    rate_hz = 0.5
    max_range_m = 4500.0

    def sample(self, t, actors, rng, ctx):
        out = []
        for a in actors:
            if not a.active or a.actor_type == "bird":
                continue
            az, el, r = geo.az_el_range(*self.rel(a))
            if r > self.max_range_m or rng.random() > 0.8:
                continue
            msg = {"system": "CUAS-3P", "unit": self.sensor_id, "time": _iso(self.ts(ctx, t)),
                   "event": "UAV_DETECTED", "bearing": round((az + rng.normal(0, 2.0)) % 360, 1),
                   "distance_m": round(r + rng.normal(0, 60), 0) if rng.random() < 0.7 else None,
                   "severity": "HIGH" if a.actor_type == "hostile_drone" else "MED"}
            out.append((config.TOPIC_RAW_CUAS, self.sensor_id, msg, self.ts(ctx, t)))
        if rng.random() < 0.01:   # spurious alert
            out.append((config.TOPIC_RAW_CUAS, self.sensor_id,
                        {"system": "CUAS-3P", "unit": self.sensor_id, "time": _iso(self.ts(ctx, t)),
                         "event": "UAV_DETECTED", "bearing": round(float(rng.uniform(0, 360)), 1),
                         "distance_m": None, "severity": "LOW"}, self.ts(ctx, t)))
        return out
