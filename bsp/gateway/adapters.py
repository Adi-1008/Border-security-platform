"""Protocol adapters: vendor raw dict -> list[Measurement] (canonical).

Each adapter does the unglamorous work: unit conversion (km->m, 1e7-deg ints, cm/s, microseconds),
frame conversion (pixel bbox -> az/el), time-base alignment (ISO strings, epoch s/us, MAVLink boot
time), and attaches sensor pose + nominal uncertainties. Anything malformed raises AdapterError and is
dead-lettered by the gateway, never silently dropped.
"""
from __future__ import annotations
import hashlib
import json
import math
from datetime import datetime
from typing import Dict, List

from ..schema import MeasKind, Measurement, SensorType
from .registry import SensorInfo


class AdapterError(ValueError):
    pass


def _mid(payload: dict, idx: int = 0) -> str:
    """Deterministic id: a retransmitted/duplicated packet yields the SAME id -> dedup downstream."""
    h = hashlib.blake2b(json.dumps(payload, sort_keys=True).encode(), digest_size=12)
    return f"{h.hexdigest()}-{idx}"


def _parse_iso_ms(s: str) -> int:
    try:
        return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000)
    except Exception as e:  # noqa: BLE001
        raise AdapterError(f"bad timestamp {s!r}") from e


def _need(d: dict, *keys):
    for k in keys:
        if k not in d or d[k] is None:
            raise AdapterError(f"missing field {k!r}")
    return [d[k] for k in keys]


def _num(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise AdapterError(f"non-numeric {name}={x!r}")
    return float(x)


class Adapter:
    sensor_type: SensorType

    def __init__(self, registry: Dict[str, SensorInfo]):
        self.registry = registry

    def pose(self, sensor_id: str) -> SensorInfo:
        if sensor_id not in self.registry:
            raise AdapterError(f"unknown sensor {sensor_id!r}")
        return self.registry[sensor_id]

    def adapt(self, payload: dict, rx_ms: int) -> List[Measurement]:
        raise NotImplementedError


class RadarAdapter(Adapter):
    sensor_type = SensorType.RADAR

    def adapt(self, p, rx_ms):
        rid, ts, plots = _need(p, "radar_id", "scan_ts", "plots")
        if not isinstance(plots, list):
            raise AdapterError("plots is not a list")
        pose, t_ev = self.pose(rid), int(_num(ts, "scan_ts") * 1000)
        out = []
        for i, pl in enumerate(plots):
            rng_km, az, el = (_num(pl.get(k), k) for k in ("rng_km", "azm_deg", "elv_deg"))
            out.append(Measurement(
                msg_id=_mid(p, i), sensor_id=rid, sensor_type=self.sensor_type, kind=MeasKind.RANGE_AZ_EL,
                t_event_ms=t_ev, t_ingest_ms=rx_ms, sensor_lat=pose.lat, sensor_lon=pose.lon,
                sensor_alt_m=pose.alt_m, range_m=rng_km * 1000.0, azimuth_deg=az % 360.0, elevation_deg=el,
                sigma_range_m=15.0, sigma_az_deg=0.5, sigma_el_deg=1.0,
                radial_speed_mps=_num(pl["doppler_mps"], "doppler") if "doppler_mps" in pl else None,
                quality=min(1.0, max(0.0, _num(pl["snr_db"], "snr") / 25.0)) if "snr_db" in pl else None))
        return out


class RFAdapter(Adapter):
    sensor_type = SensorType.RF

    def adapt(self, p, rx_ms):
        sid, ts_us, brg, f_hz, pwr, sig = _need(p, "sensor", "ts_us", "bearing_deg", "freq_hz", "power_dbm", "sig")
        pose = self.pose(sid)
        return [Measurement(
            msg_id=_mid(p), sensor_id=sid, sensor_type=self.sensor_type, kind=MeasKind.BEARING_ONLY,
            t_event_ms=int(_num(ts_us, "ts_us") / 1000), t_ingest_ms=rx_ms, sensor_lat=pose.lat,
            sensor_lon=pose.lon, sensor_alt_m=pose.alt_m, azimuth_deg=_num(brg, "bearing") % 360.0,
            sigma_az_deg=3.0, freq_mhz=_num(f_hz, "freq_hz") / 1e6, rssi_dbm=_num(pwr, "power"),
            rf_signature=str(sig))]


class EOAdapter(Adapter):
    sensor_type = SensorType.EO

    def adapt(self, p, rx_ms):
        cam, fts, pose_d, dets = _need(p, "cam_id", "frame_ts", "pose", "detections")
        pose, t_ev = self.pose(cam), _parse_iso_ms(fts)
        pan, tilt, hfov, vfov, w, h = (_num(pose_d.get(k), k) for k in
                                       ("pan_deg", "tilt_deg", "hfov_deg", "vfov_deg", "img_w", "img_h"))
        out = []
        for i, d in enumerate(dets):
            x1, y1, x2, y2 = (_num(v, "bbox") for v in d["bbox"])
            u, v = (x1 + x2) / 2, (y1 + y2) / 2
            az = (pan + (u - w / 2) / w * hfov) % 360.0       # small-angle pixel -> angle
            el = tilt - (v - h / 2) / h * vfov
            label = str(d.get("label", "unknown")).lower()
            out.append(Measurement(
                msg_id=_mid(p, i), sensor_id=cam, sensor_type=self.sensor_type, kind=MeasKind.DETECTION_2D,
                t_event_ms=t_ev, t_ingest_ms=rx_ms, sensor_lat=pose.lat, sensor_lon=pose.lon,
                sensor_alt_m=pose.alt_m, azimuth_deg=az, elevation_deg=el,
                sigma_az_deg=0.2, sigma_el_deg=0.2, eo_class=label,
                eo_conf=min(1.0, max(0.0, _num(d.get("score", 0), "score"))),
                eo_payload_flag=bool(d.get("payload", False))))
        return out


class MavlinkAdapter(Adapter):
    """MAVLink GLOBAL_POSITION_INT carries boot-relative time only. We estimate each platform's
    boot->UTC offset with a running MIN of (rx - boot): the classic one-way-delay floor estimator, so the
    residual error is just the minimum network latency instead of random jitter."""
    sensor_type = SensorType.MAVLINK

    def __init__(self, registry):
        super().__init__(registry)
        self._offset: Dict[str, int] = {}

    def adapt(self, p, rx_ms):
        if p.get("msgid") != 33:
            raise AdapterError(f"unsupported msgid {p.get('msgid')!r}")
        plat, boot, lat, lon, rel_alt = _need(p, "platform", "time_boot_ms", "lat", "lon", "relative_alt")
        vx, vy, vz = (_num(p.get(k, 0), k) for k in ("vx", "vy", "vz"))
        boot = int(_num(boot, "time_boot_ms"))
        off = rx_ms - boot
        self._offset[plat] = min(self._offset.get(plat, off), off)
        pose = self.pose("MAV-LINK-01")
        return [Measurement(
            msg_id=_mid(p), sensor_id="MAV-LINK-01", sensor_type=self.sensor_type, kind=MeasKind.SELF_REPORT,
            t_event_ms=boot + self._offset[plat], t_ingest_ms=rx_ms, sensor_lat=pose.lat,
            sensor_lon=pose.lon, sensor_alt_m=pose.alt_m, platform_id=str(plat),
            lat=_num(lat, "lat") / 1e7, lon=_num(lon, "lon") / 1e7, alt_m=_num(rel_alt, "alt") / 1000.0,
            vel_n_mps=vx / 100.0, vel_e_mps=vy / 100.0, vel_u_mps=-vz / 100.0,   # NED cm/s -> ENU m/s
            quality=1.0)]


class CUASAdapter(Adapter):
    sensor_type = SensorType.CUAS
    _LEVEL = {"LOW": 1, "MED": 2, "HIGH": 3}

    def adapt(self, p, rx_ms):
        unit, tstr, ev, brg = _need(p, "unit", "time", "event", "bearing")
        pose = self.pose(unit)
        dist = p.get("distance_m")
        return [Measurement(
            msg_id=_mid(p), sensor_id=unit, sensor_type=self.sensor_type, kind=MeasKind.ALERT,
            t_event_ms=_parse_iso_ms(tstr), t_ingest_ms=rx_ms, sensor_lat=pose.lat, sensor_lon=pose.lon,
            sensor_alt_m=pose.alt_m, azimuth_deg=_num(brg, "bearing") % 360.0, sigma_az_deg=2.0,
            range_m=_num(dist, "distance_m") if dist is not None else None,
            sigma_range_m=60.0 if dist is not None else None, alert_text=str(ev),
            alert_threat_level=self._LEVEL.get(str(p.get("severity", "LOW")).upper(), 1))]


class AcousticAdapter(Adapter):
    """Microphone-array node: direction of arrival (radians) + post-processing SNR + dominant tone.
    Bearing-only like RF, but independent of any radio link or GPS, so zero-RF drones are visible to it."""
    sensor_type = SensorType.ACOUSTIC

    def adapt(self, p, rx_ms):
        node, t_ms, doa, snr, f0 = _need(p, "node", "t_ms", "doa_rad", "snr_db", "f0_hz")
        pose = self.pose(node)
        snr = _num(snr, "snr_db")
        return [Measurement(
            msg_id=_mid(p), sensor_id=node, sensor_type=self.sensor_type, kind=MeasKind.BEARING_ONLY,
            t_event_ms=int(_num(t_ms, "t_ms")), t_ingest_ms=rx_ms, sensor_lat=pose.lat, sensor_lon=pose.lon,
            sensor_alt_m=pose.alt_m, azimuth_deg=math.degrees(_num(doa, "doa_rad")) % 360.0, sigma_az_deg=6.0,
            snr_db=snr, tone_hz=_num(f0, "f0_hz"), quality=min(1.0, max(0.0, snr / 30.0)))]


def build_adapters(registry) -> Dict[str, Adapter]:
    from .. import config
    return {config.TOPIC_RAW_RADAR: RadarAdapter(registry), config.TOPIC_RAW_RF: RFAdapter(registry),
            config.TOPIC_RAW_EO: EOAdapter(registry), config.TOPIC_RAW_MAVLINK: MavlinkAdapter(registry),
            config.TOPIC_RAW_CUAS: CUASAdapter(registry),
            config.TOPIC_RAW_ACOUSTIC: AcousticAdapter(registry)}
