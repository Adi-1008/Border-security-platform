"""Canonical telemetry schema (schema_version 1).

Design choice: every sensor message is normalised into ONE flat `Measurement` record that keeps the
sensor's NATIVE observation (range/bearing/elevation, bearing-only, 2D detection, or a self-reported
position) plus the sensor pose. Fusion (EKF) needs the native measurement + its uncertainty, not a
pre-converted cartesian point, so we never throw that information away at ingestion.

Flat + optional columns => trivially stored as Parquet and easy to feed to pandas/XGBoost later.
Times are epoch milliseconds (UTC). `t_event` = when the sensor observed it (sensor clock, NTP-synced),
`t_ingest` = when the gateway received it. The gap is a latency/clock-skew health signal.
"""
from __future__ import annotations
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field

SCHEMA_VERSION = 1


class SensorType(str, Enum):
    RADAR = "radar"
    RF = "rf"
    EO = "eo"            # electro-optical / thermal camera
    MAVLINK = "mavlink"  # friendly UAV blue-force telemetry
    CUAS = "cuas"        # third-party anti-drone system alert
    ACOUSTIC = "acoustic"  # passive microphone-array node (short range, bearing-only)


class MeasKind(str, Enum):
    RANGE_AZ_EL = "range_az_el"    # radar: full polar fix
    BEARING_ONLY = "bearing_only"  # RF direction finding: azimuth (+ freq/rssi), no range
    DETECTION_2D = "detection_2d"  # camera: az/el of a detected object + class guess
    SELF_REPORT = "self_report"    # blue-force: platform reports its own position
    ALERT = "alert"                # third-party C-UAS: cue with bearing (+ optional range)


class Measurement(BaseModel):
    schema_version: int = SCHEMA_VERSION
    msg_id: str
    sensor_id: str
    sensor_type: SensorType
    kind: MeasKind
    t_event_ms: int
    t_ingest_ms: int

    # sensor pose (WGS84). Needed by fusion to convert native measurements to the common frame.
    sensor_lat: float
    sensor_lon: float
    sensor_alt_m: float

    # native observation (any subset may be present depending on `kind`)
    range_m: Optional[float] = None
    azimuth_deg: Optional[float] = Field(default=None, ge=0, lt=360)  # true north, clockwise
    elevation_deg: Optional[float] = None
    sigma_range_m: Optional[float] = None
    sigma_az_deg: Optional[float] = None
    sigma_el_deg: Optional[float] = None
    radial_speed_mps: Optional[float] = None  # radar doppler (+ = receding)

    # RF
    freq_mhz: Optional[float] = None
    rssi_dbm: Optional[float] = None
    rf_signature: Optional[str] = None  # e.g. "ISM_2G4", "FRIENDLY_ENC", "NONE"

    # acoustic node (bearing-only; works for drones with no RF link and no GPS)
    snr_db: Optional[float] = None        # post-processing detection SNR
    tone_hz: Optional[float] = None       # dominant blade-pass tone

    # EO / classification hint from the camera's own detector (Step 2 ML re-classifies)
    eo_class: Optional[str] = None
    eo_conf: Optional[float] = Field(default=None, ge=0, le=1)
    eo_payload_flag: Optional[bool] = None  # under-slung package seen

    # self-reported / cooperative position (blue-force)
    platform_id: Optional[str] = None
    lat: Optional[float] = None
    lon: Optional[float] = None
    alt_m: Optional[float] = None
    vel_e_mps: Optional[float] = None
    vel_n_mps: Optional[float] = None
    vel_u_mps: Optional[float] = None

    # third-party alert detail
    alert_text: Optional[str] = None
    alert_threat_level: Optional[int] = None

    quality: Optional[float] = Field(default=None, ge=0, le=1)

    # Step 2c: set by the cleaner when it corrected t_event for sensor clock skew (value = estimated sensor
    # clock minus true time, ms; t_event was shifted by -clock_offset_ms). Absent = no correction applied.
    clock_offset_ms: Optional[float] = None


class TruthState(BaseModel):
    """Simulator ground truth. NEVER consumed by fusion/IFF; used for evaluation and ML labels."""
    t_ms: int
    actor_id: str
    actor_type: str      # hostile_drone | friendly_drone | bird
    lat: float
    lon: float
    alt_m: float
    vel_e_mps: float
    vel_n_mps: float
    vel_u_mps: float
    carrying_payload: bool = False
    drop_event: bool = False   # True on the single tick the payload is released
    landing_lat: Optional[float] = None  # only set when drop_event (label for the drop-zone model)
    landing_lon: Optional[float] = None


class TrackState(BaseModel):
    """One fused track at one instant (Step 3a output, 1 Hz per confirmed track). No truth information."""
    track_id: int
    t_ms: int
    lat: float
    lon: float
    alt_m: float
    vel_e_mps: float
    vel_n_mps: float
    vel_u_mps: float
    speed_mps: float
    heading_deg: float          # direction of travel, true north, clockwise
    pos_sigma_m: float          # RMS 1-sigma position uncertainty (sqrt(trace(P_pos)/3))
    age_s: float
    n_updates: int
    time_since_update_s: float  # > 0 means the track is coasting (predicted, no recent measurement)
    sensors: str                # comma-separated sensor types that have contributed, e.g. "radar,rf"
    platform_id: Optional[str] = None   # set when a blue-force self-report is fused into the track
