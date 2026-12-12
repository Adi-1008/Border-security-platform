"""Scenario library. A scenario = actors + sensor suite + wind + duration.

`demo` is the deterministic 4-minute grant story. `random_incursion` creates seeded variants for
ML training data in Step 3 (varied entry point, speed, altitude, drop point, wind, RF behaviour).
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple
import numpy as np

from .actors import Actor, Bird, Drone, RFEmitter, Waypoint
from ..gateway.registry import ACOUSTIC_NODES
from .hotspots import HOTSPOTS, HOTSPOT_SIGMA_M
from .sensors import AcousticNode, EOCamera, MavlinkLink, Radar, RFDirectionFinder, Sensor, ThirdPartyCUAS


@dataclass
class Scenario:
    name: str
    duration_s: float
    actors: List[Actor]
    sensors: List[Sensor]
    wind: Tuple[float, float] = (3.0, 0.0)   # (east, north) m/s
    meta: dict = field(default_factory=dict)  # generator-side labels (drop kind, hotspot, wind). EVALUATION/LABELS ONLY


def default_sensor_suite(radar_outlier_p=0.005, eo_clock_offset_s=0.0) -> List[Sensor]:
    return [
        Radar("RDR-01", (0.0, 3000.0, 20.0), outlier_p=radar_outlier_p),
        RFDirectionFinder("RF-01", (-2500.0, 2000.0, 5.0)),
        EOCamera("EO-01", (-300.0, 2800.0, 15.0), pan_deg=180.0, hfov=50.0, vfov=28.0,
                 clock_offset_s=eo_clock_offset_s),
        MavlinkLink("MAV-LINK-01"),
        ThirdPartyCUAS("CUAS-01", (1500.0, 2500.0, 10.0)),
    ]


def acoustic_suite(ambient_db: float = 40.0) -> List[Sensor]:
    return [AcousticNode(sid, (x, y, z), ambient_db=ambient_db) for sid, x, y, z in ACOUSTIC_NODES]


def _friendly_patrol(actor_id="friendly_1", start_t=0.0) -> Drone:
    # east-west patrol along y=+1500, 80 m AGL, loops forever
    wps = [Waypoint(-2000, 1500, 80, 12), Waypoint(2000, 1500, 80, 12)]
    return Drone(actor_id, wps, actor_type="friendly_drone", loop=True, start_t=start_t, mavlink=True,
                 rf=RFEmitter("FRIENDLY_ENC", 868.0, 25.0))


def _hostile_zero_rf(actor_id="hostile_1", start_t=10.0, x0=-1000.0, drop_xy=(-400.0, 2400.0)) -> Drone:
    """Satellite/zero-RF smuggler: crosses border low, slows, releases payload, bolts home."""
    wps = [Waypoint(x0, -1500, 70, 22),
           Waypoint(x0 + 200, 0, 35, 22),                       # crosses border, drops to 35 m
           Waypoint(drop_xy[0] - 40, drop_xy[1] - 120, 28, 20),
           Waypoint(drop_xy[0], drop_xy[1], 25, 3.0, drop=True),  # decelerates into the drop
           Waypoint(x0, -1500, 60, 28)]                          # egress, light and fast
    return Drone(actor_id, wps, actor_type="hostile_drone", start_t=start_t, payload=True, rf=None)


def _hostile_ism(actor_id="hostile_2", start_t=60.0) -> Drone:
    wps = [Waypoint(1800, -1800, 50, 16), Waypoint(1500, 200, 30, 16), Waypoint(1200, 2800, 28, 16)]
    return Drone(actor_id, wps, actor_type="hostile_drone", start_t=start_t, payload=False,
                 rf=RFEmitter("ISM_2G4", 2437.0, 20.0))


def demo(seed: int = 0) -> Scenario:
    rng = np.random.default_rng(seed + 1000)
    birds = [Bird(f"bird_{i}", rng.uniform(-1500, 1500), rng.uniform(1000, 3500), rng.uniform(25, 90),
                  rng.uniform(0, 360), speed=rng.uniform(7, 14)) for i in range(1, 4)]
    return Scenario("demo", 360.0, [_friendly_patrol(), _hostile_zero_rf(), _hostile_ism(), *birds],
                    default_sensor_suite())


def demo_acoustic(seed: int = 0, ambient_db: float = 40.0) -> Scenario:
    """`demo` plus a 13-node acoustic picket line. `demo` itself is untouched (tests depend on it)."""
    sc = demo(seed)
    return Scenario("demo_acoustic", sc.duration_s, sc.actors, sc.sensors + acoustic_suite(ambient_db), sc.wind)


def friendly_only() -> Scenario:
    return Scenario("friendly_only", 90.0, [_friendly_patrol()], default_sensor_suite())


def birds_only(seed: int = 0) -> Scenario:
    rng = np.random.default_rng(seed)
    birds = [Bird(f"bird_{i}", rng.uniform(-1000, 1000), rng.uniform(1000, 3000), rng.uniform(25, 90),
                  rng.uniform(0, 360)) for i in range(1, 6)]
    return Scenario("birds_only", 90.0, birds, default_sensor_suite())


def random_incursion_uniform(seed: int) -> Scenario:
    """OLD generator, kept for reference: drop points uniform, NOT from hotspots (superseded by `random_incursion`)."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-2500, 2500)
    drop = (x0 + rng.uniform(-800, 800), rng.uniform(1500, 2600))
    cruise_v = rng.uniform(15, 22)
    alt_in = rng.uniform(20, 60)
    has_payload = rng.random() < 0.7
    rf = None if rng.random() < 0.6 else RFEmitter("ISM_2G4", float(rng.choice([2412, 2437, 2462])), 20.0)
    wps = [Waypoint(x0, -1500, alt_in + 20, cruise_v),
           Waypoint(x0 + rng.uniform(-300, 300), 0, alt_in, cruise_v),
           Waypoint(drop[0] - 40, drop[1] - 120, alt_in, cruise_v * 0.8),
           Waypoint(drop[0], drop[1], alt_in, rng.uniform(2.0, 5.0), drop=has_payload),
           Waypoint(x0, -1500, alt_in + 30, cruise_v * 1.4)]
    hostile = Drone("hostile_1", wps, actor_type="hostile_drone", start_t=rng.uniform(5, 20),
                    payload=has_payload, rf=rf)
    birds = [Bird(f"bird_{i}", rng.uniform(-1500, 1500), rng.uniform(1000, 3500), rng.uniform(25, 90),
                  rng.uniform(0, 360), speed=rng.uniform(7, 14)) for i in range(1, int(rng.integers(1, 4)) + 1)]
    wind = (float(rng.normal(0, 4)), float(rng.normal(0, 4)))
    return Scenario(f"random_{seed}", 360.0, [_friendly_patrol(), hostile, *birds], default_sensor_suite(),
                    wind=wind)


def route_eta_s(start_t: float, wps: List[Waypoint], upto: int) -> float:
    """Seconds from sim start until the drone reaches wps[upto] (each waypoint's speed applies to the leg INTO it)."""
    t, p = start_t, (wps[0].x, wps[0].y, wps[0].z)
    for w in wps[1:upto + 1]:
        t += math.dist(p, (w.x, w.y, w.z)) / w.speed
        p = (w.x, w.y, w.z)
    return t


P_HOTSPOT_DROP, P_OFFHOTSPOT_DROP = 0.55, 0.25     # remaining 0.20 = non-dropping hostile drones


def random_incursion(seed: int, acoustic: bool = False, crossing_birds: bool = False) -> Scenario:
    """Seeded hostile incursion for ML data (friendly patrol + birds as distractors).

    The hostile's behaviour is drawn from a MIXTURE (the generator defines what is learnable, say so in any result):
      hotspot       55%  drop point ~ N(hotspot centre, HOTSPOT_SIGMA_M) around one of the 3 seizure hotspots
      offhotspot    25%  drop point uniform over the northern strip (x in +/-2500, y in 1500..2800), ignoring hotspots
      none          20%  no release: half 'mimic' (slow approach to a point, no release - a hard negative for an
                         approach detector), half 'transit' (flies through at cruise speed and returns)
    Wind: speed U(0, 10) m/s, direction uniform (constant per run). Release altitude 15-60 m. Launch point is
    tied to the drop point (repeat routes) with +-600 m scatter. RF behaviour as before (60% zero-RF).
    `crossing_birds=True` (stress variant, scenario name `random_bc_<seed>`): birds ALSO start 200-1500 m SOUTH of the border
    and fly roughly north (+-40 deg) so they cross it like an infiltrator; default birds start 1-3.5 km inside and never cross.
    `meta` carries the generator's labels; fusion/ML stages must never read it.
    """
    rng = np.random.default_rng(seed)
    u = rng.random()
    kind = "hotspot" if u < P_HOTSPOT_DROP else "offhotspot" if u < P_HOTSPOT_DROP + P_OFFHOTSPOT_DROP else "none"
    hs = -1
    if kind == "hotspot":
        hs = int(rng.integers(0, len(HOTSPOTS)))
        cx, cy = HOTSPOTS[hs]
        tgt = (cx + rng.normal(0, HOTSPOT_SIGMA_M), cy + rng.normal(0, HOTSPOT_SIGMA_M))
    else:
        tgt = (rng.uniform(-2500, 2500), rng.uniform(1500, 2800))
    tgt = (float(np.clip(tgt[0], -3000, 3000)), float(np.clip(tgt[1], 1200, 3100)))
    x0 = float(np.clip(tgt[0] + rng.uniform(-600, 600), -3000, 3000))
    cruise_v = float(rng.uniform(15, 22))
    alt_in = float(rng.uniform(20, 60))
    alt_drop = float(max(15.0, alt_in * rng.uniform(0.6, 1.0)))
    rf = None if rng.random() < 0.6 else RFEmitter("ISM_2G4", float(rng.choice([2412, 2437, 2462])), 20.0)
    cross = (x0 + float(rng.uniform(-300, 300)), 0.0, alt_in)
    egress = Waypoint(x0, -1500, alt_in + 30, cruise_v * 1.4)
    mimic = kind == "none" and rng.random() < 0.5
    if kind == "none" and not mimic:        # transit: straight through, never slows, returns
        wps = [Waypoint(x0, -1500, alt_in + 20, cruise_v), Waypoint(*cross[:2], cross[2], cruise_v),
               Waypoint(tgt[0], tgt[1], alt_in, cruise_v), egress]
    else:                                    # approach -> decelerate -> (release | mimic) -> egress
        wps = [Waypoint(x0, -1500, alt_in + 20, cruise_v), Waypoint(*cross[:2], cross[2], cruise_v),
               Waypoint(tgt[0] - 40, tgt[1] - 120, alt_in, cruise_v * 0.8),
               Waypoint(tgt[0], tgt[1], alt_drop, float(rng.uniform(2.0, 5.0)), drop=(kind != "none")),
               egress]
    start_t = float(rng.uniform(5, 20))
    hostile = Drone("hostile_1", wps, actor_type="hostile_drone", start_t=start_t, payload=(kind != "none"), rf=rf)
    # the run must outlast the release: ETA to the target waypoint + 90 s of egress/margin (never below 360 s).
    # (Fixed 360 s cut off 9 of 300 seeds' drops: slow cruise + far target reach the drop at 361-374 s.)
    eta = route_eta_s(start_t, wps, 2 if (kind == "none" and not mimic) else 3)
    duration = float(max(360.0, math.ceil((eta + 90.0) / 10.0) * 10.0))
    if crossing_birds:     # drawn AFTER everything else so the hostile/wind of a seed is identical in both variants
        brng = np.random.default_rng(seed + 9000)
        birds = [Bird(f"bird_{i}", brng.uniform(-1500, 1500), brng.uniform(-1500, -200), brng.uniform(25, 90),
                      brng.uniform(-40, 40), speed=brng.uniform(7, 14)) for i in range(1, int(brng.integers(2, 5)) + 1)]
    else:
        birds = [Bird(f"bird_{i}", rng.uniform(-1500, 1500), rng.uniform(1000, 3500), rng.uniform(25, 90),
                      rng.uniform(0, 360), speed=rng.uniform(7, 14)) for i in range(1, int(rng.integers(1, 4)) + 1)]
    wspd, wdir = float(rng.uniform(0, 10)), float(rng.uniform(0, 2 * math.pi))
    wind = (wspd * math.sin(wdir), wspd * math.cos(wdir))
    sensors = default_sensor_suite() + (acoustic_suite() if acoustic else [])
    meta = {"drop_kind": kind, "hotspot_idx": hs, "mimic": bool(mimic), "target_x": tgt[0], "target_y": tgt[1],
            "launch_x": x0, "eta_target_s": eta, "wind_e": wind[0], "wind_n": wind[1], "drop_alt_m": alt_drop, "cruise_mps": cruise_v}
    return Scenario(f"random_{seed}", duration, [_friendly_patrol(), hostile, *birds], sensors, wind=wind, meta=meta)


# ---- N1a edge cases (expert call 2026-12-10). New scenarios only: `demo` is never changed. ----------------------------

def _edge_sensors(with_cuas: bool) -> List[Sensor]:
    s = [x for x in default_sensor_suite() if with_cuas or not isinstance(x, ThirdPartyCUAS)]
    return s + acoustic_suite()


def edge_zero_rf_blind(seed: int = 0) -> Scenario:
    """No RF, no GPS link, flies at 22-26 m (below the radar's 0.5 deg floor beyond ~500 m), and there is NO
    third-party C-UAS cue. Only the acoustic picket line (and the camera, if it happens to point at it) can see it.
    Because bearing-only sensors cannot start a track, this is expected to expose a tracker limit, on purpose."""
    rng = np.random.default_rng(seed + 5000)
    x0 = float(rng.uniform(-1800, 1800))
    wps = [Waypoint(x0, -1500, 24, 18), Waypoint(x0 + 100, 0, 22, 18), Waypoint(x0 + 150, 2200, 24, 18),
           Waypoint(x0 + 150, 2300, 24, 3.0, drop=True), Waypoint(x0, -1500, 24, 25)]
    hostile = Drone("hostile_1", wps, actor_type="hostile_drone", start_t=10.0, payload=True, rf=None)
    birds = [Bird(f"bird_{i}", rng.uniform(-1500, 1500), rng.uniform(1000, 3500), rng.uniform(25, 90),
                  rng.uniform(0, 360), speed=rng.uniform(7, 14)) for i in range(1, 3)]
    return Scenario("edge_zero_rf_blind", 360.0, [hostile, *birds], _edge_sensors(with_cuas=False),
                    meta={"drop_kind": "offhotspot", "edge": "zero_rf_no_cue"})


def edge_tethered(seed: int = 0) -> Scenario:
    """Tethered drone: station-keeping (<1 m/s) at 60 m, 300-500 m inside the border, wired link (no RF, no MAVLink).
    Stresses stationary-target handling (Doppler ~0, persistence gate, constant-velocity tracker)."""
    rng = np.random.default_rng(seed + 6000)
    x, y = float(rng.uniform(-1500, 1500)), float(rng.uniform(300, 500))
    wps = [Waypoint(x, y, 60, 0.5), Waypoint(x + 3, y + 2, 60, 0.5)]
    tether = Drone("hostile_1", wps, actor_type="hostile_drone", loop=True, start_t=5.0, payload=False, rf=None)
    birds = [Bird("bird_1", rng.uniform(-1500, 1500), rng.uniform(1000, 3500), 50, rng.uniform(0, 360), speed=10)]
    return Scenario("edge_tethered", 240.0, [tether, *birds], _edge_sensors(with_cuas=True),
                    meta={"drop_kind": "none", "edge": "tethered"})


def edge_long_loiter(seed: int = 0, duration_s: float = 1200.0) -> Scenario:
    """Battery-limited long-endurance drone (default 20 min): loiters in a racetrack north of the border at 45 m, then
    approaches and releases. Stresses track continuity (ID switches, covariance growth) and gives an approach phase
    that follows a long benign period (a hard case for any 'drone is about to drop' detector)."""
    rng = np.random.default_rng(seed + 7000)
    cx, cy = float(rng.uniform(-1200, 1200)), float(rng.uniform(1600, 2400))
    ring = [Waypoint(cx + 300, cy, 45, 12), Waypoint(cx + 300, cy + 250, 45, 12),
            Waypoint(cx - 300, cy + 250, 45, 12), Waypoint(cx - 300, cy, 45, 12)]
    drop = (cx, cy - 400.0)
    # racetrack = 1700 m at 12 m/s = ~142 s/lap; ~330 s are reserved for ingress, the approach and the release
    laps = max(1, int((duration_s - 330.0) / 142.0))
    wps = [Waypoint(cx, -1500, 60, 20), Waypoint(cx, 0, 45, 20)] + ring * laps + \
          [Waypoint(drop[0], drop[1] + 100, 40, 12), Waypoint(drop[0], drop[1], 30, 3.0, drop=True),
           Waypoint(cx, -1500, 50, 25)]
    hostile = Drone("hostile_1", wps, actor_type="hostile_drone", start_t=5.0, payload=True,
                    rf=RFEmitter("ISM_2G4", 2437.0, 20.0))
    birds = [Bird(f"bird_{i}", rng.uniform(-1500, 1500), rng.uniform(1000, 3500), rng.uniform(25, 90),
                  rng.uniform(0, 360), speed=rng.uniform(7, 14)) for i in range(1, 3)]
    return Scenario("edge_long_loiter", duration_s, [hostile, *birds], default_sensor_suite(),
                    meta={"drop_kind": "offhotspot", "edge": "long_loiter", "laps": laps})


REGISTRY: Dict[str, Callable[..., Scenario]] = {
    "demo": demo, "demo_acoustic": demo_acoustic, "edge_zero_rf_blind": edge_zero_rf_blind,
    "edge_tethered": edge_tethered, "edge_long_loiter": edge_long_loiter, "friendly_only": friendly_only, "birds_only": birds_only,
}


def get(name: str, seed: int = 0) -> Scenario:
    if name.startswith("random_bc"):
        return random_incursion(seed, crossing_birds=True)
    if name.startswith("random_uniform"):
        return random_incursion_uniform(seed)
    if name.startswith("random"):
        return random_incursion(seed)
    return REGISTRY[name]() if name == "friendly_only" else REGISTRY[name](seed)
