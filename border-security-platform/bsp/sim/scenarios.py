"""Scenario library. A scenario = actors + sensor suite + wind + duration.

`demo` is the deterministic 4-minute grant story. `random_incursion` creates seeded variants for
ML training data in Step 3 (varied entry point, speed, altitude, drop point, wind, RF behaviour).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple
import numpy as np

from .actors import Actor, Bird, Drone, RFEmitter, Waypoint
from .sensors import EOCamera, MavlinkLink, Radar, RFDirectionFinder, Sensor, ThirdPartyCUAS


@dataclass
class Scenario:
    name: str
    duration_s: float
    actors: List[Actor]
    sensors: List[Sensor]
    wind: Tuple[float, float] = (3.0, 0.0)   # (east, north) m/s


def default_sensor_suite(radar_outlier_p=0.005, eo_clock_offset_s=0.0) -> List[Sensor]:
    return [
        Radar("RDR-01", (0.0, 3000.0, 20.0), outlier_p=radar_outlier_p),
        RFDirectionFinder("RF-01", (-2500.0, 2000.0, 5.0)),
        EOCamera("EO-01", (-300.0, 2800.0, 15.0), pan_deg=180.0, hfov=50.0, vfov=28.0,
                 clock_offset_s=eo_clock_offset_s),
        MavlinkLink("MAV-LINK-01"),
        ThirdPartyCUAS("CUAS-01", (1500.0, 2500.0, 10.0)),
    ]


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


def friendly_only() -> Scenario:
    return Scenario("friendly_only", 90.0, [_friendly_patrol()], default_sensor_suite())


def birds_only(seed: int = 0) -> Scenario:
    rng = np.random.default_rng(seed)
    birds = [Bird(f"bird_{i}", rng.uniform(-1000, 1000), rng.uniform(1000, 3000), rng.uniform(25, 90),
                  rng.uniform(0, 360)) for i in range(1, 6)]
    return Scenario("birds_only", 90.0, birds, default_sensor_suite())


def random_incursion(seed: int) -> Scenario:
    """Seeded hostile-incursion variant (with friendly + birds as distractors) for ML data."""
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


REGISTRY: Dict[str, Callable[..., Scenario]] = {
    "demo": demo, "friendly_only": friendly_only, "birds_only": birds_only,
}


def get(name: str, seed: int = 0) -> Scenario:
    if name.startswith("random"):
        return random_incursion(seed)
    return REGISTRY[name](seed) if name in ("demo", "birds_only") else REGISTRY[name]()
