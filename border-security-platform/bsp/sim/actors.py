"""Kinematic actors for the synthetic theatre. Frame: ENU metres around (origin_lat, origin_lon).

Border convention (synthetic): the border is the line y = 0. Hostile traffic starts south (y < 0)
and heads north; our sensors sit north of the line.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np

G = 9.81


@dataclass
class Waypoint:
    x: float
    y: float
    z: float
    speed: float          # m/s on the leg INTO this waypoint
    drop: bool = False    # release payload on arrival


@dataclass
class RFEmitter:
    signature: str        # "ISM_2G4" | "ISM_5G8" | "FRIENDLY_ENC"
    freq_mhz: float
    tx_power_dbm: float = 20.0


class Actor:
    actor_type = "actor"
    rcs_factor = 1.0      # relative radar cross-section factor (drives probability of detection)
    size_m = 0.6          # apparent size for camera bbox

    def __init__(self, actor_id: str, start_t: float = 0.0, rf: Optional[RFEmitter] = None,
                 mavlink: bool = False, payload: bool = False):
        self.actor_id, self.start_t, self.rf, self.mavlink = actor_id, start_t, rf, mavlink
        self.payload = payload
        self.x = self.y = self.z = 0.0
        self.vx = self.vy = self.vz = 0.0
        self.active = False
        self.finished = False
        self.drop_event = False
        self.landing: Optional[Tuple[float, float]] = None

    def pos(self):
        return self.x, self.y, self.z

    def vel(self):
        return self.vx, self.vy, self.vz

    def step(self, t: float, dt: float, wind: Tuple[float, float], rng: np.random.Generator):
        raise NotImplementedError


class WaypointActor(Actor):
    def __init__(self, actor_id, waypoints: List[Waypoint], actor_type="hostile_drone",
                 loop=False, **kw):
        super().__init__(actor_id, **kw)
        self.actor_type = actor_type
        self.wps = waypoints
        self.loop = loop
        self.idx = 1
        self.x, self.y, self.z = waypoints[0].x, waypoints[0].y, waypoints[0].z

    def step(self, t, dt, wind, rng):
        self.drop_event = False
        if t < self.start_t or self.finished:
            self.active = False
            return
        self.active = True
        wp = self.wps[self.idx]
        dx, dy, dz = wp.x - self.x, wp.y - self.y, wp.z - self.z
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        step_len = wp.speed * dt
        if dist <= step_len:
            self.x, self.y, self.z = wp.x, wp.y, wp.z
            if wp.drop and self.payload:
                self._release(wind)
            self.idx += 1
            if self.idx >= len(self.wps):
                if self.loop:
                    self.idx = 0
                else:
                    self.finished, self.active = True, False
                    self.vx = self.vy = self.vz = 0.0
                    return
        else:
            k = wp.speed / dist
            self.vx, self.vy, self.vz = dx * k, dy * k, dz * k
            self.x += self.vx * dt
            self.y += self.vy * dt
            self.z += self.vz * dt

    def _release(self, wind):
        # ballistic fall, no drag: T = sqrt(2h/g); drift = (v_horiz + wind) * T
        self.payload = False
        self.drop_event = True
        T = math.sqrt(2.0 * max(self.z, 0.0) / G)
        self.landing = (self.x + (self.vx + wind[0]) * T, self.y + (self.vy + wind[1]) * T)


class Drone(WaypointActor):
    rcs_factor = 1.0
    size_m = 0.7


class Bird(Actor):
    """Erratic biological flier: random-walk heading, wandering altitude, no RF, no payload."""
    actor_type = "bird"
    rcs_factor = 0.5
    size_m = 0.5

    def __init__(self, actor_id, x, y, z, heading_deg, speed=10.0, start_t=0.0, duration_s=1e9):
        super().__init__(actor_id, start_t=start_t)
        self.x, self.y, self.z = x, y, z
        self.heading = math.radians(heading_deg)
        self.speed = speed
        self.end_t = start_t + duration_s

    def step(self, t, dt, wind, rng):
        self.drop_event = False
        if t < self.start_t or t > self.end_t:
            self.active = False
            return
        self.active = True
        self.heading += rng.normal(0, 0.35) * math.sqrt(dt)    # meandering
        self.speed = float(np.clip(self.speed + rng.normal(0, 1.5) * math.sqrt(dt), 3, 18))
        self.vx = self.speed * math.sin(self.heading)
        self.vy = self.speed * math.cos(self.heading)
        self.vz = float(np.clip(rng.normal(0, 1.5), -4, 4))
        if self.z < 15 and self.vz < 0 or self.z > 150 and self.vz > 0:
            self.vz = -self.vz
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.z += self.vz * dt
