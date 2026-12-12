"""Seed PostGIS with the static world: sensors, geofences, friendly corridors, synthetic seizure history."""
from __future__ import annotations
import numpy as np
import psycopg

from . import config, geo
from .gateway.registry import load_registry
from .sim.hotspots import HOTSPOTS, HOTSPOT_SIGMA_M


def _poly(rect, s):
    (x0, y0), (x1, y1) = rect
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    ll = [geo.enu_to_lla(x, y, 0, s.origin_lat, s.origin_lon)[:2] for x, y in pts]
    return "POLYGON((" + ",".join(f"{lon} {lat}" for lat, lon in ll) + "))"


def seed_postgis(seed: int = 7):
    s = config.settings
    rng = np.random.default_rng(seed)
    with psycopg.connect(s.pg_dsn) as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE sensors, geofences, friendly_corridors, seizures RESTART IDENTITY")
        types = {"RDR": "radar", "RF-": "rf", "EO-": "eo", "CUA": "cuas", "MAV": "mavlink", "ACU": "acoustic"}
        for sid, i in load_registry().items():
            cur.execute("INSERT INTO sensors VALUES (%s,%s,ST_SetSRID(ST_MakePoint(%s,%s,%s),4326)::geography)",
                        (sid, types[sid[:3]], i.lon, i.lat, i.alt_m))
        for name, kind, rect, lo, hi in [
            ("border_strip", "border", ((-8000, -50), (8000, 50)), None, None),
            ("border_buffer", "buffer", ((-8000, -600), (8000, 600)), None, 120.0),
            ("restricted_north", "restricted", ((-1500, 2000), (1500, 3500)), None, None)]:
            cur.execute("INSERT INTO geofences(name,kind,geom,min_alt_m,max_alt_m) VALUES (%s,%s,ST_GeogFromText(%s),%s,%s)",
                        (name, kind, _poly(rect, s), lo, hi))
        cur.execute("INSERT INTO friendly_corridors(name,geom) VALUES (%s, ST_GeogFromText(%s))",
                    ("patrol_alpha", _poly(((-2500, 1300), (2500, 1700)), s)))
        # synthetic seizure history: gaussian clusters around 3 recurring drop areas
        centers = list(HOTSPOTS)
        for i in range(150):
            cx, cy = centers[int(rng.integers(0, 3))]
            lat, lon, _ = geo.enu_to_lla(cx + rng.normal(0, HOTSPOT_SIGMA_M), cy + rng.normal(0, HOTSPOT_SIGMA_M), 0, s.origin_lat, s.origin_lon)
            cur.execute("INSERT INTO seizures(seized_at,geom,payload_kg,launch_corridor) VALUES "
                        "(now() - (%s || ' days')::interval, ST_SetSRID(ST_MakePoint(%s,%s),4326)::geography, %s, %s)",
                        (int(rng.integers(1, 700)), lon, lat, float(rng.uniform(0.5, 5)), f"corridor_{centers.index((cx, cy))}"))
        conn.commit()
    print("PostGIS seeded")
