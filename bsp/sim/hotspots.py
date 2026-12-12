"""Synthetic seizure hotspots (ENU metres). Shared by the PostGIS seeder (`bsp/seed.py`) and the ML scenarios.

These are the centres of the three recurring drop areas in the SYNTHETIC seizure history. Drop points in
`random_incursion` are drawn FROM them, so any model that learns "drops happen near a hotspot" is learning the
generator, not the world (see README "Synthetic assumptions" and `bsp/dataset.py` dataset card).
"""
HOTSPOTS = [(-400.0, 2400.0), (1300.0, 2800.0), (-2000.0, 2200.0)]
HOTSPOT_SIGMA_M = 300.0
