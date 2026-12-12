"""Acoustic picket line (demo_acoustic). Physics constants are simulator ASSUMPTIONS; these tests pin behaviour,
not real-world performance."""
import json
import math

import numpy as np
import pytest

from bsp import config, geo
from bsp.bus import MemoryBus
from bsp.eval.labels import TruthIndex, label_angular
from bsp.gateway.gateway import Gateway
from bsp.gateway.registry import ACOUSTIC_NODES, load_registry
from bsp.schema import Measurement
from bsp.sim import scenarios
from bsp.sim.runner import Impairments, Simulation, publish

S = config.settings


def run(seed=0, ambient_db=40.0, name="demo_acoustic"):
    sc = scenarios.demo_acoustic(seed, ambient_db) if name == "demo_acoustic" else scenarios.get(name, seed)
    bus = MemoryBus()
    publish(Simulation(sc, seed=seed, impairments=Impairments.clean()), bus)
    gw = Gateway(bus)
    gw.run()
    meas = [Measurement.model_validate_json(v) for _, _, v in bus.subscribe([config.TOPIC_CANONICAL], "t")]
    truth = [json.loads(v) for _, _, v in bus.subscribe([config.TOPIC_TRUTH], "t")]
    return gw, meas, truth


def test_registry_matches_acoustic_nodes():
    reg = load_registry()
    for s in scenarios.acoustic_suite():
        lat, lon, alt = geo.enu_to_lla(*s.pos, S.origin_lat, S.origin_lon, 0)
        assert (reg[s.sensor_id].lat, reg[s.sensor_id].lon, reg[s.sensor_id].alt_m) == pytest.approx((lat, lon, alt))
    assert len(scenarios.acoustic_suite()) == len(ACOUSTIC_NODES) == 13


def test_default_demo_has_no_acoustic_sensors():
    assert not any(s.sensor_id.startswith("ACU-") for s in scenarios.default_sensor_suite())
    assert not any(s.sensor_id.startswith("ACU-") for s in scenarios.get("demo", 0).sensors)


def test_acoustic_flows_through_gateway_without_deadletters():
    gw, meas, _ = run()
    ac = [m for m in meas if m.sensor_type.value == "acoustic"]
    assert gw.stats["deadletter"] == 0 and len(ac) > 50
    assert all(m.kind.value == "bearing_only" and m.range_m is None and m.sigma_az_deg == 6.0 for m in ac)
    assert all(m.snr_db is not None and m.tone_hz is not None and 0 <= m.azimuth_deg < 360 for m in ac)


def test_acoustic_sees_zero_rf_drone_but_only_at_short_range_and_ignores_birds():
    _, meas, truth = run(seed=1)
    idx = TruthIndex(truth)
    reg = load_registry()
    dist, bird_hits, hostile1_hits = [], 0, 0
    for m in (m for m in meas if m.sensor_type.value == "acoustic"):
        lab = label_angular(m, idx)
        if lab.actor_id is None:
            continue
        lat, lon, alt = idx.at(lab.actor_id, m.t_event_ms)
        d = math.dist(geo.lla_to_enu(lat, lon, alt, m.sensor_lat, m.sensor_lon, m.sensor_alt_m), (0, 0, 0))
        if d > 700:            # chance bearing match of a false alarm with a far actor
            continue
        dist.append(d)
        bird_hits += lab.actor_type == "bird"
        hostile1_hits += lab.actor_id == "hostile_1"
    assert hostile1_hits > 0                       # hostile_1 carries NO RF emitter
    assert np.percentile(dist, 90) < 450           # short-range sensor, not a radar
    assert bird_hits <= 0.05 * len(dist)           # birds are quiet and non-tonal


def test_wind_and_ambient_noise_shrink_acoustic_range():
    n_quiet = sum(m.sensor_type.value == "acoustic" for m in run(0, 40.0)[1])
    n_noisy = sum(m.sensor_type.value == "acoustic" for m in run(0, 60.0)[1])
    assert n_noisy < 0.5 * n_quiet


def test_acoustic_is_deterministic_per_seed():
    a = [e for e in Simulation(scenarios.demo_acoustic(2), seed=2).events()]
    b = [e for e in Simulation(scenarios.demo_acoustic(2), seed=2).events()]
    assert a == b


def test_fusing_acoustic_bearings_does_not_hurt_tracking(tmp_path, monkeypatch):
    """Same simulated world, acoustic bearings fused vs dropped at the gateway (seed 4; 8-seed means are in
    scripts/acoustic_ablation.py: the effect is small and positive, not significant)."""
    import bsp.gateway.gateway as gwmod
    from bsp.archiver.sinks import LocalSink
    from bsp.eval.track_eval import evaluate_tracks
    from bsp.lake import Lake
    from bsp.pipeline import run_local

    orig = gwmod.build_adapters

    def score(use_acoustic, d):
        def builder(reg):
            a = orig(reg)
            if not use_acoustic:
                a.pop(config.TOPIC_RAW_ACOUSTIC)
            return a
        monkeypatch.setattr(gwmod, "build_adapters", builder)
        sink = LocalSink(str(d))
        run_local(sink, scenario="demo_acoustic", seed=4)
        lake = Lake(sink)
        return evaluate_tracks(lake.pylist("tracks"), lake.pylist("truth"))

    fused, dropped = score(True, tmp_path / "a"), score(False, tmp_path / "b")
    for a in ("hostile_1", "hostile_2"):
        assert fused["per_actor"][a]["completeness"] >= dropped["per_actor"][a]["completeness"] - 0.02
        assert fused["per_actor"][a]["rmse_horiz_m"] <= dropped["per_actor"][a]["rmse_horiz_m"] * 1.1
    assert fused["false_track_share"] <= dropped["false_track_share"] + 0.01
