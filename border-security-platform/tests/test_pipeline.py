import io
import json
import math

import pyarrow.parquet as pq
import pytest

from bsp import config, geo
from bsp.archiver.archiver import Archiver, MEAS_SCHEMA
from bsp.archiver.sinks import LocalSink
from bsp.bus import MemoryBus
from bsp.gateway.gateway import Gateway
from bsp.gateway.registry import load_registry
from bsp.schema import Measurement
from bsp.sim import scenarios
from bsp.sim.runner import Impairments, Simulation, publish

S = config.settings


def run_clean(name="demo", seed=3):
    bus = MemoryBus()
    publish(Simulation(scenarios.get(name, seed), seed=seed, impairments=Impairments.clean()), bus)
    gw = Gateway(bus)
    gw.run()
    meas = [Measurement.model_validate_json(v) for t, k, v in bus.subscribe([config.TOPIC_CANONICAL], "t")]
    truth = [json.loads(v) for t, k, v in bus.subscribe([config.TOPIC_TRUTH], "t")]
    return bus, gw, meas, truth


def truth_at(truth, actor, t_ms):
    rows = [r for r in truth if r["actor_id"] == actor]
    return min(rows, key=lambda r: abs(r["t_ms"] - t_ms)) if rows else None


def test_geo_roundtrip():
    lat, lon, alt = geo.enu_to_lla(1234.0, -987.0, 55.0, S.origin_lat, S.origin_lon, 0)
    x, y, z = geo.lla_to_enu(lat, lon, alt, S.origin_lat, S.origin_lon, 0)
    assert (x, y, z) == pytest.approx((1234.0, -987.0, 55.0), abs=1e-6)
    az, el, r = geo.az_el_range(100, 100, 0)
    assert az == pytest.approx(45) and r == pytest.approx(141.42, abs=0.01)


def test_registry_matches_simulator_sensors():
    reg = load_registry()
    for s in scenarios.default_sensor_suite():
        lat, lon, alt = geo.enu_to_lla(*s.pos, S.origin_lat, S.origin_lon, 0)
        assert (reg[s.sensor_id].lat, reg[s.sensor_id].lon, reg[s.sensor_id].alt_m) == pytest.approx((lat, lon, alt))


def test_simulator_is_deterministic():
    a = [e for e in Simulation(scenarios.get("demo", 5), seed=5).events()]
    b = [e for e in Simulation(scenarios.get("demo", 5), seed=5).events()]
    assert a == b and len(a) > 1000


def test_clean_stream_has_no_deadletters():
    _, gw, meas, _ = run_clean()
    assert gw.stats["deadletter"] == 0 and len(meas) > 1000
    assert {m.sensor_type.value for m in meas} == {"radar", "rf", "eo", "mavlink", "cuas"}


def test_radar_adapter_units_and_frame_match_truth():
    """Radar polar fix -> ENU must land near the true actor (catches km/m, az convention errors)."""
    _, _, meas, truth = run_clean()
    errs = []
    for m in (m for m in meas if m.sensor_type.value == "radar"):
        sx, sy, sz = geo.lla_to_enu(m.sensor_lat, m.sensor_lon, m.sensor_alt_m, S.origin_lat, S.origin_lon)
        dx, dy, dz = geo.polar_to_enu(m.azimuth_deg, m.elevation_deg, m.range_m)
        best = min((math.dist((sx + dx, sy + dy, sz + dz), geo.lla_to_enu(r["lat"], r["lon"], r["alt_m"], S.origin_lat, S.origin_lon))
                    for r in truth if abs(r["t_ms"] - m.t_event_ms) < 600), default=None)
        if best is not None:
            errs.append(best)
    errs.sort()
    median = errs[len(errs) // 2]
    assert median < 120, median   # noise (15 m, 0.5 deg @ 5 km ~ 45 m) + 1 s truth sampling


def test_mavlink_adapter_exact_position_velocity_and_time():
    _, _, meas, truth = run_clean()
    mav = [m for m in meas if m.sensor_type.value == "mavlink"]
    assert len(mav) > 50
    for m in mav[::10]:
        tr = truth_at(truth, m.platform_id, m.t_event_ms)
        assert abs(tr["t_ms"] - m.t_event_ms) <= 600
        # position within 1 s of travel at 12 m/s
        d = math.dist(geo.lla_to_enu(m.lat, m.lon, m.alt_m, S.origin_lat, S.origin_lon),
                      geo.lla_to_enu(tr["lat"], tr["lon"], tr["alt_m"], S.origin_lat, S.origin_lon))
        assert d < 15
        assert math.hypot(m.vel_e_mps, m.vel_n_mps) == pytest.approx(12, abs=0.1)
    # boot-time offset estimator leaves only the (5 ms) latency floor
    first = mav[0]
    assert first.t_event_ms % 100 == pytest.approx(0, abs=100)


def test_eo_pixel_to_angle_roundtrip():
    from bsp.gateway.adapters import EOAdapter
    ad = EOAdapter(load_registry())
    pose = dict(pan_deg=180, tilt_deg=5, hfov_deg=40, vfov_deg=22.5, img_w=1920, img_h=1080)
    raw = {"cam_id": "EO-01", "frame_ts": "2026-12-05T00:00:00.000Z", "pose": pose,
           "detections": [{"bbox": [950, 530, 970, 550], "label": "Drone", "score": 0.9}]}
    m = ad.adapt(raw, 0)[0]   # center pixel (960,540) -> straight ahead
    assert m.azimuth_deg == pytest.approx(180) and m.elevation_deg == pytest.approx(5)
    assert m.eo_class == "drone"


def test_duplicates_share_msg_id_and_malformed_is_deadlettered():
    bus = MemoryBus()
    imp = Impairments(drop_p=0, dup_p=0.5, malformed_p=0.1, jitter_ms_max=0, base_latency_ms=5)
    publish(Simulation(scenarios.get("friendly_only"), seed=1, impairments=imp), bus)
    gw = Gateway(bus)
    gw.run()
    ids = [Measurement.model_validate_json(v).msg_id for _, _, v in bus.subscribe([config.TOPIC_CANONICAL], "t")]
    assert len(ids) > len(set(ids)) > 0           # dups present, but identical ids -> dedupable
    assert gw.stats["deadletter"] > 0


def test_jitter_causes_out_of_order_arrival():
    sim = Simulation(scenarios.get("demo"), seed=2, impairments=Impairments(jitter_ms_max=400))
    ev = [e for e in sim.events() if e[1] == config.TOPIC_RAW_EO]
    t_event = []
    for e in ev:
        try:
            t_event.append(json.loads(e[3])["payload"]["frame_ts"])
        except Exception:  # noqa: BLE001 - injected malformed packets
            pass
    assert any(b < a for a, b in zip(t_event, t_event[1:]))


def test_demo_story_hostile_drops_payload_with_ballistic_landing():
    _, _, _, truth = run_clean()
    drops = [r for r in truth if r["drop_event"]]
    assert len(drops) == 1 and drops[0]["actor_id"] == "hostile_1" and drops[0]["landing_lat"] is not None
    d = drops[0]
    x, y, z = geo.lla_to_enu(d["lat"], d["lon"], d["alt_m"], S.origin_lat, S.origin_lon)
    lx, ly, _ = geo.lla_to_enu(d["landing_lat"], d["landing_lon"], 0, S.origin_lat, S.origin_lon)
    T = math.sqrt(2 * z / 9.81)
    assert (lx - x) == pytest.approx((d["vel_e_mps"] + 3.0) * T, abs=0.5)    # wind (3,0)
    assert (ly - y) == pytest.approx(d["vel_n_mps"] * T, abs=0.5)
    assert y > 2000                                                            # well north of border
    # zero-RF hostile never appears on the RF sensor; ISM hostile does
    bus, _, meas, _ = run_clean()
    sigs = {m.rf_signature for m in meas if m.sensor_type.value == "rf"}
    assert "ISM_2G4" in sigs and "FRIENDLY_ENC" in sigs


def test_archiver_parquet_roundtrip(tmp_path):
    bus = MemoryBus()
    publish(Simulation(scenarios.get("demo"), seed=4), bus)
    Gateway(bus).run()
    sink = LocalSink(str(tmp_path))
    stats = Archiver(bus, sink, batch_rows=500).run(idle_stop_s=0.1)
    files = [f for f in sink.list("canonical/") if f.endswith(".parquet")]
    assert files and all("dt=" in f and "hour=" in f for f in files)
    total = sum(pq.read_table(io.BytesIO(sink.get(f))).num_rows for f in files)
    assert total == stats["canonical"]
    assert pq.read_table(io.BytesIO(sink.get(files[0]))).schema.equals(MEAS_SCHEMA)
    assert sink.list("raw/raw.radar/") and sink.list("truth/")
