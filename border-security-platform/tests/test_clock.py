import dataclasses
import random

from bsp import config
from bsp.clean.clock import ClockSkewEstimator
from bsp.schema import MeasKind, Measurement, SensorType
from bsp.sim import scenarios
from bsp.sim.runner import Impairments
from tests.test_clean import pipeline


def synth(sensor, i, true_ms, offset_ms, rnd, stype=SensorType.EO):
    lat = 15 + rnd.uniform(0, 200)                       # network: 15 ms floor + up to 200 ms jitter
    return Measurement(msg_id=f"{sensor}{i}", sensor_id=sensor, sensor_type=stype, kind=MeasKind.DETECTION_2D,
                       t_event_ms=int(true_ms + offset_ms), t_ingest_ms=int(true_ms + lat),
                       sensor_lat=30.0, sensor_lon=75.0, sensor_alt_m=0.0)


def test_estimator_recovers_injected_offsets_and_leaves_healthy_sensor_alone():
    rnd, est = random.Random(5), ClockSkewEstimator()
    errs, healthy_changed = [], 0
    for i in range(400):
        t = 1_000_000 + i * 200
        for sid, off in (("EO-A", 5000.0), ("EO-B", -2000.0), ("EO-OK", 0.0)):
            m = synth(sid, i, t, off, rnd)
            out = est.apply(m)
            if sid == "EO-OK":
                healthy_changed += out.t_event_ms != m.t_event_ms
            elif i >= 20:                                 # after warm-up
                errs.append(abs(out.t_event_ms - t))      # corrected time vs TRUE time
    assert healthy_changed == 0                           # within dead band -> untouched
    assert max(errs) <= 100                               # corrected event times within 100 ms of truth
    assert abs(est.estimates["EO-A"] - 5000) < 100 and abs(est.estimates["EO-B"] + 2000) < 100


def test_mavlink_is_excluded():
    est = ClockSkewEstimator()
    m = synth("MAV-LINK-01", 1, 1_000_000, 5000.0, random.Random(1), stype=SensorType.MAVLINK)
    assert est.apply(m) is m and "MAV-LINK-01" not in est.estimates


def _skewed(eo_s, radar_s=0.0):
    sc = scenarios.get("demo", 4)
    sensors = scenarios.default_sensor_suite(eo_clock_offset_s=eo_s)
    sensors[0].clock_offset_s = radar_s                   # RDR-01
    return dataclasses.replace(sc, sensors=sensors)


def test_slow_camera_clock_would_be_late_without_correction_and_is_fixed_with_it():
    # EO clock 2 s behind: events look 2 s old. Scenarios are stateful/single-use -> build one per run.
    _, _, late_off, _ = pipeline(_skewed(-2.0), 4, Impairments(), estimate_skew=False)
    _, clean_on, late_on, st = pipeline(_skewed(-2.0), 4, Impairments(), estimate_skew=True)
    eo_late_off = sum(m.sensor_id == "EO-01" for m in late_off)
    eo_late_on = sum(m.sensor_id == "EO-01" for m in late_on)
    assert eo_late_off > 500                              # the problem Step 2a could not solve
    assert eo_late_on <= 5                                # only the warm-up messages
    assert abs(st["clock_offset_est_ms"]["EO-01"] + 2000) < 100
    ts = [m.t_event_ms for m in clean_on]
    assert ts == sorted(ts)


def test_two_skewed_sensors_are_aligned_and_applied_offsets_match_truth():
    sc = _skewed(eo_s=-3.0, radar_s=1.2)
    canon, clean, late, st = pipeline(sc, 4, Impairments())
    est = st["clock_offset_est_ms"]
    assert abs(est["EO-01"] + 3000) < 100 and abs(est["RDR-01"] - 1200) < 100
    for sid, true_off in (("EO-01", -3000.0), ("RDR-01", 1200.0)):
        applied = [m.clock_offset_ms for m in clean if m.sensor_id == sid][20:]
        assert applied and all(abs(a - true_off) < 100 for a in applied)     # truth-based
    assert all(m.clock_offset_ms is None for m in clean if m.sensor_id in ("RF-01", "CUAS-01", "MAV-LINK-01"))
    assert len(late) <= 0.01 * len(canon)                 # healthy + skewed all end up on time
    ts = [m.t_event_ms for m in clean]
    assert ts == sorted(ts)
