from bsp.clean.radar_gate import RadarGate
from bsp.schema import MeasKind, Measurement, SensorType


def plot(i, t_s, rng, az=90.0, el=5.0, sensor="RDR-01"):
    return Measurement(msg_id=f"p{i}", sensor_id=sensor, sensor_type=SensorType.RADAR, kind=MeasKind.RANGE_AZ_EL,
                       t_event_ms=int(t_s * 1000), t_ingest_ms=int(t_s * 1000) + 20, sensor_lat=30.0,
                       sensor_lon=75.0, sensor_alt_m=20.0, range_m=rng, azimuth_deg=az, elevation_deg=el,
                       sigma_range_m=15.0, sigma_az_deg=0.5, sigma_el_deg=1.0)


def run(g, ms):
    acc, rej = [], []
    for m in ms:
        a, r = g.push(m)
        acc += a
        rej += r
    a, r = g.flush()
    return acc + a, rej + r


def ids(ms):
    return {m.msg_id for m in ms}


def test_persistent_track_is_kept():
    track = [plot(i, i, 3000 + 20 * i) for i in range(8)]           # 20 m/s radial, one plot per scan
    acc, rej = run(RadarGate(), track)
    assert ids(acc) == ids(track) and not rej


def test_isolated_clutter_is_rejected():
    track = [plot(i, i, 3000 + 20 * i) for i in range(8)]
    clutter = plot(99, 3.0, 6500, az=250.0, el=8.0)                  # same scan, nowhere near the track
    acc, rej = run(RadarGate(), track + [clutter])
    assert ids(rej) == {"p99"} and ids(acc) == ids(track)


def test_range_outlier_inside_a_track_is_rejected():
    track = [plot(i, i, 3000 + 20 * i) for i in range(8)]
    track[4] = plot(4, 4, 3000 + 20 * 4 + 600)                       # +600 m multipath return
    acc, rej = run(RadarGate(), track)
    assert ids(rej) == {"p4"} and ids(acc) == ids(track) - {"p4"}


def test_missed_detection_gap_does_not_break_the_track():
    track = [plot(i, i, 3000 + 20 * i) for i in (0, 1, 2, 4, 5, 6)]  # scan 3 missed
    acc, rej = run(RadarGate(), track)
    assert ids(acc) == ids(track) and not rej


def test_support_must_come_from_the_same_radar():
    a = plot(1, 1.0, 3000, sensor="RDR-01")
    b = plot(2, 2.0, 3010, sensor="RDR-02")
    acc, rej = run(RadarGate(), [a, b])
    assert ids(rej) == {"p1", "p2"}


def test_non_radar_measurements_pass_through_immediately():
    m = Measurement(msg_id="rf1", sensor_id="RF-01", sensor_type=SensorType.RF, kind=MeasKind.BEARING_ONLY,
                    t_event_ms=1000, t_ingest_ms=1020, sensor_lat=30.0, sensor_lon=75.0, sensor_alt_m=5.0,
                    azimuth_deg=10.0)
    acc, rej = RadarGate().push(m)
    assert acc == [m] and not rej


def test_decisions_wait_for_lookahead():
    g = RadarGate(lookahead_ms=1500)
    a, r = g.push(plot(1, 1.0, 3000))
    assert not a and not r                                            # undecided: no later data yet
    a, r = g.push(plot(2, 2.0, 3020))
    assert not a and not r                                            # only 1.0 s of lookahead so far
    a, r = g.push(plot(3, 3.0, 3040))
    assert ids(a) == {"p1"}                                           # stream at 3.0 s >= 1.0 s + 1.5 s... decided


def test_gate_scored_against_simulator_truth():
    """Truth-based: the gate never sees truth; the labeller (bsp/eval) scores it afterwards."""
    import collections
    import json
    from bsp import config
    from bsp.bus import MemoryBus
    from bsp.clean.stream import Cleaner
    from bsp.eval.labels import label_radar_plots
    from bsp.gateway.gateway import Gateway
    from bsp.sim import scenarios
    from bsp.sim.runner import Simulation, publish

    tab = collections.Counter()
    for seed in (0, 1, 2):
        bus = MemoryBus()
        publish(Simulation(scenarios.get("demo", seed), seed=seed), bus)
        Gateway(bus).run()
        Cleaner(bus).run()
        clean = [Measurement.model_validate_json(v) for _, _, v in bus.subscribe([config.TOPIC_CLEAN], "p")]
        truth = [json.loads(v) for _, _, v in bus.subscribe([config.TOPIC_TRUTH], "t")]
        radar = [m for m in clean if m.kind == MeasKind.RANGE_AZ_EL]
        g, kept = RadarGate(), set()
        for m in clean:
            kept |= ids(g.push(m)[0])
        kept |= ids(g.flush()[0])
        for lab, m in zip(label_radar_plots(radar, truth, None), radar):
            tab[(lab, m.msg_id in kept)] += 1

    def frac(lab, keep):
        n = tab[(lab, True)] + tab[(lab, False)]
        assert n > 0, lab
        return tab[(lab, keep)] / n

    assert frac("target", True) >= 0.97           # real plots survive
    assert frac("false_alarm", False) >= 0.99     # clutter removed
    assert frac("range_outlier", False) >= 0.95   # multipath/bad returns removed
