import dataclasses
import random

from bsp import config
from bsp.bus import MemoryBus
from bsp.clean.stream import Cleaner, StreamCleaner
from bsp.gateway.gateway import Gateway
from bsp.schema import MeasKind, Measurement, SensorType
from bsp.sim import scenarios
from bsp.sim.runner import Impairments, Simulation, publish


def meas(i, t, ingest=None):
    return Measurement(msg_id=f"m{i}", sensor_id="S", sensor_type=SensorType.RADAR, kind=MeasKind.RANGE_AZ_EL,
                       t_event_ms=t, t_ingest_ms=t + 20 if ingest is None else ingest,
                       sensor_lat=30.0, sensor_lon=75.0, sensor_alt_m=0.0)


def run_stream(c, ms):
    out, late = [], []
    for m in ms:
        o, l = c.push(m)
        out += o
        late += l
    return out + c.flush(), late


def pipeline(scenario, seed, imp, lateness_ms=500, estimate_skew=True):
    bus = MemoryBus()
    publish(Simulation(scenario, seed=seed, impairments=imp), bus)
    Gateway(bus).run()
    canon = [Measurement.model_validate_json(v) for _, _, v in bus.subscribe([config.TOPIC_CANONICAL], "probe")]
    stats = Cleaner(bus, lateness_ms, estimate_skew=estimate_skew).run()
    get = lambda t: [Measurement.model_validate_json(v) for _, _, v in bus.subscribe([t], "probe2")]  # noqa: E731
    return canon, get(config.TOPIC_CLEAN), get(config.TOPIC_LATE), stats


def test_memorybus_preserves_global_publish_order_across_topics():
    bus = MemoryBus()
    for topic, v in [("a", b"1"), ("b", b"2"), ("a", b"3"), ("b", b"4")]:
        bus.publish(topic, None, v)
    assert [v for _, _, v in bus.subscribe(["a", "b"], "g")] == [b"1", b"2", b"3", b"4"]


def test_dedupe_by_msg_id():
    out, late = run_stream(StreamCleaner(), [meas(1, 1000), meas(1, 1000), meas(2, 1100)])
    assert [m.msg_id for m in out] == ["m1", "m2"] and not late


def test_reorders_within_allowed_lateness():
    ms = [meas(i, 1000 + i * 100) for i in range(50)]
    shuffled = ms[:]
    # swap neighbours up to 3 apart (<= 300 ms disorder < 500 ms lateness)
    rnd = random.Random(1)
    for i in range(0, 46, 4):
        j = i + rnd.randint(1, 3)
        shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
    out, late = run_stream(StreamCleaner(allowed_lateness_ms=500), shuffled)
    assert [m.msg_id for m in out] == [m.msg_id for m in ms] and not late


def test_beyond_watermark_is_routed_to_late_not_lost():
    c = StreamCleaner(allowed_lateness_ms=200)
    ms = [meas(1, 1000), meas(2, 2000), meas(3, 1200)]   # #3 is 800 ms behind the stream
    out, late = run_stream(c, ms)
    assert [m.msg_id for m in late] == ["m3"]
    assert [m.msg_id for m in out] == ["m1", "m2"]
    assert c.stats["in"] == c.stats["out"] + c.stats["late"] + c.stats["duplicate"]


def test_demo_with_default_impairments_is_unique_ordered_and_lossless():
    canon, clean, late, st = pipeline(scenarios.get("demo", 4), 4, Impairments())
    ids_in = [m.msg_id for m in canon]
    assert len({m.msg_id for m in clean}) == len(clean)                       # unique
    ts = [m.t_event_ms for m in clean]
    assert ts == sorted(ts)                                                   # event-time ordered
    assert st["duplicate"] == len(ids_in) - len(set(ids_in)) > 0              # removed exactly the dups
    assert {m.msg_id for m in clean} | {m.msg_id for m in late} == set(ids_in)  # nothing lost
    assert len(late) == 0                                                     # 500 ms covers 200 ms jitter


def test_input_really_was_disordered_and_cleaner_fixed_it():
    canon, clean, _, _ = pipeline(scenarios.get("demo", 4), 4, Impairments())
    inversions = sum(1 for a, b in zip(canon, canon[1:]) if b.t_event_ms < a.t_event_ms)
    assert inversions > 50                                                    # jitter really reordered input
    assert all(b.t_event_ms >= a.t_event_ms for a, b in zip(clean, clean[1:]))


def test_fast_sensor_clock_does_not_make_healthy_sensors_late():
    sc = scenarios.get("demo", 4)
    sc = dataclasses.replace(sc, sensors=scenarios.default_sensor_suite(eo_clock_offset_s=5.0))
    canon, clean, late, st = pipeline(sc, 4, Impairments(), estimate_skew=False)   # guard = fallback
    assert st["future_stamped"] > 0                                           # EO detected as future-stamped
    assert not [m for m in late if m.sensor_id != "EO-01"]                    # healthy sensors untouched
    ts = [m.t_event_ms for m in clean]
    assert ts == sorted(ts)
    assert len({m.msg_id for m in clean} | {m.msg_id for m in late}) == len({m.msg_id for m in canon})
