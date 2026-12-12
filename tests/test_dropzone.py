"""N2 harness + N3 physics baseline (unit tests on synthetic tracks; the full seeded-dataset run is `bsp.cli dropzone`)."""
import math

import pytest

from bsp.dataset import FEATURE_COLS, KEY_COLS
from bsp.dropzone import physics
from bsp.dropzone.evaluate import Dataset, Estimate, ballistic_landing, evaluate, split_of
from bsp.dropzone.physics import PhysicsParams, PhysicsPredictor

P = PhysicsParams(slow_leg_m=100.0, require_inbound=False)


def row(t_s, n, speed, e=0.0, u=40.0, heading=0.0, age=60.0):
    return {"seed": 0, "track_id": 1, "t_ms": int(t_s * 1000), "e_m": e, "n_m": n, "u_m": u,
            "vel_e": speed * math.sin(math.radians(heading)), "vel_n": speed * math.cos(math.radians(heading)),
            "vel_u": 0.0, "speed_mps": speed, "heading_deg": heading, "pos_sigma_m": 5.0, "age_s": age, "n_updates": 50,
            "time_since_update_s": 0.0, "n_sensor_types": 1, "sensors": "radar", "d_speed_5s": 0.0, "d_alt_10s": 0.0,
            "speed_min_30s": speed, "dist_to_nearest_hotspot_m": 0.0, "hotspot_bearing_rel_deg": 0.0}


def test_ballistic_landing_matches_closed_form_and_wind_shifts_it():
    h = 45.9
    T = math.sqrt(2 * h / 9.81)
    e, n = ballistic_landing(10.0, 20.0, h, 3.0, 4.0)
    assert (e, n) == pytest.approx((10 + 3 * T, 20 + 4 * T))
    e2, n2 = ballistic_landing(10.0, 20.0, h, 3.0, 4.0, wind=(5.0, -2.0))
    assert (e2 - e, n2 - n) == pytest.approx((5 * T, -2 * T))
    assert ballistic_landing(1.0, 2.0, 0.0, 9.0, 9.0) == (1.0, 2.0)          # zero height: no fall


def _feed(pred, rows):
    return [pred.update(r) for r in rows]


def test_alert_fires_only_after_a_sustained_slowdown_and_extrapolates_along_heading():
    pred = PhysicsPredictor(PhysicsParams(v_slow_mps=5.0, v_fast_mps=12.0, drop_min_mps=6.0, slow_leg_m=100.0, require_inbound=False))
    cruise = [row(t, 1000 + 15 * t, 15.0) for t in range(0, 30)]
    creep = [row(30 + k, 1450 + 3 * k, 3.0) for k in range(0, 12)]
    out = _feed(pred, cruise + creep)
    assert all(o is None for o in out[:30])                                   # cruising: no alert
    alerted = [o for o in out[30:] if o is not None]
    assert alerted and out[-1] is not None and out[-1].alerting
    last = creep[-1]
    # onset is a few rows in; remaining leg shrinks as the drone creeps; landing lies NORTH of the current position
    assert out[-1].landing_n > last["n_m"] and abs(out[-1].landing_e) < 1.0
    assert out[-1].landing_n - last["n_m"] < 100.0
    assert out[-1].t_release_ms > last["t_ms"]


def test_no_alert_for_constant_speed_or_when_south_of_the_buffer_or_when_too_high():
    for rows in ([row(t, 1000 + 15 * t, 15.0) for t in range(60)],
                 [row(t, 100 + (15 if t < 30 else 3) * t, 15.0 if t < 30 else 3.0) for t in range(60)],       # n < n_min
                 [row(t, 1000 + 15 * t, 15.0 if t < 30 else 3.0, u=200.0) for t in range(60)]):               # too high
        assert all(o is None for o in _feed(PhysicsPredictor(P), rows))


def test_alert_ends_when_the_drone_resumes_cruise():
    pred = PhysicsPredictor(PhysicsParams(v_slow_mps=5.0, v_fast_mps=12.0, drop_min_mps=6.0, slow_leg_m=100.0, require_inbound=False))
    rows = [row(t, 1000 + 15 * t, 15.0) for t in range(30)] + [row(30 + k, 1450 + 3 * k, 3.0) for k in range(8)] + \
           [row(38 + k, 1474 + 20 * k, 20.0) for k in range(6)]
    out = _feed(pred, rows)
    assert any(o is not None for o in out[30:38]) and out[-1] is None


def test_known_wind_shifts_the_estimate_unknown_wind_does_not():
    rows = [row(t, 1000 + 15 * t, 15.0) for t in range(30)] + [row(30 + k, 1450 + 3 * k, 3.0) for k in range(10)]
    p = PhysicsParams(v_slow_mps=5.0, v_fast_mps=12.0, drop_min_mps=6.0, slow_leg_m=100.0, require_inbound=False)
    a = _feed(PhysicsPredictor(p), rows)[-1]
    b = _feed(PhysicsPredictor(p, wind_hat=(8.0, 0.0)), rows)[-1]
    assert b.landing_e - a.landing_e == pytest.approx(8.0 * math.sqrt(2 * 40.0 / 9.81), rel=1e-6)
    assert b.landing_n == pytest.approx(a.landing_n)


def test_split_by_seed_is_deterministic_and_about_30_percent():
    assert [split_of(s) for s in (0, 6, 7, 8, 9, 10, 17)] == ["train", "train", "test", "test", "test", "train", "test"]
    assert sum(split_of(s) == "test" for s in range(1000)) == 300


def _tiny_dataset(tmp_rows, drops, meta):
    d = object.__new__(Dataset)
    d.rows_by_seed, d.drop_by_seed, d.meta = tmp_rows, drops, meta
    return d


def test_harness_scores_a_cheating_predictor_as_perfect_and_predictors_never_see_labels():
    land = (500.0, 2000.0)
    rows = []
    for t in range(0, 100):
        r = row(t, 1500 + 5 * t, 5.0)
        r.update({"label_actor_id": "hostile_1", "label_actor_type": "hostile_drone", "label_dropped_already": False})
        rows.append(r)
    drops = {0: {"seed": 0, "t_ms": 90_000, "landing_e": land[0], "landing_n": land[1], "release_e": 480.0, "release_n": 1990.0}}
    meta = {0: {"drop_kind": "hotspot", "wind_e": 0.0, "wind_n": 0.0, "mimic": False}}
    d = _tiny_dataset({0: rows}, drops, meta)
    seen = []

    class Cheat:
        def update(self, r):
            seen.append(set(r))
            return Estimate(True, land[0], land[1]) if r["t_ms"] >= 40_000 else None

    res = evaluate(lambda wind: Cheat(), d, [0])
    assert all(k.startswith("label_") is False for s in seen for k in s)
    assert set(seen[0]) == set(KEY_COLS) | set(FEATURE_COLS)
    assert res["warned_before_release"] == 1.0 and res["lead_time_s"]["median"] == 50.0
    assert res["landing_error_at_first_alert"]["all"]["median"] == 0.0
    assert res["landing_error_before_release"]["T-10s"]["all"]["hit<25m"] == 1.0
    assert res["false_alert_track_share"]["dropper_after_release"]["alerted"] == 0


def test_harness_counts_false_alerts_by_what_the_track_really_is():
    rows = []
    for tid, (aid, atype) in enumerate([("bird_1", "bird"), ("friendly_1", "friendly_drone"), (None, "none")], start=1):
        for t in range(10):
            r = row(t, 100 + t, 5.0)
            r.update({"track_id": tid, "label_actor_id": aid, "label_actor_type": atype, "label_dropped_already": False})
            rows.append(r)

    class Always:
        def update(self, r):
            return Estimate(True, 0.0, 0.0)

    d = _tiny_dataset({0: rows}, {}, {0: {"drop_kind": "none", "wind_e": 0.0, "wind_n": 0.0, "mimic": False}})
    fa = evaluate(lambda wind: Always(), d, [0])["false_alert_track_share"]
    assert fa["bird"]["share"] == fa["friendly"]["share"] == fa["ghost"]["share"] == 1.0


def test_shipped_params_are_plain_json_with_a_stable_digest():
    p = physics.load_params()
    assert p.slow_leg_m > 0 and len(p.digest()) == 12 and p.digest() == physics.load_params().digest()


INBOUND = PhysicsParams(v_slow_mps=5.0, v_fast_mps=12.0, drop_min_mps=6.0, slow_leg_m=100.0)     # require_inbound defaults to True


def _approach(n0, vn_sign=1, secs=70):
    """Fast leg then a creep, starting at northing n0; vn_sign=-1 flies south."""
    fast = [row(t, n0 + vn_sign * 15 * t, 15.0, heading=0.0 if vn_sign > 0 else 180.0) for t in range(secs)]
    nl = fast[-1]["n_m"]
    creep = [row(secs + k, nl + vn_sign * 3 * k, 3.0, heading=0.0 if vn_sign > 0 else 180.0) for k in range(10)]
    return fast + creep


def test_inbound_rule_alerts_a_track_that_came_from_the_south():
    out = _feed(PhysicsPredictor(INBOUND), _approach(-500.0))
    assert out[-1] is not None and out[-1].alerting


def test_inbound_rule_ignores_a_track_never_seen_south_of_the_border():
    assert all(o is None for o in _feed(PhysicsPredictor(INBOUND), _approach(700.0)))      # same kinematics, born north


def test_inbound_rule_ignores_a_southbound_track_even_if_it_was_seen_south():
    south = [row(t, 3000 - 15 * t, 15.0, heading=180.0) for t in range(70)]
    south = [dict(r, vel_n=-15.0) for r in south]
    south += [dict(row(70 + k, 3000 - 15 * 70 - 3 * k, 3.0, heading=180.0), vel_n=-3.0) for k in range(10)]
    first = [row(-t, -200 - t, 15.0) for t in range(1, 2)]       # one early row south of the border (min_n < -30)
    assert all(o is None for o in _feed(PhysicsPredictor(INBOUND), first + south))
