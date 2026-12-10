import itertools
import math

import numpy as np
import pytest

from bsp import config, geo
from bsp.fusion.assign import BIG, assign
from bsp.fusion.models import build_model, init_state
from bsp.fusion.tracker import Tracker
from bsp.schema import MeasKind, Measurement, SensorType

S = config.settings
RDR = (0.0, 3000.0, 20.0)
CUAS = (1500.0, 2500.0, 10.0)
RF = (-2500.0, 2000.0, 5.0)


def _pose(enu):
    return geo.enu_to_lla(*enu, S.origin_lat, S.origin_lon, 0.0)


def _base(i, t_ms, stype, kind, enu, sid):
    lat, lon, alt = _pose(enu)
    return dict(msg_id=f"{sid}-{i}-{t_ms}", sensor_id=sid, sensor_type=stype, kind=kind, t_event_ms=t_ms,
                t_ingest_ms=t_ms + 20, sensor_lat=lat, sensor_lon=lon, sensor_alt_m=alt)


def radar_plot(i, t_ms, tgt, vel, rng, noisy=True, enu=RDR):
    d = np.array(tgt) - np.array(enu)
    az, el, r = geo.az_el_range(*d)
    n = (lambda s: rng.normal(0, s)) if noisy else (lambda s: 0.0)
    u = d / np.linalg.norm(d)
    return Measurement(**_base(i, t_ms, SensorType.RADAR, MeasKind.RANGE_AZ_EL, enu, "RDR-01"),
                       range_m=r + n(15), azimuth_deg=(az + n(0.5)) % 360, elevation_deg=el + n(1.0),
                       sigma_range_m=15.0, sigma_az_deg=0.5, sigma_el_deg=1.0,
                       radial_speed_mps=float(np.dot(vel, u)) + n(0.5))


def bearing(i, t_ms, tgt, enu, sid, stype, kind, sig_az, rng, rng_m=None):
    d = np.array(tgt) - np.array(enu)
    az, el, r = geo.az_el_range(*d)
    kw = dict(azimuth_deg=(az + rng.normal(0, sig_az)) % 360, sigma_az_deg=sig_az)
    if rng_m:
        kw.update(range_m=r + rng.normal(0, 60), sigma_range_m=60.0)
    return Measurement(**_base(i, t_ms, stype, kind, enu, sid), **kw)


# -- models ------------------------------------------------------------------------------------------------------
def _num_jac(model, x, eps=1e-4):
    h0, _ = model.fn(x)
    J = np.zeros((len(h0), 6))
    for k in range(6):
        xp = x.copy()
        xp[k] += eps
        J[:, k] = (model.fn(xp)[0] - h0) / eps
    return J


def test_measurement_jacobians_match_numerical_derivatives():
    rng = np.random.default_rng(0)
    tgt, vel = (800.0, 1200.0, 60.0), (10.0, -5.0, 1.0)
    x = np.array([*tgt, *vel])
    ms = [radar_plot(1, 1000, tgt, vel, rng),
          bearing(2, 1000, tgt, RF, "RF-01", SensorType.RF, MeasKind.BEARING_ONLY, 3.0, rng),
          bearing(3, 1000, tgt, CUAS, "CUAS-01", SensorType.CUAS, MeasKind.ALERT, 2.0, rng, rng_m=True)]
    for m in ms:
        md = build_model(m)
        _, H = md.fn(x)
        assert np.allclose(H, _num_jac(md, x), rtol=1e-3, atol=1e-6), m.kind


def test_radar_init_state_matches_target_position_and_doppler():
    rng = np.random.default_rng(1)
    tgt, vel = (500.0, 1500.0, 40.0), (12.0, 8.0, 0.0)
    m = radar_plot(1, 1000, tgt, vel, rng, noisy=False)
    x, P = init_state(m, build_model(m))
    assert np.allclose(x[:3], tgt, atol=1.0)
    u = (np.array(tgt) - np.array(RDR))
    u /= np.linalg.norm(u)
    assert float(x[3:6] @ u) == pytest.approx(float(np.dot(vel, u)), abs=0.01)   # radial speed seeded from Doppler


def test_bearing_only_cannot_initiate():
    m = bearing(1, 1000, (800, 1200, 50), RF, "RF-01", SensorType.RF, MeasKind.BEARING_ONLY, 3.0, np.random.default_rng(0))
    assert init_state(m, build_model(m)) is None


# -- assignment ---------------------------------------------------------------------------------------------------
def test_hungarian_matches_brute_force():
    rng = np.random.default_rng(3)
    for _ in range(100):
        n, m = rng.integers(1, 5), rng.integers(1, 5)
        c = rng.uniform(0, 10, (n, m))
        c[rng.random((n, m)) < 0.3] = BIG
        got = assign(c)
        best = None
        for perm in itertools.product(*[[-1] + [j for j in range(m) if c[i, j] < BIG] for i in range(n)]):
            cols = [p for p in perm if p >= 0]
            if len(cols) != len(set(cols)):
                continue
            key = (-len(cols), sum(c[i, p] for i, p in enumerate(perm) if p >= 0))
            best = key if best is None or key < best else best
        assert len(got) == -best[0] and sum(c[i, j] for i, j in got) == pytest.approx(best[1])


# -- tracker behaviour ----------------------------------------------------------------------------------------------
def run_tracker(ms, **kw):
    tr = Tracker(**kw)
    out = []
    for m in sorted(ms, key=lambda m: m.t_event_ms):
        out += tr.push(m)
    out += tr.flush()
    return tr, out


def test_ekf_tracks_a_constant_velocity_target_accurately():
    rng = np.random.default_rng(5)
    vel = np.array([-15.0, 10.0, 0.0])
    ms = [radar_plot(k, 1_000_000 + k * 1000, np.array([800.0, 500.0, 60.0]) + vel * k, vel, rng) for k in range(40)]
    _, out = run_tracker(ms)
    last = out[-1]
    truth_t = (last.t_ms - 1_000_000) / 1000.0
    exp = np.array([800.0, 500.0, 60.0]) + vel * truth_t
    got = np.array(geo.lla_to_enu(last.lat, last.lon, last.alt_m, S.origin_lat, S.origin_lon, 0.0))
    assert np.linalg.norm(got - exp) < 40.0
    assert np.linalg.norm([last.vel_e_mps - vel[0], last.vel_n_mps - vel[1]]) < 3.0


def test_pure_clutter_never_produces_a_confirmed_track():
    rng = np.random.default_rng(7)
    ms = []
    for k in range(120):
        for j in range(rng.poisson(0.5)):
            az, el, r = rng.uniform(0, 360), rng.uniform(0.5, 10), rng.uniform(500, 8000)
            enu = np.array(RDR) + np.array(geo.polar_to_enu(az, el, r))
            ms.append(radar_plot(k * 10 + j, 1_000_000 + k * 1000, enu, (0, 0, 0), rng, noisy=False))
    tr, out = run_tracker(ms)
    assert not out and tr.stats["confirmed"] == 0 and tr.stats["tentative_dropped"] > 0


def test_two_separated_targets_keep_their_own_ids():
    rng = np.random.default_rng(9)
    va, vb = np.array([10.0, 5.0, 0.0]), np.array([-12.0, 6.0, 0.0])
    ms = []
    for k in range(40):
        t = 1_000_000 + k * 1000
        ms += [radar_plot(k * 2, t, np.array([-1500.0, 800.0, 50.0]) + va * k, va, rng),
               radar_plot(k * 2 + 1, t, np.array([1500.0, 900.0, 40.0]) + vb * k, vb, rng)]
    tr, out = run_tracker(ms)
    ids = {s.track_id for s in out}
    assert len(ids) == 2 and tr.stats["merged"] == 0
    by_t = {}
    for s in out:
        by_t.setdefault(s.t_ms, []).append(s)
    assert all(len(v) == 2 for v in by_t.values())


def test_bearing_only_measurements_alone_start_no_tracks_but_can_hold_one():
    rng = np.random.default_rng(11)
    ms = [bearing(k, 1_000_000 + k * 500, (-300, 2400, 40), RF, "RF-01", SensorType.RF, MeasKind.BEARING_ONLY, 3.0, rng)
          for k in range(60)]
    tr, out = run_tracker(ms)
    assert tr.stats["tracks_started"] == 0 and not out and tr.stats["unassociated_bearing_only"] == 60


def test_ranged_cuas_alert_acquires_and_rf_refines_without_altitude_blowup():
    """hostile_2-like target seen ONLY by RF bearings + C-UAS alerts: acquired from a ranged alert, held by RF."""
    rng = np.random.default_rng(13)
    vel = np.array([-5.0, 14.0, 0.0])
    ms = []
    for k in range(150):
        t = 1_000_000 + k * 500
        p = np.array([1700.0, -1700.0, 45.0]) + vel * (k * 0.5)
        ms.append(bearing(k, t, p, RF, "RF-01", SensorType.RF, MeasKind.BEARING_ONLY, 3.0, rng))
        if k % 4 == 0:
            ms.append(bearing(10_000 + k, t, p, CUAS, "CUAS-01", SensorType.CUAS, MeasKind.ALERT, 2.0, rng, rng_m=True))
    errs = {}
    for label, prior in (("with_prior", (40.0, 60.0)), ("no_prior", None)):
        tr, out = run_tracker(ms, alt_prior=prior)
        assert tr.stats["confirmed"] >= 1
        last = out[-1]
        t_s = (last.t_ms - 1_000_000) / 1000.0
        exp = np.array([1700.0, -1700.0, 45.0]) + vel * t_s
        got = np.array(geo.lla_to_enu(last.lat, last.lon, last.alt_m, S.origin_lat, S.origin_lon, 0.0))
        errs[label] = (np.linalg.norm((got - exp)[:2]), abs((got - exp)[2]))
    assert errs["with_prior"][0] < 200.0              # horizontal fix holds
    assert errs["with_prior"][1] < 100.0              # altitude bounded by the (documented) low-altitude prior
    assert errs["with_prior"][1] <= errs["no_prior"][1] + 1e-6


def test_self_report_binds_to_its_platform_and_starts_an_exact_track():
    pos = (0.0, 1500.0, 80.0)
    lat, lon, alt = _pose(pos)
    ms = []
    for k in range(10):
        t = 1_000_000 + k * 1000
        x = pos[0] + 12.0 * k
        la, lo, al = geo.enu_to_lla(x, pos[1], pos[2], S.origin_lat, S.origin_lon, 0.0)
        ms.append(Measurement(**_base(k, t, SensorType.MAVLINK, MeasKind.SELF_REPORT, (0, 0, 0), "MAV-LINK-01"),
                              platform_id="friendly_1", lat=la, lon=lo, alt_m=al, vel_e_mps=12.0, vel_n_mps=0.0, vel_u_mps=0.0))
    tr, out = run_tracker(ms)
    assert out and {s.platform_id for s in out} == {"friendly_1"} and len({s.track_id for s in out}) == 1
    assert out[-1].pos_sigma_m < 5.0
