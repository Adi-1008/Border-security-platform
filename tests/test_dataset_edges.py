"""N1 (mixture scenario + dataset generator) and N1a (edge-case scenarios)."""
import collections
import json
import math

import pyarrow.parquet as pq
import pytest

from bsp.archiver.sinks import LocalSink
from bsp.dataset import FEATURE_COLS, KEY_COLS, generate
from bsp.eval.track_eval import evaluate_tracks
from bsp.lake import Lake
from bsp.pipeline import run_local
from bsp.sim import scenarios
from bsp.sim.hotspots import HOTSPOTS, HOTSPOT_SIGMA_M


def test_demo_is_unchanged_and_has_no_meta():
    sc = scenarios.get("demo", 0)
    assert sc.meta == {} and sc.name == "demo" and len(sc.sensors) == 5 and sc.duration_s == 360.0
    assert [a.actor_id for a in sc.actors] == ["friendly_1", "hostile_1", "hostile_2", "bird_1", "bird_2", "bird_3"]


def test_random_incursion_is_deterministic_per_seed():
    a, b = scenarios.random_incursion(11), scenarios.random_incursion(11)
    assert a.meta == b.meta and a.wind == b.wind
    assert [(w.x, w.y, w.z, w.speed, w.drop) for w in a.actors[1].wps] == [(w.x, w.y, w.z, w.speed, w.drop) for w in b.actors[1].wps]


def test_mixture_proportions_and_geometry():
    metas = [scenarios.random_incursion(s).meta for s in range(1000, 2200)]
    kinds = collections.Counter(m["drop_kind"] for m in metas)
    n = len(metas)
    assert kinds["hotspot"] / n == pytest.approx(0.55, abs=0.05)
    assert kinds["offhotspot"] / n == pytest.approx(0.25, abs=0.05)
    assert kinds["none"] / n == pytest.approx(0.20, abs=0.05)
    hs = [m for m in metas if m["drop_kind"] == "hotspot"]
    d = [math.dist((m["target_x"], m["target_y"]), HOTSPOTS[m["hotspot_idx"]]) for m in hs]
    assert sum(x < 3 * HOTSPOT_SIGMA_M for x in d) / len(d) > 0.95      # clustered around the hotspot they claim
    speeds = [math.hypot(m["wind_e"], m["wind_n"]) for m in metas]
    assert max(speeds) > 8 and min(speeds) < 1.5                          # wind actually varies
    off = [m for m in metas if m["drop_kind"] == "offhotspot"]
    far = [min(math.dist((m["target_x"], m["target_y"]), h) for h in HOTSPOTS) > 2 * HOTSPOT_SIGMA_M for m in off]
    assert sum(far) / len(far) > 0.5                                      # off-hotspot drops mostly really are off


def test_non_droppers_never_release_and_droppers_do():
    for s in range(30):
        sc = scenarios.random_incursion(s)
        hostile = sc.actors[1]
        if sc.meta["drop_kind"] == "none":
            assert not hostile.payload and not any(w.drop for w in hostile.wps)
        else:
            assert hostile.payload and sum(w.drop for w in hostile.wps) == 1


def test_dataset_generator_columns_labels_and_no_truth_leak(tmp_path):
    out = tmp_path / "ds"
    m = generate([0, 1], str(out), "random", workers=1)
    assert not m["errors"] and m["n_seeds"] == 2 and m["n_track_rows"] > 500
    rows = pq.read_table(out / "track_rows.parquet").to_pylist()
    cols = set(rows[0])
    assert set(KEY_COLS) | set(FEATURE_COLS) <= cols
    extra = cols - set(KEY_COLS) - set(FEATURE_COLS)
    assert extra and all(c.startswith("label_") for c in extra)          # every truth-derived column is label_*
    assert {r["seed"] for r in rows} == {0, 1}
    drops = pq.read_table(out / "drop_events.parquet").to_pylist()
    assert len(drops) == sum(1 for s in (0, 1) if scenarios.random_incursion(s).meta["drop_kind"] != "none")
    for d in drops:
        assert math.dist((d["release_e"], d["release_n"]), (d["landing_e"], d["landing_n"])) < 80   # small drift, no drag
    for r in rows:   # time_to_drop is only ever set for rows BEFORE the release
        if r["label_time_to_drop_s"] is not None:
            assert r["label_time_to_drop_s"] > 0 and r["label_dropped_already"] is False
    assert (out / "dataset_card.md").read_text(encoding="utf-8").count("SYNTHETIC") >= 1
    assert json.loads((out / "manifest.json").read_text())["realised_drop_kind"]


def _score(name, seed=0):
    import tempfile
    sink = LocalSink(tempfile.mkdtemp())
    run_local(sink, scenario=name, seed=seed)
    lake = Lake(sink)
    return evaluate_tracks(lake.pylist("tracks"), lake.pylist("truth"))["per_actor"]["hostile_1"], lake


def test_edge_tethered_drone_is_tracked_as_a_stationary_target():
    h, _ = _score("edge_tethered")
    assert h["completeness"] > 0.9 and h["n_track_ids"] == 1 and h["id_switches"] == 0


def test_edge_long_loiter_keeps_one_track_id():
    sc = scenarios.edge_long_loiter(0, duration_s=600.0)         # shortened for test time; default scenario is 20 min
    assert scenarios.edge_long_loiter(0).duration_s == 1200.0
    import tempfile
    from bsp.pipeline import build_sim
    from bsp.sim.runner import Impairments, Simulation
    sink = LocalSink(tempfile.mkdtemp())
    run_local(sink, Simulation(sc, seed=0, impairments=Impairments()))
    lake = Lake(sink)
    h = evaluate_tracks(lake.pylist("tracks"), lake.pylist("truth"))["per_actor"]["hostile_1"]
    assert h["completeness"] > 0.9 and h["n_track_ids"] == 1
    assert any(r["drop_event"] for r in lake.pylist("truth"))     # the long loiter still ends in a release


def test_edge_zero_rf_blind_is_heard_but_not_tracked_known_limitation():
    """KNOWN LIMIT (documented, not a goal): bearing-only sensors cannot start a track, so a zero-RF drone below the
    radar floor with no C-UAS cue is detected (acoustic) but never acquired by the fusion tracker."""
    h, lake = _score("edge_zero_rf_blind")
    ac = [r for r in lake.pylist("gated") if r["sensor_type"] == "acoustic"]
    assert len(ac) > 20
    assert h["completeness"] < 0.2


def test_every_planned_drop_happens_before_the_run_ends():
    """Regression: with a fixed 360 s run, 9 of 300 seeds (6, 29, 71, 126, 177, 244, 264, 288, 295) reached the drop point
    at 361-374 s and never released."""
    for s in list(range(300)) + [1000, 1001, 1002]:
        sc = scenarios.random_incursion(s)
        assert sc.duration_s >= 360.0
        if sc.meta["drop_kind"] != "none":
            assert sc.meta["eta_target_s"] + 60.0 <= sc.duration_s, (s, sc.meta["eta_target_s"], sc.duration_s)


def test_previously_cut_off_seeds_now_release(tmp_path):
    m = generate([6, 177], str(tmp_path / "ds"), "random", workers=1)
    drops = pq.read_table(tmp_path / "ds" / "drop_events.parquet").to_pylist()
    assert not m["errors"] and {d["seed"] for d in drops} == {6, 177}
