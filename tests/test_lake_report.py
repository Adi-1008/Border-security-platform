import pytest

from bsp.archiver.sinks import LocalSink
from bsp.eval.report import build_report, render_markdown
from bsp.features.tables import build_features, write_features
from bsp.lake import Lake
from bsp.pipeline import run_local


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    sink = LocalSink(str(tmp_path_factory.mktemp("lake")))
    stats = run_local(sink, scenario="demo", seed=4, eo_skew_s=-3.0, radar_skew_s=1.2)
    return sink, Lake(sink), stats


def test_lake_tables_match_archiver_counts_and_duckdb_sql_works(world):
    sink, lake, stats = world
    a = stats["archived_rows"]
    for name in ("canonical", "clean", "gated", "truth"):
        assert lake.table(name).num_rows == a[name]
    assert len(lake.rows("late")) == a.get("late", 0) and len(lake.rows("rejected")) == a["rejected"]
    con = lake.connect()
    assert con.execute("select count(*) from clean").fetchone()[0] == a["clean"]
    n_radar = con.execute("select count(*) from gated where sensor_type='radar'").fetchone()[0]
    assert n_radar == stats["radar_gate"]["accepted"]
    # SQL over partitioned lake: hostile truth rows exist and one drop event carries a landing point
    drops = con.execute("select count(*), min(landing_lat) is not null from truth where drop_event").fetchone()
    assert drops[0] >= 1 and drops[1]


def test_file_order_equals_emission_order(world):
    _, lake, _ = world
    ts = lake.table("clean").column("t_event_ms").to_pylist()
    assert ts == sorted(ts)


def test_feature_labels_are_sane_against_known_sim_parameters(world):
    _, lake, _ = world
    f = build_features(lake)
    assert all(len(f[k]) > 100 for k in ("radar", "eo", "rf", "cuas"))
    eo = [r for r in f["eo"] if r["eo_class_correct"] is not None]
    acc = sum(r["eo_class_correct"] for r in eo) / len(eo)
    assert 0.80 < acc < 0.95                                   # simulator confuses drone/bird ~12% of the time
    snr = {t: [r["snr_db"] for r in f["radar"] if r["label_actor_type"] == t] for t in ("bird", "friendly_drone")}
    mean = {t: sum(v) / len(v) for t, v in snr.items()}
    assert mean["friendly_drone"] - mean["bird"] > 2.0         # RCS model: drones ~14 dB, birds ~10 dB
    unamb = [r for r in f["rf"] if not r["label_ambiguous"] and r["label_actor_id"]]
    assert unamb
    for r in unamb:                                            # unambiguous RF labels agree with the emitter type
        if r["rf_signature"] == "ISM_2G4":
            assert r["label_actor_type"] == "hostile_drone"
    assert sum(r["label_ambiguous"] for r in f["rf"]) / len(f["rf"]) > 0.5   # bearing-only really is ambiguous


def test_features_rewrite_overwrites_instead_of_duplicating(world):
    sink, lake, _ = world
    write_features(lake, sink)
    write_features(lake, sink)
    assert len([k for k in sink.list("features/radar/")]) == 1
    con = Lake(sink).connect()                                  # fresh reader sees feature views
    assert con.execute("select count(*) from features_radar").fetchone()[0] > 100


def test_report_scores_every_stage_against_truth(world):
    _, lake, _ = world
    rep = build_report(Lake(lake.sink))
    c = rep["conservation"]
    assert c["clean_msg_ids_unique"] and c["canonical_eq_clean_plus_late_plus_duplicates"]
    assert c["clean_radar_eq_gated_radar_plus_rejected"]
    assert rep["ordering"]["canonical_event_time_inversions"] > 100 and rep["ordering"]["clean_event_time_inversions"] == 0
    g = rep["radar_gate"]
    assert g["target_kept"]["rate"] >= 0.95 and g["false_alarm_rejected"]["rate"] >= 0.98
    cs = rep["clock_skew"]
    assert abs(cs["corrected_sensors"]["EO-01"]["median_offset_ms"] + 3000) < 100
    assert abs(cs["corrected_sensors"]["RDR-01"]["median_offset_ms"] - 1200) < 100
    eo = cs["truth_match_rate_canonical_vs_clean"]["eo"]
    assert eo["canonical"] < 0.8 and eo["clean"] > 0.95        # skew visible on raw times, fixed after correction
    assert rep["coverage_unambiguous_labels"]["hostile_1"]["rf"] == 0   # zero-RF drone is invisible to RF
    md = render_markdown(rep)
    assert "Radar gate vs truth" in md and "Conservation checks" in md


def test_fused_tracking_is_scored_against_truth(world):
    _, lake, stats = world
    assert stats["fusion"]["confirmed"] >= 3 and stats["fusion"]["emitted"] > 500
    assert lake.table("tracks").num_rows == stats["archived_rows"]["tracks"]
    tk = build_report(Lake(lake.sink))["tracking"]
    pa = tk["per_actor"]
    assert pa["friendly_1"]["completeness"] >= 0.95 and pa["friendly_1"]["rmse_horiz_m"] < 15
    assert pa["hostile_1"]["completeness"] >= 0.9 and pa["hostile_1"]["rmse_horiz_m"] < 100
    # hostile_2 is invisible to radar and EO (blind spot): acquired from a ranged C-UAS alert and held by RF
    assert pa["hostile_2"]["completeness"] >= 0.8 and pa["hostile_2"]["rmse_horiz_m"] < 120
    assert all(pa[a]["id_switches"] <= 2 for a in ("friendly_1", "hostile_1", "hostile_2"))
    assert tk["false_track_share"] <= 0.05 and len(tk["ghost_track_ids"]) <= 1
    fused = lake.connect().execute("select count(*) from tracks where sensors like '%rf%' and sensors not like '%radar%'").fetchone()[0]
    assert fused > 0                                            # some tracks really were RF/C-UAS-only
