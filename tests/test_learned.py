"""N4: learned gate wrapper, model-file integrity, and feature hygiene."""
import json
import os

import pytest

from bsp.dropzone import learned, trees
from bsp.dropzone.physics import PhysicsParams



def _row(t_s, n, speed, heading=0.0):
    import math
    return {"seed": 0, "track_id": 1, "t_ms": int(t_s * 1000), "e_m": 0.0, "n_m": n, "u_m": 40.0,
            "vel_e": speed * math.sin(math.radians(heading)), "vel_n": speed * math.cos(math.radians(heading)),
            "vel_u": 0.0, "speed_mps": speed, "heading_deg": heading, "pos_sigma_m": 5.0, "age_s": 60.0, "n_updates": 50,
            "time_since_update_s": 0.0, "n_sensor_types": 1, "sensors": "radar", "d_speed_5s": 0.0, "d_alt_10s": 0.0,
            "speed_min_30s": speed, "dist_to_nearest_hotspot_m": 100.0, "hotspot_bearing_rel_deg": 0.0}


def _approach(n0, secs=70):
    fast = [_row(t, n0 + 15 * t, 15.0) for t in range(secs)]
    return fast + [_row(secs + k, fast[-1]["n_m"] + 3 * k, 3.0) for k in range(10)]


LOOSE = PhysicsParams(v_slow_mps=5.0, v_fast_mps=12.0, drop_min_mps=6.0, slow_leg_m=100.0)


def stub_gate(logit: float, features=learned.KINEMATIC) -> trees.Model:
    return trees.Model({"name": "stub", "kind": "binary", "features": list(features), "medians": [0.0] * len(features),
                        "base": logit, "lr": 0.1, "trees": [], "meta": {}})


def run(gate, k=2, rows=None):
    pred = learned.LearnedPredictor(gate, 0.5, k, trigger=LOOSE)
    return [pred.update(r) for r in (rows or _approach(-500.0))]


def test_confident_gate_lets_the_physics_alert_through_and_stamps_the_model_id():
    out = run(stub_gate(+5.0))
    assert out[-1] is not None and out[-1].alerting and out[-1].model == stub_gate(+5.0).model_id


def test_unconfident_gate_suppresses_every_alert():
    assert all(o is None for o in run(stub_gate(-5.0)))


def test_alert_waits_for_k_consecutive_confident_rows():
    first = lambda k: next(i for i, o in enumerate(run(stub_gate(+5.0), k=k)) if o is not None)
    assert first(4) == first(1) + 3


def test_gate_cannot_create_an_alert_the_physics_trigger_did_not_raise():
    south_never = _approach(700.0)                      # never seen south of the border: physics inbound gate stays closed
    assert all(o is None for o in run(stub_gate(+5.0), rows=south_never))


def test_feature_sets_contain_no_label_or_target_columns():
    for names in learned.FEATURE_SETS.values():
        assert not [n for n in names if n.startswith(("label_", "y_", "phys_land"))]
        assert "n_sensor_types" not in names and "sensors" not in names
    assert set(learned.KINEMATIC) < set(learned.FEATURE_SETS["hotspot"])


def test_shipped_model_files_load_with_a_valid_hash():
    d = learned.MODEL_DIR
    files = [f for f in os.listdir(d) if f.endswith(".json")] if os.path.isdir(d) else []
    assert files, "no model files shipped"
    for f in files:
        with open(os.path.join(d, f)) as fh:
            text = fh.read()
        m = trees.Model.from_json(text)                 # raises if the content hash does not match the stored id
        assert json.loads(text)["id"] == m.model_id and "pickle" not in text


def test_shipped_predictor_is_the_kinematic_gate_and_stamps_its_hash():
    make, gate = learned.shipped()
    assert gate.d["name"] == "gate-kinematic" and gate.d["features"] == learned.KINEMATIC
    assert 0.0 < gate.d["meta"]["p_star"] < 1.0 and gate.d["meta"]["k_consec"] >= 1
    pred = make(None)
    assert pred.gate.model_id == gate.model_id
    assert "SYNTHETIC" in gate.d["meta"]["disclosure"]
