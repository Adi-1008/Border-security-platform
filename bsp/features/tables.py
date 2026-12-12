"""Step 2d - labelled feature tables for Step 3 ML, built from the gated lake + sim ground truth.

One table per modality (rows = individual measurements that survived cleaning):
  radar : kinematics/geometry + SNR (drone-vs-bird, payload cues);        label = target actor / outlier
  eo    : camera class guess, confidence, payload flag, angles;           label = nearest actor in angle
  rf    : frequency, RSSI, signature, bearing (IFF / zero-RF cue);        label = nearest actor in angle
  acoustic: microphone-node SNR + blade tone + bearing (zero-RF cue); label = nearest actor in angle
  cuas  : third-party alert bearing/range/threat;                         label = nearest actor (none = spurious)
Bearing-only labels are ambiguous when several actors share the sensor's error cone: such rows carry
label_ambiguous=True and should be excluded from training (or down-weighted).
Labels come from sim.truth and are for TRAINING/EVALUATION ONLY. They are named label_* so a model can never
accidentally use them as inputs. Track-level features (needs fusion) arrive in Step 3.
Rows are written to the lake as features/<name>/part-*.parquet.
"""
from __future__ import annotations
import io
import math
from typing import Dict, List

import pyarrow as pa
import pyarrow.parquet as pq

from ..eval.labels import TruthIndex, label_angular, label_radar
from ..lake import Lake
from types import SimpleNamespace


def _base(m, label_actor, label_type, label_kind) -> dict:
    return {"msg_id": m.msg_id, "sensor_id": m.sensor_id, "t_event_ms": m.t_event_ms,
            "label_actor_id": label_actor, "label_actor_type": label_type, "label_kind": label_kind}


def build_features(lake: Lake) -> Dict[str, List[dict]]:
    idx = TruthIndex(lake.pylist("truth"))
    out: Dict[str, List[dict]] = {"radar": [], "eo": [], "rf": [], "cuas": [], "acoustic": []}
    for row in lake.pylist("gated"):
        m = SimpleNamespace(**row)
        st = m.sensor_type
        if st == "radar":
            lab = label_radar(m, idx)
            el = math.radians(m.elevation_deg)
            r = _base(m, lab.actor_id, lab.actor_type or "none", lab.label)
            r.update(range_m=m.range_m, azimuth_deg=m.azimuth_deg, elevation_deg=m.elevation_deg,
                     ground_range_m=m.range_m * math.cos(el), height_m=m.sensor_alt_m + m.range_m * math.sin(el),
                     radial_speed_mps=m.radial_speed_mps, snr_db=(m.quality or 0.0) * 25.0)
            out["radar"].append(r)
        elif st in ("eo", "rf", "cuas", "acoustic"):
            lab = label_angular(m, idx)
            r = _base(m, lab.actor_id, lab.actor_type, "matched" if lab.actor_id else "unmatched")
            r.update(azimuth_deg=m.azimuth_deg, label_az_err_deg=lab.az_err_deg, label_n_candidates=lab.n_candidates,
                     label_ambiguous=lab.n_candidates > 1)   # train on label_ambiguous == False rows only
            if st == "eo":
                truth_drone = None if lab.actor_id is None else lab.actor_type != "bird"
                r.update(elevation_deg=m.elevation_deg, eo_class=m.eo_class, eo_conf=m.eo_conf,
                         eo_payload_flag=m.eo_payload_flag, label_is_drone=truth_drone,
                         eo_class_correct=None if truth_drone is None else ((m.eo_class == "drone") == truth_drone))
            elif st == "rf":
                r.update(freq_mhz=m.freq_mhz, rssi_dbm=m.rssi_dbm, rf_signature=m.rf_signature)
            elif st == "acoustic":
                r.update(snr_db=m.snr_db, tone_hz=m.tone_hz)
            else:
                r.update(range_m=m.range_m, alert_threat_level=m.alert_threat_level)
            out[st].append(r)
    return out


def write_features(lake: Lake, sink) -> Dict[str, int]:
    counts = {}
    for name, rows in build_features(lake).items():
        counts[name] = len(rows)
        if rows:
            buf = io.BytesIO()
            pq.write_table(pa.Table.from_pylist(rows), buf, compression="zstd")
            sink.put(f"features/{name}/part-0.parquet", buf.getvalue())   # fixed name: re-running overwrites
    return counts
