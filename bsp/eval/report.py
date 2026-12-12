"""Step 2e - data-quality report: every cleaning stage scored against the simulator's ground truth.

Reads ONLY the lake (any Sink). Truth is used strictly for scoring here, never by the pipeline.
ASSUMES ONE SIMULATION RUN PER LAKE: truth rows are indexed by actor_id, so a lake holding several runs/seeds
would interleave their actors and corrupt every truth-based number. Use a fresh lake (or `docker compose down -v`)
per run.
Sections: volumes & conservation, dedupe, ordering/lateness, dead letters, radar gate confusion, clock skew,
per-actor sensor coverage. Output: a dict (JSON) and a Markdown rendering.
"""
from __future__ import annotations
import statistics
from collections import Counter, defaultdict
from types import SimpleNamespace
from typing import Dict, List

from .. import config
from ..features.tables import build_features
from .track_eval import evaluate_tracks
from ..lake import Lake
from .labels import TruthIndex, label_angular, label_radar


def _inversions(ts: List[int]) -> int:
    return sum(1 for a, b in zip(ts, ts[1:]) if b < a)


def _rate(n: int, d: int) -> float:
    return round(n / d, 4) if d else 0.0


def build_report(lake: Lake) -> dict:
    canon, clean, gated = lake.pylist("canonical"), lake.pylist("clean"), lake.pylist("gated")
    truth, late, rejected, dead = lake.pylist("truth"), lake.rows("late"), lake.rows("rejected"), lake.rows("deadletter")
    idx = TruthIndex(truth)
    rep: dict = {}

    # -- volumes & conservation ---------------------------------------------------------------------------
    raw = {t: len(lake.rows(f"raw/{t}")) for t in config.RAW_TOPICS}
    ids = [r["msg_id"] for r in canon]
    dups = len(ids) - len(set(ids))
    radar_clean = [r for r in clean if r["kind"] == "range_az_el"]
    radar_gated = [r for r in gated if r["kind"] == "range_az_el"]
    rep["volumes"] = {"raw": raw, "raw_total": sum(raw.values()), "canonical": len(canon), "clean": len(clean),
                      "gated": len(gated), "late": len(late), "rejected": len(rejected), "deadletter": len(dead),
                      "truth": len(truth)}
    rep["conservation"] = {
        "clean_msg_ids_unique": len({r["msg_id"] for r in clean}) == len(clean),
        "canonical_eq_clean_plus_late_plus_duplicates": len(canon) == len(clean) + len(late) + dups,
        "canonical_minus_accounted": len(canon) - (len(clean) + len(late) + dups),
        "clean_radar_eq_gated_radar_plus_rejected": len(radar_clean) == len(radar_gated) + len(rejected),
        "clean_radar_minus_accounted": len(radar_clean) - (len(radar_gated) + len(rejected)),
    }

    # -- dedupe / ordering / lateness -------------------------------------------------------------------------
    rep["dedupe"] = {"duplicates_removed": dups, "duplicate_rate": _rate(dups, len(canon))}
    rep["ordering"] = {"canonical_event_time_inversions": _inversions([r["t_event_ms"] for r in canon]),
                       "clean_event_time_inversions": _inversions([r["t_event_ms"] for r in clean]),
                       "late_fraction": _rate(len(late), len(clean) + len(late))}

    # -- dead letters -------------------------------------------------------------------------------------------
    by_cls = Counter(d.get("reason", "?").split(":")[0] for d in dead)
    by_msg = Counter(d.get("reason", "?")[:70] for d in dead)
    rep["deadletter"] = {"count": len(dead), "by_exception": dict(by_cls), "top_reasons": dict(by_msg.most_common(5))}

    # -- radar gate vs truth --------------------------------------------------------------------------------------
    gated_ids = {r["msg_id"] for r in radar_gated}
    tab: Counter = Counter()
    for r in radar_clean:
        tab[(label_radar(SimpleNamespace(**r), idx).label, r["msg_id"] in gated_ids)] += 1

    def kept_rate(label, keep):
        n = tab[(label, True)] + tab[(label, False)]
        return {"n": n, "rate": _rate(tab[(label, keep)], n)}
    rep["radar_gate"] = {"confusion": {f"{lab}|{'kept' if k else 'rejected'}": v for (lab, k), v in sorted(tab.items())},
                         "target_kept": kept_rate("target", True),
                         "false_alarm_rejected": kept_rate("false_alarm", False),
                         "range_outlier_rejected": kept_rate("range_outlier", False)}

    # -- clock skew ---------------------------------------------------------------------------------------------------
    per: Dict[str, List[float]] = defaultdict(list)
    tot: Counter = Counter()
    for r in clean:
        tot[r["sensor_id"]] += 1
        if r.get("clock_offset_ms") is not None:
            per[r["sensor_id"]].append(r["clock_offset_ms"])

    def match_rate(rows, kind):
        n = ok = 0
        for r in rows:
            m = SimpleNamespace(**r)
            if kind == "radar" and r["sensor_type"] == "radar":
                n += 1
                ok += label_radar(m, idx).label != "false_alarm"
            elif kind == "eo" and r["sensor_type"] == "eo":
                n += 1
                ok += label_angular(m, idx).actor_id is not None
        return _rate(ok, n)
    rep["clock_skew"] = {
        "corrected_sensors": {s: {"median_offset_ms": round(statistics.median(v), 1), "rows_corrected": len(v),
                                  "rows_total": tot[s]} for s, v in sorted(per.items())},
        "truth_match_rate_canonical_vs_clean": {
            "radar": {"canonical": match_rate(canon, "radar"), "clean": match_rate(clean, "radar")},
            "eo": {"canonical": match_rate(canon, "eo"), "clean": match_rate(clean, "eo")}},
        "note": "match rate = share of plots/detections that coincide with a truth actor at their timestamp. Sensitive "
                "to skew only for fine sensors: EO (0.2 deg) shows it clearly; radar is insensitive because its 5-sigma "
                "gates absorb ~1 s of target motion, so radar skew is verified through the applied offsets instead"}

    # -- coverage per actor per modality (from gated, labelled) -------------------------------------------------
    feats = build_features(lake)
    cov: Dict[str, dict] = {a: {"actor_type": idx.actor_type(a), "radar": 0, "eo": 0, "rf": 0, "cuas": 0, "acoustic": 0}
                            for a in idx.actors()}
    for mod, rows in feats.items():
        for r in rows:
            a = r["label_actor_id"]
            if a in cov and not r.get("label_ambiguous", False):
                cov[a][mod] += 1
    rep["coverage_unambiguous_labels"] = cov
    rep["bearing_only_ambiguity"] = {m: _rate(sum(1 for r in feats[m] if r.get("label_ambiguous")), len(feats[m]))
                                     for m in ("eo", "rf", "cuas", "acoustic")}
    trk = lake.pylist("tracks")
    if trk:
        rep["tracking"] = evaluate_tracks(trk, truth)
    rep["actors"] = {a: {"type": idx.actor_type(a), "truth_rows": len(idx.rows[a]),
                         "drop_events": sum(1 for r in idx.rows[a] if r["drop_event"])} for a in idx.actors()}
    return rep


def _t(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def render_markdown(rep: dict) -> str:
    v, c, g, k = rep["volumes"], rep["conservation"], rep["radar_gate"], rep["clock_skew"]
    L = ["# Data-quality report (synthetic data, scored against simulator ground truth)", ""]
    L += ["## Volumes", _t(["stage", "rows"], [("raw messages", v["raw_total"]), ("canonical", v["canonical"]),
                                                ("clean", v["clean"]), ("gated", v["gated"]), ("late", v["late"]),
                                                ("rejected (radar gate)", v["rejected"]),
                                                ("dead-lettered", v["deadletter"]), ("truth", v["truth"])]), ""]
    L += ["## Conservation checks (nothing silently lost)",
          _t(["check", "result"], [("clean msg_ids unique", c["clean_msg_ids_unique"]),
                                   ("canonical = clean + late + duplicates", c["canonical_eq_clean_plus_late_plus_duplicates"]),
                                   ("  unaccounted rows", c["canonical_minus_accounted"]),
                                   ("clean radar = gated radar + rejected", c["clean_radar_eq_gated_radar_plus_rejected"]),
                                   ("  unaccounted radar plots", c["clean_radar_minus_accounted"])]), ""]
    o, d = rep["ordering"], rep["dedupe"]
    L += ["## Dedupe, ordering, lateness",
          _t(["metric", "value"], [("duplicates removed", f"{d['duplicates_removed']} ({d['duplicate_rate']:.2%})"),
                                   ("event-time inversions, canonical", o["canonical_event_time_inversions"]),
                                   ("event-time inversions, clean", o["clean_event_time_inversions"]),
                                   ("late fraction", f"{o['late_fraction']:.2%}")]), ""]
    L += ["## Dead letters", f"{rep['deadletter']['count']} messages; by exception: {rep['deadletter']['by_exception']}", ""]
    L += ["## Radar gate vs truth",
          _t(["class", "n", "outcome rate"],
             [("true targets kept", g["target_kept"]["n"], f"{g['target_kept']['rate']:.1%}"),
              ("false alarms rejected", g["false_alarm_rejected"]["n"], f"{g['false_alarm_rejected']['rate']:.1%}"),
              ("range outliers rejected", g["range_outlier_rejected"]["n"], f"{g['range_outlier_rejected']['rate']:.1%}")]), ""]
    cs = k["corrected_sensors"]
    L += ["## Clock skew",
          _t(["sensor", "median offset applied (ms)", "rows corrected / total"],
             [(s, x["median_offset_ms"], f"{x['rows_corrected']} / {x['rows_total']}") for s, x in cs.items()] or [("none", "-", "-")]),
          "", _t(["sensor", "truth match, raw timestamps", "truth match, corrected"],
                 [(s, k["truth_match_rate_canonical_vs_clean"][s]["canonical"], k["truth_match_rate_canonical_vs_clean"][s]["clean"])
                  for s in ("radar", "eo")]),
          "", "_Radar match rate is insensitive to ~1 s skew (its 5-sigma gates absorb the target motion); EO is the sensitive check._", ""]
    if "tracking" in rep:
        tk = rep["tracking"]
        L += ["## Fused tracking vs truth (EKF + GNN, confirmed tracks, 1 Hz)",
              _t(["actor", "type", "completeness", "time to first track (s)", "horiz RMSE (m)", "3-D RMSE (m)", "ID switches"],
                 [(a, x["type"], x["completeness"], x["time_to_first_s"], x["rmse_horiz_m"], x["rmse_pos_m"], x["id_switches"])
                  for a, x in tk["per_actor"].items()]),
              "", f"Off-target share of confirmed track-seconds: {tk['false_track_share']:.1%}; "
                  f"ghost tracks (off-target > half their life): {len(tk['ghost_track_ids'])}; "
                  f"distinct track ids: {tk['n_track_ids']}; match gate {tk['gate_m']:.0f} m (3-D).",
              "_Altitude of targets seen only by bearing sensors rests on a documented low-altitude prior (40 +/- 60 m); "
              "horizontal error is the trustworthy number there._", ""]
    cov = rep["coverage_unambiguous_labels"]
    L += ["## Sensor coverage per actor (unambiguous labels only)",
          _t(["actor", "type", "radar", "eo", "rf", "cuas", "acoustic"], [(a, x["actor_type"], x["radar"], x["eo"], x["rf"], x["cuas"], x["acoustic"])
                                                           for a, x in cov.items()]), "",
          f"Share of bearing-only/angular labels that are ambiguous (several actors in the error cone): {rep['bearing_only_ambiguity']}", ""]
    return "\n".join(L)
