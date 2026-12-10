# Border Security Platform MVP - project context for Claude Code

Grant-prototype (iDEX SPARK) counter-UAS platform. **All data is synthetic.** Pipeline: 5 simulated sensors -> ingest ->
cleaning -> multi-sensor fusion (tracks) -> ML (drop-zone prediction first) -> alerts/map UI.
Last updated: 2026-12-10. Read sections 1, 3 and 8 first; section 9 lists questions to ask the owner before assuming. Public repo: see section 1.

## 1. Start here (new machine or new session)
- **Repo layout:** flat. The git root IS the project root (`bsp/`, `tests/`, `infra/`, `Makefile`, `pyproject.toml`).
  Run every command from the repo root. **This repository is PUBLIC**: never commit real data, credentials, real sensor
  locations, partner/competitor details or anything from the team's internal memos. Dev credentials in `infra/` and
  `bsp/config.py` are throwaway local defaults only.
- **Setup:** Python >= 3.10 (developed on 3.11). `pip install -e ".[dev]"` (installs duckdb, pyarrow, pydantic, numpy,
  boto3, confluent-kafka, psycopg). No pandas, no scipy, no ML library yet (deliberate, see section 4).
- **Verify:** `python -m pytest -q` -> expect **46 passed** (~30-40 s). `python -m bsp.cli dryrun --lake ./lake_tmp` runs the
  whole pipeline in memory (no Docker) and prints stage counts. Delete `lake_tmp/` afterwards (`lake/` is git-ignored).
- **Report on a dry run:** `python -m bsp.cli features --sink local --lake ./lake_tmp` then
  `python -m bsp.cli report --sink local --lake ./lake_tmp --out report.md` (truth-scored data-quality + tracking report).
- **`make` may not exist on Windows**: every make target is just `python -m bsp.cli <cmd>` (see Makefile).
- **Live stack (optional, ~2 GB RAM, laptop has 8 GB):** `make up && make init` (Kafka KRaft, SeaweedFS as the S3 store on
  :9000, PostGIS), then start consumers in the background and publish: `gateway`, `clean`, `gate`, `track`, `archive --sink s3`
  (each takes `--idle-stop N` seconds), then `python -m bsp.cli simulate --scenario demo --seed S --speed 5`.
  Reset between runs with `docker compose -f infra/docker-compose.yml down -v` (reports assume ONE run per lake).
  Windows: Docker Desktop is at `%LOCALAPPDATA%\Programs\DockerDesktop` and does NOT restart itself after a reboot.
- Env vars (defaults in `bsp/config.py`): `BSP_KAFKA`, `BSP_S3_ENDPOINT/ACCESS_KEY/SECRET_KEY/BUCKET`, `BSP_PG_DSN`,
  `BSP_ORIGIN_LAT/LON`. Dev defaults are throwaway credentials (minioadmin / bsp:bsp) - never reuse them for real.

## 2. Owner constraints
- Laptop: Ryzen 5 4600H, 8 GB RAM, GTX 1650. Compose services are memory-capped (Kafka 900m, S3 600m, PostGIS 500m).
- Agreed simplifications: no Flink (plain Python stream processors), no Neo4j (PostGIS only), EKF + GNN before JPDA,
  Docker Compose not K8s.
- Demo deadline: **24 January 2027** (per team memo dated 2026-12-08). Other deliverables (architecture spec, funding
  pack, solution brief) compete for the same time.

## 3. Status (what exists and is verified)
Steps 1, 2 and 3a are DONE and verified: 46 tests, plus live runs on Kafka + SeaweedFS + PostGIS (several times).

| Step | Code | Verified result |
|---|---|---|
| 1 Ingest | `bsp/sim/`, `bsp/gateway/`, `bsp/archiver/`, `bsp/bus.py` | adapters match sim truth; dead-letter; Parquet/JSONL lake |
| 2a Dedupe+reorder | `bsp/clean/stream.py` | exact duplicate removal, 0 event-time inversions; late 0.1-0.4% at <=5x replay |
| 2b Radar gate | `bsp/clean/radar_gate.py` | true plots kept ~99%, false alarms and range outliers rejected ~100% (2.5 s lookahead) |
| 2c Clock skew | `bsp/clean/clock.py` | injected EO -3 s / radar +1.2 s recovered within ~100 ms |
| 2d/2e Lake, features, report | `bsp/lake.py`, `bsp/features/`, `bsp/eval/report.py` | conservation checks hold; truth-scored report |
| 3a Fusion tracker | `bsp/fusion/` | held-out: friendly 99%/1 m, hostile_1 98%/53 m, hostile_2 94%/67 m (horizontal), 0.6% off-target, ~0 ID switches; birds ~80% |

**NOT started:** drone-vs-bird classifier, IFF, drop-zone prediction, ground-team assignment, network mapping,
tactical map UI, external-system input adapter, containerised services, track->PostGIS persistence, any ML at all.

## 4. Product direction and decisions (owner)
- **Direction (proposed in a team memo, 2026-12-08; the owner has said it is NOT final):** the memo proposes leading with
  *predictive interdiction* (drop-zone prediction, receiver/ground-team alerts, network mapping) and shrinking fusion to a thin
  input layer that also accepts other command systems. Treat N1-N7 below as the WORKING plan, not a settled one: don't delete
  or permanently deprioritise drone-vs-bird/IFF, don't start the UI (N10) or big new subsystems on the strength of the memo
  alone, and re-ask the owner when a decision depends on it. Do not over-invest in more fusion work meanwhile. Treat the memo's
  market claims as the team's unverified research; never state them as fact in demo material. Memo details stay out of this repo.
- **ML security stance (owner decision): build ML IN-HOUSE.** No pretrained third-party weights, no cloud/hosted ML.
  Train from scratch on our own (synthetic) data. Tabular tasks only for now -> no GPU, train on the laptop.
  Colab only for synthetic data, never for real/sensitive data. Serialise models as plain data (JSON tree/coefficients) and
  run inference in our own small numpy code: **no pickle/joblib in the hot path**. Pin + hash dependencies; every
  prediction should carry a model version + hash. Training libs (scikit-learn/LightGBM) are acceptable for TRAINING only;
  ask before adding one. YOLO/vision is deferred: the sim produces no images (camera emits boxes + a class guess).
- **Radar blind spot is deliberate and UNVERIFIED against any real deployment.** Sim radar drops targets below 0.5 deg
  elevation; `hostile_2` (28-50 m) is invisible to radar and camera, seen only by RF + C-UAS alerts. Kept on purpose to
  exercise bearing-only cueing. Documented in README "Synthetic assumptions". Never present it as a real Army gap.
- Altitude of bearing-only targets rests on an ASSUMED low-altitude prior (40 +/- 60 m). Trust horizontal error there.

## 5. Architecture
```
Sensors -> raw.* -> Gateway -> telemetry.canonical -+-> Cleaner -> telemetry.clean -+-> Tracker -> fusion.tracks -> (ML stages)
 (sim)    (vendor   (adapters,  (uniform Measurement) |  (dedupe, reorder,           +-> Radar gate -> telemetry.gated
           formats)  dead-letter)                       |   clock-skew fix)               | telemetry.rejected
                                                        +-> Archiver (cold path, own consumer group) -> lake (Parquet, JSONL.gz)
```
- **Hot path** = Gateway -> Cleaner -> Tracker -> ML/alert stages; each is a Kafka consumer, none waits on storage.
  **Cold path** = Archiver subscribes to EVERY topic (raw, canonical, clean, gated, tracks, late, rejected, dead letters, truth).
  ML inference is a hot-path stream stage on `fusion.tracks`; training is offline on lake data; outputs get archived too.
- Topics (`bsp/config.py`): raw.radar/rf/eo/mavlink/cuas, telemetry.canonical|clean|gated|rejected|late|deadletter,
  fusion.tracks, sim.truth (evaluation/labels ONLY).
- Frame: ENU metres around `BSP_ORIGIN_LAT/LON`; border is the line y=0 (hostiles come from the south, sensors are north).
- `Measurement` (bsp/schema.py) keeps NATIVE sensor observations + sensor pose + sigmas for the EKF. `TrackState` = fused track.
- `bsp/pipeline.py: run_local(sink, ...)` runs everything in-process into any sink (used by tests and dryrun).
- Cleaner order matters: skew correction BEFORE reordering. Tracker reads `telemetry.clean` (no latency); `telemetry.gated`
  is not event-time ordered (radar released ~2.5 s late) and needs a 3 s reorder buffer.
- Tracker: 6-D constant-velocity EKF (q_h=5 chosen by sweep on seeds 0-3, checked on 4-7), Hungarian association (own
  implementation, `bsp/fusion/assign.py`). Tracks START from radar plots, ranged C-UAS alerts, self-reports; RF/camera bearings
  only UPDATE; confirmation counts only ranging hits.

## 6. Conventions (follow these)
- Simulator is deterministic per seed; keep it so. The default `demo` scenario must not change (tests depend on it).
- Keep the sensor registry (`bsp/gateway/registry.py`) in sync with sim sensor positions (a test enforces it).
- **Never let fusion/IFF/ML pipeline stages read `sim.truth`.** Truth is for scoring (`bsp/eval/`) and training labels
  (`label_*` columns) only. Keep truth-derived columns clearly named so they cannot become model inputs.
- Add truth-based assertions for new behaviour (see tests/test_tracker.py, tests/test_lake_report.py for the pattern).
- Tune on some seeds, confirm on held-out seeds, and say which seeds were inspected. Never report tuned-seed numbers as the headline.
- Label rule-based IFF and synthetic results honestly in docs; don't overclaim in demo materials. Say "prototype / synthetic".
- Stage output is never silently dropped: rejects/late/dead letters go to their own topics and the lake.
- Update this file and the README status when a step finishes.

## 7. Known gotchas
- `Scenario` actors are stateful and single-use: build a fresh scenario for every simulation run (tests and sweeps).
- The report/feature tools assume ONE simulation run per lake (truth is keyed by actor_id): reset the lake per run.
- Replay speed: the cleaner's lateness window is in EVENT time; Kafka multi-topic batching breaks it above ~5x
  (20x => ~24% late; 5x => ~0.2-0.4%). Use `--speed 5` or raise `--lateness-ms`.
- Cleaner/gate release their tails only when they stop, so a downstream consumer with a shorter `--idle-stop` can miss the last
  few messages (a test-harness artefact; the data is in the topic).
- MinIO no longer publishes public images; compose runs SeaweedFS (service still named `minio`, same S3 API/port 9000).
- Windows: the sink returns forward-slash keys (fixed bug); avoid `/tmp` in Python code; Docker Desktop must be started manually.
- Bearing-only labels are ambiguous (RF ~82% of rows): train only on `label_ambiguous == False`.
- Radar skew is invisible to the truth-match metric (5-sigma gates absorb ~1 s of motion); EO shows it. Skew assumes equal
  network latency floors across sensors (relative to the ingest clock, not absolute time).
- Tracker limits: constant-velocity model, GNN not JPDA, never tested on close crossings or hard manoeuvres, bearing-only targets
  cannot start a track, birds take up to ~30 s to be acquired on some seeds.
- Sim facts that shape ML: `demo` hostile_1 drops exactly at the seeded seizure-hotspot centre (-400, 2400) - a model "predicting"
  that is circular. `random_incursion` draws drop points uniformly, NOT from hotspots. Fix both before training (backlog N1).
- Not committed: the multi-seed tuning/sweep harness used for the tracker (lived in a scratch dir). Recreate under `scripts/`.

## 8. NEXT STEPS (ordered backlog; do these in order unless the owner redirects)
- **N0 Housekeeping:** DONE: repo flattened (history preserved), generated reports untracked + git-ignored, secrets/pickle
  patterns ignored. STILL TO DO: recreate the multi-seed tracker sweep harness under `scripts/` (it was never committed).
- **N1 Simulator for ML:** drop points drawn from a MIXTURE (seizure hotspots + off-hotspot noise + some non-dropping drones),
  with wind variation; keep `demo` unchanged; add a seeded dataset generator (hundreds of `random_incursion` seeds, each run
  in its own sink/dir, extract track-level rows + true drop events). Disclose that the generator defines what is learnable.
- **N2 Drop-zone evaluation harness:** landing error (median, CEP50/CEP90, metres), hit-rate within R metres, warning lead
  time (seconds from first alert to true release), false alerts (birds, friendlies, non-droppers). Train/test split BY SEED.
- **N3 Physics baseline (no ML library):** post-release landing = ballistic fall + wind drift (sim: no drag, T = sqrt(2h/g),
  landing = pos + (v + wind) * T); pre-release = detect the approach/decelerate/descend phase and extrapolate. Measure how far
  physics alone gets, with known wind and with wind unknown to the tracker.
- **N4 In-house trained model:** small tree/regression model for time-to-drop and landing-point residual using track features
  + hotspot prior; export as JSON, inference in numpy, versioned + hashed. Ship ONLY if it beats the baseline on held-out seeds.
- **N5 Ground-team alert:** simulated teams (positions, speeds), optimal assignment with `bsp/fusion/assign.py`, ETA vs time of drop.
- **N6 Network mapping:** hotspot density (KDE/DBSCAN) + repeat-route clustering over seizures (PostGIS `seizures`), drops and
  launch points; results feed N4 and the map.
- **N7 Hot-path integration:** a stream stage on `fusion.tracks` publishing predictions/alerts to new topics (archived), plus an
  end-to-end wall-clock latency measurement on live Kafka (not yet measured; only designed delays are known).
- **N8 Supporting classifiers:** drone-vs-bird (rule baseline first, then a small in-house model on track features) and
  rule-based IFF (corridor, RF signature, blue-force platform id), labelled "rule-based".
- **N9 Thin input layer:** adapter + schema for track-level feeds from other command systems (new MeasKind such as
  EXTERNAL_TRACK, ingested like a self-report).
- **N10 UI (Step 4):** tactical map: tracks, predicted drop ellipses, ground-team alert. Biggest remaining chunk; start by week 5.
- **N11 Hardening:** containerise services, track persistence to PostGIS, pinned/hashed deps + SBOM, sensor-spoofing tests.

## 9. Open questions for the owner (ask; do not assume)
Answered so far: repository is PUBLIC; repo flattened; repositioning is NOT final (so N1-N7 are provisional, see section 4).
Still open:
1. Once the memo's repositioning is decided, which order do N1-N9 take (drop-zone first vs drone-vs-bird/IFF first)?
2. Is any real or anonymised seizure/flight data obtainable? It would change what "validated" can mean. (A public repo means
   real data must stay out of git.)
3. Ground teams for N5: how many, where, what speeds, is a road network available?
4. Vision: skip YOLO and keep the camera's class guess, or render synthetic frames later?
5. Is IFF allowed to stay rule-based (labelled), or does the grant require a trained model?
