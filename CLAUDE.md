# Border Security Platform MVP - project context for Claude Code

Grant-prototype (iDEX SPARK) counter-UAS platform. **All data is synthetic.** Pipeline: 5 simulated sensors (+ optional acoustic picket line, scenario `demo_acoustic`) -> ingest ->
cleaning -> multi-sensor fusion (tracks) -> ML (drop-zone prediction first) -> alerts/map UI.
Last updated: 2026-12-11. Read sections 1, 3 and 8 first; section 9 lists questions to ask the owner before assuming. Public repo: see section 1.

## 1. Start here (new machine or new session)
- **Repo layout:** flat. The git root IS the project root (`bsp/`, `tests/`, `infra/`, `Makefile`, `pyproject.toml`).
  Run every command from the repo root. **This repository is PUBLIC**: never commit real data, credentials, real sensor
  locations, partner/competitor details or anything from the team's internal memos. Dev credentials in `infra/` and
  `bsp/config.py` are throwaway local defaults only.
- **Setup:** Python >= 3.10 (developed on 3.11). `pip install -e ".[dev]"` (installs duckdb, pyarrow, pydantic, numpy,
  boto3, confluent-kafka, psycopg). No pandas, no scipy, no ML library yet (deliberate, see section 4).
- **Verify:** `python -m pytest -q` -> expect **86 passed** (~65 s). `python -m bsp.cli dryrun --lake ./lake_tmp` runs the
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
Steps 1, 2, 3a, the acoustic sensor (S1), N1, N1a, N2, N3 (incl. the bird-alert reduction) and N4 are DONE and verified: 86 tests, plus live runs on Kafka + SeaweedFS + PostGIS (several times).

| Step | Code | Verified result |
|---|---|---|
| 1 Ingest | `bsp/sim/`, `bsp/gateway/`, `bsp/archiver/`, `bsp/bus.py` | adapters match sim truth; dead-letter; Parquet/JSONL lake |
| 2a Dedupe+reorder | `bsp/clean/stream.py` | exact duplicate removal, 0 event-time inversions; late 0.1-0.4% at <=5x replay |
| 2b Radar gate | `bsp/clean/radar_gate.py` | true plots kept ~99%, false alarms and range outliers rejected ~100% (2.5 s lookahead) |
| 2c Clock skew | `bsp/clean/clock.py` | injected EO -3 s / radar +1.2 s recovered within ~100 ms |
| 2d/2e Lake, features, report | `bsp/lake.py`, `bsp/features/`, `bsp/eval/report.py` | conservation checks hold; truth-scored report |
| S1 Acoustic sensor | `AcousticNode` (`bsp/sim/sensors.py`), `AcousticAdapter`, `ACOUSTIC_NODES` (registry), scenario `demo_acoustic`, `scripts/acoustic_eval.py`, `scripts/acoustic_ablation.py`, `tests/test_acoustic.py` | seeds 0-3, ASSUMED physics: Pd 1.0 / 0.94 / 0.54 / 0.22 / 0.03 at 0-100 / 100-200 / 200-300 / 300-400 / 400-600 m (40 dB ambient, 3 m/s wind); raising ambient to 50 dB cuts Pd at 100-200 m to 0.19; ~14 false alarms per node-hour (configured 0.004/s); sees zero-RF drones; birds ~0. Fusing its bearings vs dropping them (seeds 0-7): hostile_1 error 56.7 -> 53.8 m, ID switches 2.1 -> 1.75, within noise |
| N1 ML dataset | `random_incursion` mixture (`bsp/sim/scenarios.py`), `bsp/sim/hotspots.py`, `bsp/dataset.py`, `python -m bsp.cli dataset --seed-start 0 --seed-end 300 --workers 4 --out ./dataset` (git-ignored) | hostile drop mixture 55% hotspot / 25% off-hotspot / 20% non-dropper (half of those mimic the approach without releasing), wind U(0,10) m/s any direction, drop alt 15-60 m; each seed runs in its own lake; track rows carry features + `label_*` truth columns (test enforces no other truth columns); dataset card + manifest written with the data |
| N2 Drop-zone harness | `bsp/dropzone/evaluate.py`, `python -m bsp.cli dropzone --data ./dataset [--fit]` | split BY SEED: seed % 10 in {7,8,9} = TEST (headline), rest TRAIN. Scores any predictor (it sees only KEY+FEATURE columns, never `label_*`): warning rate + lead time, landing error (median, CEP90, hit<25/50/100 m) at first alert and T-30/20/10/5 s, an oracle-release-instant floor, and false-alert share by class (bird / friendly / mimic / transit / ghost). Truth used only to score |
| N3 Physics baseline | `bsp/dropzone/physics.py`, fitted params in `bsp/dropzone/params.json` (digest `12099a3ac6c0`) | seeds 0-299, fitted on TRAIN only. **Owner priority 2026-12-12: minimise bird alerts first.** Added an infiltration-geometry gate (track must have been seen south of the border and approached northbound) + a fit rule "max recall subject to bird alerts <= 5% and first-alert CEP90 <= 200 m". **TEST (90 seeds, 67 droppers, wind unknown):** warned before release 86.6% (unchanged), lead median 28.9 s (p10 9.4 / p90 55.9); landing error at T-10 s median 25 m, CEP90 167 m, within 100 m 84%; first alert median 40 m but CEP90 332 m (a few early alerts on track-speed dips; train 166 m); floor with the release instant given 28 m / 106 m. Known wind (oracle): T-10 s median 25 -> 18 m. **False alerts, bird tracks: 37% -> 0.5% (1 of 208); friendly 0%; non-droppers that mimic the approach 69% (kinematically identical, unavoidable); transit 10%.** **Caveat: in the default sim birds never cross the border, so the gate is nearly free; on the `random_bc` stress set (birds fly in from the south) TEST gives warned 85.1% and bird alerts 4.0% (10 of 249; 7.6% with the gate off), ghost tracks mostly alert (6 of 8).** Cost of the gate: ~9% of droppers whose track was only born north of the border are missed. Test seeds were scored for the previous parameter version too, so TEST is not untouched |
| N4 Learned gate | `bsp/dropzone/trees.py` (own boosted trees, numpy training, plain-Python inference, JSON + sha256 id), `learned.py`, `train.py`, `bsp/dropzone/models/gate_kinematic.json` (id `gate-kinematic-ed4b270ca92c`), `scripts/n4_compare.py`; `python -m bsp.dropzone.train --data ./dataset --features kinematic`, `python -m bsp.cli dropzone --predictor learned` | A boosted-tree gate on top of a LOOSE physics trigger: alert only after P(release within 75 s) >= 0.5 for 3 consecutive rows. Trained on seeds 0-299 TRAIN split only (CV by seed); evaluated on **500 FRESH seeds 300-799 never used for training or tuning** (412 droppers). **Default sim: warned 86.7% -> 83.0% (16 droppers lost, 1 gained), alerting non-dropper tracks 61/1815 -> 46/1815, bird tracks 3 -> 0, transit 13 -> 5, mimics 44/59 -> 40/59 (barely moves), first-alert error CEP90 388 -> 180 m, T-10 s median 29.4 -> 28.7 m. `random_bc` crossing-birds stress: warned 84.0% -> 79.4%, alerting non-dropper tracks 149/2170 -> 66/2170, bird tracks 68 -> 3, ghosts 24 -> 15.** Trade: ~4 points of warning rate for roughly half the false alerts (stress) / a quarter (default). **NOT shipped:** a hotspot-prior gate (only 44 vs 46 false alerts, first-alert CEP90 161 vs 180 m on the fresh seeds, and it leans on the generator's hotspots) and landing-residual regressors (no gain: T-10 s median 29.4 -> 29.6 m, first alert worse) |
| N1a Edge cases | `edge_zero_rf_blind`, `edge_tethered`, `edge_long_loiter` (`bsp/sim/scenarios.py`), `scripts/edge_eval.py` | seeds 0-2: tethered 98% complete / 1 ID / 5-19 m; 20-min loiter 99.6% / 1 ID / 13-25 m and still ends in a release; **zero-RF + below radar floor + no C-UAS: heard by acoustic (~49 detections) and camera but tracker completeness 0%: KNOWN LIMIT, bearing-only cannot start a track** |
| 3a Fusion tracker | `bsp/fusion/` | held-out: friendly 99%/1 m, hostile_1 98%/53 m, hostile_2 94%/67 m (horizontal), 0.6% off-target, ~0 ID switches; birds ~80% |

**Acoustic limits (say so in demos):** every constant (source level 80 dB(A) at 1 m, 18 dB processing gain, 0.01 dB/m absorption,
6 deg bearing sigma, 13 nodes 400 m apart on y=+100 m, EUR 100-150 per node benchmark) is an ASSUMPTION, not a measured device.
Acoustic nodes are bearing-only, so they only UPDATE tracks (a radar plot or ranged alert must start them): the picket line
is a short-range tripwire (~5% of a target's active seconds), not a tracker. The `demo` scenario deliberately has NO acoustic
nodes (RNG stream and tests unchanged); `demo_acoustic` shifts the RNG stream, so compare it to `demo` only through the
ablation script, never by raw seed-to-seed numbers.

**NOT started:** drone-vs-bird classifier, IFF, drop-zone prediction, ground-team assignment, network mapping,
tactical map UI, external-system input adapter, containerised services, track->PostGIS persistence, any ML at all.

## 4. Product direction and decisions (owner)
- **Expert call 2026-12-10 (one expert, UNVERIFIED; market-check sources not independently checked; do not quote in demo
  material as fact):** (a) RF detection is unviable at scale and smuggling drones increasingly fly with no GPS/radio link;
  (b) at night sound and radar are the main small-drone sensors, acoustic range is a few hundred metres so coverage needs many
  cheap nodes; (c) buyers will probe edge cases (tethered drones, GPS-independent drones, how many sensors/where/how
  connected); (d) predictive modelling needs huge data and coverage, so "the whole border" is the wrong scope; (e) open
  problems: long-endurance small drones, people under jungle canopy; (f) route: target a stated iDEX/DRDO challenge, prove a
  prototype, win funding. **Owner response (2026-12-11): keep the final direction but narrow it:** drop-zone prediction is
  scoped to ONE corridor (not whole-border), physics baseline (N3) before any ML, N4 ships only if it beats the baseline,
  network mapping (N6) must not be promised as border-wide, acoustic sensor added first (done, S1). Skip foliage/people-under-
  canopy work for now (open research problem, no simulatable sensor, deadline 24 Jan 2027). **Scope (owner, 2026-12-11):** stay
  a GENERIC solution to the problem statement "stop enemy drone infiltration by detecting drones and predicting the drop zone";
  do NOT tailor the build or wording to a specific iDEX/DRDO challenge yet.
- **Direction (FINAL, confirmed by the owner 2026-12-11; originated in a team memo dated 2026-12-08):** lead with
  *predictive interdiction* (drop-zone prediction, receiver/ground-team alerts, network mapping) and shrink fusion to a thin
  input layer that also accepts other command systems. N1-N7 are now the committed plan, in order. Do not over-invest in more
  fusion work. Drone-vs-bird/IFF (N8) stay in the backlog as supporting classifiers: don't delete them, just schedule them after
  N1-N7. The UI (N10) is still the largest chunk and should start by week 5 (see section 2 deadline). Treat the memo's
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
- Topics (`bsp/config.py`): raw.radar/rf/eo/mavlink/cuas/acoustic, telemetry.canonical|clean|gated|rejected|late|deadletter,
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
  that is circular (`demo` stays unchanged on purpose; do NOT train on it). `random_incursion` now draws from the N1 mixture
  (old uniform generator kept as `random_uniform_<seed>`). Hotspot drops are hotspot-centred BY CONSTRUCTION, and launch points
  are tied to drop points: a model that learns either is learning the generator. Ballistic drift (no drag, 15-60 m fall, ~3 s)
  moves the payload only ~10-30 m from the release point, so landing prediction is ~ release-point prediction; wind barely
  matters in this sim. Realised mixture varies by seed range (seeds 0-299 gave fewer hotspot drops than the 55% target).
- `random_bc_<seed>` = same hostile/wind as `random_<seed>` but birds also start south of the border and fly north (stress set for
  bird-alert numbers); dataset: `python -m bsp.cli dataset --scenario random_bc ...`. Dataset run lengths now vary 360-470 s.
- Not committed: the multi-seed tuning/sweep harness used for the tracker (lived in a scratch dir). Recreate under `scripts/`.

## 8. NEXT STEPS (ordered backlog; do these in order unless the owner redirects)
- **S1 Acoustic sensor:** DONE (see section 3). Follow-ups: bearing-only triangulation to START tracks from two nodes (a
  fusion extension: only do it if the owner asks); acoustic false-alarm model from field data.
- **N0 Housekeeping:** DONE: repo flattened (history preserved), generated reports untracked + git-ignored, secrets/pickle
  patterns ignored. STILL TO DO: recreate the multi-seed tracker sweep harness under `scripts/` (it was never committed).
- **N1a Edge-case scenarios (from the expert call):** DONE (see section 3). Open follow-up, ask the owner before building:
  bearing-only triangulation (two acoustic/RF/camera bearings) to START tracks, which would fix the zero-RF-no-cue limit; it is
  fusion work, so not started.
- **N1b Coverage tool:** for a corridor length, sensor range (acoustic range from `scripts/acoustic_eval.py`) and per-node
  cost, compute nodes needed, spacing, and detection probability, including the wind/ambient sweep. Answers "how many
  sensors, where, how connected".
- **N1 Simulator for ML:** DONE (see section 3). The dataset card is written next to the data; the disclosure that the
  generator defines what is learnable is in `bsp/dataset.py`, README and section 7. N2 must split train/test BY SEED.
- **N2 Drop-zone evaluation harness:** DONE (see section 3). Reuse `evaluate()` for N4 and N5; never tune on TEST.
- **N3 Physics baseline:** DONE (see section 3). Baseline to beat in N4 (TEST, wind unknown): warned 86.6%, T-10 s median ~25 m /
  CEP90 ~167 m, bird false alerts 0.5% (4% on the `random_bc` crossing-birds stress set). Its parameters (`slow_leg_m` 103.7 m, speed thresholds, a 70 m altitude gate) are FITTED on
  train seeds to the simulator's own decelerate-then-release profile, so it encodes the generator, not a law of physics.
  Remaining false alerts are mimics (69%) and ghost tracks: N4 should target those (a mimic is only separable by something
  beyond kinematics, e.g. payload cue from camera, hotspot prior, RF) and must not regress birds; real bird crossings are
  unverified, so the drone-vs-bird classifier (N8) is still needed before any real deployment claim.
- **N4 In-house trained model:** DONE (see section 3): gate shipped, residual and hotspot variants rejected on fresh seeds. Seeds
  300-799 are now spent as an untouched test: use new seeds (800+) for the next tuning round.
- **N4b Separate mimics: DEFERRED by the owner (2026-12-12).** Drones that fly the approach and never release are kinematically
  identical to droppers, so 40 of 59 still alert. Not part of the problem statement, so do NOT work on it unless the owner reopens
  it. If reopened, the only lead is a non-kinematic cue, e.g. the camera's under-slung `eo_payload_flag` carried onto the fused
  track (TrackState/fusion change).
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
Answered so far: the learned gate (N4) is the demo/N7 default predictor, accepting ~4 points less warning rate (86.7% -> 83.0%) for fewer false alerts (2026-12-12); non-releasing drones are out of scope (N4b deferred); repository is PUBLIC; repo flattened; repositioning is FINAL (2026-12-11), so drop-zone/interdiction work
(N1-N7) comes first and N8 (drone-vs-bird, IFF) after it (see section 4).
Still open:
1. Exact placement of N9 (thin input layer) and N10 (UI) relative to N4-N7, given the 24 Jan 2027 deadline.
2. Is any real or anonymised seizure/flight data obtainable? It would change what "validated" can mean. (A public repo means
   real data must stay out of git.)
3. Ground teams for N5: how many, where, what speeds, is a road network available?
4. Vision: skip YOLO and keep the camera's class guess, or render synthetic frames later?
5. Is IFF allowed to stay rule-based (labelled), or does the grant require a trained model?
6. Next-expert questions to ask: realistic acoustic range in wind/rain/farmland noise; does BSF/Punjab Police use acoustic
   sensors today; what would make a buyer reject a low-cost listening network; sensor spacing for people on foot under canopy.
