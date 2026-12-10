# Border Security Platform MVP - project context for Claude Code

Grant-prototype (iDEX SPARK) C-UAS platform: multi-sensor drone tracking, drone-vs-bird classification,
friend-or-foe (IFF), payload/drop-zone prediction, tactical map UI. **All data is synthetic.**
Original blueprint: Border_Security_Platform_MVP_Architecture.pdf (cloud-hosted, on-prem-portable).

## Owner constraints
- Laptop: Ryzen 5 4600H, 8 GB RAM, GTX 1650. Heavy training goes to Google Colab.
- Build in steps: 1) pipeline (DONE) -> 2) data cleaning/transformation -> 3) ML (fusion, YOLO, IFF, drop-zone) -> 4) UI.
- Agreed simplifications: no Flink (plain Python stream processor), no Neo4j (PostGIS only), EKF + GNN association
  before JPDA, Docker Compose not K8s, pretrained public YOLO model, physics-based drop-zone baseline + ML on top.

## Status
Step 1 done AND verified live on Docker (Kafka + SeaweedFS + PostGIS; `make up && make init`, then gateway/clean/archive/sim).
MinIO no longer publishes public images, so infra/docker-compose.yml runs SeaweedFS as the S3 store on host port 9000
(service still named `minio`; S3Sink/config unchanged). Windows: run from the inner border-security-platform dir.
Step 2a DONE: bsp/clean/stream.py (dedupe by msg_id + watermark reorder -> telemetry.clean / telemetry.late; 18 tests pass).
Live finding: lateness window is in EVENT time, so replaying faster than ~5x (`make sim` speed) makes Kafka consumer
batching exceed it (20x => ~24% late; 5x => 0.2-0.4%). Tune `--lateness-ms` or replay slower.
Step 2b DONE: bsp/clean/radar_gate.py (scan-to-scan persistence, per-component gate; telemetry.clean -> telemetry.gated |
telemetry.rejected; 2.5 s lookahead). Scored vs truth (6 seeds): true plots kept ~98.7%, false alarms rejected 100%, range
outliers rejected 100% (n=28). Eval labels live in bsp/eval/labels.py (never used by gate/fusion). Fusion/ML input is now
telemetry.gated (radar lags ~2.5 s there; telemetry.clean is the low-latency alternative). 26 tests pass.
Step 2c DONE: bsp/clean/clock.py (per-sensor skew = nominal 15 ms - sliding-window min(t_ingest - t_event); applied inside
Cleaner BEFORE reordering, 250 ms dead band, MAVLink excluded; new optional Measurement.clock_offset_ms records the shift;
telemetry.canonical keeps raw times). Recovers injected skew within ~100 ms (live: EO -3000 ms, radar +1198 ms vs +1200).
Aligns sensors to the INGEST clock assuming equal network floors - not absolute truth; a backwards clock step takes up to
the 60 s window to follow. Sim flags: `simulate/dryrun --eo-skew-s X --radar-skew-s Y`. `clean --no-skew-correction` disables.
Test gotcha: Scenario actors are stateful/single-use, build a fresh scenario per run. 30 tests pass.
Step 2d/2e DONE: bsp/lake.py (Lake reader over any Sink + DuckDB views; no pandas, no httpfs), bsp/features/tables.py
(labelled radar/eo/rf/cuas feature tables -> lake features/<name>/part-0.parquet, re-run overwrites), bsp/eval/report.py
(data-quality report vs truth; `make report` / `python -m bsp.cli report --sink s3|local --out report.md`),
bsp/pipeline.py (run_local: whole pipeline in-process into any Sink), TruthIndex (interpolated truth) in bsp/eval/labels.py.
Labels are label_* columns, truth-only, never pipeline inputs. Bearing-only labels carry label_ambiguous (RF ~82% ambiguous:
train only on label_ambiguous == False). REPORT ASSUMES ONE SIM RUN PER LAKE (truth keyed by actor_id) - reset the lake per run.
Radar-skew is invisible to the truth-match metric (5-sigma gates absorb ~1 s of motion); EO shows it. 35 tests pass.
SIM FINDING: hostile_2 (low ISM drone, 28-50 m) is never seen by radar (sim drops el < 0.5 deg; it sits at 0.2-0.37 deg) or
EO (outside FOV) - only RF + C-UAS. hostile_1 (zero-RF) is mostly EO (977) vs radar (39). Decide before the grant demo.
Step 3a DONE: bsp/fusion/{tracker,models,ekf,assign,runner}.py (6-D CV EKF, Hungarian GNN, tentative->confirmed->deleted).
Tracks start from radar plots / ranged C-UAS alerts / self-reports; bearing-only (RF, EO) only UPDATE. Confirmation counts
only RANGING hits (bearing-only ghosts were being confirmed by line-of-sight updates). Weak altitude prior 40+/-60 m on
tracks with no radar/EO/self-report update for 3 s (ASSUMPTION; altitude unobservable from bearing+range, random-walked
to 500 m). q_h=5 chosen by sweep (3/5/8) on seeds 0-3, confirmed on held-out 4-7 (seed 4 was inspected while debugging).
Output topic fusion.tracks -> lake tracks/ (TrackState). Input default telemetry.clean (no gate latency); gated needs a
3 s reorder buffer. Scored by bsp/eval/track_eval.py (3-D match gate 250 m); report has a 'Fused tracking' section.
Held-out results: friendly 99%/1 m, hostile_1 98%/53 m, hostile_2 94%/67 m horiz, off-target share 0.6%, ~0 ID switches;
birds weaker (completeness ~0.8, ttf up to 30 s: they need radar plots to start). 46 tests pass. Next: 3b drone-vs-bird.
Docker Desktop lives at %LOCALAPPDATA%\Programs\DockerDesktop (not Program Files); start it before `make up`.
Live-run caveat: the cleaner flushes its tail only when it stops, so a downstream consumer with a shorter --idle-stop
can miss the last few messages (harness artefact, not data loss: they are in telemetry.clean).

## Architecture quick map
raw.* topics -> Gateway (adapters -> canonical `Measurement`) -> telemetry.canonical (hot path) | telemetry.deadletter.
Archiver (separate consumer group) -> lake (Parquet canonical/truth, JSONL.gz raw/deadletter), Hive-partitioned.
Bus abstraction: KafkaBus or MemoryBus (tests/dryrun). Frame: ENU metres around BSP_ORIGIN_LAT/LON, border = line y=0.
Canonical schema keeps NATIVE measurements (range/az/el, bearing-only, 2D detection) + sensor pose + sigmas for the EKF.

## Step 2 COMPLETE (2a-2e). Step 3a COMPLETE. Next: 3b drone-vs-bird (track-level features), 3c IFF, 3d drop-zone.

## Decisions (owner)
- Keep the low-altitude radar blind spot (hostile_2 invisible to radar/EO) as the default scenario; it is a synthetic choice,
  UNVERIFIED against any real Army deployment. Documented in README 'Synthetic assumptions'. Never present it as a real gap.

## Conventions
- Simulator is deterministic per seed; keep it so. Impairments are in bsp/sim/runner.py (`Impairments.clean()` = none).
- Keep sensor registry (bsp/gateway/registry.py) in sync with sim sensor positions (a test enforces it).
- Never let fusion/IFF read `sim.truth`; truth is for evaluation and ML labels only.
- Label rule-based IFF/synthetic results honestly in docs; don't overclaim in demo materials.
