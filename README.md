# Border Security Platform - MVP

C-UAS tracking / IFF / drop-zone platform, built from the architecture blueprint.
**All data is synthetic.** Step 1 delivers the ingestion backbone, the sensor simulator, and the
hot/cold paths. Fusion, ML and UI come in later steps.

```
 Simulator (5 sensor types + optional acoustic)  raw.radar | raw.rf | raw.eo | raw.mavlink | raw.cuas | raw.acoustic
        |  vendor-format JSON                              |
        v                                                  v
   Kafka  ------------------------------------>  GATEWAY (adapters, validation)
                                                      |            \
                                       telemetry.canonical     telemetry.deadletter
                                         |            \
                              HOT PATH (Step 3:       COLD PATH: Archiver
                              fusion/IFF consumer)     -> MinIO/S3 Parquet (+ raw JSONL.gz)
```

## Quick start (no Docker, ~10 s)
```bash
pip install -e ".[dev]"
make test      # unit + truth-based tests
make dryrun    # sim -> gateway -> archiver -> ./lake (in-memory bus)
```

## Full stack (needs Docker; ~2 GB RAM)
```bash
make up && make init          # Kafka (KRaft), MinIO, PostGIS + topics, bucket, seed data
make gateway &                # terminal 2
make archive &                # terminal 3
make sim                      # terminal 4: demo scenario at 5x speed
# MinIO console: http://localhost:9001 (minioadmin/minioadmin)
```

## Layout
| Path | Purpose |
|---|---|
| `bsp/schema.py` | Canonical `Measurement` + sim `TruthState` (pydantic) |
| `bsp/sim/` | actors (physics), sensor models, scenarios, impairments, runner |
| `bsp/gateway/` | per-sensor adapters, sensor registry, gateway service |
| `bsp/archiver/` | S3/MinIO + local sinks, Parquet/JSONL cold-path writer |
| `bsp/clean/` | Step 2: dedupe + reorder (watermark), radar gate, clock-skew correction |
| `bsp/fusion/` | Step 3a: EKF + GNN tracker (`tracker.py`), measurement models, Hungarian solver, bus runner |
| `bsp/eval/` | truth labelling, data-quality report, track scoring (EVALUATION ONLY - never pipeline inputs) |
| `bsp/lake.py`, `bsp/features/` | DuckDB lake views; labelled ML feature tables |
| `bsp/bus.py` | Kafka + in-memory bus behind one tiny interface |
| `infra/` | docker-compose, PostGIS schema |
| `bsp/seed.py` | geofences, friendly corridor, 150 synthetic seizures |

## Design decisions (and deviations from the blueprint)
- **Native measurements are preserved** (range/az/el, bearing-only, pixel->angles) with sensor pose and
  sigmas, because the EKF in Step 3 needs them; we don't pre-convert to x/y.
- **Flink -> plain Python stream processor** (Step 3). **Neo4j dropped** for the MVP (PostGIS holds
  corridors/seizures). **JPDA -> EKF + GNN association first.** Docker Compose, not K8s.
- **Deterministic `msg_id`** (hash of raw payload) so retransmitted duplicates are identical -> dedupable.
- **MAVLink time**: packets carry boot-relative time only; the adapter estimates boot->UTC offset with a
  running-min one-way-delay filter (residual error = minimum network latency).
- **Dead-letter topic** for anything malformed; nothing is silently dropped.
- **Simulator impairments** (defaults on; `--clean` disables): ~0.5% loss, 1% duplicates, 0.4%
  malformed, up to 200 ms jitter (out-of-order), radar gross outliers + false alarms, EO class confusion.
  These are the raw material for Step 2 (cleaning).
- **Border convention**: synthetic line y=0 (east-west) near `BSP_ORIGIN_LAT/LON`; hostiles come from the south.

## Demo scenario (`demo`, 360 s)
friendly patrol (MAVLink + encrypted link) - `hostile_1` zero-RF, crosses border at 35 m, decelerates
and drops payload (ballistic + wind; landing point recorded as ground truth) - `hostile_2` on ISM 2.4 GHz,
no payload - 3 birds. `random_<seed>` scenarios generate varied incursions for ML training.

## Synthetic assumptions & known limitations (read before quoting any result)
- **All data is synthetic.** Every number in the data-quality report and the tracker evaluation is measured
  against the simulator's own ground truth. None of it is evidence about real sensors, real clutter or real
  adversaries.
- **Low-altitude radar blind spot (deliberate, UNVERIFIED against any real deployment).** The simulated radar
  (`bsp/sim/sensors.py`, `Radar.sample`) discards anything below 0.5 deg elevation. `hostile_2` flies at 28-50 m
  and sits at 0.2-0.37 deg from the radar, so radar never sees it; the camera's field of view does not cover it
  either, so only RF direction-finding and the third-party C-UAS alert detect it. `hostile_1` (zero-RF) is seen
  mostly by the camera, with sparse radar plots. We do NOT know whether the Army has this gap or already has a
  low-altitude sensor; this is a synthetic design choice kept on purpose so the fusion layer is exercised on
  bearing-only / cued targets. **Do not present it as a real Army capability gap.** The platform ingests
  third-party sensors through adapters, so a real gap-filler would be added as another adapter.
- **Acoustic picket line (`demo_acoustic`) is entirely ASSUMED physics.** 13 nodes, 400 m apart, ~250 m nominal range in
  quiet conditions, bearing sigma 6 deg, range shrinking with wind/ambient noise. Not validated against any device. Nodes
  are bearing-only (they hold tracks, they do not start them). `demo` has no acoustic nodes.
- **Drop-zone baseline numbers are simulator-relative.** The physics baseline (`python -m bsp.cli dropzone --data ./dataset --fit`)
  is fitted on train seeds to the simulator's decelerate-then-release approach, so its accuracy (held-out: ~87% of drops
  warned, median landing error ~25-40 m, 0.5% of bird tracks but most mimics alert) says how well it recovers the generator,
  not how well it would do on real drops.
- **The learned gate (N4) is trained on synthetic data and evaluated on the same generator.** It trades about 4 points of warning
  rate for fewer false alerts (86.7% -> 83.0% warned; 61 -> 46 alerting non-dropper tracks on 500 fresh default seeds; 149 -> 66
  with crossing birds). Drones that fly the approach and never release stay indistinguishable by kinematics (40 of 59 still alert).
- **Bird alerts are low partly because simulated birds never cross the border.** The drop-zone baseline only alerts on tracks
  that were seen south of the border and approached northbound (`require_inbound`); with default birds (born 1-3.5 km inside)
  that gives ~0.5% bird alerts, with birds flying in from the south (`random_bc`) ~4%. Real bird behaviour is unverified.
- **The ML dataset is generator-defined (`python -m bsp.cli dataset`).** Hostile behaviour is drawn from a stated mixture
  (55% drops around three seeded hotspots, 25% uniform off-hotspot, 20% non-droppers), launch points are tied to drop
  points, physics is ballistic fall + constant wind with no drag (payloads land only ~10-30 m from release). A model that
  recovers the hotspots or the drift is recovering the generator, not the world. Edge-case scenarios (`edge_*`) are
  likewise hand-built; the zero-RF / below-radar / no-cue case is detected by acoustic and camera but NOT tracked
  (bearing-only sensors cannot start a track).
- **Equal-latency assumption** in clock-skew estimation (sensors share the same network latency floor); skew is
  estimated relative to the ingest clock, not absolute time.
- **Bearing-only labels are ambiguous** (RF ~82% of rows): train only on `label_ambiguous == False`.
- **Reports assume one simulation run per lake** (truth is keyed by actor id).
- **Rule-based / simulated results are labelled as such.** Nothing here is a trained model until Step 3b+.

## Status
- Step 1 (pipeline) - done, verified live on Docker (Kafka + SeaweedFS + PostGIS).
  MinIO no longer publishes public images, so the compose file runs SeaweedFS as the S3 store on port 9000.
- Step 2 (cleaning) - done: dedupe, event-time reordering, radar gating, clock-skew correction, DuckDB lake
  views, labelled feature tables, truth-scored data-quality report (`make report`).
- Step 3a (fusion tracker) - done: 6-D EKF + optimal GNN association; tracks start from radar plots, ranged C-UAS
  alerts and blue-force self-reports, and are held by bearing-only RF/camera updates. Scored against truth
  (`make report`, section "Fused tracking"). Design limits: constant-velocity model, GNN (not JPDA),
  bearing-only targets need a ranging cue to be acquired, and their altitude rests on a documented
  low-altitude prior (40 +/- 60 m) because altitude is unobservable from bearing + range alone.
- Acoustic sensor (`demo_acoustic`) - done: simulated microphone-array nodes, adapter, registry, truth-scored evaluation
  (`scripts/acoustic_eval.py`) and fused-vs-dropped ablation (`scripts/acoustic_ablation.py`). Synthetic, assumed physics.
- ML dataset generator + edge-case scenarios - done (N1, N1a): mixture scenario, `bsp/dataset.py`, tethered / long-loiter /
  zero-RF-blind scenarios and `scripts/edge_eval.py`.
- Drop-zone harness + physics baseline - done (N2, N3): `bsp/dropzone/`, train/test split by seed, wind known vs unknown,
  false alerts by class.
- N4 learned gate - done: in-house boosted trees (`bsp/dropzone/trees.py`), JSON model with a content hash on every estimate,
  evaluated on 500 fresh seeds against the physics baseline; hotspot-prior and landing-residual variants rejected.
- Step 3b-3d - next: drone-vs-bird classifier, IFF, drop-zone prediction (3b -> 3c -> 3d).
