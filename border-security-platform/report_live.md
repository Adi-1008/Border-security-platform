# Data-quality report (synthetic data, scored against simulator ground truth)

## Volumes
| stage | rows |
|---|---|
| raw messages | 3949 |
| canonical | 6416 |
| clean | 6348 |
| gated | 6234 |
| late | 16 |
| rejected (radar gate) | 114 |
| dead-lettered | 16 |
| truth | 2091 |

## Conservation checks (nothing silently lost)
| check | result |
|---|---|
| clean msg_ids unique | True |
| canonical = clean + late + duplicates | True |
|   unaccounted rows | 0 |
| clean radar = gated radar + rejected | True |
|   unaccounted radar plots | 0 |

## Dedupe, ordering, lateness
| metric | value |
|---|---|
| duplicates removed | 52 (0.81%) |
| event-time inversions, canonical | 1255 |
| event-time inversions, clean | 0 |
| late fraction | 0.25% |

## Dead letters
16 messages; by exception: {'JSONDecodeError': 8, 'AdapterError': 8}

## Radar gate vs truth
| class | n | outcome rate |
|---|---|---|
| true targets kept | 1020 | 99.2% |
| false alarms rejected | 98 | 100.0% |
| range outliers rejected | 8 | 100.0% |

## Clock skew
| sensor | median offset applied (ms) | rows corrected / total |
|---|---|---|
| EO-01 | -3000.0 | 3300 / 3300 |
| RDR-01 | 1195.0 | 1126 / 1126 |

| sensor | truth match, raw timestamps | truth match, corrected |
|---|---|---|
| radar | 0.9098 | 0.913 |
| eo | 0.4902 | 1.0 |

_Radar match rate is insensitive to ~1 s skew (its 5-sigma gates absorb the target motion); EO is the sensitive check._

## Fused tracking vs truth (EKF + GNN, confirmed tracks, 1 Hz)
| actor | type | completeness | time to first track (s) | horiz RMSE (m) | 3-D RMSE (m) | ID switches |
|---|---|---|---|---|---|---|
| friendly_1 | friendly_drone | 0.986 | 5.0 | 1.1 | 1.1 | 0 |
| bird_1 | bird | 0.983 | 6.0 | 19.3 | 20.6 | 0 |
| bird_2 | bird | 0.981 | 7.0 | 17.2 | 21.1 | 0 |
| bird_3 | bird | 0.967 | 12.0 | 16.3 | 16.5 | 0 |
| hostile_1 | hostile_drone | 0.986 | 5.0 | 52.5 | 55.3 | 0 |
| hostile_2 | hostile_drone | 0.962 | 11.0 | 78.1 | 78.7 | 0 |

Off-target share of confirmed track-seconds: 0.5%; ghost tracks (off-target > half their life): 0; distinct track ids: 6; match gate 250 m (3-D).
_Altitude of targets seen only by bearing sensors rests on a documented low-altitude prior (40 +/- 60 m); horizontal error is the trustworthy number there._

## Sensor coverage per actor (unambiguous labels only)
| actor | type | radar | eo | rf | cuas |
|---|---|---|---|---|---|
| friendly_1 | friendly_drone | 305 | 326 | 94 | 68 |
| bird_1 | bird | 235 | 888 | 0 | 1 |
| bird_2 | bird | 224 | 0 | 0 | 0 |
| bird_3 | bird | 205 | 1138 | 1 | 0 |
| hostile_1 | hostile_drone | 43 | 930 | 0 | 80 |
| hostile_2 | hostile_drone | 0 | 0 | 114 | 115 |

Share of bearing-only/angular labels that are ambiguous (several actors in the error cone): {'eo': 0.0055, 'rf': 0.8203, 'cuas': 0.3367}
