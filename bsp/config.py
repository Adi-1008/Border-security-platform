"""Central config. Everything is env-driven so cloud -> on-prem is a config swap."""
from __future__ import annotations
import os
from dataclasses import dataclass, field


def _e(name: str, default: str) -> str:
    return os.environ.get(name, default)


# Kafka topic names (single source of truth)
TOPIC_RAW_RADAR = "raw.radar"
TOPIC_RAW_RF = "raw.rf"
TOPIC_RAW_EO = "raw.eo"
TOPIC_RAW_MAVLINK = "raw.mavlink"
TOPIC_RAW_CUAS = "raw.cuas"
TOPIC_RAW_ACOUSTIC = "raw.acoustic"
RAW_TOPICS = [TOPIC_RAW_RADAR, TOPIC_RAW_RF, TOPIC_RAW_EO, TOPIC_RAW_MAVLINK, TOPIC_RAW_CUAS,
              TOPIC_RAW_ACOUSTIC]

TOPIC_CANONICAL = "telemetry.canonical"   # HOT PATH: consumed by fusion (Step 3+)
TOPIC_DEADLETTER = "telemetry.deadletter"  # malformed / unparseable raw messages
TOPIC_TRUTH = "sim.truth"                  # simulator ground truth (eval + ML labels only)
TOPIC_CLEAN = "telemetry.clean"            # Step 2: deduped + event-time ordered (fusion input)
TOPIC_LATE = "telemetry.late"              # Step 2: arrived after the watermark; kept for audit
TOPIC_GATED = "telemetry.gated"            # Step 2b: radar false alarms/outliers removed (fusion/ML input)
TOPIC_REJECTED = "telemetry.rejected"      # Step 2b: radar plots failing the persistence gate (audit)
TOPIC_TRACKS = "fusion.tracks"            # Step 3a: fused tracks (1 Hz per confirmed track)
ALL_TOPICS = RAW_TOPICS + [TOPIC_CANONICAL, TOPIC_DEADLETTER, TOPIC_TRUTH, TOPIC_CLEAN, TOPIC_LATE,
                           TOPIC_GATED, TOPIC_REJECTED, TOPIC_TRACKS]


@dataclass(frozen=True)
class Settings:
    kafka_bootstrap: str = field(default_factory=lambda: _e("BSP_KAFKA", "localhost:9092"))
    s3_endpoint: str = field(default_factory=lambda: _e("BSP_S3_ENDPOINT", "http://localhost:9000"))
    s3_access_key: str = field(default_factory=lambda: _e("BSP_S3_ACCESS_KEY", "minioadmin"))
    s3_secret_key: str = field(default_factory=lambda: _e("BSP_S3_SECRET_KEY", "minioadmin"))
    s3_bucket: str = field(default_factory=lambda: _e("BSP_S3_BUCKET", "bsp-lake"))
    pg_dsn: str = field(default_factory=lambda: _e(
        "BSP_PG_DSN", "postgresql://bsp:bsp@localhost:5432/bsp"))
    # synthetic theatre origin (lat, lon). Configurable; default is an arbitrary demo location.
    origin_lat: float = field(default_factory=lambda: float(_e("BSP_ORIGIN_LAT", "30.0")))
    origin_lon: float = field(default_factory=lambda: float(_e("BSP_ORIGIN_LON", "75.0")))


settings = Settings()
