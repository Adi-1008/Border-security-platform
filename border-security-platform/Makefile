.PHONY: install test dryrun up down init sim gateway cleaner gate track archive features report seed
install:   ; pip install -e ".[dev]"
test:      ; python -m pytest -q
dryrun:    ; python -m bsp.cli dryrun --lake ./lake          # no Docker needed
up:        ; docker compose -f infra/docker-compose.yml up -d
down:      ; docker compose -f infra/docker-compose.yml down
init:      ; python -m bsp.cli infra-init && python -m bsp.cli seed-postgis
gateway:   ; python -m bsp.cli gateway
cleaner:   ; python -m bsp.cli clean
gate:      ; python -m bsp.cli gate
features:  ; python -m bsp.cli features --sink local --lake ./lake
report:    ; python -m bsp.cli report --sink local --lake ./lake --out report.md
track:     ; python -m bsp.cli track
archive:   ; python -m bsp.cli archive --sink s3
sim:       ; python -m bsp.cli simulate --scenario demo --speed 5
