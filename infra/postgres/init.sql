CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS sensors (
  sensor_id text PRIMARY KEY, sensor_type text NOT NULL, geom geography(PointZ, 4326) NOT NULL);

-- Border line, buffer zone, restricted areas used by Tier-3 IFF rules (Step 3)
CREATE TABLE IF NOT EXISTS geofences (
  id serial PRIMARY KEY, name text UNIQUE NOT NULL, kind text NOT NULL,  -- border|buffer|restricted|corridor
  geom geography(Polygon, 4326) NOT NULL, min_alt_m real, max_alt_m real);
CREATE INDEX IF NOT EXISTS geofences_gix ON geofences USING gist (geom);

-- Pre-approved friendly flight corridors (Tier-1 IFF rule)
CREATE TABLE IF NOT EXISTS friendly_corridors (
  id serial PRIMARY KEY, name text UNIQUE NOT NULL, geom geography(Polygon, 4326) NOT NULL,
  active_from time, active_to time);

-- Historical seizures / drop sites: features for the drop-zone model + intelligence context
CREATE TABLE IF NOT EXISTS seizures (
  id serial PRIMARY KEY, seized_at timestamptz NOT NULL, geom geography(Point, 4326) NOT NULL,
  payload_kg real, launch_corridor text);
CREATE INDEX IF NOT EXISTS seizures_gix ON seizures USING gist (geom);

-- Fused tracks (written by the fusion service, Step 3)
CREATE TABLE IF NOT EXISTS tracks (
  track_id text NOT NULL, t timestamptz NOT NULL, geom geography(PointZ, 4326) NOT NULL,
  vel_e real, vel_n real, vel_u real, cls text, iff text, confidence real,
  PRIMARY KEY (track_id, t));
CREATE INDEX IF NOT EXISTS tracks_gix ON tracks USING gist (geom);
