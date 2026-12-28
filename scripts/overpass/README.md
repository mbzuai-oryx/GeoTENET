# OpenStreetMap (Overpass) for AddPoisLayer

`AddPoisLayer` queries an Overpass API. The worker tries the endpoints in `OVERPASS_ENDPOINTS` in order (10 s connect
timeout, then the next one); `scripts/run_eval.sh` builds that list:

1. a local server started for the run, if `OVERPASS_DB_DIR` is set (`overpass_local.sh`);
2. else your own server, if `OVERPASS_URL` is set;
3. then the public servers in `OVERPASS_PUBLIC_ENDPOINTS` (overpass-api.de, maps.mail.ru, overpass.private.coffee).

On the OpenEarthAgent benchmark most map calls are answered from the per-record map cache
(`<data>/openearthagent/map_cache`); only calls that do not match a cached call reach Overpass (and Nominatim, through
osmnx, for place names). Public servers rate-limit and change over time, so the answers of those calls can vary.

## Without a local server

A new installation has no local server: a map call that is not in the map-tool cache goes to the public Overpass
servers above, and place names (GetAreaBoundary, through osmnx) always go to the public Nominatim service (at most one
request per second; it cannot be configured). Their answers follow today's OpenStreetMap and their rate limits.

## A frozen local server (the OpenStreetMap of the paper's runs)

The evaluation runs used a local Overpass server holding the OpenStreetMap planet of 2026-01-05 brought to
**2026-01-08T00:00:00Z** with the daily diffs (Overpass API 0.7.62.11, lz4 compression, no metadata; about 265 GB).
To rebuild it (about 90 GB of downloads and a day of processing):

1. Build Overpass API 0.7.62.11:
   ```bash
   wget https://dev.overpass-api.de/releases/osm-3s_v0.7.62.11.tar.gz && tar xzf osm-3s_v0.7.62.11.tar.gz
   cd osm-3s_v0.7.62.11*/ && ./configure --enable-lz4 --prefix="$OVERPASS_EXEC_DIR" && make install
   ```
2. Download the planet of 2026-01-05 (90.7 GB; mirror: `https://ftp5.gwdg.de/pub/misc/openstreetmap/planet.openstreetmap.org/pbf/`)
   and check it (md5 `01cbbc7d080abd966ba3f176a29b3ff6`):
   ```bash
   wget https://planet.openstreetmap.org/pbf/planet-260105.osm.pbf https://planet.openstreetmap.org/pbf/planet-260105.osm.pbf.md5
   md5sum -c planet-260105.osm.pbf.md5
   ```
3. Create the database from it (`osmium` converts the PBF file to the OSM XML that Overpass reads):
   ```bash
   osmium cat planet-260105.osm.pbf -f osm -o - | "$OVERPASS_EXEC_DIR/bin/update_database" --db-dir="$OVERPASS_DB_DIR" \
       --meta=no --compression-method=lz4 --map-compression-method=lz4
   ```
4. Apply the daily diffs 4864, 4865 and 4866 (2026-01-06 to 2026-01-08), and no later ones:
   ```bash
   mkdir -p diffs/000/004 && for n in 864 865 866; do for f in osc.gz state.txt; do
       wget -P diffs/000/004 https://planet.openstreetmap.org/replication/day/000/004/$n.$f; done; done
   ```
   then apply them with Overpass's `bin/apply_osc_to_db.sh diffs 4863 --meta=no` (see the
   [Overpass installation guide](https://wiki.openstreetmap.org/wiki/Overpass_API/Installation)) and stop it once
   `$OVERPASS_DB_DIR/replicate_id` reads 4866: `$OVERPASS_DB_DIR/osm_base_version` is then `2026-01-08T00:00:00Z`. Do
   not attach minutely updates: the point is a map that does not change between runs.
5. Set `overpass.exec_dir` and `overpass.db_dir` in `configs/geotenet.yaml`. `run_eval.sh` then runs
   `overpass_local.sh start` (database daemon + `overpass_http.py`, a small HTTP front end for the CGI interpreter on
   `127.0.0.1:${OVERPASS_PORT:-19870}`), watches it every 5 s, and `overpass_local.sh stop` at the end. Concurrent
   runs on one machine share one daemon (one per Overpass installation: shared-memory name `/osm3s_osm_base`).

Any other Overpass deployment works too: set the environment variable `OVERPASS_URL` to its base URL (ending in `/api`).
