import argparse
import uuid
import os
import random
import re
import signal
import time
from contextlib import contextmanager

import pandas as pd
import geopandas as gpd
import osmnx as ox
import osmnx._http as ox_http
import osmnx._overpass as ox_overpass
import requests
from datetime import datetime
from osmnx._errors import InsufficientResponseError, ResponseStatusCodeError

from geotenet.tools.online_workers.base_tool_worker import BaseToolWorker
from geotenet.tools.utils.server_utils import build_logger

CRS = "EPSG:4326"

worker_id = str(uuid.uuid4())[:6]
logger = build_logger(__file__, f"AddPoisLayer_worker_{worker_id}.log")

# Public Overpass servers, tried in order. overpass.kumi.systems is the same machine as private.coffee, so it adds
# nothing; maps.mail.ru is an independent mirror that answered during outages of the others.
DEFAULT_OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
    "https://overpass.private.coffee/api",
)
# OVERPASS_ENDPOINTS (comma-separated .../api URLs) replaces the list; evaluations put the local frozen server
# (scripts/overpass/overpass_local.sh) first and keep the public ones as fallbacks.
OVERPASS_ENDPOINTS = tuple(
    url.strip().rstrip("/") for url in os.environ.get("OVERPASS_ENDPOINTS", "").split(",") if url.strip()
) or DEFAULT_OVERPASS_ENDPOINTS
OVERPASS_REQUEST_TIMEOUT = 55   # HTTP read timeout and the query's own [timeout:] on the server
OVERPASS_CONNECT_TIMEOUT = 10   # a server that never accepts the connection fails fast
OVERPASS_ATTEMPT_TIMEOUT = 60   # hard cap for one server attempt
OVERPASS_TOTAL_BUDGET = 185     # all attempts of one call; below the tool manager's 200 s AddPoisLayer limit
OVERPASS_MIN_ATTEMPT = 15       # do not start an attempt with less time than this left
OVERPASS_ROUNDS = 2             # passes over the server list while the budget lasts


class OverpassAttemptTimeout(TimeoutError):
    """Raised when one Overpass endpoint exceeds its attempt deadline."""


class OverpassRemark(RuntimeError):
    """The server answered 200 but stopped the query (timeout / memory): an empty result is not 'no features'."""


class OverpassBusy(RuntimeError):
    """The server answered 429 (rate limit) or 504 (overloaded): try the next server now."""


def _overpass_timeout_handler(signum, frame):
    raise OverpassAttemptTimeout("Overpass endpoint exceeded its attempt deadline")


def _checked_overpass_request(data):
    """osmnx's Overpass request (same cache, headers and DNS pinning) without its hidden waits.

    osmnx sleeps 55 s and retries on 429/504, and uses one timeout for connecting and reading; under a 60 s attempt
    cap either one used up the whole attempt. Here a server that does not connect fails after 10 s, a busy one
    at once, and a server-side stop (remark) is an error rather than an empty result.
    """
    ox_http._config_dns(ox.settings.overpass_url)
    url = ox.settings.overpass_url.rstrip("/") + "/interpreter"
    prepared_url = str(requests.Request("GET", url, params=data).prepare().url)
    cached = ox_http._retrieve_from_cache(prepared_url)
    if isinstance(cached, dict):
        return cached
    response = requests.post(url, data=data, timeout=(OVERPASS_CONNECT_TIMEOUT, ox.settings.requests_timeout),
                             headers=ox_http._get_http_headers(), **ox.settings.requests_kwargs)
    if response.status_code in (429, 504):
        raise OverpassBusy(f"{ox.settings.overpass_url} responded {response.status_code} {response.reason}")
    response_json = ox_http._parse_response(response)
    if not isinstance(response_json, dict):
        raise InsufficientResponseError("Overpass API did not return a dict of results.")
    remark = response_json.get("remark")
    if remark and re.search(r"runtime error|timed out|timeout|out of memory|dispatcher", str(remark), re.I):
        raise OverpassRemark(f"server stopped the query: {remark}")
    ox_http._save_to_cache(prepared_url, response_json, response.ok)  # osmnx never caches remarked answers
    return response_json


ox_overpass._overpass_request = _checked_overpass_request  # osmnx looks the name up at call time


@contextmanager
def overpass_endpoint_attempt(endpoint, seconds=OVERPASS_ATTEMPT_TIMEOUT):
    """Temporarily configure OSMnx and bound the complete endpoint attempt."""
    previous = (ox.settings.overpass_url, ox.settings.requests_timeout, ox.settings.overpass_rate_limit)
    previous_handler = signal.getsignal(signal.SIGALRM)

    ox.settings.overpass_url = endpoint
    ox.settings.requests_timeout = OVERPASS_REQUEST_TIMEOUT
    # osmnx first reads the server's /status page and, if that fails, sleeps 60 s: longer than the attempt, so a
    # server with a broken status page always failed even when its query endpoint worked.
    ox.settings.overpass_rate_limit = False
    signal.signal(signal.SIGALRM, _overpass_timeout_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
        ox.settings.overpass_url, ox.settings.requests_timeout, ox.settings.overpass_rate_limit = previous


def features_from_polygon_with_failover(geom, query):
    """Try the Overpass endpoints in turn (up to two rounds) within one time budget; the only retry layer for map
    outages."""
    failures = []
    transient_errors = (
        OverpassAttemptTimeout,
        OverpassRemark,
        OverpassBusy,
        requests.RequestException,
        ResponseStatusCodeError,
    )
    deadline = time.monotonic() + OVERPASS_TOTAL_BUDGET

    for _ in range(OVERPASS_ROUNDS):
        for endpoint in OVERPASS_ENDPOINTS:
            if failures:
                time.sleep(random.uniform(1.0, 3.0))  # small jittered pause before the next attempt
            remaining = int(deadline - time.monotonic())
            if remaining < OVERPASS_MIN_ATTEMPT:
                break
            try:
                with overpass_endpoint_attempt(endpoint, min(OVERPASS_ATTEMPT_TIMEOUT, remaining)):
                    return ox.features_from_polygon(geom, query).to_crs(CRS)
            except transient_errors as error:
                failures.append((endpoint, error))
                logger.warning(f"Overpass endpoint {endpoint} failed: {error}")

    details = "; ".join(
        f"{endpoint}: {error}" for endpoint, error in failures
    )
    raise RuntimeError(f"Map service unavailable: all Overpass endpoints failed. {details}") from failures[-1][1]


def clean_for_gpkg(gdf):
    gdf = gdf.copy()
    gdf.columns = gdf.columns.str.lower().str[:30]
    gdf = gdf.loc[:, ~gdf.columns.duplicated()]
    return gdf

def get_name_row(row):
    """Return best display name for OSM features in GeoDataFrame (no pandas)."""
    fields = row.index
    # Priority: name:en > name
    for key in ("name:en", "name"):
        if key in fields:
            val = row.get(key, "")
            if pd.notna(val) and str(val).strip():
                return str(val)
    # Any other name:* field
    for key in fields:
        if key.startswith("name"):
            val = row.get(key, "")
            if pd.notna(val) and str(val).strip():
                return str(val)
    return ""


def get_osm_identifier(feature_index):
    """Build a stable identifier from an OSM feature index."""
    if isinstance(feature_index, tuple) and len(feature_index) >= 2:
        return f"osm_{feature_index[0]}_{feature_index[1]}"
    return f"osm_{feature_index}"


def filter_exact_tag_matches(pois, query):
    """Keep features that exactly match every key-value pair in query (True: the key with any value)."""
    matches = pd.Series(True, index=pois.index, dtype=bool)
    for key, value in query.items():
        if key not in pois.columns:
            return pois.iloc[0:0].copy()
        matches &= pois[key].notna() if value is True else pois[key].notna() & pois[key].eq(value)
    return pois.loc[matches].copy()


def select_nearest_to_boundary_center(pois, area_gdf, count):
    """Sort POIs by metric distance to the boundary centroid and retain count."""
    if count is None:
        return pois
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("count must be a positive integer")
    if pois.empty:
        return pois

    metric_crs = area_gdf.estimate_utm_crs()
    boundary_center = area_gdf.to_crs(metric_crs).geometry.union_all().centroid
    metric_pois = pois.to_crs(metric_crs)

    ranked = pois.copy()
    ranked["_distance_to_boundary_center"] = (
        metric_pois.geometry.centroid.distance(boundary_center).to_numpy()
    )
    ranked["_osm_sort_key"] = [get_osm_identifier(index) for index in ranked.index]
    ranked = ranked.sort_values(
        ["_distance_to_boundary_center", "_osm_sort_key"], kind="stable"
    ).head(count)
    return ranked.drop(columns=["_distance_to_boundary_center", "_osm_sort_key"])


def add_pois_layer(gpkg, query, layer_name, count=None):
    """
    Add POIs into GeoPackage from OSM
    Ensures features fall inside boundary polygon stored in layer "area_boundary".

    Parameters
    ----------
    gpkg : str
        Path to GeoPackage
    query : dict or str
        - dict: tags (e.g., {"amenity": "hospital"})
        - str: single POI name (e.g., "Charité Hospital, Berlin")
    layer_name : str
        New layer name to save in GeoPackage
    count : int, optional
        Maximum number of POIs to retain, ordered nearest to the area-boundary
        centroid.

    Returns
    -------
    str
        Name of the created layer.
    """
    # Load boundary
    area_gdf = gpd.read_file(gpkg, layer="area_boundary")
    geom = area_gdf.geometry.iloc[0]

    if isinstance(query, dict):  # "*" (any value, as in the OSM wiki) is osmnx's True
        query = {key: True if value == "*" or (isinstance(value, list) and "*" in value) else value
                 for key, value in query.items()}
    is_compound_query = isinstance(query, dict) and len(query) > 1
    if isinstance(query, dict):  # tags
        for key, value in query.items():
            if not (
                isinstance(value, (str, bool)) or
                (isinstance(value, list) and all(isinstance(v, str) for v in value))
            ):
                raise ValueError(
                    f"Invalid query value for key '{key}': "
                    f"must be str, bool, or list[str], got {type(value).__name__}"
                )

        pois = features_from_polygon_with_failover(geom, query)
        if is_compound_query:
            pois = filter_exact_tag_matches(pois, query)

    elif isinstance(query, str):  # name
        pois = ox.geocode_to_gdf(query).to_crs(CRS)
        pois = pois[pois.geometry.within(geom)]
        if pois.empty:
            raise ValueError(f"POI '{query}' not found inside study area.")

    else:
        raise ValueError("query must be dict or str for OSM")
    
    pois["display_name"] = pois.apply(get_name_row, axis=1)
    pois = pois[pois["display_name"] != ""]

    if pois.empty:
        raise ValueError(f"No POIs found for {query} inside boundary.")
    
    # Deduplicate by name → keep first occurrence
    pois = pois.drop_duplicates(subset="display_name", keep="first")
    pois = select_nearest_to_boundary_center(pois, area_gdf, count)

    # Clean and save
    pois = clean_for_gpkg(pois)
    pois.to_file(gpkg, layer=layer_name, driver="GPKG")
    return layer_name, len(pois)

class AddPoisLayerWorker(BaseToolWorker):
    def __init__(self,
                 controller_addr,
                 worker_addr="auto",
                 worker_id=worker_id,
                 no_register=False,
                 model_name="AddPoisLayer",
                 host="0.0.0.0",
                 port=None,
                 limit_model_concurrency=5,
                 model_semaphore=None,
                 wait_timeout=120.0,
                 task_timeout=30.0,
                 ):
        super().__init__(
            controller_addr,
            worker_addr,
            worker_id,
            no_register,
            None,
            None,
            model_name,
            False,
            False,
            "cpu",
            limit_model_concurrency,
            host,
            port,
            model_semaphore,
            wait_timeout,
            task_timeout,
        )

    def init_model(self):
        logger.info("AddPoisLayerWorker does not need a model. Ready to run.")

    def generate(self, params):
        required_keys = ("gpkg", "query", "layer_name")

        if any(k not in params for k in required_keys):
            missing = [k for k in required_keys if k not in params]
            txt_e = f"Missing required parameter(s): {', '.join(missing)}"
            logger.error(txt_e)
            return {"text": txt_e, "error_code": 2}

        gpkg = params.get("gpkg")
        query = params.get("query")
        layer_name = params.get("layer_name")
        count = params.get("count")

        if not os.path.exists(gpkg):
            txt_e = f"GeoPackage not found"
            logger.error(txt_e)
            return {"text": txt_e, "error_code": 3}
        
        try:
            layer,len = add_pois_layer(gpkg, query, layer_name, count)
            gpkg_name = os.path.basename(gpkg)
            txt = f"Saved {len} POIs to layer '{layer}' in {gpkg_name}"
            return {"text": txt, "error_code": 0}

        except Exception as e:
            txt_e = f"Error in AddPoisLayer: {e}"
            logger.error(txt_e)
            return {"text": txt_e, "error_code": 1}


    def get_tool_instruction(self):
        instruction = {
            "type": "function",
            "function": {
                "name": "AddPoisLayer",
                "description": "Adds named Points of Interest (POIs) into a GeoPackage inside the area boundary. Multiple query fields must all match. Optional count keeps the nearest matches to the area-boundary centroid.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "gpkg": {"type": "string", "description": "Path to the GeoPackage."},
                        "query": {"type": "object", "description": "OSM query as a dict; multiple fields use AND matching. A POI name string is also accepted."},
                        "layer_name": {"type": "string", "description": "Layer name for saving POIs."},
                        "count": {"type": "integer", "minimum": 1, "description": "Optional maximum number of POIs. Results are ordered by metric distance to the area-boundary centroid and the nearest count are retained."}
                    },
                    "required": ["gpkg", "query", "layer_name"]
                }
            }
        }
        return instruction


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20018)
    parser.add_argument("--worker-address", type=str, default="auto")
    parser.add_argument("--controller-address", type=str, default="http://localhost:20001")
    parser.add_argument("--model-name", type=str, default="AddPoisLayer")
    parser.add_argument("--limit-model-concurrency", type=int, default=5)
    parser.add_argument("--no-register", action="store_true")
    args = parser.parse_args()
    logger.info(f"args: {args}")

    worker = AddPoisLayerWorker(
        controller_addr=args.controller_address,
        worker_addr=args.worker_address,
        worker_id=worker_id,
        no_register=args.no_register,
        model_name=args.model_name,
        limit_model_concurrency=args.limit_model_concurrency,
        host=args.host,
        port=args.port,
    )
    worker.run()
