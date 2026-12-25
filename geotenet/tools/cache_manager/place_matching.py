"""Is a requested GetAreaBoundary area the same as a record's cached area?"""

import math
import re
import threading
import time
import unicodedata

BUFFER = re.compile(r"(.*)_buffer([0-9]+(?:\.[0-9]+)?)m")
NUMBER = r"\s*(-?\d+(?:\.\d+)?)\s*"
BOX = re.compile(r"^\(" + ",".join([NUMBER] * 4) + r"\)$")
BOX_TOLERANCE = 1e-3
MIN_IOU = 0.8
_GEOCODED = {}  # requested name -> geometry (EPSG:4326) or None, for this process only
_LOCK = threading.Lock()
_LAST_LOOKUP = [0.0]


def split_buffer(value):
    match = BUFFER.fullmatch(str(value).strip())
    return (match[1], float(match[2])) if match else (str(value).strip(), None)


def _norm(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[\W_]+", "", text.lower())


def exact_match(stored, requested):
    (s, sb), (r, rb) = split_buffer(stored), split_buffer(requested)
    return sb == rb and re.sub(r"[\W_]+", "", s.lower()) == re.sub(r"[\W_]+", "", r.lower())


def name_match(stored, requested):
    (s, sb), (r, rb) = split_buffer(stored), split_buffer(requested)
    if sb != rb or BOX.match(s) or BOX.match(r):
        return False
    s_parts = [p for p in map(_norm, s.split(",")) if p]
    r_parts = [p for p in map(_norm, r.split(",")) if p]
    if not s_parts or not r_parts or s_parts[0] != r_parts[0]:
        return False
    rest_s, rest_r = set(s_parts[1:]), set(r_parts[1:])
    return rest_s <= rest_r or rest_r <= rest_s


def box_match(stored, requested):
    (s, sb), (r, rb) = split_buffer(stored), split_buffer(requested)
    ms, mr = BOX.match(s), BOX.match(r)
    if sb != rb or not ms or not mr:
        return False
    return all(abs(float(a) - float(b)) <= BOX_TOLERANCE for a, b in zip(ms.groups(), mr.groups()))


def _geocode(name, timeout=30):
    """First polygon geometry for `name` (osmnx.geocode_to_gdf, as GetAreaBoundary), memoised in memory only."""
    with _LOCK:
        if name in _GEOCODED:
            return _GEOCODED[name]
        import osmnx as ox
        saved = (ox.settings.use_cache, ox.settings.requests_timeout)
        ox.settings.use_cache, ox.settings.requests_timeout = False, timeout  # nothing downloaded is kept on disk
        try:
            wait = 1.0 - (time.time() - _LAST_LOOKUP[0])  # public Nominatim: at most one request per second
            if wait > 0:
                time.sleep(wait)
            geometry = ox.geocode_to_gdf(name).to_crs("EPSG:4326").geometry.union_all()
        except Exception:
            geometry = None
        finally:
            _LAST_LOOKUP[0] = time.time()
            ox.settings.use_cache, ox.settings.requests_timeout = saved
        _GEOCODED[name] = geometry
        return geometry


def _buffered(geometry, buffer_m):
    """The GetAreaBoundary buffer (metres in EPSG:3857, as the tool and the references do)."""
    import geopandas as gpd
    if not buffer_m or buffer_m <= 0:
        return geometry
    return gpd.GeoSeries([geometry], crs="EPSG:4326").to_crs("EPSG:3857").buffer(buffer_m).to_crs("EPSG:4326").iloc[0]


def map_iou(stored_geometry, requested):
    """IoU of the cached area (EPSG:4326) with the requested place geocoded and buffered like the tool; None if the
    name cannot be geocoded or is a box."""
    import geopandas as gpd
    name, buffer_m = split_buffer(requested)
    if BOX.match(name):
        return None
    geometry = _geocode(name)
    if geometry is None or geometry.is_empty:
        return None
    a = gpd.GeoSeries([_buffered(geometry, buffer_m)], crs="EPSG:4326").to_crs("EPSG:3857").iloc[0]
    b = gpd.GeoSeries([stored_geometry], crs="EPSG:4326").to_crs("EPSG:3857").iloc[0]
    union = a.union(b).area
    return a.intersection(b).area / union if union > 0 and math.isfinite(union) else None


def match(stored_name, stored_geometry, requested, use_map=True):
    """-> (kind, detail) with kind in exact/name/box/map, or (None, detail)."""
    if exact_match(stored_name, requested):
        return "exact", None
    if name_match(stored_name, requested):
        return "name", None
    if box_match(stored_name, requested):
        return "box", None
    if use_map and split_buffer(stored_name)[1] == split_buffer(requested)[1] and stored_geometry is not None:
        iou = map_iou(stored_geometry, requested)
        if iou is not None and iou >= MIN_IOU:
            return "map", round(iou, 3)
        return None, iou
    return None, None
