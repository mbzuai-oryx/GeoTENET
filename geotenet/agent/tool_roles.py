"""Tool roles: the reviewer's texts name tools as <<tool:ROLE>> markers, resolved against the current catalogue."""
import functools
import re

# role -> (neutral phrase, adapter tools in preference order). Code-only table: the phrases may be shown (a prompt whose
# role the catalogue lacks; written without an article, as they stand where a tool name stood; a marker's |a / |the
# suffix adds the article where the phrase needs one), the adapter names reach a model only as the resolved name of a
# tool that is in the current catalogue.
ROLES = {
    # ---- OpenEarthAgent tools
    "detector": ("object detector", ("TextToBbox",)),
    "class_detector": ("fixed-class object detector", ("ObjectDetection",)),
    "region_reader": ("per-region visual reader", ("RegionAttributeDescription",)),
    "counter": ("object counter", ("CountGivenObject",)),
    "change_reader": ("change / damage reader", ("ChangeDetection",)),
    "describer": ("whole-image describer", ("ImageDescription",)),
    "text_reader": ("text reading", ("OCR",)),
    "calculator": ("calculator", ("Calculator",)),
    "solver": ("code solver", ("Solver",)),
    "web_search": ("web search", ("GoogleSearch",)),
    "annotator": ("text annotation", ("AddText",)),
    "box_drawer": ("box drawing", ("DrawBox",)),
    "plotter": ("chart plotting", ("Plot",)),
    "map_display": ("vector map display", ("DisplayOnMap",)),
    "index_display": ("index layer display", ("ShowIndexLayer",)),
    "geotiff_display": ("GeoTIFF display", ("DisplayOnGeotiff",)),
    "poi_query": ("map query", ("AddPoisLayer",)),
    "area_boundary": ("area boundary tool", ("GetAreaBoundary",)),
    "answer": ("final-answer action", ("Terminate",)),
    "object_segmenter": ("per-object segmenter", ("SegmentObjectPixels",)),
    # ---- DORA tools
    "centerline": ("centre-line extraction", ("vec.road_centerline_extraction",)),
    "length": ("length measurement", ("vec.length",)),
    "perimeter": ("perimeter measurement", ("vec.perimeter",)),
    "vector_clip": ("vector clip", ("vec.clip",)),
    "grid_split": ("grid split", ("ras.grid_windows",)),
    "loop": ("repeated block", ("tool.loop",)),
    "reduce": ("selection step", ("tool.reduce",)),
    "shortest_path": ("shortest-path search", ("vec.graph_shortest_path",)),
    "intersect": ("overlay", ("vec.intersect",)),
    "buffer": ("buffer", ("vec.buffer",)),
    "pixel_count": ("pixel count", ("ras.count_pixels",)),
    "world_to_pixel": ("coordinate-to-pixel conversion", ("poi.world_to_pixel",)),
    "zonal_stats": ("per-feature raster statistics", ("vec.raster_stats",)),     # executor list limit only
    "feature_filter": ("vector feature filter", ("vec.filter_by_area", "vec.filter_by_attribute", "poi.filter_by_attribute")),
    "name_search": ("search by feature name", ("poi.search_by_name",)),
    "name_filter_layer": ("layer conversion with a name filter", ("poi.to_vector",)),
    # ---- Earth-Bench tools
    "file_lister": ("file listing", ("get_filelist",)),
}

MARKER = re.compile(r"<<tool:([a-z_]+)(?:\|(a|the|A|The))?>>")      # optional article for the phrase
_CATALOGUE = None          # frozenset of tool names; None until set_catalogue / first use


def default_catalogue():
    """The active benchmark's tool schemas (tool_schemas.TOOL_SCHEMAS)."""
    from .tool_schemas import TOOL_SCHEMAS
    return frozenset(s["function"]["name"] for s in TOOL_SCHEMAS)


def set_catalogue(names):
    """The current tool catalogue (an iterable of tool names); None or empty -> this package's tool_schemas.py."""
    global _CATALOGUE
    names = frozenset(str(n) for n in names) if names else None
    _CATALOGUE = names if names else default_catalogue()
    _resolve.cache_clear()
    return _CATALOGUE


def catalogue():
    if _CATALOGUE is None:
        set_catalogue(None)
    return _CATALOGUE


@functools.lru_cache(maxsize=None)
def _resolve(role):
    names = catalogue()
    found = []
    for adapter in ROLES[role][1]:
        if adapter.endswith(".*"):
            if any(n.startswith(adapter[:-1]) for n in names):
                found.append(adapter)
        elif adapter in names:
            found.append(adapter)
    return tuple(found)


def tools(role):
    """Every adapter tool of the role in the current catalogue (preference order)."""
    return _resolve(role)


def tool(role):
    """The tool that plays the role in the current catalogue, or None."""
    found = _resolve(role)
    return found[0] if found else None


def has(*roles):
    return all(tool(r) for r in roles)


def phrase(role):
    return ROLES[role][0]


def name_or_phrase(role):
    return tool(role) or phrase(role)


ARTICLE_MARKER = re.compile(r"\b([Aa]n?) (?=<<tool:([a-z_]+)(?:\|[A-Za-z]+)?>>)")


def fill(text):
    """The text with every <<tool:ROLE>> marker replaced by the resolved tool name (or the role's phrase). Where the
    role's phrase stands in, an article 'a' / 'an' just before the marker is fitted to the phrase (a resolved tool name
    keeps the text as written). A marker's |a / |the suffix writes that article before the phrase ('a' fitted to 'an');
    with a resolved tool name it writes nothing."""
    if not isinstance(text, str) or "<<tool:" not in text:
        return text

    def article(m):
        role = m.group(2)
        if role not in ROLES or tool(role):
            return m.group(0)
        word = "an" if phrase(role)[:1].lower() in "aeiou" else "a"
        return (word.capitalize() if m.group(1)[0].isupper() else word) + " "
    def render(m):
        role, art = m.group(1), m.group(2)
        if role not in ROLES:
            return m.group(0)
        if tool(role) or not art:
            return name_or_phrase(role)
        word = "the" if art.lower() == "the" else ("an" if phrase(role)[:1].lower() in "aeiou" else "a")
        return (word.capitalize() if art[0].isupper() else word) + " " + phrase(role)
    text = ARTICLE_MARKER.sub(article, text)
    return MARKER.sub(render, text)


def fill_all(value):
    """fill() applied to a string, or to every string of a tuple / list / dict result (one level deep)."""
    if isinstance(value, str):
        return fill(value)
    if isinstance(value, tuple):
        return tuple(fill_all(v) if isinstance(v, (str, tuple, list)) else v for v in value)
    if isinstance(value, list):
        return [fill_all(v) if isinstance(v, (str, tuple, list)) else v for v in value]
    if isinstance(value, dict):
        return {k: fill(v) if isinstance(v, str) else v for k, v in value.items()}
    return value


def needs(*roles, optional=(), gate=False):
    unknown = [r for r in tuple(roles) + tuple(optional) if r not in ROLES]
    if unknown:
        raise KeyError(f"unknown tool roles {unknown}")

    def wrap(fn):
        @functools.wraps(fn)
        def rule(*args, **kwargs):
            if gate and not has(*roles):
                return None
            return fill_all(fn(*args, **kwargs))
        rule.roles, rule.optional_roles, rule.gated = tuple(roles), tuple(optional), bool(gate)
        return rule
    return wrap
