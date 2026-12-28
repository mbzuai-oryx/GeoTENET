"""Tag probe after an empty map search: preset tags of the same kind of place that have named places here."""
import json
import re
import time

from functools import lru_cache

from . import DATA, GENERIC_VALUES, _presets, _words, is_known, lookup

EMPTY = re.compile(r"No matching features|No POIs found|not found inside study area", re.I)
MAX_TAGS = 6          # candidate tags checked per empty search
BUDGET_S = 60         # stop checking after this many seconds


def _kv(query):
    return {f"{k}={v}" for k, v in query.items()} if isinstance(query, dict) else set()


@lru_cache(maxsize=1)
def _preset_info():
    """Point/area presets only: (their tags, {tag: preset name}, {tag: ids of the presets using it}). A tag is named after
    the preset that has exactly that one tag, else after a one-tag preset that adds it (amenity=university is added by
    'University Grounds', education=university); tags sharing a preset mean the same kind of place."""
    presets = json.loads((DATA / "presets.min.json").read_text())
    names = json.loads((DATA / "en.min.json").read_text())["en"]["presets"]["presets"]
    places, named, added, groups = set(), {}, {}, {}
    for preset_id, preset in presets.items():
        if not {"point", "area"} & set(preset.get("geometry", [])):
            continue
        own = preset.get("tags", {})
        tags = {**own, **(preset.get("addTags") or {})}
        places.update(tags.items())
        for pair in tags.items():
            if pair[1] not in GENERIC_VALUES:
                groups.setdefault("=".join(pair), set()).add(preset_id)
        name = names.get(preset_id, {}).get("name")
        if len(own) == 1 and name and next(iter(own.values())) not in GENERIC_VALUES:
            pair = "=".join(next(iter(own.items())))
            if pair not in named or preset.get("searchable") is not False:
                named[pair] = name
            for extra in tags.items():
                if extra[1] not in GENERIC_VALUES:
                    added.setdefault("=".join(extra), name)
    return places, {**added, **named}, groups


def _concept_tags(concept):
    """Place tags of the presets matching the concept at its best level: tags that read as the concept first
    (school -> education=school before education=music_school), then tags sharing more words with it."""
    places = _preset_info()[0]
    found = [c for c in lookup(concept) if (c[1], c[2]) in places]
    if not found:
        return []
    target = _words(concept)
    words = set(target.split())
    best = [c for c in found if c[0] == found[0][0]]
    score = lambda c: (target not in (_words(c[2]), _words(c[1] + " " + c[2])),
                       -len(words & set(_words(c[1] + " " + c[2]).split())), not c[4])
    return [f"{c[1]}={c[2]}" for c in sorted(best, key=score)]


def _same_kind(groups, a, b):
    """Synonyms: at least half of the presets using either tag use both (amenity=university / education=university 1 of 2;
    railway=station / public_transport=station only 4 of 12, the latter also covers bus and ferry stations)."""
    x, y = groups.get(a, set()), groups.get(b, set())
    return bool(x & y) and len(x & y) >= 0.5 * len(x | y)


def _synonyms_by_places(found):
    """Keep the candidate order, but put synonyms (_same_kind) together, more named places first;
    counts never reorder tags of different kinds of place."""
    groups = _preset_info()[2]
    ordered, used = [], set()
    for i, (tag, _) in enumerate(found):
        if tag in used:
            continue
        same = [(t, n) for t, n in found[i:] if t not in used and (t == tag or _same_kind(groups, tag, t))]
        same.sort(key=lambda x: -x[1])
        ordered += same
        used.update(t for t, _ in same)
    return ordered


def candidates(query, layer_name):
    """Other preset tags (used for a point or an area) for the same kind of place, in order: 1 the tags of presets
    matching the layer name, then the query value; 2 each tag of a multi-tag query alone; 3 the query's value under
    another feature key; 4 a key used as the value (place_of_worship=yes -> amenity=place_of_worship); 5 the first
    candidates of the tag check when it left the tag unresolved."""
    _, _, feature_keys, _ = _presets()
    places = _preset_info()[0]
    qd = query if isinstance(query, dict) else {}
    values = [v for v in qd.values() if isinstance(v, str) and v not in GENERIC_VALUES]
    out = []
    for concept in [layer_name or ""] + values + ([] if qd else [str(query)]):     # 1
        out += _concept_tags(concept)
    if len(qd) > 1:                                                                 # 2
        out += [f"{k}={v}" for k, v in qd.items() if isinstance(v, str) and is_known(k, v)]
    for v in values:                                                                # 3
        for vv in dict.fromkeys((v, v.replace(" ", "_").lower())):
            out += [f"{k}={vv}" for k in sorted(feature_keys) if is_known(k, vv)]
    for k, v in qd.items():                                                         # 4
        if v in GENERIC_VALUES and not is_known(k, v):
            out += [f"{fk}={k}" for fk in sorted(feature_keys) if is_known(fk, k)]
    if qd:                                                                          # 5
        from . import ground_query
        for unresolved in ground_query(query, layer_name).unresolved:
            out += [c for c in unresolved.get("candidates") or [] if tuple(c.split("=", 1)) in places][:3]
    tried = _kv(query) if len(qd) <= 1 else set()   # a tag of a multi-tag query, alone, is a different search
    return [c for c in dict.fromkeys(out) if c not in tried and tuple(c.split("=", 1)) in places][:MAX_TAGS]


def _count(geom, query):
    """(features, named features) for a tag query inside geom, as AddPoisLayer would find them."""
    from osmnx._errors import InsufficientResponseError
    from geotenet.tools.online_workers import AddPoisLayer_worker as A
    query = {k: True if v == "*" else v for k, v in query.items()}
    try:
        pois = A.features_from_polygon_with_failover(geom, query)
    except InsufficientResponseError:
        return 0, 0
    if len(query) > 1:
        pois = A.filter_exact_tag_matches(pois, query)
    if pois.empty:
        return 0, 0
    names = pois.apply(A.get_name_row, axis=1)
    return len(pois), int((names != "").sum())


def probe(gpkg, query, layer_name, text):
    """(note for the observation, audit record) after an empty AddPoisLayer result; ("", None) when nothing to add."""
    if not EMPTY.search(str(text or "")) or not gpkg:
        return "", None
    import geopandas as gpd
    start = time.monotonic()
    geom = gpd.read_file(gpkg, layer="area_boundary").geometry.iloc[0]
    record = {"candidates": {}, "original": None}
    parts = []
    if isinstance(query, dict) and query:
        raw, named = _count(geom, query)
        record["original"] = [raw, named]
        if raw and not named:
            parts.append(f"{raw} feature(s) match {', '.join(sorted(_kv(query)))} here, but none has a name "
                         f"(the map search keeps named places only)")
    found, empty = [], []
    for tag in candidates(query, layer_name):
        if time.monotonic() - start > BUDGET_S:
            break
        k, v = tag.split("=", 1)
        try:
            raw, named = _count(geom, {k: v})
        except Exception as error:  # map service down: say nothing about this tag
            record["candidates"][tag] = f"error: {type(error).__name__}"
            continue
        record["candidates"][tag] = [raw, named]
        (found if named else empty).append((tag, named))
    found = _synonyms_by_places(found)
    record["order"] = [t for t, _ in found]
    if found:
        # Say what to do, with the exact query; no place counts (they pull the agent to the tag with more places) and
        # no list of empty tags
        named = _preset_info()[1]
        queries = [json.dumps(dict([t.split("=", 1)]), ensure_ascii=False) for t, _ in found]
        labels = [q + (f" ({named[t]})" if t in named else "") for q, (t, _) in zip(queries, found)]
        if len(queries) == 1:
            layer = f' and layer_name "{layer_name}"' if layer_name else ""
            parts.append(f"{labels[0]} has named places in this area. Search this layer again with query {queries[0]}"
                         f"{layer} before continuing with the plan")
        else:
            layer = f' (layer_name "{layer_name}")' if layer_name else ""
            parts.append(f"these tags have named places in this area: {', '.join(labels)}. Search this layer again{layer} "
                         f"with the one that matches the question before continuing with the plan")
    elif empty:
        parts.append(f"other tags for the same kind of place ({', '.join(t for t, _ in empty)}) have no named places "
                     f"in this area either")
    record["seconds"] = round(time.monotonic() - start, 1)
    return ("Note: " + ". ".join(parts) + ".") if parts else "", record
