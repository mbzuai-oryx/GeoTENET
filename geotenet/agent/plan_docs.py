"""Tool documentation for the reviewer's plan comparison (OSM tagging presets, spatial-relation definitions)."""
import collections
import json
import re
from functools import lru_cache

from .osm_tags import GENERIC_VALUES, _presets, _words, ground_query, is_known, lookup
from .tool_contracts import TOOL_CONTRACTS


def training_plans_path():
    """The planner's training plans (as plan_examples reads them), or None on a benchmark without training plans."""
    from .plan_examples import DEFAULT_PATH, uses_training_plans
    return DEFAULT_PATH if uses_training_plans() else None


STOP = {"nearest", "near", "walk", "walking", "minute", "hour", "distance", "closest", "average", "area", "meter", "metre",
        "buffer", "radius", "each", "other", "within", "outside", "which", "find", "more", "than", "away", "from", "the",
        "and", "are", "how", "many", "map", "coverage", "speed", "km", "assume", "total", "number", "count", "pair",
        "travel", "time", "route", "path", "image", "visualize", "display", "medical"}
TAG = re.compile(r"\b([a-z_]+(?::[a-z_]+)?)=([A-Za-z0-9_\-]+|\*)")
MAX_PHRASE, MAX_TAGS = 3, 4


US = {"centre": "center", "theatre": "theater", "harbour": "harbor", "neighbourhood": "neighborhood", "jewellery": "jewelry",
      "tyre": "tire", "colour": "color", "storey": "story"}     # the presets' names are in US English
US_PHRASES = {"fuel station": "gas station", "petrol station": "gas station", "car park": "parking lot"}


SUFFIXES = {"ground", "building", "counter", "complex", "area", "site", "terminal"}   # generic facility words


def _bare(name):
    """A preset name's alternatives without generic facility words: 'Hospital Grounds' -> {'hospital'},
    'Preschool / Kindergarten Grounds' -> {'preschool', 'kindergarten'}, 'Sports Center / Complex' -> {'sport center'}."""
    out = set()
    for part in name.split("/"):
        words = [w for w in _words(part).split() if w not in SUFFIXES]
        if words:
            out.add(" ".join(words))
    return out


def _hits(phrase):
    """Preset tags for a phrase: presets named (or aliased) exactly so; otherwise presets whose name is the phrase
    plus only a generic facility word (Hospital Grounds, College Building, Pharmacy Counter), never a qualified name
    (Marine Fuel Station, Water Well, Veterinary Pharmacy: a different kind of place)."""
    us = " ".join(US.get(w, w) for w in phrase.split())
    for variant in dict.fromkeys((phrase, us, US_PHRASES.get(us, us))):
        exact = [c for c in lookup(variant) if c[0] <= 1]
        if exact:
            return exact
        named = [c for c in lookup(variant) if c[0] == 2 and variant in _bare(c[3])]
        if named:
            return named
    return []


def concepts(question):
    """[(phrase, [(preset name, own tags, added tags)])] for the places named in the question."""
    raw = re.findall(r"[A-Za-z0-9]+", question.replace("_", " "))
    words = [_words(w) for w in raw]
    used, found = set(), []
    for n in range(MAX_PHRASE, 0, -1):
        for i in range(len(words) - n + 1):
            span = range(i, i + n)
            if any(j in used for j in span) or not all(words[j] for j in span):
                continue
            phrase = " ".join(words[j] for j in span)
            if n == 1 and (phrase in STOP or len(phrase) < 3 or phrase.isdigit()):
                continue
            if i > 0 and all(raw[j][:1].isupper() for j in span):
                continue                       # proper name: every word capitalised and not the question's first word
            if phrase in {p for p, _ in found}:
                used.update(span)
                continue
            hits = _hits(phrase)
            if not hits:
                continue
            presets = {}
            for _, key, value, name, own in hits:
                entry = presets.setdefault(name, ([], []))
                entry[0 if own else 1].append(f"{key}={value}")
            found.append((phrase, [(name, own, added) for name, (own, added) in list(presets.items())[:MAX_TAGS]]))
            used.update(span)
    return found


def question_block(question):
    lines = []
    for phrase, presets in concepts(question):
        parts = []
        for name, own, added in presets:
            text = f"{', '.join(dict.fromkeys(own)) or ', '.join(dict.fromkeys(added))} (preset '{name}'"
            text += f"; the preset also adds {', '.join(dict.fromkeys(added))})" if own and added else ")"
            parts.append(text)
        lines.append(f"- {phrase}: " + "; ".join(parts))
    return "\n".join(lines)


def _preset_names(key, value):
    *_, entries = _presets()
    return [name for name, tags, primary, _ in entries if (key, value) in primary][:2] or \
           [name for name, tags, primary, _ in entries if tags.get(key) == value][:2]


def tag_lines(plan, label):
    """Validity of every tag in the plan's AddPoisLayer steps (plan = list of step dicts)."""
    lines, seen = [], set()
    for step in plan or []:
        if not isinstance(step, dict) or "AddPoisLayer" not in (step.get("candidate_tools") or []):
            continue
        for key, value in TAG.findall(step.get("instruction") or ""):
            if (key, value) in seen or value in GENERIC_VALUES:
                continue
            seen.add((key, value))
            where = f"{label} {step.get('step_id') or ''}".strip()
            if is_known(key, value):
                names = _preset_names(key, value)
                lines.append(f"- {key}={value} ({where}): a preset tag" + (f" (preset '{names[0]}')" if names else ""))
                continue
            grounded = ground_query({key: value})
            if grounded.changes:
                change = grounded.changes[0]
                lines.append(f"- {key}={value} ({where}): NOT a preset tag; the presets use {change['to']} "
                             f"(preset '{change['preset']}')")
            elif grounded.unresolved:
                lines.append(f"- {key}={value} ({where}): NOT a preset tag; preset tags for it: "
                             + ", ".join(grounded.unresolved[0]["candidates"][:5]))
            else:
                lines.append(f"- {key}={value} ({where}): NOT a preset tag (no preset matches it)")
    return lines


QUERY_MATCHING = ("The map query tool matches every field of one query together ('Multiple query fields use AND "
                  "matching'; a list value matches any of its values), so every added field narrows the result. A tag "
                  "fix you propose names one preset tag for the place, under its main key; add a second field only "
                  "when the question names a subtype that this field expresses (for example a sport for a pitch). This "
                  "is about the fixes you write: a plan's own query with several fields is not a problem by itself.")


def compare_block(question, plan, reference_plan):
    parts = []
    places = question_block(question)
    if places:
        parts.append("Preset tags for the places named in the question:\n" + places)
    checks = tag_lines(plan, "plan") + tag_lines(reference_plan, "reference")
    if checks:
        parts.append("Tags used by the plan and the reference:\n" + "\n".join(checks))
    parts.append(QUERY_MATCHING)
    return "\n\n".join(parts)


# Documentation that belongs to a tool (part of its contract), keyed by the tool's role (agent/tool_roles.py), so a
# document reaches the reviewer on every catalogue that has a tool in that role (one table for every catalogue).
TOOL_DOCS = {"poi_query": "osm"}


def doc_tools(doc):
    """The current catalogue's tools that own a document (their role's TOOL_DOCS entry)."""
    from . import tool_roles
    return {name for role, d in TOOL_DOCS.items() if d == doc for name in tool_roles.tools(role)}


NUM = r"\d+(?:\.\d+)?\s*-?\s*(?:m|meters?|metres?|km|kilometers?|px|pixels?)\b"
CONDITION = re.compile(rf"(?:within|inside|around|expand(?:ed|ing)?|surrounding)\b[^.?;]{{0,60}}?{NUM}"
                       rf"|{NUM}\s*(?:radius|buffer|around|surrounding|vicinity|neighbou?rhood)|(?:radius|buffer) of\s*{NUM}", re.I)

BOX_TOOLS = frozenset(name for name, c in TOOL_CONTRACTS.items() if "pixel_regions" in c.produced_outputs)
VISUAL_TOOLS = frozenset(name for name, c in TOOL_CONTRACTS.items() if c.produced_outputs == ("image",))

SPATIAL_HEAD = """SPATIAL RELATIONS (GIS definitions: OGC Simple Features distance = the shortest distance between two geometries, buffer(D) = all points within distance D of a geometry; PostGIS ST_DWithin / ST_Buffer):
- A neighbourhood condition ("B within D of A", "B in a D radius of A", "around A within D", "expand D around A", "A close to B (within D)") is about the region within D of A's footprint: A's bounding box expanded by D/GSD pixels on every side (A's buffer). Examine that region with a tool that accepts a bounding box (see the tool catalogue), or detect B over the image and keep the boxes that meet the expanded box. Comparing a centre-to-centre distance with D is a different, stricter test: it misses objects beside a large A."""


def tools(plan):
    return {t for step in plan or [] if isinstance(step, dict) for t in (step.get("candidate_tools") or [])}


@lru_cache(maxsize=1)
def distance_convention(path=None, share=0.9, minimum=50):
    """How the system's training plans measure a distance between two objects, from the words of their distance
    steps: one sentence when one convention clearly dominates, else empty."""
    path = path or training_plans_path()
    if not path:
        return ""
    counts = collections.Counter()
    for row in json.load(open(path)):
        try:
            plan = json.loads(row["conversation"][1]["value"]).get("global_plan") or []
        except (ValueError, KeyError, IndexError, AttributeError):
            continue
        for step in plan:
            text = (step.get("instruction") or "").lower()
            if "distance" not in text or not set(step.get("candidate_tools") or []) & {"Solver", "Calculator"}:
                continue
            if re.search(r"centroid|centre|center", text):
                counts["centres"] += 1
            elif re.search(r"\bedge|nearest point|boundary|closest side|\bgap\b", text):
                counts["nearest edges"] += 1
    stated = sum(counts.values())
    if stated < minimum:
        return ""
    name, n = counts.most_common(1)[0]
    if n / stated < share:
        return ""
    return (f"- In the plans this system follows, a distance between two given objects is measured between their {name} "
            f"({n} of the {stated} distance steps that say how); keep that for a measurement between two given objects "
            "(\"the distance between A and B\", \"how far is A from B\")." + DISTANCE_CONVENTION_NEARNESS)


DISTANCE_CONVENTION_NEARNESS = (" A threshold on nearness to an object (\"B within D of A\", \"B close enough to A "
                                "(less than D)\") is not such a measurement: it is the neighbourhood condition above, "
                                "tested on A's buffer.")


def spatial_block():
    convention = distance_convention()
    return SPATIAL_HEAD + ("\n" + convention if convention else "")


def question_of(first_turn):
    return (first_turn or "").split("Question:", 1)[-1]


def spatial_applies(first_turn, *plans):
    """A distance condition in the question and a box-producing tool in the plan (or the reference)."""
    return bool(CONDITION.search(question_of(first_turn))) and any(tools(p) & BOX_TOOLS for p in plans)


def osm_applies(*plans):
    """A plan (or the reference) uses a tool that owns the OpenStreetMap tagging document (the map-query role)."""
    owners = doc_tools("osm")
    return bool(owners) and any(tools(p) & owners for p in plans)


def docset(first_turn, plan):
    """Which documents the base model gets for this question and plan: a key such as 'osm+spatial' or '-'."""
    parts = [name for name, on in (("osm", osm_applies(plan)), ("spatial", spatial_applies(first_turn, plan))) if on]
    return "+".join(parts) or "-"
