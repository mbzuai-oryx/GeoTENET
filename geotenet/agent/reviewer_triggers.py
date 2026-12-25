"""Deterministic checks of the reviewer: plan checks, answer checks, and the notes added to a tool call."""
import json
import re

from . import tool_roles
from .plan_docs import TOOL_CONTRACTS
from .tool_roles import needs


def set_tool_catalogue(names):
    """The current tool catalogue (tool names; None = the benchmark's tool_schemas). Tool names in the reviewer's notes
    are role markers (<<tool:ROLE>>, tool_roles.py) resolved against it."""
    return tool_roles.set_catalogue(names)


NUMERIC_OUT = {"data", "data_list", "pixel_regions", "geo_bbox"}
INDEX_TOOLS = {"AddIndexLayer", "ComputeIndexChange"}


# ----------------------------------------------------------------------------------------------- plan checks
# Each returns None or (evidence, note for the rewriter).

def tools_of(step):
    return set(step.get("candidate_tools") or [])


def plan_text(plan):
    return "\n".join(f"{s.get('step_id')}: {s.get('instruction', '')}" for s in plan or [])


INDEX_WORDS = re.compile(r"\b(d?NBR|NDVI|NDWI|NDBI|NDMI|SAVI|EVI|index|raster)\w*", re.I)


@needs("map_display", "index_display")
def display_index_layer(question, plan):
    """DisplayOnMap meant for index layers: it shows vector layers only; index layers are shown with ShowIndexLayer."""
    by_id = {s.get("step_id"): s for s in plan}
    for s in plan:
        if "DisplayOnMap" not in tools_of(s):
            continue
        text, sid = s.get("instruction", ""), s.get("step_id")
        refs = [by_id[r] for r in re.findall(r"P\d+", text) if r in by_id and r != sid]
        if any(tools_of(r) & INDEX_TOOLS for r in refs) or (
                INDEX_WORDS.search(text) and any(tools_of(x) & INDEX_TOOLS for x in plan)):
            shown = [x.get("step_id") for x in plan if "ShowIndexLayer" in tools_of(x)]
            return (f"{sid} uses <<tool:map_display|the>> for index layers",
                    f"{sid} shows index layers with <<tool:map_display|the>>, which displays only vector layers (POIs, boundaries, "
                    f"distances); the call fails. Index and index-change layers are shown with <<tool:index_display|the>>"
                    + (f" (the plan already does this in {', '.join(shown)}): remove {sid}." if shown
                       else f": use <<tool:index_display|the>> in {sid}."))
    return None


ANNOTATE = re.compile(r"\b(add|adding|put|place|overlay|write|include)\w*\b[^.?!]{0,40}?\b(labels?|text|annotations?|captions?)\b"
                      r"|\b(label|annotate)\s+(each|every|all|the|them|it|these|those)\b", re.I)


@needs("annotator")
def annotation_missing(question, plan):
    """The question asks to add labels or text and no step adds them (AddText, or DrawBox labels)."""
    m = ANNOTATE.search(question)
    if m and plan and not any(tools_of(s) & {"AddText", "DrawBox"} for s in plan):
        return (f"the question asks to '{m.group(0)}' and no step adds them",
                f"The question asks to add labels or text ('{m.group(0)}'), but no step adds them. Add an <<tool:annotator>> step on "
                f"the rendered output, after the step that renders it, with the requested text.")
    return None


QUANTITY = r"(area|areas|length|lengths|perimeter|size|population|distance|count|number|value|values|density)"


@needs("web_search")
def file_value_consumed(question, plan):
    """A Calculator / Solver step uses a quantity of an earlier step whose tools return no numbers (only a file)."""
    by_id = {s.get("step_id"): s for s in plan}
    for s in plan:
        if not tools_of(s) & {"Calculator", "Solver"}:
            continue
        text = s.get("instruction", "")
        for m in re.finditer(QUANTITY + r"\b[^.;]{0,50}?\b(?:returned by|from|of|in|by)\s+(P\d+)|(P\d+)'s\s+" + QUANTITY,
                             text, re.I):
            ref = m.group(2) or m.group(3)
            src = by_id.get(ref)
            names = [t for t in tools_of(src or {}) if t in TOOL_CONTRACTS]
            if names and all(not set(TOOL_CONTRACTS[t].produced_outputs) & NUMERIC_OUT for t in names):
                return (f"{s.get('step_id')} uses '{m.group(0)[:80]}', but {ref} ({', '.join(sorted(names))}) returns "
                        f"no numbers",
                        f"{s.get('step_id')} needs '{m.group(0)[:80]}', but {ref} uses {', '.join(sorted(names))}, which "
                        f"returns only a saved file, no number. Add a step that obtains this value (for example "
                        f"<<tool:web_search>>) before {s.get('step_id')}, and write the values into the calculation.")
    return None


UP = r"(above|over|more than|greater than|exceeds?|exceeding|at least|beyond|farther than|further than|>=?|≥)"
DOWN = r"(below|under|less than|within|at most|closer than|up to|no more than|<=?|≤)"
NUM = r"\s*(\d+(?:\.\d+)?)"


def directions(text):
    """{number: {(direction, words)}} for the comparisons written in front of a number."""
    out = {}
    for word, d in ((UP, "up"), (DOWN, "down")):
        for m in re.finditer(word + NUM, text, re.I):
            out.setdefault(float(m.group(2)), set()).add((d, m.group(0)))
    return out


def threshold_direction(question, plan):
    """The question compares with N in one direction; the plan compares with the same N only in the other one."""
    q, p = directions(question), directions(plan_text(plan))
    for n, dq in q.items():
        qd = {d for d, _ in dq}
        if len(qd) == 1 and n in p and not ({d for d, _ in p[n]} & qd):
            qw, pw = sorted(w for _, w in dq)[0], sorted(w for _, w in p[n])[0]
            return (f"the question says '{qw}', the plan only '{pw}'",
                    f"The question says '{qw}', but the plan only tests '{pw}': the comparison goes the other way. "
                    f"Make every comparison with {n:g} follow the question's direction.")
    return None


def double_threshold(question, plan):
    """One step expands a box by the distance threshold and then also tests a distance against a threshold."""
    for s in plan:
        text = s.get("instruction", "")
        m = re.search(r"\b(expand|buffer|enlarg|grow|pad|dilat)\w*", text, re.I)
        if m and re.search(r"\bdistance\b[^.;]{0,60}\b(within|<=?|less than|threshold)", text[m.end():], re.I):
            sid = s.get("step_id")
            return (f"{sid} expands a box by the threshold and also compares a distance with it",
                    f"{sid} expands a box by the distance threshold and then also compares a distance with the "
                    f"threshold, so the threshold counts twice. Use one test: either expand the box by the threshold "
                    f"and test whether the other box overlaps it, or measure the distance and compare it with the "
                    f"threshold.")
    return None


PLAN_CHECKS = dict(display_index_layer=display_index_layer, annotation_missing=annotation_missing,
                   file_value_consumed=file_value_consumed, threshold_direction=threshold_direction,
                   double_threshold=double_threshold)


def plan_findings(question, plan):
    """[{check, evidence, note}] for every plan check that fires on the plan."""
    out = []
    for name, check in PLAN_CHECKS.items():
        found = check(question, plan or [])
        if found:
            out.append(dict(check=name, evidence=found[0], note=found[1]))
    return out


# ----------------------------------------------------------------------------------------------- answer checks
# Each returns None or (evidence, note); the note becomes the executor's observation and the record answers again,
# with the original answer kept for the final comparison.

OBJECT_WORDS = re.compile(r"\b(buildings?|houses?|homes?|structures?|cars?|vehicles?|trees?|roads?|ships?|boats?|planes?|"
                          r"airplanes?|aircraft|tanks?|pools?)\b", re.I)
PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
PART_OF_WHOLE = re.compile(r"\b(percent(age)?|proportion|fraction|share|ratio)\s+of\s+(the\s+|all\s+|total\s+)*"
                           r"([\w-]+\s+){0,3}?" + OBJECT_WORDS.pattern + r"|\bout of\b", re.I)


@needs("change_reader")
def share_over_100(run, answer):
    """A share of objects (a part of a whole, e.g. a percentage of all <objects>) above 100 %: the part and the whole
    cannot describe the same objects. A size ratio between two objects given in percent is not a share and is left
    alone."""
    if not PART_OF_WHOLE.search(run["question"]):
        return None
    big = [float(x) for x in PERCENT.findall(answer or "") if float(x) > 100.0001]
    if not big:
        return None
    return (f"the answer reports a share of {big[0]:g}%",
            f"The answer reports {big[0]:g}% as a share of objects, which is impossible: its part and its whole do not "
            f"describe the same objects. Find where each of the two numbers came from and obtain both from one tool "
            f"result that reports the whole and the part (for changes between two images: one <<tool:change_reader>> call "
            f"that asks for the total number of objects and the number in the asked state), then answer again.")


_RECORD_FORMAT = re.compile(r"Answer with a JSON object[^\n]*\n((?:\s*-\s*\"[^\"]+\"\s*:[^\n]*\n?)+)")


def _record_requested_keys(question):
    """The keys the question's answer-format block requests ('- "key": type' lines), in order."""
    m = _RECORD_FORMAT.search(question or "")
    return re.findall(r"^\s*-\s*\"([^\"]+)\"\s*:", m.group(1), re.M) if m else []


def _record_answer_object(answer):
    """The answer's JSON object: the text inside an answer tag if there is one, then the span from its first '{' to its
    last '}' parsed as JSON; None when that span is missing or is not a JSON object."""
    if isinstance(answer, dict):
        return answer
    text = str(answer or "")
    if "<Answer>" in text:
        text = text.split("<Answer>", 1)[1].split("</Answer>", 1)[0]
    try:
        out = json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        return None
    return out if isinstance(out, dict) else None


def g_missing_keys(run, answer):
    """The question's answer format requests named keys, and the answer is not a JSON object holding all of them (it is
    text, or keys are missing). A key present with null is left to the other checks."""
    keys = _record_requested_keys(run.get("question") or "")
    if not keys:
        return None
    data = _record_answer_object(answer)
    missing = keys if data is None else [k for k in keys if k not in data]
    if not missing:
        return None
    form = "is not a JSON object" if data is None else "is a JSON object without some requested keys"
    return (f"the answer {form} (missing: {', '.join(missing[:8])})",
            f"The question asks for one JSON object with exactly these keys: {', '.join(keys)}. The answer {form}; "
            f"missing: {', '.join(missing)}. Answer again with a single JSON object holding every requested key, each "
            "value taken from this run's computed outputs in the form the question gives for that key (a number, a "
            "string, or an object of name: number pairs), null only for a value no step produced. Do not add text "
            "outside the object.")


ANSWER_CHECKS = dict(share_over_100=share_over_100, g_missing_keys=g_missing_keys)


def answer_findings(record, answer):
    """[{check, evidence, note}] for every answer check that fires on the answer."""
    run = run_view(record)
    out = []
    for name, check in ANSWER_CHECKS.items():
        found = check(run, answer)
        if found:
            out.append(dict(check=name, evidence=found[0], note=found[1]))
    return out


def run_view(record):
    """Question, plan and calls (step, tool, arguments, output text, uncut output text, error code) of a record: a
    checkpoint dict or the same fields of a batch item."""
    steps = [(re.findall(r'"current_step_id"\s*:\s*"(P\d+)"', str(m)) or [None])[0]
             for m in record.get("model_response") or []]
    calls = []
    for rnd, (cfgs, resp) in enumerate(zip(record.get("tool_cfg") or [], record.get("tool_response") or [])):
        cfgs = cfgs if isinstance(cfgs, list) else [cfgs]
        resps = resp if isinstance(resp, list) else [resp]
        for i, c in enumerate(cfgs):
            if not c:
                continue
            o = resps[i] if i < len(resps) else None
            o = o if isinstance(o, dict) else {"text": "" if o is None else str(o)}
            text = str(o.get("text", ""))
            full = o.get("full_text") if isinstance(o.get("full_text"), str) else text
            calls.append(dict(step=steps[rnd] if rnd < len(steps) else None, name=c.get("API_name"),
                              params=c.get("API_params") or {}, text=text, error=o.get("error_code", 0) or 0,
                              full=full))
    meta = record.get("meta_data") or {}
    first = (meta.get("conversation") or [{}])[0].get("value", "") if meta.get("conversation") else ""
    return dict(question=meta.get("text", ""), context=first or meta.get("text", ""),
                plan=record.get("approved_global_plan") or [], calls=calls, images=meta.get("images") or [])


# ----------------------------------------------------------------------------------------------- multiple choice
# An answer to a question that lists lettered options must name one of them (checked after the answer check passed).

OPTION_LINE = re.compile(r"(?m)^\s*([A-H])[.)]\s+(\S.*?)\s*$")
OPTION_LETTER = re.compile(r"<Answer>\s*\(?([A-H])\)?\s*</?Answer>|^\s*\(?([A-H])\)?[.)]?\s*$", re.I)


def _options(question):
    found = dict(OPTION_LINE.findall(question or ""))
    return found if len(found) >= 2 and "A" in found and "B" in found else {}


def option_letter(run, answer):
    options = _options(run["question"])
    if not options:
        return None
    hit = OPTION_LETTER.search(answer or "")
    if hit and (hit.group(1) or hit.group(2)).upper() in options:
        return None
    return ("the answer is not one of the option letters",
            f"The question lists options {', '.join(sorted(options))}; your answer names none of them. Choose the option "
            "your computed results support and answer with its letter in the form <Answer>X</Answer>.")


# ----------------------------------------------------------------------------------------------- argument provenance
# Data the executor copies into a call (coordinate lists, records with coordinate fields, place names, truncation
# placeholders) must come from an earlier tool output, the question or the plan; the call still runs, with a note.

PROV_NUM = re.compile(r"-?\d+(?:\.\d+)?")
PROV_COORD_KEYS = re.compile(r"(^|_)(x|y|x1|y1|x2|y2|row|col|column|lat|lon|lng|latitude|longitude|px|py|cx|cy)$", re.I)
PROV_NAME_KEYS = re.compile(r"^(name|poi_name|place_name|feature_name|facility_name)$", re.I)
PROV_PLACEHOLDER = re.compile(r"^\s*(\(truncated\)|\.\.\.|…|\[truncated\])\s*$", re.I)
PROV_FILE = re.compile(r"\.(tif|tiff|png|jpg|jpeg|shp|geojson|gpkg|csv|json)$", re.I)


def _prov_structures(params):
    out = []

    def walk(v):
        if isinstance(v, str) and PROV_PLACEHOLDER.match(v):
            out.append(("placeholder", v))
        elif isinstance(v, list) and len(v) >= 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            out.append(("coords", [float(x) for x in v]))
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            cs = [float(x) for k, x in v.items() if PROV_COORD_KEYS.search(str(k))
                  and isinstance(x, (int, float)) and not isinstance(x, bool)]
            if len(cs) >= 2:
                out.append(("record-coords", cs))
            for k, x in v.items():
                if PROV_NAME_KEYS.search(str(k)) and isinstance(x, str) and len(x) > 3 and not PROV_FILE.search(x):
                    out.append(("name", x))
                elif isinstance(x, (list, dict)) or (isinstance(x, str) and PROV_PLACEHOLDER.match(x)):
                    walk(x)
    walk(params)
    return out


def _prov_positions(text):
    out = []
    for m in PROV_NUM.finditer(text or ""):
        try:
            out.append((float(m.group()), m.start()))
        except ValueError:
            pass
    return out


def provenance_problems(context, earlier_texts, params):
    """Values in a call's arguments that no earlier output / the question / the plan gives: [(kind, value)]."""
    if not earlier_texts:
        return []
    known_text = (context or "") + "\n" + "\n".join(earlier_texts)
    pos = _prov_positions(known_text)
    values = [v for v, _ in pos]

    def known(v):
        return any(abs(v - k) <= max(1.0, 0.002 * abs(v)) for k in values)

    def pair_known(a, b, window=120):
        pa = [p for v, p in pos if abs(v - a) <= max(1.0, 0.002 * abs(a))]
        pb = [p for v, p in pos if abs(v - b) <= max(1.0, 0.002 * abs(b))]
        return any(abs(x - y) <= window for x in pa for y in pb)

    bad = []
    for kind, val in _prov_structures({k: v for k, v in (params or {}).items() if k != "_record_id"}):
        if kind == "placeholder":
            bad.append(("a placeholder for cut-off data", val))
        elif kind == "name":
            if val.lower() not in known_text.lower():
                bad.append(("a name", val))
        else:
            checked = [v for v in val if abs(v) >= 100 or v != int(v)]
            if not checked:
                continue
            unknown = [v for v in checked if not known(v)]
            if (kind == "record-coords" and len(val) == 2 and len(checked) == 2 and not unknown
                    and not pair_known(val[0], val[1])):
                unknown = checked
            if (unknown and len(checked) <= 2) or len(unknown) * 2 > len(checked):
                bad.append(("coordinates", [round(v, 4) for v in val[:4]]))
    return bad


PROVENANCE_NOTE = ("Note: the arguments of this call contain {what} that no earlier tool output, the question or the plan "
                   "gives ({examples}). If you estimated or made them up, take them from a tool output instead (copy them, "
                   "or call the tool that returns them) and repeat the call; an earlier output that was cut off must be "
                   "requested again (for example a narrower query or its output file), not filled in.")


# ----------------------------------------------------------------------------------------------- list inputs
# A tool whose arguments take a list, planned or run once per item, gets a note to run it once with the lists.

PER_ITEM = re.compile(r"\b(?:for each|for every|each of the|every one of|one call per|per (?:date|day|file|image|item|"
                      r"scene|tile|year|month|time step))\b", re.I)
LIST_NOTE = ("{tool} accepts a list for {args}: make ONE call with all the items as lists (the same order in every list; the "
             "results come back as a list in that order) instead of one call per item.")


def batch_arguments(tool):
    """Arguments of `tool` that take one text value or a list of them, from this run's tool schemas."""
    from . import tool_schemas
    schema = ((tool_schemas.TOOL_SCHEMA_BY_NAME.get(tool) or {}).get("function") or {}).get("parameters") or {}
    out = []
    for name, spec in (schema.get("properties") or {}).items():
        alts = (spec.get("anyOf") or spec.get("oneOf") or []) if isinstance(spec, dict) else []
        text = any(a.get("type") == "string" for a in alts)
        listed = any(a.get("type") == "array" and (a.get("items") or {}).get("type") in (None, "string") for a in alts)
        if text and listed:
            out.append(name)
    return out


def list_inputs_plan(plan):
    """-> (plan with the note on every per-item step of a list-taking tool, the step ids changed)."""
    out, changed = [], []
    for step in plan or []:
        if isinstance(step, dict):
            tool = (step.get("candidate_tools") or [None])[0]
            args = batch_arguments(tool) if isinstance(tool, str) else []
            text = str(step.get("instruction", ""))
            if args and PER_ITEM.search(text) and "accepts a list for" not in text:
                step = dict(step, instruction=f"{text.rstrip()} {LIST_NOTE.format(tool=tool, args=', '.join(args))}")
                changed.append(step.get("step_id"))
        out.append(step)
    return out, changed


def list_inputs_call(tool, params, history, k=3):
    """The executor ran `tool` k times in a row (this call last), each with single, different values in its list-taking
    arguments -> the note; else ''. history: earlier calls [(name, params, text)], oldest first."""
    args = batch_arguments(tool)
    if not args:
        return ""
    run = []
    for name, p in [(tool, params)] + [(n, p) for n, p, _ in reversed(history or [])]:
        if isinstance(p, str):
            try:
                p = json.loads(p)
            except ValueError:
                p = {}
        if name != tool or not isinstance(p, dict) or not any(a in p for a in args) or any(isinstance(p.get(a), list) for a in args):
            break
        run.append(tuple(str(p.get(a)) for a in args))
        if len(run) >= k:
            break
    if len(run) >= k and len(set(run)) == len(run):
        return "Note: " + LIST_NOTE.format(tool=tool, args=", ".join(args))
    return ""
