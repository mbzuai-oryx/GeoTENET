import json
import os
import re
import collections
import math

from .plan_docs import TOOL_CONTRACTS
from . import tool_roles
from .tool_roles import fill as fill_roles, needs


INPUT_LINE = re.compile(r"^\s*-\s*([\w.\- ]+?):\s*.*?\bpath\s+(\S+?)[.,;]?\s*$")


def _base(path):
    return re.split(r"[\\/]", str(path))[-1]


def _text(call):
    return str(call.get("full") or call.get("text") or "")


def inputs(run):
    out = {}
    for line in str(run.get("context") or "").split("\n\nQuestion:")[0].splitlines():
        m = INPUT_LINE.match(line)
        if m:
            out.setdefault(m.group(2), m.group(1).strip())
    return out


def _key_of(value, path, depth=0):
    if depth > 4:
        return None
    if isinstance(value, dict):
        for k, v in value.items():
            if v == path:
                return k
        for v in value.values():
            k = _key_of(v, path, depth + 1)
            if k:
                return k
    elif isinstance(value, list):
        for v in value[:50]:
            k = _key_of(v, path, depth + 1)
            if k:
                return k
    return None


def file_ref(run, path, before=None):
    path = str(path or "")
    if not path:
        return "the file"
    given = inputs(run)
    if path in given:
        return f"the input '{given[path]}'"
    calls = (run.get("calls") or [])[:before]
    for j, c in enumerate(calls):
        if path not in _text(c) or path in json.dumps(c.get("params") or {}, ensure_ascii=False):
            continue
        try:
            key = _key_of(json.loads(_text(c)), path)
        except (TypeError, ValueError):
            key = None
        step = c.get("step")
        where = f"step {step}" if step else f"call {j + 1}"
        return f"the '{key}' file of {where}" if key else f"a file saved at {where}"
    by_name = {_base(p): n for p, n in given.items()}
    if _base(path) in by_name:
        return f"the input '{by_name[_base(path)]}'"
    return "a file of this run"


def set_tool_catalogue(names):
    return tool_roles.set_catalogue(names)


BOX = re.compile(r"\((-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)\)")
NUMERIC_OUT = {"data", "data_list", "pixel_regions", "geo_bbox"}
DETECTORS = {"TextToBbox", "ObjectDetection"}
INDEX_TOOLS = {"AddIndexLayer", "ComputeIndexChange"}


def run_view(record):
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


def tools_of(step):
    return set(step.get("candidate_tools") or [])


def plan_text(plan):
    return "\n".join(f"{s.get('step_id')}: {s.get('instruction', '')}" for s in plan or [])


def boxes(text):
    return [tuple(float(v) for v in m) for m in BOX.findall(str(text))]


def fmt(box):
    return "(" + ",".join(f"{v:g}" for v in box) + ")"


INDEX_WORDS = re.compile(r"\b(d?NBR|NDVI|NDWI|NDBI|NDMI|SAVI|EVI|index|raster)\w*", re.I)


@needs("map_display", "index_display")
def display_index_layer(question, plan):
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
    m = ANNOTATE.search(question)
    if m and plan and not any(tools_of(s) & {"AddText", "DrawBox"} for s in plan):
        return (f"the question asks to '{m.group(0)}' and no step adds them",
                f"The question asks to add labels or text ('{m.group(0)}'), but no step adds them. Add an <<tool:annotator>> step on "
                f"the rendered output, after the step that renders it, with the requested text.")
    return None


QUANTITY = r"(area|areas|length|lengths|perimeter|size|population|distance|count|number|value|values|density)"


@needs("web_search")
def file_value_consumed(question, plan):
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
    out = {}
    for word, d in ((UP, "up"), (DOWN, "down")):
        for m in re.finditer(word + NUM, text, re.I):
            out.setdefault(float(m.group(2)), set()).add((d, m.group(0)))
    return out


def threshold_direction(question, plan):
    q, p = _threshold_direction_question(question, plan), directions(plan_text(plan))
    for n, dq in q.items():
        qd = {d for d, _ in dq}
        if len(qd) == 1 and n in p and not ({d for d, _ in p[n]} & qd):
            qw, pw = sorted(w for _, w in dq)[0], sorted(w for _, w in p[n])[0]
            return (f"the question says '{qw}', the plan only '{pw}'",
                    f"The question says '{qw}', but the plan only tests '{pw}': the comparison goes the other way. "
                    f"Make every comparison with {n:g} follow the question's direction.")
    return None


def double_threshold(question, plan):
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


SHARE_WORDS = re.compile(r"\b(ratio|percent|percentage|proportion|share|fraction|out of)\b|%", re.I)


PLAN_CHECKS = dict(display_index_layer=display_index_layer, annotation_missing=annotation_missing,
                   file_value_consumed=file_value_consumed, threshold_direction=threshold_direction,
                   double_threshold=double_threshold)


RULE_PLAN_CHECKS = dict()


def plan_findings(question, plan):
    out = []
    checks = dict(PLAN_CHECKS)
    checks.update(RULE_PLAN_CHECKS)
    for name, check in checks.items():
        found = check(question, plan or [])
        if found:
            out.append(dict(check=name, evidence=found[0], note=found[1]))
    return out


PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")


PART_OF_WHOLE = re.compile(r"\b(percent(age)?|proportion|fraction|share|ratio)\s+of\s+(the\s+|all\s+|total\s+)*"
                           r"([\w-]+\s+){0,3}?(?!(?:was|is|has|this|its|does|as|us|thus|less|plus)\b)[a-z-]+s\b|"
                           r"\bout of\b", re.I)


@needs("change_reader")
def share_over_100(run, answer):
    if not PART_OF_WHOLE.search(run["question"]):
        return None
    stated = {float(x) for x in PERCENT.findall(run["question"] or "")}
    big = [float(x) for x in PERCENT.findall(answer or "") if float(x) > 100.0001 and float(x) not in stated]
    if not big:
        return None
    return (f"the answer reports a share of {big[0]:g}%",
            f"The answer reports {big[0]:g}% as a share of objects, which is impossible: its part and its whole do not "
            f"describe the same objects. Find where each of the two numbers came from and obtain both from one tool "
            f"result that reports the whole and the part (for changes between two images: one <<tool:change_reader>> call "
            f"that asks for the total number of objects and the number in the asked state), then answer again.")


EXISTENCE_QUESTION = re.compile(r"^\W*(is|are|was|were|does|do|did|has|have)\s+(there|any)\b|^\W*(is|are)\s+any\b", re.I)
NOT_FOUND = re.compile(r"\b(no \w+( \w+){0,3} (was|were|is|are) (found|detected|identified|visible|present)|there (is|are) no\b|"
                       r"not (found|detected|present|visible)|could not (be )?(find|found|detect|identif)|none of the|"
                       r"no (such|matching)|only one\b[^.]{0,60}\b(found|detected|identified)|cannot be computed)", re.I)


ANSWER_CHECKS = dict(share_over_100=share_over_100)


def answer_findings(record, answer):
    run = run_view(record)
    out = []
    for name, check in ANSWER_CHECKS.items():
        found = check(run, answer)
        if found:
            out.append(dict(check=name, evidence=found[0], note=found[1]))
    return out


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


NONE_ANSWER = re.compile(r"\b(no|none|zero|0)\b[^.]{0,40}\b(found|detected|visible|present|identified|exist)|\bthere (is|are) no\b|"
                         r"\bnot (found|detected|visible|present)\b|\b0 (\w+ ){0,3}(found|detected)", re.I)


def _look_missing_sing(word):
    w = str(word or "").lower()
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("es") and w[:-2].endswith(("sh", "ch", "x", "ss")):
        return w[:-2]
    return w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w


LOOK_MISSING_EXISTENCE = re.compile(r"\b(is|are|was|were)\s+there\b|\bthere'?s\b|\bif there (is|are)\b|\bwhether there\b|"
                                    r"\bany\b|\bpresent\b|\bexist", re.I)
LOOK_MISSING_READS = 10


def _look_missing_definite(question, text):
    for part in re.split(r"[,;]|\bor\b", str(text or "")):
        words = [_look_missing_sing(w) for w in re.findall(r"[a-z]+", part.lower())]
        if not words:
            continue
        for m in re.finditer(r"\b(?:the|this|these|those|both|each)\s+(?:[\w/-]+\s+){0,3}?" + re.escape(words[-1]) +
                             r"(?:e?s)?\b", question or "", re.I):
            phrase = {_look_missing_sing(w) for w in re.findall(r"[a-z]+", m.group(0).lower())}
            if all(w in phrase for w in words):
                return True
    return False


def look_missing_request(record, answer):
    if not (record.get("meta_data") or {}).get("images"):
        return None
    if not tool_roles.has("region_reader"):
        return None
    run = run_view(record)
    question = run["question"]
    if not NONE_ANSWER.search(answer or "") or LOOK_MISSING_EXISTENCE.search(question or ""):
        return None
    detectors = set(tool_roles.tools("detector")) | set(tool_roles.tools("class_detector"))
    counters = set(tool_roles.tools("counter"))
    det = [c for c in run["calls"] if c["name"] in detectors and c["error"] in (0, 4)]
    cnt = [c for c in run["calls"] if c["name"] in counters and not c["error"]]
    zero = lambda c: (re.findall(r"-?\d+", c["text"]) or [None])[0] == "0"
    for call in [c for c in det if not boxes(c["text"])] + [c for c in cnt if zero(c)]:
        text = str(call["params"].get("text") or "").strip()
        if text and _look_missing_definite(question, text):
            return dict(image=call["params"].get("image") or "img_1", text=text, trigger="empty", question=question)
    return None


def look_missing_attribute(text):
    text = str(text or "").strip()
    asked = f"one of these: {text}" if "," in text else f"a {text}"
    return f"identity: is it {asked} (yes or no), and what is it in one or two words"


def look_missing_reading(reply):
    m = re.search(r"answer\s*:\s*\**\s*([^\n]*)", str(reply or ""), re.I)
    line = (m.group(1) if m else "").lower()
    if not line or "cannot determine" in line:
        return None
    first = re.search(r"\b(yes|no|not)\b", line)
    return None if not first else ("yes" if first.group(1) == "yes" else "no")


PIXEL_ASK = re.compile(r"\b(in|as) pixels?\b|\bpixel[- ](area|distance|length|count|size|footprint)s?\b|\bpixel-level\b|"
                       r"\bnumber of pixels\b", re.I)


RUNWAY_QUESTION = re.compile(r"\brunway\b[^?.]{0,30}\b(number|designat\w*|marking)\b|\b(number|designat\w*|marking)\b[^?.]{0,30}\brunway\b", re.I)


def runway_range(run, answer):
    if not RUNWAY_QUESTION.search(run["question"]):
        return None
    for m in re.finditer(r"\brunway\s*(number\s*|designator\s*)?(is\s*|of\s*)?['\"]?(\d{1,2})[LCR]?\b|\b(\d{1,2})[LCR]?['\"]?\s*"
                         r"\(?runway", answer or "", re.I):
        n = int(m.group(3) or m.group(4))
        if not 1 <= n <= 36:
            return (f"marking reading {n} is outside the valid values of that marking",
                    "A text reading used as a value must be possible for what it labels; from above, painted text is "
                    "often read upside down (6/9 swapped, digit order reversed): if the reading is impossible (a runway "
                    "designator outside 01-36), use the reading rotated by 180 degrees when that reading is possible; if "
                    "neither is, say the reading is uncertain.")
    return None


ANSWER_CHECKS.update(runway_range=runway_range)


PROXIMITY_WORDS = re.compile(r"\b(near|nearby|close to|closest|next to|adjacent|attached|beside|neighbou?ring|surrounding|"
                             r"around|connected to|parked (outside|by|near))\b", re.I)
INVENTED_CUTOFF = re.compile(r"(dist\w*|gap|\bd\b|sep\w*|delta|\bdx\b|\bdy\b)\s*(<=?|>=?)\s*(\d+(\.\d+)?)|"
                             r"(\bthreshold|\bcutoff|\bcut_off|\bmax_dist\w*|\bbuffer)\s*=\s*(\d+(\.\d+)?)|"
                             r"(<=?|>=?)\s*(\d+(\.\d+)?)\s*\*?\s*(px|pixels?)\b", re.I)


def _steps(plan):
    return [s for s in plan or [] if isinstance(s, dict)]


def _uses(plan, tool):
    return [s for s in _steps(plan) if tool in tools_of(s)]


def _instr(step):
    return str(step.get("instruction", ""))


LITERAL_BOX = re.compile(r"\(\s*\d{1,5}(\.\d+)?\s*,\s*\d{1,5}(\.\d+)?\s*,\s*\d{1,5}(\.\d+)?\s*,\s*\d{1,5}(\.\d+)?\s*\)")


@needs("detector")
def zone_detect_once(question, plan):
    if not image_region(question):
        return None
    if not re.search(r"\bwhich\s+(\w+\s){0,2}(zone|quadrant|side|half|part|corner|region)\b.{0,80}\b(more|most|fewer|fewest|"
                     r"less|least|highest|lowest|maximum|minimum)\b", question, re.I):
        return None
    crops = [s for s in _uses(plan, "CountGivenObject") if LITERAL_BOX.search(_instr(s))]
    if len(crops) < 2 or _uses(plan, "TextToBbox") or _uses(plan, "ChangeDetection"):
        return None
    return ("per-zone counts from separate crops",
            "To compare object counts between image regions (halves, quadrants), count every region with the same "
            "detector, over the whole image (or over equal tiles when the objects are small), and assign each box to "
            "the region that holds its centre; a counter run on each crop returns an independent estimate (the "
            "counting tool asks a vision-language model for one integer per crop), and such estimates can tie or all "
            "be zero by accident. Compass words name image sides on the assumption that north is the top of the "
            "image.")


RENDER_TOOLS = {"DisplayOnGeotiff", "DisplayOnMap"}


@needs("text_reader", gate=True)
def ocr_painted(question, plan):
    if not re.search(r"\brunway\s+(marking|number|designat\w*)\b|\bpainted\s+(text|number|letter\w*|word\w*)\b|"
                     r"\b(marking|lettering|number)s?\s+(painted\s+)?on the\s+(runway|road|ground|helipad)\b", question, re.I):
        return None
    if _uses(plan, "OCR"):
        return None
    return ("painted ground text is located without <<tool:text_reader>>",
            "Numbers or letters painted on a surface (ground markings, lettering) are text: "
            "locate them with <<tool:text_reader>> first, which returns each text with its box, not with a detector query "
            "for a 'marking'; if <<tool:text_reader>> finds no text, the other tools remain.")


ANCHOR_OBJECT_RELATION = r"(?:outside|next to|beside|in front of|nearby|near|adjacent to|close to|alongside)"
ANCHOR_OBJECT_PHRASE = re.compile(
    r"\b(?P<target>[a-z-]+)\s+(?:"
    r"(?:with|having|that has|which has)\s+(?:a\s+|an\s+|the\s+|one\s+)?(?:[a-z-]+\s+){0,2}?(?P<a1>[a-z-]+)\s+"
    r"(?:parked\s+|standing\s+|located\s+|placed\s+)?" + ANCHOR_OBJECT_RELATION +
    r"(?=\s+(?:it|them)\b|\s*[,.?;!]|\s+and\b|\s*$)"
    r"|(?:that is\s+|which is\s+|located\s+|parked\s+|standing\s+|positioned\s+)?" + ANCHOR_OBJECT_RELATION +
    r"\s+(?:the\s+|a\s+|an\s+)?(?:[a-z-]+\s+){0,2}?(?P<a2>[a-z-]+)"
    r"(?=\s*[,.?;!]|\s+(?:and|in|of|on|at|with|to|is|are|was|were|that|which)\b|\s*$))", re.I)
ANCHOR_OBJECT_COUNT = re.compile(r"\b(?:how many|number of|count\w*)\b", re.I)
ANCHOR_OBJECT_NOT_NOUN = {"a", "an", "the", "and", "or", "but", "of", "to", "from", "in", "on", "at", "for", "by", "between",
                          "is", "are", "was", "were", "be", "it", "its", "them", "that", "this", "these", "those", "there",
                          "which", "who", "any", "all", "very", "too", "so", "just", "right", "directly", "immediately",
                          "across", "located", "parked", "positioned", "standing", "area", "region", "zone", "part",
                          "side", "anything", "something", "object", "objects"}
ANCHOR_OBJECT_EXTREME = re.compile(r"\b(?:north|south|east|west)(?:-?(?:east|west))?(?:ern)?[- ]?most\b|\b(?:last|first|"
                                   r"farthest|furthest|outermost)\b[^.?]{0,30}\b(?:north|south|east|west)", re.I)


def _anchor_object_phrase(question):
    if ANCHOR_OBJECT_COUNT.search(question or ""):
        return None
    for m in ANCHOR_OBJECT_PHRASE.finditer(question or ""):
        target, other = m.group("target").lower(), (m.group("a1") or m.group("a2")).lower()
        if target in ANCHOR_OBJECT_NOT_NOUN or other in ANCHOR_OBJECT_NOT_NOUN:
            continue
        if target.endswith("s") and not target.endswith(("ss", "us", "is")):
            continue
        return m.group(0).strip(), target, other
    return None


@needs("detector", "region_reader", gate=True)
def anchor_object(question, plan):
    found = _anchor_object_phrase(question)
    if not found:
        return None
    phrase, target, anchor = found
    readers = set(tool_roles.tools("region_reader"))
    detectors = set(tool_roles.tools("detector")) | set(tool_roles.tools("class_detector"))
    steps = _steps(plan)
    rad = [s for s in steps if tools_of(s) & readers and re.search(r"\bfor each\b", _instr(s), re.I)]
    if not rad or any(re.search(r"\b" + re.escape(anchor), _instr(s), re.I) for s in steps if tools_of(s) & detectors):
        return None
    axes = (" For a compass extreme (the northeast-most one, the last one to the west ...) compare the box centres on both "
            "image axes." if ANCHOR_OBJECT_EXTREME.search(question or "") else "")
    return (f"the other object ('{phrase}') is looked for around every candidate",
            f"The target is singled out by another object beside it ('{phrase}'): detect that object directly "
            f"(<<tool:detector|a>> with its description, e.g. its colour and '{anchor}') and take the candidate whose box "
            f"contains, touches or lies closest to it, instead of asking <<tool:region_reader|the>> about every "
            f"candidate." + axes)


QUESTION_PLAN_RULES = dict(zone_detect_once=zone_detect_once, ocr_painted=ocr_painted,
                anchor_object=anchor_object)
RULE_PLAN_CHECKS.update(QUESTION_PLAN_RULES)


def buffer_self(run, answer):
    q = run["question"]
    if not re.search(r"\bwithin\s+\d+(\.\d+)?\s*(m|meters?|metres?)\b|\bbuffer\b", q, re.I):
        return None
    if not re.search(r"\b(itself|its own)\b", answer or "", re.I):
        return None
    if not any(c["name"] in DETECTORS for c in run["calls"]):
        return None
    return ("the target itself or its own structure is counted in its buffer",
            "The target itself is not among the objects counted around it, unless the question says so.")


QUESTION_ANSWER_RULES = dict(buffer_self=buffer_self)
ANSWER_CHECKS.update(QUESTION_ANSWER_RULES)


OPTION_LIST = re.compile(r"\s*\(\s*(north|south|east|west)(?:-(north|south|east|west))?\s*(or|/)\s*(north|south|east|west)"
                         r"(?:-(north|south|east|west))?\s*\)|\s*\(?\b(north-south|east-west)\s+or\s+(north-south|east-west)\b\)?",
                         re.I)


def _open_orientation_call(name, params, question=""):
    if name == "RegionAttributeDescription":
        attr = str((params or {}).get("attribute") or "")
        if OPTION_LIST.search(attr) and re.search(r"orient|direction|heading|facing|point", attr, re.I):
            new = OPTION_LIST.sub("", attr).strip() + " (answer with the compass direction, e.g. north, northeast, east-west)"
            return dict(params, attribute=new), ("When the question offers orientation options and the description "
                                                 "attribute copies them, ask the compass direction openly; map the "
                                                 "reading to the options, and if it is diagonal say so and name the "
                                                 "nearest option.")
    return None


POSITION = r"(top|upper|bottom|lower|left|right|north|northern|south|southern|east|eastern|west|western)"
REGION_CMP = re.compile(r"\b(which|what)\b[^?]{0,40}\b(side|half|halves|quadrant|quadrants|part|corner|one)\b[^?]{0,80}\b(more|most|"
                        r"higher|highest|greater)\b|\b(more|most)\b[^?]{0,40}\b(left or right|upper or lower|top or bottom)\b|"
                        r"\bbetween the (top|upper|left|bottom|lower|right) and (bottom|lower|right|top|upper|left) halves\b|"
                        rf"\bbetween the {POSITION} and (the )?{POSITION} (halves|parts|sides|zones|areas|sections|regions)\b",
                        re.I)
REGION_NAMES = {"quad": ["top-left", "top-right", "bottom-left", "bottom-right"], "lr": ["left", "right"], "tb": ["top", "bottom"]}


def region_answer(answer, kind):
    a = (answer or "").lower().replace("upper", "top").replace("lower", "bottom").replace("northwest", "top-left") \
        .replace("northeast", "top-right").replace("southwest", "bottom-left").replace("southeast", "bottom-right")
    for pattern, name in ((r"\bnorth[- ]west\w*", "top-left"), (r"\bnorth[- ]east\w*", "top-right"),
                          (r"\bsouth[- ]west\w*", "bottom-left"), (r"\bsouth[- ]east\w*", "bottom-right"),
                          (r"\bnorth(ern)?\b", "top"), (r"\bsouth(ern)?\b", "bottom"), (r"\beast(ern)?\b", "right"),
                          (r"\bwest(ern)?\b", "left")):
        a = re.sub(pattern, name, a)
    if re.search(r"\b(neither|no side|equal|same number|tie|tied|both[^.]{0,40}\bhave|\d+ each)\b", a):
        return None
    pats = ({n: n.replace("-", r"[\s-]") for n in REGION_NAMES["quad"]} if kind == "quad"
            else {n: rf"\b{n}\b" for n in REGION_NAMES[kind]})
    pos = {n: m.start() for n, p in pats.items() for m in [re.search(p, a)] if m}
    return min(pos, key=pos.get) if pos else None


_IMAGE_DIMS = r"(?:\(?\d{3,5}\s*[x×]\s*\d{3,5}\)?\s+)?"
IMAGE_REGION = re.compile(r"\b(half|halves|quadrants?|corners?)\b"
                          rf"|\b(?:side|part|portion|section)s?\s+of\s+(?:the\s+)?{_IMAGE_DIMS}(?:image|picture|scene|photo)\b"
                          rf"|\b{POSITION}\s+(?:side|part|portion|section)s?\s+of\s+(?:the\s+)?{_IMAGE_DIMS}"
                          r"(?:image|picture|scene|photo)\b", re.I)
OBJECT_ANCHOR = re.compile(rf"\b(?:{POSITION}\s+)?(?:side|bank|end|edge)s?\s+of\s+the\s+(?!image|picture|scene|photo|\d)"
                           r"[a-z]+", re.I)
NONREGION_WINNER = re.compile(rf"\b{POSITION}(?:most)?\s+(?!side|half|halves|part|portion|section|quadrant|corner|"
                              r"region|zone|area|edge|(?:and|or|nor|but|of|in|on|at|to|from|with|by|for|than|while|"
                              r"whereas|has|have|had|is|are|was|were|be|contains?|holds?|shows?|one|ones)\b)[a-z]+", re.I)


def image_region(question):
    return bool(IMAGE_REGION.search(question or "")) and not OBJECT_ANCHOR.search(question or "")


def region_compare_request(record, answer):
    if not (record.get("meta_data") or {}).get("images"):
        return None
    run = run_view(record)
    q = run["question"]
    if not REGION_CMP.search(q) or re.search(r"\b(damag\w*|destroy\w*|collaps\w*)\b", q, re.I):
        return None
    if not image_region(q) or NONREGION_WINNER.search((answer or "")[:120]):
        return None
    if any(c["name"] == "ChangeDetection" for c in run["calls"]):
        return None
    kind = ("quad" if re.search(r"\bquadrants?\b|\b(north|south)[- ]?(east|west)\w*", q, re.I)
            else "tb" if re.search(r"\b(top|upper|bottom|lower|north|northern|south|southern)\b", q, re.I) else "lr")
    m = re.search(r"\b(more|most|higher|highest|greater)\s+(?:number of\s+|concentration of\s+)?([a-z][a-z -]{2,40}?)(\s*[?,.]|\s+(?:in|on|than|—|-)\b)", q, re.I)
    dets = [c for c in run["calls"] if c["name"] in DETECTORS and boxes(c["text"])]
    text = (m.group(2).strip() if m else "") or (str(dets[0]["params"].get("text")) if dets else "")
    if not text or re.search(r"\b(water|vegetation|forest|grass|green|land|area|flooding|shade|shadow)\b", text, re.I):
        return None
    return dict(image="img_1", text=text, kind=kind, question=q, answer_region=region_answer(answer, kind))


CD_BOX = re.compile(r"\[\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\s*\]")


COLOURS = r"red|blue|white|black|green|yellow|orange|grey|gray|silver|brown|purple|pink"


@needs("region_reader", gate=True)
def exact_attribute_pair(run, answer):
    m = re.search(rf"\b({COLOURS})\b", run["question"], re.I)
    if not m or not re.search(r"\b(distance|how far|gap)\b[^?]{0,30}\b(between )?(them|the two|both)\b|\bdistance between them\b",
                              run["question"], re.I):
        return None
    colour = m.group(1).lower()
    exact, mixed = [], []
    for c in run["calls"]:
        if c["name"] != "RegionAttributeDescription" or c["error"] or not re.search(r"colou?r", str(c["params"].get("attribute"))):
            continue
        reading = re.search(r"answer:\s*([^\n|]+)", c["text"] or "", re.I)
        reading = (reading.group(1) if reading else "").strip().strip(".").lower()
        box = str(c["params"].get("bbox") or "")
        if reading == colour:
            exact.append(box)
        elif re.search(rf"\b{colour}\b", reading):
            mixed.append((box, reading))
    if len(exact) != 2 or not mixed or len(re.findall(r"\d+(\.\d+)?\s*(m|meters?|metres?|px|pixels?)\b", answer or "")) < 2:
        return None
    return (f"several distances where two plain-colour objects are asked (plain '{colour}': {exact[0]} and {exact[1]})",
            f"If exactly 2 candidates read plainly as the asked attribute ('{colour}'), take them over mixed readings "
            f"('{mixed[0][1]}').")


ANSWER_CHECKS.update(exact_attribute_pair=exact_attribute_pair)


def _obs(call):
    try:
        out = json.loads(call["text"] or "")
        return out if isinstance(out, dict) else {}
    except (TypeError, ValueError):
        return {}


def _task_question(run):
    return re.split(r"\n[^\n]*\bJSON object\b", run["question"], maxsplit=1)[0]


def _answer_json(answer):
    try:
        out = json.loads(answer or "")
        return out if isinstance(out, dict) else None
    except (TypeError, ValueError):
        return None


def _loop_body(call):
    return [b for b in ((call["params"] or {}).get("calls") or []) if isinstance(b, dict)]


def _numbers(obs):
    return tuple(sorted((k, v) for k, v in (obs or {}).items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool)))


RULE_ERRORS = []
CUT_NOTE = re.compile(r"\(output cut at the tool-text limit: (\d+) of (\d+) (\w+) shown")


def _rule_guard(name, check):
    def guarded(run, answer):
        try:
            return check(run, answer)
        except Exception as error:
            RULE_ERRORS.append((name, repr(error)[:300]))
            return None
    guarded.__name__ = name
    return guarded


def _is_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _close_rel(a, b, rel=0.01):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-9)


def _shown_output(call):
    out = _obs(call)
    if out:
        return out
    m = re.match(r"\s*(\{.*?\})\s*(Note:|$)", str(call["text"] or ""), re.S)
    try:
        out = json.loads(m.group(1)) if m else {}
    except ValueError:
        return {}
    return out if isinstance(out, dict) else {}


def _full_output(call):
    for text in (call.get("full"), call["text"]):
        try:
            out = json.loads(text or "")
        except (TypeError, ValueError):
            continue
        if isinstance(out, (dict, list)):
            return out
    return _shown_output(call)


def _calls_of(run):
    return [(j, c) for j, c in enumerate(run["calls"]) if set(c["params"] or {}) != {"ans"}]


def _all_numbers(x, out=None):
    out = [] if out is None else out
    if isinstance(x, dict):
        for v in x.values():
            _all_numbers(v, out)
    elif isinstance(x, list):
        for v in x:
            _all_numbers(v, out)
    elif _is_num(x):
        out.append(float(x))
    return out


ID_KEYS = {"osm_id", "feature_idx", "id", "name", "point_index"}
SKIP_LEAF = ("type", "geometry_type", "tool", "is_inside")


def _leaves(x, out=None, depth=0, raw=False):
    out = set() if out is None else out
    if isinstance(x, dict) and depth < 4:
        for k, v in x.items():
            if isinstance(v, (dict, list)):
                if k != "geometry":
                    _leaves(v, out, depth + 1, raw)
            elif v is not None and not isinstance(v, bool) and k not in SKIP_LEAF:
                out.add((k, round(v, 9) if isinstance(v, float) and not raw else v))
    return out


def _visible(items, shown):
    count = 0
    for b in items:
        strong = sorted((p for p in _leaves(b, raw=True) if _strong(p)), key=str)[:2]
        if strong and all(json.dumps(v, ensure_ascii=False) in shown for _, v in strong):
            count += 1
    return count


def _strong(pair):
    k, v = pair
    finite = isinstance(v, float) and v == v and abs(v) != float("inf")
    return k in ID_KEYS or (finite and v != int(v)) or (isinstance(v, str) and len(v) >= 4)


def _item_match(a, b, leaves_b=None):
    common = _leaves(a) & (_leaves(b) if leaves_b is None else leaves_b)
    return any(_strong(p) for p in common) or len(common) >= 2


def _lists(out):
    found = []

    def walk(x, key, depth):
        if depth > 3:
            return
        if isinstance(x, list):
            if len(x) >= 2 and all(isinstance(e, dict) for e in x[:50]):
                found.append((key, x))
            for e in x[:3]:
                walk(e, None, depth + 1)
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(v, k if depth == 0 else None, depth + 1)
    walk(out, None, 0)
    return found


def _field(item, path):
    for key in str(path or "").split("."):
        if not isinstance(item, dict) or key not in item:
            return None
        item = item[key]
    return item if _is_num(item) else None


def _selection(params, items, data):
    mode, field = str(params.get("mode") or "").lower(), params.get("field")
    vals = [(i, _field(it, field)) for i, it in enumerate(items)]
    vals = [(i, v) for i, v in vals if v is not None]
    if not vals or mode not in ("max", "min", "mean"):
        return None
    numbers, strings = _all_numbers(data), {str(v) for v in (data or {}).values() if isinstance(v, (str, int))}
    if mode == "mean":
        mean = sum(v for _, v in vals) / len(vals)
        return f"the mean of '{field}' over all {len(vals)} items is {mean:.6g}", any(_close_rel(mean, x, 1e-4) for x in numbers)
    i, best = (max if mode == "max" else min)(vals, key=lambda t: t[1])
    ids = {k: v for k, v in _leaves(items[i]) if k in ID_KEYS and v is not None}
    label = ", ".join(f"{k} {v}" for k, v in sorted(ids.items(), key=lambda kv: str(kv[0]))) or f"position {i}"
    held = any(_close_rel(best, x, 1e-6) for x in numbers) or any(str(v) in strings for v in ids.values() if len(str(v)) >= 3)
    return (f"the item with the {'largest' if mode == 'max' else 'smallest'} '{field}' over all {len(vals)} items is "
            f"{label} ({field} = {best:.6g})", held)


def _call_desc(call):
    p = call["params"] or {}
    where = f" of step {call['step']}" if call.get("step") else ""
    if isinstance(p.get("calls"), list):
        over = p.get("loop_over")
        return f"the loop{where} over {len(over)} items" if isinstance(over, list) else f"the loop{where}"
    return f"the call{where}" if where else "an earlier call"


def _saved_file(out):
    return next((v for k, v in (out.items() if isinstance(out, dict) else []) if isinstance(v, str) and k.endswith("path")
                 and v.lower().endswith((".geojson", ".json", ".shp", ".gpkg"))
                 and not k.startswith(("input", "geojson", "vector_path"))), None)


def g_cut_list(run, answer):
    data = _answer_json(answer)
    calls = _calls_of(run)
    parsed = {j: _full_output(c) for j, c in calls}
    findings, seen = [], set()
    for pos, (j, c) in enumerate(calls):
        for key, val in (c["params"] or {}).items():
            if key == "calls" or not isinstance(val, list) or len(val) < 2 or not all(isinstance(e, dict) for e in val):
                continue
            n, sample = len(val), val[:5]
            sources = []
            for i, src in calls[:pos]:
                for list_key, items in _lists(parsed[i]):
                    leaves = [_leaves(b) for b in items]
                    best = [max((len(_leaves(a) & lb) for lb in leaves if _item_match(a, None, lb)), default=0)
                            for a in sample]
                    if sum(1 for x in best if x) >= min(3, len(sample)):
                        sources.append((-sum(best), len(items), i, list_key, items))
            if not sources:
                continue
            _, m, i, list_key, items = min(sources, key=lambda s: (s[0], s[1]))
            shown = str(run["calls"][i]["text"] or "")
            if m <= n or not CUT_NOTE.search(shown) or (i, j) in seen:
                continue
            if n < _visible(items, shown) - 1:
                continue
            seen.add((i, j))
            sel = _selection(c["params"], items, data) if "field" in (c["params"] or {}) else None
            if sel and sel[1]:
                continue
            if sel:
                sel = (f"the {c['params'].get('mode')} of '{c['params'].get('field')}' over all {m} items of the output "
                       f"of {_call_desc(run['calls'][i])}", sel[1])
            findings.append((i, j, key, n, m, list_key, sel, c))
    if not findings:
        return None
    i, j, key, n, m, list_key, sel, c = findings[0]
    src = run["calls"][i]
    note = (f"An earlier output (of {_call_desc(src)}) holds {m} items, but it was shown to you cut at the tool-text "
            f"limit, and a later call got only {n} items copied from it ('{key}'), so its result covers {n} of the {m} "
            "items. Never copy items from an output that was shown cut. ")
    sels = [f[6][0] for f in findings if f[6]]
    if sels:
        note += ("Compute " + "; ".join(dict.fromkeys(sels)) + " from the full output (the whole saved file, or the "
                 "producing call passed by reference as below), not from the copied part, and use it for the answer (and "
                 "for every value derived from it). ")
    body = _loop_body(c)
    sampler = next((s for s in body if any(re.match(r"<item\.[\w.]*(row|col)", str(v), re.I)
                                           for v in (s.get("args") or {}).values())), None)
    saved = _saved_file(parsed[i])
    original = next((v for k, v in (src["params"] or {}).items() if isinstance(v, str) and k.endswith("path")
                     and v.lower().endswith((".geojson", ".json", ".shp", ".gpkg"))), None)
    if key == "loop_over" and sampler is not None:
        raster = next((v for k, v in (sampler.get("args") or {}).items() if k.endswith("path") and isinstance(v, str)), "the raster")
        plain = str(raster).lower().endswith((".png", ".jpg", ".jpeg"))
        first, second = (saved, original) if plain else (original, saved)
        frame = ("the points in pixel coordinates, for an image without georeference" if plain else
                 "the points in map coordinates, for a georeferenced raster")
        note += ("To read the raster at every point without copying the list, attach the raster value to the point layer "
                 f"with per-feature statistics of the layer on the raster (vector layer + raster "
                 f"{file_ref(run, raster) if raster != 'the raster' else raster}, stats ['max']): use "
                 f"{file_ref(run, first) if first else 'the point layer'} ({frame}"
                 + (f"; if that keeps 0 features, use {file_ref(run, second)}" if second else "") + "). Then keep the points whose "
                 "value is a class the question asks for with an attribute filter on that statistic (its values may be "
                 "written as '2' or '2.0': list both), and count or group the kept points from the filtered layer (an "
                 "attribute filter per type for per-type counts). ")
    elif key == "loop_over" and saved:
        note += (f"Pass the saved file instead of copied items: loop_over {file_ref(run, saved)} (a file path is read "
                 "whole; per-item values are '<item.properties.FIELD>'), so the loop runs over all of them. ")
    elif list_key:
        note += ("To pass the whole list by reference, run the call that produced it and this call as the two steps of "
                 "one loop over a single item: loop_over [{\"k\": 0}], calls [first the producing call with the same "
                 f"arguments, then this call with {key} = \"<{list_key}> from step[0].obs\"]; the loop's result is this "
                 f"call's output over all {m} items. ")
    elif isinstance(parsed[i], list):
        note += ("The cut output is a loop's list of results: run that loop again over parts of its items (split "
                 "loop_over into parts small enough for each part's results to be shown whole), take the value you need "
                 "within each part, then combine the parts' values. ")
    return (f"a list argument holds {n} of the {m} items of an output shown cut", note + "Redo the later steps and answer again.")


def g_damaged_lt_destroyed(run, answer):
    data = _answer_json(answer)
    if not data or _DAMAGED_LT_DESTROYED_LEVEL.search(_task_question(run)):
        return None
    scheme = _damaged_lt_destroyed_scheme()
    if not scheme:
        return None
    for k, v in data.items():
        if not _is_num(v) or not re.search(r"(^|_)damaged(_|$)", k) or re.search(r"undamaged|partial|intact|minor|major", k):
            continue
        k2 = re.sub(r"(^|_)damaged(_|$)", r"\1destroyed\2", k, count=1)
        if _is_num(data.get(k2)) and v < data[k2]:
            parts = []
            for c in run["calls"]:
                o = _shown_output(c)
                if isinstance(o.get("counts"), dict):
                    parts += [(str(cl), x) for cl, x in o["counts"].items() if _is_num(x)]
            parts = list(dict.fromkeys(parts))
            sums = (f" (this run's per-class outputs: {', '.join(f'class {cl}: {x:g}' for cl, x in parts)})" if parts else "")
            return (f"{k} < {k2}",
                    f"{k} = {v:g} is smaller than {k2} = {data[k2]:g}. The tool catalogue documents a damage class "
                    f"scheme in which partial damage is a class of its own ({scheme}). In that scheme a damaged total "
                    "that the question does not limit to one damage level covers every damaged class, the destroyed "
                    f"class included{sums}. Unless the question asks for partial damage only, report {k} as the sum over "
                    f"the damaged classes, keep {k2}, and answer again.")
    return None


GENERIC_GUARDED_RULES = {name: _rule_guard(name, fn) for name, fn in dict(
    g_cut_list=g_cut_list, g_damaged_lt_destroyed=g_damaged_lt_destroyed).items()}
ANSWER_CHECKS.update(GENERIC_GUARDED_RULES)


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
            "your computed results support and answer with its letter, in the answer form the question asks for.")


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


def _answer_dict(answer):
    if isinstance(answer, dict):
        return answer
    try:
        out = json.loads(answer or "")
        return out if isinstance(out, dict) else None
    except (TypeError, ValueError):
        return None


def _call_output(call):
    text = str(call.get("text") or "")
    try:
        out = json.loads(text)
        return out if isinstance(out, dict) else {}
    except (TypeError, ValueError):
        pass
    m = re.match(r"\s*(\{.*?\})\s*(Note:|$)", text, re.S)
    try:
        out = json.loads(m.group(1)) if m else {}
    except ValueError:
        return {}
    return out if isinstance(out, dict) else {}


DOCUMENTED_RESOLUTION = {
    "seg.building_damage": (0.8, 0.8), "seg.building_damage_opt_sar": (0.8, 0.8), "seg.lava": (0.8, 0.8),
    "seg.reconstruction_building": (0.8, 0.8), "seg.landslide_ms": (10.0, 10.0), "seg.landslide_bitemporal": (0.59, 0.59),
    "seg.reservoir": (10.0, 10.0), "seg.road_damage": (0.5, 1.0), "seg.vehicle": (0.5, 1.0), "seg.playground": (0.5, 1.0),
    "seg.swimming_pool": (0.5, 1.0), "seg.storage_tank": (0.5, 1.0), "seg.bridge": (0.5, 1.0), "seg.harbor": (0.5, 1.0),
    "seg.roundabout": (0.5, 1.0), "seg.ship": (0.5, 1.0), "seg.plane": (0.5, 1.0), "seg.flood": (0.5, 1.0),
    "seg.vegetation": (0.5, 1.0), "seg.building_lowres": (3.46, 3.46), "seg.building_intact_aerial": (0.03, 0.03),
    "seg.building_damage_aerial": (0.03, 0.03), "seg.building_destroyed_aerial": (0.03, 0.03),
    "seg.pool_aerial": (0.03, 0.03), "seg.road_intact_aerial": (0.03, 0.03), "seg.road_debris_aerial": (0.03, 0.03),
    "seg.tree_fallen_aerial": (0.03, 0.03), "seg.tree_standing_aerial": (0.03, 0.03),
    "seg.vehicle_free_aerial": (0.03, 0.03), "seg.vehicle_trapped_aerial": (0.03, 0.03), "seg.water_aerial": (0.03, 0.03),
}

PIXEL_SIZE_STATED = re.compile(r"\d\s*m\s*/\s*px|\bm(?:etres?|eters?)?\s+per\s+pixel|pixel[\s_-]*size|"
                               r"\bgsd\b|ground[\s-]+sampl|spatial\s+resolution|\d\s*(?:cm|m)\s+resolution", re.I)
METRIC_KEY = re.compile(r"(_m|_m2|_m3|_km|_km2|_meters?|_metres?)$", re.I)
FILE = re.compile(r"\.(tif|tiff|png|jpg|jpeg|geojson|json|graphml|gpkg|csv|shp)$", re.I)


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _close(a, b, rel=0.01):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-9)


def _answer(answer):
    try:
        out = json.loads(answer or "")
    except (TypeError, ValueError):
        return None
    return out if isinstance(out, dict) else None


SCALAR_KV = re.compile(r'"(\w+)"\s*:\s*(null|true|false|-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|\[\s*\]|"[^"]*")')


def _out(call):
    texts = [str(call.get("full") or ""), str(call.get("text") or "")]
    for text in texts:
        for cand in (text, (re.match(r"\s*(\{.*\})\s*(?:Note:.*)?$", text, re.S) or [None, ""])[1]):
            try:
                out = json.loads(cand or "")
            except (TypeError, ValueError):
                continue
            if isinstance(out, dict):
                return out
    text = texts[1].lstrip()
    if not text.startswith("{"):
        return {}
    out = {}
    for k, v in SCALAR_KV.findall(text):
        if k in out:
            continue
        try:
            out[k] = json.loads(v)
        except ValueError:
            pass
    return out


def _number_values(x, acc=None):
    acc = [] if acc is None else acc
    if isinstance(x, dict):
        for v in x.values():
            _number_values(v, acc)
    elif isinstance(x, list):
        for v in x[:200]:
            _number_values(v, acc)
    elif _num(x):
        acc.append(float(x))
    return acc


def _tool_calls(run):
    return [(j, c) for j, c in enumerate(run.get("calls") or []) if set(c.get("params") or {}) != {"ans"}]


def _context_and_question(run):
    ctx = str(run.get("context") or "")
    head, _, tail = ctx.partition("Question:")
    head = head[head.find("Input context:"):] if "Input context:" in head else head
    question = question_body(str(run.get("question") or tail))
    return head, question


def _paths(x):
    out = []
    for v in (x or {}).values():
        for s in (v if isinstance(v, list) else [v]):
            if isinstance(s, str) and FILE.search(s.strip()):
                out.append(s.strip())
    return out


def _feeds(run, j, values, depth=2):
    calls = run["calls"]
    frontier = [x for x in _number_values(_out(calls[j])) if abs(x) > 1e-9]
    if any(_close(x, v) for x in frontier for v in values):
        return True
    for _ in range(depth):
        nxt = []
        for c in calls[j + 1:]:
            args = [y for y in _number_values(c.get("params") or {}) if abs(y) > 1e-9]
            if any(_close(x, y) for x in frontier for y in args):
                o = [x for x in _number_values(_out(c)) if abs(x) > 1e-9]
                if any(_close(x, v) for x in o for v in values):
                    return True
                nxt += o
        frontier = nxt
        if not frontier:
            break
    return False


def _producer_resolution(run, j):
    calls = run["calls"]
    made_by = {}
    for i, c in enumerate(calls[:j]):
        for p in _paths(_out(c)):
            made_by.setdefault(p, i)
    seen, queue = set(), collections.deque(_paths(calls[j].get("params")))
    while queue:
        p = queue.popleft()
        if p in seen or p not in made_by:
            continue
        seen.add(p)
        i = made_by[p]
        name = str(calls[i].get("name") or "")
        if name in DOCUMENTED_RESOLUTION:
            return DOCUMENTED_RESOLUTION[name]
        queue.extend(q for q in _paths(calls[i].get("params")) if q not in seen)
    return None


def g_unstated_pixel_size(run, answer):
    data = _answer(answer)
    if not data:
        return None
    head, question = _context_and_question(run)
    if PIXEL_SIZE_STATED.search(head) or PIXEL_SIZE_STATED.search(question):
        return None
    fields = [k for k, v in data.items() if METRIC_KEY.search(k) and _num(v) and abs(v) > 1e-9]
    if not fields:
        return None
    values = [float(data[k]) for k in fields]
    for j, c in _tool_calls(run):
        for k, v in (c.get("params") or {}).items():
            if "pixel_size" not in k or k.startswith("target") or not _num(v) or v <= 0:
                continue
            res = _producer_resolution(run, j)
            if not res or not _feeds(run, j, values):
                continue
            lo, hi = res
            mid = round((lo + hi) / 2.0, 6)
            if _close(float(v), mid, 0.02):
                continue
            if _unstated_pixel_size_rerun(run, c.get("name"), k, mid):
                continue
            doc = f"{lo:g} m per pixel" if lo == hi else f"{lo:g}-{hi:g} m per pixel"
            use = (f"use that resolution ({mid:g} m per pixel)" if lo == hi else
                   f"use the middle of that documented range ({mid:g} m per pixel)")
            return (f"{k} {v:g} not stated in the input or question",
                    f"The answer's {', '.join(fields)} came from a measurement made with {k}={v:g}, but neither the "
                    f"input context nor the question states a pixel size, so {v:g} is not given anywhere. The step that "
                    f"produced the measured raster documents its ground resolution as {doc}; with no stated pixel size, "
                    f"{use}. Re-run that measurement with {k}={mid:g}, redo the later steps that use its result (a "
                    "length scales with the pixel size, an area with its square; values in pixels do not change), and "
                    "answer again.")
    return None


def _body(call):
    p = call.get("params") if isinstance(call.get("params"), dict) else {}
    return [b for b in (p.get("calls") or []) if isinstance(b, dict)]


def _call_steps(call):
    p = call.get("params") if isinstance(call.get("params"), dict) else {}
    items = [it for it in (p.get("loop_over") or []) if isinstance(it, dict)] if isinstance(p.get("loop_over"), list) else []
    bind = p.get("bind") if isinstance(p.get("bind"), dict) else {}
    out = [(str(call.get("name") or ""), p, [])]
    for b in _body(call):
        args = dict(b.get("args") or {}) if isinstance(b.get("args"), dict) else {}
        for k, v in bind.items():
            args.setdefault(k, f"<item.{v}>")
        out.append((str(b.get("tool") or b.get("call") or ""), args, items))
    return out


def _resolve(value, items):
    m = re.fullmatch(r"<item\.(\w+)>", str(value))
    if m:
        return [it.get(m.group(1)) for it in items]
    return [value]


ANSWER_FORMAT = re.compile(r"\n[^\n]*\bJSON\b[^\n]*(?:\n((?:[ \t]*-[ \t]*\"[^\"\n]+\"[ \t]*:[^\n]*(?:\n|$))+)|[ \t]*$)")


def question_body(question):
    m = ANSWER_FORMAT.search(question or "")
    return (question or "")[:m.start()] if m else (question or "")


_RECORD_FORMAT = ANSWER_FORMAT


def _record_requested_keys(question):
    m = _RECORD_FORMAT.search(question or "")
    return re.findall(r"^\s*-\s*\"([^\"]+)\"\s*:", m.group(1) or "", re.M) if m else []


def _record_answer_object(answer):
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


METRIC_OUT = re.compile(r"(_m|_m2|_m3|_km|_km2|_ha|area|length|distance|perimeter)$", re.I)


def _guard(name, check):
    def guarded(run, answer):
        try:
            return check(run, answer)
        except Exception:
            return None
    guarded.__name__ = name
    return guarded


ANSWER_RULE_CHECKS = {
    **{name: _guard(name, fn) for name, fn in dict().items()},
    "g_unstated_pixel_size": _guard("g_unstated_pixel_size", g_unstated_pixel_size),
    "g_missing_keys": g_missing_keys,
    **{name: _guard(name, fn) for name, fn in dict().items()},
    **{name: _guard(name, fn) for name, fn in dict().items()},
}


def _answer_value(answer):
    text = str(answer or "")
    if "<Answer>" in text:
        text = text.split("<Answer>", 1)[1].split("</Answer>", 1)[0]
    start = text.find("{")
    if start < 0:
        return None
    try:
        value = json.JSONDecoder().raw_decode(text, start)[0]
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _json_out(call, full=True):
    for text in ((call.get("full"), call.get("text")) if full else (call.get("text"),)):
        text = str(text or "").strip()
        if not text[:1] in "[{":
            continue
        try:
            return json.JSONDecoder().raw_decode(text)[0]
        except ValueError:
            continue
    return None


_SHARE_KEY = re.compile(r"share|fraction|proportion", re.I)
_NOT_SHARE_KEY = re.compile(r"pct|percent|ratio", re.I)
_CHANGE_KEY = re.compile(r"shift|change|delta|diff|minus|growth|increase|decrease|gain|loss", re.I)
_PERCENT = re.compile(r"percent|%", re.I)


def share_range(run, answer):
    data = _answer_value(answer)
    if not data:
        return None
    question = str(run.get("question") or "")
    lines = dict(re.findall(r'^\s*-\s*"([^"]+)"\s*:\s*([^\n]*)$', question, re.M))
    body = question_body(question)
    found = []

    def walk(d, prefix="", top=None):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, prefix + k + ".", top or k)
                continue
            if not (_num(v) and _SHARE_KEY.search(k) and not _NOT_SHARE_KEY.search(k) and (v > 1 or v < 0)):
                continue
            if _CHANGE_KEY.search(prefix + k) or _PERCENT.search(lines.get(top or k, "")):
                continue
            words = [w for w in re.split(r"[_.]", prefix + k) if len(w) >= 4]
            if re.search(r"(percent|%)", body, re.I) and any(
                    re.search(r"\b" + re.escape(w) + r"\w*[^.]{0,60}(percent|%)|(percent|%)[^.]{0,60}\b" + re.escape(w),
                              body, re.I) for w in words):
                continue
            found.append((prefix + k, v))
    walk(data)
    if not found:
        return None
    keys = [k for k, _ in found]
    subject = keys[0] if len(keys) == 1 else "each of " + ", ".join(keys)
    return ("; ".join(f"{k} = {v:g} is a share outside [0, 1]" for k, v in found),
            f"{subject} is a part of a whole, so it lies in [0, 1]: divide the part by the whole that contains it; then "
            "answer again from this run's values.")


_PATH_FILE = re.compile(r"\.(png|tif|tiff|geojson|gpkg|shp|jpg|jpeg|npy)$", re.I)


def _file_fields(item):
    return {k: v for k, v in item.items() if isinstance(v, str) and k.endswith("path") and _PATH_FILE.search(v)}


def _duplicate_item(x, depth=0):
    if depth > 3:
        return None
    if isinstance(x, list) and len(x) >= 2 and all(isinstance(e, dict) for e in x):
        seen = collections.Counter(tuple(sorted(_file_fields(e).items())) for e in x if _file_fields(e))
        twice = [p for p, n in seen.items() if n > 1]
        if twice:
            return twice[0][0][1]
    if isinstance(x, dict):
        for v in x.values():
            found = _duplicate_item(v, depth + 1)
            if found:
                return found
    if isinstance(x, list):
        for v in x[:200]:
            found = _duplicate_item(v, depth + 1)
            if found:
                return found
    return None


def output_duplicate_items(run, answer):
    for call in run.get("calls") or []:
        out = _json_out(call, full=False)
        if out is None:
            continue
        dup = _duplicate_item(out)
        if dup:
            name = str(call.get("name"))
            item = str(dup).rsplit("/", 1)[-1]
            return (f"the output of {name} lists {item} twice",
                    f"The output of {name} lists the item {item} twice. Pass each file once and run it again: a count of "
                    "items counts distinct items.")
    return None


_ROUTE_KEY = re.compile(r"(^|_)(route|path)(_|$)", re.I)


def route_count_from_graph(run, answer):
    data = _answer_value(answer)
    if not data:
        return None
    outs = [o for o in (_json_out(c, full=False) for c in run.get("calls") or []) if isinstance(o, dict)]
    graph = {o.get(k) for o in outs for k in ("node_count", "edge_count") if _num(o.get(k)) and "path_pixels" not in o}
    if not any("path_pixels" in o and not o.get("path_pixels") for o in outs):
        return None
    for k, v in data.items():
        if _ROUTE_KEY.search(k) and _num(v) and v in graph:
            return (f"{k} = {v:g} is a whole graph's node or edge count; the route search found no path",
                    f"{k} = {v:g}. That count is the whole graph's (vec.build_graph node_count / edge_count); the route has "
                    "as many points as the path: none when no path was found (0, or null where the answer format "
                    "prescribes it).")
    return None


ANSWER_RULE_CHECKS.update({name: _guard(name, fn) for name, fn in dict(
    share_range=share_range, output_duplicate_items=output_duplicate_items,
    route_count_from_graph=route_count_from_graph).items()})


def _unstated_pixel_size_rerun(run, tool, key, value):
    for c in run.get("calls") or []:
        params = c.get("params") if isinstance(c.get("params"), dict) else {}
        v = params.get(key)
        if c.get("name") == tool and _num(v) and _close(float(v), value, 0.02):
            return True
    return False


_UNUSED_REDUCTION_VECTOR = re.compile(r"\.(geojson|json|shp|gpkg)$", re.I)
_UNUSED_REDUCTION_RASTER = re.compile(r"\.(tif|tiff|png|jpe?g)$", re.I)
_UNUSED_REDUCTION_MEASURE = re.compile(r"count|area|length|perimeter|distance|component|pixels", re.I)
_UNUSED_REDUCTION_FEATURES = re.compile(r"^(count|.*_count|components?|.*_components)$", re.I)
_UNUSED_REDUCTION_COUNT = ("output_count", "total_filtered")


def _unused_reduction_files(x, pattern, depth=0):
    found = set()
    if depth > 6:
        return found
    if isinstance(x, dict):
        for v in x.values():
            found |= _unused_reduction_files(v, pattern, depth + 1)
    elif isinstance(x, list):
        for v in x[:500]:
            found |= _unused_reduction_files(v, pattern, depth + 1)
    elif isinstance(x, str) and pattern.search(x.strip()):
        found.add(x.strip())
    return found


def _unused_reduction_measures(out, counts=False):
    if not isinstance(out, dict):
        return []
    pattern = _UNUSED_REDUCTION_FEATURES if counts else _UNUSED_REDUCTION_MEASURE
    return [float(v) for k, v in out.items() if _num(v) and pattern.search(str(k))]


def _unused_reduction_reaches(steps, files):
    files = set(files)
    for _, _, params, out in steps:
        read = _unused_reduction_files(params, _UNUSED_REDUCTION_VECTOR) | _unused_reduction_files(params, _UNUSED_REDUCTION_RASTER)
        if not read & files:
            continue
        if _unused_reduction_measures(out):
            return True
        files |= _unused_reduction_files(out, _UNUSED_REDUCTION_VECTOR) | _unused_reduction_files(out, _UNUSED_REDUCTION_RASTER)
    return False


def unused_reduction(run, answer):
    from . import tool_roles
    reducers = set(tool_roles.tools("vector_clip")) | set(tool_roles.tools("feature_filter"))
    if not reducers:
        return None
    steps = [(j, c, c.get("params") if isinstance(c.get("params"), dict) else {}, _out(c)) for j, c in _tool_calls(run)]
    source = {}
    for _, _, params, out in steps:
        rasters = _unused_reduction_files(params, _UNUSED_REDUCTION_RASTER)
        if len(rasters) == 1:
            for path in _unused_reduction_files(out, _UNUSED_REDUCTION_VECTOR) - _unused_reduction_files(params, _UNUSED_REDUCTION_VECTOR):
                source.setdefault(path, next(iter(rasters)))
    for pos, (j, c, params, out) in enumerate(steps):
        if c.get("name") not in reducers or not out:
            continue
        given = str(params.get("vector_path") or params.get("geojson_path") or "").strip()
        written = _unused_reduction_files(out, _UNUSED_REDUCTION_VECTOR) - _unused_reduction_files(params, _UNUSED_REDUCTION_VECTOR)
        later = steps[pos + 1:]
        if not given or not written or _unused_reduction_reaches(later, written):
            continue
        before = {given, source.get(given)} - {None}
        bad = next(((cc, pp, oo) for _, cc, pp, oo in later if _unused_reduction_measures(oo)
                    and before & (_unused_reduction_files(pp, _UNUSED_REDUCTION_VECTOR)
                                  | _unused_reduction_files(pp, _UNUSED_REDUCTION_RASTER))), None)
        if bad is None:
            continue
        superseded = any(cc.get("name") in reducers and str(pp.get("vector_path") or pp.get("geojson_path") or "").strip() == given
                         and _unused_reduction_reaches(later[k + 1:], _unused_reduction_files(oo, _UNUSED_REDUCTION_VECTOR)
                                                       - _unused_reduction_files(pp, _UNUSED_REDUCTION_VECTOR))
                         for k, (_, cc, pp, oo) in enumerate(later))
        if superseded:
            continue
        kept = next((out.get(k) for k in _UNUSED_REDUCTION_COUNT if _num(out.get(k))), None)
        if _num(out.get("input_count")) and kept is not None and kept == out.get("input_count"):
            continue
        if kept is not None and any(_close(v, float(kept)) for v in _unused_reduction_measures(bad[2], counts=True)):
            continue
        name = lambda p: str(p).rsplit("/", 1)[-1]
        count = f" ({kept:g} features)" if kept is not None else ""
        measured = sorted(before & (_unused_reduction_files(bad[1], _UNUSED_REDUCTION_VECTOR)
                                    | _unused_reduction_files(bad[1], _UNUSED_REDUCTION_RASTER)))
        output = sorted(written)[0]
        return (f"{c.get('name')} wrote {name(output)}{count}, which no later measurement reads; {bad[0].get('name')} "
                f"measured {name(measured[0])}, the layer before that step",
                f"{c.get('name')} reduced {name(given)} to {name(output)}{count}, but {bad[0].get('name')} then measured "
                f"{name(measured[0])}, the layer before that step, and no measurement read the step's output. When the "
                "question applies a step and then measures the features it leaves, the measurement uses the step's "
                f"output: run {bad[0].get('name')} on {name(output)} (or on a layer made from it) and answer again.")
    return None


ANSWER_RULE_CHECKS.update({name: _guard(name, fn) for name, fn in dict(unused_reduction=unused_reduction).items()})


ANSWER_CHECKS.update(ANSWER_RULE_CHECKS)


CD_GROUP_CLASSES = dict(no_damage=r"no[- ]damage|undamaged|intact", minor=r"\bminor", major=r"\bmajor",
                        destroyed=r"destroy|collapsed")
CD_GROUP_LABEL = dict(no_damage="no-damage", minor="minor-damage", major="major-damage", destroyed="destroyed")
GROUP_STAT = re.compile(r"\b(average|mean|total)\b", re.I)
GROUP_POOLED = re.compile(r"\b(combined|together|altogether|overall|in total|all of them)\b", re.I)
AREA_ASK = re.compile(r"\barea\b|\bfootprint", re.I)
AREA_VALUE = re.compile(r"(-?\d[\d,]*\.?\d*)\s*(?:m\^?2|m²|square met(?:er|re)s?|sq\.? ?m|px\^?2|square pixels?|pixels?\b)", re.I)
GSD_M_PER_PX = re.compile(r"(?:\bGSD\b|ground sampl\w* distance)\s*(?:=|:|of|is)?\s*(\d*\.?\d+)|"
                          r"(\d*\.?\d+)\s*(?:m|meters?|metres?)\s*(?:/|per)\s*(?:px|pixels?)\b", re.I)


def _cd_group_classes(text):
    return {k for k, p in CD_GROUP_CLASSES.items() if re.search(p, text or "", re.I)}


GROUP_VALUES_SCALE = re.compile(r"(?<![\w.])[\d.]+\s*(?:m\^?2|m²|square met(?:er|re)s?)\s*(?:/|per)\s*(?:px|pixels?)"
                                r"(?:\^?2|²)?|\(\s*GSD[^)]*\)", re.I)


@needs("change_reader", gate=True)
def group_values(run, answer):
    q = run["question"]
    if not (GROUP_STAT.search(q) and AREA_ASK.search(q)) or GROUP_POOLED.search(q):
        return None
    asked = _cd_group_classes(q)
    if len(asked) < 2:
        return None
    readers = set(tool_roles.tools("change_reader"))
    lists = {}
    for c in run["calls"]:
        if c["name"] not in readers or c["error"]:
            continue
        named = _cd_group_classes(str(_call_params(c).get("text") or "")) & asked
        found = [tuple(float(v) for v in m) for m in CD_BOX.findall(c["text"] or "")]
        if len(named) == 1 and found:
            lists[next(iter(named))] = found
    if len(lists) < 2 or len(AREA_VALUE.findall(GROUP_VALUES_SCALE.sub(" ", answer or ""))) >= len(lists):
        return None
    m = GSD_M_PER_PX.search(q)
    gsd = float(m.group(1) or m.group(2)) if m else None
    mean = bool(re.search(r"\b(average|mean)\b", q, re.I))
    parts = []
    for k in [k for k in CD_GROUP_CLASSES if k in lists]:
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in lists[k]]
        px = sum(areas) / len(areas) if mean else sum(areas)
        parts.append(f"{CD_GROUP_LABEL[k]}: {len(areas)} buildings, {'average' if mean else 'total'} {px:,.1f} px^2"
                     + (f" = {px * gsd * gsd:,.2f} m^2 (GSD {gsd:g} m/px)" if gsd else ""))
    return ("an area statistic of several damage groups answered with fewer values than groups",
            "The question asks the " + ("average" if mean else "total") + " area of each named building group, not one "
            "pooled value. Computed from this run's <<tool:change_reader>> lists (one box per building; box area = width "
            "x height): " + "; ".join(parts) + ". Answer with one value per group, using these values.")


ANSWER_CHECKS.update(group_values=group_values)


PER_ITEM = re.compile(r"\b(?:for each|for every|each of the|every one of|one call per|per (?:date|day|file|image|item|"
                      r"scene|tile|year|month|time step))\b", re.I)
LIST_NOTE = ("{tool} accepts a list for {args}: make ONE call with all the items as lists (the same order in every list; the "
             "results come back as a list in that order) instead of one call per item.")


def batch_arguments(tool):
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


FILE_VALUE = re.compile(r"[\\/]?[^\s\\/]+\.[A-Za-z][A-Za-z0-9]{1,4}$")


SAME_PATH_OK = re.compile(r"\b(?:provid\w*|giv\w*|pass\w*|us\w*) (?:the )?same (?:image |file |input )?(?:path|file|image|input)s?\b"
                          r"|\bsame (?:image |file )?(?:path|file)s? (?:in|for) (?:both|\w+ and \w+)", re.I)


def _same_path_documented(tool):
    try:
        from .tool_schemas import TOOL_SCHEMA_BY_NAME
        return bool(SAME_PATH_OK.search(str(((TOOL_SCHEMA_BY_NAME.get(tool) or {}).get("function") or {}).get("description") or "")))
    except Exception:
        return False


def _file_list(value):
    if isinstance(value, str) and value.strip().startswith("["):
        text = value.strip()
        try:
            value = json.loads(text)
        except ValueError:
            try:
                import ast
                value = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return None
    if isinstance(value, (list, tuple)) and value and all(isinstance(v, str) and FILE_VALUE.search(v.strip()) for v in value):
        return tuple(v.strip() for v in value)
    return None


def _call_params(call):
    return call["params"] if isinstance(call.get("params"), dict) else {}


def _strip_note(text):
    return str(text or "").split("[Answer check")[0]


READING_BOX = re.compile(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")


def _reading_boxes(text):
    return [tuple(float(v) for v in m) for m in READING_BOX.findall(str(text or ""))]


def _singular(word):
    word = word.lower()
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


BUILD = r"(?:buildings?|houses?|homes?|structures?|dwellings?|residences?|roofs?)"
BUILD_WORD = re.compile(r"\b" + BUILD + r"\b", re.I)
SHARE = r"(?:\b(?:ratio|percent|percentage|proportion|share|fraction|out of)\b|%)"
SHARE_BUILD = re.compile(SHARE + r"[^.?;]*?\b" + BUILD + r"\b|\b" + BUILD + r"\b[^.?;]*?" + SHARE,
                             re.I)
AREA_SHARE = re.compile(r"\barea\b|footprint|m2|m²|square", re.I)
DAMAGE_GROUP = re.compile(r"\b(no-damage|no damage|intact|undamaged|damaged|minor|major|destroyed)\b", re.I)
DAMAGE_ATTR = re.compile(r"damage|condition|destroy|intact", re.I)
SINGLE_IMAGE = ("CountGivenObject", "ObjectDetection", "TextToBbox", "SegmentObjectPixels")


def _change_calls(run):
    readers = set(tool_roles.tools("change_reader"))
    cd = [c for c in run["calls"] if c["name"] in readers and not c["error"]]
    if not cd:
        return None
    other = [c for c in run["calls"] if c["name"] in SINGLE_IMAGE and not c["error"]
             and BUILD_WORD.search(str(_call_params(c).get("text", "")))]
    return (cd, other) if other else None


SHARE_NOTE = (
    "The share takes its part and its whole from different sources: two different detectors need not find the same "
    "buildings, so the share is not meaningful (it can even exceed 100 %). <<tool:change_reader>> classifies each "
    "building its detector found in the pre-event image; it can report the total and the number in each damage class, "
    "and a destroyed building still counts as a building. Take the part and the whole from the same source: for a "
    "share of buildings, the total and the number in the asked class(es) from one <<tool:change_reader>> call; for a "
    "share of area, the area_px sums of the same buildings from that table (or both areas from the same segmenter on "
    "the same image). Use the damage class(es) the question's words name; when a word could name more than one class, "
    "say which classes were counted. Then answer again.")


@needs("change_reader", gate=True)
def share_one_source(run, answer):
    q = run["question"]
    base = _change_calls(run)
    if not base or not SHARE_WORDS.search(q) or not SHARE_BUILD.search(q):
        return None
    tools = ", ".join(sorted({c["name"] for c in base[1]}))
    kind = "area share" if AREA_SHARE.search(q) else "share"
    return (f"a {kind} of buildings in a run with <<tool:change_reader>> and single-image results ({tools})",
            SHARE_NOTE)


GROUP_NOTE = (
    "A re-detection of one image carries no damage class. Take every group the question names from "
    "<<tool:change_reader>> (one request per class if needed), or from <<tool:region_reader>> on each building's box, "
    "and measure distances or areas on the boxes it returned, not on a re-detection of one image. Take the total from "
    "<<tool:change_reader>> too, unless the question asks for the total of another image (e.g. the buildings visible in "
    "the post-event image).")


@needs("change_reader", optional=("region_reader",), gate=True)
def change_groups(run, answer):
    q = run["question"]
    base = _change_calls(run)
    if not base or not DAMAGE_GROUP.search(q) or SHARE_WORDS.search(q):
        return None
    readers = set(tool_roles.tools("region_reader"))
    if any(c["name"] in readers and DAMAGE_ATTR.search(json.dumps(c["params"], default=str)) for c in run["calls"]):
        return None
    tools = ", ".join(sorted({c["name"] for c in base[1]}))
    return (f"damage group '{DAMAGE_GROUP.search(q).group(0)}' with a single-image building result ({tools})",
            GROUP_NOTE)


INDEX_ASK = {
    "NDVI": re.compile(r"\bNDVI\b|vegetat|greenness|\bgreen\b|(?<!enhanced )regrowth|vegetation recovery", re.I),
    "NDBI": re.compile(r"\bNDBI\b|built[- ]up|\burban\b|impervious|built area", re.I),
    "NBR": re.compile(r"\bd?NBR\b|\bburn|\bfire\b|wildfire|unburn|enhanced regrowth", re.I),
}
INDEX_FIG = {
    "NDVI": re.compile(r"\bNDVI\b|vegetation (?:loss|gain)", re.I),
    "NDBI": re.compile(r"\bNDBI\b|urban (?:growth|decrease)", re.I),
    "NBR": re.compile(r"\bd?NBR\b|burn severity|\bunburned\b|enhanced regrowth", re.I),
}
PCT = re.compile(r"\d+(?:\.\d+)?\s*%")
INDEX_NOTE = (
    "Give the figures the question asks for, from the index it asks about (by name or by its quantity), as the tool "
    "reports them; report the classes the question asks for, also those at 0 %. Give every class only when the "
    "question asks for the distribution over classes. Leave out the figures of an index the question neither names nor "
    "asks about.")


def index_scope(run, answer):
    q = run["question"]
    asked = sorted(k for k, p in INDEX_ASK.items() if p.search(q))
    if not asked or not re.search(r"\d", answer or ""):
        return None
    pieces = re.split(r"\n+|(?<=[.;])\s+", answer or "")
    extra = [k for k, p in INDEX_FIG.items() if k not in asked and any(p.search(s) and PCT.search(s) for s in pieces)]
    if not extra:
        return None
    return (f"the answer gives {', '.join(extra)} figures; the question asks about {', '.join(asked)}", INDEX_NOTE)


DESCRIBE = re.compile(r"\b(describe|explain|characteri[sz]e|analy[sz]e|summari[sz]e)\b", re.I)
SHOWN = re.compile(r"\b(map|image|rendered|render|visuali[sz]ation|overlay|surroundings?|layout|pattern|distribution|"
                       r"clusters?|clustering|spread|concentration|arrangement|spatial|setting|context|location|"
                       r"positions?)\b", re.I)
ASKED_QUANTITY = re.compile(r"\b(distances?|travel times?|times?|statistics?|values?|NDVI|NDBI|NBR|index|indices|change|"
                          r"area|counts?|numbers?|percentages?|ratio|shares?|severity)\b", re.I)
DESCRIBE_STOP = re.compile(r"[.;?]|,?\s+(?:and|then)\s+(?=(?:show|display|visuali[sz]e|compute|calculate|list|count|"
                               r"report|give|provide|identify|find|determine|estimate|measure|map)\b)", re.I)
LOOK_TOOLS = ("ImageDescription", "RegionAttributeDescription")


@needs("region_reader")
def describe_rendered_output(run, answer):
    q = run["question"]
    m = DESCRIBE.search(q)
    if not m:
        return None
    rest = q[m.end():]
    stop = DESCRIBE_STOP.search(rest)
    obj = rest[:stop.start()] if stop else rest
    if not SHOWN.search(obj) or ASKED_QUANTITY.search(obj):
        return None
    rendered = [c for c in run["calls"] if c["name"] in RENDER_TOOLS and not c["error"]]
    if not rendered:
        return None
    outs = []
    for c in rendered:
        saved = re.search(r"saved to (\S+)", c["text"] or "")
        if saved:
            outs.append(saved.group(1).strip("."))
    if any(c["name"] in LOOK_TOOLS and str(_call_params(c).get("image", "")) in set(outs) for c in run["calls"]):
        return None
    shown = outs[-1] if outs else "the rendering step's output file"
    asked = " ".join(obj.split()).strip(" ,")[:160]
    return (f"the question asks to describe '{obj.strip()[:80]}' and no description call looked at the rendered output",
            f"Look at the rendered output before answering: call <<tool:region_reader>> on {shown} without a box (the "
            f"whole rendered image) with the attribute '{asked}'. Describe only what it shows, and take names and "
            f"values from the tool results, not from the picture.")


REL_Q = re.compile(r"\b(touching|touch|overlapping|adjacent|next to|beside|outside|close to|near|nearby|in front of|"
                       r"around|surrounding|attached|connected to|parked (?:outside|by|near|next to))\b", re.I)
STATED = re.compile(r"\b\d+(\.\d+)?\s*-?\s*(m|meters?|metres?|km|px|pixels?)\b", re.I)
REL_B = re.compile(r"\b(touching|overlapping|adjacent|next to|beside|outside|close to|near|nearby|in front of|"
                       r"on the (?:[a-z-]+\s+){0,2}(?!image\b|picture\b|scene\b|area\b|region\b|frame\b)[a-z-]+)\b", re.I)
NEAR_C = re.compile(r"\b(outside|around|surrounding|in the vicinity|nearby|next to|beside|adjacent|"
                        r"parked (?:outside|by|near|next to)|in front of)\b", re.I)
RELATION_NOTE = (
    "Check the relation on each object with <<tool:region_reader>> on that object's box (attribute = the relation). If "
    "you count in a region instead, size it from a distance the question states, or use one that holds X's "
    "surroundings, and say which region was used. Then answer again.")


@needs("region_reader", gate=True)
def relation_per_object(run, answer):
    q = run["question"]
    if not (REL_Q.search(q) or REL_B.search(q) or NEAR_C.search(q)) or STATED.search(q):
        return None
    found = []
    if PROXIMITY_WORDS.search(q) or re.search(r"\b(touching|overlapping|outside)\b", q, re.I):
        for c in run["calls"]:
            if c["name"] not in ("Solver", "Calculator"):
                continue
            code = str(_call_params(c).get("command") or _call_params(c).get("expression") or "")
            values = []
            for m in INVENTED_CUTOFF.finditer(code):
                v = next((g for g in (m.group(3), m.group(6), m.group(9)) if g), None)
                if v is not None:
                    values.append(float(v))
            positive = [v for v in values if v > 0]
            if positive:
                found.append(f"(a) a calculation decided it with the cutoff {positive[0]:g}")
                break
    dets = [c for c in run["calls"] if c["name"] in ("TextToBbox", "ObjectDetection", "SegmentObjectPixels")]
    empty = [c for c in dets if re.search("no detections found", c["text"][:200], re.I)]
    nonempty = [c for c in dets if not re.search("no detections found", c["text"][:200], re.I)]
    readers = set(tool_roles.tools("region_reader"))
    rel_read = [c for c in run["calls"] if c["name"] in readers and REL_B.search(str(_call_params(c).get("attribute", "")))]
    if REL_B.search(q) and empty and nonempty and not rel_read:
        found.append(f"(b) the detection of '{str(_call_params(empty[0]).get('text'))[:40]}' returned nothing")
    if NEAR_C.search(q):
        det = []
        for c in run["calls"]:
            if c["name"] in ("TextToBbox", "ObjectDetection"):
                det += [(str(_call_params(c).get("text", "")).lower(), b) for b in _reading_boxes(_strip_note(c["text"]))]
            if c["name"] == "CountGivenObject" and _call_params(c).get("bbox"):
                bb = _reading_boxes(str(_call_params(c).get("bbox")))
                own = [t for t, b in det if bb and all(abs(u - v) <= 1 for u, v in zip(b, bb[0]))]
                asked = str(_call_params(c).get("text") or "").lower()
                head = _singular(asked.split()[-1]) if asked.split() else ""
                if own and head and all(head not in t for t in own):
                    found.append(f"(c) '{asked[:40]}' counted inside the box of '{own[0][:30]}'")
                    break
    if not found:
        return None
    return ("the relation the question asks is decided without checking it per object: " + "; ".join(found),
            RELATION_NOTE)


NAMED_NUMBER = {"two": 2, "both": 2, "three": 3, "2": 2, "3": 3, "4": 4, "four": 4}
NAMED = re.compile(r"\b(?:the\s+(two|three|four|2|3|4)|both(?:\s+of\s+the)?)\s+([a-z-]+(?:\s+[a-z-]+)?)", re.I)
MEASURE = re.compile(r"\b(largest|smallest|biggest|nearest|closest|farthest|furthest|longest|shortest|tallest|highest|"
                         r"lowest|most|least|first|last|leftmost|rightmost|top|bottom)\b", re.I)
INSTANCES_NOTE = (
    "When the question names N objects ('the two buildings') without a selecting measure (largest, nearest) and the "
    "detector returns more, find the N that match what the question says about them by checking every candidate with "
    "<<tool:region_reader>>; do not take N arbitrary boxes; if nothing the question says separates them, report which "
    "ones were used.")


@needs("region_reader", gate=True)
def presupposed_instances(run, answer):
    q = run["question"]
    m = NAMED.search(q)
    if not m or MEASURE.search(q):
        return None
    n = NAMED_NUMBER.get((m.group(1) or "both").lower(), 2)
    dets = [c for c in run["calls"] if c["name"] in DETECTORS and not _call_params(c).get("top1")]
    if not dets:
        return None
    most = max(len(_reading_boxes(_strip_note(c["text"]))) for c in dets)
    if most <= n:
        return None
    readers = set(tool_roles.tools("region_reader"))
    checked = [c for c in run["calls"] if c["name"] in readers and _call_params(c).get("bbox")]
    if len(checked) >= most:
        return None
    return (f"the question names {n} objects ('{m.group(0)}'), a detection returned {most}, {len(checked)} boxes were "
            f"checked", INSTANCES_NOTE)


COLOUR = r"white|black|gr[ae]y|silver|red|maroon|blue|navy|teal|green|yellow|orange|brown|tan|beige|purple|pink"
COLOUR_CANON = {"grey": "gray", "silver": "gray", "maroon": "red", "navy": "blue", "teal": "blue"}
SAME_COLOUR_Q = re.compile(r"\b(same|identical|matching)\s+colou?rs?\b|\bdifferent colou?rs?\b|"
                               r"\bcolou?rs? (?:are |is )?(?:the )?same\b", re.I)
NOT_SAME_COLOUR = re.compile(r"\b(not (?:all )?(?:the )?same colou?r|different colou?rs?|are not (?:all )?(?:the )?same|"
                                 r"is not the same|no,)", re.I)
COLOUR_NOTE = (
    "Compare each object's dominant colour; a trim is not a different colour unless the question asks about the colour "
    "scheme. When a reading names two colours, ask <<tool:region_reader>> which one covers most of the object before "
    "deciding.")


def _colours(text):
    m = re.search(r"answer\s*:\s*\**\s*([^\n]*)", text, re.I)
    s = re.split(r"\bevidence\b", (m.group(1) if m else text).lower())[0]
    return [COLOUR_CANON.get(c, c) for c in re.findall(COLOUR, s)]


@needs("region_reader", gate=True)
def dominant_colour(run, answer):
    if not SAME_COLOUR_Q.search(run["question"]):
        return None
    readers = set(tool_roles.tools("region_reader"))
    readings = [_colours(c["text"]) for c in run["calls"] if c["name"] in readers
                and re.search(r"colou?r", str(_call_params(c).get("attribute", "")), re.I)]
    readings = [r for r in readings if r]
    if len(readings) < 2 or not any(len(set(r)) > 1 for r in readings):
        return None
    common = set.intersection(*[set(r) for r in readings])
    if not common or not NOT_SAME_COLOUR.search((answer or "")[:200]):
        return None
    return (f"the readings {readings[:4]} share {', '.join(sorted(common))}, the answer says the colours differ",
            COLOUR_NOTE)


OBJECT_ANSWER_RULES = {name: _rule_guard(name, fn) for name, fn in dict(
    share_one_source=share_one_source, change_groups=change_groups, index_scope=index_scope,
    describe_rendered_output=describe_rendered_output, relation_per_object=relation_per_object,
    presupposed_instances=presupposed_instances, dominant_colour=dominant_colour).items()}
ANSWER_CHECKS.update(OBJECT_ANSWER_RULES)


ORIENT_ATTR = re.compile(r"orient|direction|heading|facing|point|angle|bearing|azimuth|rotation", re.I)


READER_CANNOT = re.compile(r"answer\s*:\s*\**\s*cannot determine", re.I)
MOTION_ATTR = re.compile(r"\b(mov\w*|travel\w*|going|motion)\b", re.I)
FRONTED_OBJECTS = r"(vehicles?|cars?|trucks?|bus(?:es)?|trains?|ships?|boats?|vessels?|aircraft|airplanes?|planes?|helicopters?|jets?)"
DIRECTION_Q = re.compile(r"\b(which|what)\s+(way|direction)\b[^?]{0,60}\b(mov\w*|travel\w*|head\w*|going|bound)\b"
                             r"|\b(mov\w*|travel\w*|head\w*|going|sail\w*|driv\w*)\s+(towards?|toward|to the|north\w*|"
                             r"south\w*|east\w*|west\w*)\b"
                             r"|\b(north|south|east|west)bound\b(?!\s+(road|lane|carriageway|side|direction of the road))",
                             re.I)
WHETHER_MOVING = re.compile(r"\b(is|are)\b[^?]{0,40}\b(moving|stationary|parked|anchored|in motion|docked)\b\s*(\?|or\b)",
                                re.I)
HEADING_ATTRIBUTE = "heading direction (which way its front / bow / nose points)"
MOTION_NOTE = (
    "Note: the reader could not determine the movement from one image, so it was asked again for the "
    "heading direction (which way its front / bow / nose points); this is its reply. The answer must say: the direction "
    "of travel is inferred from the heading (or from a visible wake).")


def motion_reask(name, params, text, question=""):
    if name not in tool_roles.tools("region_reader") or not isinstance(params, dict):
        return None
    try:
        attr = str(params.get("attribute") or "")
        if not READER_CANNOT.search(text or "") or not MOTION_ATTR.search(attr):
            return None
        q = question or ""
        if not (DIRECTION_Q.search(q) and re.search(rf"\b{FRONTED_OBJECTS}\b", q, re.I)) or WHETHER_MOVING.search(q):
            return None
        return dict(params, attribute=HEADING_ATTRIBUTE), MOTION_NOTE
    except Exception as error:
        RULE_ERRORS.append(("motion_reask", repr(error)[:300]))
        return None


RESOLUTION = re.compile(r"Spatial resolution: ([0-9.]+)\s*m?(?:\s*-\s*([0-9.]+)\s*m)?")
RESOLUTION_INPUT_LINE = re.compile(r"-\s*([A-Za-z0-9_.]+)\s*:\s*([a-zA-Z0-9 -]+?),\s*(?:([0-9.]+)\s*m/px,\s*)?path\s+(\S+)")
PRODUCTS = {
    "seg.building_lowres": {"buildings"},
    "seg.building_damage": {"buildings", "building_damage_classes", "intact_buildings", "destroyed_buildings"},
    "seg.building_damage_opt_sar": {"buildings", "building_damage_classes", "intact_buildings", "destroyed_buildings"},
    "seg.building_intact_aerial": {"intact_buildings"}, "seg.building_destroyed_aerial": {"destroyed_buildings"},
    "seg.building_damage_aerial": {"major_damage_buildings"},
    "seg.swimming_pool": {"pools"}, "seg.pool_aerial": {"pools"},
    "seg.road_damage": {"roads", "road_condition_classes", "intact_roads", "blocked_roads", "flooded_roads"},
    "seg.road_intact_aerial": {"intact_roads"}, "seg.road_debris_aerial": {"blocked_roads"},
}


def _tool_text_list():
    from . import tool_schemas
    docs = getattr(tool_schemas, "TOOL_DOCS", None) or {}
    out = {}
    for schema in tool_schemas.TOOL_SCHEMAS:
        function = schema["function"]
        text = docs.get(function["name"]) or function.get("description") or ""
        m = RESOLUTION.search(text)
        if not m:
            continue
        props = set((function.get("parameters") or {}).get("properties") or {})
        if re.search(r"\b14[- ]band", text, re.I):
            needs_ = "14band"
        elif {"pre_image_path", "post_image_path"} <= props:
            needs_ = "pair_opt_sar" if re.search(r"\bSAR\b", text) else "pair_opt"
        else:
            needs_ = "single"
        lo = float(m.group(1))
        out[function["name"]] = ((lo, float(m.group(2)) if m.group(2) else lo), needs_)
    return out


def _asked_products(q):
    q, asked = q.lower(), set()
    if re.search(r"\bbuilding|house|structure", q):
        if re.search(r"intact|undamaged|no[- ]damage|not damaged", q):
            asked.add("intact_buildings")
        if re.search(r"destroyed|totally", q):
            asked.add("destroyed_buildings")
        if re.search(r"major", q):
            asked.add("major_damage_buildings")
        if re.search(r"damage|damaged|partially", q):
            asked.add("building_damage_classes")
        asked.add("buildings")
    if re.search(r"\bpool", q):
        asked.add("pools")
    if re.search(r"\broad", q):
        asked.add("roads")
        if re.search(r"intact", q):
            asked.add("intact_roads")
        if re.search(r"block|debris", q):
            asked.add("blocked_roads")
        if re.search(r"flood", q):
            asked.add("flooded_roads")
        if re.search(r"damage|condition", q):
            asked.add("road_condition_classes")
    return asked


def _resolution_guard_items(meta, plan, calls=(), reference=None):
    try:
        import math
        tools = _tool_text_list()
        if not tools:
            return []
        meta = meta or {}
        context = str(meta.get("model_input") or "") + "\n" + str(meta.get("text") or "")
        inputs = {m.group(4): (m.group(1), m.group(2).strip().lower(), float(m.group(3)) if m.group(3) else None)
                  for m in RESOLUTION_INPUT_LINE.finditer(context)}
        roles = {v[0]: v[1] for v in inputs.values()}
        question = question_body(str(meta.get("text") or ""))
        asked = _asked_products(question)

        def accepts(tool):
            need = tools[tool][1]
            pre_optical = "optical" in roles.get("pre_image", "")
            if need == "pair_opt":
                return pre_optical and "optical" in roles.get("post_image", "")
            if need == "pair_opt_sar":
                return pre_optical and "sar" in roles.get("post_image", "")
            if need == "14band":
                return any("multispectral" in v[1] for v in inputs.values())
            return any("optical" in v[1] for v in inputs.values())

        def distance(g, tool):
            lo, hi = tools[tool][0]
            if lo <= g <= hi:
                return 0.0
            return abs(math.log(g / hi)) if g > hi else abs(math.log(lo / g))

        def products(tool):
            return PRODUCTS.get(tool, {tool.split(".", 1)[-1]})

        used = []
        for call in calls or ():
            name, params = call
            if name in tools:
                used.append((name, params if isinstance(params, dict) else {}))
            for step in ((params or {}).get("calls") or []) if isinstance(params, dict) else []:
                if isinstance(step, dict) and step.get("tool") in tools:
                    used.append((step["tool"], step.get("args") or {}))
        text = " ".join(f"{s.get('instruction', '')} {' '.join(s.get('candidate_tools') or [])}"
                        for s in list(plan or []) + list(reference or []) if isinstance(s, dict))
        for tool in sorted(t for t in tools if re.search(r"(?<![\w.])" + re.escape(t) + r"(?![\w])", text)):
            if tool not in {u[0] for u in used}:
                used.append((tool, {}))
        found = []
        for tool, params in used:
            sizes = [inputs[v][2] for v in params.values() if isinstance(v, str) and v in inputs and inputs[v][2]]
            if sizes:
                g = sizes[0]
            else:
                optical = {v[2] for v in inputs.values() if v[2] and "optical" in v[1]}
                g = optical.pop() if len(optical) == 1 else None
            if not g:
                continue
            for product in sorted((products(tool) & asked) or products(tool)):
                better = [a for a in tools if a != tool and product in products(a) and accepts(a)
                          and distance(g, a) < distance(g, tool) - 1e-9]
                if better:
                    best = min(better, key=lambda a: distance(g, a))
                    found.append(dict(tool=tool, best=best, tool_range=tools[tool][0], best_range=tools[best][0], size=g))
                    break
        return found
    except Exception as error:
        RULE_ERRORS.append(("resolution_guard", repr(error)[:300]))
        return []


DEDUP_BOX_LINE = re.compile(r"^\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*"
                            r"(-?\d+(?:\.\d+)?)\s*\)\s*,?\s*(.*?)\s*$")
DEDUP_BOX_SCORE = re.compile(r",?\s*(?:score\s*[:=]?\s*)?-?\d+(?:\.\d+)?\s*$", re.I)
NUMBER_TEXT = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def _dedup_boxes_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _dedup_boxes_inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _dedup_boxes_same(a, b):
    small = min(_dedup_boxes_area(a), _dedup_boxes_area(b))
    if small <= 0:
        return False
    inter = _dedup_boxes_inter(a, b)
    union = _dedup_boxes_area(a) + _dedup_boxes_area(b) - inter
    return inter / union >= 0.5 or inter >= 0.7 * small


def _dedup_boxes_detectors():
    return set(tool_roles.tools("detector")) | set(tool_roles.tools("class_detector"))


def _dedup_boxes_code_tools():
    return set(tool_roles.tools("solver")) | set(tool_roles.tools("calculator"))


def _dedup_boxes_code(call):
    return " ".join(str(v) for v in _call_params(call).values() if isinstance(v, str))


def _dedup_boxes_shown(text):
    return re.split(r"\s+Note:|\[Answer check", str(text or ""))[0]


def _dedup_boxes_detections(run):
    names = _dedup_boxes_detectors()
    out = []
    for j, c in enumerate(run["calls"]):
        if c["name"] not in names:
            continue
        shown = _dedup_boxes_shown(c["text"])
        found, labels = [], []
        for line in shown.splitlines():
            m = DEDUP_BOX_LINE.match(line)
            if m:
                found.append(tuple(float(v) for v in m.groups()[:4]))
                labels.append(DEDUP_BOX_SCORE.sub("", m.group(5) or "").strip(" ,").lower())
        if not found:
            found = _reading_boxes(shown)
            labels = [""] * len(found)
        p = _call_params(c)
        out.append(dict(index=j, name=c["name"], text=str(p.get("text") or "").strip(),
                        top1=str(p.get("top1")).strip().lower() == "true", boxes=found, labels=labels,
                        image=str(p.get("image") or "img_1")))
    return out


def _dedup_boxes_literal(box, code):
    parts = [re.escape(f"{v:g}") + r"(?:\.0+)?" for v in box]
    return re.search(r"(?<![\d.])" + r"[^\d.]{1,3}".join(parts) + r"(?![\d.])", code or "") is not None


def _direction_qualifier_box_size(run, image="img_1"):
    images = run.get("images") or []
    index = int(re.sub(r"\D", "", str(image or "img_1")) or 1) - 1
    try:
        from PIL import Image
        return Image.open(images[index if 0 <= index < len(images) else 0]).size
    except Exception:
        return None


DEDUP_BOXES_QUESTION = re.compile(r"\b(how many|number of|count\w*|total\w*|sum|average\w*|mean|ratio|percent\w*|"
                                  r"proportion|density|both|each other|the (?:two|three|four|five|[2-9]))\b", re.I)
DEDUP_BOXES_NOTE = ("Boxes {a} and {b} of the '{text}' detection overlap as one object does (the detector does not "
                    "deduplicate its boxes): treat them as one object, then answer again.")


def dedup_boxes(run, answer):
    if not DEDUP_BOXES_QUESTION.search(run["question"] or ""):
        return None
    tools = _dedup_boxes_code_tools()
    codes = [_dedup_boxes_code(c) for c in run["calls"] if c["name"] in tools]
    if not codes:
        return None
    for d in _dedup_boxes_detections(run):
        if d["top1"] or len(d["boxes"]) < 2:
            continue
        bs, labels = d["boxes"], d["labels"]
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                if labels[i] != labels[j] or not _dedup_boxes_same(bs[i], bs[j]):
                    continue
                if any(_dedup_boxes_literal(bs[i], code) and _dedup_boxes_literal(bs[j], code) for code in codes):
                    text = d["text"] or labels[i] or "detection"
                    return (f"boxes {fmt(bs[i])} and {fmt(bs[j])} of the '{text}' detection mark one object and are "
                            f"both used", DEDUP_BOXES_NOTE.format(a=fmt(bs[i]), b=fmt(bs[j]), text=text))
    return None


TOP1_BOX_DOUBT_NOTE = (
    "The top1 '{text}' box {b} lies inside the '{t2}' box {b2} it is measured against; a top1 box alone does not show "
    "that the object is present. Check it with <<tool:region_reader>> or detect it again with top1=false or other "
    "wording, then measure again.")
TOP1_BOX_DOUBT_FILLER = {"the", "and", "with", "for", "near", "from", "into", "that", "this", "any", "all", "its"}


def _top1_box_doubt_words(text):
    return {_look_missing_sing(w) for w in re.findall(r"[a-z]{3,}", str(text or "").lower())} - TOP1_BOX_DOUBT_FILLER


@needs("region_reader")
def top1_box_doubt(run, answer):
    tools = _dedup_boxes_code_tools()
    codes = [_dedup_boxes_code(c) for c in run["calls"] if c["name"] in tools]
    if not codes:
        return None
    dets = _dedup_boxes_detections(run)
    for d in dets:
        if not d["top1"] or len(d["boxes"]) != 1 or not d["text"]:
            continue
        b = d["boxes"][0]
        words = _top1_box_doubt_words(d["text"])
        if _dedup_boxes_area(b) <= 0 or any(e["index"] > d["index"] and words & _top1_box_doubt_words(e["text"])
                                            for e in dets):
            continue
        for e in dets:
            if e["index"] == d["index"] or e["text"].lower() == d["text"].lower():
                continue
            for k, b2 in enumerate(e["boxes"]):
                if (b2 == b or _dedup_boxes_area(b2) < 2 * _dedup_boxes_area(b)
                        or _dedup_boxes_inter(b, b2) < 0.7 * _dedup_boxes_area(b)):
                    continue
                if any(_dedup_boxes_literal(b, code) and _dedup_boxes_literal(b2, code) for code in codes):
                    t2 = e["text"] or e["labels"][k] or "detection"
                    return (f"the top1 '{d['text']}' box {fmt(b)} lies inside the '{t2}' box {fmt(b2)} and the two are "
                            f"measured together", TOP1_BOX_DOUBT_NOTE.format(text=d["text"], b=fmt(b), t2=t2, b2=fmt(b2)))
    return None


OPPOSITE_STATES = (
    (r"damaged|destroyed|collapsed", r"undamaged|no[- ]damage|non[- ]?damaged|intact"),
    (r"flooded", r"non[- ]?flooded|unflooded|dry"),
    (r"occupied", r"empty|vacant|unoccupied"),
    (r"moving", r"parked|stationary"),
    (r"burnt|burned", r"unburnt|unburned"),
    (r"healthy", r"dead"),
)
OPPOSITE_STATE_WORDS = re.compile(r"\b(?:not\s+|non-?)?(?:" + "|".join(f"{a}|{b}" for a, b in OPPOSITE_STATES) + r")\b",
                                  re.I)
OPPOSITE_STATES_NOTE = ("The detections of '{a}' and '{b}' {how}: one object cannot be in both states, so the detector "
                        "did not separate the states. Read each box's state with <<tool:region_reader>>, never pair a "
                        "box with itself, and answer again.")


def _same_boxes_opposite_states_sides(text):
    t = str(text or "").lower()
    out = {}
    for k, (state, negation) in enumerate(OPPOSITE_STATES):
        negated = rf"\b(?:{negation})\b|\b(?:not\s+|non-?)(?:{state})\b"
        sides = set()
        if re.search(negated, t):
            sides.add(1)
        if re.search(rf"\b(?:{state})\b", re.sub(negated, " ", t)):
            sides.add(0)
        if len(sides) == 1:
            out[k] = sides.pop()
    return out


def _same_boxes_opposite_states_head(text):
    words = re.findall(r"[a-z]+", OPPOSITE_STATE_WORDS.sub(" ", str(text or "").lower()))
    return _look_missing_sing(words[-1]) if words else ""


def _same_boxes_opposite_states_pairs(run):
    dets = [d for d in _dedup_boxes_detections(run) if d["text"] and d["boxes"]]
    out = []
    for i, a in enumerate(dets):
        for b in dets[i + 1:]:
            head = _same_boxes_opposite_states_head(a["text"])
            if not head or head != _same_boxes_opposite_states_head(b["text"]):
                continue
            sa, sb = _same_boxes_opposite_states_sides(a["text"]), _same_boxes_opposite_states_sides(b["text"])
            if any(k in sb and sb[k] != side for k, side in sa.items()):
                out.append((a, b))
    return out


def _same_boxes_opposite_states_whole(a, b):
    return (all(any(_dedup_boxes_same(x, y) for y in b["boxes"]) for x in a["boxes"])
            and all(any(_dedup_boxes_same(x, y) for x in a["boxes"]) for y in b["boxes"]))


@needs("region_reader", gate=True)
def same_boxes_opposite_states(run, answer):
    for a, b in _same_boxes_opposite_states_pairs(run):
        if _same_boxes_opposite_states_whole(a, b):
            return (f"'{a['text']}' and '{b['text']}' returned the same boxes",
                    OPPOSITE_STATES_NOTE.format(a=a["text"], b=b["text"], how="return the same boxes"))
    return None


@needs("region_reader", gate=True)
def opposite_state_overlap(run, answer):
    for a, b in _same_boxes_opposite_states_pairs(run):
        if _same_boxes_opposite_states_whole(a, b):
            continue
        pair = next(((x, y) for x in a["boxes"] for y in b["boxes"] if _dedup_boxes_same(x, y)), None)
        if pair:
            how = f"return boxes that mark one object ({fmt(pair[0])} and {fmt(pair[1])})"
            return (f"box {fmt(pair[0])} of '{a['text']}' and box {fmt(pair[1])} of '{b['text']}' mark one object",
                    OPPOSITE_STATES_NOTE.format(a=a["text"], b=b["text"], how=how))
    return None


DIRECTION_WORD = (r"(?:north|south)(?:[- ]?(?:east|west))?|east|west|northern|southern|eastern|western|"
                  r"(?:top|bottom|upper|lower)(?:[- ](?:left|right|center|centre))?|left|right")
DIRECTION_QUALIFIER = re.compile(r"\bthe\s+((?:[\w-]+\s+){0,3}?[\w-]+)\s+(?:(?:located|lying|situated|positioned)\s+)?"
                                 r"(to|in|on|at)\s+the\s+(" + DIRECTION_WORD + r")(?:\s+(?:side|part|end|corner|half|"
                                 r"portion|edge))?(?:\s+of\s+(?:the\s+)?((?:[\w-]+\s+){0,2}[\w-]+))?", re.I)
DIRECTION_MOTION = re.compile(r"\b(heading|facing|moving|pointing|travell?ing|going|driving|sailing|flying|flowing|"
                              r"oriented|aligned|bound)\b", re.I)
DIRECTION_AXES = {"north": (0, -1), "northern": (0, -1), "top": (0, -1), "upper": (0, -1), "south": (0, 1),
                  "southern": (0, 1), "bottom": (0, 1), "lower": (0, 1), "east": (1, 0), "eastern": (1, 0),
                  "right": (1, 0), "west": (-1, 0), "western": (-1, 0), "left": (-1, 0)}
DIRECTION_IMAGE = re.compile(r"^(image|picture|scene|photo|frame)s?$", re.I)
DIRECTION_ANCHOR_STOP = re.compile(r"^(and|or|with|that|which|where|in|on|at|near|is|are|was|were|has|have|to|from)$", re.I)
DIRECTION_QUALIFIER_NOTE = (
    "The question picks '{phrase}', but the box used, {box}, does not lie there (it is {actual} of {reference}). A top1 "
    "box is the detector's best match for the words, not the one in the asked direction. Detect '{text}' with "
    "top1=false, take the box that lies {where} (north is the top of the image), and answer again.")


def _direction_qualifier_box_axes(word):
    w = word.lower()
    parts = [p for p in re.split(r"[- ]", w) if p in DIRECTION_AXES]
    if len(parts) == 1 and re.fullmatch(r"(north|south)(east|west)", w):
        parts = [w[:5], w[5:]]
    return [DIRECTION_AXES[p] for p in parts]


def _direction_qualifier_box_compass(v):
    angle = math.degrees(math.atan2(-v[1], v[0])) % 360
    names = ["east", "north-east", "north", "north-west", "west", "south-west", "south", "south-east"]
    return names[int((angle + 22.5) // 45) % 8]


@needs("detector", gate=True)
def direction_qualifier_box(run, answer):
    q = run["question"] or ""
    dets = _dedup_boxes_detections(run)
    for m in DIRECTION_QUALIFIER.finditer(q):
        noun_phrase, direction = m.group(1), m.group(3)
        if DIRECTION_MOTION.search(noun_phrase):
            continue
        words = {_look_missing_sing(w) for w in re.findall(r"[a-z]+", noun_phrase.lower()) if len(w) >= 4}
        if not words:
            continue
        shares = lambda text: any(w in str(text or "").lower() for w in words)
        top = [d for d in dets if d["top1"] and d["boxes"] and shares(d["text"])]
        if not top:
            continue
        used = top[-1]
        box = used["boxes"][0]
        anchor_words = []
        for w in re.findall(r"[\w-]+", m.group(4) or ""):
            if DIRECTION_ANCHOR_STOP.match(w):
                break
            anchor_words.append(w)
        anchor = " ".join(anchor_words)
        anchor_head = _look_missing_sing(anchor_words[-1]) if anchor_words else ""
        anchor_box = None
        if anchor_head and not DIRECTION_IMAGE.match(anchor_head):
            anchor_box = next((d["boxes"][0] for d in dets if d["boxes"] and anchor_head in d["text"].lower()
                               and not shares(d["text"])), None)
        centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        axes = _direction_qualifier_box_axes(direction)
        if not axes:
            continue
        if anchor_box is not None:
            ref = ((anchor_box[0] + anchor_box[2]) / 2, (anchor_box[1] + anchor_box[3]) / 2)
            v = (centre[0] - ref[0], centre[1] - ref[1])
            ux, uy = sum(a[0] for a in axes), sum(a[1] for a in axes)
            n = math.hypot(*v) * math.hypot(ux, uy)
            wrong = n == 0 or (v[0] * ux + v[1] * uy) / n < math.cos(math.radians(45))
            reference = f"the {anchor} {fmt(anchor_box)}"
        else:
            size = _direction_qualifier_box_size(run, used["image"])
            if not size:
                continue
            ref = (size[0] / 2, size[1] / 2)
            v = (centre[0] - ref[0], centre[1] - ref[1])
            wrong = any(v[0] * ux + v[1] * uy <= 0 for ux, uy in axes)
            reference = "the image centre"
        if not wrong:
            continue
        where = q[m.start(2):m.end()].strip()
        if anchor_box is None and not re.search(r"\bof\b", where):
            where += " of the image"
        actual = _direction_qualifier_box_compass(v) if any(v) else "at the centre"
        return (f"the top1 '{used['text']}' box {fmt(box)} lies {actual} of {reference}, not where '{m.group(0)}' says",
                DIRECTION_QUALIFIER_NOTE.format(phrase=m.group(0), box=fmt(box), actual=actual, reference=reference,
                                                text=used["text"], where=where))
    return None


CUTOFF_COORD = (r"(?:c_?x|c_?y|cx\d?|cy\d?|cent(?:er|re|roid)_?[xy]|[xy]_?cent(?:er|re|roid)|mid_?[xy]|[xy][12]|"
                r"[xy]_?min|[xy]_?max|top|bottom|left|right|b\[\d\]|box\[\d\]|c\[\d\]|bbox\[\d\])")
INVENTED_COORDINATE_CUTOFF = re.compile(rf"\b({CUTOFF_COORD})\s*(<=|>=|<|>)\s*(\d+(?:\.\d+)?)\b"
                                        rf"|\b(\d+(?:\.\d+)?)\s*(<=|>=|<|>)\s*({CUTOFF_COORD})\b", re.I)
INVENTED_COORDINATE_CUTOFF_NOTE = (
    "`{expr}` filters objects with a cutoff that no tool output or the question gives. Decide which objects belong to "
    "the place the question names with a tool: ask <<tool:region_reader>> on each object's box whether it lies in that "
    "place. For a half, third or quadrant of the image, use the image's own dividing lines. If no tool separates the "
    "objects, keep every detection and say so. Then answer again.")


def _invented_coordinate_cutoff_numbers(text):
    out = []
    for x in NUMBER_TEXT.findall(str(text or "")):
        parts = [p for p in x.split(",") if p]
        if len(parts) > 1 and all(len(p.split(".")[0]) == 3 for p in parts[1:]) and "." not in "".join(parts[:-1]):
            out.append(float("".join(parts)))
        out += [float(p) for p in parts if re.fullmatch(r"\d+(?:\.\d+)?", p)]
    return out


def _invented_coordinate_cutoff_fractions(question):
    q = str(question or "").lower()
    out = {0.5, 1.0}
    if re.search(r"\bthirds?\b", q):
        out |= {1 / 3, 2 / 3}
    if re.search(r"\bquarters?\b|\bfourths?\b", q):
        out |= {0.25, 0.75}
    for m in re.finditer(r"(?<![\d.])(\d+)\s*/\s*(\d+)(?![\d.])", q):
        n = int(m.group(2))
        if 1 < n <= 100:
            out |= {k / n for k in range(1, n)}
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b|per cent\b)", q):
        out.add(float(m.group(1)) / 100)
    return out


@needs("region_reader")
def invented_coordinate_cutoff(run, answer):
    q = run["question"] or ""
    asked = _invented_coordinate_cutoff_numbers(q)
    size = _direction_qualifier_box_size(run)
    image_values = [s * f for s in size for f in _invented_coordinate_cutoff_fractions(q)] if size else []
    tools = _dedup_boxes_code_tools()
    seen = []
    for c in run["calls"]:
        if c["name"] not in tools:
            seen += _invented_coordinate_cutoff_numbers(_dedup_boxes_shown(c["text"]))
            continue
        for m in INVENTED_COORDINATE_CUTOFF.finditer(_dedup_boxes_code(c)):
            v = float(m.group(3) or m.group(4))
            if v in (0.0, 1.0) or any(abs(v - x) <= 0.5 or abs(v - x / 2) <= 0.5 for x in asked):
                continue
            if any(abs(v - x) <= 0.5 for x in seen) or any(abs(v - x) <= 0.5 for x in image_values):
                continue
            return (f"a code step filters objects with `{m.group(0)}`; {v:g} is in no tool output, not in the question "
                    f"and not a division of the image", INVENTED_COORDINATE_CUTOFF_NOTE.format(expr=m.group(0)))
    return None


AREA_RELATION_ASKS = re.compile(r"\b(how many|count|number of|which|detect|identify|list|locate|is there|are there|"
                                r"is any|are any)\b", re.I)
AREA_RELATION_PHRASE = re.compile(r"\b([a-z-]+s)\b(?:\s+[a-z-]+){0,3}?\s+(on|within|inside|in)\s+(?:the|a|an)\s+"
                                  r"((?:[a-z-]+\s+){0,2}([a-z-]+))", re.I)
AREA_RELATION_CONTAINER = re.compile(r"^(image|picture|scene|photo|area|region|frame)s?$", re.I)
AREA_RELATION_NOT_PLURAL = {"is", "was", "has", "does", "this", "its", "as", "us", "his", "thus", "plus", "yes", "less"}
AREA_RELATION_NOTE = (
    "The question selects the {objects} that are {relation} the {feature}, and the run decided this from the overlap of "
    "axis-aligned boxes; a feature's box also covers ground beside the feature, so overlap does not show on, in or "
    "under. Check the relation for each object with <<tool:region_reader>> on that object's box (attribute: 'is this "
    "{object} {relation} the {feature}?') and answer again from the readings.")


@needs("region_reader", gate=True)
def area_relation_per_object(run, answer):
    q = run["question"] or ""
    if not AREA_RELATION_ASKS.search(q) or STATED.search(q):
        return None
    hit = None
    for m in AREA_RELATION_PHRASE.finditer(q):
        if m.group(1).lower() in AREA_RELATION_NOT_PLURAL or AREA_RELATION_CONTAINER.match(m.group(4)):
            continue
        hit = m
        break
    if not hit:
        return None
    objects, relation, feature = hit.group(1), hit.group(2).lower(), hit.group(3).strip()
    noun = _look_missing_sing(hit.group(4))
    names_feature = lambda text: re.search(r"\b" + re.escape(noun), str(text or ""), re.I)
    feature_boxes, others = [], False
    for d in _dedup_boxes_detections(run):
        if names_feature(d["text"]):
            feature_boxes += d["boxes"]
        elif d["boxes"]:
            others = True
    if not feature_boxes or not others:
        return None
    tools = _dedup_boxes_code_tools()
    if not any(c["name"] in tools and any(_dedup_boxes_literal(b, _dedup_boxes_code(c)) for b in feature_boxes)
               for c in run["calls"]):
        return None
    readers = set(tool_roles.tools("region_reader"))
    for c in run["calls"]:
        attr = str(_call_params(c).get("attribute") or "")
        if c["name"] in readers and (names_feature(attr) or (re.search(r"\b(on|within|inside|in)\b", attr, re.I)
                                                              and "?" in attr)):
            return None
    obj = _look_missing_sing(objects)
    return (f"'{hit.group(0)}' was decided from box overlap with the '{feature}' box, not per object",
            AREA_RELATION_NOTE.format(objects=objects, relation=relation, feature=feature, object=obj))


BOX_READING_RULES = {name: _rule_guard(name, fn) for name, fn in dict(
    dedup_boxes=dedup_boxes, top1_box_doubt=top1_box_doubt, same_boxes_opposite_states=same_boxes_opposite_states,
    opposite_state_overlap=opposite_state_overlap, direction_qualifier_box=direction_qualifier_box,
    invented_coordinate_cutoff=invented_coordinate_cutoff, area_relation_per_object=area_relation_per_object).items()}
ANSWER_CHECKS.update(BOX_READING_RULES)


VERIFY_SEGMENT_OBJECTS_READS = 10
VERIFY_SEGMENT_COUNTS = re.compile(r"^\s*\[\s*(\d+(?:\s*,\s*\d+)+)\s*\]")
VERIFY_SEGMENT_OBJECTS_NOTE = (
    "The segmenter counts every box the detector returns for '{text}'; <<tool:region_reader>> names {listed}, not a "
    "{text}. Leave those counts out, say which boxes you left out, and answer again.")


def _verify_segment_objects_calls(record):
    calls = run_view(record)["calls"]
    raws = []
    for cfgs, resp in zip(record.get("tool_cfg") or [], record.get("tool_response") or []):
        cfgs = cfgs if isinstance(cfgs, list) else [cfgs]
        resps = resp if isinstance(resp, list) else [resp]
        raws += [resps[i] if i < len(resps) else None for i, c in enumerate(cfgs) if c]
    return list(zip(calls, raws)) if len(raws) == len(calls) else [(c, None) for c in calls]


def _verify_segment_objects_used(record, raw):
    found = raw.get("used_boxes") if isinstance(raw, dict) else None
    try:
        return [tuple(float(v) for v in b) for b in found or [] if len(b) == 4]
    except (TypeError, ValueError):
        return []


def verify_segment_objects_request(record, answer):
    if not (record.get("meta_data") or {}).get("images"):
        return None
    reader = tool_roles.tool("region_reader")
    segmenters = set(tool_roles.tools("object_segmenter"))
    if not reader or not segmenters:
        return None
    pairs = _verify_segment_objects_calls(record)
    calls = [c for c, _ in pairs]
    tools = _dedup_boxes_code_tools()
    readers = set(tool_roles.tools("region_reader"))
    read = [b for c in calls if c["name"] in readers for b in _reading_boxes(str(_call_params(c).get("bbox") or ""))[:1]]
    for j in range(len(pairs) - 1, -1, -1):
        c, raw = pairs[j]
        p = _call_params(c)
        if c["name"] not in segmenters or c["error"] or str(p.get("flag", True)).strip().lower() == "false":
            continue
        m = VERIFY_SEGMENT_COUNTS.match(_dedup_boxes_shown(c["text"]))
        if not m:
            continue
        counts = [int(x) for x in re.findall(r"\d+", m.group(1))]
        later = " ".join(_dedup_boxes_code(x) for x in calls[j + 1:] if x["name"] in tools) + " " + str(answer or "")
        used = set(_invented_coordinate_cutoff_numbers(later))
        if not any(float(n) in used for n in counts) and float(sum(counts)) not in used:
            continue
        found = _verify_segment_objects_used(record, raw)
        if len(found) != len(counts):
            text = str(p.get("text") or "").strip().lower()
            lists = [d for d in _dedup_boxes_detections(dict(calls=calls[:j])) if not d["top1"]
                     and d["text"].lower() == text and len(d["boxes"]) == len(counts)]
            found = lists[-1]["boxes"] if lists else []
        if not found or any(_dedup_boxes_same(b, r) for b in found for r in read):
            continue
        order = sorted(range(len(found)), key=lambda k: float(counts[k]) not in used)
        text = str(p.get("text") or "").strip()
        return dict(image=str(p.get("image") or "img_1"), text=text, reader=reader,
                    boxes=[found[k] for k in order][:VERIFY_SEGMENT_OBJECTS_READS],
                    counts=[counts[k] for k in order][:VERIFY_SEGMENT_OBJECTS_READS],
                    attribute=look_missing_attribute(text), question=run_view(record)["question"])
    return None


def verify_segment_objects_finding(request, readings):
    other = []
    for box, reply in readings:
        if look_missing_reading(reply) == "no":
            m = re.search(r"answer\s*:\s*\**\s*([^\n]*)", str(reply), re.I)
            reading = re.sub(r"^\s*(?:yes|no|not)\b[\s,;:.-]*", "", m.group(1) if m else "", flags=re.I)
            other.append((box, reading.strip()[:80]))
    if not other:
        return None
    listed = "; ".join(f"{fmt(b)} as '{r}'" for b, r in other)
    return dict(check="verify_segment_objects",
                evidence=f"the region reader names {len(other)} of {len(readings)} segmented boxes as another object",
                note=tool_roles.fill(VERIFY_SEGMENT_OBJECTS_NOTE.format(text=request["text"], listed=listed)))


READER_NAMES_OBJECT_FILLER = {"the", "and", "with", "for", "near", "from", "into", "that", "this", "any", "all", "its",
                              "one", "object", "objects"}


def reader_names_object(name, params, question="", earlier=None):
    if name not in tool_roles.tools("region_reader") or not isinstance(params, dict):
        return None
    attr = str(params.get("attribute") or "")
    target = _reading_boxes(str(params.get("bbox") or ""))
    if not attr or not ORIENT_ATTR.search(attr) or not target:
        return None
    calls = run_view(earlier)["calls"] if isinstance(earlier, dict) else list(earlier or [])
    text = None
    for d in reversed(_dedup_boxes_detections(dict(calls=calls))):
        k = next((k for k, b in enumerate(d["boxes"]) if _dedup_boxes_same(b, target[0])), None)
        if k is not None:
            text = d["text"] or d["labels"][k]
            break
    words = re.findall(r"[a-z]+", str(text or "").lower())
    content = {_look_missing_sing(w) for w in words if len(w) >= 3} - READER_NAMES_OBJECT_FILLER
    if not content or content & {_look_missing_sing(w) for w in re.findall(r"[a-z]+", attr.lower())}:
        return None
    phrase = " ".join(words[:-1] + [_look_missing_sing(words[-1])])
    cut = attr.find(" (")
    new = (attr[:cut] + f" of the {phrase}" + attr[cut:]) if cut > 0 else attr.rstrip(" ?.") + f" of the {phrase}"
    return dict(params, attribute=new)


def _decide_from_readings_lead(text, n=1):
    return " ".join(re.split(r"(?<=[.!?])\s+", str(text or "").strip())[:n])


DECIDE_FROM_READINGS_YES_NO = re.compile(r"^\W*(?:is|are|was|were|does|do|did|has|have|will|(?:can|could|would) you "
                                         r"(?:check|tell(?: me)?|confirm|verify|see|say|determine) (?:if|whether))\b", re.I)
DECIDE_FROM_READINGS_HEDGE = re.compile(r"\b(cannot be (determined|confirmed|established|verified)|can ?not (determine|"
                                        r"confirm|verify)|(not|n't) (be )?possible to (determine|confirm|verify|say)|"
                                        r"unable to (determine|confirm)|could not be determined|it is unclear|"
                                        r"undetermined)\b", re.I)
DECIDE_FROM_READINGS_ANSWER = re.compile(r"\s*\**\s*answer\s*:\s*\**\s*([^|\n]*)", re.I)
DECIDE_FROM_READINGS_NOTE = (
    "Answer the yes/no question with yes or no, decided from the readings that are determinate; a 'cannot determine' "
    "reading is missing evidence, not evidence against. For 'are all / both ... the same ...': answer yes when every "
    "determinate reading agrees (name the shared value), no when two determinate readings differ. For 'is there any "
    "... that ...': answer no unless a determinate reading shows it. Then name the objects whose reading stayed "
    "undetermined.")


@needs("region_reader", gate=True)
def decide_from_readings(run, answer):
    if not DECIDE_FROM_READINGS_YES_NO.search(str(run["question"] or "").strip().split("\n")[0]):
        return None
    hedge = DECIDE_FROM_READINGS_HEDGE.search(_decide_from_readings_lead(answer))
    if not hedge:
        return None
    readers = set(tool_roles.tools("region_reader"))
    values = [DECIDE_FROM_READINGS_ANSWER.match(_strip_note(c["text"])) for c in run["calls"]
              if c["name"] in readers and not c["error"]]
    values = [m.group(1).strip() for m in values if m and m.group(1).strip()]
    declined = [v for v in values if re.match(r"cannot determine\b", v, re.I)]
    determinate = len(values) - len(declined)
    if not declined or determinate < max(1, len(declined)):
        return None
    return (f"the yes/no answer hedges ('{hedge.group(0)}') while {determinate} region readings are determinate and "
            f"{len(declined)} say 'cannot determine'", DECIDE_FROM_READINGS_NOTE)


PRESUPPOSED_SHORTFALL_NUMBER = {"two": 2, "three": 3, "four": 4, "five": 5, "2": 2, "3": 3, "4": 4, "5": 5}
PRESUPPOSED_SHORTFALL_PLURAL = re.compile(
    r"\b(?:the|both|all(?: the)?|these|those)\s+(two|three|four|five|2|3|4|5)\b|\bboth\b|"
    r"\ball (?:the )?(?:\w+ )?\w+s\b|\beach other\b", re.I)
PRESUPPOSED_SHORTFALL_FOUND = re.compile(
    r"\b(only (?:one|1|a single)\b[^.?!]*?\b(?:detected|found|identified|confirmed|returned|located)|"
    r"(?:one|1|a single) \w+(?: \w+)? (?:was|were) (?:detected|found|identified|returned)|"
    r"no \w+(?: \w+)? (?:were|was) (?:identified|detected|found)|trivially|single \w+ (?:was )?detected|"
    r"fewer\b[^.?!]*?\b(?:detected|found|identified|returned|located))", re.I)
PRESUPPOSED_SHORTFALL_NOTE = (
    "The question speaks of several of these objects ('{quote}'), and the answer rests on finding fewer. Detect them "
    "again before answering: with <<tool:class_detector>> when its classes cover the object, or with <<tool:detector>> "
    "using another wording of the object (a more specific type, or its visible shape). Answer from all the detections; "
    "if fewer are still found, say how many were found and answer from them.")


def _presupposed_shortfall_tools():
    from . import tool_schemas
    names = tool_roles.catalogue()
    prompted = set()
    for schema in tool_schemas.TOOL_SCHEMAS:
        function = schema.get("function") or {}
        props = (function.get("parameters") or {}).get("properties") or {}
        if (function.get("name") in names and "text" in props
                and re.match(r"\s*(detect|segment|count)\b", str(function.get("description") or ""), re.I)):
            prompted.add(function["name"])
    return prompted, prompted & (set(tool_roles.tools("detector")) | set(tool_roles.tools("class_detector")))


def _presupposed_shortfall_detections(run, box_tools):
    out = []
    for c in run["calls"]:
        if c["name"] in box_tools:
            shown = re.split(r"\s+Note:", _strip_note(c["text"]))[0]
            wording = " ".join(str(_call_params(c).get("text") or "").lower().split())
            out.append((c["name"], wording, len(_reading_boxes(shown))))
    return out


def _presupposed_shortfall_redetected(found):
    classes = set(tool_roles.tools("class_detector"))
    if any(t in classes for t, _, _ in found):
        return True
    heads = {}
    for _, wording, _ in found:
        if wording:
            heads.setdefault(re.sub(r"(?:es|s)$", "", wording.split()[-1]), set()).add(wording)
    return any(len(w) >= 2 for w in heads.values())


@needs("detector", optional=("class_detector",), gate=True)
def presupposed_shortfall(run, answer):
    m = PRESUPPOSED_SHORTFALL_PLURAL.search(str(run["question"] or ""))
    if not m:
        return None
    wanted = PRESUPPOSED_SHORTFALL_NUMBER.get((m.group(1) or "").lower(), 2)
    _, box_tools = _presupposed_shortfall_tools()
    found = _presupposed_shortfall_detections(run, box_tools)
    if not found or max(k for _, _, k in found) >= wanted or _presupposed_shortfall_redetected(found):
        return None
    short = PRESUPPOSED_SHORTFALL_FOUND.search(_decide_from_readings_lead(answer, 2))
    if not short:
        return None
    return (f"the question speaks of several objects ('{m.group(0)}'), the answer says '{short.group(0)}', and the "
            f"detections returned at most {max(k for _, _, k in found)} box(es)",
            PRESUPPOSED_SHORTFALL_NOTE.format(quote=m.group(0)))


MEASURE_PRESUPPOSED_EMPTY_MEASURE = re.compile(r"\b(area|ratio|distance|how far|size|length|average|compare|similar|"
                                               r"same|percentage|between|largest|smallest)\b", re.I)
MEASURE_PRESUPPOSED_EMPTY_EXISTS = re.compile(r"\b(is|are) there\b|\bany\b|\bwhether\b|\bif (any|there)\b", re.I)
MEASURE_PRESUPPOSED_EMPTY_NOTE = (
    "The question asks for a measure of these objects ('{quote}'), and the answer says it cannot be given because "
    "{found}. Detect them once more before answering: with <<tool:class_detector>> when its classes cover the object, "
    "or with <<tool:detector>> using another wording (a more common name, the visible type or shape). Answer from all "
    "detections; if still too few are found, say what was searched and what was found.")


@needs("detector", optional=("class_detector",), gate=True)
def measure_presupposed_empty(run, answer):
    q = str(run["question"] or "")
    measure = MEASURE_PRESUPPOSED_EMPTY_MEASURE.search(q)
    if not measure or MEASURE_PRESUPPOSED_EMPTY_EXISTS.search(q):
        return None
    if presupposed_shortfall(run, answer):
        return None
    prompted, box_tools = _presupposed_shortfall_tools()
    if not any(c["name"] in prompted for c in run["calls"]):
        return None
    if _presupposed_shortfall_redetected(_presupposed_shortfall_detections(run, box_tools)):
        return None
    short = PRESUPPOSED_SHORTFALL_FOUND.search(str(answer or ""))
    if not short:
        return None
    quote = _decide_from_readings_lead(q.strip().split("\n")[0])[:160]
    return (f"a measure of named objects ('{measure.group(0)}'); the answer says '{short.group(0)}' after one "
            "detection", MEASURE_PRESUPPOSED_EMPTY_NOTE.format(quote=quote, found=f"'{short.group(0)}'"))


OCR_BOX_REREAD_ROW = re.compile(r"^\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*"
                                r"(\d+(?:\.\d+)?)\s*\)\s*(\S.*?)\s*$")
OCR_BOX_REREAD_QUOTED = re.compile(r"[\"\u201c]([A-Za-z][\w&'.-]{2,})[\"\u201d]")
OCR_BOX_REREAD_NOTE = (
    "<<tool:text_reader|The>> read '{tok}' in box {box}, but the close-up reading of the same box by "
    "<<tool:region_reader>> quotes '{word}'. Text painted or printed on the ground and seen from above can be misread. "
    "Read the exact text of the box with <<tool:region_reader|a>> (attribute: 'the exact text written in this box, "
    "letter by letter'), answer with the reading it confirms, and name both readings.")


@needs("text_reader", "region_reader", gate=True)
def ocr_box_reread(run, answer):
    ocr_tools, readers = set(tool_roles.tools("text_reader")), set(tool_roles.tools("region_reader"))
    rows = []
    for c in run["calls"]:
        if c["name"] in ocr_tools and not c["error"]:
            for line in _strip_note(c["text"]).splitlines():
                m = OCR_BOX_REREAD_ROW.match(line)
                if m:
                    rows.append((tuple(float(m.group(i)) for i in range(1, 5)), m.group(5)))
    low = str(answer or "").lower()
    rows = [(b, tok) for b, tok in rows if tok.lower() in low]
    if not rows:
        return None
    for c in run["calls"]:
        if c["name"] not in readers or c["error"]:
            continue
        box = _reading_boxes(str(_call_params(c).get("bbox") or ""))
        if not box:
            continue
        b = box[0]
        quoted = OCR_BOX_REREAD_QUOTED.findall(_strip_note(c["text"]))
        for ob, tok in rows:
            area = max(ob[2] - ob[0], 0) * max(ob[3] - ob[1], 0)
            inter = max(0, min(ob[2], b[2]) - max(ob[0], b[0])) * max(0, min(ob[3], b[3]) - max(ob[1], b[1]))
            if area <= 0 or inter < 0.5 * area:
                continue
            for word in quoted:
                w, t = word.lower(), tok.lower()
                if w in t or t in w or w in low:
                    continue
                return (f"<<tool:text_reader>> read '{tok}' in box {fmt(ob)}; <<tool:region_reader>> on {fmt(b)} "
                        f"quotes '{word}'", OCR_BOX_REREAD_NOTE.format(tok=tok, box=fmt(ob), word=word))
    return None


SEARCH_VALUE_ENTITY_NUMBER = re.compile(r"(?<![\w.,])(\d[\d,]*\.\d+|\d[\d,]*\d)(?!\d)")
SEARCH_VALUE_ENTITY_RESULT = re.compile(r"(?:^|\n)\s*\d+ - ")
SEARCH_VALUE_ENTITY_NOTE = (
    "The value {value} comes from a web-search result that does not name {place} (snippet: '{head}'). A number from a "
    "web search can be used only when the snippet states it as the asked quantity of {place} itself. Search again with "
    "the place name and the quantity together, take the value from a snippet that names {place}, and answer again; if "
    "no snippet states it for {place}, say so and name where the value you use comes from.")


def _search_value_entity_norm(text):
    import unicodedata
    return unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode().lower()


@needs("web_search", gate=True)
def search_value_entity(run, answer):
    boundary = set(tool_roles.tools("area_boundary"))
    search = set(tool_roles.tools("web_search"))
    compute = set(tool_roles.tools("calculator")) | set(tool_roles.tools("solver"))
    places = {}
    for c in run["calls"]:
        area = _call_params(c).get("area") if c["name"] in boundary else None
        if isinstance(area, str) and area.split(",")[0].strip():
            place = area.split(",")[0].strip()
            places.setdefault(_search_value_entity_norm(place), place)
    if not places:
        return None
    for k, c in enumerate(run["calls"]):
        if c["name"] not in search or c["error"]:
            continue
        query = _search_value_entity_norm(_call_params(c).get("query"))
        named = [p for p in places if p in query]
        if not named:
            continue
        later = " ".join(str(v) for x in run["calls"][k + 1:] if x["name"] in compute
                         for v in _call_params(x).values() if isinstance(v, str))
        shown = _strip_note(c.get("full") or c["text"])
        results = [s for s in SEARCH_VALUE_ENTITY_RESULT.split(shown) if s.strip()]
        for s in results:
            for m in SEARCH_VALUE_ENTITY_NUMBER.finditer(s):
                value = m.group(1).replace(",", "")
                if not re.search(r"(?<![\d.])" + re.escape(value) + r"(?!\d)", later):
                    continue
                holders = [_search_value_entity_norm(x) for x in results if m.group(1) in x]
                if any(p in h for p in named for h in holders):
                    continue
                place = places[named[0]]
                head = " ".join(s.split())[:120]
                return (f"the search value {value} is used in a calculation, but no search result holding it names "
                        f"{place}", SEARCH_VALUE_ENTITY_NOTE.format(value=value, place=place, head=head))
    return None


EVIDENCE_ANSWER_RULES = {name: _rule_guard(name, fn) for name, fn in dict(
    decide_from_readings=decide_from_readings, presupposed_shortfall=presupposed_shortfall,
    measure_presupposed_empty=measure_presupposed_empty, ocr_box_reread=ocr_box_reread,
    search_value_entity=search_value_entity).items()}
ANSWER_CHECKS.update(EVIDENCE_ANSWER_RULES)


RADIUS_BUFFER_PHRASE = re.compile(r"\bwithin\s+(?:a\s+|the\s+)?(\d+(?:\.\d+)?)[\s-]*(m|km|meters?|metres?|"
                                  r"kilomet(?:er|re)s?)[\s-]*(?:radius|buffer\w*)\b", re.I)
RADIUS_BUFFER_VALUE = re.compile(r"\bbuffer_m\b\s*(?:(?:set|equal)\s+to|[=:]|of|to)?\s*['\"]?(\d+(?:\.\d+)?)"
                                 r"|\b(\d+(?:\.\d+)?)\s*-?\s*(km|kilomet(?:er|re)s?|m|meters?|metres?)\b(?:\s*\([^)]*\))?"
                                 r"\s+buffer"
                                 r"|\bbuffer(?:ed)?\s+(?:of|by)\s+(\d+(?:\.\d+)?)\s*(km|kilomet(?:er|re)s?|m|meters?|metres?)\b",
                                 re.I)
RADIUS_BUFFER_NEGATED = re.compile(r"\b(?:no|without(?:\s+(?:a|an|any))?|not\s+(?:apply|use|add|include|give|pass)"
                                   r"(?:\s+(?:a|an|any))?|never)\s+(?:\w+\s+){0,2}?buffer", re.I)
RADIUS_BUFFER_LIMIT = re.compile(r"\b(?:nearest|closest)\b", re.I)
RADIUS_BUFFER_PARTICLES = {"of", "the", "and", "de", "del", "la", "le", "du", "des", "di", "da"}


def _radius_buffer_metres(value, unit):
    return float(value) * (1000.0 if str(unit or "m").lower().startswith("k") else 1.0)


def _radius_buffer_steps(plan):
    names = set(tool_roles.tools("area_boundary"))
    return [s for s in plan or [] if isinstance(s, dict) and tools_of(s) & names]


def _radius_buffer_values(step):
    text = str(step.get("instruction") or "")
    if RADIUS_BUFFER_NEGATED.search(text):
        return []
    out = []
    for m in RADIUS_BUFFER_VALUE.finditer(text):
        if m.group(1):
            out.append(float(m.group(1)))
        elif m.group(2):
            out.append(_radius_buffer_metres(m.group(2), m.group(3)))
        else:
            out.append(_radius_buffer_metres(m.group(4), m.group(5)))
    return out


def _radius_buffer_is_name(text):
    words = [w for w in re.split(r"[\s,]+", text.strip()) if w]
    if words and words[0].lower() == "the":
        words = words[1:]
    return bool(words) and (words[0][:1].isupper() or words[0][:1].isdigit()) and all(
        w[:1].isupper() or w[:1].isdigit() or w.lower() in RADIUS_BUFFER_PARTICLES for w in words)


def _radius_buffer_place_after(text):
    m = re.match(r"\s*(.*?)(?=\s*(?:[.?!;(]|,\s*[a-z]|$))", text)
    return m.group(1).strip(" ,") if m else ""


def _radius_buffer_attached(question):
    q = question or ""
    for m in RADIUS_BUFFER_PHRASE.finditer(q):
        n = _radius_buffer_metres(m.group(1), m.group(2))
        before = q[max([0] + [x.end() for x in re.finditer(r"[?!;]|\.(?!\d)", q[:m.start()])]):m.start()]
        limit = list(RADIUS_BUFFER_LIMIT.finditer(before))
        if limit and len(before[limit[-1].end():].split()) <= 3:
            continue
        after = q[m.end():]
        zone = re.match(r"\s+(?:area|zone)s?\b", after)
        if zone:
            after = after[zone.end():]
        prep = re.match(r"\s+(?:of|around|from|surrounding)\b", after)
        if prep:
            return n, _radius_buffer_place_after(after[prep.end():]) or "the place", m.group(0)
        clauses = list(re.finditer(r"\bin\s+", before))
        place = before[clauses[-1].end():].strip(" ,") if clauses else ""
        if place and _radius_buffer_is_name(place):
            return n, place, m.group(0)
        if zone:
            return n, "the place", m.group(0)
    return None


def _radius_buffer_uncovered(question, steps):
    found = _radius_buffer_attached(question)
    if not found or not steps:
        return None
    n, place, phrase = found
    exact = len(RADIUS_BUFFER_PHRASE.findall(question or "")) == 1
    values = [v for s in steps for v in _radius_buffer_values(s)]
    if any(abs(v - n) < 1e-6 for v in values) or (not exact and any(v >= n for v in values)):
        return None
    return n, place, phrase, exact


@needs("area_boundary", gate=True)
def radius_buffer(question, plan):
    found = _radius_buffer_uncovered(question, _radius_buffer_steps(plan))
    if not found:
        return None
    n, place, phrase, exact = found
    if exact:
        return (f"the question gives '{phrase}' around {place}; no area-boundary step is buffered by exactly {n:g} m",
                f"The question gives a {n:g} m radius around {place}: the objects are searched inside the area "
                f"boundary, so the boundary is that radius: create it with buffer_m={n:g} (not more: a larger buffer "
                f"brings in objects outside the radius).")
    return (f"the question gives '{phrase}' around {place}; no area-boundary step covers {n:g} m",
            f"The question gives a {n:g} m radius around {place}, but no area-boundary step covers it: create the "
            f"boundary used to find the objects that must lie within {n:g} m with buffer_m={n:g} (or larger), so "
            f"that the search covers the radius.")


RULE_PLAN_CHECKS.update(radius_buffer=radius_buffer)


THRESHOLD_DIRECTION_EXCLUDE = re.compile(r"\b(?:filter(?:s|ed|ing)?\s+out|exclud\w*|ignor\w*|remov\w*|discard\w*|"
                                         r"drop\w*)\s+\S", re.I)
THRESHOLD_DIRECTION_RANGE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)"
                                       r"|\bbetween\s+(\d+(?:\.\d+)?)[^\d.;]*?\band\s+(\d+(?:\.\d+)?)", re.I)


def _threshold_direction_question(question, plan):
    buffers = {v for s in _radius_buffer_steps(plan) for v in _radius_buffer_values(s)}
    text = question or ""
    for m in reversed(list(RADIUS_BUFFER_PHRASE.finditer(text))):
        if _radius_buffer_metres(m.group(1), m.group(2)) in buffers:
            text = text[:m.start()] + " " + text[m.end():]
    ends = {float(x) for m in THRESHOLD_DIRECTION_RANGE.finditer(text) for x in m.groups() if x}
    out = {}
    for word, d in ((UP, "up"), (DOWN, "down")):
        for m in re.finditer(word + NUM, text, re.I):
            n = float(m.group(2))
            if n in ends:
                continue
            start = max([0] + [x.end() for x in re.finditer(r"[,;()]|\.(?!\d)", text[:m.start()])])
            excluded = THRESHOLD_DIRECTION_EXCLUDE.search(text, start, m.start())
            if excluded:
                out.setdefault(n, set()).add(("down" if d == "up" else "up", text[excluded.start():m.end()]))
            else:
                out.setdefault(n, set()).add((d, m.group(0)))
    return out


def replan_keeps_reading(question, before, after):
    m = RADIUS_BUFFER_PHRASE.search(question or "")
    old, new = _radius_buffer_steps(before), _radius_buffer_steps(after)
    if not m or not old or not new:
        return None
    n = _radius_buffer_metres(m.group(1), m.group(2))

    def carries(step):
        return any(abs(v - n) < 1e-6 for v in _radius_buffer_values(step))

    def quote(steps):
        return "; ".join(f"{s.get('step_id')}: {str(s.get('instruction') or '')[:160]}" for s in steps)

    head = (f"The question's '{m.group(0)}' can be read as the area the objects are taken from or as a limit on the "
            f"distances; the plan before this re-plan read it as ")
    tail = " and fix only the error the review found."
    if all(carries(s) for s in old) and not all(carries(s) for s in new):
        lost = [s for s in new if not carries(s)]
        return dict(half="drop", evidence=f"the re-plan drops the {n:g} m buffer from {lost[0].get('step_id')}",
                    note=head + f"the area: every area-boundary step carried buffer_m={n:g} ({quote(old)}). This "
                         f"re-plan creates an area boundary without it ({quote(lost)}). Keep the earlier plan's area "
                         f"boundaries, with buffer_m={n:g}," + tail)
    if not any(carries(s) for s in old) and any(carries(s) for s in new):
        if _radius_buffer_uncovered(question, old):
            return None
        added = [s for s in new if carries(s)]
        return dict(half="add", evidence=f"the re-plan adds the {n:g} m buffer in {added[0].get('step_id')}",
                    note=head + f"a limit on the distances: no area-boundary step carried the {n:g} m buffer "
                         f"({quote(old)}). This re-plan adds it ({quote(added)}). Keep the earlier plan's area "
                         f"boundaries, without that buffer," + tail)
    return None


ABSENCE_REPLAN_NOTHING = re.compile(r"\breturned empty\b|\bno (?:matching|matches|results?|features?|objects?|"
                                    r"detections?)\b|\bnot found\b|\bnothing (?:was )?found\b", re.I)
ABSENCE_REPLAN_ABSENT = re.compile(r"\b(?:empty list|no \w+(?: \w+)? (?:were|was|are|is) (?:found|present|available)|"
                                   r"do(?:es)? not exist|there (?:are|is) no)\b", re.I)
ABSENCE_REPLAN_END = re.compile(r"\b(?:skip|terminate|go directly to)\b", re.I)
ABSENCE_REPLAN_SKIP = r"(?i:\bskip\w*(?:\s+|[(),]|\b(?:the|steps?|calls?|P\d+|and|or)\b)*)"


def absence_replan_accept(entry):
    decision = entry.get("decision") if isinstance(entry.get("decision"), dict) else {}
    note = str(decision.get("note") or "")
    if entry.get("kind") != "E1" or not ABSENCE_REPLAN_NOTHING.search(str(entry.get("event") or "")):
        return None
    if not (ABSENCE_REPLAN_ABSENT.search(note) and ABSENCE_REPLAN_END.search(note)):
        return None
    final = set(tool_roles.tools("answer"))

    def named(tool, prefix=""):
        return re.search(prefix + r"(?<![\w.])" + re.escape(tool) + r"(?![\w])", note)

    tools = {t for t in tool_roles.catalogue() if t not in final and named(t)}
    if any(not named(t, ABSENCE_REPLAN_SKIP) for t in tools):
        return None
    return ("absence_replan_accept: the re-plan only concludes that nothing was found and skips to the answer; it is "
            "applied as accept")


def _resolution_guard_range(r):
    return f"{r[0]:g}" if r[0] == r[1] else f"{r[0]:g}-{r[1]:g}"


def resolution_findings(meta, plan, calls=(), reference=None):
    found = [f"{i['tool']} documents {_resolution_guard_range(i['tool_range'])} m; the input is {i['size']:g} m/px; "
             f"{i['best']} documents {_resolution_guard_range(i['best_range'])} m, takes the same inputs and returns the "
             f"same classes: prefer the tool whose documented resolution is closest to the input's."
             for i in _resolution_guard_items(meta, plan, calls, reference)]
    return list(dict.fromkeys(found))


def resolution_plan_findings(meta, question, plan):
    try:
        text = question_body(str((meta or {}).get("text") or question or ""))
        out, seen = [], set()
        for i in _resolution_guard_items(meta, plan):
            if (i["tool"], i["best"]) in seen or re.search(r"(?<![\w.])" + re.escape(i["tool"]) + r"(?![\w])", text):
                continue
            seen.add((i["tool"], i["best"]))
            out.append(dict(
                check="resolution_guard",
                evidence=(f"{i['tool']} documents {_resolution_guard_range(i['tool_range'])} m for a {i['size']:g} m/px "
                          f"input; {i['best']} documents {_resolution_guard_range(i['best_range'])} m"),
                note=(f"Plan check (documented resolution): {i['tool']} documents "
                      f"{_resolution_guard_range(i['tool_range'])} m; the input is {i['size']:g} m/px; {i['best']} "
                      f"documents {_resolution_guard_range(i['best_range'])} m, takes the same inputs and returns the same "
                      f"classes. Use {i['best']} for this step.")))
        return out
    except Exception as error:
        RULE_ERRORS.append(("resolution_guard", repr(error)[:300]))
        return []


_SNAP_RETRY_ROUTE_KEY = re.compile(r"route|path|distance|length", re.I)
_SNAP_RETRY_BOOL_LINE = re.compile(r'^\s*-\s*"[^"]*(?:route|path|reach|access|connect|passab|travel|exist|found)[^"]*"\s*:'
                                   r'[^\n]*\b(?:bool|boolean|true\s*(?:/|or)\s*false|yes\s*(?:/|or)\s*no)\b', re.I | re.M)
_SNAP_RETRY_EXISTS = re.compile(r"\bwhether\b|^\W*(?:can|could|is|are|does|do|will)\b[^.?]*\b(?:travel\w*|reach\w*|route|"
                                r"path|access\w*|pass\w*|connect\w*|get\s+(?:to|from))\b|\b(?:route|path)\s+(?:exists?|is "
                                r"possible)\b", re.I | re.M)
_SNAP_RETRY_DEFAULT = 10


def _snap_failed_retry_diagonal(run):
    import math
    sizes = set()
    for m in RESOLUTION_INPUT_LINE.finditer(str(run.get("context") or "") + "\n" + str(run.get("question") or "")):
        path = m.group(4)
        if not re.search(r"\.(png|jpe?g|tif|tiff)$", path, re.I) or not os.path.isfile(path):
            continue
        try:
            from PIL import Image
            with Image.open(path) as image:
                sizes.add(image.size)
        except Exception:
            continue
    if len(sizes) != 1:
        return None
    w, h = sizes.pop()
    return int(math.ceil(math.sqrt(w * w + h * h)))


@needs("shortest_path")
def snap_failed_retry(run, answer):
    data = _snap_failed_retry_answer(answer)
    if not isinstance(data, dict):
        return None
    question = str(run.get("question") or "")
    if _SNAP_RETRY_BOOL_LINE.search(question) or _SNAP_RETRY_EXISTS.search(question_body(question)):
        return None
    if not any(v is None and _SNAP_RETRY_ROUTE_KEY.search(str(k)) for k, v in data.items()):
        return None
    last = {}
    for c in run["calls"]:
        if c.get("name") not in tool_roles.tools("shortest_path") or not isinstance(c.get("params"), dict):
            continue
        last[(json.dumps(c["params"].get("start")), json.dumps(c["params"].get("end")))] = (c["params"], _out(c))
    for params, out in last.values():
        if out.get("snap_failed") is not True:
            continue
        ends = [n for n, k in (("start", "snapped_start"), ("end", "snapped_end"))
                if out.get(k) is None or out.get(k) == params.get(n)]
        which = " and the ".join(ends) or "an end point"
        tried = params.get("snap_buffer_px") or _SNAP_RETRY_DEFAULT
        diagonal = _snap_failed_retry_diagonal(run)
        retry = (f"snap_buffer_px={diagonal} (the image diagonal" if diagonal else
                 "snap_buffer_px set to the image diagonal in pixels (")
        return (f"route field null; the path search reported snap_failed with snap_buffer_px={tried}",
                f"The path search could not attach the {which} to the road network: no centerline pixel lies within "
                f"snap_buffer_px={tried} of it (snap_failed). Run <<tool:shortest_path>> once more for these end points "
                f"with {retry}, so that each point reaches the nearest centerline pixel), and state in the answer how "
                "far each end point was moved to reach the network (snapped_start / snapped_end against start / end).")
    return None


def _snap_failed_retry_answer(answer):
    return _answer_value(answer)


_PER_PHASE_EVOLVE = re.compile(r"\bevolv\w*|\bevolution\b|\bover time\b|\bthrough time\b|\btime[- ]series\b|\btimeline\b|"
                               r"\bprogress(?:ion|es|ed)?\b|\bchang\w*\s+(?:over|across|through)\b|"
                               r"\bacross\s+(?:the\s+|all\s+|these\s+)?(?:phases|dates|times|time\s*steps|timestamps|epochs|"
                               r"periods|acquisitions)\b", re.I)
_PER_PHASE_IMAGE = re.compile(r"optical|sar|multispectral|image", re.I)
_PER_PHASE_ITEM = re.compile(r"<item\.[\w.]+>")


def _per_phase_mask_tools():
    from . import tool_schemas
    docs = getattr(tool_schemas, "TOOL_DOCS", None) or {}
    out = set()
    for schema in tool_schemas.TOOL_SCHEMAS:
        function = schema["function"]
        text = docs.get(function["name"]) or function.get("description") or ""
        if re.search(r"Returns?:(?:(?!\b(?:Usage|Parameters|Notes?|Examples?):).)*?\bmask_path\b", text, re.S):
            out.add(function["name"])
    return out


def _per_phase_strings(x, depth=0):
    if depth > 4:
        return []
    if isinstance(x, dict):
        return [s for v in x.values() for s in _per_phase_strings(v, depth + 1)]
    if isinstance(x, list):
        return [s for v in x[:200] for s in _per_phase_strings(v, depth + 1)]
    return [x.strip()] if isinstance(x, str) else []


def per_phase_measure(run, answer):
    text = str(run.get("context") or "") + "\n" + str(run.get("question") or "")
    labelled = {}
    for m in RESOLUTION_INPUT_LINE.finditer(text):
        key, role, path = m.group(1), m.group(2), m.group(4)
        if _PER_PHASE_IMAGE.search(role) or re.search(r"\.(png|jpe?g|tif|tiff)$", path, re.I):
            labelled.setdefault(path, key.rsplit(".", 1)[-1])
    body = question_body(str(run.get("question") or ""))
    named = {p: l for p, l in labelled.items() if re.search(r"(?<![\w.])" + re.escape(l) + r"(?![\w])", body, re.I)}
    if len(set(named.values())) < 2 or not _PER_PHASE_EVOLVE.search(body):
        return None
    masks = _per_phase_mask_tools()
    used = {}
    loops = set(tool_roles.tools("loop"))
    for c in run["calls"]:
        params = c.get("params") if isinstance(c.get("params"), dict) else {}
        inner = [(c.get("name"), params, [])]
        if c.get("name") in loops:
            items = params.get("loop_over") if isinstance(params.get("loop_over"), list) else []
            inner = [(s.get("tool"), s.get("args") or {}, items) for s in params.get("calls") or [] if isinstance(s, dict)]
        for name, args, items in inner:
            if name not in masks:
                continue
            values = _per_phase_strings(args)
            if any(_PER_PHASE_ITEM.search(v) for v in values) or (c.get("name") in loops and params.get("bind")):
                values += _per_phase_strings(items)
            used.setdefault(name, set()).update(v for v in values if v in labelled)
    on_named = sorted(t for t, images in used.items() if images & set(named))
    elsewhere = sorted(t for t, images in used.items() if images and not images & set(named))
    if not on_named or not elsewhere:
        return None
    labels = ", ".join(sorted(set(named.values())))
    other = ", ".join(sorted({labelled[p] for t in elsewhere for p in used[t]}))
    return (f"{', '.join(elsewhere)} ran only on {other}, none of the images {labels} the question asks about",
            f"The question asks how the quantities evolve across {labels}. {', '.join(elsewhere)} ran only on the inputs "
            f"{other}, none of which is one of these images. Measure that quantity on each of the images {labels}, as "
            "for the other quantities, and derive totals, peaks or trends from the per-image values; then answer again.")


ANSWER_CHECKS.update({name: _rule_guard(name, fn) for name, fn in dict(snap_failed_retry=snap_failed_retry,
                                                                     per_phase_measure=per_phase_measure).items()})


_LOOP_BINDING_REF = re.compile(r"\s*<item\.([\w.]+)>\s*")


def _loop_binding_field(item, path):
    value = item
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _loop_binding_refs(x, depth=0):
    if depth > 4:
        return []
    if isinstance(x, dict):
        return [r for v in x.values() for r in _loop_binding_refs(v, depth + 1)]
    if isinstance(x, list):
        return [r for v in x for r in _loop_binding_refs(v, depth + 1)]
    m = _LOOP_BINDING_REF.fullmatch(x) if isinstance(x, str) else None
    return [m.group(1)] if m else []


def loop_binding(name, params, question=""):
    if name not in tool_roles.tools("loop") or not isinstance(params, dict):
        return None
    items = params.get("loop_over") if isinstance(params.get("loop_over"), list) else []
    item = next((i for i in items if isinstance(i, dict)), None)
    if isinstance(item, dict) and isinstance(item.get("item"), dict) and "last_obs" in item:
        item = item["item"]
    props = item.get("properties") if isinstance(item, dict) else None
    if not isinstance(props, dict):
        return None
    wrong = []
    for call in params.get("calls") or []:
        for ref in _loop_binding_refs((call or {}).get("args") if isinstance(call, dict) else None):
            if _loop_binding_field(item, ref) is None and ref.split(".")[-1] in props:
                wrong.append(f"'<item.{ref}>' is not a top-level field of the loop items; it is under properties: write "
                             f"'<item.properties.{ref.split('.')[-1]}>'")
    for arg, key in (params.get("bind") or {}).items() if isinstance(params.get("bind"), dict) else ():
        field = key.split(".")[-1] if isinstance(key, str) else None
        if field and key not in item and field in props:
            wrong.append(f"bind '{arg}' -> '{key}' copies only top-level item fields, and '{field}' is under properties: "
                         f"remove that bind entry and write '<item.properties.{field}>' as the call's {arg} argument")
    if not wrong:
        return None
    return fill_roles("Note: in this <<tool:loop>> call, " + "; ".join(dict.fromkeys(wrong)) + ".")


def call_before(name, params, question="", earlier=None):
    named = None
    if earlier is not None:
        try:
            named = reader_names_object(name, params, question, earlier)
        except Exception as error:
            RULE_ERRORS.append(("reader_names_object", repr(error)[:300]))
    try:
        oriented = _open_orientation_call(name, named or params, question)
    except Exception as error:
        RULE_ERRORS.append(("open_orientation", repr(error)[:300]))
        oriented = None
    fixed = (oriented[0], oriented[1], "open_orientation") if oriented else None
    if named:
        fixed = (fixed[0], fixed[1], "reader_names_object+" + fixed[2]) if fixed else (named, "", "reader_names_object")
    try:
        note = loop_binding(name, fixed[0] if fixed else params, question)
    except Exception as error:
        RULE_ERRORS.append(("loop_binding", repr(error)[:300]))
        note = None
    if not note:
        return fixed
    if fixed:
        return fixed[0], f"{fixed[1]} {note}".strip(), f"{fixed[2]}+loop_binding"
    return params, note, "loop_binding"


OBJECT_AREA_BOX_ASKS = re.compile(
    r"\b(?:its|their|total|combined|overall|average|mean|surface|ground)\s+areas?\b|"
    r"\bareas?\s+(?:of|covered|occupied)\b|"
    r"\b(?:calculat|comput|estimat|measur|determin|find|finds|found|giv|report)\w*\s+(?:the\s+|their\s+|its\s+)?"
    r"(?:\w+\s+)?areas?\b|\bsquare\s+met(?:er|re)s?\b|\bm2\b|m²|\bm\s*-?\s*sq\b|\bsq\.?\s*m\b|\bhectares?\b", re.I)
OBJECT_AREA_BOX_SEGMENT = re.compile(r"\bsegment\w*|\bmasks?\b", re.I)


def _object_area_box_asks(question):
    q = question or ""
    return bool(OBJECT_AREA_BOX_ASKS.search(q)) and not OBJECT_AREA_BOX_SEGMENT.search(q) and not PIXEL_ASK.search(q)


@needs("detector", "object_segmenter", gate=True, optional=("change_reader",))
def object_area_box(question, plan):
    try:
        if not _object_area_box_asks(question):
            return None
        names = set(tool_roles.tools("object_segmenter"))
        steps = [s for s in _steps(plan) if tools_of(s) & names]
        if not steps:
            return None
        sid = steps[0].get("step_id")
        return (f"{sid} measures the asked area with the per-object segmenter; the question does not ask to segment "
                f"the objects",
                f"{sid} measures the objects with <<tool:object_segmenter|the>>, but the question asks for their area "
                f"and neither asks to segment them nor for a pixel count: take each object's area from its box "
                f"(the box <<tool:detector|the>> or <<tool:change_reader|the>> returns: width x height, times the "
                f"pixel size squared), as this system's plans do for such questions; the segmenter's pixel count is "
                f"the mask inside each box, a different quantity. Keep the pixel size the question or the input "
                f"context gives.")
    except Exception as error:
        RULE_ERRORS.append(("object_area_box", repr(error)[:300]))
        return None


SEVERITY_PHRASE = re.compile(r"\b(?:sever(?:e|ely)|heav(?:y|ily)|badly|serious(?:ly)?|extensive(?:ly)?)\s+damag\w*|"
                             r"\bstructural\s+(?:failure|collapse)\b", re.I)
SEVERITY_PHRASE_NAMED = re.compile(r"\b(?:minor|major)[- ]damag\w*|\bmajorly\s+damag\w*|\bdestroy\w*", re.I)
SEVERITY_PHRASE_PLAN_CLASS = re.compile(r"\bdestroy\w*|\b(?:no|minor|major)[- ]damage\w*", re.I)
SEVERITY_PHRASE_DOC_CLASS = re.compile(r"\b(?:no|minor|major)-damage\b|\bdestroyed\b")


def _severity_phrase_classes_doc():
    from . import tool_schemas
    names = set(tool_roles.tools("change_reader"))
    docs = getattr(tool_schemas, "TOOL_DOCS", None) or {}
    for schema in tool_schemas.TOOL_SCHEMAS:
        function = schema["function"]
        if function["name"] not in names:
            continue
        text = docs.get(function["name"]) or function.get("description") or ""
        for group in re.findall(r"\(([^()]*)\)", text):
            classes = list(dict.fromkeys(SEVERITY_PHRASE_DOC_CLASS.findall(group)))
            if "major-damage" in classes and "destroyed" in classes:
                return classes
    return None


@needs("change_reader", gate=True)
def severity_phrase_classes(question, plan):
    try:
        m = SEVERITY_PHRASE.search(question or "")
        if not m or SEVERITY_PHRASE_NAMED.search(question or ""):
            return None
        names = set(tool_roles.tools("change_reader"))
        steps = [s for s in _steps(plan) if tools_of(s) & names]
        text = " ".join(_instr(s) for s in steps)
        named = list(dict.fromkeys(w.lower() for w in SEVERITY_PHRASE_PLAN_CLASS.findall(text)))
        both = re.search(r"\bmajor[- ]damage", text, re.I) and re.search(r"\bdestroy", text, re.I)
        if not steps or not named or both:
            return None
        classes = _severity_phrase_classes_doc()
        if not classes:
            return None
        sid = next(s.get("step_id") for s in steps if SEVERITY_PHRASE_PLAN_CLASS.search(_instr(s)))
        return (f"the question's '{m.group(0)}' names no damage class; {sid} asks only for {', '.join(named)}",
                f"The question's '{m.group(0)}' names no class of the damage classes <<tool:change_reader|the>> "
                f"documents ({', '.join(classes)}): a severity that names no class covers the classes of that "
                f"severity and above on this scale, major-damage and destroyed. {sid} narrows it to "
                f"'{', '.join(named)}'. Ask <<tool:change_reader|the>> for the buildings of both classes, major-damage "
                f"and destroyed, by these class names, and take a total from the same tool's result.")
    except Exception as error:
        RULE_ERRORS.append(("severity_phrase_classes", repr(error)[:300]))
        return None


BETWEEN_UNION_REGION = re.compile(r"\b(?:in\s+)?between\s+(?:the\s+|these\s+|those\s+|both\s+|all\s+)?[a-z0-9]", re.I)
BETWEEN_UNION_REGION_NOT = re.compile(
    r"\b(?:distances?|far|farther|farthest|further|closest|nearest|overlap\w*|differences?|differ\w*|phases?|routes?|"
    r"paths?|compar\w*|similar\w*|symmetr\w*|gaps?|spacing|separat\w*|apart|proximity|buffer\w*|radius|"
    r"relationships?|chang\w*|years?|months?|dates?|times?|before|after|pre|post|"
    r"january|february|march|april|may|june|july|august|"
    r"september|october|november|december)\b|\b(?:19|20)\d\d\b|\bbetween\s+\d|\d\s*(?:and|-|to)\s*\d|"
    r"\bbetween\s+(?:the\s+)?(?:top|bottom|left|right|upper|lower|north\w*|south\w*|east\w*|west\w*)\b", re.I)
BETWEEN_UNION_REGION_NAMES = re.compile(r"\b[Bb]etween\s+(?:the\s+)?[A-Z]")
BETWEEN_UNION_REGION_BOX = re.compile(
    r"\b(?:smallest|minimum|minimal|tightest|enclosing|spanning)\s+(?:axis[- ]aligned\s+)?(?:bounding\s+)?"
    r"(?:box|rectangle)\b|\bunion\b|\benclos\w*|\bconvex\s+hull\b|\bmin(?:imum)?\s*\(?\s*x1\b|\bsmallest\s+x1\b", re.I)


@needs("detector", gate=True, optional=("counter", "region_reader"))
def between_union_region(question, plan):
    try:
        q = question or ""
        m = BETWEEN_UNION_REGION.search(q)
        if not m or BETWEEN_UNION_REGION_NOT.search(q) or BETWEEN_UNION_REGION_NAMES.search(q):
            return None
        detectors = set(tool_roles.tools("detector"))
        if not any(tools_of(s) & detectors for s in _steps(plan)):
            return None
        if any(BETWEEN_UNION_REGION_BOX.search(_instr(s)) for s in _steps(plan)):
            return None
        phrase = re.match(r"[^,.;?]*", q[m.start():]).group(0).strip()
        return (f"the question asks about the region '{phrase}'; no step builds the box that spans the named objects",
                f"The question asks about the region between the named objects ('{phrase}'). Every point on a line "
                f"joining two of them lies in the smallest box that holds all their boxes (left = smallest x1, top = "
                f"smallest y1, right = largest x2, bottom = largest y2): take that box as the region, in both image "
                f"directions, not one axis only and not a box spanned by their centres. Count the asked objects, or "
                f"read the asked condition, inside that box (<<tool:counter|the>> or <<tool:region_reader|the>> with "
                f"that bbox, or the detected boxes whose centre lies in it, leaving out the named objects themselves), "
                f"and state the box used.")
    except Exception as error:
        RULE_ERRORS.append(("between_union_region", repr(error)[:300]))
        return None


RULE_PLAN_CHECKS.update(object_area_box=object_area_box, severity_phrase_classes=severity_phrase_classes,
                        between_union_region=between_union_region)


BIG_TOP1_BOX_SHARE = 0.5
BIG_TOP1_BOX_SCORE = 0.5
BIG_TOP1_BOX_ROW = re.compile(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*"
                              r"(-?\d+(?:\.\d+)?)\s*\)\s*,?\s*(?:score\s*[:=]?\s*)?(\d*\.\d+|\d+)?")
BIG_TOP1_BOX_NOTE = (
    "The top1 '{text}' box {b} covers {share:.0%} of the image with confidence {score:g}; with top1=true "
    "<<tool:detector>> can return a box even when no detected box matches the text, so this box need not mark the "
    "object. Detect the object again with top1=false (or with <<tool:class_detector>> when its classes cover it) and "
    "use a box that marks the object, or say that the object was not localised; then answer again.")


@needs("detector", optional=("class_detector",), gate=True)
def big_top1_box(run, answer):
    tools = _dedup_boxes_code_tools()
    dets = _dedup_boxes_detections(run)
    for d in dets:
        if not d["top1"] or len(d["boxes"]) != 1 or not d["text"]:
            continue
        b = d["boxes"][0]
        rows = [m for m in BIG_TOP1_BOX_ROW.finditer(_dedup_boxes_shown(run["calls"][d["index"]]["text"]))]
        score = float(rows[0].group(5)) if len(rows) == 1 and rows[0].group(5) else None
        if score is None or score >= BIG_TOP1_BOX_SCORE:
            continue
        size = _direction_qualifier_box_size(run, d["image"])
        if not size or size[0] <= 0 or size[1] <= 0:
            continue
        share = _dedup_boxes_area(b) / float(size[0] * size[1])
        if share < BIG_TOP1_BOX_SHARE:
            continue
        words = _top1_box_doubt_words(d["text"])
        if any(e["index"] > d["index"] and words & _top1_box_doubt_words(e["text"] or " ".join(e["labels"]))
               for e in dets):
            continue
        later = [_dedup_boxes_code(c) for j, c in enumerate(run["calls"]) if j > d["index"] and c["name"] in tools]
        if not (any(_dedup_boxes_literal(b, code) for code in later) or _dedup_boxes_literal(b, answer or "")):
            continue
        return (f"the top1 '{d['text']}' box {fmt(b)} covers {share:.0%} of the image at confidence {score:g} and is "
                f"used", BIG_TOP1_BOX_NOTE.format(text=d["text"], b=fmt(b), share=share, score=score))
    return None


ZERO_COMPARE_RECOUNT_QUESTION = re.compile(
    r"\b(?:sides?|halves|half|quadrants?|zones?|parts?|corners?|sections?|portions?|regions?)\b[^?.]{0,80}?"
    r"\b(?:has|have|contains?|holds?|shows?)\s+(?:the\s+)?(?:more|most|fewer|less|least|(?:a\s+)?(?:higher|greater|"
    r"larger|lower|smaller)\s+number\s+of)\s+(?P<obj>(?:\*?[a-z-]+\*?\s+){0,2}?[a-z-]+s)\b", re.I)
ZERO_COMPARE_RECOUNT_ZERO = re.compile(r"(?<![\w.,])0(?![\w.,])|\bzero\b|\bneither\b|\bnone\b|\btie[ds]?\b|\bequal\b|"
                                       r"\bno\s+(?:\w+\s+){0,3}?(?:were|was|are|is)\s+(?:detected|found|identified|"
                                       r"visible|present)\b", re.I)
ZERO_COMPARE_RECOUNT_NOTE = (
    "The question compares the number of {obj} between parts of the image, which presupposes that there are {obj}, "
    "and every detection of them returned no boxes. Look for them once more before answering: with "
    "<<tool:class_detector>> when its classes cover the object, with <<tool:counter>> on each part (its box), or with "
    "<<tool:detector>> using another wording (a more common name, the visible type or shape). Answer from all the "
    "results; if still none are found, say what was searched.")


def _zero_compare_recount_head(text):
    words = re.findall(r"[a-z-]+", str(text or "").lower())
    return _look_missing_sing(words[-1]) if words else ""


@needs("detector", optional=("class_detector", "counter"), gate=True)
def zero_compare_recount(run, answer):
    m = ZERO_COMPARE_RECOUNT_QUESTION.search(str(run["question"] or ""))
    if not m:
        return None
    obj = " ".join(m.group("obj").replace("*", "").split())
    head = _zero_compare_recount_head(obj)
    _, box_tools = _presupposed_shortfall_tools()
    found = [f for f in _presupposed_shortfall_detections(run, box_tools) if _zero_compare_recount_head(f[1]) == head]
    if not found or any(k for _, _, k in found) or _presupposed_shortfall_redetected(found):
        return None
    if any(c["name"] in set(tool_roles.tools("class_detector")) | set(tool_roles.tools("counter")) for c in run["calls"]):
        return None
    if not ZERO_COMPARE_RECOUNT_ZERO.search(str(answer or "")):
        return None
    return (f"a comparison of the number of {obj} between parts of the image; {len(found)} detection(s) of "
            f"'{found[0][1]}' returned no boxes and the answer gives zero", ZERO_COMPARE_RECOUNT_NOTE.format(obj=obj))


ABSENCE_SECOND_DETECTOR_QUESTION = re.compile(
    r"\b(?:(?:is|are)\s+there|(?:if|whether)\s+there\s+(?:is|are))\s+(?:any\s+|an?\s+)?"
    r"(?P<obj>(?:[a-z-]+\s+){0,2}?[a-z-]+)"
    r"(?=\s+(?:in|on|at|near|around|within|inside|outside|present|visible|left|parked|located|that|which|and|or|to|of|"
    r"for|with|close|next|along|across|from|between)\b|\s*[?,.;]|\s*$)", re.I)
ABSENCE_SECOND_DETECTOR_NOTE = (
    "The question asks whether there is any {obj}, and the answer says there is none after one <<tool:detector>> list "
    "for '{text}' returned no boxes. That detector is text-prompted (its result depends on the wording), so an empty "
    "list can be a miss. Look once more before answering that it is absent: with <<tool:class_detector>> (without "
    "text it looks for its fixed class list; use it when that list covers the object) or with <<tool:detector>> using "
    "the class list's word for the object or another common name. Answer from what is found; if nothing is found, "
    "say what was searched.")


@needs("detector", optional=("class_detector",), gate=True)
def absence_second_detector(run, answer):
    if not run.get("images"):
        return None
    m = ABSENCE_SECOND_DETECTOR_QUESTION.search(str(run["question"] or ""))
    if not m:
        return None
    obj = " ".join(m.group("obj").split())
    head = _zero_compare_recount_head(obj)
    if not head or head in ANCHOR_OBJECT_NOT_NOUN:
        return None
    detectors, classes = set(tool_roles.tools("detector")), set(tool_roles.tools("class_detector"))
    counters, readers = set(tool_roles.tools("counter")), set(tool_roles.tools("region_reader"))
    names = lambda text: re.search(r"\b" + re.escape(head), str(text or ""), re.I)
    looks = [c for c in run["calls"] if c["name"] in detectors | classes and names(_call_params(c).get("text"))]
    if len(looks) != 1 or looks[0]["name"] not in detectors or looks[0]["error"] not in (0, 4):
        return None
    if _reading_boxes(_strip_note(looks[0]["text"]).split("Note:")[0]):
        return None
    if any(c["name"] in classes for c in run["calls"]):
        return None
    if any((c["name"] in counters and names(_call_params(c).get("text")))
           or (c["name"] in readers and names(_call_params(c).get("attribute"))) for c in run["calls"]):
        return None
    if not (NOT_FOUND.search(answer or "") or NONE_ANSWER.search(answer or "")):
        return None
    text = str(_call_params(looks[0]).get("text") or "").strip()
    return (f"an existence question about '{obj}' answered 'absent' after one empty '{text}' detection",
            ABSENCE_SECOND_DETECTOR_NOTE.format(obj=obj, text=text))


RELATION_IN_DETECTOR_TEXT_ASKS = re.compile(r"\b(?:how many|count|number of)\b", re.I)
RELATION_IN_DETECTOR_TEXT_NOTE = (
    "The question counts the {objects} that are {relation} the {feature}, and the run put the relation into the "
    "detector text ('{text}'). <<tool:detector|The>> returns boxes for the text and does not test where each object "
    "stands, so the list can include {objects} elsewhere. Check the relation for each box with <<tool:region_reader>> "
    "(attribute: 'is this {object} {relation} the {feature}?') and count from the readings; then answer again.")


@needs("detector", "region_reader", gate=True)
def relation_in_detector_text(run, answer):
    q = run["question"] or ""
    if not run.get("images") or not RELATION_IN_DETECTOR_TEXT_ASKS.search(q):
        return None
    hit = None
    for m in AREA_RELATION_PHRASE.finditer(q):
        if (m.group(1).lower() in AREA_RELATION_NOT_PLURAL or AREA_RELATION_CONTAINER.match(m.group(4))
                or re.search(r"\d", m.group(0))):
            continue
        hit = m
        break
    if not hit:
        return None
    objects, relation, feature = hit.group(1), hit.group(2).lower(), hit.group(3).strip()
    noun = _look_missing_sing(hit.group(4))
    tools = set(tool_roles.tools("detector")) | set(tool_roles.tools("class_detector")) | set(tool_roles.tools("counter"))
    calls = [c for c in run["calls"] if c["name"] in tools and not c["error"]]
    text_of = lambda c: str(_call_params(c).get("text") or "")
    carried = [c for c in calls if re.search(r"\b(?:on|in|inside|within)\s+(?:the\s+|a\s+)?(?:\w+\s+){0,2}"
                                             + re.escape(noun), text_of(c), re.I)]
    if not carried:
        return None
    if any(re.fullmatch(r"\s*(?:the\s+)?(?:\w+\s+)?" + re.escape(noun) + r"s?\s*", text_of(c), re.I) for c in calls):
        return None
    readers = set(tool_roles.tools("region_reader"))
    if any(c["name"] in readers and re.search(re.escape(noun), str(_call_params(c).get("attribute") or ""), re.I)
           for c in run["calls"]):
        return None
    text = text_of(carried[0]).strip()
    return (f"'{hit.group(0)}' counted from the detector text '{text}' without a per-object check of the relation",
            RELATION_IN_DETECTOR_TEXT_NOTE.format(objects=objects, relation=relation, feature=feature, text=text,
                                                  object=_look_missing_sing(objects)))


DETECTION_DOUBT_RULES = {name: _rule_guard(name, fn) for name, fn in dict(
    big_top1_box=big_top1_box, zero_compare_recount=zero_compare_recount,
    absence_second_detector=absence_second_detector, relation_in_detector_text=relation_in_detector_text).items()}
ANSWER_CHECKS.update(DETECTION_DOUBT_RULES)


_DAMAGED_LT_DESTROYED_LEVEL = re.compile(r"\b(?:partial\w*|minor|moderate|major)\b", re.I)
_DAMAGED_LT_DESTROYED_CLASS = re.compile(r"(?<![\w.])(\d+)\s*[:=]\s*((?:(?:partially|partly|totally|completely|fully)\s+)?"
                                           r"(?:damaged|destroyed))\b", re.I)
_DAMAGED_LT_DESTROYED_DEF = re.compile(r"\bdamage\w*\s*>=\s*(\d+)\s*\(([^()]{3,80})\)", re.I)


def _damaged_lt_destroyed_scheme():
    from . import tool_schemas
    docs = getattr(tool_schemas, "TOOL_DOCS", None) or {}
    current = tool_roles.catalogue()
    texts = {}
    for schema in tool_schemas.TOOL_SCHEMAS:
        function = schema.get("function") or {}
        if function.get("name") in current:
            texts[function["name"]] = str(docs.get(function["name"]) or function.get("description") or "")
    scheme, definition = "", ""
    for name in sorted(texts):
        classes = {}
        for value, label in _DAMAGED_LT_DESTROYED_CLASS.findall(texts[name]):
            classes.setdefault(" ".join(label.lower().split()), value)
        partial = [(v, l) for l, v in classes.items() if l.startswith("part")]
        destroyed = [(v, l) for l, v in classes.items() if l.endswith("destroyed")]
        if not scheme and partial and destroyed and partial[0][0] != destroyed[0][0]:
            scheme = (f"{name}: class {partial[0][0]} {partial[0][1]}, class {destroyed[0][0]} {destroyed[0][1]}")
        m = _DAMAGED_LT_DESTROYED_DEF.search(texts[name])
        if not definition and m and re.search(r"\bpart", m.group(2), re.I) and re.search(r"destroy", m.group(2), re.I):
            definition = f"{name}: damaged items are class >= {m.group(1)} ({' '.join(m.group(2).split())})"
    if not scheme:
        return ""
    return scheme + (f"; {definition}" if definition else "")


_SEARCH_NAME_CRASH_NOTE_ERROR = re.compile(r"'(?:float|int|NoneType)' object has no attribute 'lower'")


@needs("name_search", "name_filter_layer", gate=True)
def search_name_crash_note(name, params, text):
    if name not in tool_roles.tools("name_search"):
        return None
    if not _SEARCH_NAME_CRASH_NOTE_ERROR.search(str(text or "")):
        return None
    params = params if isinstance(params, dict) else {}
    args = ", ".join(f"{k}={json.dumps(params[k], ensure_ascii=False)}" for k in ("geojson_path", "name")
                     if isinstance(params.get(k), str) and params[k])
    return ("Note: <<tool:name_search>> lower-cases the name of every feature of the layer, so it fails when a feature "
            "has no name (a missing value). <<tool:name_filter_layer>> with a name matches the name field "
            "case-insensitively as a substring (the name is read as a regular expression) and skips features without "
            "a name: run "
            f"<<tool:name_filter_layer>>({args or 'the same layer and name'}) instead and use the layer it writes as "
            "the search result.")


def _named_phase_image_labels(meta):
    meta = meta or {}
    first = (meta.get("conversation") or [{}])[0].get("value", "") if meta.get("conversation") else ""
    text = "\n".join(str(x or "") for x in (meta.get("model_input"), first, meta.get("text")))
    out = {}
    for m in RESOLUTION_INPUT_LINE.finditer(text):
        key, role, path = m.group(1), m.group(2), m.group(4)
        if _PER_PHASE_IMAGE.search(role) or re.search(r"\.(png|jpe?g|tif|tiff)$", path, re.I):
            out.setdefault(path, key.rsplit(".", 1)[-1])
    return out


def _named_phase_image_reads(step, labelled):
    text = json.dumps(step, ensure_ascii=False)
    base = lambda p: p.rsplit("/", 1)[-1]
    shared = {b for b in map(base, labelled) if sum(base(p) == b for p in labelled) > 1}
    found = set()
    for path in labelled:
        word = path if base(path) in shared else base(path)
        if re.search(r"(?<![\w.-])" + re.escape(word) + r"(?![\w]|\.\w)", text):
            found.add(path)
    if found:
        return found
    return {p for p, label in labelled.items() if re.search(r"(?<![\w.])" + re.escape(label) + r"(?![\w])", text)}


def named_phase_image_findings(meta, question, before, after):
    try:
        labelled = _named_phase_image_labels(meta)
        if len(set(labelled.values())) < 2:
            return []
        body = question_body(str((meta or {}).get("text") or question or ""))
        named = {p for p, label in labelled.items()
                 if re.search(r"(?<![\w.])" + re.escape(label) + r"(?![\w])", body, re.I)}
        if not named:
            return []
        old = {s.get("step_id"): s for s in before or [] if isinstance(s, dict)}
        labels = lambda paths: ", ".join(sorted({labelled[p] for p in paths}))
        for step in after or []:
            prior = old.get(step.get("step_id")) if isinstance(step, dict) else None
            if prior is None or set(prior.get("candidate_tools") or []) != set(step.get("candidate_tools") or []):
                continue
            was, now = _named_phase_image_reads(prior, labelled), _named_phase_image_reads(step, labelled)
            added = now - was - named
            dropped = (was - now) & named
            if added and dropped:
                return [dict(check="named_phase_image",
                             evidence=(f"{step.get('step_id')} of the rewrite reads the input {labels(added)} in place of "
                                       f"the input {labels(dropped)}, which the question names"),
                             note=(f"The question names the input {labels(dropped)}; step {step.get('step_id')} of the "
                                   f"rewrite reads the input {labels(added)} in place of it."))]
        return []
    except Exception as error:
        RULE_ERRORS.append(("named_phase_image", repr(error)[:300]))
        return []
