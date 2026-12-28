import json
import os
import re
import ast
from pathlib import PurePosixPath
import math

from .tool_roles import fill as _reading_names_fill, tools as _reading_names_tools


FILE = re.compile(r"\.(tif|tiff|png|jpe?g|gpkg|geojson|shp|csv|json|npy|nc|txt|graphml)$", re.I)
OUT_ARG = re.compile(r"(^|_)(out|output|save|dest|destination|target|result)(_|$)|output", re.I)
PLACEHOLDER = re.compile(r"<(?:item\.)?[a-z_][\w.]{0,40}>|\bfrom step\[\d+\]|\{\{[^}]+\}\}")
NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
PATHLIKE = re.compile(r"(/[^\s\"',]+)")


def _parsed(value):
    if isinstance(value, str) and value.strip()[:1] in "[{":
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _file_list(value):
    v = _parsed(value)
    if isinstance(v, list) and v and all(isinstance(x, str) and FILE.search(x.strip()) for x in v):
        return [x.strip() for x in v]
    return None


def same_path_documented(tool):
    try:
        from .reviewer_triggers import _same_path_documented
        return _same_path_documented(tool)
    except Exception:
        return False


GENERIC_ARG_WORDS = {"path", "paths", "file", "files", "image", "images", "img", "input", "inputs", "list", "tif", "raster",
                     "rasters", "data", "src", "source", "in", "fp", "filename", "filenames", "name", "uri"}


def _role_words(arg):
    return set(re.findall(r"[a-z]+", arg.lower())) - GENERIC_ARG_WORDS


def _different_roles(a, b):
    wa, wb = _role_words(a), _role_words(b)
    return bool(wa) and bool(wb) and wa != wb


def same_inputs(tool, params):
    if same_path_documented(tool):
        return None
    files, lists = {}, {}
    for arg, value in (params or {}).items():
        if OUT_ARG.search(arg):
            continue
        if isinstance(value, str) and FILE.search(value.strip()):
            files.setdefault(value.strip(), []).append(arg)
        L = _file_list(value)
        if L:
            lists[arg] = L
    for path, args in files.items():
        if len(args) > 1 and _different_roles(args[0], args[1]):
            return (f"{tool} got the same file for two different inputs: {args[0]} = {args[1]} = "
                    f"{os.path.basename(path)}")
    names = sorted(lists)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if not _different_roles(a, b):
                continue
            if lists[a] == lists[b]:
                return f"{tool} got the same list of {len(lists[a])} files for two different inputs, {a} and {b}"
            if len(lists[a]) == len(lists[b]):
                hits = [k for k in range(len(lists[a])) if lists[a][k] == lists[b][k]]
                if hits:
                    shown = ", ".join(f"position {k + 1}: {os.path.basename(lists[a][k])}" for k in hits[:3])
                    return (f"{tool} got the same file for two different inputs, {a} and {b}, at {len(hits)} of "
                            f"{len(lists[a])} list positions ({shown})")
    return None


def _distinct_items(params, n):
    for value in (params or {}).values():
        v = _parsed(value)
        if isinstance(v, list) and len(v) == n and len({json.dumps(x, sort_keys=True) for x in v}) == n:
            return True
    return False


def constant_outputs(tool, params, text):
    text = str(text or "")
    m = re.search(r"ran (\d+) times, once per list item", text)
    if m and int(m.group(1)) >= 3:
        rows = [PATHLIKE.sub("PATH", r.strip()) for r in re.findall(r"^\[\d+\]\s*(.*)$", text, re.M)]
        if len(rows) >= 3 and len(set(rows)) == 1 and "PATH" not in rows[0] and NUM.search(rows[0]):
            return f"{tool} ran over {len(rows)} different list items and returned the same result for every item: {rows[0][:160]}"
    try:
        out = json.loads(text)
    except ValueError:
        return None
    if isinstance(out, list) and len(out) >= 3 and all(isinstance(x, dict) and "last_obs" in x for x in out):
        items = {json.dumps(x.get("item"), sort_keys=True) for x in out}
        obs = {PATHLIKE.sub("PATH", json.dumps(x["last_obs"], sort_keys=True)) for x in out}
        if len(items) == len(out) and len(obs) == 1 and NUM.search(next(iter(obs))):
            return (f"{tool} ran over {len(out)} different items and every item gave the same result: "
                    f"{next(iter(obs))[:200]}")
    if (isinstance(out, list) and len(out) >= 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in out)
            and len(set(out)) == 1 and _distinct_items(params, len(out))):
        return f"{tool} ran over {len(out)} different items and returned the same value {out[0]} for every item"
    return None


def unresolved_ref(tool, text):
    m = PLACEHOLDER.search(str(text or ""))
    if not m:
        return None
    return (f"{tool}'s output shows the placeholder text '{m.group(0)}': a step received that text instead of a value "
            "(the reference did not resolve, so the steps that used it measured nothing)")


def unstated_threshold(item, response):
    from . import tool_schemas
    responses = (list(item.tool_response or []) + [response])[: len(item.tool_cfg)]
    found = invented_threshold_call(dict(meta_data=item.meta_data, tool_cfg=item.tool_cfg, tool_response=responses,
                                            model_response=item.model_response, recovery=item.recovery),
                                       tool_schemas.TOOL_SCHEMA_BY_NAME)
    if not found:
        return None
    return (f"{found['evidence']}: this value is not stated in the question, not taken from an earlier output, and not "
            "the tool's documented default")


def call_findings(item, tool, params, response):
    params = _parsed(params) if not isinstance(params, dict) else params
    params = params if isinstance(params, dict) else {}
    text = response.get("text") if isinstance(response, dict) else str(response or "")
    out = []
    for name, fn in (("same_inputs", lambda: same_inputs(tool, params)),
                     ("constant_outputs", lambda: constant_outputs(tool, params, text)),
                     ("unresolved_ref", lambda: unresolved_ref(tool, text)),
                     ("unstated_threshold", lambda: unstated_threshold(item, response))):
        try:
            found = fn()
        except Exception:
            found = None
        if found:
            out.append((name, found))
    out += rule_call_findings(item, tool, params, text)
    return out


NONNEG = re.compile(r"(area|length|distance|count|number|size|magnitude|volume|population|width|height|perimeter|"
                    r"duration|pixels|total)", re.I)
SIGNED = re.compile(r"(change|diff|delta|minus|difference|anomaly|trend|slope|growth|rate|elevation|altitude|depth|"
                    r"temperature|temp|lat|lon|offset|shift|score|index|coord|_x$|_y$|^x$|^y$|net|balance|gain|loss|bias|"
                    r"correlation|ndvi|ndwi|nbr|log)", re.I)
FAIL_KEY = re.compile(r"(^|_)(failed|fail)$", re.I)
DIST_Q = re.compile(r"(\d+(?:\.\d+)?)\s*-?\s*(km|kilomet(?:er|re)s?|m|met(?:er|re)s?)\b", re.I)
DIST_CONTEXT = re.compile(r"\b(within|buffer|radius|around|distance|range|proximity|closer than|farther than|near)\b", re.I)
DIST_ARG = re.compile(r"(dist|radius|buffer|meter|metre|range|(^|_)m$|(^|_)km$)", re.I)
WORD = re.compile(r"[a-z]+")
UNIT_WORDS = {"m", "km", "m2", "km2", "px", "pct", "percent", "count", "value", "total"}


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _outputs(record):
    for cfg, resp in zip(record.get("tool_cfg") or [], record.get("tool_response") or []):
        cfg = cfg[0] if isinstance(cfg, list) and cfg else cfg
        if not isinstance(cfg, dict) or cfg.get("API_name") in (None, "Terminate"):
            continue
        if isinstance(resp, dict) and resp.get("recovery_feedback"):
            continue
        yield cfg.get("API_name"), _parsed(cfg.get("API_params") or {}), resp


def _flat_dict(d, prefix=""):
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            yield from _flat_dict(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", v


def output_failure_flags(record):
    found, last = [], {}
    for tool, params, resp in _outputs(record):
        last[tool] = (tool, params, resp)
    for tool, params, resp in last.values():
        if not isinstance(resp, dict) or resp.get("error_code"):
            continue
        try:
            out = json.loads(str(resp.get("text") or ""))
        except ValueError:
            continue
        if not isinstance(out, dict):
            continue
        bad = [f"{k}: true" for k, v in _flat_dict(out) if v is True and FAIL_KEY.search(k.split(".")[-1])]
        bad += [f"{k}: false" for k, v in _flat_dict(out) if v is False and k.split(".")[-1].lower() == "success"]
        bad += [f"{k}: {str(v)[:80]}" for k, v in _flat_dict(out)
                if k.split(".")[-1].lower() in ("error", "errors") and v not in (None, "", [], {}, False)]
        if bad:
            found.append(f"{tool} returned ok, but its output reports a failure ({'; '.join(bad[:3])}); check whether an "
                         "answer value comes from this failed result (possible unrepaired failure)")
    return found[:3]


def negative_quantities(data, question):
    found = []
    for k, v in _flat_dict(data):
        key = k.split(".")[-1]
        if not _num(v) or v >= 0:
            continue
        if (re.search(r"\bmagnitude\b", question or "", re.I) and re.search(r"change|delta", key, re.I)
                and not re.search(r"minus|diff", key, re.I)):
            found.append(f"the question asks for a magnitude, but {k} = {v:g} is negative (possible impossible value)")
        elif NONNEG.search(key) and not SIGNED.search(key):
            found.append(f"{k} = {v:g} is negative, but a quantity named so cannot be negative (possible impossible value)")
    return found


def minus_fields(data):
    found, nums = [], {k: float(v) for k, v in _flat_dict(data) if _num(v)}
    for k, v in nums.items():
        key = k.split(".")[-1].lower()
        if "_minus_" not in key:
            continue
        left, right = key.split("_minus_", 1)
        lw, rw = set(WORD.findall(left)) - UNIT_WORDS, set(WORD.findall(right)) - UNIT_WORDS
        if not lw or not rw:
            continue
        others = {kk: vv for kk, vv in nums.items() if kk != k and "_minus_" not in kk.lower()}
        a = [kk for kk in others if lw <= set(WORD.findall(kk.split(".")[-1].lower())) and not rw <= set(WORD.findall(kk.split(".")[-1].lower()))]
        b = [kk for kk in others if rw <= set(WORD.findall(kk.split(".")[-1].lower())) and not lw <= set(WORD.findall(kk.split(".")[-1].lower()))]
        if len(a) != 1 or len(b) != 1:
            continue
        want = others[a[0]] - others[b[0]]
        if abs(v - want) > max(0.01 * max(abs(want), abs(v)), 1e-6) and abs(v - abs(want)) > max(0.01 * abs(want), 1e-6):
            found.append(f"{k} = {v:g}, but {a[0]} - {b[0]} = {others[a[0]]:g} - {others[b[0]]:g} = {want:g} "
                         "(possible arithmetic error)")
    return found


def stated_distance_unused(record, question):
    if not DIST_CONTEXT.search(question or ""):
        return []
    stated = []
    for m in DIST_Q.finditer(question or ""):
        window = (question or "")[max(0, m.start() - 60): m.end() + 60]
        if not DIST_CONTEXT.search(window):
            continue
        v = float(m.group(1))
        stated.append((m.group(0).strip(), v * 1000 if m.group(2).lower().startswith("k") else v))
    if not stated:
        return []
    used = []
    for tool, params, _ in _outputs(record):
        if not isinstance(params, dict):
            continue
        for arg, value in params.items():
            if DIST_ARG.search(arg) and _num(value) and value > 0 and not re.search(r"pixel|px|resolution|gsd", arg, re.I):
                used.append((tool, arg, float(value)))
    if not used:
        return []
    found = []
    for text, metres in stated:
        if not any(abs(v - metres) <= 1e-6 * max(1, metres) or abs(v * 1000 - metres) <= 1e-6 * max(1, metres)
                   for _, _, v in used):
            shown = ", ".join(f"{t}.{a}={v:g}" for t, a, v in used[:4])
            found.append(f"the question states {text}, but no distance argument of the run used it ({shown}) "
                         "(possible missing requirement)")
    return found


def answer_facts(record, data, question):
    found = [f"found by code during the run: {f}" for f in (record.get("code_findings") or [])]
    found += output_failure_flags(record)
    found += stated_distance_unused(record, question)
    if isinstance(data, dict):
        found += negative_quantities(data, question)
        found += minus_fields(data)
    try:
        found += layer_count_facts(record, data, question)
    except Exception:
        pass
    return found


def _json_head(text):
    text = str(text or "").strip()
    if not text[:1] in "[{":
        return None
    try:
        return json.JSONDecoder().raw_decode(text)[0]
    except ValueError:
        return None


def tool_texts(record):
    out = []
    for resp in record.get("tool_response") or []:
        if isinstance(resp, dict):
            out.append(str(resp.get("full_text") or resp.get("text")))
        else:
            out.append(str(resp))
    return out


def tool_calls(record):
    out = []
    for cfg in record.get("tool_cfg") or []:
        for c in (cfg if isinstance(cfg, list) else [cfg]):
            if isinstance(c, dict):
                out.append((c.get("API_name"), c.get("API_params") or {}))
    return out


FALLBACK_CLAUSE = re.compile(r"\bif\b(?:\s+the)?(?:\s+actual)?\s+([a-z][a-z _-]{2,40}?)\s+(?:is|are)\s+(?:unavailable|not available|"
                       r"missing|unknown|not given|not provided)\b", re.I)
FALLBACK_SPEED = re.compile(r"(\d+(?:\.\d+)?)\s*(km/h|kmh|kph|km per hour|m/s|mph)", re.I)
FALLBACK_TIME = re.compile(r"(\d+(?:\.\d+)?)\s*(?:min(?:ute)?s?\.?\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)\b|"
                     r"(min(?:ute)?s?|s|sec|secs|seconds?|h|hours?)\b)", re.I)


def _fallback_clause(question):
    m = FALLBACK_CLAUSE.search(question or "")
    if not m:
        return None
    start = question.rfind(".", 0, m.start()) + 1
    end = question.find(".", m.end())
    sentence = question[start:len(question) if end < 0 else end]
    speed, v = FALLBACK_SPEED.search(sentence), None
    if speed:
        x, unit = float(speed.group(1)), speed.group(2).lower()
        v = x / 3.6 if unit in ("km/h", "kmh", "kph", "km per hour") else (x if unit == "m/s" else x * 0.44704)
    return m.group(1).strip().lower(), v, sentence


def _assumption_guard_half(number):
    text = str(number).replace(",", "")
    return 0.5 * 10 ** -len(text.split(".", 1)[1]) if "." in text else 0.5


def _assumption_guard_agree(a, b):
    return abs(a[0] - b[0]) <= a[1] + b[1] + 1e-9


def _fallback_times(text):
    out = []
    for m in FALLBACK_TIME.finditer(text or ""):
        a = float(m.group(1))
        if m.group(2):
            out.append((a * 60 + float(m.group(2)), _assumption_guard_half(m.group(2))))
            continue
        unit = (m.group(3) or "").lower()
        scale = 60 if unit.startswith("min") else 3600 if unit.startswith("h") else 1
        out.append((a * scale, _assumption_guard_half(m.group(1)) * scale))
    return out


def _fallback_question_times(question):
    out = set()
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*-?\s*(minutes?|min|seconds?|sec|s|hours?)\b", question or "", re.I):
        a, unit = float(m.group(1)), m.group(2).lower()
        out.add((a * 60 if unit.startswith("min") else a * 3600 if unit.startswith("h") else a, 0.0))
    return out


def _assumption_guard_distances(question):
    out = set()
    for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*-?\s*(km|kilomet(?:er|re)s?|m|met(?:er|re)s?)\b(?!/)", question or "",
                         re.I):
        a = float(m.group(1).replace(",", ""))
        out.add((a * 1000 if m.group(2).lower().startswith("k") else a, 0.0))
    return out


def _fallback_rows(quantity, texts):
    pat = re.compile(r"\b" + r"[ _]".join(map(re.escape, quantity.split())) + r"\b\s*[=:]\s*(-?\d+(?:\.\d+)?)", re.I)
    rows = []
    for text in texts:
        for line in (text or "").splitlines():
            m = pat.search(line)
            if not m:
                continue
            head = re.split(r"\b\w+\s*=", line, maxsplit=1)[0]
            names = [n.strip(" ,:") for n in head.split(",") if len(n.strip(" ,:")) >= 3]
            d = re.search(r"distance\s*=\s*(-?\d+(?:\.\d+)?)", line)
            rows.append(dict(names=names, q=(float(m.group(1)), _assumption_guard_half(m.group(1))),
                             d=(float(d.group(1)), _assumption_guard_half(d.group(1))) if d else None))
    return rows


def fallback_replaced(question, tool_texts_, original, revised):
    clause = _fallback_clause(question)
    if not clause:
        return None
    quantity, v, sentence = clause
    rows = _fallback_rows(quantity, tool_texts_)
    if not any(any(n.lower() in (original or "").lower() for n in r["names"]) for r in rows):
        return None
    printed = [r["q"] for r in rows]
    asked = question.split("Question:", 1)[1] if "Question:" in (question or "") else (question or "")
    own = _fallback_question_times(asked)
    agree = _assumption_guard_agree
    stated = [t for t in _fallback_times(original) if not any(agree(t, x) for x in own)]
    if any(not any(agree(t, x) for x in printed) for t in stated) or not v:
        return None
    revised_times = [t for t in _fallback_times(revised) if not any(agree(t, x) for x in own)]
    fallback = [t for t in revised_times if not any(agree(t, x) for x in printed)
                and any(r["d"] is not None and agree(t, (r["d"][0] / v, r["d"][1] / v)) for r in rows)]
    limits = [(x[0] * v, 0.0) for x in own]
    told = _assumption_guard_distances(asked)
    distances = [(float(m.group(1).replace(",", "")), _assumption_guard_half(m.group(1))) for m in
                 re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*(?:m|meters?|metres?)\b", revised or "")]
    distances = [d for d in distances if not any(agree(d, x) for x in told)]
    at_limit = [d for d in distances if any(agree(d, x) for x in limits)]
    if fallback or at_limit:
        m = FALLBACK_CLAUSE.search(question)
        start = max(question.rfind(c, 0, m.start()) for c in ".?!") + 1
        ends = [i for i in (question.find(c, m.end()) for c in ".?!") if i >= 0]
        return dict(quantity=quantity, clause=" ".join(question[start:min(ends) if ends else len(question)].split()))
    return None


_FILL_NULL_EMPTY = lambda v: v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a"))
_FILL_NULL_NUM = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)


def _fill_null_leaves(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _fill_null_leaves(v)
    elif isinstance(x, list):
        for v in x:
            yield from _fill_null_leaves(v)
    elif _FILL_NULL_NUM(x):
        yield float(x)


def _fill_null_numbers(text):
    text = str(text)
    try:
        return list(_fill_null_leaves(json.loads(text[:text.rindex("}") + 1] if text.lstrip().startswith("{") else text)))
    except Exception:
        m = re.match(r"\s*(\{.*?\})\s*(Note:|\[Answer check|$)", text, re.S)
        if m:
            try:
                return list(_fill_null_leaves(json.loads(m.group(1))))
            except Exception:
                pass
    return [float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text)]


def _fill_null_close(a, b):
    return abs(a - b) <= max(1e-6, 1e-4 * max(abs(a), abs(b)))


def _fill_null_same(a, b):
    if _FILL_NULL_NUM(a) and _FILL_NULL_NUM(b):
        return _fill_null_close(float(a), float(b))
    return a == b


FILL_NULL_ARITHMETIC = ("calc.",)


def _fill_null_measured(value, calls, texts, context):
    given = [float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", context)]
    given += [x * x for x in given]
    if not isinstance(value, str) and not _FILL_NULL_NUM(value):
        return False
    for i, ((name, params), text) in enumerate(zip(calls, texts)):
        if name in ("Terminate", None):
            continue
        if isinstance(value, str):
            if value in text:
                return True
            continue
        if not any(_fill_null_close(float(value), x) for x in _fill_null_numbers(text)):
            continue
        if not str(name or "").startswith(FILL_NULL_ARITHMETIC):
            return True
        earlier = [x for t in texts[:i] for x in _fill_null_numbers(t)] + given
        inputs = [float(v) for v in (params or {}).values() if _FILL_NULL_NUM(v)]
        if all(any(_fill_null_close(a, x) for x in earlier) for a in inputs):
            return True
    return False


def _fill_null_defined(key, context):
    line = re.search(r'"' + re.escape(key) + r'"\s*:[^\n]*', context)
    if line and re.search(r"\bnull\b|\bnone\b", line.group(0), re.I):
        return True
    return bool(re.search(re.escape(key) + r"[^.\n]{0,60}\bnull (if|when)\b", context, re.I))


def fill_null_values(record, original, revised):
    from .recovery_agent import _answer_object
    a, b = _answer_object(original), _answer_object(revised)
    if not isinstance(a, dict) or not isinstance(b, dict):
        return []
    if [k for k, v in a.items() if not _FILL_NULL_EMPTY(v) and _FILL_NULL_EMPTY(b.get(k))]:
        return []
    filled = [k for k, v in a.items() if _FILL_NULL_EMPTY(v) and not _FILL_NULL_EMPTY(b.get(k))]
    if not filled or [k for k, v in a.items() if not _FILL_NULL_EMPTY(v) and not _fill_null_same(v, b.get(k))]:
        return []
    meta = record.get("meta_data") or {}
    context = str(meta.get("model_input") or "") + "\n" + str(meta.get("text") or "")
    calls, texts = tool_calls(record), tool_texts(record)
    for k in filled:
        values = [b[k]] if not isinstance(b[k], (dict, list)) else list(b[k].values() if isinstance(b[k], dict) else b[k])
        if not all(_fill_null_measured(v, calls, texts, context) for v in values) or _fill_null_defined(k, context):
            return []
    return filled


SOLVER_OPEN = re.compile(r"(Image\.open|cv2\.imread|plt\.imread|imageio\.\w*read|skimage\.io\.imread|rasterio\.open|open)\s*\(\s*"
                      r"[rbf]?['\"]([^'\"]+)['\"]", re.I)
SOLVER_LOAD_ERROR = re.compile(r"Image not found|No such file|not found|Error loading|cannot identify|FileNotFound|Errno 2|"
                            r"could not (?:open|read|load)", re.I)


def solver_no_images(item, tool, params, text):
    from . import tool_roles
    if tool not in tool_roles.tools("solver"):
        return None
    meta = getattr(item, "meta_data", None) or {}
    context = json.dumps(meta.get("images") or [])
    code, text = str((params or {}).get("command") or ""), str(text or "")
    for m in SOLVER_OPEN.finditer(code):
        path = m.group(2)
        if not (re.match(r"img_\d+$", path) or re.search(r"\.(jpe?g|png|tiff?|bmp)$", path, re.I)):
            continue
        if "/" in path and path in context:
            continue
        if SOLVER_LOAD_ERROR.search(text[:300]):
            return (f"{tool} opened '{path}' and returned a load error ('{text[:80].strip()}'): it receives only its "
                    "command, not the input images; image keys and file names of the input context are not files it can "
                    "open, so measure image content with the image tools")
        return None
    if re.search(r"(Image\.open|cv2\.imread|plt\.imread|imread|rasterio\.open)\s*\(\s*[A-Za-z_]", code) and \
            (SOLVER_LOAD_ERROR.search(text[:300]) or "Image not found" in text):
        return (f"{tool} opened an image from a computed path and returned a load error ('{text[:80].strip()}'): it "
                "receives only its command, not the input images, so measure image content with the image tools")
    return None


INDEX_REVERSE = re.compile(r"\b(?:from|starting (?:in|from)|baseline (?:of|in|is)?|relative to|compared (?:to|with))\s+(?:the\s+)?"
                         r"(?:\w+\s+)?(\d{4})\b[^.?]{0,60}?\b(?:back to|to|until|versus|vs\.?)\s+(?:\w+\s+)?(\d{4})"
                         r"|\bminus\b|\breverse\b", re.I)


def _index_reverse_asked(question):
    for m in INDEX_REVERSE.finditer(question or ""):
        if m.group(0).lower().strip() in ("minus", "reverse"):
            return True
        if m.group(1) and m.group(2) and int(m.group(1)) > int(m.group(2)):
            return True
    return False


def index_change_order(item, tool, params, text):
    if tool != "ComputeIndexChange" or not isinstance(params, dict):
        return None
    dates = {}
    for cfg, resp in zip(getattr(item, "tool_cfg", None) or [], getattr(item, "tool_response", None) or []):
        cfg = cfg[0] if isinstance(cfg, list) and cfg else cfg
        if not isinstance(cfg, dict) or cfg.get("API_name") != "AddIndexLayer":
            continue
        if isinstance(resp, dict) and resp.get("error_code"):
            continue
        p = _parsed(cfg.get("API_params") or {})
        try:
            dates[p.get("layer_name")] = (int(p.get("year")), int(p.get("month") or 0))
        except (TypeError, ValueError, AttributeError):
            continue
    a, b = dates.get(params.get("layer1_name")), dates.get(params.get("layer2_name"))
    question = str((getattr(item, "meta_data", None) or {}).get("text") or "")
    if not a or not b or a <= b or _index_reverse_asked(question):
        return None
    when = lambda d: f"{d[0]}-{d[1]:02d}" if d[1] else f"{d[0]}"
    return (f"ComputeIndexChange computes layer2 - layer1 and its classes assume layer1 is the baseline (earlier date); "
            f"here layer1 = {params.get('layer1_name')} ({when(a)}) is later than layer2 = {params.get('layer2_name')} "
            f"({when(b)}). Call it again with the layers swapped, unless the question names the later date as the "
            f"baseline or asks for the reverse difference.")


SEARCH_LAYER_LINE = re.compile(r"-\s*([A-Za-z0-9_.]+)\s*:\s*vector layer[^\n]*?path\s+(\S+)")


def _search_stem(path):
    return re.sub(r"\.(shp|geojson|gpkg)$", "", str(path).split("/")[-1].lower())


def zero_result_search(item, tool, params, text):
    out = _json_head(text)
    if not isinstance(out, dict) or not isinstance(params, dict):
        return None
    searched = None
    if tool == "poi.search_by_name" and out.get("total_found") == 0:
        searched = params.get("geojson_path") or params.get("vector_path")
    elif tool == "poi.to_vector" and params.get("name") and out.get("count") == 0:
        searched = params.get("geojson_path")
    elif tool in ("vec.filter_by_attribute", "poi.filter_by_attribute") and out.get("total_filtered") == 0 and \
            out.get("total_input"):
        searched = params.get("vector_path") or params.get("geojson_path") or ("<data>" if params.get("data") else None)
    if not searched:
        return None
    meta = getattr(item, "meta_data", None) or {}
    layers = {m.group(2): m.group(1) for m in
              SEARCH_LAYER_LINE.finditer(str(meta.get("model_input") or "") + "\n" + str(meta.get("text") or ""))}
    if not layers:
        return None
    if searched == "<data>":
        layer = next(iter(layers)) if len(layers) == 1 else None
    elif searched in layers:
        layer = searched
    else:
        stem = _search_stem(searched)
        layer = next((p for p in layers if stem == _search_stem(p)
                      or re.search(r"(^|_)" + re.escape(_search_stem(p)) + r"(\.|_|$)", stem)), None)
    if not layer:
        return None
    from .reviewer_triggers import question_body
    body = question_body(str(meta.get("text") or "")).lower()
    base, stem, key = layer.split("/")[-1].lower(), _search_stem(layer), layers[layer].lower().split(".")[-1]
    if base in body or re.search(r"\b" + re.escape(key) + r"s?\b", body) or \
            re.search(r"\b" + re.escape(stem) + r"\b\s+(layer|file|shapefile|dataset|data)\b", body):
        return None
    return (f"The search of {layer.split('/')[-1]} found 0 features. Search the other listed layers by name and by their "
            "`types` attribute before concluding absence; a match in another layer counts only if its `types` (class) "
            "is the asked kind.")


CRS_OVERLAYS = {"vec.intersect": ("vector_a_path", "vector_b_path"), "vec.clip": ("vector_path", "clip_path")}


def _crs_layer(path):
    import struct
    try:
        if path.endswith(".shp"):
            with open(path, "rb") as f:
                head = f.read(100)
            return os.path.exists(path[:-4] + ".prj"), struct.unpack("<4d", head[36:68])
        with open(path) as f:
            data = json.load(f)
        xs, ys = [], []

        def walk(c):
            if isinstance(c, list) and c and isinstance(c[0], (int, float)):
                xs.append(c[0])
                ys.append(c[1])
            elif isinstance(c, list):
                for e in c:
                    walk(e)
        for feature in data.get("features", []) or []:
            walk(((feature or {}).get("geometry") or {}).get("coordinates"))
        return "crs" in data, ((min(xs), min(ys), max(xs), max(ys)) if xs else None)
    except Exception:
        return None


def crs_mismatch_overlay(item, tool, params, text):
    if tool not in CRS_OVERLAYS or not isinstance(params, dict):
        return None
    out = _json_head(text)
    if not isinstance(out, dict) or not any(out.get(k) == 0 for k in ("intersection_count", "output_count", "count",
                                                                        "total_filtered", "inside_count")):
        return None
    pa, pb = (params.get(k) for k in CRS_OVERLAYS[tool])
    if not (isinstance(pa, str) and isinstance(pb, str)):
        return None
    ia, ib = _crs_layer(pa), _crs_layer(pb)
    if not ia or not ib or ia[0] == ib[0] or not ia[1] or not ib[1]:
        return None
    a, b = ia[1], ib[1]
    if not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]):
        return None
    with_crs, without = (pa, pb) if ia[0] else (pb, pa)
    return (f"{os.path.basename(with_crs)} has a CRS and {os.path.basename(without)} has none (pixel space); the tool does "
            "not reproject between them, so the empty overlay is not evidence of absence")


def rule_call_findings(item, tool, params, text):
    out = []
    for name, fn in RULE_CALL_CHECKS:
        try:
            found = fn(item, tool, params, text)
        except Exception:
            found = None
        if found:
            out.append((name, found))
    return out


LAYER_COUNT_RELATION = re.compile(r"overlap|intersect|inside|within|\bhit\b|flooded|affected|damaged|covered|submerged", re.I)
LAYER_COUNT_COMPLEMENT = re.compile(r"\btotal\b|\ball\b|\bnot\b|outside|(^|_|\s)un[a-z]+|remaining|(^|_|\s)non|\bdry\b|_dry_|^dry_",
                            re.I)
LAYER_COUNT_WORDS = re.compile(r"how many|number of|\bcount", re.I)


def _layer_count_items(record, data, question):
    if not isinstance(data, dict):
        return []
    from . import tool_roles
    from .reviewer_triggers import question_body
    overlay = set(tool_roles.tools("intersect"))
    results = []
    for position, ((name, params), text) in enumerate(zip(tool_calls(record), tool_texts(record))):
        if name in overlay:
            out = _json_head(text)
            if isinstance(out, dict) and "intersecting_a_count" in out:
                params = _parsed(params) if not isinstance(params, dict) else params
                files = {"a": str((params or {}).get("vector_a_path", "")).split("/")[-1].lower(),
                         "b": str((params or {}).get("vector_b_path", "")).split("/")[-1].lower()}
                results.append((files, out, position))
    if not results:
        return []
    sentences = re.split(r"(?<=[.?!])\s+|\n", question_body(str(question or "")))
    found = []
    for k, v in data.items():
        if not k.endswith("_count") or not _num(v):
            continue
        tokens = [x for x in k[:-len("_count")].split("_") if len(x) >= 3]
        layers = []
        for files, out, position in results:
            noun = None
            for token in tokens:
                sides = [s for s in ("a", "b") if token.rstrip("s") in files[s]]
                if len(sides) == 1:
                    noun = (token, sides[0])
                    break
                if len(sides) == 2:
                    break
            if noun:
                layers.append((noun, out, position))
        if not layers:
            continue
        defining = [s for s in sentences if LAYER_COUNT_WORDS.search(s) and any(t.rstrip("s") in s.lower() for t in tokens)]
        if not LAYER_COUNT_RELATION.search(k + " " + " ".join(defining)):
            continue
        if LAYER_COUNT_COMPLEMENT.search(k) or any(LAYER_COUNT_COMPLEMENT.search(s) for s in defining):
            continue
        counts = [out["intersecting_%s_count" % noun[1]] for noun, out, _ in layers]
        if any(_num(c) and abs(float(v) - float(c)) < 1e-9 for c in counts):
            continue
        if any(_num(data[kk]) and kk != k and float(data[kk]) == float(counts[-1]) for kk in data if _num(counts[-1])):
            continue
        (token, side), out, position = layers[-1]
        found.append(dict(key=k, value=v, token=token, side=side, out=out, call=position))
    return found


def layer_count_facts(record, data, question):
    return [f"{i['key']} = {i['value']:g}, but the overlay counts {i['out']['intersecting_%s_count' % i['side']]} "
            f"{i['token']} features (intersection_count counts pieces; an area is not a count)"
            for i in _layer_count_items(record, data, question)]


def layer_count_hard(record, data, question):
    texts = tool_texts(record)
    found = []
    for item in _layer_count_items(record, data, question):
        if item["token"] != item["key"].split("_")[0]:
            continue
        value = float(item["value"])
        later = " ".join(texts[item["call"] + 1:])
        if any(abs(float(x) - value) < 1e-9 for x in NUM.findall(later)):
            continue
        side, out = item["side"], item["out"]
        count = out["intersecting_%s_count" % side]
        if not _num(count):
            continue
        which = "first" if side == "a" else "second"
        found.append(dict(
            key=item["key"], value=item["value"], count=count,
            evidence=f"{item['key']} = {item['value']:g}, but the overlay counts {count:g} {item['token']} features",
            note=(f"{item['key']} = {item['value']:g} is not a number of {item['token']} features. The overlay reports "
                  f"intersecting_{side}_count = {count:g}, the number of features of its {which} input that intersect the "
                  "other one (intersection_count counts intersection pieces; an area is not a count); the answer reports "
                  f"{item['key']} = {count:g}.")))
    return found


def layer_count_set(answer, key, count):
    text = str(answer or "")
    value = str(int(count)) if float(count) == int(count) else repr(float(count))
    pattern = re.compile(r'("' + re.escape(key) + r'"\s*:\s*)(?:null|-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)')
    new, n = pattern.subn(lambda m: m.group(1) + value, text, count=1)
    return new if n else text


PREMISE_GUARD_SHORTFALL = re.compile(
    r"\b(only (?:one|1|a single)\b[^.!?]*?\b(?:detected|found|identified|confirmed|visible)|"
    r"no \w+(?: \w+)? (?:were|was|are|is) (?:identified|detected|found|confirmed|present|visible)|"
    r"there (?:are|is) no\b|"
    r"(?:cannot|could not|can ?not) be (?:determined|compared|computed|measured)|"
    r"not possible to (?:determine|compare|compute|measure)|(?:cannot|could not) (?:determine|compare|compute|measure)|"
    r"do(?:es)? not exist|premise)", re.I)
PREMISE_GUARD_VALUE = re.compile(r"\d|\b(?:yes|no)\b", re.I)
PREMISE_GUARD_FUNCTION_WORDS = {"the", "and", "are", "for", "from", "image", "picture", "scene", "that", "this", "with"}
PREMISE_GUARD_LOG = ("premise_guard: the question states how many of these objects it is about; a revision that "
                     "concludes they are absent or that the value cannot be determined, while the original measured a "
                     "value, is not accepted.")


def _premise_guard_lead(text, n=2):
    parts = re.split(r"(?<=[.!?])\s+", str(text or "").strip())
    return " ".join(parts if n is None else parts[:n])


def _premise_guard_nouns(phrase):
    out = set()
    for word in re.findall(r"[a-z-]+", str(phrase or "").lower()):
        if len(word) >= 3 and word not in PREMISE_GUARD_FUNCTION_WORDS:
            out.add(re.sub(r"(?:es|s)$", "", word) or word)
    return out


def premise_kept(record, original, revised):
    if not original or not revised:
        return None
    from . import tool_roles
    from .reviewer_triggers import EXISTENCE_QUESTION, MEASURE, NAMED
    text = str((record.get("meta_data") or {}).get("text") or "")
    question = (text.split("Question:", 1)[1] if "Question:" in text else text).strip()
    m = NAMED.search(question)
    if not m or MEASURE.search(m.group(0)) or EXISTENCE_QUESTION.search(question):
        return None
    nouns = _premise_guard_nouns(m.group(2))
    tools = {t for role in ("detector", "class_detector", "counter") for t in tool_roles.tools(role)}
    if not nouns or not any(name in tools for name, _ in tool_calls(record)):
        return None
    original, revised = str(original), str(revised)
    if PREMISE_GUARD_SHORTFALL.search(original) or not PREMISE_GUARD_VALUE.search(original):
        return None
    lead = _premise_guard_lead(revised, n=None)
    for s in PREMISE_GUARD_SHORTFALL.finditer(lead):
        span = s.group(0) + " " + " ".join(lead[s.end():].split()[:3])
        if "premise" in s.group(0).lower() or any(re.search(r"\b" + re.escape(n), span, re.I) for n in nouns):
            return PREMISE_GUARD_LOG
    return None


EMPTY_RESULT_COUNT_KEY = re.compile(r"count|total|number|^n_|^num_|pixels?$|polygons?$|features?$|objects?$", re.I)
EMPTY_RESULT_NONE_TEXT = re.compile(r"\bno (?:objects?|detections?|pixels?|features?|polygons?)\b", re.I)
EMPTY_RESULT_MASK_TOOL = re.compile(r"\b(?:threshold|subtract|differen|band (?:math|arithmetic|ratio)|"
                                    r"normali[sz]ed difference)", re.I)
EMPTY_RESULT_ASKS = re.compile(r"(?i:\b(?:threshold\w*|index|indices|bands?|normali[sz]ed difference)\b)|"
                               r"\b(?:[A-Z]{1,3}(?:VI|WI|BI|SI|MI)|d?NBR)\b")
EMPTY_RESULT_KEY_LINE = re.compile(r"^\s*-\s*\"[^\"\n]+\"\s*:.*$", re.M)
EMPTY_RESULT_ROLE_WORDS = {"pre": ("pre", "before", "baseline"), "post": ("post", "after")}


def _empty_result_guard_tools():
    from . import tool_roles, tool_schemas
    names = tool_roles.catalogue()
    free, masks = set(), set()
    for schema in tool_schemas.TOOL_SCHEMAS:
        function = schema.get("function") or {}
        name, text = function.get("name"), str(function.get("description") or "")
        props = (function.get("parameters") or {}).get("properties") or {}
        if name not in names or not props:
            continue
        if (all(k.endswith(("_path", "_paths")) for k in props) and any("image" in k for k in props)
                and re.search(r"\b(?:segment|detect|mask)", text, re.I)):
            free.add(name)
        elif EMPTY_RESULT_MASK_TOOL.search(text):
            masks.add(name)
    return free, masks


def _empty_result_guard_paths(value, depth=0):
    if depth > 4:
        return set()
    if isinstance(value, str):
        return {value} if FILE.search(value.strip()) else set()
    if isinstance(value, dict):
        return set().union(*[_empty_result_guard_paths(v, depth + 1) for v in value.values()]) if value else set()
    if isinstance(value, list):
        return set().union(*[_empty_result_guard_paths(v, depth + 1) for v in value[:200]]) if value else set()
    return set()


def _empty_result_guard_inputs(params):
    if not isinstance(params, dict):
        return frozenset()
    return frozenset(p for k, v in params.items() if not OUT_ARG.search(str(k)) for p in _empty_result_guard_paths(v))


def _empty_result_guard_empty(text):
    data = _json_head(text)
    if data is None:
        return bool(EMPTY_RESULT_NONE_TEXT.search(str(text or "")))
    counts = []

    def walk(x, key, depth):
        if depth > 3:
            return
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, key if str(k).isdigit() else str(k), depth + 1)
        elif isinstance(x, (int, float)) and not isinstance(x, bool) and EMPTY_RESULT_COUNT_KEY.search(key or ""):
            counts.append(x)
    walk(data, "", 0)
    return bool(counts) and all(c == 0 for c in counts)


def _empty_result_guard_zero(answer):
    try:
        data = json.loads(str(answer or ""))
    except ValueError:
        data = None
    if isinstance(data, (dict, list)):
        leaves = _fill_null_leaves(data)
        return any(x == 0 for x in leaves)
    return bool(re.search(r"(?<![\w.])0+(?:\.0+)?(?![\w.])|\b(?:none|zero)\b|\bno \w+", str(answer or ""), re.I))


def empty_result_kept(record, at, original, revised):
    if at is None or not original or not revised:
        return None
    try:
        at = int(at)
    except (TypeError, ValueError):
        return None
    free, masks = _empty_result_guard_tools()
    if not free:
        return None
    calls = [(name, params, text) for (name, params), text in zip(tool_calls(record), tool_texts(record))]
    before, after = calls[:at], calls[at:]
    empty, used = {}, {}
    for i, (name, params, text) in enumerate(before):
        if name not in free:
            continue
        used.setdefault(name, set()).add(_empty_result_guard_inputs(params))
        produced, nothing = _empty_result_guard_paths(_json_head(text)), _empty_result_guard_empty(text)
        for name2, params2, text2 in before[i + 1:]:
            inputs2 = _empty_result_guard_inputs(params2)
            if produced and inputs2 and inputs2 <= produced:
                nothing = nothing or _empty_result_guard_empty(text2)
                produced |= _empty_result_guard_paths(_json_head(text2))
        if nothing:
            empty.setdefault(name, _empty_result_guard_inputs(params))
    if not empty or not _empty_result_guard_zero(original):
        return None
    meta = record.get("meta_data") or {}
    context = str(meta.get("model_input") or "") + "\n" + str(meta.get("text") or "")
    listed = {p: k for k, p in re.findall(r"^\s*-\s*([\w-]+):[^\n]*?\bpath\s+(\S+)", context, re.M)}
    folders = re.findall(r"^\s*-\s*data folder:\s*(\S+)", context, re.M | re.I)
    raw = lambda path: path in listed or any(f in path for f in folders)
    how = None
    for name, params, text in after:
        inputs = _empty_result_guard_inputs(params)
        if name in masks and any(raw(p) for p in inputs):
            how = f"a mask built by {name} from an input image"
        elif name in empty and inputs and inputs not in used.get(name, set()):
            how = f"{name} run on another input image ({', '.join(sorted(os.path.basename(p) for p in inputs))})"
        if how:
            break
    if not how:
        return None
    text = str(meta.get("text") or "")
    body = EMPTY_RESULT_KEY_LINE.sub("", text.split("Question:", 1)[1] if "Question:" in text else text)
    if EMPTY_RESULT_ASKS.search(body):
        return None
    first = {p for inputs in used.values() for paths in inputs for p in paths}
    for path, key in listed.items():
        if path in first:
            continue
        token = key.lower().split("_")[0]
        words = EMPTY_RESULT_ROLE_WORDS.get(token, (token,)) + (os.path.splitext(os.path.basename(path))[0].lower(),)
        if any(re.search(r"\b" + re.escape(w) + r"\b", body, re.I) for w in words if len(w) >= 3):
            return None
    tool = sorted(empty)[0]
    return (f"empty_result_guard: before the repair {tool}, whose arguments are only image paths, found no objects and "
            f"the original answer reports that result, which is the tool's measurement of the image the question is "
            f"about; the revision rests on {how}, which the question does not ask for.")


_OVERLAY_ORDER_SHAPE = {3: "line", 13: "line", 23: "line", 5: "polygon", 15: "polygon", 25: "polygon"}


def _overlay_order_geometry(item, path):
    import struct
    if not isinstance(path, str) or not path:
        return None
    try:
        if path.endswith(".shp"):
            with open(path, "rb") as f:
                return _OVERLAY_ORDER_SHAPE.get(struct.unpack("<i", f.read(36)[32:36])[0])
        with open(path) as f:
            data = json.load(f)
        kinds = {str(((ft or {}).get("geometry") or {}).get("type") or "") for ft in (data.get("features") or [])[:500]}
        kinds.discard("")
        if kinds and kinds <= {"Polygon", "MultiPolygon"}:
            return "polygon"
        if kinds and kinds <= {"LineString", "MultiLineString"}:
            return "line"
        if kinds:
            return None
    except Exception:
        pass
    from . import tool_roles
    get = item.get if isinstance(item, dict) else (lambda key: getattr(item, key, None))
    for cfg, resp in zip(get("tool_cfg") or [], get("tool_response") or []):
        cfg = cfg[0] if isinstance(cfg, list) and cfg else cfg
        if not isinstance(cfg, dict) or not cfg.get("API_name"):
            continue
        name, params = cfg.get("API_name"), cfg.get("API_params") or {}
        text = (resp.get("full_text") or resp.get("text")) if isinstance(resp, dict) else resp
        out = _json_head(text)
        if not isinstance(out, dict) or path not in [v for v in out.values() if isinstance(v, str)]:
            continue
        if name in tool_roles.tools("centerline"):
            return "line"
        params = _parsed(params) if not isinstance(params, dict) else params
        if name in tool_roles.tools("buffer") or any(isinstance(v, str) and re.search(r"\.(png|tif|tiff)$", v)
                                                     for v in (params or {}).values()):
            return "polygon"
    return None


def overlay_geometry_order(item, tool, params, text):
    from . import tool_roles
    if tool not in tool_roles.tools("intersect") or not isinstance(params, dict):
        return None
    out = _json_head(text)
    if not isinstance(out, dict) or out.get("intersection_count") != 0:
        return None
    first, second = params.get("vector_a_path"), params.get("vector_b_path")
    if _overlay_order_geometry(item, first) != "polygon" or _overlay_order_geometry(item, second) != "line":
        return None
    return (f"the overlay returned 0 pieces, but it keeps only results of its first input's geometry type (geopandas "
            f"overlay with keep_geom_type=True): with the polygons of {os.path.basename(str(first))} as vector_a, the line "
            f"pieces of {os.path.basename(str(second))} are dropped. Run it again with the line layer as vector_a and the "
            "polygon layer as vector_b.")


RULE_CALL_CHECKS = (("solver_no_images", solver_no_images), ("index_change_order", index_change_order),
                    ("zero_result_search", zero_result_search), ("crs_mismatch_overlay", crs_mismatch_overlay),
                    ("overlay_geometry_order", overlay_geometry_order))


FILE_EXT = re.compile(r"\.(tif|tiff|png|jpg|jpeg|gpkg|geojson|shp|json|csv|nc|hdf|h5)$", re.I)
NUMBER_TOKEN = re.compile(r"(?<![\w.])[-+−]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?")
TEXT_ERROR = re.compile(r'^\s*\[?"?\s*(?:error\b|failed\b|exception\b|traceback\b)', re.I)


def parse_maybe(v):
    if isinstance(v, str):
        t = v.strip()
        if t[:1] in "[{":
            for f in (json.loads, ast.literal_eval):
                try:
                    return f(t)
                except Exception:
                    pass
    return v


def numbers(text):
    out = []
    for m in NUMBER_TOKEN.finditer(str(text or "")):
        s = m.group(0).replace(",", "").replace("−", "-")
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def walk_strings(v):
    v = parse_maybe(v)
    if isinstance(v, str):
        yield v
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from walk_strings(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from walk_strings(x)


def schema_fn(schemas, name):
    return ((schemas.get(name) or {}).get("function") or {})


def description(schemas, name):
    return str(schema_fn(schemas, name).get("description") or "")


def properties(schemas, name):
    return ((schema_fn(schemas, name).get("parameters") or {}).get("properties") or {})


def options_of(question):
    opts = {}
    for m in re.finditer(r"(?m)^\s*([A-F])[.)]\s*(.+?)(?=^\s*[A-F][.)]\s|^Answer with|\Z)", question or "", re.S):
        opts[m.group(1)] = m.group(2).strip()
    return opts if len(opts) >= 2 and "A" in opts and "B" in opts else {}


def stem_of(question):
    from .reviewer_triggers import question_body
    return question_body(re.split(r"(?m)^\s*A[.)]\s", question or "")[0])


def norm(x):
    q = (x.get("meta_data") or {}).get("text") or ""
    calls, answers = [], []
    mods = x.get("model_response") or []
    for i, (cfg, resp) in enumerate(zip(x.get("tool_cfg") or [], x.get("tool_response") or [])):
        cs = cfg if isinstance(cfg, list) else [cfg]
        if not cs or not isinstance(cs[0], dict) or "API_name" not in cs[0]:
            continue
        name = cs[0]["API_name"]
        params = parse_maybe(cs[0].get("API_params") or {})
        if not isinstance(params, dict):
            params = {}
        if name == "Terminate":
            answers.append(dict(index=i, ans=str(params.get("ans") or "")))
            continue
        if isinstance(resp, dict) and resp.get("recovery_feedback"):
            continue
        text = resp.get("text") if isinstance(resp, dict) else str(resp or "")
        code = resp.get("error_code") if isinstance(resp, dict) else 0
        err = bool(code) or bool(TEXT_ERROR.search(str(text or ""))) or '"status":"error"' in str(text or "").replace(" ", "")
        calls.append(dict(index=i, name=name, params=params, text=str(text or ""), error=err))
    thoughts = []
    for m in mods:
        try:
            turn = json.loads(m)
        except Exception:
            continue
        for a in turn.get("actions") or []:
            if a.get("name") == "Terminate":
                thoughts.append(dict(thought=str(turn.get("thought") or ""), ans=str((a.get("arguments") or {}).get("ans") or "")))
    rec = x.get("recovery") or {}
    return dict(question=q, stem=stem_of(q), options=options_of(q), calls=calls, answers=answers, thoughts=thoughts,
                final=str(x.get("final_answer") or ""), events=rec.get("events") or [], recovery=rec, raw=x)


def listing(run):
    for c in run["calls"]:
        if c["error"]:
            continue
        v = parse_maybe(c["text"].strip())
        if isinstance(v, list) and v and all(isinstance(s, str) for s in v) and sum(bool(FILE_EXT.search(s)) for s in v) >= 0.8 * len(v):
            d = next((s for s in walk_strings(c["params"]) if not FILE_EXT.search(s)), None)
            return d, [PurePosixPath(s).name for s in v]
    return None, []


INVENTED_ARGUMENT_NOTE = ("{tool} was called with {arg} = {value}, which is neither stated in the question nor taken from an earlier tool "
           "output, and differs from the tool's default ({default}). Use the value the question states, or the tool's "
           "default when the question states none, and repeat the call.")
THRESHOLD_ARG = re.compile(r"thresh|cutoff|cut_off", re.I)


NAME_DIGITS = re.compile(r"\[\d+\](?=\s)|(?<=[A-Za-z_])\d+(?:\.\d+)?|\d+(?:\.\d+)?(?=[A-Za-z_])")


def _known_numbers(run, upto_index):
    strip = lambda t: NAME_DIGITS.sub(" ", str(t or ""))
    vals = numbers(strip(run["stem"]))
    pct = [v / 100 for v in vals] + [v * 100 for v in vals]
    out = []
    for c in run["calls"]:
        if c["index"] >= upto_index:
            break
        out += numbers(strip(c["text"][:20000]))
    return vals + pct, out


def _invented_argument(run, schemas, only_threshold):
    for c in run["calls"]:
        props = properties(schemas, c["name"])
        for arg, val in c["params"].items():
            spec = props.get(arg)
            if not isinstance(spec, dict) or "default" not in spec or spec.get("default") is None:
                continue
            dflt = spec["default"]
            if isinstance(dflt, bool) or not isinstance(dflt, (int, float)):
                continue
            v = parse_maybe(val)
            if isinstance(v, str):
                try:
                    v = float(v)
                except ValueError:
                    continue
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            if abs(v - dflt) <= 1e-9 * max(1, abs(dflt)):
                continue
            if only_threshold and not THRESHOLD_ARG.search(arg):
                continue
            if v == 0:
                continue
            q, outs = _known_numbers(run, c["index"])
            known = q + outs
            mult = q[:40] + [1 + k / 100 for k in numbers(run["stem"])] + [1 - k / 100 for k in numbers(run["stem"]) if k < 100]
            derived = [o * k for o in outs[:2000] for k in mult] + [o / k for o in outs[:2000] for k in mult if k]
            if any(abs(v - k) <= max(1e-9, 0.005 * abs(v)) for k in known + derived):
                continue
            return dict(evidence=f"{c['name']}.{arg}={v} (default {dflt})",
                        note=INVENTED_ARGUMENT_NOTE.format(tool=c["name"], arg=arg, value=v, default=dflt))
    return None


def invented_default_threshold(run, schemas):
    return _invented_argument(run, schemas, True)


def last_value(run):
    for c in reversed(run["calls"]):
        if c["error"]:
            continue
        v = parse_maybe(c["text"].strip())
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        if isinstance(v, list) and len(v) == 1 and isinstance(v[0], (int, float)):
            return float(v[0])
        if isinstance(v, str):
            try:
                return float(v)
            except ValueError:
                pass
        return None
    return None


COUNT_Q = re.compile(r"\bhow many\b|\bnumber of\b|\bcount\b", re.I)


ACR = re.compile(r"\b([A-Z][A-Z0-9]{1,5})\b")
FULL = re.compile(r"([A-Z][a-z]+(?:[ -][A-Z][a-z]+){1,4})\s*\(([A-Z][A-Z0-9]{1,5})\)")
INPUT_WORDS = {"NIR", "SWIR", "TIR", "MODIS", "RGB", "BT", "GSD", "TOA", "ID", "UTM", "CRS", "PNG", "TIF", "JPG", "SAR", "DEM"}


def producers(schemas):
    out = {}
    for n in schemas:
        props = properties(schemas, n)
        if not any(re.search(r"^output|out_path|save", p, re.I) for p in props):
            continue
        d = description(schemas, n).replace("Description:", "").strip()
        first = re.split(r"\bParameters\b|\bRequires\b|\. ", d)[0]
        first = re.split(r"\s(?:from|using|with|based on)\s", first)[0]
        terms = set()
        for full, acr in FULL.findall(first):
            terms.add(acr)
            words = full.split()
            if words[0].lower() in ("estimate", "compute", "calculate"):
                words = words[1:]
            if len(words) >= 2:
                terms.add(" ".join(words).lower()); terms.add(" ".join(words[-2:]).lower())
        for a in ACR.findall(first):
            if a not in INPUT_WORDS:
                terms.add(a)
        for t in terms:
            out.setdefault(t, set()).add(n)
    return out


def invented_threshold_call(x, schemas):
    run = norm(x)
    if not run["calls"]:
        return None
    last = run["calls"][-1]
    found = invented_default_threshold(dict(run, calls=run["calls"]), schemas)
    if found and found["evidence"].startswith(f"{last['name']}."):
        return found
    return None


READING_NAMES_PHRASE = re.compile(r"\bthe ((?:[a-z-]+ ){0,2}[a-z-]+) (?:inside|in|within|outlined in|enclosed by|framed by) "
                                  r"the red (?:box|outline|rectangle)", re.I)
READING_NAMES_BOX = re.compile(r"\((-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)\)")
READING_NAMES_GENERIC = {"object", "target", "area", "region", "feature", "item", "thing", "structure", "element", "shape",
                         "patch", "one"}
READING_NAMES_OTHER_CLASS_NOTE = (
    "<<tool:region_reader>> describes the object in counted box {box} as '{phrase}'. Count only boxes whose reading "
    "shows a {x}; decide for each box whose reading names another object, and say which boxes you left out.")


def _reading_names_other_class_sing(word):
    w = str(word or "").lower()
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    return w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w


def _reading_names_other_class_same(a, b):
    area = lambda x: max(0.0, x[2] - x[0]) * max(0.0, x[3] - x[1])
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min(area(a), area(b))
    return small > 0 and (inter / (area(a) + area(b) - inter) >= 0.5 or inter >= 0.7 * small)


def reading_names_other_class(run, schemas):
    if not COUNT_Q.search(run["question"] or ""):
        return None
    detectors = set(_reading_names_tools("detector")) | set(_reading_names_tools("class_detector"))
    readers = set(_reading_names_tools("region_reader"))
    dets = []
    for c in run["calls"]:
        text = str(c["params"].get("text") or "")
        if c["name"] in detectors and text.strip():
            words = re.findall(r"[a-z-]+", text.lower())
            head = _reading_names_other_class_sing(words[-1]) if words else ""
            shown = re.split(r"\s+Note:|\[Answer check", c["text"])[0]
            dets += [(head, tuple(float(v) for v in b)) for b in READING_NAMES_BOX.findall(shown)]
        if c["name"] not in readers or not c["params"].get("bbox"):
            continue
        box = READING_NAMES_BOX.findall(str(c["params"].get("bbox")))
        if not box:
            continue
        box = tuple(float(v) for v in box[0])
        for m in READING_NAMES_PHRASE.finditer(c["text"]):
            noun = _reading_names_other_class_sing(m.group(1).split()[-1])
            if noun in READING_NAMES_GENERIC:
                continue
            for head, b in dets:
                if head and noun != head and head not in m.group(1).lower() and _reading_names_other_class_same(b, box):
                    shown_box = "(" + ",".join(f"{v:g}" for v in box) + ")"
                    return dict(evidence=f"the reading of counted box {shown_box} names '{m.group(0)}', the boxes came "
                                         f"from a '{head}' detection",
                                note=_reading_names_fill(READING_NAMES_OTHER_CLASS_NOTE.format(
                                    box=shown_box, phrase=m.group(0), x=head)))
    return None


def _unstated_pixel_size_answer(run, schemas):
    from .reviewer_triggers import g_unstated_pixel_size
    from .reviewer_triggers import run_view
    found = g_unstated_pixel_size(run_view(run["raw"]), run["final"])
    return dict(evidence=found[0], note=found[1]) if found else None


ANSWER_RULES = [("reading_names_other_class", reading_names_other_class, "re-answer"),
                ("g_unstated_pixel_size", _unstated_pixel_size_answer, "re-answer")]


PRESCRIBED = re.compile(r"\bwith\s+([a-z][a-z_]*)\s*=\s*(-?\d+(?:\.\d+)?)\b")
METRIC_OUT = re.compile(r"(_m|_m2|_m3|_km|_km2|_ha|area|length|distance|perimeter)$", re.I)


def _finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _close(a, b, rel=1e-6):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-9)


def _metric(x, depth=0, acc=None):
    acc = [] if acc is None else acc
    if depth > 5:
        return acc
    if isinstance(x, dict):
        for k, v in x.items():
            if _finite_number(v) and METRIC_OUT.search(str(k)) and not re.search(r"px|pixel", str(k), re.I):
                acc.append(float(v))
            elif isinstance(v, (dict, list)):
                _metric(v, depth + 1, acc)
    elif isinstance(x, list):
        for v in x[:200]:
            _metric(v, depth + 1, acc)
    return acc


def _answer_numbers(ans):
    try:
        d = json.loads(ans or "")
    except (TypeError, ValueError):
        return []
    out = []
    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif _finite_number(x):
            out.append(float(x))
    walk(d)
    return out


def _output(call):
    for text in (call.get("full"), call.get("text")):
        try:
            o = json.loads(text or "")
        except (TypeError, ValueError):
            continue
        if isinstance(o, (dict, list)):
            return o
    return {}


def prescribed_revision(note, calls_after, original, revised):
    wanted = list({k: float(v) for k, v in PRESCRIBED.findall(note or "")}.items())
    if not wanted or not revised or revised == original:
        return None
    rev = _answer_numbers(revised)
    orig = _answer_numbers(original)
    for c in calls_after:
        params = c.get("params") if isinstance(c.get("params"), dict) else {}
        if not all(_finite_number(params.get(k)) and _close(float(params[k]), v) for k, v in wanted):
            continue
        outs = [x for x in _metric(_output(c)) if abs(x) > 1e-9]
        new = [x for x in outs if any(_close(x, r, 1e-3) for r in rev) and not any(_close(x, o, 1e-3) for o in orig)]
        if new:
            return "REVISED"
    return None


_OVERLAY_OUTPUT_KEPT_MEASURE = re.compile(r"area|length|perimeter|count|component|pixels", re.I)
_OVERLAY_OUTPUT_KEPT_INPUT = re.compile(r"(?:^|_)input(?:_|$)", re.I)
_OVERLAY_OUTPUT_KEPT_COUNTS = ("total_filtered",)
_BOOL_ONLY_FLIP_WORDS = {"true": True, "yes": True, "false": False, "no": False}


def _overlay_output_kept_object(answer):
    text = str(answer or "")
    for start in [m.start() for m in re.finditer(r"\{", text)]:
        try:
            value, _ = json.JSONDecoder().raw_decode(text, start)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _overlay_output_kept_close(a, b):
    return abs(a - b) <= max(1e-3 * max(abs(a), abs(b)), 1e-6)


def _overlay_output_kept_measures(out, side):
    if not isinstance(out, dict):
        return []
    found = []
    for k, v in out.items():
        if not _finite_number(v):
            continue
        given = bool(_OVERLAY_OUTPUT_KEPT_INPUT.search(str(k)))
        if side == "in" and given:
            found.append(float(v))
        elif side == "out" and not given and (_OVERLAY_OUTPUT_KEPT_MEASURE.search(str(k))
                                              or str(k) in _OVERLAY_OUTPUT_KEPT_COUNTS):
            found.append(float(v))
    return found


def overlay_output_kept(record, original, revised):
    from . import tool_roles
    from .reviewer_triggers import (_UNUSED_REDUCTION_RASTER, _UNUSED_REDUCTION_VECTOR, _out,
                               _unused_reduction_files as files)
    from .reviewer_triggers import run_view
    a, b = _overlay_output_kept_object(original), _overlay_output_kept_object(revised)
    if not isinstance(a, dict) or not isinstance(b, dict):
        return None
    reducers = (set(tool_roles.tools("intersect")) | set(tool_roles.tools("vector_clip"))
                | set(tool_roles.tools("feature_filter")))
    if not reducers:
        return None
    answer = set(tool_roles.tools("answer"))
    steps = []
    for c in run_view(record)["calls"]:
        params = c.get("params") if isinstance(c.get("params"), dict) else {}
        if c.get("name") not in answer and set(params) != {"ans"}:
            steps.append((c.get("name"), params, _out(c)))
    vector = lambda x: files(x, _UNUSED_REDUCTION_VECTOR)
    read = lambda x: files(x, _UNUSED_REDUCTION_VECTOR) | files(x, _UNUSED_REDUCTION_RASTER)
    made = {}
    for name, params, out in steps:
        rasters = files(params, _UNUSED_REDUCTION_RASTER)
        if name not in reducers and len(rasters) == 1:
            for path in vector(out) - vector(params):
                made.setdefault(path, (next(iter(rasters)), _overlay_output_kept_measures(out, "out")))
    per, produced_all = [], []
    for pos, (name, params, out) in enumerate(steps):
        if name not in reducers or not out:
            continue
        written = vector(out) - vector(params)
        produced, reach = _overlay_output_kept_measures(out, "out"), set(written)
        for _, p2, o2 in steps[pos + 1:]:
            if read(p2) & reach:
                produced += _overlay_output_kept_measures(o2, "out")
                reach |= read(o2) - read(p2)
        consumed = {"": _overlay_output_kept_measures(out, "in")}
        for path in vector(params) - written:
            source = made.get(path, (None, []))
            consumed[path] = list(source[1])
            for n2, p2, o2 in steps:
                if n2 not in reducers and read(p2) & ({path, source[0]} - {None}):
                    consumed[path] += _overlay_output_kept_measures(o2, "out")
        per.append((name, produced, consumed))
        produced_all += produced
    close = _overlay_output_kept_close
    for k, v in a.items():
        w = b.get(k)
        if not (_finite_number(v) and _finite_number(w)) or close(float(v), float(w)):
            continue
        if any(close(float(w), x) for x in produced_all):
            continue
        for name, produced, consumed in per:
            if not any(close(float(v), x) for x in produced):
                continue
            layer = next((p for p, xs in consumed.items() if any(close(float(w), x) for x in xs)), None)
            if layer is not None:
                where = f"the input layer {layer.rsplit('/', 1)[-1]}" if layer else "its input"
                return (f"overlay_output_kept: {k} = {v:g} is an output of {name} (the features that step leaves); the "
                        f"revision gives {w:g}, a measure of {where} without the reduction, and no reducing step's "
                        "output gives that value.")
    return None


def _bool_only_flip_value(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return _BOOL_ONLY_FLIP_WORDS.get(value.strip().lower())
    return None


def bool_only_flip(original, revised):
    a, b = _overlay_output_kept_object(original), _overlay_output_kept_object(revised)
    if not isinstance(a, dict) or not isinstance(b, dict) or set(a) != set(b):
        return None
    changed = []
    for k in a:
        if a[k] == b[k]:
            continue
        x, y = _bool_only_flip_value(a[k]), _bool_only_flip_value(b[k])
        if x is None or y is None:
            return None
        if x != y:
            changed.append(k)
    numbers = []

    def walk(value, depth=0):
        if depth > 5:
            return
        if isinstance(value, dict):
            for v in value.values():
                walk(v, depth + 1)
        elif isinstance(value, list):
            for v in value[:200]:
                walk(v, depth + 1)
        elif _finite_number(value):
            numbers.append(value)
    walk(a)
    if not changed or not numbers:
        return None
    return (f"bool_only_flip: the revision changes only the true / false fields {', '.join(changed)}; the "
            f"{len(numbers)} numbers of the answer are unchanged, so no new measurement supports the changed verdict.")
