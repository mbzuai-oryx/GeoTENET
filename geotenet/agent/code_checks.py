"""Code checks of the reviewer: facts found in a call's arguments and output, and in the answer."""
import ast
import json
import os
import re

FILE = re.compile(r"\.(tif|tiff|png|jpe?g|gpkg|geojson|shp|csv|json|npy|nc|txt|graphml)$", re.I)
OUT_ARG = re.compile(r"(^|_)(out|output|save|dest|destination|target|result)(_|$)|output", re.I)
# A placeholder starts with a lower-case name or "item."; upper-case tokens such as "<DRIVER>" are not placeholders.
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


SAME_PATH_OK = re.compile(r"\b(?:provid\w*|giv\w*|pass\w*|us\w*) (?:the )?same (?:image |file |input )?(?:path|file|image|input)s?\b"
                          r"|\bsame (?:image |file )?(?:path|file)s? (?:in|for) (?:both|\w+ and \w+)", re.I)


def same_path_documented(tool):
    """Whether the tool's own description says the same path may be given for its inputs."""
    try:
        from .tool_schemas import TOOL_SCHEMA_BY_NAME
        description = ((TOOL_SCHEMA_BY_NAME.get(tool) or {}).get("function") or {}).get("description") or ""
        return bool(SAME_PATH_OK.search(str(description)))
    except Exception:   # noqa: BLE001
        return False


GENERIC_ARG_WORDS = {"path", "paths", "file", "files", "image", "images", "img", "input", "inputs", "list", "tif", "raster",
                     "rasters", "data", "src", "source", "in", "fp", "filename", "filenames", "name", "uri"}


def _role_words(arg):
    return set(re.findall(r"[a-z]+", arg.lower())) - GENERIC_ARG_WORDS


def _different_roles(a, b):
    """Two argument names that say they hold different things ('day_temp_path' / 'night_temp_path'); generic names
    ('path1' / 'path2') say nothing, and the question may then use one file for both."""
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


# ---- unstated_threshold
NUMBER = re.compile(r"(?<![\w.])[-+−]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?")
THRESHOLD_ARG = re.compile(r"thresh|cutoff|cut_off", re.I)
# Digits that are part of a name are not values: glued to letters / underscores (B5, band_5.tif) and list
# markers "[5] ..." of list-expanded results.
NAME_DIGITS = re.compile(r"\[\d+\](?=\s)|(?<=[A-Za-z_])\d+(?:\.\d+)?|\d+(?:\.\d+)?(?=[A-Za-z_])")


def _parse_maybe(v):
    if isinstance(v, str):
        t = v.strip()
        if t[:1] in "[{":
            for f in (json.loads, ast.literal_eval):
                try:
                    return f(t)
                except Exception:   # noqa: BLE001
                    pass
    return v


def _numbers(text):
    out = []
    for m in NUMBER.finditer(str(text or "")):
        s = m.group(0).replace(",", "").replace("−", "-")
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def _stem(question):
    """The question without its lettered options and answer-format line."""
    q = re.split(r"(?m)^\s*A[.)]\s", question or "")[0]
    return q.split("\nAnswer with")[0]


def _run_calls(record):
    """The executed calls of a record (Terminate and reviewer feedback left out): [{index, name, params, text}]."""
    calls = []
    for i, (cfg, resp) in enumerate(zip(record.get("tool_cfg") or [], record.get("tool_response") or [])):
        cs = cfg if isinstance(cfg, list) else [cfg]
        if not cs or not isinstance(cs[0], dict) or "API_name" not in cs[0]:
            continue
        name = cs[0]["API_name"]
        params = _parse_maybe(cs[0].get("API_params") or {})
        if not isinstance(params, dict):
            params = {}
        if name == "Terminate" or (isinstance(resp, dict) and resp.get("recovery_feedback")):
            continue
        text = resp.get("text") if isinstance(resp, dict) else str(resp or "")
        calls.append(dict(index=i, name=name, params=params, text=str(text or "")))
    return calls


def _invented_threshold(stem, calls, schemas):
    """The first threshold argument that differs from its tool's default and is neither stated in the question nor
    taken or derived from an earlier output: (evidence) or None."""
    strip = lambda t: NAME_DIGITS.sub(" ", str(t or ""))
    for c in calls:
        props = (((schemas.get(c["name"]) or {}).get("function") or {}).get("parameters") or {}).get("properties") or {}
        for arg, val in c["params"].items():
            spec = props.get(arg)
            if not isinstance(spec, dict) or "default" not in spec or spec.get("default") is None:
                continue
            dflt = spec["default"]
            if isinstance(dflt, bool) or not isinstance(dflt, (int, float)):
                continue
            v = _parse_maybe(val)
            if isinstance(v, str):
                try:
                    v = float(v)
                except ValueError:
                    continue
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            if abs(v - dflt) <= 1e-9 * max(1, abs(dflt)):
                continue
            if not THRESHOLD_ARG.search(arg) or v == 0:
                continue
            vals = _numbers(strip(stem))
            q = vals + [x / 100 for x in vals] + [x * 100 for x in vals]
            outs = []
            for earlier in calls:
                if earlier["index"] >= c["index"]:
                    break
                outs += _numbers(strip(earlier["text"][:20000]))
            mult = q[:40] + [1 + k / 100 for k in _numbers(stem)] + [1 - k / 100 for k in _numbers(stem) if k < 100]
            derived = [o * k for o in outs[:2000] for k in mult] + [o / k for o in outs[:2000] for k in mult if k]
            if any(abs(v - k) <= max(1e-9, 0.005 * abs(v)) for k in q + outs + derived):
                continue
            return f"{c['name']}.{arg}={v} (default {dflt})"
    return None


def unstated_threshold(item, response):
    from .tool_schemas import TOOL_SCHEMA_BY_NAME
    responses = (list(item.tool_response or []) + [response])[: len(item.tool_cfg)]
    record = dict(tool_cfg=item.tool_cfg, tool_response=responses)
    calls = _run_calls(record)
    if not calls:
        return None
    evidence = _invented_threshold(_stem((item.meta_data or {}).get("text") or ""), calls, TOOL_SCHEMA_BY_NAME)
    if not evidence or not evidence.startswith(f"{calls[-1]['name']}."):
        return None
    return (f"{evidence}: this value is not stated in the question, not taken from an earlier output, and not "
            "the tool's documented default")


def call_findings(item, tool, params, response):
    """[(check name, finding)] for this call."""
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
        except Exception:   # noqa: BLE001 - a check that cannot read the call stays silent
            found = None
        if found:
            out.append((name, found))
    return out


# ------------------------------------------------------------------------------------------------- answer time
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
    """Only the LAST call of each tool counts: a failure that a later call of the same tool repaired is not reported."""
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
        # a magnitude is non-negative by definition: a change asked for as a magnitude cannot be negative
        if (re.search(r"\bmagnitude\b", question or "", re.I) and re.search(r"change|delta", key, re.I)
                and not re.search(r"minus|diff", key, re.I)):     # a '<a>_minus_<b>' field is a signed difference by name
            found.append(f"the question asks for a magnitude, but {k} = {v:g} is negative (possible impossible value)")
        elif NONNEG.search(key) and not SIGNED.search(key):
            found.append(f"{k} = {v:g} is negative, but a quantity named so cannot be negative (possible impossible value)")
    return found


def minus_fields(data):
    """An answer field named '<a>_minus_<b>' is, by its name, the difference of the answer's fields for a and b: its
    value must equal a - b (or its absolute value)."""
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
    """Code facts for the answer check: [text] (data = the answer's JSON object, or None)."""
    found = [f"found by code during the run: {f}" for f in (record.get("code_findings") or [])]
    found += output_failure_flags(record)
    found += stated_distance_unused(record, question)
    if isinstance(data, dict):
        found += negative_quantities(data, question)
        found += minus_fields(data)
    return found
