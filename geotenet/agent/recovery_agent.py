"""The reviewer: the frozen base model checks the plan, the tool results and the final answer of a run."""

import base64
import copy
import io
import json
import os
import re
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw

from . import profiles
from .agent_prompts import (FINAL_AUDIT_SYSTEM, FINAL_AUDIT_SYSTEM_VISUAL, FINAL_AUDIT_USER, FINAL_COMPARE_SYSTEM,
                            FINAL_COMPARE_USER, REPLANNER_BASE_ADDENDUM, REPLANNER_BASE_USER, REVIEWER_SYSTEM,
                            REVIEWER_USER, SKIPPED_CHECK_SYSTEM, SKIPPED_CHECK_USER)
from .tool_contracts import TOOL_CONTRACTS
from .tool_roles import catalogue as tool_catalogue, fill as fill_roles, tool as role_tool
from .tool_schemas import TOOL_SCHEMAS, validate_tool_arguments
from .utils.log_utils import get_logger

logger = get_logger(__name__)

# The base model's recommended non-thinking sampling, with a fixed seed; the reviewer thinks with REASONING_EFFORT.
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0,
                seed=20260920)
REASONING_EFFORT = "medium"
MAX_TOKENS = 16384
ANSWER_CHECK_EFFORT = "xhigh"     # the answer check reasons longer, with its own token cap
ANSWER_CHECK_MAX_TOKENS = 32768
IMAGE_LIMIT = 1600            # longest side of each image sent to the reviewer, in pixels
OBSERVATION_CHARS = 600       # tool output shown per step in the trace
MAX_REVIEWS = 4
MAX_STEP_RETRIES = 2
MAX_REPLANS = 1
ROUND_WARNING = 5
DECISIONS = ("accept", "re-execute", "re-plan")
RESULT_CHARS = 4000           # tool result shown to the answer check and the answer comparison
EXAMPLES = 3                  # similar training questions given to the base-model rewriter
FINAL_ERRORS = ("unsupported value", "arithmetic", "missing part", "contradiction", "premise",
                "scope", "unsupported constant", "units", "impossible value", "unrepaired failure",
                "visual mismatch")


def call_key(name, arguments):
    return json.dumps({"name": name, "arguments": arguments}, sort_keys=True, ensure_ascii=False, default=str)


def short_call(name, arguments):
    shown = {k: v for k, v in (arguments or {}).items() if k not in {"gpkg", "pre_image", "post_image", "task_images"}}
    return f"{name}({json.dumps(shown, ensure_ascii=False, default=str)})"


TEXT_ERROR = re.compile(r'^\s*\[?"?\s*(?:error\b|failed\b|exception\b|traceback\b)', re.I)


def response_status(response):
    if not isinstance(response, dict):
        return "error"
    if set(response) >= {"result", "error"}:
        return "ok" if response.get("error") is None else "error"
    code = response.get("error_code", 1)
    if code == 4 or (code == 0 and response.get("empty")):
        return "empty"
    if code == 0 and TEXT_ERROR.search(str(response.get("text") or "")):
        return "error (in text)"
    return "ok" if code == 0 else f"error {code}"


def response_text(response):
    """A tool result's text as the reviewer reads it: the uncut text when the executor was shown a fitted one."""
    if not isinstance(response, dict):
        return str(response)
    if isinstance(response.get("full_text"), str):
        return response["full_text"]
    if set(response) >= {"result", "error"}:
        result = response.get("result")
        return (result.get("text") if isinstance(result, dict) else None) or json.dumps(result, default=str) or str(response.get("error"))
    return str(response.get("text", ""))


def admissible(tool):
    """The failed tool and the tools with the same outputs on the same input (tool_contracts), e.g. TextToBbox and
    ObjectDetection. tool_contracts holds the tools of every catalogue, so only the current catalogue's tools are
    offered (tool_roles.catalogue(): the planner prompt's tools, else this package's tool_schemas.py)."""
    contract = TOOL_CONTRACTS.get(tool)
    if contract is None:
        return [tool]
    current = tool_catalogue()
    same = [name for name, other in TOOL_CONTRACTS.items() if name not in {tool, "Terminate"} and name in current
            and other.produced_outputs == contract.produced_outputs and other.required_context == contract.required_context]
    return [tool] + same


def prompt_tools(system_prompt):
    """The tools a system prompt lists ("- Name: ..." lines, any name that starts with a letter, lower-case ones
    included), e.g. the planner's; None when it lists none."""
    names = set(re.findall(r"^- ([A-Za-z][\w.]*): ", system_prompt or "", re.M))
    return names or None


def catalogue(tools=None):
    """The tool catalogue shown to the reviewer: every schema, or only the given tools (the system's own)."""
    from . import tool_schemas as _schemas
    docs = _schemas.TOOL_DOCS
    lines = []
    for schema in TOOL_SCHEMAS:
        function = schema["function"]
        if tools is not None and function["name"] not in tools:
            continue
        parameters = function["parameters"]
        required = set(parameters.get("required") or [])
        arguments = ", ".join(f"{name}{'' if name in required else '?'}: {spec.get('type', 'any')}"
                              for name, spec in parameters.get("properties", {}).items())
        text = (docs or {}).get(function["name"]) or function["description"]
        note = reviewer_catalogue_note(function["name"])
        lines.append(f"- {function['name']}({arguments}): {text}" + (f" {note}" if note else ""))
    return "\n".join(lines)


def reviewer_catalogue_note(name):
    from . import tool_roles
    from .agent_prompts import CATALOGUE_NOTES
    return " ".join(note for role, note in CATALOGUE_NOTES.items() if name in tool_roles.tools(role))


def executor_turn(text):
    """The executor's JSON turn ({current_step_id, thought, actions}) or None."""
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return None
    try:
        turn = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return turn if isinstance(turn, dict) else None


def trace(record, chars=OBSERVATION_CHARS):
    """One block per executed round of a record (a batch item or its checkpoint dict); each tool result is cut at chars."""
    get = record.get if isinstance(record, dict) else (lambda key, default=None: getattr(record, key, default))
    lines = []
    for index, (cfg, response) in enumerate(zip(get("tool_cfg") or [], get("tool_response") or [])):
        responses = get("model_response") or []
        turn = executor_turn(responses[index] if index < len(responses) else "") or {}
        if not cfg:
            continue
        name = cfg[0].get("API_name", cfg[0].get("api_name", ""))
        if name == "Terminate":
            continue
        arguments = cfg[0].get("API_params", cfg[0].get("api_params", {}))
        text = response_text(response)
        text = text if len(text) <= chars else text[:chars] + " ..."
        lines.append(f"[round {index + 1}, step {turn.get('current_step_id', '?')}] {short_call(name, arguments)}"
                     f" -> {response_status(response)}: {text}")
    return "\n".join(lines) or "(no tool calls yet)"


def plan_text(plan):
    return "\n".join(f"{step.get('step_id', '?')}: {step.get('instruction', '')} [tools: "
                     f"{', '.join(step.get('candidate_tools') or [])}]" for step in (plan or [])) or "(no plan)"


def question_of(meta_data):
    text = (meta_data or {}).get("text", "")
    return text.split("Question:", 1)[1].strip() if "Question:" in text else text.strip()


def _png_part(image, label):
    scale = IMAGE_LIMIT / max(image.size)
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BICUBIC)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return [{"type": "text", "text": label},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}}]


def image_parts(paths):
    parts = []
    for index, path in enumerate(paths or []):
        try:
            image = _load_image(path)
        except Exception as error:  # a missing input image is reported in the log, not fatal
            logger.warning(f"recovery reviewer: cannot read image {path}: {error}")
            continue
        parts += _png_part(image, f"img_{index + 1} ({os.path.basename(str(path))}):")
    return parts


REVIEWER_IMAGE_MAX = 6
_OPTICAL_INPUT = re.compile(r"^\s*- [\w.]+: optical\b[^\n]*?, path (\S+)", re.M)
_RGB_EXT = (".jpg", ".jpeg", ".png")
_DATA_FOLDER = re.compile(r"^\s*- data folder:\s*(\S+)", re.M)
_REVIEWER_IMAGE_CACHE = {}


def reviewer_images(meta):
    meta = meta or {}
    if meta.get("images"):
        return list(meta["images"])
    key = (str(meta.get("idx")), str(meta.get("sample_num")))
    if key not in _REVIEWER_IMAGE_CACHE:
        text = str(meta.get("model_input") or "") + "\n" + str(meta.get("text") or "")
        paths = [p for p in _OPTICAL_INPUT.findall(text) if os.path.isfile(p)]
        folder = _DATA_FOLDER.search(text)
        if not paths and folder:
            root = os.path.join(profiles.input_root(), folder.group(1))
            if os.path.isdir(root):
                paths = [os.path.join(root, f) for f in sorted(os.listdir(root)) if f.lower().endswith(_RGB_EXT)]
        _REVIEWER_IMAGE_CACHE[key] = list(dict.fromkeys(paths))[:REVIEWER_IMAGE_MAX]
    return _REVIEWER_IMAGE_CACHE[key]


CLOSEUPS = 12
_LOADED = {}

def _load_image(path):
    """An RGB PIL image no larger than IMAGE_LIMIT on its longest side; GeoTIFFs (large mosaics included) are read
    downsampled with rasterio. Cached per process."""
    if path in _LOADED:
        return _LOADED[path]
    if str(path).lower().endswith((".tif", ".tiff")):
        import numpy as np
        import rasterio
        from rasterio.enums import Resampling
        with rasterio.open(path) as src:
            scale = min(1.0, IMAGE_LIMIT / max(src.width, src.height))
            h, w = max(1, round(src.height * scale)), max(1, round(src.width * scale))
            bands = [1, 2, 3] if src.count >= 3 else [1]
            data = src.read(bands, out_shape=(len(bands), h, w), resampling=Resampling.average)
        if data.dtype != np.uint8:
            lo, hi = np.percentile(data, (2, 98))
            data = np.clip((data.astype("float32") - lo) / max(float(hi - lo), 1e-6) * 255, 0, 255)
        data = data.astype("uint8")
        image = Image.fromarray(np.transpose(data, (1, 2, 0)) if len(bands) == 3 else data[0]).convert("RGB")
    else:
        Image.MAX_IMAGE_PIXELS = None
        image = Image.open(path)
        image.draft("RGB", (IMAGE_LIMIT, IMAGE_LIMIT))
        image = image.convert("RGB")
        if max(image.size) > IMAGE_LIMIT:
            scale = IMAGE_LIMIT / max(image.size)
            image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BICUBIC)
    if len(_LOADED) > 24:
        _LOADED.clear()
    _LOADED[path] = image
    return image




_SHARE_KEY = re.compile(r"(share|proportion|fraction|coverage)", re.I)

_PCT_KEY = re.compile(r"(percent|pct)", re.I)

_SHARE_QUESTION = re.compile(r"(percent(age)? of|proportion of|share of|fraction of)", re.I)

_WORD = re.compile(r"[a-z]+")

def _answer_object(answer):
    text = str(answer or "")
    for start in [m.start() for m in re.finditer(r"\{", text)]:
        try:
            value, _ = json.JSONDecoder().raw_decode(text, start)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _flat(data, prefix=""):
    for k, v in (data or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            yield key, v
            yield from _flat(v, key + ".")
        else:
            yield key, v


def drawn_image(path, boxes, label):
    from PIL import ImageFont
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    width = max(2, round(max(image.size) / 400))
    try:
        font = ImageFont.load_default(size=max(14, round(max(image.size) / 45)))
    except TypeError:
        font = ImageFont.load_default()
    for number, (x1, y1, x2, y2) in enumerate(boxes, 1):
        draw.rectangle([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)], outline=(255, 0, 0), width=width)
        left, top, right, bottom = draw.textbbox((x1, y1), str(number), font=font)
        y = max(0, y1 - (bottom - top) - 2 * width)
        draw.rectangle([x1, y, x1 + (right - left) + 2 * width, y + (bottom - top) + 2 * width], fill=(255, 0, 0))
        draw.text((x1 + width, y), str(number), fill=(255, 255, 255), font=font)
    scale = IMAGE_LIMIT / max(image.size)
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BICUBIC)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return [{"type": "text", "text": label},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}}]


def closeup_sheet(path, boxes, label, tile=224):
    from PIL import ImageFont
    image = Image.open(path).convert("RGB")
    width, height = image.size
    tiles = []
    for number, (x1, y1, x2, y2) in enumerate(boxes[:CLOSEUPS], 1):
        x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
        margin = max(16.0, 0.5 * max(x2 - x1, y2 - y1))
        left, top = max(0, int(x1 - margin)), max(0, int(y1 - margin))
        crop = image.crop((left, top, min(width, int(x2 + margin) + 1), min(height, int(y2 + margin) + 1)))
        if crop.width < 2 or crop.height < 2:
            continue
        scale = tile / max(crop.size)
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.BICUBIC)
        ImageDraw.Draw(crop).rectangle([(x1 - left) * scale, (y1 - top) * scale, (x2 - left) * scale, (y2 - top) * scale],
                                       outline=(255, 0, 0), width=2)
        tiles.append((number, crop))
    if not tiles:
        return []
    columns = min(4, len(tiles))
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * (tile + 8), rows * (tile + 30)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=20)
    except TypeError:
        font = ImageFont.load_default()
    for position, (number, crop) in enumerate(tiles):
        x, y = (position % columns) * (tile + 8), (position // columns) * (tile + 30)
        draw.text((x + 4, y + 2), f"box {number}", fill=(200, 0, 0), font=font)
        sheet.paste(crop, (x, y + 28))
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG")
    return [{"type": "text", "text": label},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}}]


def answer_triggers(record):
    found, data = [], _answer_object(record.get("final_answer"))
    try:
        from .code_checks import answer_facts
        facts = answer_facts(record, data, str((record.get("meta_data") or {}).get("text") or ""))
    except Exception:
        facts = []
    if not isinstance(data, dict):
        return list(dict.fromkeys(facts))[:6]
    failed = []
    for cfg, resp in zip(record.get("tool_cfg") or [], record.get("tool_response") or []):
        cfg = cfg[0] if isinstance(cfg, list) and cfg else cfg
        status = response_status(resp)
        if isinstance(cfg, dict) and status != "ok" and cfg.get("API_name") not in (None, "Terminate"):
            failed.append(f"{cfg.get('API_name')} ({status})")
    flat = list(_flat(data))
    empty = [k for k, v in flat if v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and v == 0)]
    if empty and failed:
        found.append(f"the answer gives null or 0 for {', '.join(empty[:6])} while these calls failed or returned "
                      f"nothing: {', '.join(list(dict.fromkeys(failed))[:5])} (possible unrepaired failure)")
    numbers = {k: float(v) for k, v in flat if isinstance(v, (int, float)) and not isinstance(v, bool)}
    meta = record.get("meta_data") or {}
    asks_share = bool(_SHARE_QUESTION.search(str(meta.get("text") or "") + " " + str(meta.get("model_input") or "")))
    for k, v in numbers.items():
        key = k.split(".")[-1]
        share = _SHARE_KEY.search(key) or (_PCT_KEY.search(key) and asks_share and "_to_" not in key.lower())
        if share and v > 100.0001:
            found.append(f"{k} = {v:g} is a share above 100 (possible impossible value)")
    for tk, tv in numbers.items():
        last = tk.split(".")[-1].lower()
        if not (last.startswith("total") or last.endswith("_total") or last.startswith("all_")):
            continue
        words = set(_WORD.findall(last)) - {"total", "all", "count", "m", "km", "px"}
        for k, v in numbers.items():
            if k == tk or not words or "total" in k.lower():
                continue
            if words & set(_WORD.findall(k.split(".")[-1].lower())) and v > tv * 1.0001 and tv >= 0:
                found.append(f"{k} = {v:g} exceeds {tk} = {tv:g} (possible impossible value: a part above its whole)")
        for k, v in flat:
            if isinstance(v, dict) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v.values()):
                if "count" in last and "count" in k.lower() and sum(v.values()) > tv * 1.0001:
                    found.append(f"the counts in {k} sum to {sum(v.values()):g}, above {tk} = {tv:g} (possible impossible value)")
    return list(dict.fromkeys(facts + found))[:8]


def modality_of(meta_data):
    """The input modality stated in the record's input context (none, single_image, image_pair, single_geotiff)."""
    meta = meta_data or {}
    texts = [meta.get("text", "")] + [turn.get("value", "") for turn in (meta.get("conversation") or [])[:1]
                                      if isinstance(turn, dict)]
    for text in texts:
        found = re.search(r"input_modality:\s*(\w+)", text or "")
        if found:
            return found.group(1)
    return "none"


def json_objects(tail):
    """The JSON objects of a reply, last first, at any nesting depth. Scans each '{' with a JSON decoder; a decoded
    object is skipped as a whole, a malformed one is stepped into so that objects nested in it are still found."""
    decoder, found, i = json.JSONDecoder(), [], 0
    text = tail or ""
    while True:
        i = text.find("{", i)
        if i < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
        i = end
    yield from reversed(found)


def parse_check(text):
    """The answer check's fields: error, evidence, fix, call (a dict or None) and note."""
    tail = (text or "").split("</think>")[-1]
    fields = {}
    for key in ("ERROR", "EVIDENCE", "FIX", "CALL", "NOTE"):
        found = re.findall(rf"^{key}:\s*(.+?)(?=^\s*[A-Z]+:|\Z)", tail, re.S | re.M)
        fields[key.lower()] = found[-1].strip() if found else ""
    error = fields["error"].lower()
    fields["error"] = next((kind for kind in FINAL_ERRORS if kind in error), "none")
    fix = fields["fix"].lower()
    fields["fix"] = "call" if fix.startswith("call") else "re-plan" if "plan" in fix else "none"
    call = None
    found = re.search(r"\{.*\}", fields["call"], re.S)
    if found:
        try:
            call = json.loads(found.group(0))
        except json.JSONDecodeError:
            call = None
    fields["call"] = call if isinstance(call, dict) and isinstance(call.get("name"), str) else None
    if fields["evidence"].upper().startswith("NA"):
        fields["evidence"] = ""
    if fields["note"].upper().startswith("NA"):
        fields["note"] = ""
    return fields


def parse_compare(text):
    tail = (text or "").split("</think>")[-1]
    found = re.findall(r"CHOICE:\s*(ORIGINAL|REVISED)", tail, re.I)
    return found[-1].upper() if found else "ORIGINAL"


def parse_decision(text):
    """The last JSON object of the reply (after any </think>) as a checked decision, or None."""
    tail = (text or "").split("</think>")[-1]
    for decision in json_objects(tail):
        if not isinstance(decision, dict) or decision.get("decision") not in DECISIONS:
            continue
        call = decision.get("call")
        if decision["decision"] == "re-execute" and not (isinstance(call, dict) and isinstance(call.get("name"), str)
                                                        and isinstance(call.get("arguments", {}), dict)):
            return None
        if decision["decision"] == "re-plan" and not str(decision.get("note") or "").strip():
            return None
        return decision
    return None


NUMBER = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?")

def question_with_context(meta_data):
    """The first user turn without the agent prompt: input context lines and the question."""
    conversation = (meta_data or {}).get("conversation") or []
    text = conversation[0].get("value", "") if conversation else (meta_data or {}).get("text", "")
    return text.replace("<AGENT_PROMPT>", "").strip()


def executed_calls(record):
    get = record.get if isinstance(record, dict) else (lambda key, default=None: getattr(record, key, default))
    calls = []
    for cfg in get("tool_cfg") or []:
        for call in (cfg if isinstance(cfg, list) else [cfg]):
            if isinstance(call, dict):
                calls.append(call.get("API_name", call.get("api_name", "")))
    return calls


def skipped_steps(record):
    """Plan steps (Terminate aside) whose tool was never called: the code trigger of the plan -> call check
    (skipped_check)."""
    get = record.get if isinstance(record, dict) else (lambda key, default=None: getattr(record, key, default))
    called = set(executed_calls(record))
    return [step for step in get("approved_global_plan") or []
            if any(t != "Terminate" and t not in called for t in step.get("candidate_tools") or [])]


def value_trace(answer, record, limit=12):
    """Where each number of the answer occurs in the tool results (a hint: values are often derived)."""
    get = record.get if isinstance(record, dict) else (lambda key, default=None: getattr(record, key, default))
    results = [(executed_calls({"tool_cfg": [cfg]})[:1] or ["?"])[0] + ": " + response_text(response)
               for cfg, response in zip(get("tool_cfg") or [], get("tool_response") or [])]
    question = question_with_context(get("meta_data") or {}).replace(",", "")
    lines = []
    for value in list(dict.fromkeys(NUMBER.findall(str(answer or ""))))[:limit]:
        plain = value.replace(",", "")
        hits = [r for r in results if plain in r.replace(",", "")]
        where = "; ".join(h[:120] for h in hits[:2]) if hits else (
            "in the question" if plain in question else "not in any tool result (may be derived)")
        lines.append(f"- {value}: {where}")
    return "\n".join(lines) or "(no numbers in the answer)"


def bounded_trace(record, budget=60000):
    """The trace with full results (RESULT_CHARS each) when it fits the budget, else shorter results per call."""
    for chars in (RESULT_CHARS, 1500, OBSERVATION_CHARS, 200):
        text = trace(record, chars)
        if len(text) <= budget:
            return text
    return text[:budget] + "\n... (later rounds cut)"


def parse_plan_check(text):
    """{"verdict": ok | problem, "problems": [{"item", "step", "question_quote", "plan_quote", "fix"}]}; unreadable -> ok."""
    tail = (text or "").split("</think>")[-1]
    verdict = re.findall(r"^VERDICT:\s*(\w+)", tail, re.M)
    block = re.findall(r"^PROBLEMS:\s*(.+?)(?=^\s*[A-Z]+:|\Z)", tail, re.S | re.M)
    problems = []
    for line in (block[-1] if block else "").splitlines():
        parts = [p.strip().strip('"') for p in line.strip().lstrip("-* ").split("|")]
        if len(parts) >= 5 and parts[0][:1].isdigit():
            problems.append(dict(item=parts[0], step=parts[1], question_quote=parts[2], plan_quote=parts[3],
                                 fix=" | ".join(parts[4:])))
    flagged = bool(verdict) and verdict[-1].lower().startswith("problem") and bool(problems)
    return dict(verdict="problem" if flagged else "ok", problems=problems if flagged else [])


def parse_skipped(text):
    """{"needed": bool, "fix", "call", "note"} from the skipped-step check."""
    tail = (text or "").split("</think>")[-1]
    needed = re.findall(r"^NEEDED:\s*(\w+)", tail, re.M)
    fields = parse_check(tail)
    return dict(needed=bool(needed) and needed[-1].lower().startswith("y"), fix=fields["fix"], call=fields["call"],
                note=fields["note"])


def comparison_note(problems):
    """The comparison's problems as one note for the rewriter: what to do instead, step by step."""
    from .agent_prompts import REWRITE_NOTE_HEAD
    parts = []
    for n, p in enumerate(problems or [], 1):
        step = str(p.get("step") or "").strip()
        where = "a missing step" if step.lower() in ("", "missing", "none") else f"step {step}"
        quote = str(p.get("plan_quote") or "").strip()
        quote = f" (\"{quote[:160]}\")" if quote and quote.lower() not in ("none", "na") else ""
        parts.append(f"({n}) {where}{quote}: {str(p.get('fix') or '').strip()}")
    return REWRITE_NOTE_HEAD + " ".join(parts)


class RecoveryAgent:
    def __init__(self, log_path, base_url, model=None, request_timeout=1800):
        self.log_path = Path(log_path)
        self._base_url, self._model = base_url, model
        self.request_timeout = request_timeout
        self._catalogue = catalogue()
        self.session = requests.Session()
        self.session.trust_env = False

    def base_url(self):
        return self._base_url.rstrip("/")

    def model(self):
        """The base model's served name: the entry of /v1/models that is not a LoRA adapter."""
        if self._model is None:
            data = self.session.get(self.base_url() + "/models", timeout=30).json()["data"]
            bases = [entry["id"] for entry in data if not entry.get("parent")]
            if not bases:
                raise RuntimeError(f"no base model served at {self.base_url()}")
            self._model = bases[0]
        return self._model

    def chat(self, system, content, max_tokens=MAX_TOKENS, effort=None):
        """One reviewer call: (answer text, reasoning text, finish reason). The prompts name tools by role
        (<<tool:ROLE>> markers, tool_roles.py); they are resolved here against the current tool catalogue."""
        system = fill_roles(system)
        if isinstance(content, str):
            content = fill_roles(content)
        elif isinstance(content, list):
            content = [dict(part, text=fill_roles(part["text"])) if isinstance(part, dict) and isinstance(part.get("text"), str)
                       else part for part in content]
        body = dict(model=self.model(), messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
                    max_tokens=max_tokens, chat_template_kwargs={"enable_thinking": True, "reasoning_effort": effort or REASONING_EFFORT},
                    **SAMPLING)
        last = None
        for attempt in range(3):
            try:
                response = self.session.post(self.base_url() + "/chat/completions", json=body, timeout=self.request_timeout)
                response.raise_for_status()
                choice = response.json()["choices"][0]
                message = choice["message"]
                reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
                return message.get("content") or "", reasoning, choice.get("finish_reason")
            except Exception as error:
                last = f"{type(error).__name__}: {error}"
                logger.error(f"reviewer request failed ({attempt + 1}/3): {last}")
                time.sleep(attempt + 1)
        raise RuntimeError(last)

    # ---- before the answer is returned: skipped plan steps, the answer check ----

    def skipped_check(self, record, skipped):
        """The answer came while plan steps never ran: are they needed? Returns the log entry."""
        started = time.time()
        meta = record.get("meta_data") or {}
        entry = dict(record=meta.get("idx"), kind="skipped_check", skipped=[s.get("step_id") for s in skipped])
        try:
            text = SKIPPED_CHECK_USER.format(question=question_with_context(meta),
                                             plan=plan_text(record.get("approved_global_plan")),
                                             trace=bounded_trace(record), answer=record.get("final_answer"),
                                             skipped=plan_text(skipped), catalogue=self._catalogue)
            answer, reasoning, finish = self.chat(self.system_text(SKIPPED_CHECK_SYSTEM), image_parts(reviewer_images(meta))
                                                  + [{"type": "text", "text": text}])
            entry.update(answer=answer[-4000:], reasoning_chars=len(reasoning), finish=finish, **parse_skipped(answer))
        except Exception as error:
            entry.update(error_message=str(error), needed=False, fix="none", call=None, note="")
        entry["seconds"] = round(time.time() - started, 1)
        return entry

    def final_check(self, record):
        """The answer check: an audit of the final answer against the run's tool results (an unsupported value, an
        arithmetic error, a missing part, a contradiction of the question, ...), with the value trace and the code
        facts as hints; returns the log entry."""
        started = time.time()
        meta = record.get("meta_data") or {}
        entry = dict(record=meta.get("idx"), kind="E4", style="audit", answer_given=record.get("final_answer"))
        try:
            system = FINAL_AUDIT_SYSTEM_VISUAL if reviewer_images(meta) else FINAL_AUDIT_SYSTEM
            text = FINAL_AUDIT_USER.format(question=question_with_context(meta), trace=bounded_trace(record),
                                           plan=plan_text(record.get("approved_global_plan")),
                                           answer=record.get("final_answer"),
                                           values=value_trace(record.get("final_answer"), record), catalogue=self._catalogue)
            extra = answer_triggers(record)
            entry["triggers"] = extra
            if extra:
                text += "\n\nCHECK THESE FIRST (found by code; decide each from the tool results):\n- " + "\n- ".join(extra)
            answer, reasoning, finish = self.chat(self.system_text(system),
                                                  image_parts(reviewer_images(meta)) + [{"type": "text", "text": text}],
                                                  max_tokens=ANSWER_CHECK_MAX_TOKENS, effort=ANSWER_CHECK_EFFORT)
            entry.update(answer=answer[-4000:], reasoning_chars=len(reasoning), finish=finish, **parse_check(answer))
            entry["evaluation"] = "FAILURE" if entry["error"] != "none" and entry["evidence"] else "SUCCESS"
        except Exception as error:
            entry.update(error_message=str(error), evaluation="SUCCESS")
        entry["seconds"] = round(time.time() - started, 1)
        return entry

    # ---- the reviewer's tool catalogue ----

    def use_tools_of(self, system_prompt):
        """Show the reviewer only the tools the system's own prompt lists."""
        tools = prompt_tools(system_prompt)
        self._tools = tools
        self._catalogue = catalogue(tools)

    def system_text(self, text):
        """A reviewer system prompt adapted to the catalogue: where tools take file paths, nothing fills image
        arguments; a catalogue with a code solver but no calculator names the solver as the example repair."""
        if any("path" in k for s in TOOL_SCHEMAS for k in (s["function"]["parameters"].get("properties") or {})):
            text = text.replace("Image and GeoPackage arguments are filled in by the system; refer to images as in the run "
                                "(img_1, img_2).", "File arguments are not filled in by the system: give the exact file "
                                "paths from the input context or from earlier tool outputs.")
        if not role_tool("calculator") and role_tool("solver"):
            return text.replace("<<tool:calculator|a>> with the corrected expression", "<<tool:solver|a>> with the corrected computation")
        return text

    def region_count(self, meta, request):
        from PIL import Image
        from .agent_prompts import REGION_CHECK_SYSTEM, REGION_CHECK_USER
        started = time.time()
        entry = dict(record=meta.get("idx"), kind="region-check", counts={})
        try:
            images = meta.get("images") or []
            path = images[0]
            w, h = Image.open(path).size
            names = {"quad": ["top-left", "top-right", "bottom-left", "bottom-right"], "lr": ["left", "right"],
                     "tb": ["top", "bottom"]}[request["kind"]]
            boxes_ = {"top-left": (0, 0, w / 2, h / 2), "top-right": (w / 2, 0, w, h / 2), "bottom-left": (0, h / 2, w / 2, h),
                      "bottom-right": (w / 2, h / 2, w, h), "left": (0, 0, w / 2, h), "right": (w / 2, 0, w, h),
                      "top": (0, 0, w, h / 2), "bottom": (0, h / 2, w, h)}
            regs = [boxes_[n] for n in names]
            parts = drawn_image(path, regs, "The image with the regions as numbered boxes:")
            parts += closeup_sheet(path, regs, "Close-ups of the numbered regions:", tile=512)
            listing = "; ".join(f"box {i} = {n} ({', '.join(f'{v:g}' for v in b)})" for i, (n, b) in enumerate(zip(names, regs), 1))
            keys = ", ".join(f'"{n}": <count>' for n in names)
            text = REGION_CHECK_USER.format(question=request["question"], regions=listing, text=request["text"], keys=keys)
            answer, reasoning, finish = self.chat(REGION_CHECK_SYSTEM, parts + [{"type": "text", "text": text}])
            obj = next((o for o in json_objects(answer.split("</think>")[-1]) if isinstance(o, dict) and "counts" in o), {})
            counts = {}
            for n in names:
                try:
                    counts[n] = int((obj.get("counts") or {}).get(n))
                except (TypeError, ValueError):
                    pass
            entry.update(counts=counts if len(counts) == len(names) else {}, reason=str(obj.get("reason", ""))[:500],
                         answer=answer[-2000:], finish=finish, reasoning_chars=len(reasoning))
        except Exception as error:
            entry.update(error_message=str(error)[:300], counts={})
        entry["seconds"] = round(time.time() - started, 1)
        return entry

    def look_for(self, meta, request):
        from PIL import Image
        from .agent_prompts import LOOK_MISSING_USER, LOOK_SYSTEM
        started = time.time()
        entry = dict(record=meta.get("idx"), kind="look-missing", trigger=request.get("trigger"), visible=False, boxes=[])
        try:
            images = meta.get("images") or []
            index = int(re.sub(r"\D", "", str(request["image"])) or 1) - 1
            path = images[index] if 0 <= index < len(images) else images[0]
            w, h = Image.open(path).size
            text = LOOK_MISSING_USER.format(question=request["question"], text=request["text"], w=w, h=h)
            answer, reasoning, finish = self.chat(LOOK_SYSTEM, image_parts([path]) + [{"type": "text", "text": text}])
            obj = next((o for o in json_objects(answer.split("</think>")[-1]) if isinstance(o, dict) and "visible" in o), {})
            found = []
            for b in obj.get("boxes") or []:
                try:
                    x1, y1, x2, y2 = (float(v) for v in b)
                except (TypeError, ValueError):
                    continue
                x1, x2 = sorted((max(0.0, min(w, x1)), max(0.0, min(w, x2))))
                y1, y2 = sorted((max(0.0, min(h, y1)), max(0.0, min(h, y2))))
                if x2 - x1 >= 2 and y2 - y1 >= 2:
                    found.append((round(x1), round(y1), round(x2), round(y2)))
            entry.update(visible=obj.get("visible") is True, boxes=found[:30], reason=str(obj.get("reason", ""))[:500],
                         answer=answer[-2000:], finish=finish, reasoning_chars=len(reasoning))
        except Exception as error:
            entry.update(error_message=str(error)[:300], visible=False, boxes=[])
        entry["seconds"] = round(time.time() - started, 1)
        return entry

    # ---- plan comparison before execution ----

    def signature(self, question):
        """The question as an abstract task signature (thinking off, JSON schema, greedy)."""
        from .plan_signatures import SIGNATURE_SCHEMA
        from .agent_prompts import SIGNATURE_PROMPT
        body = {"model": self.model(), "messages": [{"role": "user", "content": SIGNATURE_PROMPT.replace("{question}", question)}],
                "max_tokens": 80, "temperature": 0.0, "top_p": 1.0, "top_k": -1, "seed": 0,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_schema", "json_schema": {"name": "sig", "schema": SIGNATURE_SCHEMA}}}
        response = self.session.post(self.base_url() + "/chat/completions", json=body, timeout=self.request_timeout)
        response.raise_for_status()
        return json.loads(response.json()["choices"][0]["message"]["content"])["signature"]

    def reference_plan(self, meta, plan, planner_prompt):
        """The base model's own plan for the question: the planner's system prompt, the images, the documents of the
        plan's tools and the plans of the signature-similar training questions (on benchmarks with training plans).
        Returns (plan, log fields)."""
        from . import plan_docs, plan_signatures
        from .plan_examples import uses_training_plans
        from .agent_prompts import REFERENCE_EXAMPLES_HEADER, REFERENCE_OSM_HEADER
        first = (meta.get("conversation") or [{}])[0].get("value", "")
        question = first.split("Question:", 1)[-1].strip()
        docs = plan_docs.docset(first, plan)
        use_examples = uses_training_plans()
        signature = self.signature(question) if use_examples else None
        hits = plan_signatures.index().search(signature, modality_of(meta), question) if use_examples else []
        text = question_with_context(meta)
        if "osm" in docs:
            block = plan_docs.question_block(question)
            if block:
                text += REFERENCE_OSM_HEADER + block
        if "spatial" in docs:
            text += "\n\n" + plan_docs.spatial_block()
        if use_examples:
            text += REFERENCE_EXAMPLES_HEADER + plan_signatures.examples_text(hits)
        answer, reasoning, finish = self.chat(planner_prompt, image_parts(reviewer_images(meta)) + [{"type": "text", "text": text}])
        payload = executor_turn(answer.split("</think>")[-1]) or {}
        reference = payload.get("global_plan") if isinstance(payload.get("global_plan"), list) else []
        return reference, dict(docs=docs, signature=signature, examples=[i for _, i in hits], reference_finish=finish,
                               reference_plan=reference)

    def compare_plan(self, meta, plan, planner_prompt):
        """The comparison check of a plan before it runs; returns the log entry ("verdict" ok | problem, "problems").
        Plans that produce a visual output (a tool whose contract output is an image) are not compared."""
        from . import plan_docs
        from .plan_examples import plan_lines
        from .agent_prompts import COMPARE_REFERENCE_HEADER, COMPARE_SYSTEM, COMPARE_USER
        started = time.time()
        entry = dict(record=meta.get("idx"), kind="compare", verdict="ok", problems=[])
        try:
            if plan_docs.tools(plan) & plan_docs.VISUAL_TOOLS:
                entry.update(skipped="the plan produces a visual output")
                return entry
            reference, fields = self.reference_plan(meta, plan, planner_prompt)
            entry.update(fields)
            first = (meta.get("conversation") or [{}])[0].get("value", "")
            extra = ""
            if plan_docs.osm_applies(plan, reference):
                block = plan_docs.compare_block(first.split("Question:", 1)[-1], plan, reference)
                if block:
                    extra += "OSM TAGS:\n" + block + "\n\n"
            if plan_docs.spatial_applies(first, plan, reference):
                extra += plan_docs.spatial_block() + "\n\n"
            from .agent_prompts import RESOLUTION_FINDINGS_HEADER
            from .reviewer_triggers import resolution_findings
            found = resolution_findings(meta, plan, reference=reference)
            if found:
                entry["code_findings"] = found
                extra += RESOLUTION_FINDINGS_HEADER + "\n- " + "\n- ".join(found) + "\n\n"
            references = COMPARE_REFERENCE_HEADER + (plan_lines(reference) or "  (none)")
            text = COMPARE_USER.replace("TOOL CATALOGUE:", extra.replace("{", "{{").replace("}", "}}") + "TOOL CATALOGUE:").format(
                question=question_with_context(meta), plan=plan_text(plan), references=references, catalogue=self._catalogue)
            answer, reasoning, finish = self.chat(COMPARE_SYSTEM, image_parts(reviewer_images(meta)) + [{"type": "text", "text": text}])
            entry.update(answer=answer[-4000:], reasoning_chars=len(reasoning), finish=finish, **parse_plan_check(answer))
        except Exception as error:
            entry.update(error_message=str(error)[:300], verdict="ok", problems=[])
        entry["seconds"] = round(time.time() - started, 1)
        return entry

    def final_compare(self, record, original, revised, error):
        """ORIGINAL or REVISED: which final answer the tool results support better (after a repair)."""
        meta = record.get("meta_data") or {}
        text = FINAL_COMPARE_USER.format(question=question_of(meta), trace=trace(record, RESULT_CHARS), error=error,
                                         original=original, revised=revised)
        try:
            answer, _, _ = self.chat(FINAL_COMPARE_SYSTEM, image_parts(reviewer_images(meta)) + [{"type": "text", "text": text}])
        except Exception as failure:
            logger.error(f"final comparison failed, keeping the original answer: {failure}")
            return "ORIGINAL", ""
        return parse_compare(answer), answer[-3000:]

    def replan_base(self, system_prompt, payload, images, examples):
        """A replacement plan written by the base model with the planner's replanning prompt; the raw reply."""
        addendum, user = REPLANNER_BASE_ADDENDUM, REPLANNER_BASE_USER.format(payload=payload, examples=examples or "")
        if not examples:   # without similar plans the prompt does not mention them
            addendum = "\n".join(l for l in addendum.split("\n") if not l.startswith("- Plans written for similar"))
            user = payload
        answer, _, _ = self.chat(system_prompt.rstrip() + addendum, image_parts(images) + [{"type": "text", "text": user}])
        return answer.split("</think>")[-1].strip()

    def log(self, entry):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    # ---- E1-E3, E5 ----

    def review(self, snapshot):
        """Ask the reviewer about one event. snapshot: question, plan, trace, event, tried, tool, images, record, round,
        step. Returns the log entry (decision None when the reply was unusable, which counts as accept)."""
        started = time.time()
        text = REVIEWER_USER.format(question=snapshot["question"], plan=snapshot["plan"], trace=snapshot["trace"],
                                    event=snapshot["event"], tried="; ".join(snapshot["tried"]) or "none",
                                    admissible=", ".join(admissible(snapshot["tool"])) if snapshot.get("tool") else "any",
                                    catalogue=self._catalogue)
        entry = {k: snapshot.get(k) for k in ("record", "kind", "round", "step", "event", "tool")}
        entry.update(mode="active", applied=False)
        try:
            answer, reasoning, finish = self.chat(self.system_text(REVIEWER_SYSTEM), image_parts(snapshot["images"]) + [{"type": "text", "text": text}])
            entry.update(answer=answer[-4000:], reasoning_chars=len(reasoning), finish=finish, decision=parse_decision(answer))
        except Exception as error:
            entry.update(error=str(error), decision=None)
        entry["seconds"] = round(time.time() - started, 1)
        return entry


def state(item):
    """The per-record recovery state kept in the checkpoint (item.recovery)."""
    recovery = item.recovery
    for key, empty in (("events", list), ("tried", list), ("reviews", int), ("replans", int), ("step_retries", dict)):
        recovery.setdefault(key, empty())
    return recovery


def snapshot(item, kind, event, tool=None):
    meta = item.meta_data or {}
    turn = executor_turn(item.model_response[-1] if item.model_response else "") or {}
    return dict(record=meta.get("idx"), kind=kind, round=item.current_round, step=turn.get("current_step_id"),
                event=event, tool=tool, question=question_of(meta), plan=plan_text(item.approved_global_plan),
                trace=trace(item), tried=list(state(item)["tried"]), images=list(reviewer_images(meta)))


ROLE_GUARD_REASON = "repair_time_role_guard: "
_FAILED_CALL = re.compile(r"\s*([A-Za-z_][\w.]*)\((\{.*?\})\) returned", re.S)
def _guard_tokens(value):
    out = set()
    for t in re.split(r"[^a-z0-9]+", str(value).lower()):
        if len(t) >= 3:
            out.add(t[:-1] if t.endswith("s") and len(t) > 3 else t)
    return out


def qualifier_dropped(question, event, call):
    m = _FAILED_CALL.match(event or "")
    if not m or not isinstance(call, dict):
        return None
    try:
        old = json.loads(m.group(2))
    except json.JSONDecodeError:
        return None
    if not isinstance(old, dict) or call.get("name") != m.group(1):
        return None
    new = call.get("arguments") or {}
    asked = _guard_tokens(question)
    for key, value in old.items():
        kept = new.get(key) if isinstance(new, dict) else None
        if not (isinstance(value, dict) and isinstance(kept, dict) and set(kept) < set(value)
                and all(kept[x] == value[x] for x in kept)):
            continue
        carried = set().union(*[_guard_tokens(k) | _guard_tokens(v) for k, v in kept.items()]) if kept else set()
        hit = [(k, v) for k, v in value.items() if k not in kept and ((_guard_tokens(k) | _guard_tokens(v)) & asked) - carried]
        if hit:
            dropped = ", ".join(f"{k}={v}" for k, v in hit)
            return f"qualifier_guard: drops {dropped}, which the question states; the empty result of the stated query stands."
        return None
    return None


_TIME_ROLES = {"pre": "pre", "before": "pre", "post": "post", "after": "post"}
def _time_role(name):
    return _TIME_ROLES.get(re.split(r"[_\W]+", str(name).lower())[0])


def time_role_swap(name, arguments, context, schemas=None):
    schema = next((s["function"] for s in (schemas if schemas is not None else TOOL_SCHEMAS)
                   if s["function"]["name"] == name), None)
    if schema is None or not isinstance(arguments, dict):
        return None
    if {_time_role(p) for p in (schema.get("parameters") or {}).get("properties") or {}} < {"pre", "post"}:
        return None
    listed = {}
    for m in re.finditer(r"-\s*([A-Za-z0-9_.]+)\s*:[^\n]*?path\s+(\S+)", context or ""):
        if _time_role(m.group(1)):
            listed[m.group(2).rstrip(",")] = _time_role(m.group(1))

    def role_of_path(path):
        if path in listed:
            return listed[path]
        base = path.split("/")[-1]
        return next((r for p, r in listed.items() if p.split("/")[-1] == base), None)
    roles = {k: _time_role(k) for k, v in arguments.items() if isinstance(v, str) and _time_role(k)}
    values = {r: arguments[k] for k, r in roles.items()}
    if "pre" in values and "post" in values and values["pre"] == values["post"]:
        args = ", ".join(sorted(roles))
        return (f"{ROLE_GUARD_REASON}{args} get the same image {os.path.basename(values['pre'])}; the tool documents one "
                f"as the pre image and the other as the post image.")
    for k, r in roles.items():
        given = role_of_path(arguments[k])
        if given and given != r:
            return (f"{ROLE_GUARD_REASON}{k} gets the {given} image {os.path.basename(arguments[k])}; the tool documents "
                    f"it as the {r} image.")
    return None


def _replacement_call_guards(name, arguments, question, event, context, kind):
    if kind in ("E1", "E2", "E5") and event:
        reason = qualifier_dropped(question, event, {"name": name, "arguments": arguments})
        if reason:
            return reason
    if kind in ("E4", "E1", "E2", "E5") and context:
        reason = time_role_swap(name, arguments, context)
        if reason:
            return reason
    return ""


COUNT_NOT_FROM_DESCRIPTION_BARE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,"
                                             r"\s*(-?\d+(?:\.\d+)?)\s*$")
def count_not_from_description_boxes(name, arguments, schemas=None):
    schema = next((s["function"] for s in (schemas if schemas is not None else TOOL_SCHEMAS)
                   if s["function"]["name"] == name), None)
    props = ((schema or {}).get("parameters") or {}).get("properties") or {}
    out = dict(arguments)
    for key, value in arguments.items():
        documented = str((props.get(key) or {}).get("description") or "").replace(" ", "")
        m = COUNT_NOT_FROM_DESCRIPTION_BARE.match(value) if isinstance(value, str) else None
        if m and "(x1,y1,x2,y2)" in documented:
            out[key] = "(" + ",".join(m.groups()) + ")"
    return out


def checked_call(decision, available_tools, tried, question=None, event=None, context=None, kind=None):
    call = decision.get("call") if isinstance(decision, dict) else None
    if isinstance(call, dict) and isinstance(call.get("arguments"), dict):
        fixed = count_not_from_description_boxes(call.get("name"), call["arguments"])
        if fixed != call["arguments"]:
            decision = dict(decision, call=dict(call, arguments=fixed))
    call = decision.get("call") or {}
    name, arguments = call.get("name"), call.get("arguments") or {}
    if name not in available_tools:
        return None, f"unknown tool {name!r}"
    problems = validate_tool_arguments(name, arguments)
    if problems:
        return None, "; ".join(problems)
    if call_key(name, arguments) in tried:
        return None, "already tried"
    if kind is not None:
        reason = _replacement_call_guards(name, arguments, question, event, context, kind)
        if reason:
            return None, reason
    return (name, copy.deepcopy(arguments)), ""


def rewrite_last_turn(item, name, arguments):
    """Make the executor's last turn show the replacement call (legacy JSON turns only); True when rewritten."""
    if not item.conversation or item.conversation[-1].get("role") != "assistant":
        return False
    content = item.conversation[-1].get("content")
    turn = executor_turn(content if isinstance(content, str) else "")
    if not turn or not isinstance(turn.get("actions"), list):
        return False
    turn["actions"] = [{"name": name, "arguments": arguments}]
    item.conversation[-1] = {**item.conversation[-1], "content": json.dumps(turn, ensure_ascii=False)}
    return True
