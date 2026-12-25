"""Training-free recovery for single-object (top1) TextToBbox calls and for dense or tiny lists."""
import base64
import io
import json
import math

import requests
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None
SLOT_ORDER = ("itc_ovad_lae1m", "lae", "rexomni", "sam3_self_exemplar_10_50", "swint", "rscovlm")
MAX_BOXES = 9
LIST_DETECTORS = ("itc_ovad_lae1m", "lae", "rexomni", "sam3_self_exemplar_10_50", "swint")
DENSE_BOXES, TINY_SIDE = 30, 20
SMALL_IMAGE, SMALL_TILE_FRACTION, TILE_SIDE, TILE_OVERLAP = 1100, 0.6, 1024, 0.2
TILE_SIZE_GUARD = 16
SEED = 0
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
COLOURS = [(255, 40, 40), (40, 220, 40), (40, 120, 255), (255, 200, 0), (255, 0, 255), (0, 230, 230),
           (255, 128, 0), (160, 80, 255), (255, 255, 255)]


# ---------------------------------------------------------------- geometry

def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def gap(a, b):
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def geometric_select(boxes, geometric, width, height, anchor_box=None):
    """The one box (top1) satisfying the operation, or None."""
    if not boxes:
        return None
    op = geometric["op"]
    if op in ("largest", "smallest"):
        return sorted(boxes, key=area, reverse=op == "largest")[0]
    if op in ("longest", "shortest"):
        return sorted(boxes, key=lambda b: max(b[2] - b[0], b[3] - b[1]), reverse=op == "longest")[0]
    if op in ("extreme", "position"):
        sides = geometric["sides"]
        if op == "extreme" and len(sides) == 1 and sides[0] != "center":
            key = {"left": lambda b: centre(b)[0], "right": lambda b: -centre(b)[0],
                   "top": lambda b: centre(b)[1], "bottom": lambda b: -centre(b)[1]}[sides[0]]
            return sorted(boxes, key=key)[0]
        target = [width / 2, height / 2]
        for side in sides:
            if side == "left":
                target[0] = 0
            elif side == "right":
                target[0] = width
            elif side == "top":
                target[1] = 0
            elif side == "bottom":
                target[1] = height
        return sorted(boxes, key=lambda b: math.dist(centre(b), target))[0]
    if op in ("closest", "near") and anchor_box is not None:
        others = [b for b in boxes if iou(b, anchor_box) < 0.5]
        return sorted(others, key=lambda b: gap(b, anchor_box))[0] if others else None
    return None


# ---------------------------------------------------------------- base-model calls

CLASSIFIER_PROMPT = """You prepare text queries for an object detector that runs on overhead images (satellite, aerial or drone). \
Split the query into the object category and its conditions, and classify the conditions.

Fields, in this order:
1. "category": the kind of object the query asks for, as a short noun phrase without any condition. Keep standard \
class names whole ("storage tank", "ground track field", "fishing boat", "Boeing 737"). A size word is part of the \
category ONLY in these standard classes: "small vehicle", "large vehicle", "small car", "small aircraft". Every other \
size word is a condition: "small ship" = category "ship" + condition "small"; "small airplane" = "airplane" + "small". \
Drop articles, counts and phrases such as "in the image".
2. "conditions": the phrases of the query that restrict which objects of that category are wanted (empty list if none). \
Only these phrases are not conditions, because they single out nothing: "in the image", "in the frame", "visible", \
"can be seen", "in the group", "among the others". Every relation to an area or surface is a condition, even a common \
one: "on the tarmac", "on the water", "on the road", "in the parking area".
3. "condition_type", exactly one of:
   - "none": no condition; every object of the category is wanted.
   - "geometric": every condition can be computed from the boxes alone, i.e. it is one of
       (a) size superlative or comparative: largest, biggest, smallest, longest, shortest, widest, narrowest, larger, \
smaller (for one object);
       (b) extreme or absolute position in the image frame: leftmost, rightmost, topmost, bottommost, "furthest to \
the left", "closer / closest to the bottom (edge) of the image", "at the top / bottom / left / right / centre / \
top-left ... of the image", "north / south / east / west side" (north = top, south = bottom, east = right, west = left). \
The edges, borders, corners, sides and centre of the image are positions in the frame, never objects;
       (c) distance to another detectable object: "closest to / nearest to / near / next to / beside <object>", \
where <object> is a single thing a detector can box (a bus, a bridge, a tower), not an area or surface.
   - "visual": no ordinal or count, and at least one condition needs looking at the objects or their surroundings and \
no condition is geometric: colour, material, shape, orientation, state, damage, flooding, activity (parked, moving, \
docked), size words that are not part of the category name and not superlatives ("small ship", "large house"), and \
relations to areas or surfaces ("on the tarmac", "on the parking lot", "along the road", "inside the cul-de-sac", "near \
the buildings").
   - "mixed": at least one geometric condition and at least one visual condition (and no ordinal or count).
   - "other": anything else: ordinals ("second", "third from the left", "last"), counts ("two cars", "3 ships"), \
comparisons with or relations to specific other objects that are not distances ("between the two bridges", "directly \
underneath another court", "north of the river", "similar to the first one").
4. "operation": for "geometric" and "mixed", the geometric condition: "largest", "smallest", "longest", "shortest", \
"extreme" (the object furthest to one side: leftmost, bottom-most, closest to an image edge), "position" (at a side, \
corner or centre of the image), "closest" (closest or nearest to an object), "near" (near, next to, beside an object); \
otherwise "none". With several geometric conditions, give the superlative or extreme one ("the left-most tank in the \
top-left area" -> extreme, left).
5. "sides": for "extreme" and "position", the sides involved ("top", "bottom", "left", "right", "center"; two for a \
corner or e.g. middle-left = center + left); otherwise [].
6. "anchor": for "closest" and "near", the other object as a short noun phrase; otherwise "".

Examples:
"silo" -> {"category": "silo", "conditions": [], "condition_type": "none", "operation": "none", "sides": [], "anchor": ""}
"largest warehouse" -> {"category": "warehouse", "conditions": ["largest"], "condition_type": "geometric", \
"operation": "largest", "sides": [], "anchor": ""}
"The tent located in the lower right corner of the image." -> {"category": "tent", "conditions": ["in the lower right \
corner of the image"], "condition_type": "geometric", "operation": "position", "sides": ["bottom", "right"], "anchor": ""}
"The crane closer to the left edge of the image." -> {"category": "crane", "conditions": ["closer to the left edge of \
the image"], "condition_type": "geometric", "operation": "extreme", "sides": ["left"], "anchor": ""}
"The right-most small aircraft in the row." -> {"category": "small aircraft", "conditions": ["right-most"], \
"condition_type": "geometric", "operation": "extreme", "sides": ["right"], "anchor": ""}
"kiosk nearest to the fountain" -> {"category": "kiosk", "conditions": ["nearest to the fountain"], "condition_type": \
"geometric", "operation": "closest", "sides": [], "anchor": "fountain"}
"rusty silo" -> {"category": "silo", "conditions": ["rusty"], "condition_type": "visual", "operation": "none", \
"sides": [], "anchor": ""}
"tent pitched on the riverbank" -> {"category": "tent", "conditions": ["pitched on the riverbank"], "condition_type": \
"visual", "operation": "none", "sides": [], "anchor": ""}
"The small kiosk at the top of the image." -> {"category": "kiosk", "conditions": ["small", "at the top of the image"], \
"condition_type": "mixed", "operation": "position", "sides": ["top"], "anchor": ""}
"westernmost collapsed warehouse" -> {"category": "warehouse", "conditions": ["westernmost", "collapsed"], \
"condition_type": "mixed", "operation": "extreme", "sides": ["left"], "anchor": ""}
"second kiosk from the top" -> {"category": "kiosk", "conditions": ["second from the top"], "condition_type": "other", \
"operation": "none", "sides": [], "anchor": ""}

Query: "{query}"
Reply with the JSON object only."""

CLASSIFIER_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string"},
        "conditions": {"type": "array", "items": {"type": "string"}},
        "condition_type": {"type": "string", "enum": ["none", "geometric", "visual", "mixed", "other"]},
        "operation": {"type": "string", "enum": ["none", "largest", "smallest", "longest", "shortest", "extreme",
                                                 "position", "closest", "near"]},
        "sides": {"type": "array", "items": {"type": "string", "enum": ["top", "bottom", "left", "right", "center"]}},
        "anchor": {"type": "string"},
    },
    "required": ["category", "conditions", "condition_type", "operation", "sides", "anchor"],
    "additionalProperties": False,
}
NUMBER_PROMPT = ("Numbered boxes are drawn on this overhead image. Which numbered box contains the {text}? "
                 "If none of the boxes contains it, answer 0. Answer with the number only.")
SHEET_PROMPT = ("The first image is an overhead image with numbered boxes; the second shows a zoomed view of each "
                "numbered box. Which numbered box contains the {text}? If none of the boxes contains it, answer 0. "
                "Answer with the number only.")


class BaseModel:
    """Greedy, thinking-off requests to the resident server's unadapted base model."""

    def __init__(self, config, session=None):
        base = config["resident_base_url"].rstrip("/")
        self.url = base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")
        self.model = config["resident_model"]
        self.timeout = float(config.get("selector_timeout", 900))
        self.session = session or requests.Session()
        self.session.trust_env = False

    def chat(self, content, max_tokens=1, logprobs=True, schema=None):
        body = {"model": self.model, "messages": [{"role": "user", "content": content}], "n": 1, "stream": False,
                "max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0, "top_k": -1, "seed": SEED,
                "chat_template_kwargs": {"enable_thinking": False}}
        if logprobs:
            body.update(logprobs=True, top_logprobs=20)
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "query_parse", "schema": schema}}
        response = self.session.post(self.url, json=body, timeout=self.timeout)
        response.raise_for_status()
        return response.json()["choices"][0]


def classify(base, text):
    """The parsed classifier reply: dict(kind, category, op, sides, anchor) with kind in none / geometric / visual /
    mixed / other ("other" also when a geometric operation lacks its sides or anchor)."""
    choice = base.chat([{"type": "text", "text": CLASSIFIER_PROMPT.replace("{query}", text)}], max_tokens=300,
                       logprobs=False, schema=CLASSIFIER_SCHEMA)
    reply = json.loads(choice["message"]["content"])
    kind, op = reply["condition_type"], reply.get("operation", "none")
    out = dict(kind=kind, category=(reply.get("category") or "").strip(), op=op,
               sides=[s for s in reply.get("sides") or [] if s in ("top", "bottom", "left", "right", "center")],
               anchor=(reply.get("anchor") or "").strip(), conditions=reply.get("conditions") or [])
    if kind in ("geometric", "mixed") and (op == "none" or op in ("extreme", "position") and not out["sides"]
                                          or op in ("closest", "near") and not out["anchor"]):
        out["kind"] = "other"
    if not out["category"]:
        out["kind"] = "other"
    return out


def number_probs(choice, k):
    scores = {}
    for item in choice["logprobs"]["content"][0]["top_logprobs"]:
        token = item["token"].strip()
        if token.isdigit() and int(token) <= k:
            scores[token] = max(scores.get(token, -1e9), item["logprob"])
    if not scores:
        return None
    top = max(scores.values())
    total = sum(math.exp(v - top) for v in scores.values())
    return {str(i): math.exp(scores[str(i)] - top) / total if str(i) in scores else 0.0 for i in range(k + 1)}


# ---------------------------------------------------------------- rendering

def _font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def data_url(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def numbered_image(path, boxes, numbers, longest=1280):
    with Image.open(path) as source:
        image = source.convert("RGB")
    scale = min(1.0, longest / max(image.size))
    if scale < 1.0:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    draw = ImageDraw.Draw(image)
    width = max(2, round(max(image.size) / 400))
    font = _font(max(14, round(max(image.size) / 45)))
    scaled = [[v * scale for v in box] for box in boxes]
    for b, number in zip(scaled, numbers):
        draw.rectangle(b, outline=COLOURS[(number - 1) % len(COLOURS)], width=width)
    placed = []
    for b, number in zip(scaled, numbers):
        label = str(number)
        tw, th = draw.textbbox((0, 0), label, font=font)[2:]
        w, h = tw + 6, th + 4
        spots = [(b[0], b[1] - h), (b[0], b[1]), (b[0], b[3]), (b[2] - w, b[1] - h), (b[2] - w, b[3] - h)]
        free = [(x, y) for x, y in spots if 0 <= x and x + w <= image.width and 0 <= y and y + h <= image.height
                and all(x + w <= px or px + pw <= x or y + h <= py or py + ph <= y for px, py, pw, ph in placed)]
        x, y = free[0] if free else (min(max(0, b[0]), image.width - w), min(max(0, b[1]), image.height - h))
        placed.append((x, y, w, h))
        draw.rectangle([x, y, x + w, y + h], fill=COLOURS[(number - 1) % len(COLOURS)])
        draw.text((x + 3, y + 1), label, fill=(0, 0, 0), font=font)
    return image


def crop_with_context(image, box, side=256, context=2.0, minimum=64):
    cx, cy = centre(box)
    half = min(max(minimum, context * max(box[2] - box[0], box[3] - box[1])), max(image.size)) / 2
    x0 = min(max(0.0, cx - half), max(0.0, image.width - 2 * half)) if 2 * half <= image.width \
        else (image.width - 2 * half) / 2
    y0 = min(max(0.0, cy - half), max(0.0, image.height - 2 * half)) if 2 * half <= image.height \
        else (image.height - 2 * half) / 2
    window = [x0, y0, x0 + 2 * half, y0 + 2 * half]
    crop = image.crop([round(v) for v in window]).resize((side, side), Image.LANCZOS)
    scale = side / (2 * half)
    ImageDraw.Draw(crop).rectangle([(box[0] - window[0]) * scale, (box[1] - window[1]) * scale,
                                    (box[2] - window[0]) * scale, (box[3] - window[1]) * scale],
                                   outline=(255, 40, 40), width=3)
    return crop


def crops_sheet(path, boxes, numbers, side=256, columns=3):
    with Image.open(path) as source:
        image = source.convert("RGB")
    rows = math.ceil(len(boxes) / columns)
    sheet = Image.new("RGB", (columns * side, rows * (side + 30)), "white")
    draw = ImageDraw.Draw(sheet)
    font = _font(22)
    for i, (box, number) in enumerate(zip(boxes, numbers)):
        x, y = (i % columns) * side, (i // columns) * (side + 30)
        draw.text((x + 6, y + 2), str(number), fill=(0, 0, 0), font=font)
        sheet.paste(crop_with_context(image, box, side), (x, y + 30))
    return sheet


def numbered_check(base, image, boxes, text):
    """Averaged probabilities over views A, B (renumbered), C (with crops): [p(box 0), ..., p(box k-1), p(none)]."""
    k = len(boxes)
    forward = list(range(1, k + 1))
    total, used = [0.0] * (k + 1), 0
    for view, numbers in (("A", forward), ("B", forward[::-1]), ("C", forward)):
        content = [{"type": "image_url", "image_url": {"url": data_url(numbered_image(image, boxes, numbers))}}]
        prompt = NUMBER_PROMPT
        if view == "C":
            content.append({"type": "image_url", "image_url": {"url": data_url(crops_sheet(image, boxes, numbers))}})
            prompt = SHEET_PROMPT
        content.append({"type": "text", "text": prompt.format(text=text)})
        probs = number_probs(base.chat(content), k)
        if probs is None:
            continue
        for i in range(k):
            total[i] += probs[str(numbers[i])]
        total[k] += probs["0"]
        used += 1
    return [v / used for v in total] if used else None


# ---------------------------------------------------------------- recovery

def _top_entries(selected, predictions):
    """(model, box entry) for the distinct top boxes of the pool: the router's pick first, then slot order; at most 9."""
    order = ([selected] if selected in predictions else []) + [m for m in SLOT_ORDER if m != selected]
    out = []
    for model in order:
        boxes = (predictions.get(model) or {}).get("boxes") or []
        if boxes and all(iou(boxes[0]["bbox"], o["bbox"]) < 0.5 for _, o in out):
            out.append((model, boxes[0]))
    return out[:MAX_BOXES]


def dense_or_tiny(boxes):
    if not boxes:
        return False
    sides = sorted(area(b) ** 0.5 for b in boxes)
    middle = len(sides) // 2
    median = sides[middle] if len(sides) % 2 else (sides[middle - 1] + sides[middle]) / 2
    return len(boxes) >= DENSE_BOXES or median < TINY_SIDE


def _starts(length):
    if length <= TILE_SIDE:
        return [0]
    stride = int(TILE_SIDE * (1 - TILE_OVERLAP))
    return list(range(0, length - TILE_SIDE, stride)) + [length - TILE_SIDE]


def tile_windows(width, height):
    """(x1, y1, x2, y2) windows: 2x2 at 60% per side up to SMALL_IMAGE px, else TILE_SIDE windows with overlap."""
    if max(width, height) <= SMALL_IMAGE:
        tw, th = math.ceil(width * SMALL_TILE_FRACTION), math.ceil(height * SMALL_TILE_FRACTION)
        return [(0, 0, tw, th), (width - tw, 0, width, th), (0, height - th, tw, height),
                (width - tw, height - th, width, height)]
    return [(x, y, min(width, x + TILE_SIDE), min(height, y + TILE_SIDE))
            for y in _starts(height) for x in _starts(width)]


def _overlaps(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iou(a, b) >= 0.5 or inter >= 0.7 * min(area(a), area(b))


def merge_tiles(entries, tile_entries):
    """The full-image entries, then tile entries (largest first) that overlap none of the kept boxes and are at most
    TILE_SIZE_GUARD times the median full-image box area."""
    kept = list(entries)
    areas = sorted(area(e["bbox"]) for e in entries)
    middle = len(areas) // 2
    median = (areas[middle] if len(areas) % 2 else (areas[middle - 1] + areas[middle]) / 2) if areas else None
    limit = TILE_SIZE_GUARD * median if areas else None
    for entry in sorted(tile_entries, key=lambda e: -area(e["bbox"])):
        if limit is not None and area(entry["bbox"]) > limit:
            continue
        if not any(_overlaps(entry["bbox"], k["bbox"]) for k in kept):
            kept.append(entry)
    return kept


def recover_list(arguments, response, selected, size, run_tile, render, log):
    """Same-detector tiling of a dense or tiny list. run_tile(model, window) -> box entries in full-image pixels."""
    log["path"] = "list"
    entries = response.get("boxes") or []
    if selected not in LIST_DETECTORS:
        log["result"] = "kept (the pick is not a detector)"
        return response
    if not dense_or_tiny([e["bbox"] for e in entries]):
        log["result"] = "kept (not dense or tiny)"
        return response
    windows = tile_windows(*size)
    tile_entries = []
    try:
        for window in windows:
            tile_entries += run_tile(selected, window)
    except Exception as exc:
        log.update(result="kept (a tile failed)", tile_error=f"{type(exc).__name__}: {exc}")
        return response
    merged = merge_tiles(entries, tile_entries)
    log.update(tiles=len(windows), tile_boxes=len(tile_entries), added=len(merged) - len(entries))
    if len(merged) == len(entries):
        log["result"] = "kept (tiles added nothing)"
        return response
    log["result"] = f"added {len(merged) - len(entries)} tile boxes"
    return render(merged, selected)


def recover(arguments, response, selected, predictions, size, config, run_sub, render, event, run_tile):
    """The recovered response for a top1 call, or a dense / tiny list (or the original one). run_sub(text, top1) ->
    (response, event) runs the same routing with recovery off; render(entries, model) -> a response with those box
    entries; run_tile(model, window) -> that detector's box entries on a tile, in full-image pixels."""
    log = event["recovery"] = dict(version=2, enabled=True, original_model=selected,
                                   original_boxes=[b["bbox"] for b in response.get("boxes") or []])
    if response.get("error_code") not in (0, 4):
        log["skipped"] = "routing error"
        return response
    if not arguments.get("top1"):
        return recover_list(arguments, response, selected, size, run_tile, render, log)
    base = BaseModel(config)
    width, height = size
    try:
        parse = log["classification"] = classify(base, arguments["text"])
    except Exception as exc:  # the grounding path still runs
        parse = None
        log["classification_error"] = f"{type(exc).__name__}: {exc}"
    if parse and parse["kind"] == "geometric":
        try:
            category, category_event = run_sub(parse["category"], False)
            log["category_request"] = dict(text=parse["category"], model=category_event.get("selected_model"),
                                           n_boxes=len(category.get("boxes") or []))
            if category.get("error_code") in (0, 4):
                entries = category.get("boxes") or []
                anchor = None
                if parse["op"] in ("closest", "near"):
                    anchor_response, _ = run_sub(parse["anchor"], True)
                    if anchor_response.get("error_code") not in (0, 4):
                        raise RuntimeError("anchor request failed")
                    anchor = (anchor_response.get("boxes") or [{}])[0].get("bbox")
                    log["anchor_box"] = anchor
                chosen = None
                if entries and (anchor is not None or parse["op"] not in ("closest", "near")):
                    chosen = geometric_select([e["bbox"] for e in entries], parse, width, height, anchor)
                if chosen is not None:
                    entry = next(e for e in entries if e["bbox"] == chosen)
                    log.update(path="geometric", result=chosen)
                    return render([entry], category_event.get("selected_model"))
                log["geometric_fallback"] = "no category box" if not entries else "no anchor box"
            else:
                log["geometric_error"] = "category request failed"
        except Exception as exc:
            log["geometric_error"] = f"{type(exc).__name__}: {exc}"
    log["path"] = "grounding"
    original = response.get("boxes") or []
    if original and any(iou(original[0]["bbox"], prediction["boxes"][0]["bbox"]) >= 0.5
                        for model, prediction in predictions.items() if model != selected and prediction.get("boxes")):
        log["result"] = "kept (another candidate agrees)"
        return response
    tops = _top_entries(selected, predictions)
    if not tops:
        log["result"] = "kept (no candidate box)"
        return response
    boxes = [entry["bbox"] for _, entry in tops]
    try:
        probs = log["check_probabilities"] = numbered_check(base, arguments["image"], boxes, arguments["text"])
    except Exception as exc:
        log.update(result="kept (check failed)", check_error=f"{type(exc).__name__}: {exc}")
        return response
    if probs is None:
        log["result"] = "kept (no usable check answer)"
        return response
    best = max(range(len(boxes)), key=lambda i: probs[i])
    model, entry = tops[best]
    if model == selected and original and entry["bbox"] == original[0]["bbox"]:
        log["result"] = "kept (the check chose the router's box)"
        return response
    log["result"] = dict(switched_to=model, box=entry["bbox"])
    return render([entry], model)
