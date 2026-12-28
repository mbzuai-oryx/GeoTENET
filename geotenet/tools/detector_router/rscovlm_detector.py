"""RSCoVLM-7B-2512 as a candidate detector of the TextToBbox router."""
import json
import math
import re

import requests
from PIL import Image

MIN_PIXELS, MAX_PIXELS, FACTOR = 224 * 224, 1008 * 1008, 28
SYSTEM_PLAIN = ("As an AI assistant, you specialize in accurate image object detection, delivering coordinates in plain text "
                "format 'x1,y1,x2,y2 object'.")
REC_TEMPLATE = "find the {text}"
DET_TEMPLATE = ("Locate every item from the category list in the image and output the coordinates in JSON format. "
                "The category set includes {text}.")
NONE_RE = re.compile(r"there (?:are|is) none", re.I)
PLAIN_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*(.*?)\s*$")


def parse_plain(text):
    """'x1,y1,x2,y2 label' per line -> (boxes, labels). 'There are none.' -> ([], [])."""
    boxes, labels = [], []
    if NONE_RE.search(text or ""):
        return boxes, labels
    for line in (text or "").splitlines():
        m = PLAIN_RE.match(line)
        if m:
            boxes.append([float(m.group(i)) for i in range(1, 5)])
            labels.append(m.group(5))
    return boxes, labels


def parse_json(text):
    """```json [{"bbox_2d": [x1,y1,x2,y2], "label": ...}] ``` -> (boxes, labels); tolerant to fences and trailing text."""
    boxes, labels = [], []
    if NONE_RE.search(text or ""):
        return boxes, labels
    body = text or ""
    fence = re.search(r"```(?:json)?\s*(.*?)```", body, re.S)
    if fence:
        body = fence.group(1)
    start, end = body.find("["), body.rfind("]")
    items = None
    if start != -1 and end > start:
        try:
            items = json.loads(body[start:end + 1])
        except ValueError:
            items = None
    if items is None:  # salvage individual objects
        items = []
        for m in re.finditer(r"\{[^{}]*\}", body):
            try:
                items.append(json.loads(m.group(0)))
            except ValueError:
                pass
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        b = it.get("bbox_2d") or it.get("bbox")
        if isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b):
            boxes.append([float(v) for v in b])
            labels.append(str(it.get("label", "")))
    return boxes, labels


def rescale(boxes, resized_wh, original_wh):
    rw, rh = resized_wh
    ow, oh = original_wh
    out = []
    for x1, y1, x2, y2 in boxes:
        bx = [x1 * ow / rw, y1 * oh / rh, x2 * ow / rw, y2 * oh / rh]
        bx = [min(max(bx[0], 0.0), ow), min(max(bx[1], 0.0), oh), min(max(bx[2], 0.0), ow), min(max(bx[3], 0.0), oh)]
        if bx[2] > bx[0] and bx[3] > bx[1]:
            out.append([round(v, 2) for v in bx])
    return out


def build_messages(mode, image_path, text):
    user = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file://" + image_path}},
                                        {"type": "text", "text": (REC_TEMPLATE if mode == "rec" else DET_TEMPLATE).format(text=text)}]}
    if mode == "rec":
        return [{"role": "system", "content": SYSTEM_PLAIN}, user]
    return [user]


MAX_TOKENS = 2048
STORED_CHARS = 4000     # the reply is parsed from its first 4000 characters
MAX_RATIO = 200         # qwen_vl_utils


def smart_resize(height, width, factor=FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    """qwen_vl_utils.smart_resize (not installed in the serving environment): the reply's coordinate frame."""
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(f"absolute aspect ratio must be smaller than {MAX_RATIO}")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def boxes_from_reply(raw, top1, resized, original):
    """Original-pixel [x1, y1, x2, y2] boxes of a reply."""
    raw = (raw or "")[:STORED_CHARS]
    boxes, _ = parse_plain(raw) if top1 else parse_json(raw)
    if not boxes and not NONE_RE.search(raw):
        boxes, _ = parse_json(raw) if top1 else parse_plain(raw)
    return rescale(boxes, tuple(resized), tuple(original))


def request(model, image_path, text, top1):
    return {"model": model, "messages": build_messages("rec" if top1 else "det", image_path, text), "n": 1,
            "max_tokens": MAX_TOKENS, "temperature": 0.0, "repetition_penalty": 1.0, "seed": 0,
            "mm_processor_kwargs": {"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS}}


def predict(endpoint, model, image_path, text, top1, timeout=180, session=None):
    """A detector response for the TextToBbox router: boxes without scores (RSCoVLM gives none)."""
    session = session or requests
    response = session.post(endpoint.rstrip("/") + "/chat/completions", json=request(model, image_path, text, top1),
                            timeout=timeout, proxies={"http": "", "https": ""})
    response.raise_for_status()
    choice = response.json()["choices"][0]
    raw = choice["message"].get("content") or ""
    with Image.open(image_path) as image:
        width, height = image.size
    resized_height, resized_width = smart_resize(height, width)
    boxes = boxes_from_reply(raw, top1, (resized_width, resized_height), (width, height))
    if top1:
        boxes = boxes[:1]
    lines = ["(" + ",".join(str(int(v)) for v in box) + "), confidence unavailable" for box in boxes]
    return {"error_code": 0 if boxes else 4, "text": "\n".join(lines) or "no detections found",
            "boxes": [{"bbox": box, "score": None, "label": text} for box in boxes], "valid_empty": not boxes,
            "rscovlm_reply": raw[:STORED_CHARS], "rscovlm_finish": choice.get("finish_reason")}
