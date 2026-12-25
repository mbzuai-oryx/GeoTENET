"""ChangeDetection answers from a building table read by Qwen."""
import base64
import hashlib
import io
import json
import re

import numpy as np

# model-card non-thinking sampling for Qwen3.8, seed 0, thinking off, native image size
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0)
MM_SIZE = {"size": {"longest_edge": 16777216, "shortest_edge": 65536}}
DAMAGE = ("no-damage", "minor-damage", "major-damage", "destroyed")

INSTRUCTIONS = 'You answer a change-detection query about a pair of satellite images of the same place: a PRE image (before a disaster) and a POST image (after it). Both images are attached, PRE first.\nAn automatic building detector has analysed the pair. It found the buildings in the PRE image and gave each one a damage class from the POST image. All buildings are intact in the PRE image; the damage class describes their state in the POST image. Its output is the building table at the end, in JSON.\n\nTABLE STRUCTURE\n{\n  "summary": {\n    "total": <number of buildings found>,\n    "by_damage": {"no-damage": <count>, "minor-damage": <count>, "major-damage": <count>, "destroyed": <count>},\n    "by_quadrant": {"top-left": {<damage class>: <count>, ...}, "top-right": {...}, "bottom-left": {...}, "bottom-right": {...}},\n    "by_half": {"upper": {<damage class>: <count>, ...}, "lower": {...}, "left": {...}, "right": {...}}\n  },\n  "buildings": [\n    {"id": <building number>, "box": [x1, y1, x2, y2], "centroid": [x, y], "area_px": <area in pixels>, "damage": <damage class>, "confidence": <0 to 1>},\n    ...\n  ]\n}\n- box: the building\'s bounding box in image pixel coordinates (origin at the top-left corner, x to the right, y down).\n- centroid: the centre of the building\'s pixels, in the same coordinates.\n- damage: one of "no-damage", "minor-damage", "major-damage", "destroyed".\n- confidence: the detector\'s probability for that damage class.\n- by_quadrant and by_half: counts per image quarter and per image half (split at the image centre), assigned by centroid.\n\nEXAMPLE (format only, not the table for this query)\n{"summary": {"total": 2, "by_damage": {"no-damage": 1, "minor-damage": 0, "major-damage": 0, "destroyed": 1}, "by_quadrant": {"top-left": {"no-damage": 1, "minor-damage": 0, "major-damage": 0, "destroyed": 0}, "top-right": {"no-damage": 0, "minor-damage": 0, "major-damage": 0, "destroyed": 0}, "bottom-left": {"no-damage": 0, "minor-damage": 0, "major-damage": 0, "destroyed": 0}, "bottom-right": {"no-damage": 0, "minor-damage": 0, "major-damage": 0, "destroyed": 1}}, "by_half": {"upper": {"no-damage": 1, "minor-damage": 0, "major-damage": 0, "destroyed": 0}, "lower": {"no-damage": 0, "minor-damage": 0, "major-damage": 0, "destroyed": 1}, "left": {"no-damage": 1, "minor-damage": 0, "major-damage": 0, "destroyed": 0}, "right": {"no-damage": 0, "minor-damage": 0, "major-damage": 0, "destroyed": 1}}},\n "buildings": [\n  {"id": 1, "box": [120, 40, 158, 77], "centroid": [139.2, 58.5], "area_px": 1180, "damage": "no-damage", "confidence": 0.91},\n  {"id": 2, "box": [610, 702, 640, 731], "centroid": [625.0, 716.3], "area_px": 690, "damage": "destroyed", "confidence": 0.74}\n ]}\n\nKNOWN LIMITS OF THE DETECTOR\nIt misses some very small buildings, may merge touching buildings into one entry, and its damage class is sometimes wrong (mostly minor-damage vs no-damage, and major-damage vs minor-damage or destroyed).\n\nHOW TO ANSWER\n- Answer the query from the table. Use the damage classes, date and image region exactly as the query asks. The buildings of the PRE image are the population for both dates unless the query says otherwise; a destroyed building still counts as a building.\n- Give exactly what the query asks for: a number for "how many" questions, the buildings\' boxes ({boxes}) when they must be detected, identified, located or listed, their centroids ({centroids}) when centroids are asked, per-class or per-quadrant counts when asked, and a short description in plain sentences for open-ended questions. If the query asks for several things, give all of them.\n- Never write boxes, centroids or counts of buildings yourself: write {boxes}, {centroids} or {count} (exactly as shown, without brackets around them) and say which buildings they are; the tool inserts the exact values from the table. Numbers copied from the summary are fine.\n- Say which buildings with "select" (damage classes, image region, the k largest). Use "ids" only for buildings that "select" cannot describe, for example ones you pick by their shape or surroundings in the images.\n- Use the images for what the table does not show, such as shapes, surroundings and visible changes (for example flooding).\n- If the table and the images cannot answer part of the query, say so briefly.\n\nOUTPUT\nEnd your reply with one line that contains only this JSON object:\n{"answer": "<your answer as a string>", "select": {"damage": <"all" or a list of damage classes>, "region": <null or "upper", "lower", "left", "right", "top-left", "top-right", "bottom-left", "bottom-right">, "largest": <null or k>}}\nor, when "select" cannot describe the buildings: {"answer": "<your answer as a string>", "ids": [<building ids>]}\nRegions split the image at its centre and use the building centroid. Leave "select" and "ids" out when the answer contains no {boxes}, {centroids} or {count}.\nExamples:\n{"answer": "{count} buildings are destroyed: {boxes}", "select": {"damage": ["destroyed"], "region": null, "largest": null}}\n{"answer": "The building next to the pool is {boxes}", "ids": [7]}'


def pixel_key(pre, post):
    """Content key of a pair: SHA-256 over the decoded RGB pixels (the key of the prebuilt building tables)."""
    from PIL import Image
    h = hashlib.sha256()
    for path in (pre, post):
        with Image.open(path) as im:
            img = np.asarray(im.convert("RGB"))
        h.update(np.ascontiguousarray(img).tobytes()); h.update(str(img.shape).encode())
    return h.hexdigest()


def centre(table):
    """Image centre (x, y) from the table's image_size; halves and regions split here (512, 512 for 1024 x 1024)."""
    width, height = table.get("image_size") or (1024, 1024)
    return width / 2, height / 2


def table_json(table):
    """The building table as Qwen sees it: summary (total, by_damage, by_quadrant, by_half) and one line per building."""
    rows = [dict(id=b["id"], box=b["box"], centroid=b["centroid"], area_px=b["area_px"], damage=b["damage"], confidence=b.get("confidence"))
            for b in table["buildings"] if not b.get("post_nodata")]
    sm = table.get("summary") or {}
    summary = dict(total=len(rows), by_damage=sm.get("by_damage") or {c: sum(r["damage"] == c for r in rows) for c in DAMAGE}, by_quadrant=sm.get("by_quadrant"))
    cx, cy = centre(table)
    side = {"upper": lambda b: b["centroid"][1] < cy, "lower": lambda b: b["centroid"][1] >= cy, "left": lambda b: b["centroid"][0] < cx, "right": lambda b: b["centroid"][0] >= cx}
    summary["by_half"] = {h: {c: sum(r["damage"] == c and f(r) for r in rows) for c in DAMAGE} for h, f in side.items()}
    return ('{"summary": ' + json.dumps(summary) + ',\n "buildings": [\n' + ",\n".join("  " + json.dumps(r) for r in rows) + ("\n" if rows else "") + " ]}")


def prompt(table, query):
    return INSTRUCTIONS + "\n\nBUILDING TABLE\n" + table_json(table) + f"\n\nQUERY: {query}"


def data_url(path):
    """PNG of the image's RGB pixels only (no metadata such as a tRNS chunk, so pixel-identical files encode the same)."""
    from PIL import Image
    with Image.open(path) as im:
        pixels = np.asarray(im.convert("RGB"))
    buf = io.BytesIO(); Image.fromarray(pixels).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def request_body(model, pre, post, table, query, max_tokens=32768, seed=0):
    """OpenAI-style chat request for the Qwen base model (one user message: pre image, post image, prompt)."""
    content = [{"type": "image_url", "image_url": {"url": data_url(p)}} for p in (pre, post)] + [{"type": "text", "text": prompt(table, query)}]
    return {"model": model, "messages": [{"role": "user", "content": content}], "n": 1, "seed": seed, **SAMPLING, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}, "mm_processor_kwargs": MM_SIZE}


def final_json(text):
    """The last {"answer": ...} object of a reply (None if absent or broken)."""
    for m in reversed(list(re.finditer(r'\{\s*"answer"\s*:', text or ""))):
        try:
            obj = json.JSONDecoder().raw_decode(text[m.start():])[0]
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue
    return None


def expand(table, text):
    """The answer string the agent receives: {boxes} / {centroids} / {count} replaced by the chosen buildings' exact
    values. A list of "ids" wins, else the "select" filter (damage, region, largest), else no buildings."""
    obj = final_json(text)
    if obj is None:
        return None
    ans = re.sub(r"\[\s*(\{(?:boxes|centroids)\})\s*\]", r"\1", str(obj.get("answer")))  # a bracketed placeholder would nest the list
    if "{boxes}" not in ans and "{centroids}" not in ans and "{count}" not in ans:
        return ans
    t = [b for b in table["buildings"] if not b.get("post_nodata")]
    select = obj.get("select") if isinstance(obj.get("select"), dict) else {}
    ids = obj.get("ids") if isinstance(obj.get("ids"), list) else select.get("ids") if isinstance(select.get("ids"), list) else None
    if ids is not None or not select:
        chosen = [b for i in (ids or []) for b in t if b["id"] == int(i)]
    else:
        dmg = select.get("damage", "all")
        chosen = [b for b in t if dmg in ("all", None) or b["damage"] in (dmg if isinstance(dmg, list) else [dmg])]
        reg = select.get("region")
        if reg:
            up, left = "top" in reg or reg == "upper", "left" in reg
            cx, cy = centre(table)
            chosen = [b for b in chosen if (reg in ("left", "right") or (b["centroid"][1] < cy) == up) and (reg in ("upper", "lower") or (b["centroid"][0] < cx) == left)]
        if select.get("largest"):
            chosen = sorted(chosen, key=lambda b: -b["area_px"])[:int(select["largest"])]
    return (ans.replace("{boxes}", json.dumps([b["box"] for b in chosen])).replace("{centroids}", json.dumps([b["centroid"] for b in chosen]))
            .replace("{count}", str(len(chosen))))
