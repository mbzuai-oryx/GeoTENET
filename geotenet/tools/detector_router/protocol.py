"""Hashing, file and box helpers shared by the TextToBbox router (routing.py, router_serving.py)."""

import hashlib
import json
import math
from pathlib import Path

SEED = 20260915
SAM_FULL = "sam3_self_exemplar_10_50"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def validate_boxes(boxes, size, top1=False):
    if not isinstance(boxes, list):
        raise ValueError("Missing boxes are not an empty result")
    if top1 and len(boxes) > 1:
        raise ValueError("Multiple boxes in top1 result")
    for box in boxes:
        xy = box.get("bbox")
        if (not isinstance(xy, list) or len(xy) != 4 or
                any(type(v) not in (float, int) or not math.isfinite(v) for v in xy)):
            raise ValueError("Malformed coordinates")
        if not (0 <= xy[0] < xy[2] <= size[0] and 0 <= xy[1] < xy[3] <= size[1]):
            raise ValueError("Box outside original image or degenerate")
