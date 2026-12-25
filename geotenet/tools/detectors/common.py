"""Small standard-library helpers shared by the detector backends."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def validate_prediction(value):
    """A detector prediction: a JSON-serializable object with finite, non-empty XYXY boxes, not truncated."""
    if not isinstance(value, dict):
        raise ValueError("Adapter must return an object")
    canonical(value)
    if "count" in value and value["count"] is not None:
        count = value["count"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("Count must be a nonnegative integer, not a coerced float")
    for box in value.get("boxes", []):
        coords = box.get("bbox") if isinstance(box, dict) else box
        if not isinstance(coords, (list, tuple)) or len(coords) != 4:
            raise ValueError("Invalid box shape")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in coords):
            raise ValueError("Non-finite box coordinate")
        if coords[0] >= coords[2] or coords[1] >= coords[3]:
            raise ValueError("Zero-area or inverted box")
    if value.get("truncated"):
        raise ValueError("Model output was truncated")
    return value
