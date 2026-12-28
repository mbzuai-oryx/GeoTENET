"""Building tables of (pre, post) image pairs, shared by ChangeDetection and RegionAttributeDescription."""
import copy
import json
from pathlib import Path


def load_index(path):
    """Prebuilt tables by pixel key: a file {key: table} (the benchmark's building_tables.json) or an index {key: table
    file} (relative paths resolved against the index's folder); empty when path is '', 'none' or missing."""
    if not path or str(path).lower() == "none" or not Path(path).is_file():
        return {}
    index = json.loads(Path(path).read_text())
    return {key: value if isinstance(value, dict) else
            str(Path(path).parent / value) if not Path(value).is_absolute() else value for key, value in index.items()}


def table_for(key, index):
    """The prebuilt table of a pair (pixel key); LookupError when there is none."""
    path = index.get(key) or index.get(key[:40])
    if isinstance(path, dict):
        return copy.deepcopy(path)
    if path and Path(path).exists():
        return json.loads(Path(path).read_text())
    # The tool's error text, as the agent sees it (ChangeDetection returns "Error in ChangeDetection: <this>").
    raise LookupError("no building table for this image pair and live building is disabled")
