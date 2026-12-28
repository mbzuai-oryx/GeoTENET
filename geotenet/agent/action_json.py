"""Reading the "actions" array of an executor reply (base_inferencer, dynamic_batch_manager, tasks/rsagent)."""
import json
import re


def actions_by_json(text):
    """The first "actions" array of an executor reply that is valid JSON (a non-empty list of objects), read by a JSON
    decoder, else None. extract_actions' pattern reads lists nested at most four deep and counts brackets inside strings."""
    for m in re.finditer(r'"actions"\s*:\s*(?=\[)', text or ""):
        try:
            value, _ = json.JSONDecoder().raw_decode(text, m.end())
        except ValueError:
            continue
        if isinstance(value, list) and value and all(isinstance(a, dict) for a in value):
            return value
    return None
