"""OSM tag check for AddPoisLayer queries, against the iD editor's tagging presets."""
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DATA = Path(__file__).resolve().parent
GENERIC_VALUES = {"*", "yes"}


def _words(text: str) -> str:
    """Lower-case words with simple plurals made singular, so 'Zoos', 'zoo' and 'bus_stops' match the presets."""
    words = []
    for word in re.sub(r"[^a-z0-9]+", " ", str(text).lower().replace("_", " ")).split():
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes")):
            word = word[:-2]
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return " ".join(words)


@lru_cache(maxsize=1)
def _presets():
    presets = json.loads((DATA / "presets.min.json").read_text())
    names = json.loads((DATA / "en.min.json").read_text())["en"]["presets"]["presets"]
    known, wildcard_keys, feature_keys, entries = set(), set(), set(), []
    for preset_id, preset in presets.items():
        tags = {**preset.get("tags", {}), **preset.get("addTags", {})}
        for key, value in tags.items():
            known.add((key, value))
            if value == "*":
                wildcard_keys.add(key)
        feature_keys.update(preset.get("tags", {}))
        text = names.get(preset_id, {})
        levels = ([text.get("name", "")], (text.get("aliases") or "").split("\n"), (text.get("terms") or "").split(","))
        entries.append((text.get("name", preset_id), tags, set(preset.get("tags", {}).items()),
                        [{_words(t) for t in level if t.strip()} for level in levels]))
    return known, wildcard_keys, feature_keys, entries


def is_known(key: str, value: Any) -> bool:
    known, wildcard_keys, _, _ = _presets()
    if value is True or value == "*":
        return key in wildcard_keys
    return isinstance(value, str) and (key, value) in known


def lookup(concept: str) -> List[Tuple[int, str, str, str, bool]]:
    """Tags of the presets that match the concept: [(level, key, value, preset name, whether the pair is among the
    preset's own tags rather than its addTags)]. Levels: 0 name, 1 alias, 2 a name containing all the concept's words
    ('Hospital Grounds' for 'hospital'), 3 search term."""
    target = _words(concept)
    if not target:
        return []
    *_, entries = _presets()
    words = set(target.split())
    found = []
    for name, tags, primary, levels in entries:
        if target in levels[0]:
            level = 0
        elif target in levels[1]:
            level = 1
        elif any(words <= set(n.split()) for n in levels[0]):
            level = 2
        elif target in levels[2]:
            level = 3
        else:
            level = None
        if level is not None:
            found += [(level, key, value, name, (key, value) in primary)
                      for key, value in tags.items() if value not in GENERIC_VALUES]
    return sorted(dict.fromkeys(found), key=lambda c: c[0])


@dataclass
class Grounding:
    query: Any
    changes: List[Dict[str, str]] = field(default_factory=list)      # {"from": "k=v", "to": "k=v", "preset": name}
    unresolved: List[Dict[str, Any]] = field(default_factory=list)   # {"tag": "k=v", "candidates": ["k=v", ...]}
    wildcards: List[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.changes or self.wildcards)

    def note(self) -> str:
        """One line for the observation; empty when nothing the executor should know about was changed."""
        parts = [f"{c['from']} is not a tag in the OSM tagging presets; used {c['to']} (preset '{c['preset']}')"
                 for c in self.changes]
        return ("Note: " + "; ".join(parts) + ".") if parts else ""

    def record(self) -> Dict[str, Any]:
        return dict(query=self.query, changes=self.changes, unresolved=self.unresolved, wildcards=self.wildcards)


def _single(pool) -> Optional[Tuple[str, str, str]]:
    pairs = list(dict.fromkeys((c[1], c[2]) for c in pool))
    if len(pairs) != 1:
        return None
    return (*pairs[0], next(c[3] for c in pool if (c[1], c[2]) == pairs[0]))


def _replacement(key: str, value: str, layer_name: Optional[str]) -> Tuple[Optional[Tuple[str, str, str]], List[str]]:
    """One tag from the best-matching presets, else None and the candidate tags. At the best level, in order: the
    only tag whose value is the concept; the only such tag among the presets' own tags; the only such tag on the
    query's key; the only own tag on the query's key (shop=bookstore -> shop=books)."""
    for concept in (value, layer_name or ""):
        candidates = lookup(concept)
        if not candidates:
            continue
        target = _words(concept)
        best = [c for c in candidates if c[0] == candidates[0][0]]
        same = [c for c in best if _words(c[2]) == target]
        for pool in (same, [c for c in same if c[4]], [c for c in same if c[1] == key],
                     [] if same else [c for c in best if c[4] and c[1] == key]):
            found = _single(pool)
            if found:
                return found, []
        return None, [f"{k}={v}" for k, v in dict.fromkeys((c[1], c[2]) for c in candidates)]
    return None, []


def ground_query(query: Any, layer_name: Optional[str] = None) -> Grounding:
    """Check an AddPoisLayer query (a tag dict; a name string is left alone) against the presets."""
    if not isinstance(query, dict):
        return Grounding(query=query)
    _, _, feature_keys, _ = _presets()
    result = Grounding(query=dict(query))
    for key, value in query.items():
        if value == "*" or (isinstance(value, list) and "*" in value):
            result.query[key] = True
            result.wildcards.append(key)
            continue
        if not isinstance(value, str) or key not in feature_keys or is_known(key, value):
            continue
        found, candidates = _replacement(key, value, layer_name)
        if found and (found[0] == key or found[0] not in query):
            new_key, new_value, preset = found
            del result.query[key]
            result.query[new_key] = new_value
            result.changes.append({"from": f"{key}={value}", "to": f"{new_key}={new_value}", "preset": preset})
        elif candidates:
            result.unresolved.append({"tag": f"{key}={value}", "candidates": candidates[:20]})
    return result
