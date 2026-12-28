"""Similar training questions with their plans (never their answers), for the base-model plan rewriter."""
import json
import math
import os
import re
import threading
from collections import Counter, defaultdict

# The planner's training plans (they ship with the code).
REVIEWER_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "benchmarks", "openearthagent", "data",
                             "reviewer")
DEFAULT_PATH = os.path.join(REVIEWER_DATA, "planner_train.json")

_lock = threading.Lock()
_index = None


def uses_training_plans():
    """Whether the benchmark's reviewer uses the planner's training plans (only the OpenEarthAgent tools have them)."""
    from .profiles import settings
    return settings()["training_plans"]


def _tokens(text):
    return re.findall(r"[a-z]+", (text or "").lower())


def _normal(text):
    return " ".join(_tokens(text))


def _modality(human_turn):
    found = re.search(r"input_modality:\s*(\w+)", human_turn or "")
    return found.group(1) if found else "none"


class _Index:
    def __init__(self, path):
        self.items, postings, df = [], defaultdict(list), Counter()
        for row in json.load(open(path)):
            conversation = row.get("conversation") or []
            if len(conversation) < 2:
                continue
            try:
                plan = json.loads(conversation[1]["value"]).get("global_plan") or []
            except (json.JSONDecodeError, AttributeError):
                continue
            self.items.append(dict(idx=row.get("idx"), question=row.get("question") or "", plan=plan,
                                   modality=_modality(conversation[0].get("value")),
                                   normal=_normal(row.get("question"))))
            for token in set(_tokens(row.get("question"))):
                df[token] += 1
        n = len(self.items)
        self.idf = {token: math.log((1 + n) / (1 + count)) + 1 for token, count in df.items()}
        self.norms = []
        for position, item in enumerate(self.items):
            weights = self._weights(item["question"])
            self.norms.append(math.sqrt(sum(w * w for w in weights.values())) or 1.0)
            for token, weight in weights.items():
                postings[token].append((position, weight))
        self.postings = postings

    def _weights(self, text):
        counts = Counter(_tokens(text))
        return {token: (1 + math.log(count)) * self.idf.get(token, 0.0) for token, count in counts.items()}

    def search(self, question, modality, k):
        weights = self._weights(question)
        norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        scores = defaultdict(float)
        for token, weight in weights.items():
            for position, other in self.postings.get(token, ()):
                scores[position] += weight * other
        normal = _normal(question)
        ranked = sorted(scores, key=lambda p: -scores[p] / (norm * self.norms[p]))
        found, seen = [], {normal}
        for position in ranked:
            item = self.items[position]
            if item["modality"] != modality or item["normal"] in seen:
                continue
            seen.add(item["normal"])
            found.append(item)
            if len(found) == k:
                break
        return found


def _load():
    global _index
    with _lock:
        if _index is None:
            _index = _Index(DEFAULT_PATH)
    return _index


def similar(question, modality, k=3):
    """The k most similar training items {idx, question, plan} of the same input modality."""
    return _load().search(question, modality or "none", k)


def plan_lines(plan):
    return "\n".join(f"  {step.get('step_id', '?')}: {step.get('instruction', '')} [tools: "
                     f"{', '.join(step.get('candidate_tools') or [])}]" for step in plan or [])


def examples_text(question, modality, k=3):
    """The similar training items as text for a prompt, or "" when none is found (always "" without training plans)."""
    if not uses_training_plans():
        return ""
    blocks = []
    for number, item in enumerate(similar(question, modality, k), 1):
        blocks.append(f"Example {number}\nQuestion: {item['question'].strip()}\nPlan:\n{plan_lines(item['plan'])}")
    return "\n\n".join(blocks)
