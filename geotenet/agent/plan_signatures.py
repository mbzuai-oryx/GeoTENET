"""Similar training plans found by task signature, for the reference plan of the reviewer's plan comparison."""
import collections
import json
import math
import os
import re
import threading

SIGNATURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "benchmarks", "openearthagent", "data",
                          "reviewer", "planner_train_signatures.jsonl")
SIGNATURE_SCHEMA = {"type": "object", "properties": {"signature": {"type": "string"}}, "required": ["signature"],
                    "additionalProperties": False}
K = 3

_lock = threading.Lock()
_index = None


def tokens(text):
    return re.findall(r"[a-z]+", (text or "").lower())


class _Index:
    def __init__(self, path):
        rows = [json.loads(line) for line in open(path)]
        self.rows = [r for r in rows if r.get("signature")]
        df = collections.Counter(t for r in self.rows for t in set(tokens(r["signature"])))
        n = len(self.rows)
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
        self.vectors = [self.vector(r["signature"]) for r in self.rows]

    def vector(self, text):
        counts = collections.Counter(tokens(text))
        v = {t: (1 + math.log(x)) * self.idf.get(t, 0.0) for t, x in counts.items()}
        norm = math.sqrt(sum(w * w for w in v.values())) or 1.0
        return {t: w / norm for t, w in v.items()}

    def search(self, signature, modality, question, k=K):
        """[(score, training index)] of the K most similar training questions (cosine of the TF-IDF vectors)."""
        q = self.vector(signature or "")
        own = " ".join(tokens(question))
        scored = []
        for row, v in zip(self.rows, self.vectors):
            if row["modality"] != modality or " ".join(tokens(row["question"])) == own:
                continue
            scored.append((sum(w * v.get(t, 0.0) for t, w in q.items()), f"train:{row['index']}"))
        scored.sort(reverse=True)
        return [(score, int(key.split(":")[1])) for score, key in scored[:k]]


def index():
    global _index
    with _lock:
        if _index is None:
            _index = _Index(SIGNATURES)
        return _index


def examples_text(hits):
    """The hits as 'Example n / Question / Plan' blocks (plans only), from the planner's training data file."""
    if not hits:
        return "(none found)"
    from .plan_examples import DEFAULT_PATH, plan_lines
    train = _training(DEFAULT_PATH)
    blocks = []
    for n, (_, i) in enumerate(hits, 1):
        r = train[i]
        plan = json.loads(r["conversation"][1]["value"]).get("global_plan") or []
        q = r.get("question") or r["conversation"][0]["value"].split("Question:", 1)[-1].strip()
        blocks.append(f"Example {n}\nQuestion: {q.strip()}\nPlan:\n{plan_lines(plan)}")
    return "\n\n".join(blocks) or "(none found)"


_TRAIN = {}


def _training(path):
    with _lock:
        if path not in _TRAIN:
            _TRAIN[path] = json.load(open(path))
        return _TRAIN[path]
