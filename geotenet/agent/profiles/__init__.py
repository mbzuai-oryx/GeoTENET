"""Benchmark profiles: each benchmark's tool catalogue and planner / replanner / executor / reviewer prompts (data
files)."""
import json
import os
from pathlib import Path

BENCHMARKS = ("openearthagent", "dora", "earth_bench")
HERE = Path(__file__).resolve().parent

# Per benchmark: whether the reviewer's plan check shows similar training plans (they exist only for the
# OpenEarthAgent tools), the tool-text limits of benchmarks whose own runners never cut tool outputs (an output is
# shown whole up to text_limit characters while the conversation stays under text_total characters), and the
# environment variable of the folder that the "data folder" line of a record's input context is relative to.
SETTINGS = {
    "openearthagent": dict(training_plans=True, text_limit=None, text_total=None, input_root=None),
    "dora": dict(training_plans=False, text_limit=110000, text_total=300000, input_root=None),
    "earth_bench": dict(training_plans=False, text_limit=32000, text_total=300000, input_root="EARTH_AGENT_DIR"),
}


def active():
    """The benchmark of this run (GEOTENET_BENCHMARK, set by the launcher; default openearthagent)."""
    name = (os.environ.get("GEOTENET_BENCHMARK") or "openearthagent").strip()
    if name not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {name!r}; expected one of {', '.join(BENCHMARKS)}")
    return name


def settings():
    return SETTINGS[active()]


def input_root():
    """The folder a record's "data folder" is relative to ('' when the benchmark names none)."""
    name = settings()["input_root"]
    return os.environ.get(name, "") if name else ""


def read_text(name):
    with open(HERE / active() / name, encoding="utf-8", newline="") as handle:
        return handle.read()


def read_json(name):
    path = HERE / active() / name
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
