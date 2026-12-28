"""Quick test of a started run: the planner and executor adapters, then every tool on the samples in samples/."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "assets" / "samples"
sys.path.insert(0, str(ROOT))

from geotenet.agent import profiles                                   # noqa: E402
from geotenet.agent.agent_prompts import EXECUTOR_PROMPT, PLANNER_PROMPT  # noqa: E402
from geotenet.agent.models.qwen_client import QwenClient              # noqa: E402
from geotenet.agent.utils.planner_output import extract_json_object  # noqa: E402

# (records' images, [(tool, arguments, key it needs)]), run in this order; later calls use the GeoPackage and the
# layers of earlier ones, as in a run.
OPENEARTHAGENT_CHECKS = [
    ([], [("Calculator", {"expression": "round(2 * 3.5 + sqrt(16), 2)"}, None),
          ("Solver", {"command": "```python\nimport sympy\ndef solution():\n    x = sympy.symbols('x')\n"
                                 "    return str(sympy.solve(x**2 - 4, x))\n```"}, None),
          ("Plot", {"command": "```python\nimport matplotlib.pyplot as plt\ndef solution():\n    figure = plt.figure()\n"
                               "    plt.bar(['a', 'b'], [3, 5])\n    return figure\n```"}, None),
          ("GoogleSearch", {"query": "area of Jasper National Park", "k": 1}, "SERPER_API_KEY")]),
    (["scene.jpg"], [("OCR", {"image": "img_1"}, None),
                     ("TextToBbox", {"image": "img_1", "text": "building", "top1": False}, None),
                     ("ObjectDetection", {"image": "img_1", "text": "building"}, None),
                     ("CountGivenObject", {"image": "img_1", "text": "building"}, None),
                     ("SegmentObjectPixels", {"image": "img_1", "text": "swimming pool", "flag": False}, None),
                     ("ImageDescription", {"image": "img_1"}, None),
                     ("RegionAttributeDescription", {"image": "img_1", "attribute": "colour of the roof",
                                                     "bbox": "(120,50,180,95)"}, None),
                     ("DrawBox", {"image": "img_1", "bbox": "(40,40,100,85)", "annotation": "building"}, None),
                     ("AddText", {"image": "img_1", "text": "road", "position": "(240,200)"}, None)]),
    (["<change pair>"], [("ChangeDetection", {"text": "How many buildings are destroyed?"}, None)]),
    (["scene.tif"], [("GetBboxFromGeotiff", {}, None)]),
    ([], [("GetAreaBoundary", {"area": "Guelph, Ontario, Canada", "buffer_m": 500}, None),
          ("AddPoisLayer", {"query": {"amenity": "fire_station"}, "layer_name": "fire_stations"}, None),
          ("AddPoisLayer", {"query": {"amenity": "police"}, "layer_name": "police_stations"}, None),
          ("ComputeDistance", {"src_layer": "fire_stations", "tar_layer": "police_stations", "top": 1}, None),
          ("DisplayOnMap", {"layers": ["fire_stations", "police_stations"]}, None),
          ("AddIndexLayer", {"index_type": "NDVI", "layer_name": "ndvi_2022", "year": 2022, "month": 7},
           "GEE_SERVICE_ACCOUNT"),
          ("AddIndexLayer", {"index_type": "NDVI", "layer_name": "ndvi_2023", "year": 2023, "month": 7},
           "GEE_SERVICE_ACCOUNT"),
          ("ComputeIndexChange", {"index_type": "NDVI", "layer1_name": "ndvi_2022", "layer2_name": "ndvi_2023"},
           "GEE_SERVICE_ACCOUNT"),
          ("ShowIndexLayer", {"index_type": "NDVI", "layer_name": "ndvi_2023"}, "GEE_SERVICE_ACCOUNT")]),
]


def change_pair():
    """A (pre, post) pair of the downloaded test images (GEOTENET_TEST_IMAGES, set by `geotenet check-tools`) that has a
    prebuilt building table: ChangeDetection answers from these tables, so a pair without one only returns the tool's
    lookup error."""
    from geotenet.tools.online_workers import building_tables
    from geotenet.tools.online_workers.change_detection_table import pixel_key
    index = building_tables.load_index(os.environ.get("GEOTENET_CD_TABLES", ""))
    images = Path(os.environ.get("GEOTENET_TEST_IMAGES") or os.environ.get("GEOTENET_IMAGES", ""))
    # The index holds tables (each names its image pair) or table files (named after the pair).
    names = {value.get("pair") if isinstance(value, dict) else Path(value).stem for value in index.values()}
    for name in sorted(name for name in names if name):
        pair = [images / f"TG_{name}_{when}_disaster.png" for when in ("pre", "post")]
        if all(path.is_file() for path in pair) and pixel_key(*pair) in index:
            return [str(path) for path in pair]
    return None


class _Model:
    """What the inferencer needs of the planner / executor model, for direct tool calls."""
    def __init__(self, base_url):
        self.base_url = base_url
        self.planner_system_prompt = PLANNER_PROMPT

    def generate_conversation_fn(self, text, role="user"):
        return [{"role": role, "content": text}]

    def append_conversation_fn(self, conversation, text, role):
        conversation.append({"role": role, "content": text})
        return conversation


def check_models(base_url, external):
    """The planner writes a plan ending with Terminate; the executor answers the plan's first step with one action
    (a Calculator action on the OpenEarthAgent tools) and without thinking."""
    context = "Input context:\n- input_modality: none\n- image_count: 0\n- image_type: none\n\nQuestion: What is 2 + 2?"
    planner = QwenClient("planner", base_url)
    message, text = planner.generate([{"role": "user", "content": context}], PLANNER_PROMPT)
    plan = extract_json_object(text) or {}
    steps = plan.get("global_plan") if isinstance(plan, dict) else None
    if not steps or steps[-1].get("candidate_tools") != ["Terminate"]:
        raise ValueError(f"the planner did not write a complete plan: {text[:300]}")
    expected = [dict(step_id="P1", instruction="Calculate 2 + 2.", candidate_tools=["Calculator"]),
                dict(step_id="P2", instruction="Using P1, answer the question.", candidate_tools=["Terminate"])]
    executor = QwenClient("executor", base_url)
    message, text = executor.generate([{"role": "user", "content": context + "\n\nApproved global plan:\n"
                                        + json.dumps(expected)}], EXECUTOR_PROMPT)
    if (message.get("reasoning_content") or message.get("reasoning") or "").strip():
        raise ValueError("the executor produced thinking content")
    actions = (extract_json_object(text) or {}).get("actions")
    if not isinstance(actions, list) or len(actions) != 1:
        raise ValueError(f"the executor did not produce exactly one action: {text[:300]}")
    if not external and actions[0].get("name") != "Calculator":
        raise ValueError(f"the executor chose {actions[0].get('name')}, expected Calculator")
    return dict(plan=steps, action=actions[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--tools", help="comma-separated tool names (default: all)")
    args = parser.parse_args()
    only = set(args.tools.split(",")) if args.tools else None
    base_url = f"http://127.0.0.1:{os.environ['QWEN_PORT']}/v1"
    benchmark = profiles.active()
    bridge = os.environ.get("GEOTENET_TOOL_BRIDGE", "").rstrip("/")
    results = []

    def record(name, status, detail="", seconds=0.0):
        results.append(dict(tool=name, status=status, detail=str(detail)[:500], seconds=round(seconds, 1)))
        print(f"{status:7s} {name:28s} {seconds:7.1f}s  {str(detail)[:160]}", flush=True)

    started = time.time()
    try:
        found = check_models(base_url, external=bool(bridge))
        record("planner + executor", "ok", f"plan of {len(found['plan'])} steps, action {found['action'].get('name')}",
               time.time() - started)
    except Exception as error:
        record("planner + executor", "FAILED", error, time.time() - started)

    if bridge:
        started = time.time()
        try:
            health = requests.get(bridge + "/health", timeout=60).json()
            listed = requests.get(bridge + "/list", timeout=300).json()
            expected = int(os.environ.get("GEOTENET_BRIDGE_TOOLS") or 0)
            status = "ok" if health.get("tools", 0) >= expected and len(listed) >= expected else "FAILED"
            record(f"{benchmark} tool bridge", status, f"{len(listed)} tools listed (expected {expected})",
                   time.time() - started)
        except Exception as error:
            record(f"{benchmark} tool bridge", "FAILED", error, time.time() - started)
        checks = [([], [("Calculator", {"expression": "2 + 3 * 4"}, None)])]
    else:
        checks = OPENEARTHAGENT_CHECKS

    from geotenet.agent.tool_inferencer.base_inferencer import BaseToolInferencer
    from geotenet.agent.tool_inferencer.dynamic_batch_manager import DynamicBatchItem
    from geotenet.agent.tool_inferencer.resource_routing import remember_resources
    cache = args.run_dir / "check_tools_cache"
    cache.mkdir(parents=True, exist_ok=True)
    inferencer = BaseToolInferencer(_Model(base_url), 50, os.environ["CONTROLLER_ADDR"], str(cache),
                                    str(args.run_dir / "artifacts"), str(args.run_dir / "check_tools_reviewer.jsonl"))
    for number, (images, calls) in enumerate(checks):
        paths = change_pair() if images == ["<change pair>"] else [str(SAMPLES / name) for name in images]
        item = DynamicBatchItem(max_rounds=50, current_round=1, status="processing",
                                meta_data=dict(idx=f"check_{number}", sample_num=f"check_{number}", text="",
                                               images=paths or []))
        for tool, arguments, key in calls:
            if only and tool not in only:
                continue
            if paths is None:
                record(tool, "skipped", "no test image pair with a building table (download the OpenEarthAgent data)")
                continue
            if key and not os.environ.get(key):
                record(tool, "skipped", f"{key} is not configured")
                continue
            if tool not in inferencer.available_models:
                record(tool, "FAILED", "the tool server does not list this tool")
                continue
            started = time.time()
            response, _ = inferencer._execute_or_error(item, tool, dict(arguments))
            code = response.get("error_code") if isinstance(response, dict) else None
            text = response.get("text") if isinstance(response, dict) else response
            if code == 0:
                remember_resources(item, response)
                item.gpkg = response.get("gpkg") or item.gpkg
                item.img = response.get("image") or item.img
            record(tool, "ok" if code == 0 else "empty" if code == 4 else "FAILED", text, time.time() - started)
    (args.run_dir / "check_tools.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
    failed = [r["tool"] for r in results if r["status"] == "FAILED"]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed" + (f"; failed: {', '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
