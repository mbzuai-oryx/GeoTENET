"""Merge, judge and summarise a GeoTENET run on the OpenEarthAgent benchmark (or on own records in its format)."""
import argparse
import copy
import json
import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RECORDS = Path(os.environ.get("DATA_DIR") or ROOT / "data") / "openearthagent" / "test.json"   # geotenet setup
GEN_TOOLS = {"DrawBox", "AddText", "Plot", "DisplayOnMap", "ShowIndexLayer", "DisplayOnGeotiff"}
MODEL = "gpt-5.5"
EFFORT = "medium"


def verdict(text):
    """The judge's JSON verdict: exactly Score (finite, in [0, 1]) and a non-empty Justification."""
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate verdict field")
            result[key] = value
        return result
    result = json.loads(text, object_pairs_hook=unique_keys)
    if not isinstance(result, dict) or set(result) != {"Score", "Justification"}:
        raise ValueError("Expected exactly Score and Justification")
    score = result["Score"]
    if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Score must be finite and within [0, 1]")
    if not isinstance(result["Justification"], str) or not result["Justification"].strip():
        raise ValueError("Missing justification")
    return result


def make_prompt(rubric, question, gold, prediction):
    # Byte-for-byte the benchmark's sim_score user message.
    return f"{rubric}\n\nQuestion: {question}\nGround Truth Answer: {gold}\nPredicted Answer: {prediction}\n"


def load_task(records):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["ACCELERATE_USE_CPU"] = "true"
    os.environ["GEOTENET_BENCHMARK"] = "openearthagent"
    sys.path.insert(0, str(ROOT))
    from geotenet.agent.tasks.rsagent import task
    task.task_config.update(dataset_path=str(Path(records).resolve()), num_sample=None, task_type="e2e")
    return task


def rows_of(path):
    out = {}
    for line in open(path):
        if line.strip():
            row = json.loads(line)["results"]
            out[row["idx"]] = row
    return out


def is_generation(task, meta):
    """A question whose reference trajectory ends with a rendering tool (scored by its last call, not by the judge)."""
    calls = [c["API_name"] for c in task.get_all_cfg_from_conversation(meta["conversation"]) if c is not None]
    return len(calls) >= 2 and calls[-2] in GEN_TOOLS


def has_reference(task, meta):
    """Whether the record carries a reference trajectory (needed for the tool-call metrics)."""
    return len([c for c in task.get_all_cfg_from_conversation(meta["conversation"]) if c is not None]) >= 2


def merge(args):
    total = len(json.loads(Path(args.records).read_text()))
    merged, log = {}, []
    for index in range(args.shards):
        folder = args.out / f"shard{index}"
        for line in open(folder / "ckpt.jsonl"):
            if not line.strip():
                continue
            row = json.loads(line)   # {"task_name", "model_name", "results": {"idx", "results": record}}
            local = int(row["results"]["idx"].split("_")[-1])
            position = f"rsagent_{index + local * args.shards}"
            row["results"]["idx"] = position
            row["results"]["results"]["meta_data"]["idx"] = position
            merged[position] = row
        if (folder / "reviewer.jsonl").exists():
            for line in open(folder / "reviewer.jsonl"):
                entry = json.loads(line)
                if isinstance(entry.get("record"), str) and entry["record"].startswith("rsagent_"):
                    entry["record"] = f"rsagent_{index + int(entry['record'].split('_')[-1]) * args.shards}"
                log.append(entry)
    missing = [f"rsagent_{k}" for k in range(total) if f"rsagent_{k}" not in merged]
    with open(args.out / "ckpt.jsonl", "w") as handle:
        for k in range(total):
            if f"rsagent_{k}" in merged:
                handle.write(json.dumps(merged[f"rsagent_{k}"], ensure_ascii=False) + "\n")
    with open(args.out / "reviewer.jsonl", "w") as handle:
        for entry in log:
            handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    print(f"merged {len(merged)}/{total} records into {args.out / 'ckpt.jsonl'}; missing {missing[:10]}", flush=True)


def judge(args):
    task = load_task(args.records)
    metadata = task.load_data_function()
    results = rows_of(args.out / "ckpt.jsonl")
    path = args.out / "scores.json"
    scores = json.loads(path.read_text()) if path.exists() else {}
    # the answers with a reference (label or reference trajectory) that have no verdict yet
    todo = [m for m in metadata if m["idx"] in results and m["idx"] not in scores and not is_generation(task, m)
            and (str(m.get("label") or "").strip() or has_reference(task, m))]
    if not todo:
        print("nothing to judge (no unjudged answer with a reference)", flush=True)
        return
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Set keys.openai_api_key in configs/geotenet.yaml (or OPENAI_API_KEY) for the GPT-5.5 judge.")
    from openai import OpenAI
    client, lock = OpenAI(max_retries=8), threading.Lock()

    def one(meta):
        question = meta["conversation"][0]["value"].split("\n\nQuestion:", 1)[1].strip()
        prediction = results[meta["idx"]]["results"].get("final_answer")   # rows_of: {"idx", "results": record}
        if not prediction:
            result = {"Score": 0.0, "Justification": "No predicted final answer."}
        else:
            prompt = make_prompt(task.EVAL_PROMPT, question, meta["label"], prediction)
            response = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}],
                                                      reasoning_effort=EFFORT, max_completion_tokens=1024)
            result = verdict(response.choices[0].message.content)
        with lock:
            scores[meta["idx"]] = dict(score=result["Score"], justification=result.get("Justification"),
                                       sample_num=meta["sample_num"], has_image=bool(meta["images"]),
                                       prediction=prediction, label=meta["label"])
            path.write_text(json.dumps(scores, indent=1, ensure_ascii=False))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, todo))
    values = [row["score"] for row in scores.values()]
    print(f"judged {len(values)} records: accuracy {100 * sum(values) / max(1, len(values)):.2f}%", flush=True)


def evaluate(task, metadata, results, scores):
    """task.evaluate_function with the stored verdicts (one per text record, in metadata order), on the calls that
    ran (geotenet/agent/call_log.py: a call the reviewer replaced counts with its own outcome)."""
    from geotenet.agent.call_log import executed_view
    order = [float(scores[m["idx"]]) for m in metadata if not is_generation(task, m)]
    queue = iter(order)
    task.sim_score = lambda gold, pred, question: next(queue)
    ran = [dict(results[m["idx"]], results=executed_view(results[m["idx"]]["results"])) for m in metadata]
    metrics = task.evaluate_function(results=ran, meta_data=copy.deepcopy(metadata))
    if sum(1 for _ in queue):
        raise RuntimeError("stored verdicts were not all used")
    return metrics


def part(task, metadata, results, scores):
    metrics = evaluate(task, metadata, results, scores)
    text = [m for m in metadata if m["idx"] in scores]
    subsets = {}
    for name, group in (("all_text", text), ("image_text", [m for m in text if m["images"]]),
                        ("nonimage_text", [m for m in text if not m["images"]])):
        values = [scores[m["idx"]] for m in group]
        subsets[name] = dict(total=len(group), scored=len(values),
                             accuracy_percent=100 * sum(values) / max(1, len(values)))
    unanswered = [m["idx"] for m in metadata if not (results[m["idx"]]["results"].get("final_answer") or "").strip()]
    return dict(records=len(metadata), **metrics, answer_subsets=subsets, unanswered=unanswered)


def summary(args):
    task = load_task(args.records)
    metadata = task.load_data_function()
    results = rows_of(args.out / "ckpt.jsonl")
    missing = [m["idx"] for m in metadata if m["idx"] not in results]
    if missing:
        raise SystemExit(f"{len(missing)} records have no result yet (first {missing[:5]}); merge all shards first")
    stored = json.loads((args.out / "scores.json").read_text()) if (args.out / "scores.json").exists() else {}
    scores = {k: float(v["score"]) for k, v in stored.items()}
    out = dict(task_name="rsagent", model_name="geotenet",
               scoring=dict(judge_model=MODEL, reasoning_effort=EFFORT, verdicts=str(args.out / "scores.json"),
                            generation="last tool before Terminate is a rendering tool and succeeded"))
    if all(has_reference(task, m) for m in metadata):
        pending = [m["idx"] for m in metadata if not is_generation(task, m) and m["idx"] not in scores]
        if pending:
            raise SystemExit(f"{len(pending)} text records are not judged yet; run judge first")
        out["all"] = part(task, copy.deepcopy(metadata), results, scores)
        m = out["all"]["metrics"]
        print(f"records {out['all']['records']:4d} | answer_acc (text) {m['answer_acc']:.2f} | "
              f"answer_acc_w_gen {m['answer_acc_w_gen']:.2f} | generation questions {m['total_gen_samples']} | "
              f"tool_call_error {m['tool_call_error']} | avg_steps {m['avg_steps_taken']:.2f}")
    else:
        # own records without reference trajectories: the judged answer accuracy of the records with a label
        values = [scores[m["idx"]] for m in metadata if m["idx"] in scores]
        accuracy = 100 * sum(values) / len(values) if values else None
        out["all"] = dict(records=len(metadata), judged=len(values), answer_accuracy_percent=accuracy)
        print(f"records {len(metadata)} | judged {len(values)} | answer accuracy "
              f"{'n/a (no labels)' if accuracy is None else f'{accuracy:.2f}%'}")
    with open(args.out / "answers.jsonl", "w") as handle:
        for meta in metadata:
            handle.write(json.dumps(dict(idx=meta["sample_num"], question=meta["text"],
                                         answer=results[meta["idx"]]["results"].get("final_answer"),
                                         label=meta.get("label"), score=scores.get(meta["idx"])),
                                    ensure_ascii=False, default=str) + "\n")
    (args.out / "results.json").write_text(json.dumps(out, indent=1))
    print(f"-> {args.out / 'results.json'}, {args.out / 'answers.jsonl'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("merge", "judge", "summary", "all"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.command in ("merge", "all"):
        merge(args)
    if args.command in ("judge", "all"):
        judge(args)
    if args.command in ("summary", "all"):
        summary(args)


if __name__ == "__main__":
    main()
