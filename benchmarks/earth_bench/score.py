"""Merge and score a GeoTENET run on Earth-Bench (Auto-Planning) with Earth-Agent's own answer extraction and trajectory metrics."""
import argparse
import ast
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_RECORDS = HERE / "data/records.json"
SUBSETS = {"Spectrum": range(1, 101), "Products": range(101, 189), "RGB": range(189, 249)}
OFFICIAL_N = 247


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def records_of(path):
    return json.loads(Path(path).read_text())


def merge(out, shards, records):
    """Shard i of N holds the records at positions i, i+N, ... of the records file (scripts/run_eval.sh)."""
    rows = records_of(records)
    merged, log = {}, []
    for index in range(shards):
        folder = out / f"shard{index}"
        for line in open(folder / "ckpt.jsonl"):
            if line.strip():
                row = json.loads(line)
                local = int(row["results"]["idx"].split("_")[-1])
                merged[index + local * shards] = row
        if (folder / "reviewer.jsonl").exists():
            log += [line for line in open(folder / "reviewer.jsonl") if line.strip()]
    with open(out / "ckpt.jsonl", "w") as handle:
        for position in range(len(rows)):
            if position in merged:
                handle.write(json.dumps(merged[position], ensure_ascii=False) + "\n")
    (out / "reviewer.jsonl").write_text("".join(log))
    missing = [rows[k]["idx"] for k in range(len(rows)) if k not in merged]
    print(f"merged {len(merged)}/{len(rows)} records into {out / 'ckpt.jsonl'}; missing questions: {missing[:20]}")


def convert(ckpt, records, out):
    """Checkpoint -> the benchmark's prediction files (keyed by question number = meta_data.sample_num = record idx)."""
    by_question = {}
    for line in open(ckpt):
        if line.strip():
            result = json.loads(line)["results"]["results"]
            by_question[str(result["meta_data"]["sample_num"])] = result
    predictions, calls = [], []
    # the calls that ran (a call the reviewer replaced counts with its own outcome)
    executed_view = module(HERE.parents[1] / "geotenet" / "agent" / "call_log.py", "geotenet_call_log").executed_view
    for record in records_of(records):
        result = by_question.get(str(record["idx"]))
        if result is None:
            continue
        predictions.append(dict(question_id=record["idx"], final_answer=result.get("final_answer") or ""))
        steps = []
        for cfg in executed_view(result).get("tool_cfg") or []:
            for call in (cfg if isinstance(cfg, list) else [cfg]):
                if isinstance(call, dict) and call.get("API_name") not in (None, "Terminate"):
                    steps.append(dict(name=call["API_name"], input={k: v for k, v in (call.get("API_params") or {}).items()
                                                                    if k != "_oea_record"}))
        calls.append(dict(question_index=record["idx"], tool_calls=repr(steps)))
    (out / "predictions.json").write_text(json.dumps(predictions, ensure_ascii=False, indent=1))
    (out / "tool_calls.json").write_text(json.dumps(calls, ensure_ascii=False, indent=1))
    print(f"{len(predictions)}/{len(records_of(records))} predictions -> {out / 'predictions.json'}, {out / 'tool_calls.json'}")
    return out / "predictions.json", out / "tool_calls.json"


def key(k):
    return f"question{k}" if str(k).isdigit() else str(k)


class _NonFinite(ast.NodeTransformer):
    """nan / inf in a repr()ed call list (a tool argument copied from a NaN result) as float constants."""
    def visit_Name(self, node):
        if node.id in ("nan", "inf"):
            return ast.copy_location(ast.Constant(float(node.id)), node)
        return node


def literal(text):
    """ast.literal_eval of a repr()ed call list that may hold nan / inf (never eval)."""
    try:
        return ast.literal_eval(text)
    except ValueError:
        return ast.literal_eval(_NonFinite().visit(ast.parse(text, mode="eval")))


def n_calls(row):
    c = row.get("tool_calls") or []
    if isinstance(c, str):
        try:
            c = literal(c)
        except Exception:
            return None
    return len(c)


def score(repo, predictions, tool_calls=None, steps=False):
    """Accuracy and efficiency per subset and overall."""
    e2e = module(repo / "evaluate/end_to_end.py", "earth_end_to_end")
    gt = {g["question_index"]: g for g in json.load(open(repo / "extracted_tool_calls_GT.json"))}
    pred = {key(p["question_id"]): p for p in json.load(open(predictions))}
    calls = {key(t["question_index"]): t for t in json.load(open(tool_calls))} if tool_calls and Path(tool_calls).exists() else {}
    out = {}
    for name, ids in list(SUBSETS.items()) + [("Overall", range(1, 249))]:
        qs = [f"question{i}" for i in ids if f"question{i}" in gt]
        right = missing = 0
        eff = []
        for q in qs:
            p = pred.get(q)
            if p is None:
                missing += 1
                continue
            right += e2e.extract_answer_from_text(p.get("final_answer") or p.get("polished_answer", "")) == \
                (gt[q].get("final_answer") or "").strip()
            if q in calls:
                m, g = n_calls(calls[q]), n_calls(gt[q])
                if m is not None and g:
                    eff.append(m / g)
        out[name] = dict(n=len(qs), missing=missing, correct=right, acc_all=round(100 * right / len(qs), 2),
                         acc_answered=round(100 * right / max(1, len(qs) - missing), 2),
                         efficiency=round(sum(eff) / len(eff), 3) if eff else None)
    for k, v in out.items():
        print(f"{k:9s} {v}")
    overall = out["Overall"]
    if overall["n"] != OFFICIAL_N:
        print(f"WARNING: the reference file scores {overall['n']} questions, not {OFFICIAL_N}")
    print(f"Earth-Bench AP accuracy: {overall['correct']}/{overall['n']} = {overall['acc_all']:.2f}%")
    if steps and calls:
        out["steps"] = step_metrics(repo, tool_calls)
    return out


def step_metrics(repo, tool_calls):
    """Their evaluate/step_by_step.py evaluate_single_question over all questions with a prediction (their
    run_step_by_step_evaluation hard-codes the RGB slice)."""
    sbs = module(repo / "evaluate/step_by_step.py", "earth_step_by_step")
    gt = {g["question_index"]: g for g in json.load(open(repo / "extracted_tool_calls_GT.json"))}
    pred = {}
    for item in json.load(open(tool_calls)):
        if isinstance(item.get("tool_calls"), str):
            item = {**item, "tool_calls": literal(item["tool_calls"])}
        pred[key(item["question_index"])] = item
    metrics = ("contains_all_tool_calls_any_order", "contains_all_tool_calls_in_order", "trajectory_step_wise_score",
               "parameter_accuracy")
    out = {}
    for name, ids in list(SUBSETS.items()) + [("Overall", range(1, 249))]:
        sums, n = dict.fromkeys(metrics, 0.0), 0
        for i in ids:
            q = f"question{i}"
            if q not in gt or q not in pred:
                continue
            r = sbs.evaluate_single_question(pred[q], gt[q])
            n += 1
            for m in metrics:
                sums[m] += r[m]["score"]
        out[name] = dict(n=n, **{m: round(100 * sums[m] / max(1, n), 2) for m in metrics})
        print(f"{name:9s} n={n:3d} AnyOrder {out[name][metrics[0]]:6.2f}  InOrder {out[name][metrics[1]]:6.2f}  "
              f"ExactMatch {out[name][metrics[2]]:6.2f}  ParAcc {out[name][metrics[3]]:6.2f}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("merge", "score", "all"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--tool-calls", type=Path)
    parser.add_argument("--repo", type=Path, default=os.environ.get("EARTH_AGENT_DIR"))
    parser.add_argument("--steps", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.command in ("merge", "all"):
        if not args.out:
            parser.error("--out is required")
        merge(args.out.resolve(), args.shards, args.records)
        if args.command == "merge":
            return
    if not args.repo or not (Path(args.repo) / "extracted_tool_calls_GT.json").exists():
        parser.error("--repo (or EARTH_AGENT_DIR) must point at the Earth-Agent checkout (benchmarks/earth_bench/setup.sh)")
    predictions, tool_calls = args.predictions, args.tool_calls
    if predictions is None:
        if not args.out:
            parser.error("--out or --predictions is required")
        out = args.out.resolve()
        if (out / "ckpt.jsonl").exists():
            predictions, tool_calls = convert(out / "ckpt.jsonl", args.records, out)
        else:
            predictions, tool_calls = out / "predictions.json", tool_calls or out / "tool_calls.json"
    result = score(Path(args.repo).resolve(), predictions, tool_calls, args.steps)
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n")
    elif args.out:
        (args.out / "results.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
