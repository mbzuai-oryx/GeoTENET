"""Merge and score a GeoTENET run on DORA v1.1 with DORA's own evaluator (the official score), plus a per-family summary."""
import argparse
import collections
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROUND_LIMIT_DORA = 25
# The calls that ran (a call the reviewer replaced counts with its own outcome); loaded by its path, since the scorer
# runs in DORA's environment.
_spec = importlib.util.spec_from_file_location("geotenet_call_log", HERE.parents[1] / "geotenet" / "agent" / "call_log.py")
call_log = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(call_log)


def default_records():
    return os.environ.get("GEOTENET_RECORDS") or ""


# ---------------------------------------------------------------------------------------------------------- merge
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


# ---------------------------------------------------------------------------------------------------------- layout
def checkpoint(path):
    rows = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)["results"]
            rows[r["idx"]] = r["results"]
    return rows


def parse_answer(ans):
    """The final answer as DORA's runner reads an <Answer> block: the JSON object in it, else {}."""
    if isinstance(ans, dict):
        return ans
    text = str(ans or "")
    if "<Answer>" in text:
        text = text.split("<Answer>", 1)[1].split("</Answer>", 1)[0]
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        return json.loads(text[start:end])
    except ValueError:
        return {}


def trajectory(rec):
    """DORA trajectory steps {call, args, obs} of a record's executed tool calls (Terminate left out)."""
    steps = []
    rec = call_log.executed_view(rec)
    for cfg, resp in zip(rec.get("tool_cfg") or [], rec.get("tool_response") or []):
        for c in (cfg if isinstance(cfg, list) else [cfg]):
            if not isinstance(c, dict) or c.get("API_name") in (None, "Terminate"):
                continue
            args = {k: v for k, v in (c.get("API_params") or {}).items() if k != "_oea_record"}
            text = (resp or {}).get("full_text") or (resp or {}).get("text") if isinstance(resp, dict) else resp
            try:
                obs = json.loads(text)
            except (TypeError, ValueError):
                obs = {"raw_output": text}
            steps.append(dict(call=f"{c['API_name']}({', '.join(args)})", args=args, obs=obs))
    return steps


def task_files():
    """question id -> (DORA task family key, gold task) by task FILE."""
    from dora.benchmark import TASKS, load_samples
    return {f"{t['task_category']}::{s['sample_id']}_task{i}": (fam, s, t)
            for fam in TASKS for s in load_samples(fam) for i, t in enumerate(s["tasks"])}


def ckpt_path(args):
    return Path(args.ckpt) if args.ckpt else args.out / "ckpt.jsonl"


def layout(args):
    from dora.benchmark import TASKS
    records = json.loads(Path(args.records).read_text())
    source = task_files()
    recs = checkpoint(ckpt_path(args))
    rows = collections.defaultdict(list)
    for k, record in enumerate(records):
        rec = recs.get(f"rsagent_{k}")
        if rec is None:
            continue
        qid = record["idx"]
        family, sample, task = source[qid]
        pred = parse_answer(rec.get("final_answer"))
        rows[TASKS[family]].append(dict(
            question_id=qid.split("::", 1)[1], task_scoped_question_id=qid, task_category=task["task_category"],
            task_category_code=task["task_category_code"], sample_id=sample["sample_id"], worker_id=0,
            question=task["question"], predicted_answer=pred or rec.get("final_answer"), error=None,
            trajectory=trajectory(rec), elapsed_time=0))
    for name, items in rows.items():
        folder = args.out / "dora_run" / name
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "benchmark.jsonl", "w") as handle:
            for row in items:
                handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    print(f"layout: {sum(len(v) for v in rows.values())}/{len(records)} records -> {args.out / 'dora_run'} "
          f"({', '.join(f'{k} {len(v)}' for k, v in sorted(rows.items()))})", flush=True)


# ---------------------------------------------------------------------------------------------------------- official
def evaluator():
    """DORA's scripts/evaluate.py of the installed DORA code (DORA_CODE, else the clone the dora package comes from)."""
    code = os.environ.get("DORA_CODE")
    if not code:
        import dora
        code = str(Path(dora.__file__).resolve().parents[1])
    path = Path(code) / "scripts/evaluate.py"
    if not path.is_file():
        raise SystemExit(f"DORA's evaluator not found at {path} (set DORA_CODE to the DORA v1.1 clone)")
    return path


def official(args):
    run = args.out / "dora_run"
    if not run.is_dir():
        raise SystemExit(f"{run} missing: run the layout step first")
    out = subprocess.run([sys.executable, str(evaluator()), "--run", str(run), "--output", str(args.out / "eval.json")],
                         capture_output=True, text=True)
    sys.stdout.write(out.stdout[-4000:])
    if out.returncode:
        sys.stderr.write(out.stderr[-4000:])
        raise SystemExit(f"DORA's evaluate.py failed ({out.returncode})")


# ---------------------------------------------------------------------------------------------------------- summary
def mean(values):
    return sum(values) / len(values) if values else float("nan")


def summary(args):
    from dora.benchmark import TASKS
    records = json.loads(Path(args.records).read_text())
    # the task family of each record, from records.py (an id prefix is not enough: three T5 tasks carry a T1 id)
    families_path = Path(args.records).with_name("families.json")
    families = {r["idx"]: r["family"] for r in json.loads(families_path.read_text())["records"]} \
        if families_path.is_file() else {}
    evaluation = json.loads((args.out / "eval.json").read_text())
    recs = checkpoint(ckpt_path(args))
    # per-task official answer scores (None = all fields 'ignore', left out as DORA does)
    per_task = {}
    for dim, result in evaluation["full"].items():
        for t in result.get("tasks", []):
            per_task[(TASKS[dim], t["sample_id"], t["task_idx"])] = t
    by_family = collections.defaultdict(list)
    rows = []
    for k, record in enumerate(records):
        qid = record["idx"]
        sample_task = qid.split("::", 1)[1]
        sample_id, task_idx = sample_task.rsplit("_task", 1)
        family = families.get(qid)
        if family is None:
            family = next(f for f, name in TASKS.items() if (name, sample_id, int(task_idx)) in per_task)
        task = per_task.get((TASKS[family], sample_id, int(task_idx)), {})
        rec = recs.get(f"rsagent_{k}")
        events = [e.get("kind") for e in ((rec or {}).get("recovery") or {}).get("events") or [] if e.get("applied")]
        rows.append(dict(position=k, idx=qid, family=family, saved=rec is not None,
                         answer=task.get("task_score"), answered=bool(rec and str(rec.get("final_answer") or "").strip()),
                         rounds=(rec or {}).get("current_round"), reviewer_acted=bool(events),
                         tool_calls=len(trajectory(rec)) if rec else 0))
        by_family[family].append(rows[-1])

    def block(group):
        scored = [r["answer"] for r in group if r["answer"] is not None]
        return dict(tasks=len(group), scored=len(scored), answer=100 * mean(scored) if scored else None,
                    unanswered=sum(not r["answered"] for r in group if r["saved"]),
                    missing=sum(not r["saved"] for r in group))

    dims = evaluation["dimensions"]
    out = dict(benchmark="DORA v1.1", official=dict(
        dora_score=100 * evaluation["dora_score"],
        dimensions={d: dict(tasks=v["n_tasks"], scored=v.get("n_scored_tasks"), answer=100 * v["dim_score"],
                            **{m: 100 * v[m] for m in ("t_any", "t_ord", "t_em", "par_acc", "eff")})
                    for d, v in dims.items()},
        trajectory={m: 100 * mean([v[m] for v in dims.values() if v["n_tasks"]])
                    for m in ("t_any", "t_ord", "t_em", "par_acc", "eff")}))
    out["by_family"] = {f: block(g) for f, g in sorted(by_family.items())}
    saved = [r for r in rows if r["saved"]]
    rounds = [r["rounds"] for r in saved if isinstance(r["rounds"], int)]
    out["run"] = dict(records=len(records), saved=len(saved),
                      unanswered=[r["idx"] for r in saved if not r["answered"]],
                      no_tool_call=[r["idx"] for r in saved if not r["tool_calls"]],
                      over_dora_round_limit=sum(x > ROUND_LIMIT_DORA for x in rounds),
                      median_rounds=statistics.median(rounds) if rounds else None,
                      reviewer_acted=sum(r["reviewer_acted"] for r in saved))
    out["records"] = rows
    (args.out / "results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"\nDORA v1.1 (official evaluate.py): DORA Score {out['official']['dora_score']:.2f}")
    print(f"{'part':10s} {'tasks':>5s} {'scored':>6s} {'answer':>7s} {'unans.':>6s}")
    for name, value in out["by_family"].items():
        answer = f"{value['answer']:7.2f}" if value["answer"] is not None else "    n/a"
        print(f"{name:10s} {value['tasks']:5d} {value['scored']:6d} {answer} {value['unanswered']:6d}")
    run = out["run"]
    print(f"saved {run['saved']}/{run['records']}; unanswered {len(run['unanswered'])}; no tool call "
          f"{len(run['no_tool_call'])}; >{ROUND_LIMIT_DORA} rounds {run['over_dora_round_limit']}; reviewer acted on "
          f"{run['reviewer_acted']} -> {args.out / 'results.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("merge", "layout", "official", "summary", "score", "all"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--records", default=default_records(), help="records file (default: $GEOTENET_RECORDS)")
        if name in ("merge", "all"):
            p.add_argument("--shards", type=int, required=True)
        if name in ("layout", "summary", "score"):
            p.add_argument("--ckpt", help="a merged checkpoint (default: OUT/ckpt.jsonl)")
    args = parser.parse_args()
    if args.command != "official" and not args.records:
        raise SystemExit("--records (or GEOTENET_RECORDS) is required")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "all":
        args.ckpt = None
        merge(args)
    if args.command in ("merge",):
        merge(args)
    if args.command in ("layout", "score", "all"):
        layout(args)
    if args.command in ("official", "score", "all"):
        official(args)
    if args.command in ("summary", "score", "all"):
        summary(args)


if __name__ == "__main__":
    main()
