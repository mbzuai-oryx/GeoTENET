"""The `geotenet` command: setup, check-tools, eval, score, train."""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from . import benchmarks, change_detection, config

ROOT = config.ROOT


def _env(args, benchmark=None, data=None, images=None, map_cache=None):
    """os.environ + the configuration (+ the benchmark's settings)."""
    env = config.load(getattr(args, "config", None))
    if getattr(args, "gpu", None) is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if getattr(args, "port_base", None):
        shift = args.port_base - int(env["GEOTENET_PORT_BASE"])
        env["GEOTENET_PORT_BASE"] = str(args.port_base)
        env["EARTH_PERCEPTION_PORT_BASE"] = str(int(env["EARTH_PERCEPTION_PORT_BASE"]) + shift)
    if benchmark:
        spec = benchmarks.resolve(benchmark, env, data=data, images=images, map_cache=map_cache)
        env.update(GEOTENET_BENCHMARK=benchmark, GEOTENET_RECORDS=spec["records"], GEOTENET_IMAGES=spec["images"],
                   GEOTENET_MAP_CACHE=spec["map_cache"], GEOTENET_CD_TABLES=spec["cd_tables"],
                   GEOTENET_SERVICES=spec["services"], GEOTENET_BRIDGE=spec["bridge"],
                   GEOTENET_BRIDGE_TOOLS=str(spec["bridge_tools"]), GEOTENET_RSCOVLM="on" if spec["rscovlm"] else "off")
    return env


def _conda_envs(env):
    """The folder of the geotenet-* conda environments."""
    base = env["GEOTENET_CONDA_ENVS"]
    if not base:
        try:
            base = str(Path(subprocess.run(["conda", "info", "--base"], capture_output=True, text=True,
                                           check=True).stdout.strip()) / "envs")
        except (OSError, subprocess.CalledProcessError):
            base = "<conda>/envs"
    return base


def _python(env, name):
    """The python of a geotenet-* conda environment."""
    return str(Path(_conda_envs(env)) / env[name] / "bin" / "python")


def _run(commands, env, dry_run, cwd=ROOT):
    """Run the commands one after another (stop at the first failure); with dry_run only print them. A command's
    extra variables override the environment (None: unset)."""
    for command, extra in commands:
        extra = extra or {}
        printable = " ".join(shlex.quote(c) for c in command)
        prefix = " ".join(f"-u {k}" if v is None else f"{k}={shlex.quote(v)}" for k, v in extra.items())
        print(("would run: " if dry_run else "+ ") + (f"env {prefix} " if prefix else "") + printable, flush=True)
        if dry_run:
            continue
        full = {**os.environ, **env}
        for key, value in extra.items():
            if value is None:
                full.pop(key, None)
            else:
                full[key] = value
        status = subprocess.call(command, cwd=cwd, env=full)
        if status != 0:
            raise SystemExit(status)


def _print_config(env, keys):
    shown = config.shown(env)
    print("configuration: " + env["GEOTENET_CONFIG"])
    for key in keys:
        if key in shown:
            print(f"  {key}={shown[key]}")


CONFIG_KEYS = ("GEOTENET_ROOT", "MODELS_DIR", "DATA_DIR", "OUTPUT_DIR", "GEOTENET_CONDA_ENVS", "QWEN_BASE_MODEL",
               "GEOTENET_ADAPTERS", "CUDA_VISIBLE_DEVICES", "GEOTENET_PORT_BASE", "OPENAI_API_KEY", "SERPER_API_KEY",
               "GEE_SERVICE_ACCOUNT", "GEOTENET_CD_MODE")
BENCHMARK_KEYS = ("GEOTENET_BENCHMARK", "GEOTENET_RECORDS", "GEOTENET_IMAGES", "GEOTENET_MAP_CACHE",
                  "GEOTENET_CD_TABLES", "GEOTENET_SERVICES", "GEOTENET_BRIDGE", "GEOTENET_RSCOVLM")


# ---------------------------------------------------------------------------------------------------------- setup
def cmd_setup(args):
    env = _env(args)
    parts = args.only.split(",") if args.only else ["envs", "third_party", "models"]
    unknown = [p for p in parts if p not in ("envs", "third_party", "models")]
    if unknown:
        raise SystemExit(f"--only: unknown step(s) {', '.join(unknown)} (choose from envs, third_party, models)")
    commands = []
    if "third_party" in parts:     # first: the environments build Grounding DINO's op from the fetched sources
        commands.append((["bash", "setup/third_party/fetch.sh"], None))
    if "envs" in parts:
        commands.append((["bash", "setup/setup_envs.sh"], None))
    if "models" in parts:
        commands.append((["bash", "setup/download_models.sh"], None))
    for name in args.benchmark or []:
        commands.append((["bash", benchmarks.resolve(name, env)["setup"]], None))
    _print_config(env, CONFIG_KEYS)
    if env["GEOTENET_CD_MODE"] == "live":
        print(f"  tools.change_detection is live: also the environments {env['GEOTENET_ENV_CDBUILD']} and "
              f"{env['GEOTENET_ENV_CDBORDER']}, the xView2 code and the building-model weights")
    _run(commands, env, args.dry_run)


# ---------------------------------------------------------------------------------------------------------- check-tools
def cmd_check_tools(args):
    env = _env(args, args.benchmark, images=str(ROOT / "assets" / "samples"))
    # ChangeDetection answers from the building tables of the benchmark's test pairs: its probe takes a downloaded pair
    env["GEOTENET_TEST_IMAGES"] = benchmarks.resolve(args.benchmark, env)["images"]
    out = Path(args.out or Path(env["OUTPUT_DIR"]) / "check_tools" / args.benchmark).resolve()
    command = ["bash", "scripts/run_eval.sh", "--mode", "check-tools", "--out", str(out), "--shard", "0/1"]
    if args.tools:
        command += ["--tools", args.tools]
    _print_config(env, CONFIG_KEYS + BENCHMARK_KEYS)
    _run([(command, None)], env, args.dry_run)


# ---------------------------------------------------------------------------------------------------------- eval
def _shard_done(out, index):
    """Whether shard index/count of a run folder has every record in its checkpoint."""
    folder = Path(out) / f"shard{index}"
    try:
        n = len(json.loads((folder / "dataset.json").read_text()))
        done = sum(1 for line in open(folder / "ckpt.jsonl") if line.strip())
    except (OSError, ValueError):
        return False
    return done >= n


def cmd_eval(args):
    env = _env(args, args.benchmark, data=args.data, images=args.images, map_cache=args.map_cache)
    name = Path(args.data).stem if args.data else args.benchmark
    out = Path(args.out or Path(env["OUTPUT_DIR"]) / name).resolve()
    if args.shard is not None and not 0 <= args.shard < args.shards:
        raise SystemExit("--shard must be between 0 and --shards - 1")
    shards = [args.shard] if args.shard is not None else list(range(args.shards))
    commands = []
    for index in shards:
        command = ["bash", "scripts/run_eval.sh", "--mode", "eval", "--out", str(out), "--shard", f"{index}/{args.shards}"]
        if args.limit:
            command += ["--limit", str(args.limit)]
        commands.append((command, None))
    live = env["GEOTENET_CD_MODE"] == "live" and args.benchmark == "openearthagent"
    if live:   # scripts/run_eval.sh builds the tables of each shard's image pairs here before its servers start
        env["GEOTENET_CD_TABLES"] = str(out / "cd_tables" / "index.json")
    _print_config(env, CONFIG_KEYS + BENCHMARK_KEYS)
    print(f"  output: {out}")
    if env["GEOTENET_CD_MODE"] == "live" and not live:
        print(f"  tools.change_detection: live has no effect on {args.benchmark} (it has its own change tools)")
    if live:
        print("  ChangeDetection building tables: built for each shard's image pairs before its servers start")
        missing = change_detection.missing(env, _conda_envs(env))
        if missing:
            text = "tools.change_detection is live, but these are missing:\n" + change_detection.missing_text(missing)
            if not args.dry_run:
                raise SystemExit(text)
            print("  " + text)
    _run(commands, env, args.dry_run)
    if args.no_score or args.limit:
        print("not scored (--no-score or --limit); score a complete run with `geotenet score`")
        return
    if not args.dry_run and not all(_shard_done(out, i) for i in range(args.shards)):
        print(f"not scored yet: some of the {args.shards} shards are not complete (run the others, then `geotenet score`)")
        return
    _score(args, env, out, args.shards)


# ---------------------------------------------------------------------------------------------------------- score
def _score_command(env, benchmark, out, shards):
    records = env["GEOTENET_RECORDS"]
    spec = benchmarks.BENCHMARKS[benchmark]
    python = _python(env, spec["scorer_env"])
    script = str(ROOT / "benchmarks" / benchmark / "score.py")
    command = [python, script, "all", "--out", str(out), "--shards", str(shards), "--records", records]
    if benchmark == "earth_bench":
        command.append("--steps")   # the tool-call metrics (T-Any, T-Ord, T-EM, ParAcc) besides the answer accuracy
    extra = None
    if benchmark == "dora":
        # DORA's evaluator runs in DORA's environment, without the other environments' paths
        extra = {"PYTHONPATH": None, "PROJ_LIB": None, "PROJ_DATA": None, "GDAL_DATA": None}
    return command, extra


def _score(args, env, out, shards):
    command, extra = _score_command(env, args.benchmark, out, shards)
    _run([(command, extra)], env, args.dry_run)


def cmd_score(args):
    env = _env(args, args.benchmark, data=args.data)
    out = Path(args.out).resolve()
    shards = args.shards or len([p for p in out.glob("shard*") if (p / "ckpt.jsonl").exists()]) or 1
    _print_config(env, ("GEOTENET_BENCHMARK", "GEOTENET_RECORDS", "OPENAI_API_KEY"))
    _score(args, env, out, shards)


# ---------------------------------------------------------------------------------------------------------- train
def cmd_train(args, extra):
    env = _env(args)
    data = Path(args.data or Path(env["DATA_DIR"]) / "training" / f"{args.role}_train.json").resolve()
    out = Path(args.out or Path(env["OUTPUT_DIR"]) / "train" / args.role).resolve()
    python = args.python or _python(env, "GEOTENET_ENV_TRAIN")
    if "/" in python:   # train_lora.sh changes into train/: a relative path must not move. abspath, not resolve():
        python = os.path.abspath(os.path.expanduser(python))   # a venv's python is a symlink that must stay one
    command = ["bash", "train/train_lora.sh", args.role]
    if args.train_config:
        command.append(str(Path(args.train_config).resolve()))
    command += extra
    _print_config(env, ("GEOTENET_ROOT", "CUDA_VISIBLE_DEVICES"))
    print(f"  data: {data}\n  output: {out}\n  python: {python}")
    _run([(command, {"DATA_PATH": str(data), "OUTPUT_DIR": str(out), "TRAIN_PYTHON": python})], env, args.dry_run)


# ---------------------------------------------------------------------------------------------------------- env
def cmd_env(args):
    env = _env(args, args.benchmark, data=args.data, images=args.images)
    print(config.shell_exports(env))


def parser():
    p = argparse.ArgumentParser(prog="geotenet", description="GeoTENET: planner, executor and reviewer for "
                                "remote-sensing and GIS questions.")
    p.add_argument("--config", help="configuration file (default: configs/geotenet.yaml)")
    sub = p.add_subparsers(dest="command", required=True)
    names = tuple(benchmarks.BENCHMARKS)

    s = sub.add_parser("setup", help="create the environments, fetch third-party code, download the weights")
    s.add_argument("--only", help="comma-separated parts: envs, third_party, models (default: all three)")
    s.add_argument("--benchmark", action="append", choices=names, help="also set up a benchmark's data (repeatable)")
    s.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    s.set_defaults(func=cmd_setup)

    s = sub.add_parser("check-tools", help="start the servers and test every tool on small samples")
    s.add_argument("--benchmark", choices=names, default="openearthagent")
    s.add_argument("--tools", help="comma-separated tool names (default: all)")
    s.add_argument("--out", help="run folder (default: <output>/check_tools/<benchmark>)")
    s.add_argument("--gpu", help="GPU to use (overrides the configuration)")
    s.add_argument("--port-base", type=int, help="first port of this run's port block (overrides the configuration)")
    s.add_argument("--dry-run", action="store_true", help="print the resolved configuration and the commands")
    s.set_defaults(func=cmd_check_tools)

    s = sub.add_parser("eval", help="run GeoTENET on a benchmark (or your own records), then score")
    s.add_argument("--benchmark", choices=names, required=True)
    s.add_argument("--data", help="your own records file (README: Evaluate your own data); default: the benchmark's records")
    s.add_argument("--images", help="folder of the records' images (default: the benchmark's, or next to --data)")
    s.add_argument("--map-cache", help="map-tool cache folder (default: the benchmark's; empty for --data)")
    s.add_argument("--out", help="run folder (default: <output>/<benchmark or data file name>)")
    s.add_argument("--limit", type=int, help="run only the first N records of each shard (not scored)")
    s.add_argument("--shards", type=int, default=1, help="split the records into K shards (one GPU each)")
    s.add_argument("--shard", type=int, help="run only shard I of K (default: all shards, one after another)")
    s.add_argument("--no-score", action="store_true", help="do not score after the run")
    s.add_argument("--gpu", help="GPU to use (overrides the configuration)")
    s.add_argument("--port-base", type=int, help="first port of this run's port block (overrides the configuration)")
    s.add_argument("--dry-run", action="store_true", help="print the resolved configuration and the commands")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("score", help="merge the shards of a run and score it")
    s.add_argument("--benchmark", choices=names, required=True)
    s.add_argument("--out", required=True, help="run folder")
    s.add_argument("--data", help="the records file the run used (default: the benchmark's records)")
    s.add_argument("--shards", type=int, help="number of shards (default: the shard folders found)")
    s.add_argument("--dry-run", action="store_true", help="print the command without running it")
    s.set_defaults(func=cmd_score)

    s = sub.add_parser("train", help="train the planner or the executor LoRA adapter")
    s.add_argument("--role", choices=("planner", "executor"), required=True)
    s.add_argument("--data", help="training data (default: data/training/<role>_train.json)")
    s.add_argument("--out", help="run folder (default: <output>/train/<role>)")
    s.add_argument("--train-config", help="training recipe (default: train/configs/<role>.yaml)")
    s.add_argument("--python", help="python of the training environment (default: the geotenet-train environment)")
    s.add_argument("--dry-run", action="store_true", help="print the command without running it")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("env", help="print the configuration as shell exports (for running the scripts by hand)")
    s.add_argument("--benchmark", choices=names)
    s.add_argument("--data")
    s.add_argument("--images")
    s.set_defaults(func=cmd_env)
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "train" in argv and "--" in argv:
        extra = argv[argv.index("--") + 1:]
        argv = argv[:argv.index("--")]
    args = parser().parse_args(argv)
    if args.command == "train":
        return args.func(args, extra)
    return args.func(args)
