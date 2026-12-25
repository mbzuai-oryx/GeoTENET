#!/usr/bin/env python3
"""Building tables of the (pre, post) image pairs of a records file, for the ChangeDetection tool
(tools.change_detection: live; scripts/run_eval.sh runs this before the servers start).

Five stages on 1024 x 1024 tiles; each stage runs once over all pairs, so each model loads once:
  1. xView2 1st place: 4 localisation + 12 damage U-Nets (the upstream predict scripts, run in the work folder)
  2. xView2 2nd place localisation on the image and on its 2x zoom   (second_place_loc.py, second_place_zoom.py)
  3. dinov3-hot building border map                                  (dinov3hot.py)
  4. SAM 3 "building" outlines                                       (sam3_buildings.py)
  5. separation, damage vote and filters -> table                    (table.py)

  build.py --records RECORDS.json [--images DIR] --out DIR [--work DIR] [--log FILE] [--keep-work]
  build.py --pairs PAIRS.json --out DIR ...          PAIRS.json: [[pre image, post image], ...]

Writes <out>/tables/<name>.json and <out>/index.json ({pixel key of the pair: "tables/<name>.json"}, what
GEOTENET_CD_TABLES points the tool at). Pairs that already have a table in <out> are skipped (an interrupted or a
repeated run resumes; shards share <out>), and stages that finished in <work> are not run again. Records with two
images are the pairs (relative image names are looked up in --images, as the agent does). Run it with the
geotenet-cdbuild environment; the paths come from the configuration in the environment (`geotenet eval` exports it;
by hand: eval "$(geotenet env)").
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import table as T  # noqa: E402

SIZE = 1024
FIRST_PLACE = ["predict34_loc.py", "predict50_loc.py", "predict92_loc.py", "predict154_loc.py"] + \
    [f"predict{n}cls.py {k}" for n in (34, 50, 92, 154) for k in (0, 1, 2)]
# The pixel key of a pair, computed with the ChangeDetection worker's own function in its environment.
KEYS = """import json, sys
from geotenet.tools.online_workers.change_detection_table import pixel_key
for pre, post in json.load(sys.stdin):
    try:
        print(pixel_key(pre, post), flush=True)
    except Exception as error:
        print("error: " + " ".join(str(error).split()), flush=True)
"""


def log(message):
    print(f"[cd_tables] {message}", flush=True)


def configuration():
    need = ("GEOTENET_ROOT", "MODELS_DIR", "GEOTENET_CONDA_ENVS", "GEOTENET_ENV_CDBUILD", "GEOTENET_ENV_CDBORDER",
            "GEOTENET_ENV_VLLM", "GEOTENET_ENV_CD")
    unset = [k for k in need if not os.environ.get(k)]
    if unset:
        raise SystemExit("cd_tables: the configuration is not in the environment (unset: " + ", ".join(unset)
                         + "); run through `geotenet eval`, or export the output of `geotenet env` first")
    sys.path.insert(0, os.environ["GEOTENET_ROOT"])
    from geotenet import change_detection as CD
    rows = CD.missing(os.environ)
    if rows:
        raise SystemExit("cd_tables: tools.change_detection is live, but these are missing:\n" + CD.missing_text(rows))
    return CD.layout(os.environ)


def record_pairs(records, images):
    """The (pre, post) paths of the records with two images, as the agent resolves them (tasks/rsagent/task.py)."""
    pairs = []
    for record in json.loads(Path(records).read_text()):
        names = record.get("images") or []
        if len(names) == 2:
            pairs.append(tuple(img if os.path.isabs(img) or not images else os.path.join(images, os.path.basename(img))
                               for img in names))
    return list(dict.fromkeys(pairs))


def pixel_keys(L, pairs):
    env = dict(os.environ, PYTHONPATH=os.environ["GEOTENET_ROOT"], PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([str(L["py_key"]), "-c", KEYS], input=json.dumps([list(p) for p in pairs]), env=env,
                          capture_output=True, text=True)
    lines = done.stdout.splitlines()
    if done.returncode or len(lines) != len(pairs):
        raise SystemExit(f"cd_tables: computing the pixel keys failed (exit {done.returncode}):\n{done.stderr[-3000:]}")
    return lines


def pair_name(pre, key):
    """<pre image name without _pre_disaster>_<12 hex of the key>, in [A-Za-z0-9_-] with one "_" (the stages split
    file names on "_pre_")."""
    stem = re.sub(r"_pre(_disaster)?$", "", Path(pre).stem)
    return (re.sub(r"[^A-Za-z0-9-]+", "-", stem).strip("-")[:48] or "pair") + "_" + key[:12]


def write_atomic(path, text):
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(text)
    os.replace(tmp, path)


def stage_steps(L, work):
    images = work / "test" / "images"
    compat = str(L["code"] / "compat")
    # PYTHONPATH=compat: compat/sitecustomize.py (torch >= 2.6 loading, no ImageNet backbone download)
    torch_home = str(L["torch_home"])
    torch_1 = dict(PYTHONPATH=compat, TORCH_HOME=torch_home, TORCH_FORCE_WEIGHTS_ONLY_LOAD="1", CD_SKIP_IMAGENET="1")
    torch_2 = dict(PYTHONPATH=compat, TORCH_HOME=torch_home, OMP_NUM_THREADS="4", CD_SKIP_IMAGENET="1")
    # onnxruntime-gpu (stage 3) needs the pip CUDA 13 / cuDNN 9 libraries of its environment on LD_LIBRARY_PATH;
    # without them it falls back to the CPU (dinov3hot.py then stops)
    purelib = subprocess.run([str(L["py_border"]), "-I", "-B", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                             capture_output=True, text=True, check=True).stdout.strip()
    nv = Path(purelib) / "nvidia"
    libs = [str(nv / "cu13/lib"), str(nv / "cudnn/lib")]
    libs += [os.environ["LD_LIBRARY_PATH"]] if os.environ.get("LD_LIBRARY_PATH") else []
    gpu_libs = dict(LD_LIBRARY_PATH=":".join(libs))
    code = L["code"]
    second = ["--source", L["second_place_code"], "--weights", L["second_place_weights"], "--images", images]
    steps = [(f"1 xView2 1st place {s}", [L["py_build"], L["first_place_code"] / s.split()[0], *s.split()[1:]], torch_1)
             for s in FIRST_PLACE]
    steps += [
        ("2 xView2 2nd place", [L["py_build"], code / "second_place_loc.py", *second, "--out", work / "second_place_loc"],
         torch_2),
        ("2 xView2 2nd place 2x zoom", [L["py_build"], code / "second_place_zoom.py", *second,
                                        "--out", work / "second_place_loc_zoom2x"], torch_2),
        ("3 dinov3-hot", [L["py_border"], code / "dinov3hot.py", "--model", L["dinov3hot"], "--images", images,
                          "--out", work / "dinov3hot_maps"], gpu_libs),
        ("4 SAM 3", [L["py_sam3"], code / "sam3_buildings.py", "--sam3-source", L["sam3_code"],
                     "--weights", L["sam3_weights"], "--images", images, "--out", work / "sam3_buildings",
                     "--min-score", "0.3"], dict(HF_HUB_OFFLINE="1")),
    ]
    return steps


def run_stage(title, cmd, cwd, extra, logfile):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    env.update(extra)
    with open(logfile, "a") as handle:
        handle.write(f"\n=== {time.strftime('%F %T')} stage {title}\n$ {' '.join(map(str, cmd))}\n")
        handle.flush()
        status = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, stdout=handle,
                                stderr=subprocess.STDOUT).returncode
    if status:
        tail = Path(logfile).read_text(errors="replace").splitlines()[-25:]
        raise SystemExit(f"cd_tables: stage {title} failed (exit {status}); last lines of {logfile}:\n" + "\n".join(tail))


def build(L, pending, work, logfile):
    """Stages 1-4 for the pending pairs in <work>, then their tables (stage 5) -> {name: table}."""
    images = work / "test" / "images"
    images.mkdir(parents=True, exist_ok=True)
    for name, (pre, post) in pending.items():
        for src, side in ((pre, "pre"), (post, "post")):
            dst = images / f"{name}_{side}_disaster.png"
            if not dst.exists():
                # 8-bit BGR as the xView2 scripts read it (EXIF orientation ignored: the tool and the agent see the
                # stored pixels)
                img = cv2.imread(str(src), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                tmp = images / f".partial_{name}_{side}.png"   # no "_pre_" in it: the 1st-place scripts list the folder
                if img is None or not cv2.imwrite(str(tmp), img):
                    raise SystemExit(f"cd_tables: cannot copy {src} into {images}")
                os.replace(tmp, dst)
    if not (work / "weights").exists():
        (work / "weights").symlink_to(L["first_place_weights"])   # the 1st-place scripts read ./weights
    marks = work / ".stages"
    marks.mkdir(exist_ok=True)
    signature = "\n".join(sorted(p.name for p in images.glob("*_disaster.png")))
    for title, cmd, extra in stage_steps(L, work):
        mark = marks / re.sub(r"[^A-Za-z0-9]+", "_", title)
        if mark.exists() and mark.read_text() == signature:
            log(f"stage {title}: done in an earlier attempt")
            continue
        t = time.time()
        run_stage(title, cmd, work, extra, logfile)
        mark.write_text(signature)
        log(f"stage {title}: {time.time() - t:.0f}s")
    t = time.time()
    tables = {name: T.table(work, name) for name in pending}
    log(f"stage 5 tables: {time.time() - t:.0f}s")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--records", type=Path, help="records file (pairs: the records with two images)")
    source.add_argument("--pairs", type=Path, help="JSON list of [pre, post] image paths")
    parser.add_argument("--images", help="folder of the records' relative image names")
    parser.add_argument("--out", type=Path, required=True, help="tables folder (tables/, index.json)")
    parser.add_argument("--work", type=Path, help="work folder of the stages (default: <out>/work)")
    parser.add_argument("--log", type=Path, help="output of the stages (default: <work>/../cd_tables_build.log)")
    parser.add_argument("--keep-work", action="store_true", help="keep the work folder (the stages' maps) at the end")
    args = parser.parse_args()
    L = configuration()
    out = args.out.resolve()
    work = (args.work or out / "work").resolve()
    logfile = (args.log or work.parent / "cd_tables_build.log").resolve()
    (out / "tables").mkdir(parents=True, exist_ok=True)
    if args.records:
        pairs = record_pairs(args.records, args.images)
    else:
        pairs = [tuple(p) for p in json.loads(args.pairs.read_text())]
    absent = [p for p in pairs if not all(Path(x).is_file() for x in p)]
    for pre, post in absent:
        log(f"skipped: image not found ({pre if not Path(pre).is_file() else post})")
    pairs = [p for p in pairs if p not in absent]
    keys = pixel_keys(L, pairs) if pairs else []
    named, skipped = {}, len(absent)
    for (pre, post), key in zip(pairs, keys):
        if key.startswith("error:"):
            log(f"skipped: {pre}, {post}: {key}"); skipped += 1
            continue
        named.setdefault(key, (pair_name(pre, key), pre, post))
    ready = {key: v for key, v in named.items() if (out / "tables" / f"{v[0]}.json").exists()}
    pending = {}
    for key, (name, pre, post) in named.items():
        if key in ready:
            continue
        images = [cv2.imread(str(p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) for p in (pre, post)]
        shapes = [None if img is None else img.shape[:2] for img in images]
        if any(shape != (SIZE, SIZE) for shape in shapes):
            log(f"skipped: {pre}, {post}: the building pipeline needs {SIZE} x {SIZE} images (got {shapes})")
            skipped += 1
            continue
        pending[key] = (name, pre, post)
    log(f"{len(ready) + len(pending)} image pairs: {len(ready)} with a table in {out}, {len(pending)} to build"
        + (f" ({skipped} skipped)" if skipped else ""))
    if pending:
        t0 = time.time()
        log(f"building {len(pending)} tables in {work} (stage output: {logfile})")
        tables = build(L, {name: (pre, post) for name, pre, post in pending.values()}, work, logfile)
        for name, tab in tables.items():
            write_atomic(out / "tables" / f"{name}.json", json.dumps(tab))
        ready.update(pending)
        log(f"{len(tables)} tables built in {time.time() - t0:.0f}s")
    # index: shared by the shards of a run (each adds its pairs under a lock)
    with open(out / ".index.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index_path = out / "index.json"
        index = json.loads(index_path.read_text()) if index_path.exists() else {}
        index.update({key: f"tables/{name}.json" for key, (name, _, _) in ready.items()})
        write_atomic(index_path, json.dumps(index, indent=0))
    log(f"index: {len(index)} pairs -> {out / 'index.json'}")
    if pending and not args.keep_work and work.exists():
        shutil.rmtree(work)


if __name__ == "__main__":
    main()
