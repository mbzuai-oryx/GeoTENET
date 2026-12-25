"""Earth-Bench questions -> GeoTENET records (Auto-Planning mode)."""
import argparse
import json
import re
import sys
from pathlib import Path

SUBSETS = {"Spectrum": range(1, 101), "Products": range(101, 189), "RGB": range(189, 249)}
RASTER = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
DATED = re.compile(r"(19|20)\d{2}[-_]?\d{2}|(19|20)\d{2}(?!\d)")


def subset_of(n):
    return next(name for name, ids in SUBSETS.items() if n in ids)


def context(folder, exclude=()):
    """input_modality / image_count / image_type as trained (none, single_image, single_geotiff, image_pair), extended
    with image_series (several rasters whose names carry dates) and image_set (several separate images); then the
    data folder and its number of files (the agent lists them with get_filelist, as in their runner)."""
    if folder.is_file():        # some questions give one file instead of a folder
        files = [folder.name]
    else:
        files = sorted(p.name for p in folder.iterdir() if not p.name.startswith(".") and p.name not in exclude) \
            if folder.exists() else []
    rasters = [f for f in files if f.lower().endswith(RASTER)]
    tif = [f.lower().endswith((".tif", ".tiff")) for f in rasters]
    if not rasters:
        modality, kind = "none", "none"
    elif len(rasters) == 1:
        modality, kind = ("single_geotiff", "geotiff") if tif[0] else ("single_image", "standard_image")
    else:
        kind = "geotiff" if any(tif) else "standard_image"
        if sum(bool(DATED.search(f)) for f in rasters) >= 2:
            modality = "image_series"
        elif len(rasters) == 2:
            modality = "image_pair"
        else:
            modality = "image_set"
    return [f"- input_modality: {modality}", f"- image_count: {len(rasters)}", f"- image_type: {kind}"], len(files)


def ap_question(info, mode="ap"):
    """Their runner's choice of wording and data folder (load_questions): the autonomous-planning entry (mode ap) or the
    instruction-following one (mode if), the data folder from the AP entry or else from the other; questions without a
    data folder are skipped, as there."""
    ap = 0 if info["evaluation"][0]["type"].lower() == "autonomous planning" else 1
    data = info["evaluation"][ap].get("data") or info["evaluation"][1 - ap].get("data")
    return info["evaluation"][ap if mode == "ap" else 1 - ap]["question"].strip(), data


def record(qid, info, repo, mode="ap", exclude=()):
    question, data = ap_question(info, mode)
    lines, n_files = context(repo / data, exclude)
    choices = info.get("choices") or []
    options = "\n".join(f"{chr(ord('A') + i)}. {c}" for i, c in enumerate(choices))
    tail = "Answer with the letter of the correct choice in the form <Answer>X</Answer>." if choices else \
        "Give your final answer in the form <Answer>your answer</Answer>."
    where = f"- data folder: {data} ({n_files} files)" if not (repo / data).is_file() else f"- data folder: {data} (a single file)"
    turn = (f"<AGENT_PROMPT>\n\nInput context:\n" + "\n".join(lines) + f"\n{where}"
            f"\n\nQuestion: {question}\nData folder: {data}\n" + (options + "\n" if options else "") + tail)
    return {"idx": str(qid), "images": [], "label": "", "conversation": [{"from": "human", "value": turn}]}


def build(repo):
    questions = json.loads((repo / "benchmark/question.json").read_text())
    # files that setup.sh copies into question169 / question179 (data/data_restore.json) were not there when the records
    # were built: they are not counted
    restore = json.loads((Path(__file__).resolve().parent / "data/data_restore.json").read_text())["copy"]
    rows, skipped, empty = [], [], []
    for qid, info in questions.items():
        _, data = ap_question(info)
        if not data:
            skipped.append(qid)
            continue
        row = record(qid, info, repo, exclude=set((restore.get(str(qid)) or {}).get("files", ())))
        rows.append(row)
        if "(0 files)" in row["conversation"][0]["value"]:
            empty.append(qid)
    return rows, skipped, empty


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    rows, skipped, empty = build(args.repo.resolve())
    for row in rows:      # nothing but the question: no label, one human turn
        assert row["label"] == "" and len(row["conversation"]) == 1 and row["conversation"][0]["from"] == "human"
    text = json.dumps(rows, ensure_ascii=False, indent=1)
    if args.out:
        args.out.write_text(text)
    print(f"{len(rows)} records ({len(skipped)} without a data folder: {skipped}); folders missing or empty: {empty}")
    if args.check:
        same = json.loads(args.check.read_text()) == rows
        print(f"{'identical to' if same else 'DIFFERENT from'} {args.check}")
        sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
