"""DORA v1.1 questions -> GeoTENET records (515), built from DORA's task files on this machine (absolute input paths)."""
import argparse
import json
import re
import sys
from pathlib import Path

from dora.agent.prompts import answer_fields_hint, build_prompt
from dora.benchmark import TASKS, load_questions, load_samples, normalize_classes_for_tools
from dora.paths import DATA_ROOT

RASTER = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


def leaves(value, prefix=""):
    """(name, spec) per input file of an input_data manifest; spec = dict with image_path/path or a bare path."""
    if isinstance(value, str):
        yield prefix, {"path": value}
        return
    if not isinstance(value, dict):
        return
    if "image_path" in value or "path" in value:
        yield prefix, value
        return
    for k, v in value.items():
        if isinstance(v, (dict, str)) and (isinstance(v, dict) or v.lower().endswith(RASTER + (".geojson", ".json", ".shp"))):
            yield from leaves(v, f"{prefix}.{k}" if prefix else k)


def inline_values(value, prefix=""):
    """(name, value) per input_data value that is not an input file (what leaves() skips): lists, numbers, strings that
    are not file paths, at any depth of the non-file groups."""
    if not isinstance(value, dict) or "image_path" in value or "path" in value:
        return
    for k, v in value.items():
        name = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            yield from inline_values(v, name)
        elif isinstance(v, str):
            if not v.lower().endswith(RASTER + (".geojson", ".json", ".shp")):
                yield name, v
        elif v is not None:
            yield name, v


def inline_lines(value):
    """Input-context lines of the inline (non-file) input values."""
    out = []
    for name, v in inline_values(value):
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            out.append(f"  - {name}: {len(v)} items:")
            out += [f"    - {json.dumps(x, ensure_ascii=False)}" for x in v]
        elif isinstance(v, list) and all(not isinstance(x, (dict, list)) for x in v):
            out.append(f"  - {name}: {', '.join(map(str, v))}")
        else:
            out.append(f"  - {name}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}")
    return out


def is_raster(spec):
    """A raster input: it has an image_path, or a path with a raster extension, a modality or a pixel size (DORA gives
    some rasters, e.g. the heat-island Tmrt / DSM / DEM layers, as "path" + modality + pixel_size_m)."""
    path = str(spec.get("image_path") or spec.get("path") or "")
    return bool(spec.get("image_path")) or path.lower().endswith(RASTER) or "pixel_size_m" in spec or (
        spec.get("modality") is not None and not path.lower().endswith((".geojson", ".shp", ".json")))


def raster_path(spec):
    return spec.get("image_path") or spec.get("path")


def input_line(name, spec):
    path = raster_path(spec)
    parts = []
    if is_raster(spec):
        parts.append(spec.get("modality") or "raster")
        if spec.get("pixel_size_m") is not None:
            parts.append(f"{spec['pixel_size_m']} m/px")
        bands = spec.get("band_info")
        if bands and list(bands) != ["R", "G", "B"]:
            parts.append("bands " + ", ".join(map(str, bands)))
    else:
        parts.append("vector layer" if str(path).lower().endswith((".geojson", ".shp", ".json")) else "file")
    return f"  - {name}: {', '.join(parts)}, path {path}"


TEMPORAL = re.compile(r"(^|\.)(t\d+|p\d+|phase\d+)$|temporal")


def modality_lines(files):
    """input_modality as trained (single_image / image_pair / single_geotiff / none), extended with image_series (a
    time series: t1..tn, phases) and multi_layer (co-registered layers such as optical + Tmrt + DSM + DEM)."""
    rasters = [(n, s) for n, s in files if is_raster(s)]
    names = {n.split(".")[-1] for n, _ in rasters}
    tif = [str(raster_path(s)).lower().endswith((".tif", ".tiff")) for _, s in rasters]
    if not rasters:
        modality, kind = "none", "none"
    elif len(rasters) == 1:
        kind = "geotiff" if tif[0] else "standard_image"
        modality = "single_geotiff" if tif[0] else "single_image"
    else:
        kind = "geotiff" if any(tif) else "standard_image"
        if len(rasters) == 2 and {"pre_image", "post_image"} <= names:
            modality = "image_pair"
        elif any(TEMPORAL.search(n) for n, _ in rasters):
            modality = "image_series"
        else:
            modality = "multi_layer"
    return [f"- input_modality: {modality}", f"- image_count: {len(rasters)}", f"- image_type: {kind}"]


def class_lines(classes):
    out = []
    for name, value in (classes or {}).items():
        if isinstance(value, dict):
            same = all(str(k) == str(v) for k, v in value.items())
            body = ", ".join(map(str, value)) if same else ", ".join(f"{k} {v}" for k, v in value.items())
        elif isinstance(value, list):
            body = ", ".join(map(str, value))
        else:
            body = str(value)
        out.append(f"  - {name}: {body}")
    return out


def context(q):
    """The compact input context of a DORA question (its absolute input paths, as DORA resolves them)."""
    meta = json.loads(q["context"].split("Sample Metadata:", 1)[1].strip().rsplit("}", 1)[0] + "}")
    files = list(leaves(q["input_data"]))
    lines = modality_lines(files)
    loc = meta.get("location") or {}
    disaster = str(meta.get("disaster_type") or "").strip()
    where = loc.get("name") if isinstance(loc, dict) else None
    if isinstance(loc, dict) and loc.get("lat") is not None and loc.get("lon") is not None:
        where = f"{where or 'location'} (lat {round(loc['lat'], 4)}, lon {round(loc['lon'], 4)})"
    if disaster or where:
        lines.append("- disaster: " + ", ".join(x for x in (disaster, where) if x))
    lines.append("- inputs:")
    lines += [input_line(n, s) for n, s in files] + inline_lines(q["input_data"]) or ["  - none"]
    classes, note = normalize_classes_for_tools(meta.get("classes") or {})
    if classes:
        lines.append("- classes:")
        lines += class_lines(classes)
    if note:
        lines.append(f"- note: {note}")
    return "\n".join(lines)


def answer_block(q):
    hint = answer_fields_hint(q.get("eval_spec") or {}, q.get("answer_format"))
    fields = [l for l in hint.splitlines()[1:]]
    return ("Answer with a JSON object with exactly these keys (use null for a field you cannot compute; numbers as "
            "numbers, file paths as the actual output file path):\n" + "\n".join(fields))


def record(q):
    # the trained record format: <AGENT_PROMPT> placeholder, "Input context:" header, "- key: value" lines
    turn = f"<AGENT_PROMPT>\n\nInput context:\n{context(q)}\n\nQuestion: {q['question'].strip()}\n{answer_block(q)}"
    return {"idx": q["task_scoped_question_id"], "images": [], "label": "",
            "conversation": [{"from": "human", "value": turn}]}


def questions():
    """(task file, question) in record order: the task files T1-T5, each by question id."""
    return [(fam, q) for fam in TASKS
            for q in sorted(load_questions(fam), key=lambda q: q["task_scoped_question_id"])]


def gold_values(value, top=True):
    """Leaf values of a gold answer that would identify it if they appeared in a prompt: numbers that are not small
    integers, and strings of 4+ characters (nested dict keys included; the top-level keys are the answer field names,
    which every agent is shown)."""
    if isinstance(value, dict):
        if top:
            for v in value.values():
                yield from gold_values(v, False)
            return
        for k, v in value.items():
            if isinstance(k, str) and len(k) >= 4:
                yield k
            yield from gold_values(v, False)
    elif isinstance(value, list):
        for v in value:
            yield from gold_values(v, False)
    elif isinstance(value, bool) or value is None:
        return
    elif isinstance(value, (int, float)):
        if abs(value) >= 10 or (isinstance(value, float) and value != int(value)):
            yield value
    elif isinstance(value, str) and len(value.strip()) >= 4:
        yield value.strip()


def number_pattern(value):
    forms = {repr(value), str(value)}
    if isinstance(value, float):
        forms |= {f"{value:.1f}", f"{value:.2f}", f"{value:.3f}"}
        if value == int(value):
            forms.add(str(int(value)))
    return re.compile(r"(?<![\d.])(?:" + "|".join(re.escape(f) for f in sorted(forms)) + r")(?![\d])")


def gold_scan(pairs, inject=False):
    """For every record: gold answer values found in the record text but not in DORA's own agent prompt for the same
    question (what DORA's runner shows every agent: question, sample metadata, answer fields). Returns (leaks, shown):
    leaks must be empty; shown counts gold values DORA's own prompt already contains (e.g. a class name). With inject,
    each record text gets its own gold answer appended (the scan's self-test)."""
    gold = {f"{t['task_category']}::{s['sample_id']}_task{i}": t.get("final_answer")
            for fam in TASKS for s in load_samples(fam) for i, t in enumerate(s["tasks"])}
    leaks, shown = [], 0
    for (_, q), rec in zip(pairs, (record(q) for _, q in pairs)):
        text = rec["conversation"][0]["value"]
        if inject:      # self-test of the scan: a record that does contain its gold answer must be caught
            text += "\n" + json.dumps(gold[q["task_scoped_question_id"]], ensure_ascii=False)
        official = build_prompt(q, autoplanning=True)
        for value in gold_values(gold[q["task_scoped_question_id"]]):
            if isinstance(value, str):
                ours, theirs = value in text, value in official
            else:
                pattern = number_pattern(value)
                ours, theirs = bool(pattern.search(text)), bool(pattern.search(official))
            shown += theirs
            if ours and not theirs:
                leaks.append((q["task_scoped_question_id"], value))
    return leaks, shown


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--compare", type=Path, help="a records file built elsewhere")
    p.add_argument("--reference-root", help="the DORA data root inside --compare's paths (replaced by this one's)")
    p.add_argument("--check-gold", action="store_true")
    args = p.parse_args()
    pairs = questions()
    rows = [record(q) for _, q in pairs]
    families = {f"{t['task_category']}::{s['sample_id']}_task{i}": fam
                for fam in TASKS for s in load_samples(fam) for i, t in enumerate(s["tasks"])}
    index = dict(data_root=str(DATA_ROOT),
                 records=[dict(position=k, idx=r["idx"], family=families[r["idx"]]) for k, r in enumerate(rows)])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "records_full.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    (args.out / "families.json").write_text(json.dumps(index, ensure_ascii=False, indent=1) + "\n")
    per_family = {f: sum(1 for r in index["records"] if r["family"] == f) for f in TASKS}
    print(f"{len(rows)} records (by task file {per_family}) -> {args.out / 'records_full.json'}")
    bad = [r["idx"] for r in rows if r["label"] != "" or len(r["conversation"]) != 1 or r["images"]]
    status = 0
    if bad:
        print(f"records with a label, several turns or images: {bad[:5]}")
        status = 1
    if args.compare:
        text = args.compare.read_text()
        if args.reference_root:
            text = text.replace(args.reference_root.rstrip("/") + "/", str(DATA_ROOT) + "/")
        ours = (args.out / "records_full.json").read_text()
        same = text == ours
        if not same:
            theirs = json.loads(text)
            diff = [k for k, (a, b) in enumerate(zip(theirs, rows)) if a != b]
            print(f"compare: {len(theirs)} reference records; {len(diff)} differ (first {diff[:10]})")
            status = 1
        else:
            print(f"compare: byte-identical to {args.compare}")
    if args.check_gold:
        leaks, shown = gold_scan(pairs)
        caught = len({qid for qid, _ in gold_scan(pairs, inject=True)[0]})
        print(f"gold scan: {len(leaks)} gold answer values in our records that DORA's own prompt does not show "
              f"({shown} gold values are part of DORA's own prompt, e.g. class names; self-test: with each record's "
              f"gold answer appended, {caught}/{len(pairs)} records are caught)")
        for qid, value in leaks[:20]:
            print(f"  {qid}: {value!r}")
        status = status or (1 if leaks else 0)
    sys.exit(status)


if __name__ == "__main__":
    main()
