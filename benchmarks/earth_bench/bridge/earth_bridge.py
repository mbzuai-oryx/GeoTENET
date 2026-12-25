"""HTTP bridge between GeoTENET's tool manager and Earth-Bench's tools (GET /list, GET /health, POST /call)."""
import argparse
import asyncio
import json
import os
import re
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient


TIF = re.compile(r"[\w./\\:~-]+\.tiff?\b", re.I)


def band_count(path, roots):
    """Band count of a GeoTIFF given as an absolute path or relative to one of `roots`, else None."""
    from osgeo import gdal
    gdal.PushErrorHandler("CPLQuietErrorHandler")
    try:
        for root in roots:
            candidate = Path(path) if os.path.isabs(path) else Path(root) / path
            if candidate.is_file():
                ds = gdal.Open(str(candidate))
                return ds.RasterCount if ds is not None else None
    finally:
        gdal.PopErrorHandler()
    return None


def band_note(arguments, text, roots):
    """"[Raster note: x.tif has 3 bands ...]" for multi-band GeoTIFFs among the call's arguments and reply."""
    paths = []

    def walk(value):
        if isinstance(value, str):
            paths.extend(TIF.findall(value))
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v)
        elif isinstance(value, dict):
            for v in value.values():
                walk(v)
    walk(arguments)
    paths += TIF.findall(text or "")[:40]
    notes, seen = [], set()
    for path in paths[:80]:
        if path in seen:
            continue
        seen.add(path)
        n = band_count(path, roots)
        if n and n > 1:
            notes.append(f"{path if len(path) <= 80 else Path(path).name} has {n} bands")
    if not notes:
        return ""
    more = f" (and {len(notes) - 6} more)" if len(notes) > 6 else ""
    return ("\n[Raster note: " + "; ".join(notes[:6]) + more + ". Whether a tool pools all bands or reads only band 1 (or the bands its "
            "arguments select) is stated in its description.]")


MULTIBAND_RETURNS = re.compile(r"\b(two|three|four|five|six|seven|eight|\d+)\s+bands\b|\bbands\b", re.I)


def resolve(path, roots):
    """Absolute path of an existing file given absolute or relative to one of roots, else None."""
    for root in roots:
        candidate = Path(path) if os.path.isabs(path) else Path(root) / path
        if candidate.is_file():
            return str(candidate.resolve())
    return None


OUTPUT_ARG = re.compile(r"output|save|dest", re.I)
PATHLIKE = re.compile(r"[\\/]|\.[A-Za-z0-9]{2,5}$")
PATH_ARG = re.compile(r"path|dir|file|folder", re.I)      # an argument named as a path (e.g. dir_path)


def output_relative(args, out):
    """The tools write outputs relative to the run's output folder ("<folder>/x.tif" ->
    <out>/<folder>/x.tif) but resolve INPUT paths relative to the repository root, so an output passed back as an
    input by the path the tool used would fail ("Failed to open <folder>/lst.tif"). An input path (or list item) that does
    not exist as given but exists under the output folder is pointed there; output arguments and existing paths are
    left alone. Returns (new args, number of paths rewritten)."""
    changed = 0

    def fix(value, key):
        nonlocal changed
        if (not isinstance(value, str) or os.path.isabs(value) or os.path.exists(value)
                or not (PATHLIKE.search(value) or PATH_ARG.search(str(key)))):
            return value
        candidate = Path(out) / value
        if candidate.exists():
            changed += 1
            return str(candidate)
        return value

    new = {}
    for k, v in args.items():
        if OUTPUT_ARG.search(str(k)):
            new[k] = v
        elif isinstance(v, list):
            new[k] = [fix(x, k) for x in v]
        else:
            new[k] = fix(v, k)
    return new, changed


def returns_text(description):
    text = re.sub(r"\s+", " ", description or "")
    i = text.find("Returns")
    return text[i:i + 240] if i >= 0 else ""


def per_band_note(arguments, roots, writers, describe):
    """'[Per-band means: ...]' for multi-band rasters among the arguments that a tool documenting several output
    bands wrote in this run; the value of the call averages all bands, which the tools reading one band do not."""
    from osgeo import gdal
    import numpy as np
    paths = []

    def walk(value):
        if isinstance(value, str):
            paths.extend(TIF.findall(value))
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v)
        elif isinstance(value, dict):
            for v in value.values():
                walk(v)
    walk(arguments)
    parts, writer_docs = [], {}
    gdal.PushErrorHandler("CPLQuietErrorHandler")
    try:
        for path in paths[:12]:
            full = resolve(path, roots)
            tool = writers.get(full) if full else None
            if not tool or not MULTIBAND_RETURNS.search(returns_text(describe(tool))):
                continue
            ds = gdal.Open(full)
            if ds is None or ds.RasterCount < 2:
                continue
            means = []
            for b in range(1, ds.RasterCount + 1):
                arr = ds.GetRasterBand(b).ReadAsArray().astype("float64")
                arr = np.where(np.isinf(arr), np.nan, arr)
                means.append(f"band {b} = {float(np.nanmean(arr)):.6g}")
            parts.append(f"{path if len(path) <= 80 else Path(path).name}: " + ", ".join(means))
            writer_docs[tool] = returns_text(describe(tool))
    finally:
        gdal.PopErrorHandler()
    if not parts:
        return ""
    docs = " ".join(f"(written by a tool whose description says: {doc})" for doc in writer_docs.values())
    return ("\n[Per-band means: " + "; ".join(parts[:6]) + ". A tool that pools all bands (see its description) mixes these bands "
            "into one value. " + docs + "]")


def same_file_note(arguments, roots):
    """'[Input note: ...]' when one GeoTIFF is passed to two parameters whose names differ by more than a digit."""
    seen = {}
    for name, value in (arguments or {}).items():
        for v in (value if isinstance(value, list) else [value]):
            if isinstance(v, str) and TIF.fullmatch(v.strip()):
                full = resolve(v.strip(), roots) or v.strip()
                seen.setdefault(full, []).append(str(name))
    notes = []
    for full, names in seen.items():
        kinds = {re.sub(r"\d+", "", n) for n in names}
        if len(set(names)) >= 2 and len(kinds) >= 2:
            notes.append(f"{Path(full).name} was passed as " + " and ".join(f"'{n}'" for n in sorted(set(names))))
    if not notes:
        return ""
    return ("\n[Input note: " + "; ".join(notes[:3]) + ". Unless the tool's description allows one file for both, these "
            "parameters expect different inputs: check that each argument is a file of the kind its parameter "
            "describes.]")


LAUNCHER = Path(__file__).resolve().with_name("earth_server_launch.py")
# endpoints of the live perception services, in the order of their run_servers.sh (Perception_live.py)
PERCEPTION_SERVICES = ("sam2", "remotesam", "instructsam", "remoteclip", "striprcnn", "sm3det", "changeos", "mscn")


def perception_endpoints():
    """--<service>_endpoint arguments for Perception_live.py: http://EARTH_PERCEPTION_HOST:(EARTH_PERCEPTION_PORT_BASE + i)."""
    host = os.environ.get("EARTH_PERCEPTION_HOST") or "127.0.0.1"
    base = int(os.environ.get("EARTH_PERCEPTION_PORT_BASE") or 26100)
    args = []
    for i, name in enumerate(PERCEPTION_SERVICES):
        args += [f"--{name}_endpoint", f"http://{host}:{base + i}"]
    return args


def specs(repo, out):
    """Their config.json servers with their runner's path rewriting: tools/X.py -> agent/tools/X.py (run from the
    repository root; Perception.py -> Perception_live.py) and the tmp/tmp/out placeholder -> this run's output folder;
    our environment's python."""
    config = json.loads((repo / "agent/config.json").read_text())
    servers = {}
    for name, server in config["mcpServers"].items():
        args = []
        for arg in server["args"]:
            if "tmp/tmp/out" in arg:
                args.append(str(out))
            elif arg.startswith("tools/"):
                args.append("agent/" + arg.replace("Perception.py", "Perception_live.py"))
            else:
                args.append(arg)
        # each server starts through earth_server_launch.py, which removes the tools' output schemas: a NaN in a result
        # (e.g. a fully masked image) otherwise made the client reject the whole result
        if name == "Perception":      # service endpoints from the environment
            args += perception_endpoints()
        servers[name] = dict(command=sys.executable, args=[str(LAUNCHER)] + args, transport="stdio")
    return servers


async def load(repo, out):
    client = MultiServerMCPClient(specs(repo, out))
    tools, rows = {}, []
    for name in specs(repo, out):
        for t in await client.get_tools(server_name=name):
            schema = t.args_schema if isinstance(t.args_schema, dict) else t.args_schema.model_json_schema()
            rows.append(dict(name=t.name, alias=t.name, server=name, description=t.description, args_schema=schema))
            tools[t.name] = t
    return client, tools, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--dump")
    args = p.parse_args()
    repo, out = args.repo.resolve(), args.out.resolve()
    dump = Path(args.dump).resolve() if args.dump else None    # before the chdir below
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(repo)          # their runner's working folder: question data and cache keys are relative to it
    # The tool servers inherit this working folder, and one tool writes scratch files into it (ATI: temp_src.tif /
    # temp_dst.tif). The repo folder may not be writable from the account that runs the benchmark (every ATI call then
    # fails with "'NoneType' object has no attribute 'SetGeoTransform'"), and two runs sharing it could overwrite each
    # other's scratch files. So each run works in its own folder under --out that links every top-level entry of the
    # repo: relative names (benchmark/data/..., cache keys) stay exactly the same.
    work = out / "_workdir"
    work.mkdir(parents=True, exist_ok=True)
    for entry in repo.iterdir():
        link = work / entry.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(entry, target_is_directory=entry.is_dir())
    os.chdir(work)
    port = args.port
    if not port:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    client, tools, rows = asyncio.run_coroutine_threadsafe(load(repo, out), loop).result()
    if dump:
        dump.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        print(f"{len(rows)} tools -> {dump}")
        return
    lock = threading.Lock()
    writers = {}     # absolute path of a raster written in this run -> the tool that wrote it
    descriptions = {r["name"]: r.get("description") or "" for r in rows}
    # tool descriptions corrected against the tools' code, used by the bridge's notes
    descriptions_file = Path(__file__).resolve().parents[1] / "tool_descriptions.json"
    if descriptions_file.exists():
        descriptions.update({k: v for k, v in json.loads(descriptions_file.read_text()).items() if k in descriptions})
    # file arguments: string-typed or untyped (no "type"/"anyOf"; their descriptions say str) arguments named *_path (not
    # a folder to list) -> may be given as lists
    FILE_ARGS = {}
    for r in rows:
        props = ((r.get("args_schema") or {}).get("properties") or {})
        FILE_ARGS[r["name"]] = tuple(k for k, v in props.items()
                                     if isinstance(v, dict) and k.endswith("_path") and k != "dir_path"
                                     and (v.get("type") == "string" or not (v.get("type") or v.get("anyOf") or v.get("items"))))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/list"):
                self.reply(rows)
            elif self.path.startswith("/health"):
                self.reply({"ok": True, "tools": len(rows)})
            else:
                self.send_error(404)

        def call_one(self, name, args, notes=True):
            """One tool call -> (text, error_code); the notes only when `notes` (the first item of a list call)."""
            tool = tools.get(name)
            try:
                args, _rewritten = output_relative(args, out)      # inputs given by their output-folder path
                result = asyncio.run_coroutine_threadsafe(tool.ainvoke(args), loop).result(1800)
                if isinstance(result, list):      # MCP content blocks
                    result = "\n".join(b.get("text", json.dumps(b)) if isinstance(b, dict) else str(b) for b in result)
                text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
                if notes:
                    try:
                        text += band_note(args, text, (os.getcwd(), str(out)))
                    except Exception as error:      # a note must never break a call
                        print(f"band note failed: {error}", flush=True)
                try:     # per-band means and same-file notes; record the rasters this call wrote
                    if notes and "mean" in name.lower():
                        text += per_band_note(args, (os.getcwd(), str(out)), writers, descriptions.get)
                    if notes:
                        text += same_file_note(args, (os.getcwd(), str(out)))
                    for path in TIF.findall(text)[:40] + [v for k, v in args.items() if "output" in str(k).lower() and isinstance(v, str)]:
                        full = resolve(path, (os.getcwd(), str(out)))
                        if full and name and "mean" not in name.lower():
                            writers.setdefault(full, name)
                except Exception as error:
                    print(f"notes failed: {error}", flush=True)
                return text, 0
            except Exception as e:
                return f"Error in {name}: {e}", 1

        def do_POST(self):
            if not self.path.startswith("/call"):
                self.send_error(404)
                return
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            name, args = req.get("name") or "", req.get("arguments") or {}
            if tools.get(name) is None:
                self.reply({"text": f"Tool {name} not found.", "error_code": 1})
                return
            with lock:
                listed = [k for k, v in args.items() if k in FILE_ARGS.get(name, ()) and isinstance(v, list)]
                if not listed:
                    text, code = self.call_one(name, args)
                    self.reply({"text": text, "error_code": code})
                    return
                # a list given for a single-file argument: the tool
                # runs once per list item (item i of every list together; other values shared); a single output path
                # becomes one numbered output per item
                sizes = {k: len(args[k]) for k in listed}
                n = max(sizes.values())
                if len(set(sizes.values())) != 1 or n == 0:
                    self.reply({"text": f"Error in {name}: the lists must have the same, non-zero length "
                                        f"({', '.join(f'{k}: {v}' for k, v in sizes.items())}).", "error_code": 1})
                    return
                outs = [k for k in FILE_ARGS.get(name, ()) if "output" in k.lower() and isinstance(args.get(k), str)]
                lines, failed = [], 0
                for i in range(n):
                    item = {k: (v[i] if k in listed else v) for k, v in args.items()}
                    for k in outs:
                        stem, dot, ext = args[k].rpartition(".")
                        item[k] = f"{stem}_{i + 1}.{ext}" if dot else f"{args[k]}_{i + 1}"
                    text, code = self.call_one(name, item, notes=(i == 0))
                    failed += code != 0
                    shown = text if len(text) <= 300 else text[:300] + " ..."
                    lines.append(f"[{i + 1}] " + (f"({', '.join(f'{k}={item[k]}' for k in outs)}) " if outs else "") + shown)
                head = (f"{name} ran {n} times, once per list item"
                        + (f"; {failed} of {n} failed" if failed else "") + ":\n")
                self.reply({"text": head + "\n".join(lines), "error_code": 1 if failed else 0})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"bridge ready on 127.0.0.1:{server.server_address[1]} with {len(rows)} tools", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
