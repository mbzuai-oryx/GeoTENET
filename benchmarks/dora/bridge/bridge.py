"""HTTP bridge between GeoTENET's tool manager and DORA's 108 tools (GET /list, GET /health, POST /call)."""
import argparse
import asyncio
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient

from dora.agent import mcp_tools as M


def failure(obj):
    """DORA's stub results anywhere in a reply -> {"tool", "status": "failed", "error": DORA's message, "inputs"}."""
    if isinstance(obj, list):
        return [failure(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    if obj.get("status") == "stub":
        inputs = {k: v for k, v in (obj.get("inputs") or {}).items() if k not in ("error", "note")}
        given = obj.get("inputs") or {}
        message = obj.get("error") or given.get("error") or given.get("note") or "the call failed"
        return {"tool": obj.get("tool"), "status": "failed", "error": str(message), "inputs": inputs}
    return {k: failure(v) for k, v in obj.items()}


def present(name, text):
    """(text, error_code) of a DORA reply as our tool manager returns it."""
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return text, 0
    if not isinstance(parsed, (dict, list)):
        return text, 0
    fixed = failure(parsed)
    if isinstance(fixed, dict) and fixed.get("status") == "failed" and isinstance(parsed, dict) and parsed.get("status") == "stub":
        return f"Error in {fixed.get('tool') or name}: {fixed['error']}", 1
    steps = fixed.get("results") if isinstance(fixed, dict) else fixed     # a loop reply: {"results": [...]} or the list
    if isinstance(steps, list) and steps and all(isinstance(s, dict) and isinstance(s.get("last_obs"), dict)
                                                 and s["last_obs"].get("status") == "failed" for s in steps):
        first = steps[0]["last_obs"]
        return (f"Error in {name}: all {len(steps)} iterations failed; first failure: {first.get('tool')}: "
                f"{first.get('error')}"), 1
    error = isinstance(fixed, dict) and fixed.get("error") not in (None, "", False)
    return (json.dumps(fixed, ensure_ascii=False) if fixed != parsed else text), 1 if error else 0


async def load(tmp):
    specs = M.server_specs(Path(tmp), None, 0)        # gpu None: the Perception server inherits CUDA_VISIBLE_DEVICES
    client = MultiServerMCPClient(specs)
    raw = []
    for name in specs:
        raw.extend(await client.get_tools(server_name=name))
    dotted = {M.to_model_tool_name(t.name): t.name for t in raw}
    tools = [M._with_normalized_args(t) for t in M._alias_for_model(raw)]
    by_name = {}
    rows = []
    for t in tools:
        schema = t.args_schema if isinstance(t.args_schema, dict) else t.args_schema.model_json_schema()
        rows.append(dict(name=dotted[t.name], alias=t.name, description=t.description, args_schema=schema))
        by_name[dotted[t.name]] = t
        by_name[t.name] = t
    return client, by_name, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tmp", required=True)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--dump")
    p.add_argument("--summarizer-upstream", help="our vLLM server, e.g. http://127.0.0.1:8000/v1")
    p.add_argument("--summarizer-model", default="Qwen/Qwen3.8-27B", help="served model name on that server")
    p.add_argument("--summarizer-effort", default="medium", help="Qwen3.8 reasoning_effort: low | medium | xhigh")
    p.add_argument("--summarizer-log", help="JSONL log of the summarizer calls")
    args = p.parse_args()
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    port = args.port
    if not port:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
    if args.summarizer_upstream:
        # read by DORA's model.summarize (dora/tools/model.py) in the tool servers, which copy this environment
        os.environ.update(DORA_SUMMARIZE_MODEL=args.summarizer_model, DORA_SUMMARIZE_API_KEY="local",
                          DORA_SUMMARIZE_BASE_URL=f"http://127.0.0.1:{port}/summarizer/v1")
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    client, tools, rows = asyncio.run_coroutine_threadsafe(load(tmp), loop).result()
    if args.dump:
        Path(args.dump).write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        print(f"{len(rows)} tools -> {args.dump}")
        return
    lock = threading.Lock()

    served = {}

    def base_model():
        """The id of the upstream server's base model: the /models entry without a parent (LoRA adapters have one);
        our pipeline serves it under its snapshot path, not under --summarizer-model."""
        if "id" not in served:
            try:
                with urllib.request.urlopen(args.summarizer_upstream.rstrip("/") + "/models", timeout=30) as resp:
                    rows = json.loads(resp.read()).get("data") or []
                base = [r["id"] for r in rows if not r.get("parent")]
                served["id"] = base[0] if base else None
            except Exception:
                return None          # server not up yet: retried on the next call
        return served["id"]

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

        def summarizer(self, body):
            """DORA's summarizer request -> our vLLM server, with the thinking setting added; logged."""
            started = time.time()
            req = json.loads(body or b"{}")
            # thinking as our own planner requests it (chat template kwargs), on the server's base model (no adapter)
            req["chat_template_kwargs"] = dict(req.get("chat_template_kwargs") or {}, enable_thinking=True,
                                               reasoning_effort=args.summarizer_effort)
            req["model"] = base_model() or req.get("model")
            images = sum(1 for m in req.get("messages") or [] if isinstance(m.get("content"), list)
                         for c in m["content"] if isinstance(c, dict) and c.get("type") == "image_url")
            url = args.summarizer_upstream.rstrip("/") + self.path[len("/summarizer/v1"):]
            request = urllib.request.Request(url, data=json.dumps(req).encode(), headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=1800) as resp:
                    status, payload = resp.status, resp.read()
            except urllib.error.HTTPError as e:
                status, payload = e.code, e.read()
            except Exception as e:
                status, payload = 502, json.dumps({"error": {"message": str(e)}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            if args.summarizer_log:
                row = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), seconds=round(time.time() - started, 1), status=status,
                           images=images, record=(tmp / ".session").read_text() if (tmp / ".session").exists() else None,
                           model=req.get("model"), temperature=req.get("temperature"), max_tokens=req.get("max_tokens"),
                           effort=req["chat_template_kwargs"].get("reasoning_effort"))
                try:
                    out = json.loads(payload)
                    choice = (out.get("choices") or [{}])[0]
                    message = choice.get("message") or {}
                    row.update(finish_reason=choice.get("finish_reason"), usage=out.get("usage"),
                               content_chars=len(message.get("content") or ""),
                               reasoning_chars=len(message.get("reasoning_content") or message.get("reasoning") or ""),
                               error=(out.get("error") or {}).get("message") if isinstance(out.get("error"), dict) else out.get("error"))
                except (ValueError, AttributeError):
                    row["error"] = payload[:300].decode(errors="replace")
                with open(args.summarizer_log, "a") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        def do_POST(self):
            if args.summarizer_upstream and self.path.startswith("/summarizer/v1/"):
                self.summarizer(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                return
            if not self.path.startswith("/call"):
                self.send_error(404)
                return
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            tool = tools.get(req.get("name"))
            if tool is None:
                self.reply({"text": f"Tool {req.get('name')} not found.", "error_code": 1})
                return
            with lock:
                session = tmp / ".session"
                session.write_text(str(req.get("record") or "no_record").replace("/", "_").replace("::", "__"))
                try:
                    out = asyncio.run_coroutine_threadsafe(tool.ainvoke(req.get("arguments") or {}), loop).result(1800)
                    if isinstance(out, list):      # MCP content blocks
                        out = "\n".join(b.get("text", json.dumps(b)) if isinstance(b, dict) else str(b) for b in out)
                    text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str)
                    text, error_code = present(req.get("name"), text)
                    self.reply({"text": text, "error_code": error_code})
                except Exception as e:
                    self.reply({"text": f"Tool {req.get('name')} failed: {e}", "error_code": 1})
                finally:
                    session.unlink(missing_ok=True)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"bridge ready on 127.0.0.1:{server.server_address[1]} with {len(rows)} tools", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
