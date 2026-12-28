"""Shared HTTP server of the Earth-Bench perception services (CPU), with the routes of Earth-Agent's online_infer."""
import argparse
import collections
import json
import os
import pickle
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# The Earth-Agent checkout (benchmarks/earth_bench/setup.sh): image paths in requests are relative to it.
REPO = os.environ["EARTH_AGENT_DIR"]
# Code checkouts and weights of the perception models (benchmarks/earth_bench/setup.sh).
MODELS = os.environ["EARTH_MODELS_DIR"]


class _Namespace:
    """Stands in for argparse.Namespace inside training checkpoints (training arguments, not weights)."""
    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {})


class _RestrictedUnpickler(pickle.Unpickler):
    ALLOWED = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"),
               ("torch._utils", "_rebuild_parameter")}

    def find_class(self, module, name):
        import torch
        if (module, name) in self.ALLOWED:
            return getattr(__import__(module, fromlist=[name]), name)
        if module == "torch" and name.endswith("Storage"):
            return getattr(torch, name)
        if (module, name) == ("argparse", "Namespace"):
            return _Namespace
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


class _RestrictedPickle:
    Unpickler = _RestrictedUnpickler
    load = pickle.load


def safe_state_dict(path, key=None):
    """{name: tensor} from an untrusted checkpoint, without running its code."""
    import torch
    obj = torch.load(path, map_location="cpu", pickle_module=_RestrictedPickle)
    if key and isinstance(obj, dict) and key in obj:
        obj = obj[key]
    elif isinstance(obj, dict):
        for k in ("model", "state_dict", "model_state_dict"):
            if k in obj and isinstance(obj[k], dict):
                obj = obj[k]
                break
    return collections.OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in obj.items()
                                   if hasattr(v, "shape"))


def serve(name, handler, port):
    """POST /<name>/predict with a JSON body -> handler(body) -> JSON reply; GET /health."""
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply({"ok": True, "service": name}) if self.path.startswith("/health") else self.send_error(404)

        def do_POST(self):
            if self.path.rstrip("/") != f"/{name}/predict":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            with lock:
                try:
                    self.reply(handler(body))
                except Exception as e:
                    traceback.print_exc()
                    self.reply({"status": "error", "message": str(e)})

    os.chdir(REPO)
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"{name} service ready on 127.0.0.1:{port}", flush=True)
    server.serve_forever()


def port_arg():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    return p.parse_args().port
