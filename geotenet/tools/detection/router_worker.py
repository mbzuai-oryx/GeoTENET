"""TextToBbox worker: the detector router on the resident Qwen server; it also answers BaseModel requests."""

import argparse
import atexit
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
import uuid

from server_lease import MemorySwitchError, ServerLease, executor_url

# "(x1,y1,x2,y2), score" lines of a detection answer. Scores are printed with 2 decimals: detectors can differ in
# the 5th decimal between runs (GPU floating point), which would change the agent's observation; boxes are integers.
BOX_LINE = re.compile(r"^(\(-?\d+,-?\d+,-?\d+,-?\d+\)), (\d+(?:\.\d+)?(?:[eE]-?\d+)?)$")


def round_scores(response):
    """Round detection scores in the observation text; any other text (e.g. BaseModel prose) is left unchanged."""
    text = response.get("text") if isinstance(response, dict) else None
    lines = [line for line in text.split("\n") if line] if isinstance(text, str) else []
    if not lines or not all(BOX_LINE.match(line) for line in lines):
        return response
    response = dict(response)
    response["text"] = "\n".join(f"{m[1]}, {float(m[2]):.2f}" for m in map(BOX_LINE.match, lines))
    return response


def validate_action(params, config=None):
    """Reject malformed tool arguments without touching the server or the detectors."""
    if not isinstance(params, dict):
        return dict(text="Arguments must be a JSON object", error_code=2)
    if set(params) - {"image", "text", "top1", "box_threshold", "text_threshold"}:
        return dict(text="Unknown TextToBbox argument", error_code=2)
    for key in ("image", "text"):
        if not isinstance(params.get(key), str) or not params[key].strip():
            return dict(text="Missing or invalid parameter: " + key, error_code=2)
    if "top1" in params and type(params["top1"]) is not bool:
        return dict(text="top1 must be a boolean", error_code=2)
    for key in ("box_threshold", "text_threshold"):
        value = params.get(key)
        if key in params and (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1):
            return dict(text=key + " must be a finite number between 0 and 1", error_code=2)
    config = config or {}
    image = Path(params["image"])
    if not image.is_absolute():
        image = Path(config.get("image_dir", ".")) / image
    image = image.resolve()
    if not image.is_file():
        return dict(text="Image not found", error_code=3)
    allowed = config.get("allowed_roots")
    if allowed is not None and (not isinstance(allowed, list)
                               or not any(image.is_relative_to(Path(root).resolve()) for root in allowed)):
        return dict(text="Image is outside allowed_roots", error_code=3)
    return None


def base_response(result):
    if result.get("status") != "ok" or not result.get("text", "").strip():
        return {"text": "Error in BaseModel: " + str(result.get("error", result.get("status", "empty response"))),
                "error_code": 1}
    return {"text": result["text"], "error_code": 0}


class LazyClient:
    """The router / base-model client, created on first use and created again after an error closed it."""

    def __init__(self, factory):
        self.factory, self.client = factory, None

    def __call__(self, packet):
        if self.client is None:
            self.client = self.factory()
        return self.client(packet)

    def close(self):
        if self.client is not None:
            try:
                self.client.close()
            finally:
                self.client = None


class DetectorProcesses:
    """One detector process per backend, loaded once and kept for the whole run (the detectors share the GPU with the
    resident server, so nothing has to be unloaded between calls). Calls to different backends can run at the same
    time (routing.execute runs the candidates in parallel); a backend that fails is restarted on its next call.
    close() after each call keeps the processes; they stop at exit."""

    def __init__(self, factory):
        self.factory, self.clients = factory, {}
        atexit.register(self.shutdown)

    def __call__(self, name, arguments):
        if name not in self.clients:
            self.clients[name] = self.factory()
        return self.clients[name](name, arguments)

    def close(self):
        pass

    def shutdown(self):
        for client in self.clients.values():
            client.close()
        self.clients = {}


class RoutingWorker:
    """Owner of the detector processes and the router client; one call at a time."""

    def __init__(self, config, trace, specialist, selector, execute, *, executor_base_url, switch_factory):
        self.config, self.trace = config, Path(trace)
        self.trace.parent.mkdir(parents=True, exist_ok=True)
        self.specialist, self.selector, self.execute = specialist, selector, execute
        self.base_url = executor_url(executor_base_url)
        self.switch_factory = switch_factory
        self.lock = threading.Lock()
        self.blocked = None
        self.child_failure = None

    def close(self):
        errors = []
        for client in (self.specialist, self.selector):
            try:
                client.close()
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
        if errors:
            self.child_failure = "; ".join(errors)
            raise MemorySwitchError("Cannot confirm child shutdown: " + self.child_failure)

    def _check_children(self):
        if self.child_failure:
            raise MemorySwitchError("A previous child shutdown failed: " + self.child_failure)

    def detector_call(self, name, arguments):
        self._check_children()
        try:
            return self.specialist(name, arguments)
        finally:
            try:
                self.specialist.close()
            except Exception as exc:
                self.child_failure = str(exc)
                raise MemorySwitchError("Detector shutdown failed: " + str(exc)) from exc

    def selector_call(self, packetpath):
        self._check_children()
        try:
            return self.selector(packetpath)
        except BaseException:
            try:
                self.selector.close()
            except Exception as exc:
                self.child_failure = str(exc)
                raise MemorySwitchError("Selector shutdown failed: " + str(exc)) from exc
            raise

    def generate(self, params):
        if isinstance(params, dict) and set(params) == {"_base_model_request"}:
            return self.generate_base(params["_base_model_request"])
        with self.lock:
            start = time.monotonic()
            event = dict(request=params, backend_invocations=0, fallback_used=False)
            response = None
            switch = None
            try:
                response = validate_action(params, self.config)
                if response is None:
                    if self.blocked:
                        raise MemorySwitchError("GPU handoff is blocked until worker restart: " + self.blocked)
                    switch = self.switch_factory(self.base_url, cleanup=self.close)
                    with switch:
                        response, event = self.execute(params, self.config, self.detector_call, self.selector_call)
                        self._check_children()
                        if response.get("error_code") != 0 and not response.get("valid_empty"):
                            self.close()
            except Exception as exc:
                if isinstance(exc, MemorySwitchError):
                    self.blocked = str(exc)
                try:
                    self.close()
                except Exception as cleanup_error:
                    self.blocked = str(cleanup_error)
                    event["cleanup_error"] = str(cleanup_error)
                response = dict(text=f"Error in TextToBbox: {type(exc).__name__}: {exc}", error_code=1)
                event["worker_error"] = f"{type(exc).__name__}: {exc}"
            if switch is not None:
                event["memory_switch"] = switch.snapshot()
            event.update(response=response, worker_elapsed_seconds=time.monotonic() - start)
            # Invalid requests can contain NaN; keep the append-only trace valid JSON.
            event = json.loads(json.dumps(event, default=repr), parse_constant=str)
            with self.trace.open("a") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
            return response

    def generate_base(self, params):
        """One BaseModel request (image + query) to the base model, through the router's client."""
        if (not isinstance(params, dict) or set(params) != {"image", "query"}
                or any(not isinstance(params[k], str) or not params[k].strip() for k in ("image", "query"))):
            return {"text": "BaseModel requires image and query strings", "error_code": 2}
        with self.lock:
            start = time.monotonic()
            event = {"role": "basemodel", "query": params["query"]}
            switch = None
            try:
                if self.blocked:
                    raise MemorySwitchError(self.blocked)
                directory = Path(self.config["artifact_root"]) / "base_requests"
                directory.mkdir(parents=True, exist_ok=True)
                packet = directory / (uuid.uuid4().hex + ".json")
                packet.write_text(json.dumps({"kind": "basemodel", **params}) + "\n")
                event["packet_path"] = str(packet)
                switch = self.switch_factory(self.base_url, cleanup=self.close)
                with switch:
                    result = self.selector_call(packet)
                    self._check_children()
                    response = base_response(result)
                    event["backend_result"] = result
            except Exception as exc:
                if isinstance(exc, MemorySwitchError):
                    self.blocked = str(exc)
                try:
                    self.close()
                except Exception as cleanup_error:
                    self.blocked = str(cleanup_error)
                    event["cleanup_error"] = str(cleanup_error)
                response = {"text": f"Error in BaseModel: {type(exc).__name__}: {exc}", "error_code": 1}
            event.update(response=response, elapsed_seconds=time.monotonic() - start)
            if switch is not None:
                event["memory_switch"] = switch.snapshot()
            with self.trace.with_name("basemodel_shared.jsonl").open("a") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
            return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-python")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--controller-address", required=True)
    parser.add_argument("--worker-address", default="auto")
    parser.add_argument("--model-name", default="TextToBbox")
    parser.add_argument("--routing-config", required=True)
    parser.add_argument("--routing-trace", required=True)
    parser.add_argument("--no-register", action="store_true")
    args = parser.parse_args()
    if args.worker_python:
        values, skip = [], False
        for value in sys.argv[1:]:
            if skip:
                skip = False
            elif value == "--worker-python":
                skip = True
            elif not value.startswith("--worker-python="):
                values.append(value)
        os.execv(args.worker_python, [args.worker_python, str(Path(__file__).resolve()), *values])
    # The detection modules sit next to this script (the routing config is rendered elsewhere at run time).
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    config = json.loads(Path(args.routing_config).read_text())
    sys.path.insert(1, config["backend_source"])
    from detector_client import DetectorClient
    from routing import execute
    from selector_client import SelectorClient
    from geotenet.tools.online_workers.base_tool_worker import BaseToolWorker

    base = executor_url()
    config["resident_base_url"] = base
    trace = Path(args.routing_trace)
    specialist = DetectorProcesses(lambda: DetectorClient(args.routing_config, trace.parent / "detectors",
                                                          timeout=config.get("detector_timeout", 180)))
    selector = LazyClient(lambda: SelectorClient(config, timeout=config.get("selector_timeout", 900)))
    router = RoutingWorker(config, trace, specialist, selector, execute,
                           executor_base_url=base, switch_factory=ServerLease)
    atexit.register(router.close)

    class Worker(BaseToolWorker):
        def generate(self, params):
            return round_scores(router.generate(params))

    try:
        Worker(controller_addr=args.controller_address, worker_addr=args.worker_address,
               model_name=args.model_name, model_path="resident_qwen27b", device="cpu",
               no_register=args.no_register, host=args.host, port=args.port,
               limit_model_concurrency=1, task_timeout=2400.).run()
    finally:
        router.close()


if __name__ == "__main__":
    main()
