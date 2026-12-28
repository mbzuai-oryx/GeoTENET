"""OCR worker: HunyuanOCR in an isolated child process per request (geotenet/tools/ocr/ocr_backend.py)."""
import argparse
import atexit
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import uuid

from server_lease import MemorySwitchError, ServerLease, executor_url

NO_TEXT = "No text found in the image."
CUT_NOTE = "(OCR output was cut at the token limit; the text may be incomplete.)"


def rows_before_cut(result):
    """Records of the complete rows of a Hunyuan reply cut at the token limit (None when there is no such cut or no
    complete row). The rows go through the strict parser of geotenet/tools/ocr/backends.py, so each kept row is a valid one."""
    metadata = result.get("metadata") or {}
    raw, size = result.get("raw"), metadata.get("image_size")
    if metadata.get("finish_reason") != "length_or_missing_eos" or not isinstance(raw, str) or not size:
        return None
    from geotenet.tools.ocr.backends import parse_hunyuan_spotting
    start = raw.find("[")
    if start < 0:
        return None
    decoder, rows, i = json.JSONDecoder(), [], start + 1
    while True:
        while i < len(raw) and raw[i] in " \t\r\n,":
            i += 1
        if i >= len(raw) or raw[i] != "{":
            break
        try:
            row, i = decoder.raw_decode(raw, i)
        except ValueError:
            break  # the row the cut went through
        rows.append(row)
    return parse_hunyuan_spotting(json.dumps(rows), *size) if rows else None


def _lines(records):
    lines = []
    for row in records:
        xs, ys = zip(*row["polygon"])
        box = tuple(int(v) for v in (min(xs), min(ys), max(xs), max(ys)))
        lines.append(f"{box} {row['text']}")
    return lines


def tool_response(result):
    if result.get("status") != "ok":
        try:
            records = rows_before_cut(result)
        except ValueError:
            records = None
        if records:  # keep what was read before the cut instead of discarding it
            return {"text": "\n".join(_lines(records)) + "\n" + CUT_NOTE, "error_code": 0}
        return {"text": "Error in OCR: " + str(result.get("reason", "Hunyuan inference failed")), "error_code": 1}
    if not result["ocr"]:
        return {"text": NO_TEXT, "error_code": 4}  # a valid empty result, as TextToBbox's "no detections"
    return {"text": "\n".join(_lines(result["ocr"])), "error_code": 0}


class OCRRunner:
    def __init__(self, config_path, trace, base_url):
        self.path = Path(config_path)
        self.config = json.loads(self.path.read_text())
        self.trace = Path(trace)
        self.trace.parent.mkdir(parents=True, exist_ok=True)
        self.base_url = base_url
        self.child = None
        self.lock = threading.Lock()
        self.blocked = None

    def close(self):
        if self.child is not None:
            if self.child.poll() is None:
                os.killpg(self.child.pid, signal.SIGTERM)
                try:
                    self.child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(self.child.pid, signal.SIGKILL)
                    self.child.wait(timeout=20)
            self.child = None

    def generate(self, params):
        if not isinstance(params, dict) or set(params) != {"image"} or not isinstance(params.get("image"), str):
            return {"text": "OCR requires only an image path", "error_code": 2}
        image = Path(params["image"])
        if not image.is_absolute():
            image = Path(self.config["image_dir"]) / image
        image = image.resolve()
        # Resolve the roots like the image (as the TextToBbox router does): a symlinked image folder must not reject
        # every image.
        if not image.is_file() or not any(image.is_relative_to(Path(p).resolve()) for p in self.config["allowed_roots"]):
            return {"text": "Image not found or outside evaluation roots", "error_code": 3}
        with self.lock:
            if self.blocked:
                return {"text": "Error in OCR: " + self.blocked, "error_code": 1}
            directory = Path(self.config["artifact_root"]) / uuid.uuid4().hex
            directory.mkdir(parents=True)
            output = directory / "response.json"
            started = time.monotonic()
            event = {"backend": "hunyuanocr_1_5", "image": str(image), "response_path": str(output)}
            switch = ServerLease(self.base_url, cleanup=self.close)
            try:
                with switch:
                    command = [self.config["python"], self.config["backend_script"], "--config", str(self.path),
                               "--image", str(image), "--output", str(output)]
                    with (directory / "backend.log").open("w") as log:
                        self.child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        try:
                            status = self.child.wait(timeout=self.config["request_timeout_seconds"])
                        except BaseException:
                            self.close()
                            raise
                        self.child = None
                    if not output.exists():
                        raise RuntimeError(f"Hunyuan child exited {status}; see {directory / 'backend.log'}")
                    result = json.loads(output.read_text())
                    response = tool_response(result)
                    if status != 0 and result.get("status") == "ok":  # a cut reply exits 1 but is recovered above
                        raise RuntimeError(f"Hunyuan child exited {status} despite a success response")
            except Exception as exc:
                self.close()
                if isinstance(exc, MemorySwitchError):
                    self.blocked = str(exc)
                response = {"text": f"Error in OCR: {type(exc).__name__}: {exc}", "error_code": 1}
            event.update(response=response, elapsed_seconds=time.monotonic() - started, memory_switch=switch.snapshot())
            with self.trace.open("a") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
            return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--controller-address", required=True)
    parser.add_argument("--worker-address", default="auto")
    parser.add_argument("--ocr-config", required=True)
    parser.add_argument("--no-register", action="store_true")
    args = parser.parse_args()
    from geotenet.tools.online_workers.base_tool_worker import BaseToolWorker
    trace = Path(os.environ["EVAL_WORKER_LOG_DIR"]) / "hunyuan_ocr.jsonl"
    runner = OCRRunner(args.ocr_config, trace, executor_url())
    atexit.register(runner.close)

    class Worker(BaseToolWorker):
        def generate(self, params):
            return runner.generate(params)

    try:
        Worker(controller_addr=args.controller_address, worker_addr=args.worker_address, model_name="OCR",
               model_path="hunyuanocr_1_5_isolated", device="cpu", host=args.host, port=args.port,
               no_register=args.no_register, limit_model_concurrency=1, task_timeout=600).run()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
