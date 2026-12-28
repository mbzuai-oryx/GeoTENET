"""Client of one detector process (detector_process.py): JSON lines over stdin/stdout, with a deadline per request."""

import atexit
import json
import os
from pathlib import Path
import select
import subprocess
import threading
import time
import uuid


class DetectorClient:
    def __init__(self, config_path, log_dir, timeout=480):
        self.path = Path(config_path)
        self.config = json.loads(self.path.read_text())
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.process = self.backend = self.log = None
        self.buffer = b""
        self.lock = threading.Lock()
        atexit.register(self.close)

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=15)
            self.process.stdin.close()
            self.process.stdout.close()
        if self.log:
            self.log.close()
        self.process = self.backend = self.log = None
        self.buffer = b""

    def start(self, name):
        if self.backend == name and self.process.poll() is None:
            return
        self.close()
        model = self.config["models"][name]
        env = dict(os.environ, **model.get("environment", {}))
        env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   PYTHONPATH=os.pathsep.join([self.config["backend_source"], *model.get("pythonpath", [])]))
        self.log = (self.log_dir / f"{name}.log").open("ab", buffering=0)
        command = [model["python"], "-u", str(Path(__file__).resolve().with_name("detector_process.py")),
                   "--config", str(self.path), "--backend", name]
        self.process = subprocess.Popen(command, env=env, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=self.log, bufsize=0)
        self.backend = name

    def __call__(self, name, arguments):
        with self.lock:
            try:
                self.start(name)
                request_id = uuid.uuid4().hex
                message = json.dumps(dict(id=request_id, arguments=arguments)).encode() + b"\n"
                self.process.stdin.write(message)
                deadline = time.monotonic() + self.config.get("detector_timeouts", {}).get(name, self.timeout)
                while True:
                    if b"\n" in self.buffer:
                        line, self.buffer = self.buffer.split(b"\n", 1)
                        row = json.loads(line)
                        if row.get("id") != request_id:
                            raise RuntimeError("Specialist response ID mismatch")
                        if "error" in row:
                            raise RuntimeError(row["error"])
                        return row["prediction"]
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                        raise TimeoutError(f"{name} load/inference exceeded {self.timeout}s")
                    chunk = os.read(self.process.stdout.fileno(), 65536)
                    if not chunk:
                        raise RuntimeError(f"{name} specialist exited; see {self.log.name}")
                    self.buffer += chunk
                    if len(self.buffer) > 32 * 1024 * 1024:
                        raise RuntimeError("Oversized specialist response")
            except Exception:
                self.close()
                raise
