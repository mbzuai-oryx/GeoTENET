"""Ownership checks of the resident Qwen server, shared by the TextToBbox, BaseModel and OCR workers."""

import argparse
import ipaddress
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit, urlunsplit

# The agent's LoRA adapters, served under these names by scripts/start_vllm.sh (the router adapter is added by
# --extra-model).
AGENT_MODELS = ("planner", "executor")


class MemorySwitchError(RuntimeError):
    """The resident server's ownership could not be established or confirmed."""


def executor_url(value=None):
    """The resident server's loopback origin (value, else $VLM_EXECUTOR_BASE_URL), without /v1."""
    value = value or os.environ.get("VLM_EXECUTOR_BASE_URL")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A loopback executor_base_url or VLM_EXECUTOR_BASE_URL is required")
    parsed = urlsplit(value.strip())
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or parsed.path.rstrip("/") not in {"", "/v1"}):
        raise ValueError("Executor URL must be a loopback HTTP(S) origin, optionally ending in /v1")
    host = parsed.hostname.lower()
    # Pin localhost instead of trusting proxy settings or DNS resolution.
    if host == "localhost":
        host = "127.0.0.1"
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError("Executor URL must use localhost or a literal loopback address") from exc
    if not address.is_loopback:
        raise ValueError("Executor URL must be loopback; remote sleep control is forbidden")
    host = f"[{address}]" if address.version == 6 else str(address)
    if parsed.port is not None:
        host += f":{parsed.port}"
    return urlunsplit((parsed.scheme, host, "", "", ""))


def process_job(pid):
    values = Path(f"/proc/{int(pid)}/environ").read_bytes().split(b"\0")
    return dict(value.split(b"=", 1) for value in values if b"=" in value).get(b"SLURM_JOB_ID", b"").decode()


def check_contract(base_url, contract, *, session=None):
    import requests

    origin = executor_url(base_url)
    value = json.loads(Path(contract).read_text())
    job = os.environ.get("SLURM_JOB_ID")
    if not job or value["job_id"] != job or process_job(value["pid"]) != job:
        raise MemorySwitchError("Resident server must belong to this Slurm allocation")
    if value["base_url"] != origin:
        raise MemorySwitchError("Resident server URL differs from the frozen contract")
    own = session is None
    session = session or requests.Session()
    session.trust_env = False
    try:
        response = session.get(origin + "/health", timeout=(5, 30), allow_redirects=False)
        if response.status_code != 200:
            raise MemorySwitchError("Resident server is not healthy")
        response = session.get(origin + "/v1/models", timeout=(5, 30), allow_redirects=False)
        if response.status_code != 200:
            raise MemorySwitchError("Resident model listing failed")
        names = {row["id"] for row in response.json()["data"]}
        if not set(value["models"]) <= names:
            raise MemorySwitchError("Resident server is missing a required role")
    finally:
        if own:
            session.close()
    return value


class ServerLease:
    """Context of one worker call: the contract is checked on entry and on exit; no GPU ownership is transferred."""

    def __init__(self, base_url, *, cleanup=None):
        self.base_url = executor_url(base_url)
        self.contract = os.environ["RESIDENT_SERVER_CONTRACT"]
        self.cleanup = cleanup
        self.events = []

    def __enter__(self):
        value = check_contract(self.base_url, self.contract)
        self.events.append({"phase": "enter", "server_pid": value["pid"], "time": time.time()})
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is not None and self.cleanup is not None:
            self.cleanup()
        value = check_contract(self.base_url, self.contract)
        self.events.append({"phase": "exit", "server_pid": value["pid"], "time": time.time()})
        return False

    def snapshot(self):
        return {"mode": "resident", "owns_sleep": False, "offload_performed": False,
                "executor_base_url": self.base_url, "events": list(self.events)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--extra-model", action="append", default=[])
    args = parser.parse_args()
    job = os.environ.get("SLURM_JOB_ID")
    if not job or process_job(args.pid) != job:
        raise RuntimeError("Cannot adopt another allocation's server")
    command = Path(f"/proc/{args.pid}/cmdline").read_bytes().split(b"\0")
    if b"--enable-sleep-mode" in command or b"--language-model-only" in command:
        raise RuntimeError("Resident server must be multimodal and must not enable sleep mode")
    if b"vllm" not in b" ".join(command) or args.base_model.encode() not in command:
        raise RuntimeError("Unexpected resident server command")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise RuntimeError("Refusing to overwrite a server ownership contract")
    value = {"pid": args.pid, "job_id": job, "base_url": executor_url(args.base_url),
             "models": [args.base_model, *AGENT_MODELS, *args.extra_model],
             "sleep_enabled": False, "cpu_offload_gb": 0}
    args.output.write_text(json.dumps(value, indent=2) + "\n")
    check_contract(args.base_url, args.output)
    print("Resident server ownership and model roles verified; no sleep/wake requests.", flush=True)


if __name__ == "__main__":
    main()
