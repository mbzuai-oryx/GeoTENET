"""ChangeDetection worker: the resident Qwen3.8-27B base model reads the building table of the (pre, post) pair."""

import argparse
import filecmp
import json
import os
from pathlib import Path
import time
import traceback
import uuid

import requests

from geotenet.tools.online_workers.base_tool_worker import BaseToolWorker
from geotenet.tools.online_workers import building_tables as BT
from geotenet.tools.online_workers import change_detection_table as CDT
from geotenet.tools.utils.server_utils import build_logger

worker_id = str(uuid.uuid4())[:6]
logger = build_logger(__file__, f"ChangeDetection_worker_{worker_id}.log")

# The agent sometimes calls ChangeDetection with the one image of a single-image task as both pre and post image.
SAME_IMAGE = "ChangeDetection needs two different images (pre-event and post-event); this task has one image."


class ChangeDetectionWorker(BaseToolWorker):
    def __init__(self, controller_addr, worker_addr="auto", worker_id=worker_id, no_register=False, model_name="ChangeDetection",
                 limit_model_concurrency=4, host="0.0.0.0", port=None, args=None):
        self.cfg = args
        self._model = None
        super().__init__(controller_addr, worker_addr, worker_id, no_register, None, None, model_name, False, False, "cpu",
                         limit_model_concurrency, host, port, None, wait_timeout=float(args.wait_timeout), task_timeout=float(args.request_timeout), args=args)

    # ------------------------------------------------------------------ setup
    def init_model(self):
        self.index = BT.load_index(self.cfg.tables_index)
        logger.info(f"ChangeDetection (table + Qwen): {len(self.index)} indexed tables, Qwen server {self.base_url()}")

    def base_url(self):
        """The resident server's address, from its ownership contract (scripts/start_vllm.sh)."""
        url = json.loads(Path(os.environ["RESIDENT_SERVER_CONTRACT"]).read_text())["base_url"].rstrip("/")
        return url if url.endswith("/v1") else url + "/v1"

    def model(self):
        """The base model's served name: the entry of /v1/models that is not a LoRA adapter."""
        if self._model is None:
            data = requests.get(self.base_url() + "/models", timeout=30).json()["data"]
            bases = [m["id"] for m in data if not m.get("parent")]
            if not bases:
                raise RuntimeError(f"no base model served at {self.base_url()}")
            self._model = bases[0]
            logger.info(f"Qwen base model: {self._model}")
        return self._model

    # ------------------------------------------------------------------ building table
    def table_for(self, pre, post):
        return BT.table_for(CDT.pixel_key(pre, post), self.index)

    # ------------------------------------------------------------------ request
    def generate(self, params):
        missing = [k for k in ("pre_image", "post_image", "text") if k not in params]
        if missing:
            return {"text": f"Missing required parameter(s): {', '.join(missing)}", "error_code": 2}
        pre, post, query = str(params["pre_image"]).strip(), str(params["post_image"]).strip(), str(params["text"]).strip()
        if not (os.path.exists(pre) and os.path.exists(post)):
            return {"text": "Image not found", "error_code": 3}
        if os.path.realpath(pre) == os.path.realpath(post) or filecmp.cmp(pre, post, shallow=False):
            return {"text": SAME_IMAGE, "error_code": 1}
        try:
            table = self.table_for(pre, post)
        except Exception as e:
            logger.error(f"table lookup failed: {e}")
            return {"text": f"Error in ChangeDetection: {e}", "error_code": 1}
        body = CDT.request_body(self.model(), pre, post, table, query, max_tokens=self.cfg.max_tokens, seed=self.cfg.seed)
        last = None
        for _ in range(max(1, self.cfg.retries)):
            try:
                r = requests.post(self.base_url() + "/chat/completions", json=body, timeout=self.cfg.request_timeout)
                r.raise_for_status()
                reply = r.json()["choices"][0]["message"].get("content") or ""
                answer = CDT.expand(table, reply)
                logger.info(json.dumps(dict(query=query, buildings=len(table["buildings"]), final_json=answer is not None,
                                            reply_tail=reply[-400:])))
                if answer is None:  # no final JSON line: give the agent the reply text itself
                    return {"text": reply.strip() or "Error in ChangeDetection: empty answer", "error_code": 0 if reply.strip() else 1}
                return {"text": answer, "error_code": 0}
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
                logger.error(f"Qwen request failed: {last}\n{traceback.format_exc()}")
                time.sleep(5)
        return {"text": f"Error in ChangeDetection: {last}", "error_code": 1}

    def get_tool_instruction(self):
        return {
            "type": "function",
            "function": {
                "name": "ChangeDetection",
                "description": "Detect and describe changes between two chronological satellite images.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Natural language query, e.g., 'Identify the damaged buildings.'"},
                        "pre_image": {"type": "string", "description": "Path of the pre-change image."},
                        "post_image": {"type": "string", "description": "Path of the post-change image."},
                    },
                    "required": ["text", "pre_image", "post_image"],
                },
            },
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20029)
    parser.add_argument("--worker-address", type=str, default="auto")
    parser.add_argument("--controller-address", type=str, default="http://127.0.0.1:20001")
    parser.add_argument("--limit-model-concurrency", type=int, default=4)
    parser.add_argument("--no-register", action="store_true")
    parser.add_argument("--tables-index", required=True, help="index of the prebuilt building tables; 'none': no tables")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--request-timeout", type=int, default=1800)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--wait-timeout", type=int, default=7200)
    args = parser.parse_args()
    logger.info(f"args: {args}")
    ChangeDetectionWorker(controller_addr=args.controller_address, worker_addr=args.worker_address, worker_id=worker_id,
                          no_register=args.no_register, limit_model_concurrency=args.limit_model_concurrency,
                          host=args.host, port=args.port, args=args).run()
