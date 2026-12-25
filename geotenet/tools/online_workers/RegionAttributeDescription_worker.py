"""RegionAttributeDescription worker: the resident Qwen3.8-27B base model answers from views of the box."""

import argparse
import json
import os
from pathlib import Path
import re
import threading
import time
import traceback
import uuid

import requests

from geotenet.tools.online_workers.base_tool_worker import BaseToolWorker
from geotenet.tools.online_workers import building_tables as BT
from geotenet.tools.online_workers import region_attribute as RAF
from geotenet.tools.utils.server_utils import build_logger

worker_id = str(uuid.uuid4())[:6]
logger = build_logger(__file__, f"RegionAttributeDescription_worker_{worker_id}.log")

BBOX_RE = re.compile(r'^\(\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*\)$')


class RegionAttributeDescriptionWorker(BaseToolWorker):
    def __init__(self, controller_addr, worker_addr="auto", worker_id=worker_id, no_register=False,
                 model_name="RegionAttributeDescription", limit_model_concurrency=4, host="0.0.0.0", port=None, args=None):
        self.cfg = args
        self._model = None
        self._damage = {}
        self._lock = threading.Lock()
        super().__init__(controller_addr, worker_addr, worker_id, no_register, None, None, model_name, False, False, "cpu",
                         limit_model_concurrency, host, port, None, wait_timeout=float(args.wait_timeout),
                         task_timeout=float(args.request_timeout), args=args)

    def init_model(self):
        self.index = BT.load_index(self.cfg.tables_index)
        logger.info(f"RegionAttributeDescription: {len(self.index)} indexed building tables, Qwen server {self.base_url()}")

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

    def chat(self, body):
        last = None
        for _ in range(max(1, self.cfg.retries)):
            try:
                r = requests.post(self.base_url() + "/chat/completions", json=body, timeout=self.cfg.request_timeout)
                r.raise_for_status()
                return r.json()["choices"][0]["message"].get("content") or ""
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
                logger.error(f"Qwen request failed: {last}\n{traceback.format_exc()}")
                time.sleep(5)
        raise RuntimeError(last)

    def is_damage(self, attribute):
        with self._lock:
            if attribute in self._damage:
                return self._damage[attribute]
        answer = self.chat(RAF.damage_check_body(self.model(), attribute)).strip().lower().startswith("yes")
        with self._lock:
            self._damage[attribute] = answer
        return answer

    def table_hits(self, pre, post, box):
        """The buildings under the box; None when the pair has no table."""
        try:
            table = BT.table_for(RAF.pair_key(pre, post), self.index)
        except Exception as e:
            logger.error(f"no building table for {pre} + {post}: {e}")
            return None
        return RAF.buildings_under(table, box)

    def generate(self, params):
        missing = [k for k in ("image", "attribute") if k not in params]
        if missing:
            txt_e = f"Missing required parameter(s): {', '.join(missing)}"
            logger.error(txt_e)
            return {"text": txt_e, "error_code": 2}
        image, attribute, bbox = params.get("image"), params.get("attribute"), params.get("bbox")
        if not os.path.exists(image):
            logger.error("Image not found")
            return {"text": "Image not found", "error_code": 3}
        if bbox is not None:
            if not isinstance(bbox, str) or not BBOX_RE.match(bbox):
                txt_e = f"Invalid bbox format: {bbox}. Expected format '(x1,y1,x2,y2)'."
                logger.error(txt_e)
                return {"text": txt_e, "error_code": 4}
        try:
            W, H = RAF.load(image).size
            if bbox:
                x1, y1, x2, y2 = [int(float(c)) for c in bbox.strip("()").split(",")]
                if not (0 <= x1 < W and 0 <= x2 <= W and 0 <= y1 < H and 0 <= y2 <= H):
                    txt_e = f"Invalid bbox coordinates: {(x1,y1,x2,y2)} outside image size {(W,H)}"
                    logger.error(txt_e)
                    return {"text": txt_e, "error_code": 4}
                if not (x2 > x1 and y2 > y1):
                    txt_e = f"Invalid bbox region: {(x1,y1,x2,y2)} must satisfy x2>x1 and y2>y1"
                    logger.error(txt_e)
                    return {"text": txt_e, "error_code": 4}
                box = [x1, y1, x2, y2]
            else:
                box = [0, 0, W, H]  # no box: the whole image is the target
            damage = self.is_damage(str(attribute))
            other = RAF.aligned_other(image, params.get("task_images") or []) if damage else None
            branch = "FT" if not damage else ("FTTAB" if other else "FTD1")
            hits = self.table_hits(other, image, box) if other else None
            images, text = RAF.build(branch, image, box, str(attribute), other=other, hits=hits)
            answer = self.chat(RAF.answer_body(self.model(), images, text, max_tokens=self.cfg.max_tokens))
            if branch == "FTTAB" and hits and RAF.DECLINED.search(answer):
                answer = f"Answer: {hits[0]['damage']} (from the damage model)\n" + answer
            logger.info(json.dumps(dict(attribute=attribute, branch=branch, other=other, table_hits=len(hits or []),
                                        answer=answer[-300:])))
            if not answer.strip():
                return {"text": "Error in RegionAttributeDescription: empty answer", "error_code": 1}
            return {"text": answer.strip(), "error_code": 0}
        except Exception as e:
            txt_e = f"Error in RegionAttributeDescription: {e}"
            logger.error(txt_e + "\n" + traceback.format_exc())
            return {"text": txt_e, "error_code": 1}

    def get_tool_instruction(self):
        return {
            "type": "function",
            "function": {
                "name": "RegionAttributeDescription",
                "description": "Describe a specific attribute of an object in a region of the image using BaseModel.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "image": {"type": "string", "description": "Image path or base64 string"},
                        "bbox": {"type": "string", "description": "Bounding box in format (x1,y1,x2,y2)"},
                        "attribute": {"type": "string", "description": "Attribute to describe, e.g. 'color of the car'"},
                    },
                    "required": ["image", "bbox", "attribute"],
                },
            },
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20005)
    parser.add_argument("--worker-address", type=str, default="auto")
    parser.add_argument("--controller-address", type=str, default="http://127.0.0.1:20001")
    parser.add_argument("--limit-model-concurrency", type=int, default=4)
    parser.add_argument("--no-register", action="store_true")
    parser.add_argument("--tables-index", required=True, help="index of the prebuilt building tables; 'none': no tables")
    parser.add_argument("--max-tokens", type=int, default=RAF.MAX_TOKENS)
    parser.add_argument("--request-timeout", type=int, default=1200)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--wait-timeout", type=int, default=7200)
    args = parser.parse_args()
    logger.info(f"args: {args}")
    RegionAttributeDescriptionWorker(controller_addr=args.controller_address, worker_addr=args.worker_address,
                                     worker_id=worker_id, no_register=args.no_register,
                                     limit_model_concurrency=args.limit_model_concurrency,
                                     host=args.host, port=args.port, args=args).run()
