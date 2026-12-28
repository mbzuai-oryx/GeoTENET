"""BaseModel worker without weights: forwards each request to the TextToBbox worker."""

import argparse
import requests

from geotenet.tools.online_workers.base_tool_worker import BaseToolWorker


class BaseProxy(BaseToolWorker):
    def init_model(self):
        self.session = requests.Session()
        self.session.trust_env = False

    def generate(self, params):
        response = self.session.post(self.controller_addr + "/get_worker_address",
                                     json={"model": "TextToBbox"}, timeout=10)
        response.raise_for_status()
        address = response.json().get("address")
        if not address:
            return {"text": "Shared BaseModel worker is unavailable", "error_code": 1}
        response = self.session.post(address + "/worker_generate",
                                     json={"_base_model_request": params}, timeout=(5, 1200))
        response.raise_for_status()
        return response.json()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--controller-address", required=True)
    parser.add_argument("--worker-address", default="auto")
    parser.add_argument("--no-register", action="store_true")
    args = parser.parse_args()
    BaseProxy(controller_addr=args.controller_address, worker_addr=args.worker_address,
              host=args.host, port=args.port, no_register=args.no_register, model_name="BaseModel",
              model_path="shared-qwen27b-no-local-weights", device="cpu", limit_model_concurrency=1,
              task_timeout=1230).run()
