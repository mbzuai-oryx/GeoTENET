"""Run GeoTENET on the records of one shard; finished records go to the checkpoint, so a stopped run resumes."""
import argparse
import json
import os

from .models.planner_executor import PlannerExecutor
from .tasks.rsagent.task import load_records
from .tool_inferencer.base_inferencer import BaseToolInferencer
from .utils.log_utils import get_logger

logger = get_logger(__name__)
MAX_ROUNDS = 50          # executor rounds per record


def finished_ids(checkpoint):
    done = set()
    if os.path.exists(checkpoint):
        with open(checkpoint, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    done.add(json.loads(line)["results"]["idx"])
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", required=True, help="records of this shard (JSON list)")
    parser.add_argument("--checkpoint", required=True, help="JSONL file of finished records (appended)")
    parser.add_argument("--controller", required=True, help="tool-server controller URL")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible URL of the vLLM server")
    parser.add_argument("--cache-dir", required=True, help="map-tool cache (per-record .gpkg files)")
    parser.add_argument("--save-dir", required=True, help="folder for the files the tools write")
    parser.add_argument("--image-dir", help="folder of the records' images (relative image names)")
    parser.add_argument("--reviewer-log", default="reviewer.jsonl")
    parser.add_argument("--request-log", help="JSONL log of every planner / executor request's settings")
    args = parser.parse_args()

    records = load_records(args.records, args.image_dir)
    done = finished_ids(args.checkpoint)
    pending = [record for record in records if record["idx"] not in done]
    logger.info(f"{len(records)} records, {len(records) - len(pending)} already finished, {len(pending)} to run")
    model = PlannerExecutor(args.base_url, args.request_log)
    inferencer = BaseToolInferencer(model, MAX_ROUNDS, args.controller, args.cache_dir, args.save_dir,
                                    args.reviewer_log)

    def store(result):
        line = dict(task_name="rsagent", model_name="geotenet", results=dict(idx=result["meta_data"]["idx"],
                                                                             results=result))
        os.makedirs(os.path.dirname(os.path.abspath(args.checkpoint)), exist_ok=True)
        with open(args.checkpoint, "a", encoding="utf-8") as handle:
            json.dump(line, handle)
            handle.write("\n")

    inferencer.batch_inference(pending, store)
    logger.info("all records finished")


if __name__ == "__main__":
    main()
