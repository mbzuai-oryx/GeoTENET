"""One isolated HunyuanOCR inference; process exit releases its CUDA context."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    sys.path.insert(0, config["source_root"])
    from geotenet.tools.ocr.backends import load_backend
    engine = load_backend("hunyuanocr_1_5", config["settings"])
    result = engine.predict(str(args.image))
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
