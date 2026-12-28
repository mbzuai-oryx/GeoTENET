"""Grounding DINO Swin-T, LAE-DINO and Rex-Omni as TextToBbox candidates of the detector router."""

from contextlib import contextmanager, ExitStack
import copy
import hashlib
import importlib
import importlib.util
import json
import math
import logging
import os
from pathlib import Path
import re
import sys
import threading
from unittest.mock import patch


_RUNTIME_LOCK = threading.RLock()
VARIANTS = ("swint", "lae", "rexomni", "sam3_mask_boxes")
NATIVE_WORKERS = ("swint", "lae")   # served by the production TextToBbox / ObjectDetection workers
_LINE = re.compile(
    r"\s*\((-?\d+),\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\),\s*"
    r"(?:(.*?),\s*score\s+)?([\d.]+)\s*"
)


def variant(config):
    return str(config.get("variant", "")).lower().replace("-", "_")


def settings(config):
    value = config.get("settings", {})
    if not isinstance(value, dict):
        raise ValueError("config.settings must be an object")
    return value


def asset(value, name, directory=False):
    if not value:
        raise ValueError(f"Missing {name}; supply a local path (no automatic downloads)")
    path = Path(value).expanduser().resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise FileNotFoundError(f"Missing local {name}: {path}")
    if not directory and path.stat().st_size == 0:
        raise ValueError(f"Empty {name}: {path}")
    return str(path)


def hf_weights(path):
    """Check complete local shards without loading tensors or fetching anything."""
    root = Path(path)
    asset(root / "config.json", "HF config.json")
    for filename in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = root / filename
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("Missing/empty HF weight_map")
            for shard in set(weight_map.values()):
                if not isinstance(shard, str) or Path(shard).name != shard:
                    raise ValueError("HF shard names must be local basenames")
                asset(root / shard, "HF checkpoint shard")
            return
    for filename in ("model.safetensors", "pytorch_model.bin"):
        if (root / filename).is_file():
            asset(root / filename, "HF checkpoint")
            return
    raise FileNotFoundError(f"No complete HF checkpoint weights under {root}")


def require_modules(*names):
    missing = [name for name in names if importlib.util.find_spec(name) is None]
    if missing:
        raise ImportError("Missing dependencies in this interpreter: " + ", ".join(missing))


def worker_module(name):
    # Production logger setup redirects stdout and creates log files at import.
    utils = importlib.import_module("geotenet.tools.utils.server_utils")
    with _RUNTIME_LOCK, patch.object(utils, "build_logger", lambda name, *a, **kw: logging.getLogger(name)):
        return importlib.import_module(f"geotenet.tools.online_workers.{name}_worker")


@contextmanager
def offline():
    # Restore the caller's environment afterwards.
    with _RUNTIME_LOCK, patch.dict(os.environ, {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
    }):
        yield


def preflight_result(config, error=None, **details):
    return dict(ready=error is None, reason=str(error) if error else
                "Local assets and CPU imports checked; model load/inference not tested",
                id=config.get("id"), variant=config.get("variant"),
                python=sys.executable, stage="assets_and_imports", **details)


def _native_paths(config):
    return (asset(config.get("model_path"), "model_path"),
            asset(settings(config).get("model_config"), "model_config"))


def preflight(config):
    if variant(config) == "sam3_mask_boxes":
        from .sam3_detection import preflight as check_sam3
        return check_sam3(config)
    details = {}
    try:
        name = variant(config)
        if name not in VARIANTS:
            raise ValueError(f"Unsupported detection variant: {name}; no implemented native adapter")
        require_modules("PIL", "numpy", "torch")
        if name in NATIVE_WORKERS:
            weights, cfg_path = _native_paths(config)
            details.update(model_path=weights, model_config=cfg_path)
            with offline():
                if name == "lae":
                    require_modules("mmdet", "mmengine", "mmcv")
                    from mmengine.config import Config
                    from mmdet.apis import DetInferencer  # noqa: F401
                    cfg = Config.fromfile(cfg_path)
                    if cfg.model.type != "LAEDINO":
                        raise ValueError("LAE requires the LAEDINO model class/config")
                    encoder = cfg.lang_model_name
                else:
                    require_modules("groundingdino", "transformers")
                    from groundingdino.util.slconfig import SLConfig
                    from groundingdino.util.inference import load_model  # noqa: F401
                    cfg = SLConfig.fromfile(cfg_path)
                    expected = "swin_T_224_1k"
                    if cfg.backbone != expected:
                        raise ValueError(f"Config backbone {cfg.backbone!r} != {expected!r}")
                    encoder = cfg.text_encoder_type
                from transformers import AutoConfig, AutoTokenizer
                AutoConfig.from_pretrained(encoder, local_files_only=True)
                AutoTokenizer.from_pretrained(encoder, local_files_only=True)
                if Path(encoder).is_dir():
                    encoder_path = encoder
                else:
                    from huggingface_hub import snapshot_download
                    encoder_path = snapshot_download(encoder, local_files_only=True)
                hf_weights(encoder_path)
                details["text_encoder"] = encoder
                details["text_encoder_path"] = str(Path(encoder_path).resolve())
                worker_module("ObjectDetection" if name == "lae" else "TextToBbox")
        else:
            details["model_path"] = asset(config.get("model_path"), "model_path", directory=True)
            hf_weights(details["model_path"])
            require_modules("rex_omni", "transformers", "qwen_vl_utils")
            with offline():
                from rex_omni import RexOmniWrapper  # noqa: F401
                from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration  # noqa: F401
                AutoProcessor.from_pretrained(details["model_path"], local_files_only=True, use_fast=False)
            details["confidence"] = "not supplied by the official API; top1 is unsupported"
        return preflight_result(config, **details)
    except Exception as exc:
        return preflight_result(config, exc, **details)


def checked_image(case):
    from PIL import Image
    images = case.get("images", [])
    if len(images) != 1:
        raise ValueError("This backend requires exactly one image")
    record = images[0]
    path = Path(record["path"])
    if not path.is_absolute():
        raise ValueError("Case image paths must be absolute")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != record.get("sha256"):
        raise ValueError("Image sha256 differs from the frozen case")
    with Image.open(path) as source:
        if source.size != (record["width"], record["height"]):
            raise ValueError("Image dimensions differ from the frozen case")
        image = source.convert("RGB")
    args = case.get("arguments", {})
    if not isinstance(args, dict):
        raise ValueError("case.arguments must be an object")
    if "image" in args and Path(args["image"]).resolve() != path.resolve():
        raise ValueError("arguments.image differs from the frozen case image")
    return path, image


def valid_box(box, size):
    x1, y1, x2, y2 = box
    return 0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]


def checked_boxes(boxes, size):
    if not isinstance(boxes, list):
        raise ValueError("Detector boxes must be a list")
    invalid = []
    for index, box in enumerate(boxes):
        coords = box.get("bbox")
        if not isinstance(coords, (list, tuple)) or len(coords) != 4:
            raise ValueError("Expected four XYXY coordinates")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in coords):
            raise ValueError("Nonfinite/nonnumeric box coordinate")
        score = box.get("score")
        if score is not None and (not isinstance(score, (float, int)) or isinstance(score, bool)
                                  or not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError("Invalid detection confidence")
        if not valid_box(coords, size):
            invalid.append(index)
    return invalid


def parse_native(response, size):
    if (not isinstance(response, dict) or type(response.get("error_code")) is not int
            or not isinstance(response.get("text"), str)):
        raise ValueError("Malformed native detector response")
    result = copy.deepcopy(response)
    if response["error_code"] != 0:
        if response["error_code"] == 4:
            result.update(boxes=[], status="empty", valid_empty=True)
        else:
            result["status"] = "error"
        return result
    boxes = []
    for line in response["text"].splitlines():
        match = _LINE.fullmatch(line)
        if not match:
            raise ValueError(f"Unparseable native detector line: {line!r}")
        boxes.append(dict(bbox=[int(match[i]) for i in range(1, 5)],
                          score=float(match[6]), label=match[5]))
    if not boxes:
        raise ValueError("Native success response has no detections")
    result.update(boxes=boxes, invalid_boxes=checked_boxes(boxes, size), status="ok",
                  coordinate_policy="native integer XYXY, unchanged", score_source="native worker output")
    return result


def format_boxes(boxes):
    lines = []
    for box in boxes:
        coords = ", ".join(str(v) for v in box["bbox"])
        label = box.get("label")
        score = box.get("score")
        # A missing confidence remains null, never a made-up 1.0.
        suffix = "null" if score is None else str(score)
        lines.append(f"({coords}), {label}, score {suffix}" if label else f"({coords}), {suffix}")
    return "\n".join(lines)


def detection_result(boxes, size, **extra):
    invalid = checked_boxes(boxes, size)
    return dict(text=format_boxes(boxes) if boxes else "no detections found",
                error_code=0 if boxes else 4, status="ok" if boxes else "empty",
                boxes=boxes, invalid_boxes=invalid, valid_empty=not boxes, **extra)


def failure(exc, code=1, **extra):
    return dict(text=str(exc), error_code=code, status="error", **extra)


class DetectionBackend:
    def __init__(self, config, engine):
        self.config = copy.deepcopy(config)
        self.engine = engine
        self.name = variant(config)
        self.options = settings(config)

    def _arguments(self, case):
        # Only inference arguments cross the model boundary, never labels or split metadata.
        args = copy.deepcopy(case.get("arguments", {}))
        allowed = {"image", "text", "top1", "box_threshold", "text_threshold"}
        unknown = set(args) - allowed
        if unknown:
            raise ValueError(f"Unsupported detection arguments: {sorted(unknown)}")
        for key in ("box_threshold", "text_threshold"):
            if key not in args and key in self.options:
                args[key] = self.options[key]
            if key in args and (isinstance(args[key], bool) or not 0 <= float(args[key]) <= 1):
                raise ValueError(f"Invalid {key}")
        if type(args.get("top1", False)) is not bool:
            raise ValueError("top1 must be boolean")
        if args.get("text") is not None and not isinstance(args["text"], str):
            raise ValueError("text must be a string")
        if self.name in ("swint", "rexomni") and not (args.get("text") or "").strip():
            raise ValueError("This detector requires nonempty text")
        if self.name == "rexomni" and (args.get("top1") or "box_threshold" in args or "text_threshold" in args):
            raise ValueError("Rex-Omni does not expose confidence thresholds or confidence-ranked top1")
        return args

    def _infer(self, path, image, args):
        args = dict(args, image=str(path))
        with offline():
            if self.name in NATIVE_WORKERS:
                return parse_native(self.engine.generate(args), image.size)
            result = self.engine.inference(images=image, task="detection", categories=[args["text"]])[0]
            if not result.get("success", False):
                raise ValueError(f"Rex-Omni failed: {result.get('error', result)}")
            if (result.get("finish_reason") == "length" or
                    result.get("num_output_tokens", 0) >= int(self.options.get("max_tokens", 2048))):
                raise ValueError("Rex-Omni generation truncated at token limit")
            predictions = result.get("extracted_predictions")
            if not isinstance(predictions, dict):
                raise ValueError("Malformed Rex-Omni extracted_predictions")
            boxes = []
            for label, items in predictions.items():
                for item in items:
                    if item.get("type") != "box":
                        raise ValueError("Non-box Rex-Omni detection output")
                    boxes.append(dict(bbox=list(item["coords"]), score=None, label=label))
            return detection_result(boxes, image.size, raw_text=result.get("raw_output", ""),
                                    score_source="unavailable", coordinate_policy="official parser absolute XYXY")

    def predict(self, case, work_dir):
        try:
            path, image = checked_image(case)
            args = self._arguments(case)
            return self._infer(path, image, args)
        except Exception as exc:
            return failure(exc)


@contextmanager
def checkpoint_audit(config):
    """Record complete incompatibilities that native loaders otherwise discard."""
    import torch
    reports = []

    def record(module, incompatible, loader):
        report = dict(model_id=config.get("id"), model_class=type(module).__name__,
                      loader=loader, missing_keys=list(incompatible.missing_keys),
                      unexpected_keys=list(incompatible.unexpected_keys))
        reports.append(report)
        print("CHECKPOINT_LOAD_REPORT=" + json.dumps(report), flush=True)

    original = torch.nn.Module.load_state_dict

    def audited(module, *args, **kwargs):
        incompatible = original(module, *args, **kwargs)
        record(module, incompatible, "torch")
        return incompatible

    with _RUNTIME_LOCK, ExitStack() as stack:
        stack.enter_context(patch.object(torch.nn.Module, "load_state_dict", audited))
        if variant(config) == "lae":
            checkpoint = importlib.import_module("mmengine.runner.checkpoint")
            mm_load = checkpoint.load_state_dict

            def audited_mm(module, *args, **kwargs):
                hook = module.register_load_state_dict_post_hook(
                    lambda model, incompatible: record(model, incompatible, "mmengine"))
                try:
                    return mm_load(module, *args, **kwargs)
                finally:
                    hook.remove()

            stack.enter_context(patch.object(checkpoint, "load_state_dict", audited_mm))
        yield reports


def _load_native(config):
    name = variant(config)
    worker_name = "ObjectDetection" if name == "lae" else "TextToBbox"
    module = worker_module(worker_name)
    weights, cfg = _native_paths(config)
    with checkpoint_audit(config) as reports:
        worker = getattr(module, worker_name + "Worker")(
            controller_addr="benchmark://controller", worker_addr="benchmark://detector", no_register=True,
            port=1, device=settings(config).get("device", "cpu"), model_path=weights,
            model_config=cfg, model_name=worker_name)
    worker.checkpoint_load_reports = reports
    return worker


def _load_rex(config):
    from rex_omni import RexOmniWrapper
    opts = settings(config)
    return RexOmniWrapper(model_path=str(Path(config["model_path"]).resolve()), backend="transformers",
        device_map=opts.get("device", "cpu"), attn_implementation=opts.get("attn_implementation", "sdpa"),
        max_tokens=int(opts.get("max_tokens", 2048)), temperature=0.0, top_p=0.05, top_k=1,
        repetition_penalty=float(opts.get("repetition_penalty", 1.05)), local_files_only=True)


def load(config):
    if variant(config) == "sam3_mask_boxes":
        from .sam3_detection import load as load_sam3
        return load_sam3(config)
    report = preflight(config)
    if not report["ready"]:
        raise RuntimeError(report["reason"])
    with offline():
        name = variant(config)
        engine = _load_native(config) if name in NATIVE_WORKERS else _load_rex(config)
    return DetectionBackend(config, engine)
