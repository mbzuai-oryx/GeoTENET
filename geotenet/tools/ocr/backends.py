"""HunyuanOCR-1.5 for the OCR tool, local only; importing this module needs only the standard library."""

from __future__ import annotations

from collections.abc import Mapping
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re


HUNYUAN_REPO = "tencent/HunyuanOCR"
HUNYUAN_REVISION = "47644ecc4fc854efa4f505155158831f36773ee4"
HUNYUAN_SOURCE_REVISION = "f2d2ec989c3b96dcc46a1f434e1032fd12c459d8"
# Exact official spotting_json instruction, escaped to keep source ASCII.
HUNYUAN_SPOTTING_PROMPT = (
    "\u68c0\u6d4b\u5e76\u8bc6\u522b\u56fe\u4e2d\u6240\u6709\u7684\u6587\u5b57\u884c\uff0c"
    "\u8bf7\u6309\u4ece\u4e0a\u5230\u4e0b\u3001\u4ece\u5de6\u5230\u53f3\u7684\u9605\u8bfb\u987a\u5e8f"
    "\u8fdb\u884c\u8bc6\u522b\u3002 "
    "\u8f93\u51fa\u683c\u5f0f\u4e3a JSON \u6570\u7ec4\uff0c\u6bcf\u4e2a\u5143\u7d20\u5fc5\u987b\u5305\u542b\uff1a"
    '"box": [xmin, ymin, xmax, ymax]\uff08\u5750\u6807\u9700\u5f52\u4e00\u5316\u5230 [0, 1000] \u8303\u56f4\u5185\uff09\uff1b'
    '"text": "\u8bc6\u522b\u51fa\u7684\u6587\u5b57\u5185\u5bb9"\u3002 '
    "\u6ce8\u610f\uff1a\u8bf7\u76f4\u63a5\u8f93\u51fa JSON \u6570\u7ec4\uff0c"
    "\u4e0d\u8981\u5305\u542b\u4efb\u4f55\u591a\u4f59\u7684\u63cf\u8ff0\u6027\u6587\u5b57\u3002"
)


def _plain(value):
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _record(text, polygon, confidence):
    text, polygon, confidence = _plain(text), _plain(polygon), _plain(confidence)
    if not isinstance(text, str):
        raise ValueError("OCR text must be a string")
    if not isinstance(polygon, list) or len(polygon) < 3:
        raise ValueError("OCR polygon requires at least three points")
    points = []
    for point in polygon:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError("OCR polygon points must be [x,y]")
        points.append([_number(v, "coordinate") for v in point])
    area2 = sum(a[0] * b[1] - b[0] * a[1]
                for a, b in zip(points, points[1:] + points[:1]))
    if not math.isfinite(area2) or area2 == 0:
        raise ValueError("degenerate OCR polygon")
    if confidence is not None:
        confidence = _number(confidence, "confidence")
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be in [0,1]")
    return {"text": text, "polygon": points, "confidence": confidence}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_json_constant(value):
    raise ValueError(f"non-standard JSON number: {value}")


def _hunyuan_json_payload(output):
    if not isinstance(output, str):
        raise ValueError("Hunyuan output must be a JSON string")
    match = re.fullmatch(r"```json[ \t]*\r?\n(.*?)\r?\n```", output.strip(), re.DOTALL)
    return (match.group(1), "markdown_json_fence") if match else (output, "none")


def parse_hunyuan_spotting(output, width, height):
    """Strict official spotting_json: normalized xyxy -> original-pixel quad.

    Only [] means empty. A complete outer ```json fence is presentation only.
    No prose, coordinate guessing, clamping, sorting, partial-row recovery, or
    silent dropping of invalid rows is allowed.
    """
    width, height = _number(width, "width"), _number(height, "height")
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    payload, _ = _hunyuan_json_payload(output)
    rows = json.loads(payload, object_pairs_hook=_unique_object,
                      parse_constant=_invalid_json_constant)
    if not isinstance(rows, list):
        raise ValueError("Hunyuan spotting output must be a JSON array")
    records = []
    for row in rows:
        if not isinstance(row, dict) or "text" not in row:
            raise ValueError("Hunyuan rows require text and box")
        if "box" in row and "bbox" in row:
            raise ValueError("ambiguous box and bbox in Hunyuan row")
        box = row.get("box", row.get("bbox"))
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("Hunyuan box must be [xmin,ymin,xmax,ymax]")
        x0, y0, x1, y1 = [_number(v, "normalized coordinate") for v in box]
        if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
            raise ValueError("Hunyuan box must be ordered and within [0,1000]")
        x0, x1 = x0 * width / 1000, x1 * width / 1000
        y0, y1 = y0 * height / 1000, y1 * height / 1000
        records.append(_record(row["text"], [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], None))
    return records


def _guard_device(device):
    if device != "cpu" and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("CUDA OCR must run inside an sbatch Slurm allocation")


def _versions(names):
    result = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "unavailable"
    return result


def _path(value, label):
    if not isinstance(value, (str, os.PathLike)) or not str(value):
        raise ValueError(f"{label} requires an explicit local path")
    return str(Path(value).expanduser().resolve())


def _asset_identity(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": digest.hexdigest()}


class OCRBackend:
    """One HunyuanOCR engine per process. No workers, files, labels or scoring."""

    def __init__(self, name, config):
        self.name, self.config = name, copy.deepcopy(config)
        self.engine = self.processor = None
        self.load_error = None
        self.metadata = {"backend": name, "device": config["device"],
                         "model_path": config.get("model_path"),
                         "coordinates": "original_pixels", "exif_transposed": False}

    def predict(self, image_path):
        result = {"status": "error", "ocr": [], "raw": None,
                  "metadata": copy.deepcopy(self.metadata)}
        if self.load_error is not None:
            result.update(error=copy.deepcopy(self.load_error), reason=self.load_error["message"])
            return result
        try:
            _guard_device(self.config["device"])
            from PIL import Image

            with Image.open(image_path) as source:
                # Multi-frame images are read from their first frame.
                result["metadata"]["input_frame"] = 0
                result["metadata"]["source_frames"] = getattr(source, "n_frames", 1)
                source.seek(0)
                image = source.convert("RGB")
                result["metadata"].update(image_size=list(image.size),
                                          exif_orientation=source.getexif().get(274, 1))
            self._generate_hunyuan(image, str(image_path), result)
            result["metadata"]["output_wrapper"] = _hunyuan_json_payload(result["raw"])[1]
            if result["metadata"]["finish_reason"] != "eos":
                raise ValueError("Hunyuan generation truncated or stopped without EOS")
            records = parse_hunyuan_spotting(result["raw"], image.width, image.height)
            result.update(status="ok", ocr=records)
        except Exception as exc:
            result.update(error={"stage": "predict", "type": type(exc).__name__, "message": str(exc)},
                          reason=f"{type(exc).__name__}: {exc}")
        return result

    def _generate_hunyuan(self, image, image_path, result):
        import torch

        messages = [{"role": "system", "content": ""}, {"role": "user", "content": [
            {"type": "image", "image": image_path},
            {"type": "text", "text": HUNYUAN_SPOTTING_PROMPT}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=image, padding=True, return_tensors="pt")
        inputs = inputs.to(self.config["device"])
        input_ids = inputs["input_ids"] if "input_ids" in inputs else inputs["inputs"]
        with torch.inference_mode():
            outputs = self.engine.generate(**inputs, **self.metadata["generation"])
        tokens = outputs[0, input_ids.shape[1]:]
        result["raw"] = self.processor.batch_decode(
            [tokens], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        ids = tokens.tolist()
        eos = self.engine.generation_config.eos_token_id
        eos = eos if isinstance(eos, (list, tuple)) else [eos]
        result["metadata"].update(generated_tokens=len(ids),
            finish_reason="eos" if ids and ids[-1] in eos else "length_or_missing_eos")


def load_backend(name, config):
    """Load the offline HunyuanOCR engine. Load failures remain inspectable via predict.

    A successful load does not imply a successful GPU smoke test. This function
    intentionally never guesses a model cache or falls back to another device.
    """
    if name != "hunyuanocr_1_5":
        raise ValueError(f"unknown OCR backend: {name}")
    if not isinstance(config, Mapping):
        raise ValueError("config must be an object")
    config = copy.deepcopy(dict(config))
    allowed = {"model_path", "device", "max_new_tokens", "dtype", "attn_implementation"}
    if set(config) != allowed:
        raise ValueError(f"OCR config keys must be {sorted(allowed)}")
    device = config["device"]
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(?::\d+)?", device):
        raise ValueError("device must be cpu, cuda, or cuda:N")
    config["model_path"] = _path(config["model_path"], "model_path")
    cap = config["max_new_tokens"]
    if type(cap) is not int or not 1 <= cap <= 131072:
        raise ValueError("max_new_tokens must be an integer in [1,131072]")
    if config["dtype"] not in {"float32", "float16", "bfloat16"}:
        raise ValueError("unsupported dtype")
    if config["attn_implementation"] not in {"eager", "sdpa", "flash_attention_2"}:
        raise ValueError("unsupported attn_implementation")
    backend = OCRBackend(name, config)
    try:
        _guard_device(device)
        _load_hunyuan(backend)
    except Exception as exc:
        backend.load_error = {"stage": "load", "type": type(exc).__name__, "message": str(exc)}
    return backend


def _load_hunyuan(backend):
    config = backend.config
    root = Path(config["model_path"])
    model_config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if (model_config.get("model_type") != "hunyuan_vl" or
            model_config.get("text_config", {}).get("max_position_embeddings") != 131072):
        raise ValueError("model_path must contain the released HunyuanOCR-1.5 root checkpoint")
    if not (root / "model.safetensors").is_file():
        raise FileNotFoundError(f"missing HunyuanOCR-1.5 base weights: {root / 'model.safetensors'}")
    import torch
    from transformers import AutoProcessor, HunYuanVLForConditionalGeneration

    if config["device"] != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA is unavailable; CPU fallback is disabled")
    backend.metadata.update(model_repo=HUNYUAN_REPO, prepared_revision=HUNYUAN_REVISION,
        source_revision=HUNYUAN_SOURCE_REVISION, task="spotting_json", prompt=HUNYUAN_SPOTTING_PROMPT,
        dtype=config["dtype"], attn_implementation=config["attn_implementation"],
        generation={"max_new_tokens": config["max_new_tokens"], "do_sample": False,
                    "num_beams": 1, "repetition_penalty": 1.08, "use_cache": True},
        output_cleanup=False, tail_repetition_early_stop=False,
        native_coordinate_system="xyxy normalized to [0,1000]",
        preprocessing="PIL RGB; released processor defaults; no EXIF transpose",
        dependencies=_versions(["torch", "torchvision", "transformers", "accelerate", "Pillow"]))
    backend.metadata["assets"] = [_asset_identity(root / filename) for filename in (
        "config.json", "model.safetensors", "preprocessor_config.json", "generation_config.json",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
        "video_preprocessor_config.json") if (root / filename).is_file()]
    backend.processor = AutoProcessor.from_pretrained(
        str(root), use_fast=False, local_files_only=True, trust_remote_code=False)
    backend.engine = HunYuanVLForConditionalGeneration.from_pretrained(
        str(root), dtype=getattr(torch, config["dtype"]),
        attn_implementation=config["attn_implementation"],
        local_files_only=True, trust_remote_code=False, use_safetensors=True)
    backend.engine = backend.engine.to(config["device"]).eval()
    backend.metadata["eos_token_id"] = backend.engine.generation_config.eos_token_id
