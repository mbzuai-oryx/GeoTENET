"""ITC-OVAD (LAE-1M checkpoint) with its official native inference, as a TextToBbox candidate of the detector router."""

import math
from pathlib import Path
import sys
from unittest.mock import patch

from ..common import validate_prediction

MODEL_ID = "itc_ovad_lae1m"
DEFAULTS = dict(resolution=800, box_threshold=0.4, max_detections=500,
                batch_size=1, precision="float32", device="cuda")


def options(config):
    result = dict(DEFAULTS, **config.get("settings", {}))
    if config.get("id") != MODEL_ID:
        raise ValueError("Expected the ITC-OVAD LAE-1M configuration")
    for key in ("resolution", "max_detections", "batch_size", "precision"):
        if result[key] != DEFAULTS[key]:
            raise ValueError(f"Unsupported override: {key}")
    threshold = result["box_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("Invalid box_threshold")
    return result


def native_config(config):
    opts = options(config)
    root = Path(opts["code_path"]).resolve()
    existing = sys.modules.get("src")
    if existing and not Path(existing.__file__).resolve().is_relative_to(root):
        raise RuntimeError("ITC-OVAD requires an isolated process: conflicting src package")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.core import YAMLConfig
    cfg = YAMLConfig(str(root / "configs/itc-ovad/eval_lae1m.yml"))
    if cfg.yaml_cfg["ITCOVADTransformer"].get("LAE_1M_Flag") is not True:
        raise ValueError("Wrong native configuration: LAE-1M text path must be enabled")
    return cfg


def request(case):
    args = case["arguments"]
    if (case["tool"] != "TextToBbox" or set(args) != {"image", "text", "top1"}
            or args["top1"] is not False or not isinstance(args["text"], str)
            or not args["text"].strip()):
        raise ValueError("Expected TextToBbox(image, verbatim query, top1=false)")
    if len(case["images"]) != 1 or args["image"] != case["images"][0]["path"]:
        raise ValueError("Request image does not match the frozen input")
    # One string is one query, even when a referring expression contains commas.
    return args["image"], [[args["text"]]]


def normalize_outputs(labels, boxes, scores, query, width, height, threshold=0.4):
    if not (len(labels) == len(boxes) == len(scores)):
        raise ValueError("Native output lengths differ")
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions")
    selected, background, outside = [], 0, 0
    for label, box, score in zip(labels, boxes, scores):
        if isinstance(label, bool) or label not in (0, 1):
            raise ValueError("Unexpected class index for a single-query vocabulary")
        if (len(box) != 4 or any(not math.isfinite(float(v)) for v in box)
                or not math.isfinite(float(score)) or not 0 <= score <= 1):
            raise ValueError("Invalid native box or score")
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("Invalid native box geometry")
        # The text encoder appends an empty/background class. It is not the query.
        if label == 1:
            background += 1
            continue
        if score <= threshold:
            continue
        clipped = [max(0., min(float(v), float(size)))
                   for v, size in zip(box, (width, height, width, height))]
        if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
            outside += 1
            continue
        selected.append(dict(bbox=clipped, score=float(score), label=query))
    selected.sort(key=lambda row: -row["score"])
    count = len(selected)
    result = dict(boxes=selected, valid_empty=count == 0, error_code=0,
                  output_cap=dict(limit=500, count=count, saturated=count >= 500),
                  external_inference=dict(native_predictions=len(scores),
                      background_predictions_discarded=background,
                      wholly_outside_predictions_discarded=outside,
                      confidence_threshold=threshold, threshold_operator=">",
                      nms=None, original_size_wh=[width, height],
                      input_size_hw=[800, 800], precision="float32"))
    return validate_prediction(result)


class Adapter:
    def __init__(self, config):
        import torch
        from torchvision import transforms
        self.config, self.opts = config, options(config)
        cfg = native_config(config)
        from src.nn.backbone.CLIP_encoder.ClipImageBackbone import CLIPModifiedResNet
        from src.nn.backbone.CLIP_encoder.ClipTextBackbone import TextTransformer
        weights = torch.load(config["model_path"], map_location="cpu", weights_only=True)
        weights = weights.get("model", weights)
        if not all(any(k.startswith(prefix) for k in weights) for prefix in (
                "backbone.image_model.", "backbone.text_model.")):
            raise ValueError("Full checkpoint must contain both visual and text backbones")
        # All parameters/buffers come from the full checkpoint below. Skip only
        # redundant CLIP downloads during construction, never any forward logic.
        with patch.object(CLIPModifiedResNet, "init_parameters", lambda self: None), \
                patch.object(TextTransformer, "init_parameters", lambda self: None):
            model = cfg.model
        model.load_state_dict(weights, strict=True)
        del weights
        self.model = model.deploy().to(self.opts["device"]).eval()
        self.postprocessor = cfg.postprocessor.deploy().to(self.opts["device"]).eval()
        if self.postprocessor.num_top_queries != self.opts["max_detections"]:
            raise ValueError("Native output cap mismatch")
        self.transform = transforms.Compose([transforms.Resize((800, 800)), transforms.ToTensor()])

    def predict(self, case, work_dir):
        import torch
        from PIL import Image
        image_path, vocabulary = request(case)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        width, height = image.size
        expected = case["images"][0]
        if (width, height) != (expected["width"], expected["height"]):
            raise ValueError("Decoded dimensions differ from frozen image metadata")
        with torch.inference_mode():
            tensor = self.transform(image).unsqueeze(0).to(self.opts["device"])
            sizes = torch.tensor([[width, height]], dtype=torch.float32, device=self.opts["device"])
            outputs = self.model(tensor, class_text=vocabulary)
            labels, boxes, scores = self.postprocessor(outputs, sizes)
        result = normalize_outputs(labels[0].tolist(), boxes[0].tolist(), scores[0].tolist(),
                                   vocabulary[0][0], width, height, self.opts["box_threshold"])
        result["external_inference"].update(query=vocabulary[0][0],
            native_text_policy="verbatim query; native tokenizer replaces hyphens with spaces",
            weights_loaded="full model state, strict=True; native deployed inference")
        return result

    def close(self):
        self.model = None
        self.postprocessor = None


def load(config):
    return Adapter(config)
