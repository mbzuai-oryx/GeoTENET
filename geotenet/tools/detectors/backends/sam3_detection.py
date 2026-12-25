"""SAM 3 text-to-mask boxes with a self-selected visual exemplar (the router's SAM 3 candidate)."""

import copy
import math
from pathlib import Path

from . import detection, segmentation
from ..common import write_json


def segmentation_config(config):
    result = copy.deepcopy(config)
    result["variant"] = "sam3"
    result["settings"]["prompt_mode"] = "text"
    return result


def validate_settings(config):
    opts = detection.settings(config)
    for threshold in (opts.get("box_threshold", 0.8), opts.get("first_pass_confidence", 0.4)):
        if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("SAM3 confidence threshold must be in [0, 1]")
    if opts.get("mask_threshold", 0.5) != 0.5 or opts.get("resolution", 1008) != 1008:
        raise ValueError("This adapter fixes mask threshold=0.5 and resolution=1008")
    if opts.get("self_exemplar") is not True:
        raise ValueError("This adapter runs SAM 3 with its self-selected exemplar (self_exemplar=true)")


def preflight(config):
    try:
        validate_settings(config)
        result = segmentation.preflight(segmentation_config(config))
        if not result["ready"]:
            return result
        from sam3.model.sam3_image_processor import Sam3Processor
        for method in ("set_image", "set_text_prompt", "add_geometric_prompt", "reset_all_prompts"):
            if not callable(getattr(Sam3Processor, method, None)):
                raise ValueError(f"SAM3 processor is missing {method}")
        return dict(result, variant="sam3_mask_boxes", confidence_threshold=detection.settings(config)["box_threshold"],
                    mask_threshold=0.5, resolution=1008,
                    first_pass_confidence=detection.settings(config).get("first_pass_confidence", 0.4),
                    self_exemplar=True)
    except Exception as exc:
        return detection.preflight_result(config, exc)


def normalize_exemplar(box, size):
    width, height = size
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Exemplar box outside original image")
    return [(x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
            (x2 - x1) / width, (y2 - y1) / height]


def snapshot_masks(state, size, prompt):
    import numpy as np
    scores = state["scores"].detach().cpu().reshape(-1).tolist()
    masks, _ = segmentation.mask_metrics(state["masks"], size, len(scores))
    boxes, kept_masks = [], []
    for mask, score in zip(masks, scores):
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid SAM3 confidence")
        y, x = np.nonzero(mask)
        if len(x):
            boxes.append(dict(bbox=[int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1],
                              score=float(score), label=prompt))
            kept_masks.append(mask.copy())
    array = np.stack(kept_masks) if kept_masks else np.zeros((0, size[1], size[0]), dtype=bool)
    return boxes, array, len(scores) - len(boxes)


class SAM3DetectionBackend:
    def __init__(self, config, processor):
        validate_settings(config)
        self.config, self.processor = config, processor

    def predict(self, case, work_dir):
        import numpy as np
        import torch
        try:
            _, image = detection.checked_image(case)
            args = case["arguments"]
            if set(args) - {"image", "text", "top1", "box_threshold"}:
                raise ValueError("Unsupported SAM3 detection arguments; text_threshold is not a mask threshold")
            if type(args.get("top1", False)) is not bool:
                raise ValueError("top1 must be boolean")
            opts = detection.settings(self.config)
            threshold = args.get("box_threshold", opts.get("box_threshold", 0.8))
            if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError("Invalid SAM3 confidence threshold")
            text = args.get("text")
            if text is not None and (not isinstance(text, str) or not text.strip()):
                raise ValueError("Text prompt must be nonempty")
            prompts = [text] if text else []
            if not prompts:
                raise ValueError("TextToBbox needs text")
            first_threshold = opts.get("first_pass_confidence", 0.4)
            directory = Path(work_dir).resolve()
            directory.mkdir(parents=True, exist_ok=True)
            passes, all_boxes, all_masks, artifacts = [], [], [], []
            device_type = torch.device(getattr(self.processor, "device", opts.get("device", "cpu"))).type
            # SAM3's fused MLP emits BF16; keep all subsequent layers in the same AMP context.
            with detection.offline(), torch.inference_mode(), torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                state = self.processor.set_image(image)
                for index, prompt in enumerate(prompts):
                    # Reset text AND geometric prompts between classes. Reuse only the image features.
                    self.processor.reset_all_prompts(state)
                    self.processor.set_confidence_threshold(first_threshold)
                    state = self.processor.set_text_prompt(prompt=prompt, state=state)
                    first_boxes, first_masks, empty_masks = snapshot_masks(state, image.size, prompt)
                    first_dir = directory / f"class_{index:02d}" / "pass1"
                    saved = segmentation.save_masks(first_masks, image.size, first_boxes, first_dir, True)
                    artifacts.extend(str((first_dir / p).relative_to(directory)) for p in saved["artifacts"])
                    note = dict(prompt=prompt, first_pass_boxes=copy.deepcopy(first_boxes),
                                empty_native_masks=empty_masks, second_pass_executed=False,
                                first_pass_confidence=first_threshold, second_pass_confidence=threshold)
                    boxes, masks = first_boxes, first_masks
                    if first_boxes:
                        # Stable first occurrence wins equal-confidence ties; no reference labels are read.
                        chosen = max(range(len(first_boxes)), key=lambda i: first_boxes[i]["score"])
                        exemplar = copy.deepcopy(first_boxes[chosen])
                        normalized = normalize_exemplar(exemplar["bbox"], image.size)
                        # No state argument: change the filter without an extra forward pass.
                        self.processor.set_confidence_threshold(threshold)
                        state = self.processor.add_geometric_prompt(box=normalized, label=True, state=state)
                        boxes, masks, empty_masks = snapshot_masks(state, image.size, prompt)
                        second_dir = directory / f"class_{index:02d}" / "pass2"
                        saved = segmentation.save_masks(masks, image.size, boxes, second_dir, True)
                        artifacts.extend(str((second_dir / p).relative_to(directory)) for p in saved["artifacts"])
                        note.update(second_pass_executed=True, exemplar=exemplar,
                                    exemplar_cxcywh_normalized=normalized,
                                    second_pass_boxes=copy.deepcopy(boxes), second_pass_empty_masks=empty_masks)
                    else:
                        note["second_pass_skip_reason"] = "No nonempty first-pass mask above the confidence threshold"
                    passes.append(note)
                    all_boxes.extend(boxes)
                    all_masks.extend(masks)
            if args.get("top1", False) and all_boxes:
                best = max(range(len(all_boxes)), key=lambda i: all_boxes[i]["score"])
                all_boxes, all_masks = [all_boxes[best]], [all_masks[best]]
            final_masks = np.stack(all_masks) if all_masks else np.zeros((0, image.height, image.width), dtype=bool)
            saved = segmentation.save_masks(final_masks, image.size, all_boxes, directory, True)
            artifacts.extend(saved["artifacts"])
            trace = dict(passes=passes, confidence_threshold=threshold, mask_threshold=0.5,
                         first_pass_confidence=first_threshold,
                         exemplar_source="highest-confidence nonempty first-pass mask box",
                         output_policy="second pass only; no union or first-pass fallback")
            write_json(directory / "pass_trace.json", trace)
            return dict(detection.detection_result(all_boxes, image.size), artifacts=artifacts + ["pass_trace.json"],
                        masks=saved["masks"], box_source="tight original-pixel mask bounds",
                        self_exemplar=True, **trace)
        except Exception as exc:
            return detection.failure(exc)


def load(config):
    report = preflight(config)
    if not report["ready"]:
        raise RuntimeError(report["reason"])
    backend = segmentation.load(segmentation_config(config))
    return SAM3DetectionBackend(config, backend.processor)
