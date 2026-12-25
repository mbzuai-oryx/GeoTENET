"""SAM 3 image model loading and mask helpers for sam3_detection.py (text prompts)."""

import importlib
import json
from pathlib import Path

from . import detection


def variant(config):
    return str(config.get("variant", "")).lower().replace("-", "_")


def preflight(config):
    details = {}
    try:
        name, opts = variant(config), detection.settings(config)
        if name != "sam3":
            raise ValueError(f"Unsupported segmentation variant: {name}; no implemented native adapter")
        detection.require_modules("torch", "numpy", "PIL")
        if opts.get("prompt_mode", "text") != "text":
            raise ValueError("SAM3 prompt_mode must be text")
        details["model_path"] = detection.asset(config.get("model_path"), "model_path")
        detection.require_modules("sam3")
        from sam3.model_builder import build_sam3_image_model  # noqa: F401
        from sam3.model.sam3_image_processor import Sam3Processor  # noqa: F401
        package = importlib.import_module("sam3")
        bpe = opts.get("bpe_path") or Path(package.__file__).parent / "assets/bpe_simple_vocab_16e6.txt.gz"
        details["bpe_path"] = detection.asset(bpe, "bpe_path")
        return detection.preflight_result(config, **details)
    except Exception as exc:
        return detection.preflight_result(config, exc, **details)


def mask_metrics(masks, image_size, box_count):
    import numpy as np
    if hasattr(masks, "detach"):
        masks = masks.detach().cpu().numpy()
    masks = np.asarray(masks)
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim == 2 and box_count == 1:
        masks = masks[None]
    expected = (box_count, image_size[1], image_size[0])
    if masks.shape != expected:
        raise ValueError(f"Mask shape {masks.shape} != {expected}")
    if not np.all((masks == 0) | (masks == 1)):
        raise ValueError("Masks must be finite and binary")
    masks = masks.astype(bool)
    counts = [int(mask.sum()) for mask in masks]
    union = np.any(masks, axis=0)
    metrics = dict(pixel_counts=counts, summed_pixels=sum(counts), union_pixels=int(union.sum()),
                   overlap_pixels=sum(counts) - int(union.sum()), empty_masks=sum(n == 0 for n in counts))
    return masks, metrics


def save_masks(masks, size, boxes, work_dir, flag):
    import numpy as np
    from PIL import Image
    masks, metrics = mask_metrics(masks, size, len(boxes))
    directory = Path(work_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    names = []
    for index, mask in enumerate(masks):
        name = f"mask_{index}.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(directory / name)
        names.append(name)
    Image.fromarray(np.any(masks, axis=0).astype(np.uint8) * 255).save(directory / "mask_union.png")
    return dict(text=json.dumps(metrics["pixel_counts"] if flag else metrics["summed_pixels"]),
                error_code=0, status="ok", boxes=boxes, masks=names, mask_artifacts=names,
                union_mask="mask_union.png", artifacts=names + ["mask_union.png"], flag=flag,
                invalid_boxes=detection.checked_boxes(boxes, size), **metrics)


class SAM3Model:
    """The loaded SAM 3 image model and its processor (sam3_detection.SAM3DetectionBackend uses the processor)."""

    def __init__(self, config, processor):
        self.config, self.processor = config, processor


def load(config):
    report = preflight(config)
    if not report["ready"]:
        raise RuntimeError(report["reason"])
    opts = detection.settings(config)
    with detection.offline():
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        model = build_sam3_image_model(checkpoint_path=report["model_path"], bpe_path=report["bpe_path"],
                    device="cpu", load_from_HF=False, enable_segmentation=True)
        model = model.to(opts.get("device", "cpu")).eval()
        processor = Sam3Processor(model, device=opts.get("device", "cpu"),
                                 confidence_threshold=float(opts.get("box_threshold", 0.5)))
        return SAM3Model(config, processor)
