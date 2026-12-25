"""One detector of the TextToBbox router, loaded once in its own environment and kept for the whole run."""

import argparse
import contextlib
import copy
import ctypes
import hashlib
import importlib
import json
import os
from pathlib import Path
import signal
import sys
from unittest.mock import patch
import uuid


def bind_parent():
    """Keep the inherited process group and terminate if the router disappears."""
    parent = os.getppid()
    if sys.platform == "linux":
        if parent == 1 or ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL) != 0:
            raise RuntimeError("Cannot establish detector parent-death protection")
        if os.getppid() != parent:
            raise RuntimeError("Detector parent exited during startup")


class ITCAdapter:
    """ITC-OVAD with its native inference; a top1 request keeps the highest-scoring box."""

    def __init__(self, config):
        self.config = copy.deepcopy(config)
        self.adapter = None

    def predict(self, case, directory):
        from geotenet.tools.detectors.backends import itc_ovad
        arguments = case["arguments"]
        if set(arguments) - {"image", "text", "top1", "box_threshold"}:
            raise ValueError("Unsupported ITC tool argument")
        threshold = arguments.get("box_threshold", self.config["settings"]["box_threshold"])
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
            raise ValueError("Invalid ITC threshold")
        if self.adapter is None:
            self.adapter = itc_ovad.load(self.config)
        self.adapter.opts["box_threshold"] = threshold
        request = copy.deepcopy(case)
        request["arguments"] = {k: arguments[k] for k in ("image", "text")}
        request["arguments"]["top1"] = False
        result = self.adapter.predict(request, directory)
        if arguments.get("top1", False):
            result["boxes"] = sorted(result["boxes"], key=lambda b: -b["score"])[:1]
        result["valid_empty"] = not result["boxes"]
        result["error_code"] = 0 if result["boxes"] else 4
        result["text"] = "\n".join(
            "(" + ",".join(str(int(x)) for x in b["bbox"]) + "), " + str(b["score"])
            for b in result["boxes"]) or "no detections found"
        return result

    def close(self):
        if self.adapter is not None:
            self.adapter.close()


def detector_loader(config, model):
    """The load function of one model entry of the routing config, imported from backend_source."""
    source = Path(config["backend_source"]).resolve(strict=True)
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source), *model.get("pythonpath", [])]
    if model["id"] == "itc_ovad_lae1m":
        from geotenet.tools.detectors.backends import itc_ovad  # noqa: F401  (imported before the seeds, as for the others)
        return ITCAdapter
    module = importlib.import_module("geotenet.tools.detectors.backends.loader")
    if not Path(module.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Detector adapter was imported outside the frozen backend_source")
    implementation = module.implementation(model)
    if not Path(implementation.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Detector implementation was imported outside the frozen backend_source")
    return module.load


def save_mask_summary(masks, size, boxes, directory, flag=True):
    """SAM 3 masks are kept as a summary (area, hash, box per mask) instead of PNG files; boxes are untouched."""
    import numpy as np

    rows = []
    if len(masks) != len(boxes):
        raise ValueError("Mask and box counts differ")
    for index, mask in enumerate(masks):
        array = np.asarray(mask, dtype=bool)
        if array.shape != (size[1], size[0]):
            raise ValueError("Compact masks must already be in original image coordinates")
        rows.append(dict(index=index, area_pixels=int(array.sum()), size=list(size),
                         sha256=hashlib.sha256(np.packbits(array).tobytes()).hexdigest(),
                         encoding="sha256 of numpy.packbits C-order boolean pixels", box=boxes[index]))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "mask_summary.json").write_text(json.dumps(
        dict(policy="full-image-mask-summary-v1", masks=rows), allow_nan=False))
    return dict(masks=[], artifacts=["mask_summary.json"])


def mask_storage(model):
    if model.get("variant") == "sam3_mask_boxes":
        from geotenet.tools.detectors.backends import segmentation
        return patch.object(segmentation, "save_masks", save_mask_summary)
    return contextlib.nullcontext()


def predict(adapter, model, request, request_id, directory, torch):
    from PIL import Image

    path = Path(request["image"]).resolve(strict=True)
    with Image.open(path) as image:
        width, height = image.size
    case = dict(case_id=request_id, tool="TextToBbox", arguments=dict(request, image=str(path)),
                images=[dict(path=str(path), width=width, height=height,
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest())])
    seed_identity = dict(image_sha256=case["images"][0]["sha256"],
                         arguments={key: value for key, value in case["arguments"].items() if key != "image"})
    seed = int(hashlib.sha256(json.dumps(seed_identity, sort_keys=True).encode()).hexdigest()[:8], 16)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with mask_storage(model):
        return adapter.predict(case, directory)


def discard_mask_pixels(prediction, directory):
    """Remove native SAM raster intermediates only after all merging has finished."""
    removed = []
    for path in sorted(Path(directory).rglob("mask_*.png")):
        removed.append(dict(path=str(path.relative_to(directory)), bytes=path.stat().st_size))
        path.unlink()
    if not removed:
        return prediction
    removed_paths = {row["path"] for row in removed}
    result = dict(prediction)
    result["masks"] = [path for path in result.get("masks", []) if path not in removed_paths]
    result["artifacts"] = [path for path in result.get("artifacts", []) if path not in removed_paths]
    result["mask_storage"] = "native PNGs removed after prediction; pass traces retain historical provenance"
    (Path(directory) / "removed_masks.json").write_text(json.dumps(removed, allow_nan=False))
    result["artifacts"].append("removed_masks.json")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--backend", required=True)
    args = parser.parse_args(argv)
    bind_parent()
    config = json.loads(Path(args.config).read_text())
    model = config["models"][args.backend]
    os.environ.update(model.get("environment", {}))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    with contextlib.redirect_stdout(sys.stderr):
        load = detector_loader(config, model)
        import torch
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])
        adapter = load(model)
    try:
        for line in sys.stdin:
            request_id = None
            try:
                envelope = json.loads(line)
                request_id, request = envelope["id"], envelope["arguments"]
                directory = Path(config["artifact_root"]) / "detectors" / args.backend / uuid.uuid4().hex
                directory.mkdir(parents=True)
                try:
                    with contextlib.redirect_stdout(sys.stderr):
                        prediction = predict(adapter, model, request, request_id, directory, torch)
                except BaseException:
                    discard_mask_pixels({}, directory)
                    raise
                if model.get("variant") == "sam3_mask_boxes":
                    prediction = discard_mask_pixels(prediction, directory)
                encoded = json.dumps(prediction, allow_nan=False)
                (directory / "prediction.json").write_text(encoded)
                result = dict(id=request_id, prediction=prediction, artifact_dir=str(directory))
            except Exception as exc:
                result = dict(id=request_id, error=f"{type(exc).__name__}: {exc}")
            print(json.dumps(result, allow_nan=False), flush=True)
            # The detector processes stay loaded for the whole run, next to the resident server, RSCoVLM and the live
            # building pipeline; the caching allocator kept the activations of large images (SAM 3 held 16 GB for
            # ~3 GB of weights). Return the cached blocks after each request; the weights stay loaded and the outputs
            # do not change.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        with contextlib.redirect_stdout(sys.stderr):
            adapter.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
