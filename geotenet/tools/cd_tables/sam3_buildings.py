#!/usr/bin/env python3
"""Stage 4: SAM 3 text-prompted building instances ("building") on the pre images.

2x2 tiles of 576 px (64 px overlap) so one image can hold up to 800 instances (SAM 3 has 200 queries) and small
buildings are enlarged ~1.75x. An instance is kept only from the tile whose core quadrant contains its box centre.
Output per pair: a uint16 instance map (overlapping pixels go to the higher-scoring instance) and a JSON with scores,
boxes and per-tile query saturation. Pairs with an output JSON are skipped. Runs in the geotenet-vllm environment.

  sam3_buildings.py --sam3-source third_party --weights <models>/sam3/sam3.pt --images DIR --out DIR
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

TILE, HALF = 576, 512
ORIGINS = [(0, 0), (1024 - TILE, 0), (0, 1024 - TILE), (1024 - TILE, 1024 - TILE)]  # (x, y)


def require_gpu():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("sam3_buildings: no CUDA device visible")
    torch.manual_seed(20260922)
    torch.cuda.manual_seed_all(20260922)
    return torch


def load_sam3(config, device="cuda"):
    import torch
    sys.path.insert(0, config["sam3_source"])
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    model = build_sam3_image_model(bpe_path=config["bpe"], device="cpu", load_from_HF=False,
                                   enable_segmentation=True, enable_inst_interactivity=True)
    checkpoint = torch.load(config["sam3_weights"], map_location="cpu", weights_only=True)
    checkpoint = checkpoint.get("model", checkpoint)
    # Same detector/tracker mapping as the native loader, with missing weights fatal.
    mapped = {k.replace("detector.", ""): v for k, v in checkpoint.items() if "detector" in k}
    mapped.update({k.replace("tracker.", "inst_interactive_predictor.model."): v
                   for k, v in checkpoint.items() if "tracker" in k})
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    if missing:
        raise RuntimeError("SAM3 checkpoint lacks required weights: " + str(missing))
    del checkpoint, mapped
    model.to(device).eval()
    processor = Sam3Processor(model, device=device, resolution=1008)
    if model.inst_interactive_predictor.mask_threshold != 0.0:
        raise ValueError("Unexpected native SAM3 mask threshold")
    return model, processor, dict(missing_keys=missing, unexpected_keys=unexpected)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sam3-source", type=Path, required=True, help="folder holding the sam3 package (third_party)")
    parser.add_argument("--weights", type=Path, required=True, help="SAM 3 checkpoint (sam3.pt)")
    parser.add_argument("--images", type=Path, required=True, help="folder of <pair>_pre_disaster.png")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt", default="building")
    parser.add_argument("--min-score", type=float, default=0.3)
    args = parser.parse_args()
    torch = require_gpu()
    bpe = args.sam3_source / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"
    model, processor, _ = load_sam3({"sam3_source": str(args.sam3_source), "sam3_weights": str(args.weights), "bpe": str(bpe)})
    processor.set_confidence_threshold(args.min_score)
    args.out.mkdir(parents=True, exist_ok=True)
    pairs = sorted(p.name.replace("_pre_disaster.png", "") for p in args.images.glob("*_pre_disaster.png"))
    started = time.time()
    for n, pair in enumerate(pairs, 1):
        if (args.out / f"{pair}.json").exists():
            continue
        image = np.asarray(Image.open(args.images / f"{pair}_pre_disaster.png").convert("RGB"))
        instances, saturated = [], []
        for ox, oy in ORIGINS:
            tile = Image.fromarray(image[oy:oy + TILE, ox:ox + TILE])
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                state = processor.set_image(tile)
                state = processor.set_text_prompt(args.prompt, state)
            masks = state["masks"][:, 0].cpu().numpy()
            scores = state["scores"].float().cpu().numpy()
            saturated.append(int(len(scores) >= 200))
            for m, s in zip(masks, scores):
                ys, xs = np.nonzero(m)
                if len(xs) == 0:
                    continue
                cx, cy = (xs.min() + xs.max()) / 2 + ox, (ys.min() + ys.max()) / 2 + oy
                if (cx < HALF) != (ox == 0) or (cy < HALF) != (oy == 0):
                    continue  # centre belongs to another tile's core quadrant
                full = np.zeros((1024, 1024), dtype=bool)
                full[oy:oy + TILE, ox:ox + TILE] = m
                instances.append((float(s), full))
        instances.sort(key=lambda t: t[0])  # low first, so higher scores overwrite overlaps
        label = np.zeros((1024, 1024), dtype=np.uint16)
        meta = []
        for i, (s, m) in enumerate(instances, start=1):
            label[m] = i
        for i, (s, m) in enumerate(instances, start=1):
            ys, xs = np.nonzero(label == i)
            meta.append(dict(id=i, score=round(s, 4), area_px=int(len(xs)),
                             box=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None))
        # the PNG first, then the JSON (the JSON marks the pair as done); both through temporary names
        png, js = args.out / f"{pair}.png", args.out / f"{pair}.json"
        if not cv2.imwrite(str(png.with_name(png.stem + ".partial.png")), label):
            raise OSError(f"could not write {png}")
        os.replace(png.with_name(png.stem + ".partial.png"), png)
        js.with_name(js.name + ".partial").write_text(json.dumps(dict(pair=pair, prompt=args.prompt, tiles_saturated=saturated, instances=meta)))
        os.replace(js.with_name(js.name + ".partial"), js)
        if n % 50 == 0:
            print(f"{n}/{len(pairs)} pairs, {time.time() - started:.0f}s", flush=True)
    print("done", len(pairs), flush=True)


if __name__ == "__main__":
    main()
