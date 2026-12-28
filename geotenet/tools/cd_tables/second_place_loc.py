#!/usr/bin/env python3
"""Stage 2a: xView2 2nd place (selim_sef) building localisation on the pre images, as published.

predict_single.py recipe: 6 U-Nets (DPN-92 x4, DenseNet-161 x2); RGB input, ImageNet normalisation (albumentations
img_to_tensor: x / 255, then mean/std of the first 3 entries); DPN inputs reflect-padded by 16 px; 4-flip TTA
(identity, vertical, horizontal, both); sigmoid; each model -> uint8 (truncated), then the 6 maps are averaged.
Output: one uint8 building-probability PNG per pair (<out>/<pair>.png). Pairs with an output are skipped.

  second_place_loc.py --source <xview2_second_place code> --weights <its weights folder> --images DIR --out DIR
"""
import argparse
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

CONFIGS = [("d92_loc.json", f"localization_dpn_unet_dpn92_{i}_best_dice") for i in range(4)] + \
          [("d161_loc.json", f"localization_densenet_unet_densenet161_3_{i}_best_dice") for i in range(2)]
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def load_all(source, weights):
    sys.path.insert(0, str(source))
    import models  # noqa: E402  (the upstream code's model package)
    from tools.config import load_config  # noqa: E402
    out = []
    for cfg, weight in CONFIGS:
        conf = load_config(str(Path(source) / "configs" / cfg))
        model = models.__dict__[conf["network"]](seg_classes=1, backbone_arch=conf["encoder"])
        state = torch.load(Path(weights) / weight, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()}, strict=True)
        out.append(("dpn" in weight, model.cuda().eval()))
    return out


def predict(models_, bgr):
    x = ((bgr[..., ::-1] / 255.0 - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)
    maps = []
    with torch.no_grad():
        for dpn, model in models_:
            img = np.pad(x, [(0, 0), (16, 16), (16, 16)], mode="reflect") if dpn else x
            batch = torch.from_numpy(np.stack([img, img[:, ::-1], img[:, :, ::-1], img[:, ::-1, ::-1]]).copy()).cuda()
            p = torch.sigmoid(model(batch))[:, 0]
            p = ((p[0] + p[1].flip(0) + p[2].flip(1) + p[3].flip(0, 1)) / 4).cpu().numpy()
            if dpn:
                p = p[16:-16, 16:-16]
            maps.append((p * 255).astype(np.uint8))
    return np.average(maps, axis=0).astype(np.uint8)


def write_png(path, image):
    """cv2.imwrite through a temporary name, so an interrupted stage leaves no partial map behind."""
    tmp = path.with_name(path.stem + ".partial.png")
    if not cv2.imwrite(str(tmp), image):
        raise OSError(f"could not write {tmp}")
    os.replace(tmp, path)


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source", type=Path, required=True, help="xView2 2nd-place code (third_party/xview2_second_place)")
    parser.add_argument("--weights", type=Path, required=True, help="folder of the 6 localisation weights")
    parser.add_argument("--images", type=Path, required=True, help="folder of <pair>_pre_disaster.png")
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main():
    args = arguments(__doc__.splitlines()[0]).parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models_ = load_all(args.source, args.weights)
    pairs = sorted(p.name.replace("_pre_disaster.png", "") for p in args.images.glob("*_pre_disaster.png"))
    started = time.time()
    for n, pair in enumerate(pairs, 1):
        if (args.out / f"{pair}.png").exists():
            continue
        write_png(args.out / f"{pair}.png", predict(models_, cv2.imread(str(args.images / f"{pair}_pre_disaster.png"))))
        if n % 100 == 0:
            print(f"{n}/{len(pairs)} {time.time() - started:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
