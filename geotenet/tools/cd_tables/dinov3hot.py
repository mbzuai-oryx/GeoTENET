#!/usr/bin/env python3
"""Stage 3: dinov3-hot building border map (HOT / fAIr, K. R. Sharma, 2026: DINOv3-L + UperNet with mask, boundary
and signed-distance heads), the published ONNX model run as in its infer.py.

The model was trained on 300 x 300 px tiles at ~0.3 m per pixel; xBD-style pre images (~0.5 m) are enlarged 5/3x so a
building has its training size. 256 px windows, stride 170, Gaussian blending. Output: <out>/<pair>.png, uint8 planes
(mask, boundary, (distance + 1) / 2) at 1024 px. Pairs with an output are skipped. Needs onnxruntime's CUDA provider
(on the CPU it takes minutes per pair).

  dinov3hot.py --model dinov3l_buildings.onnx --images DIR --out DIR
"""
import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch  # noqa: F401  (imported before onnxruntime, as in the runs that produced the shipped tables)

SCALE = 5 / 3
HOT_MEAN, HOT_STD = np.array([0.4297, 0.4002, 0.3433], np.float32), np.array([0.2056, 0.1674, 0.1599], np.float32)


def load_dinov3hot(model):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(model), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print("dinov3-hot providers:", sess.get_providers(), flush=True)
    if "CUDAExecutionProvider" not in sess.get_providers():
        raise SystemExit("dinov3-hot: onnxruntime cannot use the GPU (CUDA provider not available; its CUDA 13 / "
                         "cuDNN 9 libraries are expected under <environment>/lib/python3.12/site-packages/nvidia)")
    return sess


def run_dinov3hot(sess, img, window=256, stride=170):
    """dinov3-hot infer.sliding_window_predict on the 5/3-enlarged image: Gaussian-blended tiles, sigmoid mask and
    boundary, tanh signed distance; returned at 1024 px as (mask, boundary, distance in [-1, 1])."""
    big = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    H, W = big.shape[:2]
    g = np.exp(-0.5 * ((np.arange(window) - (window - 1) / 2) / (0.125 * window)) ** 2); k = np.outer(g, g); k /= k.max()
    acc = np.zeros((3, H, W), np.float32); wacc = np.zeros((H, W), np.float32)
    rows = list(range(0, H - window + 1, stride)); cols = list(range(0, W - window + 1, stride))
    if rows[-1] + window < H: rows.append(H - window)
    if cols[-1] + window < W: cols.append(W - window)
    for r in rows:
        for c in cols:
            x = ((big[r:r + window, c:c + window].astype(np.float32) / 255 - HOT_MEAN) / HOT_STD).transpose(2, 0, 1)[None]
            lg = sess.run(None, {"image": x})[0][0]
            out = np.stack([1 / (1 + np.exp(-lg[0])), 1 / (1 + np.exp(-lg[1])), np.tanh(lg[2])])
            acc[:, r:r + window, c:c + window] += out * k; wacc[r:r + window, c:c + window] += k
    res = acc / np.maximum(wacc, 1e-6)
    return np.stack([cv2.resize(ch, (1024, 1024), interpolation=cv2.INTER_AREA) for ch in res], -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="dinov3l_buildings.onnx")
    parser.add_argument("--images", type=Path, required=True, help="folder of <pair>_pre_disaster.png")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model = load_dinov3hot(args.model)
    t0 = time.time()
    ps = sorted(p.name.replace("_pre_disaster.png", "") for p in args.images.glob("*_pre_disaster.png"))
    for n, pair in enumerate(ps, 1):
        path = args.out / f"{pair}.png"
        if path.exists():
            continue
        img = cv2.imread(str(args.images / f"{pair}_pre_disaster.png"))[..., ::-1].copy()
        m = run_dinov3hot(model, img)
        m[..., 2] = (m[..., 2] + 1) / 2  # distance [-1, 1] -> [0, 1]
        tmp = path.with_name(path.stem + ".partial.png")
        if not cv2.imwrite(str(tmp), np.round(np.clip(m, 0, 1) * 255).astype(np.uint8)):  # planes: mask, boundary, distance
            raise OSError(f"could not write {tmp}")
        os.replace(tmp, path)
        if n % 50 == 0 or n <= 2:
            print(f"{n}/{len(ps)} {time.time() - t0:.0f}s", flush=True)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
