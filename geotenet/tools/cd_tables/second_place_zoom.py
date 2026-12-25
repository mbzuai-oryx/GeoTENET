#!/usr/bin/env python3
"""Stage 2b: 2x-zoomed xView2 2nd-place building localisation (the 6 U-Nets of second_place_loc.py) on the pre images.

Each pre image is cut into 2x2 tiles of 576 px (64 px overlap); each tile is enlarged 2x (cubic) to 1152 px and run
through second_place_loc.predict (ImageNet normalisation, DPN reflect-pad 16 px, 4-flip TTA, per-model uint8,
averaged); the tile map is shrunk back (area) and overlapping tiles are averaged. Output: uint8 building probability
per pair (<out>/<pair>.png). Pairs with an output are skipped.

  second_place_zoom.py --source <xview2_second_place code> --weights <its weights folder> --images DIR --out DIR
"""
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import second_place_loc as S  # noqa: E402

TILE, SCALE = 576, 2
ORIGINS = [(0, 0), (1024 - TILE, 0), (0, 1024 - TILE), (1024 - TILE, 1024 - TILE)]  # (x, y)


def main():
    args = S.arguments(__doc__.splitlines()[0]).parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models = S.load_all(args.source, args.weights)
    pairs = sorted(p.name.replace("_pre_disaster.png", "") for p in args.images.glob("*_pre_disaster.png"))
    started = time.time()
    for n, pair in enumerate(pairs, 1):
        if (args.out / f"{pair}.png").exists():
            continue
        img = cv2.imread(str(args.images / f"{pair}_pre_disaster.png"))
        acc = np.zeros((1024, 1024), np.float32); cnt = np.zeros((1024, 1024), np.float32)
        for x, y in ORIGINS:
            tile = cv2.resize(img[y:y + TILE, x:x + TILE], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
            prob = S.predict(models, tile).astype(np.float32)
            acc[y:y + TILE, x:x + TILE] += cv2.resize(prob, (TILE, TILE), interpolation=cv2.INTER_AREA)
            cnt[y:y + TILE, x:x + TILE] += 1
        S.write_png(args.out / f"{pair}.png", np.round(acc / cnt).astype(np.uint8))
        if n % 50 == 0:
            print(f"{n}/{len(pairs)} {time.time() - started:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
