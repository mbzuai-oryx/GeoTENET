"""ChangeOS building extraction and damage detection on CPU (Earth-Agent's online_infer changeos_app)."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

import changeos  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from skimage.io import imread, imsave  # noqa: E402
from skimage.transform import resize  # noqa: E402

torch.set_num_threads(32)
model = changeos.from_name("changeos_r101")


def to_1024(image):
    return resize(image, (1024, 1024), order=0, anti_aliasing=False, preserve_range=True)


def predict(body):
    pre, post = body["pre_image_path"], body["post_image_path"]
    same = pre == post
    out = body.get("output_path") or tempfile.mktemp(suffix=".png")
    a, b = to_1024(imread(pre)), to_1024(imread(post))
    if same:
        loc, _ = model(a, a)
        result = np.uint8(loc != 0) * 255
    else:
        _, dam = model(a, b)
        result = np.uint8(dam == 4) * 255
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    imsave(out, result, check_contrast=False)
    return {"status": "success", "output_path": out, "mode": "building_extract" if same else "damage_detect"}


if __name__ == "__main__":
    common.serve("changeos", predict, common.port_arg())
