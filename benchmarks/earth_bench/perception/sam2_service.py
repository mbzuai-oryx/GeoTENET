"""SAM2 segmentation on CPU (Earth-Agent's online_infer sam2_app)."""
import os
import sys
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sam2.build_sam import build_sam2  # noqa: E402
from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: E402

# SAM 2.1 hiera-large, downloaded by setup/download_models.sh.
CHECKPOINT = os.environ["EARTH_SAM2_CHECKPOINT"]
torch.set_num_threads(32)
predictor = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", CHECKPOINT, device="cpu").eval())


def predict(body):
    image = cv2.imread(body["image_path"])
    if image is None:
        return {"status": "error", "message": f"Failed to read image: {body['image_path']}"}
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    bbox = body.get("bbox")
    with torch.inference_mode():
        predictor.set_image(image)
        if bbox is not None:
            boxes = np.array(bbox, dtype=float)
            boxes = boxes[None, :4] if boxes.ndim == 1 else boxes[:, :4]
            masks, scores, _ = predictor.predict(box=boxes, multimask_output=False)
        else:
            masks, scores, _ = predictor.predict()
    if len(masks) == 0:
        return {"status": "error", "message": "No masks generated"}
    masks = masks.squeeze(1) if masks.ndim == 4 else masks
    rng = np.random.RandomState(0)
    seg = np.zeros((*masks.shape[-2:], 3), dtype=np.uint8)
    for m in masks:
        seg[m > 0] = rng.randint(0, 255, (3,), dtype=np.uint8)
    path = os.path.abspath(body.get("output_path") or os.path.join("tmp", f"seg_{uuid.uuid4().hex}.png"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(seg).save(path)
    return {"status": "success", "mask_path": path, "scores": scores.tolist() if hasattr(scores, "tolist") else scores}


if __name__ == "__main__":
    common.serve("sam2", predict, common.port_arg())
