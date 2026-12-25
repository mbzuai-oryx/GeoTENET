"""SM3Det rotated-box detector on CPU (Earth-Agent's online_infer sm3det_app)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SRC = os.path.join(os.environ["EARTH_MODELS_DIR"], "src/SM3Det")     # zcablii/SM3Det @ 1926f60
sys.path.insert(0, SRC)
import common  # noqa: E402

import cv2  # noqa: E402
import mmcv  # noqa: E402
import mmrotate  # noqa: E402,F401  registers the SM3Det modules
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mmcv.parallel import collate  # noqa: E402
from mmdet.apis import init_detector  # noqa: E402
from mmdet.datasets.pipelines import Compose  # noqa: E402

CONFIG = os.path.join(common.MODELS, "weights/SM3Det_convnext_b/SM3Det_convnext_b.py")   # the training config saved with the checkpoint (the repository copy has broken _base_ paths)
CHECKPOINT = os.path.join(common.MODELS, "weights/SM3Det_convnext_b/iter_33468.pth")
CLASSES = ['helipad', 'helicopter', 'person', 'container-crane', 'vehicle', 'airport', 'small-vehicle', 'large-vehicle',
           'plane', 'ship', 'harbor', 'tennis-court', 'soccer-ball-field', 'ground-track-field', 'baseball-diamond',
           'swimming-pool', 'roundabout', 'basketball-court', 'storage-tank', 'bridge', 'building', 'truck', 'car', 'bus',
           'tank', 'excavator']
SCORE_THR = 0.3

torch.set_num_threads(32)
cfg = mmcv.Config.fromfile(CONFIG)
cfg.model.backbone.init_cfg = None
model = init_detector(cfg, CHECKPOINT, device="cpu")
pipeline = Compose(cfg.rgb_test_pipeline)


def detect(image_path):
    data = collate([pipeline(dict(img_info=dict(filename=image_path), img_prefix=None))], samples_per_gpu=1)
    data["img_metas"] = [dc.data[0] for dc in data["img_metas"]]
    data["img"] = [dc.data[0] if hasattr(dc, "data") else dc for dc in data["img"]]   # as mmdet's inference_detector
    data["subdataset"] = [dc.data[0] for dc in data["subdataset"]]
    assert data["subdataset"] == [["rgb"]], data["subdataset"]
    with torch.no_grad():
        return model(return_loss=False, rescale=True, **data)[0]


def predict(body):
    image_path = body["image_path"]
    image = cv2.imread(image_path)
    img_h, img_w = image.shape[:2]
    result = detect(image_path)
    detections = []
    for class_idx, class_result in enumerate(result):
        for det in class_result:
            if len(det) < 6:
                continue
            x, y, w, h, angle, score = det[:6]
            if score < SCORE_THR:
                continue
            cos_a, sin_a = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
            corners = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
            rotated = corners @ np.array([[cos_a, -sin_a], [sin_a, cos_a]]).T + np.array([x, y])
            detections.append({"class": CLASSES[class_idx], "class_id": class_idx, "confidence": float(score),
                               "bbox": {"center_x": float(x), "center_y": float(y), "width": float(w), "height": float(h),
                                        "angle": float(angle), "area": float(w * h),
                                        "aspect_ratio": float(w / h) if h > 0 else 0, "corners": rotated.tolist()}})
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    stats = {}
    if detections:
        conf = [d["confidence"] for d in detections]
        areas = [d["bbox"]["area"] for d in detections]
        counts = {}
        for d in detections:
            counts[d["class"]] = counts.get(d["class"], 0) + 1
        stats = {"max_confidence": float(np.max(conf)), "min_confidence": float(np.min(conf)),
                 "avg_confidence": float(np.mean(conf)), "max_area": float(np.max(areas)), "min_area": float(np.min(areas)),
                 "avg_area": float(np.mean(areas)), "class_counts": counts}
    return {"status": "success", "result": {"image_path": image_path, "image_size": {"width": img_w, "height": img_h},
                                             "num_detections": len(detections), "detections": detections, "statistics": stats}}


if __name__ == "__main__":
    common.serve("sm3det", predict, common.port_arg())
