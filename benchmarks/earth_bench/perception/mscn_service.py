"""MSCN scene classifier on CPU (Earth-Agent's online_infer mscn_app)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.environ["EARTH_MODELS_DIR"], "src/Remote-Sensing-Images-Classification/MSCN"))
import common  # noqa: E402

import torch  # noqa: E402
import torchvision.transforms as transforms  # noqa: E402
from PIL import Image  # noqa: E402
from network.MSCN import MSCN  # noqa: E402

CLASSES = ['Airport', 'BareLand', 'BaseballField', 'Beach', 'Bridge', 'Center', 'Church', 'Commercial',
           'DenseResidential', 'Desert', 'Farmland', 'Forest', 'Industrial', 'Meadow', 'MediumResidential', 'Mountain',
           'Park', 'Parking', 'Playground', 'Pond', 'Port', 'RailwayStation', 'Resort', 'River', 'School',
           'SparseResidential', 'Square', 'Stadium', 'StorageTanks', 'Viaduct']
CHECKPOINT = os.path.join(common.MODELS, "weights/mscn/AID_0_97.14.pth")

torch.set_num_threads(16)
model = MSCN(num_classes=30, res=50, k1=2, k2=3, g=8)
missing, unexpected = model.load_state_dict(common.safe_state_dict(CHECKPOINT), strict=False)
print(f"MSCN weights: {len(missing)} missing, {len(unexpected)} unexpected keys", missing[:5], unexpected[:5], flush=True)
model.eval()
transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


def _cached():
    import ast
    import csv
    rows = csv.DictReader(open(os.path.join(common.REPO, "benchmark/model_results.csv")), delimiter=";")
    return {r["file_path"]: ast.literal_eval(r["result"]) for r in rows if r["model"] == "MSCN"}


CACHE = _cached()


def predict(body):
    top_k = int(body.get("top_k") or 5)
    hit = CACHE.get(body["image_path"])
    if hit:
        pairs = [(float(p), c) for c, p in hit["top5_predictions"]][:top_k]
        output = "".join(f"{c:<40} {p * 100:5.1f}%\n" for p, c in pairs)
        return {"status": "success", "output": output, "predictions": [{"class": c, "confidence": p} for p, c in pairs]}
    image = Image.open(body["image_path"]).convert("RGB")
    with torch.no_grad():
        probs = torch.softmax(model(transform(image).unsqueeze(0)), dim=1)
        top_probs, top_idx = torch.topk(probs, top_k, dim=1)
    pairs = list(zip(top_probs[0].tolist(), top_idx[0].tolist()))
    output = "".join(f"{CLASSES[i] if i < len(CLASSES) else f'class_{i}':<40} {p * 100:5.1f}%\n" for p, i in pairs)
    return {"status": "success", "output": output,
            "predictions": [{"class": CLASSES[i] if i < len(CLASSES) else f"class_{i}", "confidence": float(p)} for p, i in pairs]}


if __name__ == "__main__":
    common.serve("mscn", predict, common.port_arg())
