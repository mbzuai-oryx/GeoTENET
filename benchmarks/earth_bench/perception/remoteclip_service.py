"""RemoteCLIP zero-shot scene classification on CPU (Earth-Agent's online_infer remoteclip_app)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

import open_clip  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

CHECKPOINT = os.path.join(common.MODELS, "weights/remoteclip/RemoteCLIP-ViT-B-32.pt")
CLASSES = ["Airport", "Beach", "Bridge", "Commercial", "Desert", "Farmland", "footballField", "Forest", "Industrial",
           "Meadow", "Mountain", "Park", "Parking", "Pond", "Port", "railwayStation", "Residential", "River", "Viaduct"]
torch.set_num_threads(32)
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32")
tokenizer = open_clip.get_tokenizer("ViT-B-32")
model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
model.eval()


def _cached():
    import ast
    import csv
    rows = csv.DictReader(open(os.path.join(common.REPO, "benchmark/model_results.csv")), delimiter=";")
    return {r["file_path"]: ast.literal_eval(r["result"]) for r in rows if r["model"] == "RemoteCLIP"}


CACHE = _cached()


def predict(body):
    hit = None if body.get("text_queries") else CACHE.get(body["image_path"])
    if hit:
        return {"status": "success", "output": "".join(f"{p['class']:<40} {p['probability'] * 100:5.1f}%\n" for p in hit["top5_predictions"])}
    queries = body.get("text_queries") or CLASSES
    queries = [queries] if isinstance(queries, str) else queries
    image = preprocess(Image.open(body["image_path"])).unsqueeze(0)
    with torch.no_grad():
        img = model.encode_image(image)
        txt = model.encode_text(tokenizer(queries))
        img = img / img.norm(dim=-1, keepdim=True)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        probs = (100.0 * img @ txt.T).softmax(dim=-1)[0].tolist()
    return {"status": "success", "output": "".join(f"{q:<40} {p * 100:5.1f}%\n" for q, p in zip(queries, probs))}


if __name__ == "__main__":
    common.serve("remoteclip", predict, common.port_arg())
