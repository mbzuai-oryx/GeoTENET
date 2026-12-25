"""RemoteSAM visual grounding on CPU (Earth-Agent's online_infer remotesam_app)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
import rs_common  # noqa: E402  (sets the RemoteSAM source path, HF offline)

import cv2  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402

EPOC = os.path.join(common.MODELS, "weights/directsam_entityseg")
_from_pretrained = (transformers.AutoImageProcessor.from_pretrained, transformers.AutoModelForSemanticSegmentation.from_pretrained)
transformers.AutoImageProcessor.from_pretrained = lambda name, *a, **k: _from_pretrained[0](EPOC if "DirectSAM" in str(name) else name, *a, **k)
transformers.AutoModelForSemanticSegmentation.from_pretrained = lambda name, *a, **k: _from_pretrained[1](EPOC if "DirectSAM" in str(name) else name, *a, **k)
from tasks.code.model import RemoteSAM  # noqa: E402

torch.set_num_threads(32)
base, report = rs_common.build_model(device="cpu", verbose=False)
print("RemoteSAM weights:", {k: (len(v) if isinstance(v, list) else v) for k, v in report.items() if k != "ckpt_top_keys"}, flush=True)
model = RemoteSAM(base, "cpu", use_EPOC=True)


def predict(body):
    try:
        image = cv2.imread(body["image_path"])
        if image is None:
            return {"status": "error", "message": f"Failed to read image: {body['image_path']}"}
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            bbox = model.visual_grounding(image=image, sentence=body.get("query_text") or "")
        return {"status": "success", "bbox": [float(x) for x in bbox]}
    except Exception:
        return {"status": "error", "message": "Error"}


if __name__ == "__main__":
    common.serve("remotesam", predict, common.port_arg())
