"""Views, prompts and requests of the RegionAttributeDescription worker."""

import base64
import hashlib
import io
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw

# Qwen3.8 recommended thinking-mode sampling with a fixed seed.
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0, seed=20260920)
MAX_TOKENS = 16384

FOCAL_TEXT = ("These are top-down (nadir) aerial/satellite views; the top of the image is north. "
              "Image 1 is the whole scene with the target outlined in red. Image 2 shows the target's surroundings, "
              "target outlined in red. {pre}Image {n} is a close-up of the target without the outline. "
              "The target is {target}.\nQuestion about the target only: what is its {attribute}?\n"
              "Reply in exactly this format:\nAnswer: <direct answer in a few words>\n"
              "Evidence: <one or two sentences on what is visible that supports it>\n"
              "Judge only what can be seen from above; ignore shadows and lighting when judging colour; "
              "use the surroundings (Image 2) for context such as water, debris or roads. If the images really do not "
              "show it, write 'Answer: cannot determine' and say why.")

# From the xBD Joint Damage Scale (Gupta et al. 2019, arXiv:1911.09296, Table 4)
DAMAGE_SCALE = (
    "\nDamage guidance (you only have the image after the event; judge the building and its immediate surroundings):\n"
    "- Official damage scale: no damage = undisturbed, no sign of water, structural or shingle damage, or burn marks; "
    "minor damage = building partially burnt, water surrounding the structure, volcanic flow nearby, roof elements "
    "missing, or visible cracks; major damage = partial wall or roof collapse, encroaching volcanic flow, or surrounded "
    "by water/mud; destroyed = scorched, completely collapsed, partially or completely covered with water/mud, or "
    "otherwise no longer present.\n"
    "- Water: flood water is water where it is not normally expected. Water touching the building means at least minor "
    "damage; the building surrounded by water or mud means major damage; covered by water or mud means destroyed. "
    "Swimming pools, ponds, rivers and lakes that are normally there do not count.\n"
    "- Default to no damage unless you see real evidence: exposed roof decking or missing roof sections, debris, "
    "collapse, scorch marks, blue tarps on the roof, or flood water as above.\n"
    "- Not damage: HVAC units, vents, skylights, solar panels, shadows, overhanging trees, and dark, stained or patched "
    "but intact shingles.")

DAMAGE_CHECK = ("An agent asks a vision tool about one property of an object in an aerial or satellite image. The property is: "
                "\"{attribute}\"\nIs this property about damage or the condition of something after an event - for example "
                "damaged, destroyed, collapsed, burned, flooded or submerged, affected by a disaster, structural state? "
                "Properties such as colour, direction, type, occupancy, material, position, health of vegetation or visibility "
                "are not. Answer only yes or no.")

ALIGN_MIN_RESPONSE = 0.08   # edge phase correlation peak for "same place"
ALIGN_MAX_SHIFT = 10        # pixels in the 256 x 256 edge map


# ---------------------------------------------------------------- views
def data_url(im):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def load(path):
    return Image.open(path).convert("RGB")


def clamp_box(im, box):
    x1, y1, x2, y2 = box
    return [max(0, x1), max(0, y1), min(im.width, x2), min(im.height, y2)]


def expand(im, box, factor, minimum):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = max((x2 - x1) * factor, minimum), max((y2 - y1) * factor, minimum)
    return clamp_box(im, [int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)])


def outlined(im, box, width=None, color=(255, 0, 0)):
    im = im.copy()
    width = width or max(2, round(max(im.size) / 300))
    ImageDraw.Draw(im).rectangle(box, outline=color, width=width)
    return im


def upscale(im, target=448):
    s = target / max(im.size)
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BICUBIC) if s > 1 else im


def downscale(im, limit=1280):
    s = limit / max(im.size)
    return im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC) if s < 1 else im


def focal_images(image, bbox, pre_image=None):
    """Whole scene with the target outlined, the surroundings (3x the box), [the other date's surroundings], close-up."""
    im = load(image)
    box = clamp_box(im, bbox)
    ctx = expand(im, box, 3.0, 192)
    local = [box[0] - ctx[0], box[1] - ctx[1], box[2] - ctx[0], box[3] - ctx[1]]
    zoom = expand(im, box, 1.25, 16)
    images = [downscale(outlined(im, box)), upscale(outlined(im.crop(ctx), local), 640)]
    if pre_image and Path(pre_image).is_file():
        images.append(upscale(outlined(load(pre_image).crop(ctx), local), 640))
    images.append(upscale(im.crop(zoom), 448))
    return images


def focal_prompt(image, bbox, attribute, pre_image=None, target=None):
    images = focal_images(image, bbox, pre_image)
    has_pre = len(images) == 4
    text = FOCAL_TEXT.format(pre="Image 3 is the same surroundings before the event (pre-disaster), for comparison. " if has_pre else "",
                             n=len(images), target=target or "the object inside the red box", attribute=attribute)
    return images, text


# ---------------------------------------------------------------- other image and building table
def edge_map(path, size=256):
    import cv2
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return (mag - mag.mean()) / (mag.std() + 1e-6)


def same_place_score(a, b):
    import cv2
    ea, eb = edge_map(a), edge_map(b)
    window = cv2.createHanningWindow(ea.shape[::-1], cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(ea, eb, window)
    return float(response), float(np.hypot(dx, dy))


def aligned_other(image, task_images):
    """First other task image that shows the same place on the same pixel grid."""
    for other in task_images or []:
        if Path(other).resolve() == Path(image).resolve() or not Path(other).is_file():
            continue
        response, shift = same_place_score(image, other)
        if response >= ALIGN_MIN_RESPONSE and shift <= ALIGN_MAX_SHIFT:
            return other
    return None


def pair_key(pre, post):
    """Pixel key of a (pre, post) pair, as the building tables are stored (change_detection_table.pixel_key)."""
    h = hashlib.sha256()
    for path in (pre, post):
        img = np.asarray(Image.open(path).convert("RGB"))
        h.update(np.ascontiguousarray(img).tobytes()); h.update(str(img.shape).encode())
    return h.hexdigest()


def buildings_under(table, bbox):
    """Buildings of a building table that the box covers (>= 50% of the building or >= 30% of the box), most covered first."""
    x1, y1, x2, y2 = bbox
    hits = []
    for b in table["buildings"]:
        bx1, by1, bx2, by2 = b["box"]
        inter = max(0, min(x2, bx2) - max(x1, bx1)) * max(0, min(y2, by2) - max(y1, by1))
        if inter <= 0:
            continue
        share_of_building = inter / max(1, (bx2 - bx1) * (by2 - by1))
        share_of_box = inter / max(1, (x2 - x1) * (y2 - y1))
        if share_of_building >= 0.5 or share_of_box >= 0.3:
            hits.append((share_of_box, b))
    return [b for _, b in sorted(hits, key=lambda hit: -hit[0])]


# ---------------------------------------------------------------- requests
def damage_check_body(model, attribute):
    return dict(model=model, messages=[{"role": "user", "content": DAMAGE_CHECK.format(attribute=attribute)}], max_tokens=5,
                temperature=0.0, chat_template_kwargs={"enable_thinking": False})


def build(branch, image, bbox, attribute, other=None, hits=None):
    """(images, text) for FT / FTD1 / FTTAB."""
    if branch == "FTTAB":
        images, text = focal_prompt(image, bbox, attribute, pre_image=other)
        if hits:
            b = hits[0]
            text += (f"\nHelper evidence (an automatic before/after building damage model; it can be wrong): the building "
                     f"under the box is '{b['damage']}' (confidence {b['confidence']:.2f}). Use it unless the images clearly "
                     f"contradict it.")
        return images, text
    images, text = focal_prompt(image, bbox, attribute)
    if branch == "FTD1":
        text += DAMAGE_SCALE
    return images, text


def answer_body(model, images, text, max_tokens=MAX_TOKENS):
    content = [{"type": "image_url", "image_url": {"url": data_url(im)}} for im in images] + [{"type": "text", "text": text}]
    return dict(model=model, messages=[{"role": "user", "content": content}], max_tokens=max_tokens,
                chat_template_kwargs={"enable_thinking": True}, **SAMPLING)


DECLINED = re.compile(r"answer\s*:\s*\**\s*cannot determine", re.I)
