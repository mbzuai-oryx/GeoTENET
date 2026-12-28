"""Model inputs and answer reading for the trained detector router, served as it was trained."""

import base64
import io
import math

import numpy as np
from PIL import Image

from . import presentation
from .protocol import digest, sha, validate_boxes

ROUTER_SIZE = {"shortest_edge": 65536, "longest_edge": 1024 * 1024 + 65536}  # the router's training processor size
TOP_LOGPROBS = 20
OVERLAY_PIXELS = 524288  # overlay size used in training and validation
PACKET_VERSION = "detector_router"
MODELS = [model for _, model in presentation.SLOTS if model != "none"]
# When the router call fails twice: the answering detector ranked first by mean utility on the router's own
# validation data (compared on the optical rows where RSCoVLM is a candidate).
FALLBACK_ORDER = ("itc_ovad_lae1m", "rscovlm", "lae", "rexomni", "sam3_self_exemplar_10_50", "swint")


def data_url(image):
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def letter_request(model, messages, seed):
    """One answer token with its top log-probabilities; greedy, thinking off, the training image size."""
    return {"model": model, "messages": messages, "n": 1, "stream": False, "max_tokens": 1, "temperature": 0.0,
            "top_p": 1.0, "top_k": -1, "seed": seed, "logprobs": True, "top_logprobs": TOP_LOGPROBS,
            "chat_template_kwargs": {"enable_thinking": False}, "add_generation_prompt": True,
            "add_special_tokens": False, "continue_final_message": False,
            "mm_processor_kwargs": {"size": dict(ROUTER_SIZE)}}


def choose(top_logprobs, allowed):
    """The allowed letter with the highest log-probability (the training argmax over those letters; ties go to the
    earlier letter) and the softmax over the allowed letters found among the top log-probabilities. A letter outside
    them counts as probability 0; no allowed letter at all is an error."""
    scores = {}
    for item in top_logprobs:
        token = item.get("token") if isinstance(item, dict) else None
        if token in allowed and token not in scores:
            scores[token] = float(item["logprob"])
    if not scores:
        raise ValueError("No allowed letter among the answer token's top log-probabilities")
    top = max(scores.values())
    total = sum(math.exp(value - top) for value in scores.values())
    probabilities = {letter: math.exp(scores[letter] - top) / total for letter in allowed if letter in scores}
    letter = max(scores, key=lambda key: (scores[key], -allowed.index(key)))
    return letter, probabilities


def is_sar(path):
    """Grayscale image (all three channels equal) = SAR. The router left RSCoVLM out on SAR images, labelled from
    source metadata in training; this rule agrees on 594 of 600 sampled SAR and 584 of 600 optical training images."""
    with Image.open(path) as source:
        pixels = np.asarray(source.convert("RGB"))
    return bool(np.array_equal(pixels[..., 0], pixels[..., 1]) and np.array_equal(pixels[..., 1], pixels[..., 2]))


def candidates(top1, image_path):
    """The router's detectors for a request: Rex-Omni only without top1 (it gives no scores), RSCoVLM only on optical
    images."""
    models = ["itc_ovad_lae1m", "lae", "sam3_self_exemplar_10_50", "swint"]
    if not top1:
        models.insert(2, "rexomni")
    if not is_sar(image_path):
        models.append("rscovlm")
    return models


def make_packet(query, top1, image, predictions):
    """predictions: model -> {"boxes": [{"bbox": [x1, y1, x2, y2], ...}]} for the detectors that answered."""
    if set(predictions) - set(MODELS):
        raise ValueError("Unknown router candidate")
    image = {k: image[k] for k in ("path", "sha256", "width", "height")}
    boxes = {model: [list(box["bbox"]) for box in predictions[model]["boxes"]]
             for model in MODELS if model in predictions}
    value = {"version": PACKET_VERSION, "query": query, "top1": top1, "image": image, "candidates": boxes}
    value["fingerprint"] = digest(value)
    check_packet(value)
    return value


def check_packet(packet):
    if set(packet) != {"version", "query", "top1", "image", "candidates", "fingerprint"} or packet["version"] != PACKET_VERSION:
        raise ValueError("Unexpected router packet fields")
    if digest({k: v for k, v in packet.items() if k != "fingerprint"}) != packet["fingerprint"]:
        raise ValueError("Packet fingerprint mismatch")
    if not isinstance(packet["query"], str) or not packet["query"].strip() or type(packet["top1"]) is not bool:
        raise ValueError("Invalid query")
    image = packet["image"]
    if set(image) != {"path", "sha256", "width", "height"} or sha(image["path"]) != image["sha256"]:
        raise ValueError("Source image changed")
    if not packet["candidates"] or set(packet["candidates"]) - set(MODELS):
        raise ValueError("Expected router candidates")
    for boxes in packet["candidates"].values():
        validate_boxes([{"bbox": box} for box in boxes], (image["width"], image["height"]), packet["top1"])


def router_messages(packet):
    """The user message the router was trained on, its selectable letters and their models (G: "none")."""
    check_packet(packet)
    row = {"image": {"path": packet["image"]["path"]}, "query": packet["query"], "top1": packet["top1"],
           "candidates": {model: {"boxes": boxes} for model, boxes in packet["candidates"].items()}}
    images, content, _, selectable, text = presentation.presentation(row, OVERLAY_PIXELS)
    parts = []
    try:
        for title, image in content:
            parts.extend([{"type": "text", "text": title}, {"type": "image_url", "image_url": {"url": data_url(image)}}])
    finally:
        for image in images:
            image.close()
    parts.append({"type": "text", "text": text})
    return [{"role": "user", "content": parts}], selectable, {letter: presentation.MODEL_OF[letter] for letter in selectable}
