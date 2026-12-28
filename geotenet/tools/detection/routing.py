"""TextToBbox detector router: run the candidate detectors of a request, then let the router adapter pick one set."""

import ast
from concurrent.futures import ThreadPoolExecutor
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import uuid

from PIL import Image

from geotenet.tools.detector_router import protocol


VERSION = 1
SAM_FULL = protocol.SAM_FULL
THRESHOLDS = ("box_threshold", "text_threshold")
ARGUMENTS = {"image", "text", "top1", "box_threshold", "text_threshold"}
BOX_DEFAULTS = {"lae": .25, "swint": .3, SAM_FULL: .5}
# Detector processes are started with PR_SET_PDEATHSIG (detector_process.bind_parent), which Linux ties to the THREAD
# that starts them: a process started in a short-lived thread is killed when that thread exits. Every detector call
# therefore runs on this long-lived pool (a per-request pool would kill the processes after each request, and a call
# made seconds later could hit one still shutting down: BrokenPipeError).
_DETECTOR_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="detector")


def _on_detector_thread(function, *args):
    """function(*args) on the long-lived detector pool (inline when already on it) and its result."""
    if threading.current_thread().name.startswith("detector"):
        return function(*args)
    return _DETECTOR_POOL.submit(function, *args).result()


# ---------------------------------------------------------------------------------------------- request checks

def valid_threshold(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and 0 <= value <= 1)


def validate_request(params):
    if not isinstance(params, dict):
        return {"text": "Arguments must be a JSON object", "error_code": 2}
    for key in ("image", "text"):
        if not isinstance(params.get(key), str) or not params[key].strip():
            return {"text": "Missing or invalid parameter: " + key, "error_code": 2}
    if "top1" in params and not isinstance(params["top1"], bool):
        return {"text": "top1 must be a boolean", "error_code": 2}
    for key in ("box_threshold", "text_threshold"):
        if key in params and not valid_threshold(params[key]):
            return {"text": key + " must be a finite number between 0 and 1", "error_code": 2}
    if not os.path.isfile(params["image"]):
        return {"text": "Image not found", "error_code": 3}
    return None


# ---------------------------------------------------------------------------------------------- detector text formats

_LAE_LINE = re.compile(
    r"^\(\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\)"
    r",\s*.+,\s*score\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$"
)
_SWIN_LINE = re.compile(
    r"^\(\s*[+-]?\d+\s*,\s*[+-]?\d+\s*,\s*[+-]?\d+\s*,\s*[+-]?\d+\s*\)"
    r",\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$"
)


def validate_swin_response(response):
    if (not isinstance(response, dict) or type(response.get("error_code")) is not int
            or not isinstance(response.get("text"), str)):
        raise ValueError("Malformed Swin-T response envelope")
    if response["error_code"] == 0:
        lines = response["text"].splitlines()
        if not lines:
            raise ValueError("Swin-T reported success without detections")
        for line in lines:
            match = _SWIN_LINE.fullmatch(line.strip())
            if match is None or not valid_threshold(float(match.group(1))):
                raise ValueError("Malformed Swin-T detection row")
    return response


def adapt_lae_response(response):
    if (not isinstance(response, dict) or type(response.get("error_code")) is not int
            or not isinstance(response.get("text"), str)):
        raise ValueError("Malformed ObjectDetection response envelope")
    if response["error_code"] != 0:
        return copy.deepcopy(response)
    lines = response["text"].splitlines()
    if not lines:
        raise ValueError("ObjectDetection reported success without detections")
    formatted = []
    for line in lines:
        match = _LAE_LINE.fullmatch(line.strip())
        if match is None:
            raise ValueError("Malformed ObjectDetection detection row")
        x1, y1, x2, y2 = map(int, match.groups()[:4])
        score = float(match.group(5))
        if not valid_threshold(score):
            raise ValueError("Invalid ObjectDetection confidence")
        # Do not clip, sort, deduplicate, or rescale the worker's boxes.
        formatted.append(f"({x1},{y1},{x2},{y2}), {round(score, 2)}")
    return {"text": "\n".join(formatted), "error_code": 0}


# ---------------------------------------------------------------------------------------------- candidates

def _diagnostic(value):
    return json.loads(json.dumps(value, default=repr), parse_constant=str)


def _arguments(params, name, model):
    arguments = copy.deepcopy(params)
    arguments.setdefault("top1", False)
    settings = model.get("settings", {})
    if not isinstance(settings, dict):
        raise ValueError("Model settings must be a JSON object")
    for key in ("box_threshold", "text_threshold"):
        if key in settings:
            arguments.setdefault(key, settings[key])
    if name in BOX_DEFAULTS:
        arguments.setdefault("box_threshold", BOX_DEFAULTS[name])
    if name == "swint":
        arguments.setdefault("text_threshold", .25)
    return arguments


def _check_arguments(arguments, name):
    for key in ("box_threshold", "text_threshold"):
        if key in arguments and not valid_threshold(arguments[key]):
            raise ValueError(f"Invalid configured {key}")
    if "text_threshold" in arguments and name != "swint":
        raise ValueError(f"{name} does not support text_threshold")
    if name == "rexomni" and (arguments["top1"] or "box_threshold" in arguments):
        raise ValueError("rexomni does not support thresholds or confidence-ranked top1")


def _native_boxes(raw, name):
    (adapt_lae_response if name == "lae" else validate_swin_response)(raw)
    boxes = []
    for line in raw["text"].splitlines():
        coordinates, suffix = line.strip().split("),", 1)
        box = dict(bbox=list(ast.literal_eval(coordinates + ")")))
        if name == "lae":
            label, score = suffix.rsplit(",", 1)
            box.update(label=label.strip(), score=float(score.strip().removeprefix("score").strip()))
        else:
            box["score"] = float(suffix.strip())
        boxes.append(box)
    return boxes


def _box_text(boxes, name, top1):
    # The TextToBbox text format (integer boxes); the native boxes used by the router, the response and the cache are kept.
    lines = []
    for box in boxes:
        coordinates = list(map(int, box["bbox"]))
        if coordinates[0] >= coordinates[2] or coordinates[1] >= coordinates[3]:
            raise ValueError("Box collapses in legacy integer coordinates")
        score = box.get("score")
        if score is not None and not valid_threshold(score):
            raise ValueError("Invalid native confidence")
        if top1 and score is None and name != "rscovlm":  # RSCoVLM's top1 is its one-target reply
            raise ValueError("top1 requires native confidence")
        suffix = "confidence unavailable" if score is None else str(score)
        row = "(" + ",".join(map(str, coordinates)) + "), "
        lines.append(row + ("object, score " + suffix if name == "lae" else suffix))
    text = "\n".join(lines)
    if name == "lae":
        text = adapt_lae_response(dict(error_code=0, text=text))["text"]
    return text


def _prediction(raw, name, size, top1):
    if isinstance(raw, str):
        # Only existing native grammars can turn a string into a prediction.
        raw = {"error_code": 0, "text": raw}
    if (not isinstance(raw, dict) or type(raw.get("error_code")) is not int
            or not isinstance(raw.get("text"), str)):
        raise ValueError("Malformed detector response envelope")
    if (raw.get("status") not in (None, "ok", "empty") or raw.get("error")
            or raw.get("success") is False or raw.get("truncated")
            or raw.get("finish_reason") == "length" or raw.get("parse_errors")
            or raw.get("invalid_boxes")):
        raise ValueError("Detector reported an infrastructure, parsing or generation error")
    if raw["error_code"] not in (0, 4):
        raise ValueError(f"Detector error {raw['error_code']}: {raw['text']}")
    if "boxes" not in raw and raw["error_code"] == 0 and name in {"lae", "swint"}:
        raw = dict(raw, boxes=_native_boxes(raw, name))
    boxes = raw.get("boxes")
    protocol.validate_boxes(boxes, size, top1)
    if raw.get("invalid_boxes"):
        raise ValueError("Invalid native boxes")
    if boxes:
        if raw["error_code"] != 0 or raw.get("valid_empty") or raw.get("status") == "empty":
            raise ValueError("Nonempty boxes contradict the detector status")
        if name == "rexomni" and any(box.get("score") is not None for box in boxes):
            raise ValueError("Rex-Omni confidence must remain unavailable")
        return dict(error_code=0, text=_box_text(boxes, name, top1), boxes=copy.deepcopy(boxes))
    if "valid_empty" in raw and raw["valid_empty"] is not True:
        raise ValueError("Empty boxes contradict the valid_empty marker")
    if raw["error_code"] != 4 and raw.get("valid_empty") is not True:
        raise ValueError("Empty success requires an explicit valid_empty marker")
    return dict(error_code=4, text="no detections found", boxes=[], valid_empty=True)


def _atomic_write(path, value):
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(protocol.canonical(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _unchanged(source):
    if protocol.sha(source["path"]) != source["sha256"]:
        raise ValueError("Image content changed during routing")


def _candidate(name, params, model, source, cache_root, detector_call, result):
    result["arguments"] = _arguments(params, name, model)
    result["model_fingerprint"] = protocol.digest(model)
    _check_arguments(result["arguments"], name)
    identity = dict(version=VERSION, backend=name, image_sha256=source["sha256"],
                    pixel_sha256=source["pixel_sha256"],
                    arguments={k: v for k, v in result["arguments"].items() if k != "image"},
                    model_fingerprint=result["model_fingerprint"])
    key = protocol.digest(identity)
    directory = cache_root / name
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (key + ".json")
    result.update(cache_key=key, cache_path=str(path))
    size = source["width"], source["height"]
    # Hold a per-key OS lock across both inference and atomic publication. Locks
    # are never unlinked: other processes may already be waiting on the inode.
    with path.with_suffix(".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _unchanged(source)
        if path.exists():
            try:
                cached = protocol.read(path)
                if (set(cached) != {"identity", "boxes", "boxes_sha256"}
                        or cached["identity"] != identity
                        or cached["boxes_sha256"] != protocol.digest(cached["boxes"])):
                    raise ValueError("Candidate cache identity/integrity mismatch")
                boxes = cached["boxes"]
                prediction = _prediction(dict(error_code=0 if boxes else 4, text="", boxes=boxes),
                                         name, size, result["arguments"]["top1"])
                result["cache_hit"] = True
                return prediction
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                result["cache_read_error"] = f"{type(exc).__name__}: {exc}"
        result["invoked"] = True
        if model.get("backend") == "rscovlm_http":
            from geotenet.tools.detector_router import rscovlm_detector
            arguments = result["arguments"]
            endpoint = model["endpoint"]
            if endpoint.startswith("env:"):  # the job starts the RSCoVLM server and exports its address
                endpoint = os.environ[endpoint[len("env:"):]]
            raw = rscovlm_detector.predict(endpoint, model["served_model"], arguments["image"],
                                           arguments["text"], arguments["top1"], timeout=model.get("timeout", 180))
        else:
            raw = detector_call(name, copy.deepcopy(result["arguments"]))
        result["raw_prediction"] = _diagnostic(raw)
        prediction = _prediction(raw, name, size, result["arguments"]["top1"])
        _unchanged(source)
        boxes = prediction["boxes"]
        _atomic_write(path, dict(identity=identity, boxes=boxes, boxes_sha256=protocol.digest(boxes)))
        return prediction


# ---------------------------------------------------------------------------------------------- router

def _select(case, predictions, names, root, selector_call, event):
    """The router sees the detectors that answered and answers one letter. Two attempts; then the answering detector
    ranked first on the router's validation data. Returns (model, reason); model is "none" when the router answers
    that no requested object is present, None when every detector failed."""
    from geotenet.tools.detector_router import router_serving as serving

    available = [name for name in names if name in predictions]
    if not available:
        return None, "every_detector_failed"
    arguments, image = case["arguments"], case["images"][0]
    answering = {name: predictions[name] for name in available}
    packet = serving.make_packet(arguments["text"], arguments["top1"], image, answering)
    mapping = dict(serving.presentation.SLOTS)
    allowed = [letter for letter, model in serving.presentation.SLOTS
               if model == "none" or (model in answering and answering[model]["boxes"])]
    directory = root / "selector_requests" / event["request_id"]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "request.json"
    _atomic_write(path, packet)
    event.update(selector_packet=str(path), selector_allowed=allowed,
                 selector_mapping={letter: mapping[letter] for letter in allowed})
    for attempt in range(2):
        record = dict(attempt=attempt + 1, status="pending")
        event["selector_attempts"].append(record)
        started = time.monotonic()
        try:
            generation = selector_call(str(path))
            record["generation"] = _diagnostic(generation)
            if not isinstance(generation, dict) or generation.get("status") != "ok":
                record["status"] = "generation_error"
                continue
            letter = generation.get("text")
            if letter not in allowed:
                record.update(status="invalid_choice", choice=letter)
                continue
            record.update(status="selected", choice=letter)
            event.update(selected_label=letter, letter_probabilities=generation.get("letter_probabilities"))
            return mapping[letter], "router_choice" if attempt == 0 else "router_choice_after_retry"
        except Exception as exc:
            record.update(status="error", error=f"{type(exc).__name__}: {exc}")
        finally:
            record["elapsed_seconds"] = time.monotonic() - started
    return next(model for model in serving.FALLBACK_ORDER if model in available), "router_failed_fallback_order"


def execute(params, config, detector_call, selector_call):
    """Run every candidate once (or read it from the cache), then let the router pick one set.

    All backend results, effective arguments, errors, cache provenance and router generations are in the event.
    selected_by is 'router', 'fallback_order' or None; failed candidates never become [].
    """
    from geotenet.tools.detector_router import router_serving

    started = time.monotonic()
    event = dict(version=VERSION, request_id=uuid.uuid4().hex, request=_diagnostic(params),
                 backend_results={}, backend_invocations=0, selector_attempts=[],
                 selected_model=None, selected_backend=None, selected_by=None, selected_label=None,
                 fallback_used=False, fallback_reason=None, routing_reason="invalid_request")
    response = None
    try:
        config = copy.deepcopy(config)
        event["policy_fingerprint"] = protocol.digest(config)
        event["selector_id"] = config["selector"]["id"]
        arguments = copy.deepcopy(params)
        if isinstance(arguments, dict) and isinstance(arguments.get("image"), str) and arguments["image"].strip():
            image = Path(arguments["image"])
            if not image.is_absolute():
                image = Path(config.get("image_dir", ".")) / image
            arguments["image"] = str(image.resolve())
        response = validate_request(arguments)
        if response is not None:
            return response, _finish(event, response, started)
        unknown = set(arguments) - ARGUMENTS
        if unknown:
            response = dict(error_code=2, text=f"Unknown TextToBbox arguments: {sorted(unknown)}")
            return response, _finish(event, response, started)
        # Each detector keeps the threshold the router's training candidates were made with.
        ignored = {key: arguments.pop(key) for key in THRESHOLDS if key in arguments}
        if ignored:
            event["ignored_arguments"] = ignored
        image = Path(arguments["image"])
        allowed = config.get("allowed_roots")
        if allowed is not None:
            if not isinstance(allowed, list) or not any(image.is_relative_to(Path(p).resolve()) for p in allowed):
                response = dict(error_code=3, text="Image is outside allowed_roots")
                return response, _finish(event, response, started)
        root = Path(config["artifact_root"]).resolve()
        cache_root = Path(config.get("candidate_cache_root", root / "candidate_cache")).resolve()
        models = config["models"]
        if not isinstance(models, dict):
            raise ValueError("models must be keyed by protocol backend name")
        arguments.setdefault("top1", False)
        source = dict(path=str(image), sha256=protocol.sha(image))
        with Image.open(image) as opened:
            rgb = opened.convert("RGB")
            source.update(width=rgb.width, height=rgb.height,
                          pixel_sha256=hashlib.sha256(
                              protocol.canonical([rgb.width, rgb.height, "RGB"]).encode() + rgb.tobytes()).hexdigest())
        _unchanged(source)
        request_hash = protocol.digest(dict(image_sha256=source["sha256"],
                                            arguments={k: v for k, v in arguments.items() if k != "image"}))
        seed = config.get("seed", protocol.SEED)
        case = dict(arguments=arguments, images=[source])
        names = router_serving.candidates(arguments["top1"], image)
        event.update(effective_request=copy.deepcopy(arguments), request_sha256=request_hash,
                     image=source, seed=seed, candidate_models=names,
                     candidate_order=list(names), routing_reason="candidate_generation")
        predictions = {}

        def run_candidate(name):
            tick = time.monotonic()
            result = event["backend_results"][name]
            try:
                model = models.get(name)
                if not isinstance(model, dict):
                    raise ValueError(f"Missing model configuration: {name}")
                prediction = _candidate(name, arguments, model, source, cache_root, detector_call, result)
                predictions[name] = prediction
                result.update(status="empty" if not prediction["boxes"] else "ok", prediction=prediction)
            except Exception as exc:
                result.update(error=f"{type(exc).__name__}: {exc}")
            finally:
                result["elapsed_seconds"] = time.monotonic() - tick

        for name in names:
            event["backend_results"][name] = dict(status="error", cache_hit=False, invoked=False,
                                                  arguments=copy.deepcopy(arguments))
        if len(names) > 1 and not threading.current_thread().name.startswith("detector"):
            # Each detector runs in its own process (router_worker.DetectorProcesses), so the candidates can run at
            # the same time; results do not depend on the order.
            list(_DETECTOR_POOL.map(run_candidate, names))
        else:
            for name in names:
                _on_detector_thread(run_candidate, name)
        event["backend_invocations"] += sum(int(event["backend_results"][name]["invoked"]) for name in names)
        predictions = {name: predictions[name] for name in names if name in predictions}
        _unchanged(source)
        failed = [name for name in names if name not in predictions]
        event["failed_candidates"] = failed
        selected, reason = _select(case, predictions, names, root, selector_call, event)
        if selected is None:
            response = dict(error_code=1, text="TextToBbox failed: every detector failed (" + "; ".join(
                f"{name}: {event['backend_results'][name].get('error')}" for name in failed) + ")")
        elif selected == "none":  # the router: no requested object is present
            response = dict(error_code=4, text="no detections found", boxes=[], valid_empty=True)
        else:
            response = predictions[selected]
        event.update(selected_by={"router_choice": "router", "router_choice_after_retry": "router",
                                  "router_failed_fallback_order": "fallback_order"}.get(reason),
                     fallback_used=reason == "router_failed_fallback_order")
        _unchanged(source)
        event.update(selected_model=selected, selected_backend=selected, routing_reason=reason)
        if selected is not None and not config.get("_recovery_subcall"):
            response = _recovered(arguments, response, selected, predictions, source, config, detector_call,
                                  selector_call, event)
        return response, _finish(event, response, started)
    except Exception as exc:
        event.update(routing_reason="routing_error", error=f"{type(exc).__name__}: {exc}",
                     selected_model=None, selected_backend=None, selected_by=None, selected_label=None)
        response = dict(error_code=1, text=f"Error in TextToBbox VLM routing: {exc}")
    return response, _finish(event, response, started)


def _recovered(arguments, response, selected, predictions, source, config, detector_call, selector_call, event):
    """Failure recovery (texttobbox_recovery.py: top1 calls, dense or tiny lists)."""
    import texttobbox_recovery as recovery

    sub_config = copy.deepcopy(config)
    sub_config["_recovery_subcall"] = True

    def run_sub(text, top1):
        return execute(dict(image=arguments["image"], text=text, top1=top1), sub_config, detector_call, selector_call)

    def render(entries, model):
        return dict(error_code=0, text=_box_text(entries, model, False), boxes=copy.deepcopy(entries))

    def run_tile(model, window):
        """The detector on one crop of the image (saved once under the artifact root, cached like any candidate)."""
        root = Path(config["artifact_root"]).resolve()
        cache_root = Path(config.get("candidate_cache_root", root / "candidate_cache")).resolve()
        path = root / "tiles" / f"{source['pixel_sha256'][:24]}_{'_'.join(map(str, window))}.png"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(source["path"]) as opened:
                crop = opened.convert("RGB").crop(window)
            temporary = path.with_suffix(f".{os.getpid()}.tmp.png")
            crop.save(temporary)
            os.replace(temporary, path)
        tile = dict(path=str(path), sha256=protocol.sha(path))
        with Image.open(path) as opened:
            rgb = opened.convert("RGB")
            tile.update(width=rgb.width, height=rgb.height, pixel_sha256=hashlib.sha256(
                protocol.canonical([rgb.width, rgb.height, "RGB"]).encode() + rgb.tobytes()).hexdigest())
        result = {}
        prediction = _on_detector_thread(_candidate, model, dict(image=str(path), text=arguments["text"], top1=False),
                                         config["models"][model], tile, cache_root, detector_call, result)
        x0, y0 = window[:2]
        return [dict(copy.deepcopy(b), bbox=[b["bbox"][0] + x0, b["bbox"][1] + y0, b["bbox"][2] + x0, b["bbox"][3] + y0])
                for b in prediction["boxes"]]
    try:
        return recovery.recover(arguments, response, selected, predictions, (source["width"], source["height"]),
                                config, run_sub, render, event, run_tile=run_tile)
    except Exception as exc:  # recovery never breaks the tool: the router's response stands
        event.setdefault("recovery", {})["error"] = f"{type(exc).__name__}: {exc}"
        return response


def _finish(event, response, started):
    event.update(response=copy.deepcopy(response), elapsed_seconds=time.monotonic() - started)
    return _diagnostic(event)
