"""HTTP client of the resident Qwen server for the TextToBbox worker: router and BaseModel requests."""

import base64
import copy
import hashlib
import ipaddress
from io import BytesIO
import json
import math
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit, urlunsplit
import uuid

import requests
from PIL import Image


MAX_CONTEXT = 32768
MAX_RESPONSE_BYTES = 1024 * 1024
BASE_SETTINGS = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                     min_p=0.0, repetition_penalty=1.0, max_new_tokens=4096,
                     num_beams=1, use_cache=True, presence_penalty=1.5,
                     enable_thinking=False)
# BaseModel keeps the model card's non-thinking sampling above, but every request carries this fixed seed:
# vLLM then samples each request with its own seeded generator, so the same input gives the same answer.
BASE_SEED = 20260920
# The router's requests use this seed (router_serving.letter_request).
ROUTER_SEED = 20260915
PROCESSOR_SIZE_KEYS = {"shortest_edge", "longest_edge"}


def _read(path):
    return json.loads(Path(path).read_text())


def _endpoint(value):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError("resident_base_url must be a loopback HTTP URL")
    if any(ord(c) < 33 for c in value):
        raise ValueError("Invalid resident_base_url")
    parts = urlsplit(value)
    host = parts.hostname
    try:
        address = None if host == "localhost" else ipaddress.ip_address(host)
        mapped = getattr(address, "ipv4_mapped", None)
        loopback = host == "localhost" or (mapped or address).is_loopback
    except ValueError:
        loopback = False
    authority = f"[{host}]" if host and ":" in host else host
    if parts.port is not None:
        authority = f"{authority}:{parts.port}"
    if (parts.scheme not in {"http", "https"} or not loopback
            or parts.username is not None or parts.password is not None
            or parts.query or parts.fragment or parts.path.rstrip("/") not in {"", "/v1"}
            or parts.port == 0 or "%" in parts.netloc or parts.netloc.lower() != authority):
        raise ValueError("resident_base_url must be a loopback origin, optionally /v1")
    # Avoid DNS/proxy routing even for localhost. Redirects are also disabled.
    if host == "localhost":
        authority = "127.0.0.1" + (f":{parts.port}" if parts.port is not None else "")
    return urlunsplit((parts.scheme, authority, "/v1/chat/completions", "", ""))


def _data_url(image):
    with BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _base_image(value):
    if len(value) < 4096:
        try:
            path = Path(value)
            if path.is_file():
                with Image.open(path) as opened:
                    return opened.convert("RGB")
        except OSError:
            pass
    # A local path or strict raw base64, never a remote URL.
    with BytesIO(base64.b64decode(value, validate=True)) as buffer:
        with Image.open(buffer) as opened:
            return opened.convert("RGB")


def _text(value, field):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(v, dict) and v.get("type") == "text"
                                       and isinstance(v.get("text"), str) for v in value):
        return "".join(v["text"] for v in value)
    raise ValueError(f"Invalid response {field}")


def _extract(message):
    """The text of a non-thinking assistant message (BaseModel requests run with thinking off)."""
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ValueError("Invalid assistant message")
    if message.get("tool_calls") or message.get("function_call") or message.get("refusal"):
        raise ValueError("Unexpected tool call or refusal")
    content = _text(message.get("content"), "content")
    reasoning = _text(message.get("reasoning_content"), "reasoning_content")
    other = _text(message.get("reasoning"), "reasoning")
    structured_reasoning = any(message.get(key) is not None for key in ("reasoning_content", "reasoning"))
    if reasoning and other and reasoning != other:
        raise ValueError("Conflicting reasoning fields")
    reasoning = reasoning or other
    result = {"raw_text": content, "text": content}
    if structured_reasoning:
        result["reasoning"] = reasoning
    if "<think>" in content or "</think>" in content:
        result.update(status="error", text="", error="Invalid thinking delimiters")
        return result
    if reasoning:
        result.update(status="error", text="", error="Unexpected reasoning in non-thinking response")
    return result


class SelectorClient:
    def __init__(self, config, timeout=600, session=None):
        from geotenet.tools.detector_router import router_serving

        self.config = copy.deepcopy(config)
        if not isinstance(self.config, dict):
            raise ValueError("Resident configuration must be an object")
        self.timeout = float(timeout)
        if isinstance(timeout, bool) or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self.endpoint = _endpoint(self.config.get("resident_base_url"))
        self.tokenize_endpoint = urlunsplit(urlsplit(self.endpoint)._replace(path="/tokenize"))
        selector = self.config.get("selector")
        if not isinstance(selector, dict) or not isinstance(selector.get("path"), str) or not selector["path"]:
            raise ValueError("selector.path must identify the local unadapted checkpoint")
        self.model = self.config.get("resident_model")
        if not isinstance(self.model, str) or not self.model or self.model != selector["path"]:
            raise ValueError("resident_model must equal selector.path; served adapter aliases are forbidden")
        path = Path(self.model)
        if not path.is_absolute() or not path.is_dir() or (path / "adapter_config.json").exists():
            raise ValueError("resident_model must be a local unadapted base checkpoint")
        # The router is served by vLLM as a named LoRA (router_lora) and is used for router packets only; BaseModel
        # requests always use the base model.
        alias = self.config.get("router_lora")
        adapter = selector.get("adapter")
        if not isinstance(alias, str) or not alias or alias == self.model or not isinstance(adapter, dict):
            raise ValueError("router_lora requires an alias and selector.adapter")
        if set(adapter) != {"path", "model_sha256", "config_sha256", "rank"} or type(adapter["rank"]) is not int:
            raise ValueError("Invalid selector adapter contract")
        for name, key in (("adapter_model.safetensors", "model_sha256"), ("adapter_config.json", "config_sha256")):
            file = Path(adapter["path"]) / name
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != adapter[key]:
                raise ValueError("Selector adapter checksum mismatch: " + name)
        self.selector_model = alias
        for scope in (self.config, selector):
            keys = ("adapter", "adapter_path", "lora_path", "lora_modules", "lora_request")
            if any(scope.get(key) for key in keys if not (scope is selector and key == "adapter")):
                raise ValueError("Resident selector/BaseModel cannot use adapters")
        model_config = _read(path / "config.json")
        if (model_config.get("model_type") != "qwen3_5" or model_config.get("language_model_only", False)
                or not isinstance(model_config.get("vision_config"), dict)
                or model_config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]
                or model_config.get("quantization_config")):
            raise ValueError("Resident client requires an unadapted multimodal qwen3_5 checkpoint")
        self.base_size = _read(path / "preprocessor_config.json").get("size")
        if (not isinstance(self.base_size, dict) or set(self.base_size) != PROCESSOR_SIZE_KEYS
                or any(type(v) is not int or v <= 0 for v in self.base_size.values())
                or self.base_size["shortest_edge"] > self.base_size["longest_edge"]):
            raise ValueError("Invalid checkpoint image processor size")
        self.serving = router_serving
        self._owned = session is None
        self.session = requests.Session() if session is None else session
        if self._owned:
            self.session.trust_env = False
        self._closed = False
        self._lock = threading.RLock()

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                if self._owned:
                    self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _request(self, packet, result):
        if not isinstance(packet, dict):
            raise ValueError("Packet must be an object")
        if packet.get("kind") != "basemodel":
            result.update(role="selector", seed=ROUTER_SEED)
            messages, allowed, _ = self.serving.router_messages(packet)
            result.update(packet_fingerprint=packet["fingerprint"], allowed_letters=allowed,
                          generation=dict(max_new_tokens=1, enable_thinking=False, temperature=0.0,
                                          top_logprobs=self.serving.TOP_LOGPROBS))
            return self.serving.letter_request(self.selector_model, messages, ROUTER_SEED)
        result.update(role="basemodel", generation=dict(BASE_SETTINGS), seed=BASE_SEED)
        if (set(packet) != {"kind", "image", "query"}
                or any(not isinstance(packet[k], str) or not packet[k].strip() for k in ("image", "query"))):
            raise ValueError("Invalid BaseModel packet: image and query strings required")
        with _base_image(packet["image"]) as image:
            messages = [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": _data_url(image)}},
                {"type": "text", "text": packet["query"]}]}]
        generation = dict(BASE_SETTINGS)
        request = {"model": self.model, "messages": messages, "stream": False, "n": 1,
                   "max_tokens": generation["max_new_tokens"], "frequency_penalty": 0.0,
                   "chat_template_kwargs": {"enable_thinking": generation["enable_thinking"]},
                   "add_generation_prompt": True, "truncate_prompt_tokens": None,
                   "add_special_tokens": False, "continue_final_message": False,
                   "mm_processor_kwargs": {"size": dict(self.base_size)}}
        for key in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty"):
            request[key] = generation[key]
        request["seed"] = BASE_SEED
        return request

    def _post_json(self, endpoint, request, result, started, status_key="http_status"):
        remaining = self.timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Resident request preparation exceeded timeout")
        response = self.session.post(endpoint, json=request, timeout=remaining,
                                     allow_redirects=False, stream=True,
                                     proxies={"http": "", "https": ""})
        try:
            if time.monotonic() - started >= self.timeout:
                raise TimeoutError("Resident response exceeded timeout")
            result[status_key] = response.status_code
            if response.status_code != 200:
                raise ValueError(f"Resident HTTP status {response.status_code}")
            data = bytearray()
            for block in response.iter_content(chunk_size=8192):
                if time.monotonic() - started >= self.timeout:
                    raise TimeoutError("Resident response exceeded timeout")
                data.extend(block)
                if len(data) > MAX_RESPONSE_BYTES:
                    raise ValueError("Oversized resident response")
            body = json.loads(data)
            if time.monotonic() - started >= self.timeout:
                raise TimeoutError("Resident response exceeded timeout")
            return body
        finally:
            response.close()

    def _preflight(self, request, result, started):
        # TokenizeChatRequest has no truncation field; its tokenization parameters
        # use max_total_tokens=None. Do not pass generation/sampling parameters.
        fields = ("model", "messages", "add_generation_prompt", "add_special_tokens",
                  "continue_final_message", "chat_template_kwargs", "mm_processor_kwargs")
        body = self._post_json(self.tokenize_endpoint, {k: request[k] for k in fields},
                               result, started, "preflight_http_status")
        if (not isinstance(body, dict) or body.get("error")
                or type(body.get("count")) is not int or body["count"] <= 0):
            raise ValueError("Invalid tokenize count; preflight failed closed")
        count = body["count"]
        if "tokens" in body and (not isinstance(body["tokens"], list) or len(body["tokens"]) != count
                or any(type(token) is not int or token < 0 for token in body["tokens"])):
            raise ValueError("Invalid tokenize tokens/count consistency")
        limit = MAX_CONTEXT
        if "max_model_len" in body:
            if type(body["max_model_len"]) is not int or body["max_model_len"] <= 0:
                raise ValueError("Invalid tokenize max_model_len")
            result["preflight_max_model_len"] = body["max_model_len"]
            limit = min(limit, body["max_model_len"])
        result.update(preflight_input_tokens=count, input_tokens=count)
        if count + request["max_tokens"] > limit:
            raise ValueError(f"Context budget exceeded in preflight: {count}+{request['max_tokens']}>{limit}; "
                             "truncation is forbidden")

    def _decode(self, body, request, result):
        if not isinstance(body, dict) or body.get("error"):
            raise ValueError(f"Invalid completion response: {body.get('error') if isinstance(body, dict) else 'not an object'}")
        if body.get("model") != request["model"]:
            raise ValueError("Response model differs from requested resident model")
        choices = body.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("Expected exactly one completion choice")
        choice = choices[0]
        if choice.get("index") != 0 or choice.get("finish_reason") not in {"stop", "length"}:
            raise ValueError("Invalid completion index or finish_reason")
        usage = body.get("usage")
        if (not isinstance(usage, dict) or any(type(usage.get(k)) is not int or usage[k] < 0
                for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
                or usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]):
            raise ValueError("Invalid completion usage")
        result.update(usage=copy.deepcopy(usage), input_tokens=usage["prompt_tokens"],
                      output_tokens=usage["completion_tokens"], finish_reason=choice["finish_reason"])
        if "preflight_input_tokens" in result and usage["prompt_tokens"] != result["preflight_input_tokens"]:
            raise ValueError("Completion prompt_tokens differs from tokenize preflight count")
        if usage["prompt_tokens"] + request["max_tokens"] > MAX_CONTEXT:
            raise ValueError("Context budget exceeded; truncation is forbidden")
        if usage["completion_tokens"] > request["max_tokens"]:
            raise ValueError("Completion exceeded requested token budget")
        if "allowed_letters" in result:  # router requests: one token, read from its top log-probabilities
            content = (choice.get("logprobs") or {}).get("content") or []
            if len(content) != 1 or not isinstance(content[0], dict):
                raise ValueError("Expected the log-probabilities of one answer token")
            top = [dict(token=item.get("token"), logprob=item.get("logprob")) for item in content[0].get("top_logprobs") or []]
            letter, probabilities = self.serving.choose(top, result["allowed_letters"])
            result.update(status="ok", truncated=False, text=letter, raw_text=content[0].get("token") or "",
                          letter_probabilities=probabilities, top_logprobs=top)
            return
        truncated = choice["finish_reason"] == "length"
        result.update(status="truncated" if truncated else "ok", truncated=truncated)
        result.update(_extract(choice.get("message")))
        if result["status"] == "ok" and not result["text"].strip():
            result.update(status="error", error="Empty completion content")

    def __call__(self, packet_or_path):
        started = time.monotonic()
        result = dict(id=uuid.uuid4().hex, status="error", text="", raw_text="",
                      input_tokens=0, output_tokens=0, resident_model=self.model,
                      model_requested=self.model, usage={})
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("SelectorClient is closed")
                packet = copy.deepcopy(packet_or_path) if isinstance(packet_or_path, dict) else _read(packet_or_path)
                request = self._request(packet, result)
                result["model_requested"] = request["model"]
                self._preflight(request, result, started)
                self._decode(self._post_json(self.endpoint, request, result, started), request, result)
        except Exception as exc:
            result.update(status="error", text="", error=f"{type(exc).__name__}: {exc}")
        finally:
            result["elapsed_seconds"] = time.monotonic() - started
        return result
