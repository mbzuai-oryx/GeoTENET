"""Client of one GeoTENET LoRA (planner or executor) on the vLLM server: one deterministic request per turn."""
import copy
import hashlib
import json
import logging
import time
from pathlib import Path

from openai import OpenAI

logger = logging.getLogger(__name__)

SEED = 20260920
MAX_TOKENS = 32768
REQUEST_TIMEOUT = 3600.0
RETRIES = 3
# A reply cut at the token limit is requested once more with a doubled limit (at most LENGTH_RETRY_CAP). The finish
# reason and the retry are recorded in the returned message under private keys, which are removed before the message
# is sent to the server again.
LENGTH_RETRY_CAP = 65536
PRIVATE_PREFIX = "_client_"
FINISH_KEY = PRIVATE_PREFIX + "finish_reason"
LENGTH_RETRY_KEY = PRIVATE_PREFIX + "length_retry"


def _public(message):
    """A message without this client's private keys."""
    if not isinstance(message, dict):
        return message
    return {key: value for key, value in message.items() if not str(key).startswith(PRIVATE_PREFIX)}


def _message_dict(message):
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    if isinstance(message, dict):
        return copy.deepcopy(message)
    return {"role": "assistant", "content": getattr(message, "content", None),
            "tool_calls": getattr(message, "tool_calls", None)}


def _reply_text(message, message_data):
    """The reply's text: its content, else its reasoning."""
    if message_data.get("content"):
        return message_data["content"]
    for key in ("reasoning_content", "reasoning", "analysis"):
        value = message_data.get(key)
        if value is None:
            value = getattr(message, key, None)
        if value:
            return value.strip() if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return ""


class QwenClient:
    """Greedy decoding with a fixed seed. The planner thinks (reasoning effort medium), the executor does not."""

    def __init__(self, role, base_url, request_log=None):
        if role not in ("planner", "executor"):
            raise ValueError(f"unknown role {role!r}")
        self.role = role
        self.base_url = base_url.rstrip("/")
        self.request_log = Path(request_log) if request_log else None
        if self.request_log:
            self.request_log.parent.mkdir(parents=True, exist_ok=True)
        self.client = OpenAI(api_key="EMPTY", base_url=self.base_url, timeout=REQUEST_TIMEOUT)

    def _request(self, messages, max_tokens):
        thinking = self.role == "planner"
        request = dict(model=self.role, messages=messages, max_tokens=max_tokens, temperature=0.0, top_p=1.0,
                       presence_penalty=0.0,
                       extra_body=dict(top_k=-1, min_p=0.0, repetition_penalty=1.0,
                                       chat_template_kwargs=dict(enable_thinking=thinking, preserve_thinking=True,
                                                                 reasoning_effort="medium" if thinking else "none")),
                       timeout=REQUEST_TIMEOUT, frequency_penalty=0.0, seed=SEED)
        if self.request_log:
            settings = {k: v for k, v in request.items() if k not in {"messages", "timeout"}}
            event = {"role": self.role, "settings": settings,
                     "messages_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()}
            with self.request_log.open("a") as stream:
                stream.write(json.dumps(event) + "\n")
        return self.client.chat.completions.create(**request)

    def generate(self, conversation, system_prompt):
        """One turn: (the assistant message as received, with its finish reason, and the reply's text)."""
        messages = [_public(message) for message in copy.deepcopy(conversation)]
        if not (messages and messages[0].get("role") == "system"):
            messages = [{"role": "system", "content": system_prompt}, *messages]
        last_error = None
        for attempt in range(RETRIES):
            try:
                response = self._request(messages, MAX_TOKENS)
                finish = getattr(response.choices[0], "finish_reason", None)
                length_retry = None
                if finish == "length" and MAX_TOKENS < LENGTH_RETRY_CAP:
                    larger = min(2 * MAX_TOKENS, LENGTH_RETRY_CAP)
                    logger.warning("Reply cut at the token limit (%d); asking once more with %d tokens", MAX_TOKENS, larger)
                    response = self._request(messages, larger)
                    length_retry = dict(first_limit=MAX_TOKENS, second_limit=larger,
                                        second_finish=getattr(response.choices[0], "finish_reason", None))
                    finish = length_retry["second_finish"]
                message = response.choices[0].message
                message_data = _message_dict(message)
                message_data["role"] = "assistant"
                text = _reply_text(message, message_data)
                message_data[FINISH_KEY] = finish
                if length_retry:
                    message_data[LENGTH_RETRY_KEY] = length_retry
                return message_data, text
            except Exception as error:
                last_error = error
                logger.error("Qwen request failed (%d/%d): %s", attempt + 1, RETRIES, error)
                if attempt + 1 < RETRIES:
                    time.sleep(attempt + 1)
        raise RuntimeError(f"Qwen request failed after {RETRIES} attempts: {last_error}")
