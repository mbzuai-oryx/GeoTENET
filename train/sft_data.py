"""Training records -> chat messages; prompt placeholders become the prompts the agent uses at run time."""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("GEOTENET_BENCHMARK", "openearthagent")    # the adapters are trained on the OpenEarthAgent tools
from geotenet.agent.agent_prompts import EXECUTOR_PROMPT, PLANNER_PROMPT, REPLANNER_PROMPT  # noqa: E402

SYSTEM_PROMPT_BY_PLACEHOLDER = {
    "RS_THINKER_PROMPT": PLANNER_PROMPT,
    "RS_REPLANNER_PROMPT": REPLANNER_PROMPT,
    "RS_EXECUTOR_PROMPT": EXECUTOR_PROMPT,
}
PLACEHOLDER = re.compile(r"^\s*<(" + "|".join(SYSTEM_PROMPT_BY_PLACEHOLDER) + r")>\s*")
CONTEXT_ONLY = "train"     # an assistant message with "train": false is shown but not learned


def strip_field(message):
    """The message as the chat template must see it (no None values, no CONTEXT_ONLY field)."""
    return {k: v for k, v in message.items() if v is not None and k != CONTEXT_ONLY}


def conversation_messages(conversation, idx=None):
    """A {from, value} conversation -> chat messages with the placeholder's prompt as the system message."""
    system = None
    for item in conversation:
        match = PLACEHOLDER.match(item.get("value", "")) if item.get("from") == "human" else None
        if match:
            system = SYSTEM_PROMPT_BY_PLACEHOLDER[match.group(1)]
            break
    if system is None:
        raise ValueError(f"record idx={idx} has no prompt placeholder at the start of a human turn")
    messages = [{"role": "system", "content": system}]
    for item in conversation:
        messages.append({"role": "user" if item["from"] == "human" else "assistant",
                         "content": PLACEHOLDER.sub("", item["value"]).strip()})
    return messages


def record_messages(record):
    """The chat messages of one record (either format)."""
    if record.get("messages"):
        return [strip_field(m) for m in record["messages"]]
    return conversation_messages(record.get("conversation") or [], record.get("idx"))
