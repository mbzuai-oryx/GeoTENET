"""Shared parsing helpers for legacy, compact, and native-thinking plans."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Tuple


def split_native_reasoning(text: str) -> Tuple[Optional[str], str]:
    """Return the final native reasoning block and the text after it."""
    value = (text or "").strip()
    if "</think>" not in value:
        return None, value
    prefix, remainder = value.rsplit("</think>", 1)
    if "<think>" not in prefix:
        return None, value
    _before, reasoning = prefix.rsplit("<think>", 1)
    return reasoning.strip(), remainder.strip()


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Parse the first complete JSON object after the final thinking block."""
    _reasoning, value = split_native_reasoning(text)
    decoder = json.JSONDecoder()
    for position, character in enumerate(value):
        if character != "{":
            continue
        try:
            payload, _end = decoder.raw_decode(value[position:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    return None


def extract_planner_payload(text: str) -> Optional[Dict[str, Any]]:
    payload = extract_json_object(text)
    if not isinstance(payload, dict) or not isinstance(payload.get("global_plan"), list):
        return None
    return payload
