"""The tool calls that ran in a stored record, for the scorers (standard library only: the benchmark scorers load this
file by its path, in their own environments).

When the reviewer runs another call instead of the executor's (E1 after a failed or empty call, E2 for a repeated
call, E5 after a code check of the call), the round's tool_cfg keeps the executor's call and its tool_response the
result of the call that ran: this is what the executor and the reviewer are shown, and it is left as it is. The
record's call_log lists every call with its own outcome. executed_view() returns the record with tool_cfg /
tool_response holding one entry per call that ran, each with its own result:

- a call the reviewer replaced after it ran (E1, E5) is kept, with its own outcome, before the call that replaced it;
- a call replaced before it ran (E2) is left out;
- the round's call is the call that ran, with the round's result.

model_response gets an empty turn for every added call, so the counts that compare it with tool_cfg stay as they
are. Records written before call_log existed are rebuilt from the reviewer's events (each re-execute decision that
was applied); their replaced calls keep only the status and the text the event recorded.
"""
import copy
import re

REPLACING = ("E1", "E2", "E5")
_STATUS = re.compile(r"\) returned (error \(in text\)|error (\d+)|empty|ok)")


def _code(status):
    """A tool error code for a logged status ('ok', 'empty', 'error N', 'error (in text)')."""
    m = re.match(r"error (\d+)$", status or "")
    if m:
        return int(m.group(1))
    return {"ok": 0, "error (in text)": 0, "empty": 4}.get(status, 1)


def replacements(result):
    """{round: [(call, response), ...]} of the calls that ran before the reviewer replaced them, and {round: call} of
    the call that ran in each round where the reviewer replaced the executor's call."""
    before, ran = {}, {}
    if "call_log" in result:
        log = result.get("call_log") or []
        rounds = {e.get("round") for e in log if e.get("replaced_by")}
        for e in log:
            r = e.get("round")
            if r not in rounds:
                continue
            call = [{"API_name": e.get("name"), "API_params": copy.deepcopy(e.get("arguments") or {})}]
            if e.get("slot"):
                ran[r] = call
            elif e.get("ran"):
                code = e.get("error_code")
                before.setdefault(r, []).append((call, dict(text=e.get("result") or "",
                                                            error_code=_code(e.get("status")) if code is None else code)))
        return before, ran
    cfgs = result.get("tool_cfg") or []
    for e in (result.get("recovery") or {}).get("events") or []:
        decision = e.get("decision") if isinstance(e.get("decision"), dict) else {}
        r = e.get("round")
        if (e.get("kind") not in REPLACING or decision.get("decision") != "re-execute" or not e.get("applied")
                or not isinstance(r, int) or not 0 < r <= len(cfgs) or not cfgs[r - 1]):
            continue
        replaced = ran.get(r) or cfgs[r - 1]
        if e["kind"] != "E2":           # E1 / E5: the replaced call ran
            event = str(e.get("event") or "")
            m = _STATUS.search(event)
            status = (m.group(1) if m else "error")
            text = event.split(f"returned {status}", 1)[-1].lstrip(":, ") if m else event
            before.setdefault(r, []).append((copy.deepcopy(replaced), dict(text=text, error_code=_code(status))))
        call = decision.get("call") or {}
        ran[r] = [{"API_name": call.get("name"), "API_params": copy.deepcopy(call.get("arguments") or {})}]
    return before, ran


def executed_view(result):
    """The record (a stored result dict) with one tool_cfg / tool_response entry per call that ran; unchanged when the
    reviewer replaced no call."""
    before, ran = replacements(result)
    if not ran:
        return result
    cfgs, responses = result.get("tool_cfg") or [], result.get("tool_response") or []
    turns = result.get("model_response") or []
    new_cfg, new_resp, new_turns = [], [], []
    for i, cfg in enumerate(cfgs):
        for call, response in before.get(i + 1, []):
            new_cfg.append(call)
            new_resp.append(response)
            new_turns.append("")
        new_cfg.append(ran.get(i + 1, cfg))
        if i < len(responses):
            new_resp.append(responses[i])
        if i < len(turns):
            new_turns.append(turns[i])
    new_resp += responses[len(cfgs):]
    new_turns += turns[len(cfgs):]
    return dict(result, tool_cfg=new_cfg, tool_response=new_resp, model_response=new_turns)
