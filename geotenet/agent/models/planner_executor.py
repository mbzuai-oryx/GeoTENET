"""The planner and the executor LoRAs, with the reviewer's plan checks before any tool runs."""
import copy
import json
import re

from ..agent_prompts import EXECUTOR_PROMPT, PLANNER_PROMPT, REPLANNER_PROMPT
from ..recovery_agent import EXAMPLES, comparison_note, modality_of, reviewer_images
from ..utils.planner_output import extract_json_object
from .qwen_client import QwenClient

# When a plan cannot be read, the planner is asked again (at most PLAN_FORMAT_ATTEMPTS times) with a note naming the
# format problem (plan_format_note).
PLAN_FORMAT_ATTEMPTS = 2
PLAN_SCHEMA_LINE = '{"thought": "...", "global_plan": [{"step_id": "P1", "instruction": "...", "candidate_tools": ["..."]}]}'


def plan_format_note(raw):
    """Name the format problem of an unreadable plan: empty, valid JSON without a plan, cut off (too long), unbalanced
    brackets (e.g. the final '}' missing), or another JSON error -- followed by the required form."""
    text = str(raw or "").strip()
    head = "Your previous plan could not be read. "
    tail = (" Output the whole plan again as ONE complete JSON object in exactly this form, and nothing else: "
            + PLAN_SCHEMA_LINE)
    if not text:
        return head + "It was empty." + tail
    try:
        json.loads(text)
        return head + 'It was valid JSON, but not an object with a non-empty "global_plan" list.' + tail
    except json.JSONDecodeError as error:
        depth, in_string, escaped = 0, False, False
        for ch in text:
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            elif ch == '"':
                in_string = True
            elif ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
        if in_string or len(text) > 6000:
            return (head + f"It was cut off after {len(text)} characters because it was too long (for example, it listed "
                    "individual files). Do not list files one by one: refer to the input folder or a file-name pattern, "
                    "and keep every instruction short." + tail)
        if depth > 0:
            return (head + f"It is not valid JSON: {depth} opening bracket(s) or brace(s) are never closed -- the final "
                    "'}' of the top-level object is missing." + tail)
        return head + f"It is not valid JSON ({error.msg} at character {error.pos})." + tail


def _context_fields(input_context):
    """The input context block ('- input_modality: single_image' lines) as the replanning payload's dict."""
    fields = {}
    for key, value in re.findall(r"-\s*(\w+):\s*(\S+)", input_context or ""):
        fields[key] = int(value) if value.isdigit() else value
    return fields


def extract_plan_payload(text):
    """The planner's {"thought", "global_plan"} from its reply, even with text around the JSON."""
    payload = extract_json_object(text)
    if isinstance(payload, dict) and isinstance(payload.get("global_plan"), list):
        return {"thought": str(payload.get("thought", "")).strip(), "global_plan": payload["global_plan"]}
    return {"thought": "", "global_plan": []}


def clean_prompt_placeholder(prompt_text):
    """A record's first turn without its system-prompt placeholder (e.g. "<AGENT_PROMPT>")."""
    return re.sub(
        r"^\s*<(?:RS_THINKER_PROMPT|RS_REPLANNER_PROMPT|RS_THINKER_COMPACT_PROMPT|"
        r"RS_REPLANNER_COMPACT_PROMPT|RS_THINKER_COT_PROMPT|RS_REPLANNER_COT_PROMPT|"
        r"RS_EXECUTOR_PROMPT|AGENT_PROMPT)>\s*",
        "",
        prompt_text or "",
    ).strip()


def split_input_context(prompt_text):
    """A record's first turn as (input context, question)."""
    cleaned = clean_prompt_placeholder(prompt_text)
    if "\n\nQuestion:" in cleaned:
        input_context, question = cleaned.split("\n\nQuestion:", 1)
        return input_context.strip(), question.strip()
    if "Question:" in cleaned:
        input_context, question = cleaned.split("Question:", 1)
        return input_context.strip(), question.strip()
    return "", cleaned.strip()


def planner_prompt(input_context, question):
    """The planner's user turn: the input context, then the question."""
    return f"{input_context.strip()}\n\nQuestion: {question.strip()}"


def executor_prompt(input_context, question, plan_payload):
    """The executor's opening turn: the input context, the question and the approved global plan."""
    approved_plan = json.dumps(plan_payload["global_plan"], ensure_ascii=False, separators=(",", ":"))
    return f"{input_context.strip()}\n\nQuestion: {question.strip()}\n\nApproved global plan:\n{approved_plan}"


class PlannerExecutor:
    def __init__(self, base_url, request_log=None):
        self.base_url = base_url
        self.planner = QwenClient("planner", base_url, request_log)
        self.executor = QwenClient("executor", base_url, request_log)
        self.planner_system_prompt = PLANNER_PROMPT
        self.replanner_system_prompt = REPLANNER_PROMPT
        self._plan_cache = {}
        self._planner_responses = {}
        self.recovery_agent = None     # set by the inferencer

    def generate_conversation_fn(self, text, role="user"):
        return [{"role": role, "content": text}]

    def append_conversation_fn(self, conversation, text, role):
        conversation.append({"role": role, "content": text})
        return conversation

    # ---- planning ----

    def generate_global_plan(self, planner_input):
        """The planner's plan for this input (cached: a repeated input gets the same plan)."""
        if planner_input not in self._plan_cache:
            self._plan_cache[planner_input] = self._plan_live(planner_input)
        return self._plan_cache[planner_input]

    def _plan_live(self, planner_input):
        """One planner call: (plan payload, raw output)."""
        response, raw_output = self.planner.generate([{"role": "user", "content": planner_input}],
                                                     self.planner_system_prompt)
        self._planner_responses[planner_input] = copy.deepcopy(response)
        return extract_plan_payload(raw_output), raw_output

    def _list_inputs(self, item, plan_payload):
        from ..reviewer_triggers import list_inputs_plan
        if not plan_payload.get("global_plan"):
            return plan_payload
        revised, steps = list_inputs_plan(plan_payload["global_plan"])
        if steps:
            item.recovery.setdefault("events", []).append(dict(kind="list-inputs", steps=steps, applied=True))
            plan_payload = dict(plan_payload, global_plan=revised)
        return plan_payload

    def replan_item(self, item):
        """Re-plan a record after a review asked for it: the planner gets its normal input plus the reviewer's note and
        the failed calls, writes a whole plan, and the executor starts again on it. Calls identical to ones already
        made return the same responses (the per-record call cache), so finished steps are reused."""
        recovery = item.recovery
        note = recovery.pop("pending_replan", "")
        planner_input = recovery.get("planner_input")
        event = dict(kind="re-plan", round=item.current_round, note=note)
        if not planner_input:
            recovery.setdefault("events", []).append({**event, "not_applied": "no planner input stored"})
            return
        failed = [call for call in recovery.get("failed_calls", [])][-6:]
        event["replanner"] = "lora"
        revised = (f"{planner_input}\n\nA previous attempt at this question went wrong. What went wrong and what to "
                   f"do differently: {note}")
        if failed:
            revised += "\nCalls that failed (do not plan them again): " + "; ".join(failed)
        plan_payload, raw_output = self._plan_live(revised)
        for attempt in range(0 if plan_payload["global_plan"] else PLAN_FORMAT_ATTEMPTS):
            format_note = plan_format_note(raw_output)
            try:
                plan_payload, raw_output = self._plan_live(revised + "\n\n" + format_note)
            except Exception as error:
                event["format_check_error"] = str(error)[:300]
                break
            event.setdefault("format_checks", []).append(dict(attempt=attempt + 1, note=format_note,
                                                               plan_found=bool(plan_payload["global_plan"])))
            if plan_payload["global_plan"]:
                break
        if not plan_payload["global_plan"]:
            recovery.setdefault("events", []).append({**event, "not_applied": "the new plan was empty"})
            return
        plan_payload = self._replan_keeps_reading(item, plan_payload, event)
        if plan_payload is None:
            return
        plan_payload = self._list_inputs(item, plan_payload)
        recovery["replans"] = recovery.get("replans", 0) + 1
        recovery["replanned"] = True
        recovery["reuse_closed"] = False   # each re-plan may again reuse a repeated prefix of the calls already made
        recovery.setdefault("events", []).append({**event, "applied": True, "plan": plan_payload["global_plan"],
                                                  "planner_output": raw_output[-4000:]})
        item.approved_global_plan = plan_payload["global_plan"]
        item.executor_initial_prompt = executor_prompt(recovery.get("input_context", ""), recovery.get("question", ""),
                                                       plan_payload)
        item.conversation = [{"role": "user", "content": item.executor_initial_prompt}]

    def _replan_keeps_reading(self, item, plan_payload, event):
        from ..reviewer_triggers import replan_keeps_reading
        if not plan_payload.get("global_plan"):
            return plan_payload
        recovery = item.recovery
        question, before = recovery.get("question", ""), item.approved_global_plan or []
        found = replan_keeps_reading(question, before, plan_payload["global_plan"])
        if not found:
            return plan_payload
        event.update(rule="replan_keeps_reading", rule_half=found["half"], rule_evidence=found["evidence"])
        revised, raw = self._base_rewrite(item, recovery.get("input_context", ""), question, plan_payload["global_plan"],
                                          found["note"])
        if revised.get("global_plan") and not replan_keeps_reading(question, before, revised["global_plan"]):
            event.update(rewritten_by="replan_keeps_reading", rewriter_output=str(raw)[-4000:],
                         replan_before_rewrite=plan_payload["global_plan"])
            return revised
        why = f"replan_keeps_reading: {found['evidence']}, also after one rewrite"
        recovery["replans"] = recovery.get("replans", 0) + 1
        recovery.setdefault("events", []).append({**event, "not_applied": why, "rejected_plan": plan_payload["global_plan"]})
        if "original_answer" in recovery and not recovery.get("compared"):
            recovery.update(compared=True, final_answer_override=recovery["original_answer"])
            recovery["events"].append(dict(kind="E4-compare", choice="ORIGINAL", why=why))
        return None

    # ---- plan checks before execution ----

    def _base_rewrite(self, item, input_context, question, plan, note):
        """One rewrite of a plan by the base model with a reviewer's note as the failure (the replanning payload, the
        images, similar training plans without answers); (plan payload, raw output)."""
        from ..plan_examples import examples_text
        meta = item.meta_data or {}
        payload = dict(input_context=_context_fields(input_context), user_question=question,
                       replanning_context=dict(previous_plan=plan, execution_evidence=[],
                                               failure=dict(type="reviewer_finding", message=note, failed_calls=[])))
        try:
            examples = examples_text(question, modality_of(meta), EXAMPLES)
            raw = self.recovery_agent.replan_base(self.replanner_system_prompt, json.dumps(payload, ensure_ascii=False),
                                                  reviewer_images(meta), examples)
            return extract_plan_payload(raw), raw
        except Exception as error:
            return {"global_plan": []}, f"error: {error}"

    def _compare_before_execution(self, item, input_context, question, plan_payload):
        """The plan against a reference plan the base model writes for the question (recovery_agent.compare_plan). A
        result-changing difference leads to one rewrite by the base model, which runs instead."""
        agent = self.recovery_agent
        meta = item.meta_data or {}
        plan = plan_payload["global_plan"]
        entry = agent.compare_plan(meta, plan, self.planner_system_prompt)
        event = {k: entry.get(k) for k in ("kind", "verdict", "problems", "skipped", "docs", "examples", "seconds",
                                           "error_message") if entry.get(k) is not None}
        event.update(applied=False, original_plan=plan)
        if entry.get("verdict") == "problem":
            note = comparison_note(entry.get("problems"))
            event["note"] = note
            event["rewriter"] = "base"
            revised, raw = self._base_rewrite(item, input_context, question, plan, note)
            if revised.get("global_plan"):
                event.update(applied=True, plan=revised["global_plan"], rewriter_output=str(raw)[-4000:])
                item.recovery["compare_rewritten"] = True
                plan_payload = revised
            else:
                event["not_applied"] = "the rewritten plan was empty"
        item.recovery.setdefault("events", []).append(event)
        agent.log(dict(entry, applied=event["applied"], note=event.get("note"), plan=event.get("plan")))
        return plan_payload

    def _plan_checks(self, item, input_context, question, planned, plan_payload):
        from ..reviewer_triggers import named_phase_image_findings, resolution_plan_findings
        from ..reviewer_triggers import plan_findings as rule_plan_findings

        def plan_findings(q, plan):
            return rule_plan_findings(q, plan) + resolution_plan_findings(item.meta_data, q, plan)

        event = dict(kind="plan-check", applied=False)
        if plan_payload is not planned:
            before = {f["check"] for f in plan_findings(question, planned["global_plan"])}
            introduced = [f for f in plan_findings(question, plan_payload["global_plan"]) if f["check"] not in before]
            introduced += named_phase_image_findings(item.meta_data, question, planned["global_plan"],
                                                     plan_payload["global_plan"])
            if introduced:
                event.update(applied=True, reverted=[f["check"] for f in introduced],
                             revert_evidence=[f["evidence"] for f in introduced])
                plan_payload = planned
        found = plan_findings(question, plan_payload["global_plan"])
        if found:
            note = " ".join(f["note"] for f in found)
            event.update(findings=[{k: f[k] for k in ("check", "evidence")} for f in found], note=note)
            revised, raw = self._base_rewrite(item, input_context, question, plan_payload["global_plan"], note)
            left = plan_findings(question, revised["global_plan"]) if revised.get("global_plan") else None
            if left is None:
                event["not_applied"] = "the rewritten plan was empty"
            elif left:
                event.update(not_applied="the rewritten plan still has findings", left=[f["check"] for f in left],
                             rewritten_plan=revised["global_plan"])
            else:
                event.update(applied=True, plan=revised["global_plan"], rewriter_output=str(raw)[-4000:])
                plan_payload = revised
        if event.get("reverted") or found:
            item.recovery.setdefault("events", []).append(event)
            self.recovery_agent.log(dict(event, record=(item.meta_data or {}).get("idx")))
        return plan_payload

    def initialize_executor_item(self, item):
        """Plan a record (format retries, plan comparison, plan checks, list-input notes) and open the executor's
        conversation with the approved plan."""
        raw_conversation = item.meta_data.get("conversation") or []
        first_turn = raw_conversation[0].get("value", "") if raw_conversation else ""
        input_context, question = split_input_context(first_turn)
        question = question or item.meta_data.get("text", "")
        planner_input = planner_prompt(input_context, question)
        try:
            plan_payload, raw_output = self.generate_global_plan(planner_input)
        finally:
            item.thinker_response = copy.deepcopy(self._planner_responses.get(planner_input, {}))
        item.recovery.update(planner_input=planner_input, input_context=input_context, question=question)
        for attempt in range(0 if plan_payload["global_plan"] else PLAN_FORMAT_ATTEMPTS):
            # No readable plan: under deterministic decoding the same input gives the same plan, so the planner is
            # asked again with a note naming the format problem.
            note = plan_format_note(raw_output)
            plan_payload, raw_output = self._plan_live(planner_input + "\n\n" + note)
            item.recovery.setdefault("events", []).append(
                dict(kind="E3", event="no readable plan; planner asked again with a format note", note=note,
                     attempt=attempt + 1, applied=True, plan_found=bool(plan_payload["global_plan"])))
            if plan_payload["global_plan"]:
                break
        planned = plan_payload
        if plan_payload["global_plan"]:
            plan_payload = self._compare_before_execution(item, input_context, question, plan_payload)
        if plan_payload["global_plan"]:
            plan_payload = self._plan_checks(item, input_context, question, planned, plan_payload)
        plan_payload = self._list_inputs(item, plan_payload)
        item.approved_global_plan = plan_payload["global_plan"]
        item.thinker_raw_response = raw_output
        item.thinker_done = True
        item.executor_initialized = True
        item.executor_initial_prompt = executor_prompt(input_context, question, plan_payload)
        item.conversation = [{"role": "user", "content": item.executor_initial_prompt}]

    # ---- one executor turn per record ----

    def generate(self, batch):
        if not batch:
            return
        for item in batch:
            if not item.executor_initialized:
                self.initialize_executor_item(item)
        for item in batch:
            if item.recovery.get("pending_replan") is not None and item.status != "finished":
                self.replan_item(item)
        for item in batch:
            try:
                assistant_message, output = self.executor.generate(item.conversation, EXECUTOR_PROMPT)
                item.conversation.append(assistant_message)
            except Exception as error:
                output = f"Qwen generation error: {error}"
            item.model_response.append(output)
