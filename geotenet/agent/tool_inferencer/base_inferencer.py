"""The execution loop: executor turns, tool calls, and the reviewer's checks around them."""
import copy
import json
import re

from ..osm_tags import ground_query
from ..profiles import settings as benchmark_settings
from ..recovery_agent import (MAX_REPLANS, MAX_REVIEWS, MAX_STEP_RETRIES, ROUND_WARNING, RecoveryAgent, call_key,
                              checked_call, executor_turn, prompt_tools, question_of, response_status, response_text,
                              rewrite_last_turn, short_call, snapshot as recovery_snapshot, state as recovery_state)
from ..reviewer_triggers import (answer_findings, call_before, list_inputs_call, look_missing_request,
                                 region_compare_request, set_tool_catalogue)
from ..tool_roles import catalogue as tool_catalogue, fill as fill_roles, tools as role_tools
from ..tool_text import fit as fit_tool_text
from ..action_json import actions_by_json
from ..utils.log_utils import get_logger
from ...tools.cache_manager.base_cache_manager import CacheManager
from ...tools.tool_manager.base_manager import ToolManager
from .artifact_names import stabilize_artifact_names
from .dynamic_batch_manager import DynamicBatchManager
from .resource_routing import (ANNOTATION_TOOLS, latest_annotation, remember_annotation, remember_resources,
                               resolve_resource)

logger = get_logger(__name__)

# Long tool text is fitted to what the executor is shown (tool_text.fit: prose up to PROSE_LIMIT, data such as rows
# and lists up to LIST_LIMIT). Larger list limits (tool role -> characters) for outputs that repeat long file paths in
# every element (a repeated block's results, a coordinate-to-pixel conversion, per-feature raster statistics), and a
# whole directory listing up to 32,000 characters.
DATA_LIST_LIMITS = {"loop": 24000, "world_to_pixel": 24000, "zonal_stats": 24000, "file_lister": 32000}
# AddPoisLayer: a failed call is returned to the executor for a corrected call at most ADDPOIS_MODEL_RETRIES times;
ADDPOIS_MODEL_RETRIES = 2
FAIL_STREAK = 4
STREAK_NOTE = ("Note: {tool} has now failed {n} times in a row and no recovery help is left for this question. Do not "
               "call it again with guessed arguments: answer the question now with the information you already have.")
LOOP_NOTE = ("Note: this call already failed before and no recovery help is left for this question. Do not call it "
             "again: answer the question now with the information you already have.")
IMAGE_REQUIRED_TOOLS = ["OCR", "DrawBox", "AddText", "TextToBbox", "CountGivenObject", "ImageDescription",
                        "RegionAttributeDescription", "ChangeDetection", "SegmentObjectPixels", "ObjectDetection",
                        "GetBboxFromGeotiff", "DisplayOnGeotiff"]
GPKG_REQUIRED_TOOLS = ["AddPoisLayer", "ComputeDistance", "DisplayOnMap", "AddIndexLayer", "ComputeIndexChange",
                       "ShowIndexLayer", "DisplayOnGeotiff"]
USE_CACHE_TOOLS = ["GetAreaBoundary", "AddPoisLayer", "ComputeDistance", "AddIndexLayer", "ComputeIndexChange"]
ACTION_NAME = re.compile(r'"name"\s*:\s*"([^"\\]+)"')

FALLBACK_NOTE = ("The run has stopped without a final answer ({reason}). Do not call more tools: answer the question now "
                 "with <<tool:answer|the>>, giving your best answer from the results you already have (a search that came back "
                 "empty counts as none found; say which parts are estimates).")
RUNAWAY_REPLAN_NOTE = ("The executor's last reply ran past the length limit without producing an action (an over-long "
                       "reasoning turn). Plan short, concrete steps that each name one tool call, so that every turn can "
                       "act right away.")
RUNAWAY_NOTE = ("Your last reply was cut off at the length limit before it produced an action. Keep the reasoning short and "
                "output one action now: a tool call, or <<tool:answer|the>> with your best answer from the results you already have.")
LONG_TURN_REPLAN_NOTE = ("The executor's last reply broke off before its action was complete (for example while it wrote long "
                         "data into a call by hand), so no action could be read. Plan steps that pass files or earlier tool "
                         "outputs to tools that filter, group or loop over them, instead of copying data into arguments.")
LONG_TURN_NOTE = ("Your last reply broke off before its action was complete, so no action could be read. Do not copy long "
                  "data (lists of records, coordinates or values) into call arguments by hand: pass the file or output an "
                  "earlier tool returned, or use a tool that filters, groups or loops over it. Output one short action now: a "
                  "tool call, or <<tool:answer|the>> with your best answer from the results you already have.")
REPAIR_HANDOFF_NOTE = ("[Answer check: your answer {answer} was found wrong. {error}: {evidence} This call was run to "
                       "repair it. Answer again from its result and the earlier ones: change every answer value this "
                       "result corrects; keep a value only where the results support it.]")
REPAIR_NO_EFFECT_NOTE = ("[Answer check: the repair changed nothing: {what}. The check found: {error}: {evidence}{repair} "
                         "If the results since the check show that the earlier answer was right after all, answer it "
                         "again. Otherwise change the step the check named (another input file, time, band, class or "
                         "threshold), compute again and answer from the new result.]")
REPAIR_ESCALATE_NOTE = ("[Answer check: the repair did not change the answer. The check found: {error}: {evidence} "
                        "Code found these facts in the run: {facts} Change the step these facts point to (its input, "
                        "reference, argument or value), compute again and answer from the new result. If the new "
                        "results show that the earlier answer was right after all, answer it again.]")
NO_EFFECT_MIN_ROUNDS = 3
_NOTE_LINE = re.compile(r"^\s*(\[|Note:)")


def with_tag_check(response, tag_check):
    """Keep the tag check in the response and tell the executor about a replaced tag."""
    if not isinstance(response, dict):
        return response
    response = copy.deepcopy(response)
    response["osm_tag_check"] = tag_check.record()
    note = tag_check.note()
    if note and isinstance(response.get("text"), str):
        response["text"] = f"{response['text'].rstrip()} {note}"
    return response


def data_list_limit(api_name):
    """The list limit for a tool's text output (DATA_LIST_LIMITS of the tool's role), else None."""
    for role, limit in DATA_LIST_LIMITS.items():
        if api_name in role_tools(role):
            return limit
    return None


def _conversation_chars(conversation):
    """Characters of text in a conversation (image parts not counted)."""
    used = 0
    for message in conversation or []:
        content = message.get("content") if isinstance(message, dict) else message
        if isinstance(content, str):
            used += len(content)
        elif isinstance(content, list):
            used += sum(len(part.get("text") or "") for part in content if isinstance(part, dict))
    return used


def external_text_limit(item, text):
    """On a benchmark whose own runner never cuts tool outputs (DORA, Earth-Bench), an output is shown whole up to the
    benchmark's text limit while the conversation plus this output stays under its total. Returns the limit, or None
    for the usual limits."""
    limit, total = benchmark_settings()["text_limit"], benchmark_settings()["text_total"]
    if not limit or not isinstance(text, str):
        return None
    if total and _conversation_chars(getattr(item, "conversation", None)) + min(len(text), limit) > total:
        return None
    return limit


def catalogue_action(text):
    """True when the text names a tool of the current catalogue as an action ('"name": "<tool>"')."""
    names = tool_catalogue()
    return any(name in names for name in ACTION_NAME.findall(text or ""))


def action_brace_repair(text):
    """An action for a tool of the current catalogue whose actions array is one or more closing braces short is
    completed instead of failing as an invalid format. Returns the actions list or None."""
    if not catalogue_action(text):
        return None
    m = re.search(r'"actions"\s*:\s*\[', text)
    end = text.rfind("]")
    if not m or end < m.end():
        return None
    body = text[m.end() - 1:end + 1]
    missing = body.count("{") - body.count("}")
    if missing <= 0:
        return None
    try:
        actions = json.loads(body[:-1] + "}" * missing + "]")
    except ValueError:
        return None
    return action_extra_keys(actions) if isinstance(actions, list) and actions else None


def action_extra_keys(actions):
    """An action for a tool of the current catalogue: keys written next to "name" / "arguments" (e.g. a chart's title)
    are moved into the arguments."""
    names = tool_catalogue()
    for action in actions if isinstance(actions, list) else []:
        if isinstance(action, dict) and isinstance(action.get("name"), str) and action["name"] in names:
            extra = {k: action.pop(k) for k in [k for k in action if k not in ("name", "arguments")]}
            if extra and isinstance(action.get("arguments"), dict):
                action["arguments"].update({k: v for k, v in extra.items() if k not in action["arguments"]})
    return actions


def one_line(text):
    return " ".join(str(text or "").split())


def last_tool_value(responses):
    """The text of the last successful tool result in `responses` (reviewer notes and feedback left out), or None."""
    for r in reversed(responses or []):
        if not isinstance(r, dict) or r.get("recovery_feedback") or r.get("error_code"):
            continue
        text = r.get("text") if "text" in r else (r.get("result") or {}).get("text")
        lines = [l for l in str(text or "").splitlines() if not _NOTE_LINE.match(l)]
        value = "\n".join(lines).strip()
        if value:
            return value
    return None


NO_ACTION_LOOP_NOTE = ("Your last {n} replies produced no action that could be run; the last one {what}. Output one short, "
                       "valid action now in the required format: a single tool call, or <<tool:answer|the>> with your best "
                       "answer from the results you already have. If a call needs long data (many file paths, records or "
                       "values), do not write it out: pass a file or an earlier tool output, use a tool that loops over the "
                       "items, or split the work into several short calls.")


def keep_original_guards(item, original, revised):
    from .. import code_checks
    recovery = item.recovery or {}
    record = dict(meta_data=item.meta_data, tool_cfg=item.tool_cfg, tool_response=item.tool_response)
    at = (recovery.get("e4_repair") or {}).get("at")
    at = recovery.get("reopen_rounds") if at is None else at
    try:
        why = (code_checks.premise_kept(record, original, revised)
               or code_checks.empty_result_kept(record, at, original, revised)
               or (code_checks.overlay_output_kept(record, original, revised))
               or (code_checks.bool_only_flip(original, revised)))
        if why:
            return "ORIGINAL", why
    except Exception as error:
        logger.error(f"keep-or-revise guard failed: {error}")
    return None


def _long_turn_broke_off(text):
    text = str(text or "")
    start = text.find("{")
    if start < 0:
        return False
    stack, in_string, escaped = [], False, False
    for ch in text[start:]:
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
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                return False
            if not stack:
                return False
    return True


def _no_action_loop_what(last, text, failed):
    from ..models.qwen_client import FINISH_KEY, LENGTH_RETRY_KEY
    if last.get(FINISH_KEY) == "length" or last.get(LENGTH_RETRY_KEY):
        return "was cut off at the length limit before it produced an action"
    if _long_turn_broke_off(text):
        return "broke off before its action was complete (the JSON object it opened is never closed)"
    start = text.find("{")
    if start < 0:
        return "contains no action (no JSON object)"
    try:
        value = json.JSONDecoder().raw_decode(text, start)[0]
    except ValueError as error:
        where = f" at line {error.lineno}, column {error.colno}" if hasattr(error, "lineno") else ""
        return f"has an action that is not valid JSON ({getattr(error, 'msg', error)}{where})"
    actions = value.get("actions") if isinstance(value, dict) else None
    if not isinstance(actions, list) or not actions:
        return 'has no "actions" list'
    if not all(isinstance(a, dict) and "name" in a and "arguments" in a for a in actions):
        return 'has an action without "name" and "arguments"'
    return f"could not be read ({failed})" if failed else "could not be read"



class BaseToolInferencer(object):
    def __init__(self, tp_model, max_rounds, controller_addr, cache_dir, save_dir, reviewer_log):
        self.tp_model = tp_model
        self.max_rounds = max_rounds
        self.append_conversation_fn = self.tp_model.append_conversation_fn
        self.manager = DynamicBatchManager(batch_size=1, max_rounds=max_rounds,
                                           generate_conversation_fn=self.tp_model.generate_conversation_fn)
        self.tool_manager = ToolManager(controller_url_location=controller_addr)
        self.cache_manager = CacheManager(cache_dir, save_dir)
        self.available_models = self.tool_manager.available_tools
        logger.info(f"{len(self.available_models)} available tools: {self.available_models}")
        set_tool_catalogue(prompt_tools(self.tp_model.planner_system_prompt))
        self.recovery = RecoveryAgent(reviewer_log, base_url=self.tp_model.base_url)
        self.tp_model.recovery_agent = self.recovery
        self.recovery.use_tools_of(self.tp_model.planner_system_prompt)

    @staticmethod
    def _tool_call_succeeded(response):
        if not isinstance(response, dict):
            return False
        if set(response) >= {"result", "error"}:
            return response.get("error") is None
        return response.get("error_code", 1) == 0

    def _handle_addpois_model_retry_result(self, item, response):
        max_retries = ADDPOIS_MODEL_RETRIES
        if self._tool_call_succeeded(response):
            item.addpois_model_retries_used = 0
            item.addpois_model_retry_pending = False
            return response
        if not isinstance(response, dict):
            response = {"text": "AddPoisLayer worker response is not a JSON object.", "error_code": 1}
        else:
            response = copy.deepcopy(response)
        retries_used = int(getattr(item, "addpois_model_retries_used", 0))
        if retries_used < max_retries:
            retries_used += 1
            item.addpois_model_retries_used = retries_used
            item.addpois_model_retry_pending = True
            response["addpois_model_retry"] = {
                "retry_required": True,
                "retry_number": retries_used,
                "max_retries": max_retries,
                "remaining_after_this": max_retries - retries_used,
                "instruction": ("Call AddPoisLayer again. Correct the semantic arguments when the error indicates a "
                                "query problem; repeat unchanged arguments only when the error is explicitly transient."),
            }
            logger.warning("AddPoisLayer call failed; returning the error to the executor for a corrected call (%d/%d).",
                           retries_used, max_retries)
            return response
        item.addpois_model_retry_pending = False
        response["addpois_model_retry"] = {"retry_required": False, "model_retries": max_retries,
                                           "total_failed_calls": max_retries + 1, "exhausted": True}
        if not item.recovery.get("fallback_done"):
            item.recovery["fallback_done"] = True
            response["text"] = f"{response.get('text', '').rstrip()} " + fill_roles(FALLBACK_NOTE.format(
                reason="the map query failed repeatedly"))
            entry = dict(record=(item.meta_data or {}).get("idx"), kind="final-fallback", round=item.current_round,
                         reason="AddPoisLayer retries exhausted", applied=True)
            recovery_state(item)["events"].append(entry)
            self.recovery.log(entry)
            return response
        item.evaluation_abort_reason = "addpois_retry_exhausted"
        item.status = "finished"
        return response

    def _call_tool(self, item, api_name, api_params):
        """One call through the tool manager; a failure becomes an error response."""
        try:
            params = api_params
            if api_name in self.tool_manager.external_tools:   # a benchmark's own tools: artifacts per question
                meta = getattr(item, "meta_data", None) or {}
                params = dict(api_params or {}, _record_id=str(meta.get("sample_num") or meta.get("idx") or ""))
            response = self.tool_manager.call_tool(api_name, params)
        except Exception as error:
            response = {"text": f"Tool {api_name} failed : {error}", "error_code": 1}
        if not isinstance(response, dict):
            response = {"text": "Worker response is not a JSON object.", "error_code": 1}
        return response

    def batch_tool_response_to_next_round_input(self):
        for item in self.manager.get_current_batch():
            if item.model_response is None or item.status != "processing":
                continue
            tool_cfg = item.tool_cfg[item.current_round - 1]
            tool_response = item.tool_response[item.current_round - 1]
            action_parse_error = item.action_parse_error[item.current_round - 1]
            assert len(item.tool_cfg) == item.current_round
            assert len(item.tool_response) == item.current_round
            assert len(item.action_parse_error) == item.current_round
            original_prompt = item.executor_initial_prompt or item.meta_data.get("text", "")
            if tool_response is not None:
                try:
                    api_name = tool_cfg[0].get("API_name", tool_cfg[0].get("api_name", ""))
                    if "gpkg" in tool_response:
                        item.gpkg = tool_response.pop("gpkg")
                    if "image" in tool_response:
                        item.img = tool_response.pop("image")
                    if tool_response.get("recovery_feedback"):
                        item.new_round_input.append(dict(text=f"OBSERVATION:\nReviewer feedback on your final answer: "
                                                              f"{tool_response['text']}\nPlease summarize the model outputs "
                                                              f"and answer my first question."))
                        item.conversation = self.append_conversation_fn(
                            conversation=item.conversation, text=item.new_round_input[-1]["text"], role="user")
                        continue
                    tool_response_text = tool_response["text"] if "text" in tool_response else None
                    new_round_prompt = (f"OBSERVATION:\n{api_name} model outputs: {tool_response_text}\n"
                                        f"Please summarize the model outputs and answer my first question.")
                except Exception as e:
                    logger.error(f"Failed to build the next round's input: {e}. Tool response: {tool_response}")
                    new_round_prompt = original_prompt
            elif action_parse_error:
                new_round_prompt = action_parse_error + " " + original_prompt
            else:
                new_round_prompt = original_prompt
            item.new_round_input.append(dict(text=new_round_prompt))
            item.conversation = self.append_conversation_fn(conversation=item.conversation, text=new_round_prompt,
                                                            role="user")

    def _execute_tool(self, item, api_name, raw_params):
        """Run one tool call (resources, tag check, cache, worker); (response, final params). Exceptions propagate.
        After a re-plan, a call identical to one run before it returns that call's stored response, until the first
        call that really runs."""
        images = item.meta_data.get("images", None)
        api_params = dict(raw_params or {})
        if api_name == "ChangeDetection":
            for index, key in enumerate(("pre_image", "post_image")):
                default = images[index] if images and len(images) > index else None
                if key not in api_params and default is None:
                    raise ValueError("ChangeDetection requires pre and post images")
                api_params[key] = resolve_resource(item, "image", api_params.get(key), explicit=key in api_params,
                                                   default=default)
            api_params.pop("image", None)
        elif api_name in IMAGE_REQUIRED_TOOLS:
            key = "geotiff" if api_name in {"DisplayOnGeotiff", "GetBboxFromGeotiff"} else "image"
            supplied = key if key in api_params else "image"
            resolved = resolve_resource(item, "image", api_params.get(supplied), explicit=supplied in api_params)
            if api_name in ANNOTATION_TOOLS:
                resolved = latest_annotation(item, resolved)
            api_params[key] = resolved
            if key == "geotiff":
                api_params.pop("image", None)
            if api_name == "RegionAttributeDescription":
                # The record's input images, so the tool can find another image of the same place.
                api_params["task_images"] = list((item.meta_data or {}).get("images") or [])
        if api_name in GPKG_REQUIRED_TOOLS:
            api_params["gpkg"] = resolve_resource(item, "gpkg", api_params.get("gpkg"), explicit="gpkg" in api_params)

        key = call_key(api_name, raw_params)
        results = getattr(item, "recovery_results", None)
        if item.recovery.get("replanned") and results and key in results and not item.recovery.get("reuse_closed"):
            logger.info(f"{api_name} was already run before the re-plan; reusing its response")
            return copy.deepcopy(results[key]), api_params
        if item.recovery.get("replanned"):
            # this call really runs after the re-plan: from here on nothing is reused, since later calls may read
            # files this call (re)writes
            item.recovery["reuse_closed"] = True

        # AddPoisLayer tags are checked against the OSM tagging presets before the call (osm_tags).
        tag_check = None
        if api_name == "AddPoisLayer":
            tag_check = ground_query(api_params.get("query"), api_params.get("layer_name"))
            api_params["query"] = tag_check.query

        use_cache_successful = False
        if api_name in USE_CACHE_TOOLS:
            tool_response = self.cache_manager.get_response(item, api_name, api_params)
            if tool_response["error_code"] == 0:
                use_cache_successful = True
                logger.info("Cached map-tool result used")
        if api_name not in USE_CACHE_TOOLS or not use_cache_successful:
            tool_response = self._call_tool(item, api_name, api_params)
            tool_response = stabilize_artifact_names(item, api_name, tool_response,
                                                     run_folder=getattr(self.cache_manager, "save_dir", None))
        if tag_check is not None and (tag_check.changed or tag_check.unresolved):
            tool_response = with_tag_check(tool_response, tag_check)
        if (api_name == "AddPoisLayer" and isinstance(tool_response, dict) and tool_response.get("error_code", 0) != 0
                and isinstance(tool_response.get("text"), str)):
            # After an empty map search: tags for the same kind of place that have named places in this area, as a
            # direct next step on its own line.
            try:
                from ..osm_tags.probe import probe as tag_probe
                note, probe_record = tag_probe(api_params.get("gpkg"), api_params.get("query"),
                                               api_params.get("layer_name"), tool_response["text"])
                if probe_record is not None:
                    tool_response = copy.deepcopy(tool_response)
                    tool_response["tag_probe"] = probe_record
                    if note:
                        tool_response["text"] = f"{tool_response['text'].rstrip()}\n{note}"
            except Exception as error:
                logger.warning(f"tag probe failed: {error}")
        item.recovery_results = results if results is not None else {}
        item.recovery_results[key] = copy.deepcopy(tool_response)
        return tool_response, api_params

    def _execute_or_error(self, item, api_name, raw_params):
        """_execute_tool with a failure turned into the standard error response (text, error_code=1)."""
        try:
            return self._execute_tool(item, api_name, raw_params)
        except Exception as e:
            logger.error(f"[Tool Error] {api_name} failed. Reason: {e}\n")
            return dict(text=f"Tool {api_name} failed : {e}", error_code=1), dict(raw_params or {})

    @staticmethod
    def _log_call(item, name, arguments, response=None, ran=True, replaced_by=None, slot=False, reused=False):
        """Add one call of this round to item.call_log (read by the scorers only, never by the executor or the
        reviewer). replaced_by: the reviewer check (E1, E2, E5) that ran another call instead of this one; slot: this
        call's result is the round's tool_response (other calls that ran keep their own result here); reused: the
        response of the same call before a re-plan was given again."""
        turn = executor_turn(item.model_response[-1] if item.model_response else "") or {}
        actions = turn.get("actions") if isinstance(turn.get("actions"), list) else []
        issued = actions[0].get("name") if actions and isinstance(actions[0], dict) else None
        same = [e for e in item.call_log if e.get("round") == item.current_round]
        if same and same[-1].get("replaced_by"):
            by = f"reviewer:{same[-1]['replaced_by']}"
        else:   # the answer check's repair runs in place of the Terminate turn
            by = "reviewer:answer-check" if issued == "Terminate" and name != "Terminate" else "executor"
        entry = dict(round=item.current_round, step=turn.get("current_step_id") or f"round {item.current_round}",
                     by=by, name=name, arguments=copy.deepcopy(arguments if isinstance(arguments, dict) else {}),
                     ran=ran)
        if response is not None:
            entry.update(status=response_status(response),
                         error_code=response.get("error_code") if isinstance(response, dict) else None)
        if replaced_by:
            entry["replaced_by"] = replaced_by
        if reused:
            entry["reused"] = True
        if slot:
            entry["slot"] = True
        elif ran:
            entry["result"] = response_text(response)
        item.call_log.append(entry)

    def _run_call(self, item, api_name, raw_params):
        recovery = recovery_state(item)
        key = call_key(api_name, raw_params)
        reused = (recovery.get("replanned") and key in (getattr(item, "recovery_results", None) or {})
                  and not recovery.get("reuse_closed"))
        repeat = key in recovery["tried"]
        note = ""
        if key in recovery["tried"] and not reused:
            entry = self._review(item, "E2", f"The executor repeats an earlier call: {short_call(api_name, raw_params)}",
                                 api_name)
            replacement = self._apply_review(item, entry)
            if replacement:
                note = (f"Note: {short_call(api_name, raw_params)} repeated an earlier call; the recovery reviewer ran "
                        f"{short_call(*replacement)} instead.")
                self._log_call(item, api_name, raw_params, ran=False, replaced_by="E2")
                api_name, raw_params = replacement
        fixed = call_before(api_name, raw_params, question_of(item.meta_data),
                            earlier=dict(tool_cfg=item.tool_cfg, tool_response=item.tool_response))
        if fixed:
            entry = dict(record=(item.meta_data or {}).get("idx"), kind="call-rule", when="before", round=item.current_round,
                         call=short_call(api_name, raw_params), fixed=short_call(api_name, fixed[0]), applied=True,
                         rule=fixed[2] if len(fixed) > 2 else "open_orientation")
            recovery["events"].append(entry)
            self.recovery.log(entry)
            raw_params, note = fixed[0], f"{note} {fixed[1]}".strip()
        response, api_params = self._execute_or_error(item, api_name, raw_params)
        recovery["tried"].append(call_key(api_name, raw_params))
        step = (executor_turn(item.model_response[-1] if item.model_response else "") or {}).get(
            "current_step_id") or f"round {item.current_round}"
        repair_now = bool(recovery.pop("repair_call_now", False))
        while (response_status(response) != "ok" and recovery["step_retries"].get(step, 0) < MAX_STEP_RETRIES
               and not repair_now):
            status = response_status(response)
            recovery.setdefault("failed_calls", []).append(f"{short_call(api_name, raw_params)} -> {status}")
            crash_note = self._search_name_crash_note(item, api_name, raw_params, response)
            entry = self._review(item, "E1", f"{short_call(api_name, raw_params)} returned {status}: "
                                             f"{response_text(response)[:300]}" + (f" {crash_note}" if crash_note else ""),
                                 api_name)
            replacement = self._apply_review(item, entry)
            if not replacement:
                break
            recovery["step_retries"][step] = recovery["step_retries"].get(step, 0) + 1
            note = (f"Note: {short_call(api_name, raw_params)} returned {status}; the recovery reviewer ran "
                    f"{short_call(*replacement)} instead.")
            self._log_call(item, api_name, raw_params, response, replaced_by="E1")
            api_name, raw_params = replacement
            response, api_params = self._execute_or_error(item, api_name, raw_params)
            recovery["tried"].append(call_key(api_name, raw_params))
        crash_note = self._search_name_crash_note(item, api_name, raw_params, response)
        if crash_note:
            note = f"{note} {crash_note}".strip()
        if repeat and response_status(response) != "ok" and recovery["reviews"] >= MAX_REVIEWS:
            stop = bool(recovery.get("loop_warned"))
            recovery["loop_warned"] = True
            entry = dict(record=(item.meta_data or {}).get("idx"), kind="loop-stop" if stop else "loop-warning",
                         round=item.current_round, call=short_call(api_name, raw_params), applied=True,
                         mode="active")
            recovery["events"].append(entry)
            self.recovery.log(entry)
            if stop:
                item.status = "finished"
                self._restore_original(item, "the repaired run ended without an answer (loop guard)")
            else:
                note = f"{note} {LOOP_NOTE}".strip()
        if item.status != "finished":
            streak = recovery.setdefault("fail_streak", {"tool": None, "n": 0})
            if response_status(response) == "ok":
                streak.update(tool=None, n=0)
            else:
                streak.update(n=streak["n"] + 1 if streak["tool"] == api_name else 1, tool=api_name)
            if streak["n"] >= FAIL_STREAK and recovery["reviews"] >= MAX_REVIEWS:
                stop = streak["n"] >= FAIL_STREAK + 2
                entry = dict(record=(item.meta_data or {}).get("idx"), kind="streak-stop" if stop else "streak-warning",
                             round=item.current_round, tool=api_name, failures=streak["n"], applied=True)
                recovery["events"].append(entry)
                self.recovery.log(entry)
                if stop:
                    item.status = "finished"
                    self._restore_original(item, "the run ended without an answer (fail streak)")
                else:
                    note = f"{note} {STREAK_NOTE.format(tool=api_name, n=streak['n'])}".strip()
        if response_status(response) == "ok" and isinstance(response, dict):
            from ..reviewer_triggers import motion_reask
            again = motion_reask(api_name, raw_params, response_text(response), question_of(item.meta_data))
            if again:
                new_params, reask_note = again
                second, second_params = self._execute_or_error(item, api_name, new_params)
                recovery["tried"].append(call_key(api_name, new_params))
                used = response_status(second) == "ok" and isinstance(second, dict)
                entry = dict(record=(item.meta_data or {}).get("idx"), kind="call-rule", when="after",
                             round=item.current_round, call=short_call(api_name, raw_params),
                             fixed=short_call(api_name, new_params), applied=used, rule="motion_reask")
                recovery["events"].append(entry)
                self.recovery.log(entry)
                if used:
                    self._log_call(item, api_name, raw_params, response, replaced_by="call-rule")
                    response, api_params, raw_params = second, second_params, new_params
                    note = f"{note} {reask_note}".strip()
                else:
                    self._log_call(item, api_name, new_params, second)
        if (response_status(response) in ("ok", "empty")
                and "list_inputs" not in recovery.setdefault("call_rules_done", [])):
            history = [((cfg or [{}])[0].get("API_name"), (cfg or [{}])[0].get("API_params") or {}, "")
                       for cfg in item.tool_cfg[:-1] if cfg]
            extra = list_inputs_call(api_name, raw_params, history)
            if extra:
                recovery["call_rules_done"].append("list_inputs")
                entry = dict(record=(item.meta_data or {}).get("idx"), kind="call-rule", when="after", round=item.current_round,
                             call=short_call(api_name, raw_params), note=extra, applied=True, rule="list_inputs")
                recovery["events"].append(entry)
                self.recovery.log(entry)
                note = f"{note} {extra}".strip()
        if (response_status(response) in ("ok", "empty")
                and item.status != "finished" and api_name != "Terminate"):
            from ..code_checks import call_findings
            done = recovery.setdefault("code_checks_done", [])
            found = [(n, f) for n, f in call_findings(item, api_name, raw_params, response) if n not in done]
            if found:
                check, finding = found[0]
                done.append(check)
                recovery.setdefault("code_findings", []).append(finding)
                entry = self._review(item, "E5", f"{short_call(api_name, raw_params)} returned "
                                                   f"{response_status(response)}, but code found: {finding}", api_name)
                if entry is None:
                    note = f"{note} Note: a check of this call found: {finding}. Correct the call or the step before "\
                           f"using its result.".strip()
                    entry = dict(record=(item.meta_data or {}).get("idx"), kind="code-check", round=item.current_round,
                                 call=short_call(api_name, raw_params), check=check, note=finding, applied=True,
                                 fix="note")
                    recovery["events"].append(entry)
                    self.recovery.log(entry)
                else:
                    entry["check"] = check
                    replacement = self._apply_review(item, entry)
                    if replacement:
                        note = (f"Note: a check of {short_call(api_name, raw_params)} found: {finding}; the recovery "
                                f"reviewer ran {short_call(*replacement)} instead.")
                        self._log_call(item, api_name, raw_params, response, replaced_by="E5")
                        api_name, raw_params = replacement
                        response, api_params = self._execute_or_error(item, api_name, raw_params)
                        recovery["tried"].append(call_key(api_name, raw_params))
        if note and isinstance(response, dict) and isinstance(response.get("text"), str):
            response = {**response, "text": f"{response['text'].rstrip()} {note}"}
        if item.current_round >= item.max_rounds - ROUND_WARNING and not recovery.get("round_warned"):
            recovery["round_warned"] = True
            entry = self._review(item, "E3", f"Only {item.max_rounds - item.current_round} of {item.max_rounds} "
                                             f"rounds are left and the run has not answered yet.", None)
            if entry and (entry.get("decision") or {}).get("decision") == "re-execute":
                entry["not_applied"] = "E3 takes accept or re-plan only"
                entry["decision"] = None
            self._apply_review(item, entry)
        self._log_call(item, api_name, raw_params, response, slot=True,
                       reused=bool(reused) and call_key(api_name, raw_params) == key)
        return response, api_name, api_params

    def _final_checks(self):
        for item in self.manager.get_current_batch():
            if self._final_fallback(item):
                continue
            if item.status == "finished" and self._repair_escalate(item):
                continue
            if item.status == "finished" and self._repair_no_effect(item):
                continue
            if item.status == "finished":
                self._final_compare(item)
            if (item.status == "finished" and item.recovery.get("final_checked") and item.model_response
                    and self.manager.check_terminate(item.model_response[-1])
                    and (("original_answer" not in item.recovery or item.recovery.get("compared")))
                    and item.current_round < item.max_rounds - 1):
                if self._posthoc_answer_rules(item):
                    continue
            if (item.status != "finished" or item.recovery.get("final_checked") or not item.model_response
                    or not self.manager.check_terminate(item.model_response[-1])
                    or item.current_round >= item.max_rounds - 1):
                continue
            state = recovery_state(item)
            record = dict(meta_data=item.meta_data, approved_global_plan=item.approved_global_plan,
                          code_findings=list(item.recovery.get("code_findings") or []),
                          tool_cfg=item.tool_cfg, tool_response=item.tool_response, model_response=item.model_response,
                          final_answer=item.recovery.get("final_answer_override")
                          or self.manager.extract_final_answer(item.model_response[-1]))
            if not item.recovery.get("skipped_checked") and "original_answer" not in item.recovery:
                item.recovery["skipped_checked"] = True
                if self._skipped_check(item, state, record):
                    continue          # reopened: the answer check runs when the record finishes again
            item.recovery["final_checked"] = True
            if self._layer_count_rewrite(item, state, record):
                continue
            if self._answer_checks(item, state, record):
                continue          # reopened by a deterministic answer check: the executor answers again
            self._final_check(item, state, record)
            if item.status == "finished" and self._posthoc_answer_rules(item):
                continue

    def _final_check(self, item, state, record):
        """The answer check: reopen the record only for an error with evidence (an unsupported value, an arithmetic
        error, a missing part, a contradiction of the question, ...); the repair is a concrete call (run in place of
        the Terminate turn), a re-answer with the check's error and evidence, or a re-plan. The original answer is
        kept for the comparison afterwards."""
        entry = self.recovery.final_check(record)
        entry.update(round=item.current_round)
        fix, checked = None, None
        if entry.get("evaluation") == "FAILURE":
            if entry.get("fix") == "call" and entry.get("call"):
                checked, reason = checked_call({"call": entry["call"]}, self.available_models, state["tried"],
                                               **self._call_context(item, "E4"))
                fix = "call" if checked else "re-answer"
                if not checked:
                    # the proposed call cannot be run (a tool this run does not have, invalid arguments, a call
                    # already made): the executor answers again with the check's error and evidence instead
                    entry["unusable_call"] = reason
                if not checked and reason.startswith("repair_time_role_guard: "):
                    fix, entry["not_applied"] = None, reason
            elif entry.get("fix") == "re-plan":
                if state["replans"] < MAX_REPLANS:
                    fix = "re-plan"
                else:
                    fix = "re-answer"
                    entry["unusable_call"] = "re-plan budget used"
            else:
                fix = "re-answer"       # a failed check without a repair: answer again with its evidence
                entry["unusable_call"] = "no repair proposed"
        if fix:
            item.recovery.update(original_answer=self._reopen_answer(item, record["final_answer"]),
                                 final_error=f"{entry.get('error')}: {entry.get('evidence')}")
            item.recovery["e4_repair"] = dict(at=len(item.tool_response or []), fix=fix, error=entry.get("error"),
                                              evidence=entry.get("evidence"), note=entry.get("note"),
                                              facts=list(entry.get("triggers") or []))
            item.status = "processing"
            item.current_round += 1
            if fix == "call":
                item.recovery["final_call"] = checked
                item.recovery["final_call_note"] = REPAIR_HANDOFF_NOTE.format(
                    answer=one_line(record["final_answer"])[:300], error=entry.get("error"),
                    evidence=one_line(entry.get("evidence")))
            elif fix == "re-answer":
                item.recovery["final_feedback"] = f"{entry.get('error')}: {entry.get('evidence')}"
            else:
                item.recovery["pending_replan"] = entry.get("note") or f"{entry.get('error')}: {entry.get('evidence')}"
                item.recovery["final_feedback"] = "Re-planning."   # this round's observation; a re-plan resets the turn
            entry.update(applied=True, applied_fix=fix)
        state["events"].append({k: entry.get(k) for k in ("kind", "style", "round", "evaluation", "error", "evidence",
                                                          "fix", "call", "note", "applied", "applied_fix",
                                                          "not_applied", "unusable_call", "seconds")})
        self.recovery.log(entry)
        if not fix:
            from ..reviewer_triggers import option_letter, run_view
            found = option_letter(run_view(record), record["final_answer"])
            if found:
                item.recovery.update(original_answer=self._reopen_answer(item, record["final_answer"]),
                                     final_error=f"option_letter: {found[0]}")
                item.status = "processing"
                item.current_round += 1
                item.recovery["final_feedback"] = found[1]
                state["events"].append(dict(kind="answer-check", round=item.current_round, after="E4",
                                            findings=[dict(check="option_letter", evidence=found[0])], note=found[1],
                                            applied=True, applied_fix="re-answer"))

    def _final_fallback(self, item):
        if (item.status != "finished"
                or item.recovery.get("fallback_done") or not item.model_response):
            return False
        last = item.model_response[-1]
        if self.manager.check_terminate(last) and str(self.manager.extract_final_answer(last) or "").strip():
            return False
        if len(item.model_response) != item.current_round + 1:
            return False
        item.recovery["fallback_done"] = True
        item.recovery["final_checked"] = True
        item.status = "processing"
        item.current_round += 1
        item.max_rounds = max(item.max_rounds, item.current_round + 2)
        item.recovery["fallback_feedback"] = fill_roles(FALLBACK_NOTE.format(reason="the round limit was reached"))
        entry = dict(record=(item.meta_data or {}).get("idx"), kind="final-fallback", round=item.current_round,
                     reason="round limit", applied=True)
        recovery_state(item)["events"].append(entry)
        self.recovery.log(entry)
        return True

    def _answer_checks(self, item, state, record):
        found = answer_findings(record, record.get("final_answer"))
        if not found:
            found = (self._look_missing(item, state, record) or self._region_check(item, state, record)
                     or self._verify_segment_objects(item, state, record))
            if not found:
                return False
        note = " ".join(f["note"] for f in found)
        item.recovery.update(original_answer=self._reopen_answer(item, record["final_answer"]),
                             final_error="; ".join(f"{f['check']}: {f['evidence']}" for f in found))
        item.status = "processing"
        item.current_round += 1
        item.recovery["final_feedback"] = note
        item.recovery.update(reopen_note=note, reopen_rounds=len(item.tool_cfg or []))
        entry = dict(record=(item.meta_data or {}).get("idx"), kind="answer-check", round=item.current_round,
                     findings=[{k: f[k] for k in ("check", "evidence")} for f in found], note=note, applied=True,
                     applied_fix="re-answer")
        state["events"].append({k: entry[k] for k in ("kind", "round", "findings", "applied", "applied_fix")})
        self.recovery.log(entry)
        return True

    def _look_missing_replies(self, item, image, found, attribute):
        reader = next((t for t in role_tools("region_reader") if t in self.available_models), None)
        replies = []
        for b in found if reader else []:
            params = {"image": image, "bbox": "(" + ",".join(str(int(round(v))) for v in b) + ")", "attribute": attribute}
            response, _ = self._execute_or_error(item, reader, params)
            replies.append((b, response_text(response) if response_status(response) == "ok" else ""))
        return replies

    def _look_missing(self, item, state, record):
        from ..reviewer_triggers import LOOK_MISSING_READS, look_missing_attribute, look_missing_reading
        request = look_missing_request(record, record.get("final_answer"))
        if not request:
            return []
        entry = self.recovery.look_for(item.meta_data or {}, request)
        entry.update(round=item.current_round)
        confirmed = []
        if entry.get("visible") and entry.get("boxes"):
            replies = self._look_missing_replies(item, request["image"], entry["boxes"][:LOOK_MISSING_READS],
                                           look_missing_attribute(request["text"]))
            confirmed = [b for b, reply in replies if look_missing_reading(reply) == "yes"]
        entry["confirmed"] = confirmed
        keys = ("kind", "round", "trigger", "visible", "confirmed", "applied", "seconds")
        if not confirmed:
            entry["applied"] = False
            state["events"].append({k: entry.get(k) for k in keys})
            self.recovery.log(entry)
            return []
        seen = "; ".join(f"({', '.join(str(v) for v in b)})" for b in confirmed)
        note = (f"A reviewer looked at the whole image for '{request['text']}' (the detection found none) and sees "
                f"{len(entry['boxes'])} ({entry.get('reason', '')}); {fill_roles('<<tool:region_reader>>')} confirms "
                f"{len(confirmed)} of them: {seen}. Use these boxes as the '{request['text']}' detections, continue the "
                f"plan from them and answer the question again; do not answer that they are missing.")
        entry.update(applied=True, note=note)
        state["events"].append({k: entry.get(k) for k in keys})
        self.recovery.log(entry)
        return [dict(check="look_missing", evidence=f"reviewer sees {len(entry['boxes'])} '{request['text']}', the region "
                                                    f"reader confirms {len(confirmed)}", note=note)]

    def _verify_segment_objects(self, item, state, record):
        from ..reviewer_triggers import verify_segment_objects_finding, verify_segment_objects_request
        request = verify_segment_objects_request(record, record.get("final_answer"))
        if not request or request["reader"] not in self.available_models:
            return []
        replies = self._look_missing_replies(item, request["image"], request["boxes"], request["attribute"])
        found = verify_segment_objects_finding(request, replies)
        entry = dict(record=(item.meta_data or {}).get("idx"), kind="verify-segments", round=item.current_round,
                     text=request["text"], read=len(replies), replies=[r[:200] for _, r in replies],
                     applied=bool(found), note=(found or {}).get("note"))
        state["events"].append({k: entry.get(k) for k in ("kind", "round", "text", "read", "applied")})
        self.recovery.log(entry)
        return [found] if found else []

    def _region_check(self, item, state, record):
        request = region_compare_request(record, record.get("final_answer"))
        if not request:
            return []
        entry = self.recovery.region_count(item.meta_data or {}, request)
        entry.update(round=item.current_round, answer_region=request["answer_region"])
        counts = entry.get("counts") or {}
        top = max(counts.values()) if counts else None
        winners = [n for n, c in counts.items() if c == top] if counts else []
        reviewer = winners[0] if len(winners) == 1 else None
        if not counts or reviewer == request["answer_region"]:
            entry["applied"] = False
            state["events"].append({k: entry.get(k) for k in ("kind", "round", "counts", "answer_region", "applied", "seconds")})
            self.recovery.log(entry)
            return []
        listing = ", ".join(f"{n} {c}" for n, c in counts.items())
        verdict = f"the most are in the {reviewer}" if reviewer else "no single region has the most"
        note = (f"A reviewer counted the '{request['text']}' in each region on the image: {listing} ({verdict}; "
                f"{entry.get('reason', '')}). Use these counts and answer the question again.")
        entry.update(applied=True, note=note)
        state["events"].append({k: entry.get(k) for k in ("kind", "round", "counts", "answer_region", "applied", "seconds")})
        self.recovery.log(entry)
        return [dict(check="region_check", evidence=f"reviewer counts {listing}", note=note)]

    def _skipped_check(self, item, state, record):
        """Skipped-step check: the record answered while plan steps never ran; the reviewer judges whether they are
        needed. If so, the repair (a concrete call run in place of the Terminate turn, or a re-plan) reopens the
        record, with the original answer kept for the comparison afterwards. Returns whether it was reopened."""
        from ..recovery_agent import skipped_steps
        skipped = skipped_steps(record)
        if not skipped:
            return False
        entry = self.recovery.skipped_check(record, skipped)
        entry.update(round=item.current_round)
        fix, checked = None, None
        if entry.get("needed"):
            if entry.get("fix") == "call" and entry.get("call"):
                checked, reason = checked_call({"call": entry["call"]}, self.available_models, state["tried"])
                fix = "call" if checked else None
                if not checked:
                    entry["not_applied"] = reason
            elif entry.get("fix") == "re-plan":
                if state["replans"] < MAX_REPLANS:
                    fix = "re-plan"
                else:
                    entry["not_applied"] = "re-plan budget used"
            else:
                entry["not_applied"] = "no usable repair"
        if fix:
            item.recovery.update(original_answer=self._reopen_answer(item, record["final_answer"]),
                                 final_error="skipped plan steps: " + ", ".join(entry.get("skipped") or []))
            item.status = "processing"
            item.current_round += 1
            if fix == "call":
                item.recovery["final_call"] = checked
            else:
                item.recovery["pending_replan"] = entry.get("note") or "Plan steps were skipped; they are needed."
                item.recovery["final_feedback"] = "Re-planning."
            entry.update(applied=True, applied_fix=fix)
        state["events"].append({k: entry.get(k) for k in ("kind", "round", "skipped", "needed", "fix", "call", "note",
                                                          "applied", "applied_fix", "not_applied", "seconds")})
        self.recovery.log(entry)
        return bool(fix)

    def _repair_handoff(self, item):
        return (item.recovery or {}).pop("handoff_now", None)

    def _repair_no_effect(self, item):
        rec = item.recovery or {}
        rep = rec.get("e4_repair")
        if (not rep or rep.get("fix") != "re-plan"
                or rec.get("no_effect_done") or rec.get("compared")
                or "original_answer" not in rec or not item.model_response
                or not self.manager.check_terminate(item.model_response[-1])
                or item.max_rounds - item.current_round < NO_EFFECT_MIN_ROUNDS):
            return False
        revised = str(self.manager.extract_final_answer(item.model_response[-1]) or "")
        before = last_tool_value((item.tool_response or [])[:rep["at"]])
        after = last_tool_value((item.tool_response or [])[rep["at"]:])
        same_answer = " ".join(revised.split()) == " ".join(str(rec["original_answer"]).split())
        same_value = after is not None and after == before
        if not same_value:
            return False
        what = f"the re-planned run ended on the same result as the run the check flagged ({after[:200]})"
        note = REPAIR_NO_EFFECT_NOTE.format(what=one_line(what), error=rep.get("error"), evidence=one_line(rep.get("evidence")),
                                            repair=f" Its repair: {one_line(rep['note'])}" if rep.get("note") else "")
        rec["no_effect_done"] = True
        item.status = "processing"
        item.current_round += 1
        rec["final_feedback"] = note
        entry = dict(record=(item.meta_data or {}).get("idx"), kind="repair-no-effect", round=item.current_round,
                     same_answer=same_answer, same_value=same_value, value=after, applied=True)
        recovery_state(item)["events"].append(entry)
        self.recovery.log(entry)
        return True

    def _repair_escalate(self, item):
        rec = item.recovery or {}
        rep = rec.get("e4_repair")
        if (not rep or rec.get("escalate_done") or rec.get("compared")
                or "original_answer" not in rec or not item.model_response
                or not self.manager.check_terminate(item.model_response[-1])
                or item.max_rounds - item.current_round < NO_EFFECT_MIN_ROUNDS):
            return False
        facts = list(dict.fromkeys(list(rep.get("facts") or []) + [f"found by code during the run: {f}" for f in
                                                               rec.get("code_findings") or []]))
        revised = str(self.manager.extract_final_answer(item.model_response[-1]) or "")
        if not facts or " ".join(revised.split()) != " ".join(str(rec["original_answer"]).split()):
            return False
        note = REPAIR_ESCALATE_NOTE.format(error=rep.get("error"), evidence=one_line(rep.get("evidence")),
                                           facts=" ".join(f"({i + 1}) {one_line(f)}" for i, f in enumerate(facts[:4])))
        rec["escalate_done"] = True
        state = recovery_state(item)
        replan = state["replans"] < MAX_REPLANS
        item.status = "processing"
        item.current_round += 1
        if replan:
            rec["pending_replan"] = note
            rec["final_feedback"] = "Re-planning."
        else:
            rec["final_feedback"] = note
        entry = dict(record=(item.meta_data or {}).get("idx"), kind="repair-escalate", round=item.current_round,
                     fix="re-plan" if replan else "note", facts=facts[:4], applied=True)
        state["events"].append(entry)
        self.recovery.log(entry)
        return True

    def _reopen_answer(self, item, answer):
        """A finished record is reopened: the answer that stands (an earlier comparison's kept answer, else the given
        one) is what the repaired run is compared against, and the comparison runs again."""
        if item.recovery.get("compared"):
            item.recovery["reopened_after_compare"] = item.recovery.get("reopened_after_compare", 0) + 1
        standing = item.recovery.pop("final_answer_override", None) or answer
        item.recovery["compared"] = False
        return standing

    def _runaway_turn(self, item):
        from ..models.qwen_client import FINISH_KEY, LENGTH_RETRY_KEY
        last = item.conversation[-1] if item.conversation else {}
        cut = isinstance(last, dict) and (last.get(FINISH_KEY) == "length" or last.get(LENGTH_RETRY_KEY))
        long_reply = (isinstance(last, dict) and last.get("role") == "assistant"
                      and not cut and _long_turn_broke_off(str(last.get("content") or "")))
        if not cut and not long_reply:
            return None
        state = recovery_state(item)
        state["runaway_turns"] = state.get("runaway_turns", 0) + 1
        entry = dict(record=(item.meta_data or {}).get("idx"), kind="runaway-turn", round=item.current_round,
                     count=state["runaway_turns"], applied=True)
        if long_reply:
            entry["kind"] = "long-turn"
        if state["runaway_turns"] == 1 and state["replans"] < MAX_REPLANS:
            item.recovery["pending_replan"] = LONG_TURN_REPLAN_NOTE if long_reply else RUNAWAY_REPLAN_NOTE
            entry["applied_fix"] = "re-plan"
        else:
            entry["applied_fix"] = "act now"
        state["events"].append({k: entry[k] for k in ("kind", "round", "count", "applied", "applied_fix")})
        self.recovery.log(entry)
        return fill_roles(LONG_TURN_NOTE if long_reply else RUNAWAY_NOTE)

    def _provenance_note(self, item, api_name, api_params):
        from ..reviewer_triggers import PROVENANCE_NOTE, provenance_problems
        earlier = [str(r.get("full_text") or r.get("text") or "") if isinstance(r, dict) else str(r)
                   for r in item.tool_response or []]
        context = str((item.meta_data or {}).get("text", "")) + "\n" + "\n".join(
            str(s.get("instruction", "")) for s in item.approved_global_plan or [])
        try:
            problems = provenance_problems(context, earlier, api_params)
        except Exception as error:
            logger.error(f"provenance check failed: {error}")
            return None
        if not problems:
            return None
        what = " and ".join(sorted({kind for kind, _ in problems}))
        examples = "; ".join(str(value)[:60] for _, value in problems[:3])
        state = recovery_state(item)
        entry = dict(record=(item.meta_data or {}).get("idx"), kind="provenance-note", round=item.current_round,
                     tool=api_name, problems=[[k, str(v)[:80]] for k, v in problems[:5]], applied=True)
        state["events"].append({k: entry[k] for k in ("kind", "round", "tool", "problems", "applied")})
        self.recovery.log(entry)
        return PROVENANCE_NOTE.format(what=what, examples=examples)

    def _posthoc_answer_rules(self, item):
        recovery = item.recovery or {}
        if (item.status != "finished" or not item.model_response
                or item.current_round >= item.max_rounds - 1):
            return False
        from .. import code_checks, tool_schemas
        standing = recovery.get("final_answer_override") or self.manager.extract_final_answer(item.model_response[-1])
        done = recovery.setdefault("posthoc_done", [])
        try:
            run = code_checks.norm(dict(meta_data=item.meta_data, tool_cfg=item.tool_cfg,
                                        tool_response=item.tool_response, model_response=item.model_response,
                                        recovery=recovery, final_answer=standing))
        except Exception as error:
            logger.error(f"posthoc rules: record view failed: {error}")
            return False
        for rule, check, fix in code_checks.ANSWER_RULES:
            if rule in done:
                continue
            try:
                found = check(run, tool_schemas.TOOL_SCHEMA_BY_NAME)
            except Exception as error:
                logger.error(f"posthoc rule {rule} failed: {error}")
                continue
            if not found:
                continue
            done.append(rule)
            state = recovery_state(item)
            entry = dict(record=(item.meta_data or {}).get("idx"), kind="posthoc-rule", rule=rule, round=item.current_round,
                         evidence=found.get("evidence"), note=found.get("note"), applied=True)
            if fix == "re-plan" and state["replans"] >= MAX_REPLANS:
                fix = "re-answer"
            item.recovery.update(original_answer=self._reopen_answer(item, standing), final_error=f"{rule}: {found.get('evidence')}")
            item.recovery.update(reopen_note=found.get("note") or "", reopen_rounds=len(item.tool_cfg or []))
            item.status = "processing"
            item.current_round += 1
            if fix == "re-plan":
                item.recovery["pending_replan"] = found["note"]
                item.recovery["final_feedback"] = "Re-planning."
            else:
                item.recovery["final_feedback"] = found["note"]
            entry["applied_fix"] = fix
            state["events"].append({k: entry.get(k) for k in ("kind", "rule", "round", "evidence", "note", "applied",
                                                              "applied_fix")})
            self.recovery.log(entry)
            return True
        return False

    def _prescribed_revision(self, item, recovery, revised):
        if recovery.get("reopen_rounds") is None:
            return None
        from ..reviewer_triggers import run_view
        from ..code_checks import prescribed_revision
        n = recovery["reopen_rounds"]
        after = run_view(dict(meta_data=item.meta_data, tool_cfg=(item.tool_cfg or [])[n:],
                              tool_response=(item.tool_response or [])[n:],
                              model_response=(item.model_response or [])[n:]))["calls"]
        return prescribed_revision(recovery.get("reopen_note", ""), after, recovery["original_answer"], revised)

    def _final_compare(self, item):
        """After a repair, once the record has finished again: keep the revised answer only if the comparison prefers
        it; a repaired run that ended without an answer keeps the original."""
        recovery = item.recovery or {}
        if "original_answer" not in recovery or recovery.get("compared"):
            return
        if not item.model_response or not self.manager.check_terminate(item.model_response[-1]):
            self._restore_original(item, "the repaired run ended without an answer")
            return
        revised = self.manager.extract_final_answer(item.model_response[-1])
        record = dict(meta_data=item.meta_data, tool_cfg=item.tool_cfg, tool_response=item.tool_response,
                      model_response=item.model_response)
        prescribed = self._prescribed_revision(item, recovery, revised)
        nulled = self._nulled_values(recovery["original_answer"], revised)
        guarded = None if nulled else (self._compare_guards(item, recovery["original_answer"], revised)
                                       or keep_original_guards(item, recovery["original_answer"], revised))
        if nulled:
            choice, text = "ORIGINAL", f"compare_null_guard: the revised answer sets to null {nulled}"
        elif guarded:
            choice, text = guarded
        elif prescribed:
            choice, text = prescribed, "prescribed values used"
        else:
            choice, text = self.recovery.final_compare(record, recovery["original_answer"], revised,
                                                       recovery.get("final_error", ""))
        recovery["compared"] = True
        if choice == "ORIGINAL":
            recovery["final_answer_override"] = recovery["original_answer"]
        entry = dict(record=(item.meta_data or {}).get("idx"), kind="E4-compare", choice=choice, revised=revised,
                     original=recovery["original_answer"], answer=text, applied=choice == "REVISED")
        recovery.setdefault("events", []).append({k: entry[k] for k in ("kind", "choice", "applied")})
        self.recovery.log(entry)

    @staticmethod
    def _nulled_values(original, revised):
        from ..recovery_agent import _answer_object
        a, b = _answer_object(original), _answer_object(revised)
        if not isinstance(a, dict) or not isinstance(b, dict):
            return []
        empty = lambda v: v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a"))
        return [k for k, v in a.items() if not empty(v) and empty(b.get(k))]

    def _compare_guards(self, item, original, revised):
        from .. import code_checks
        record = dict(meta_data=item.meta_data, tool_cfg=item.tool_cfg, tool_response=item.tool_response)
        try:
            found = code_checks.fallback_replaced(str((item.meta_data or {}).get("text") or ""),
                                                  code_checks.tool_texts(record), original, revised)
            if found:
                return "ORIGINAL", (f"assumption_guard: a tool printed {found['quantity']} for the items the answer "
                                    f"uses; the question's fallback ('{found['clause']}') applies only when no tool "
                                    "returned that value.")
            filled = code_checks.fill_null_values(record, original, revised)
            if filled:
                return "REVISED", (f"fill_null_guard: the revision gives a tool-measured value for {', '.join(filled)}, "
                                   "which the original left null, and keeps every other value.")
        except Exception as error:
            logger.error(f"keep-or-revise guard failed: {error}")
        return None

    def _call_context(self, item, kind, event=None):
        meta = item.meta_data or {}
        return dict(question=question_of(meta), event=event, kind=kind,
                    context=str(meta.get("model_input") or "") + "\n" + str(meta.get("text") or ""))

    def _no_action_loop(self, item, failed):
        last = item.conversation[-1] if item.conversation else {}
        if not (isinstance(last, dict) and last.get("role") == "assistant"):
            return None
        state = recovery_state(item)
        rounds = state.setdefault("no_action_rounds", [])
        rounds.append(item.current_round)
        n = 1
        while item.current_round - n in rounds:
            n += 1
        if n < 2:
            return None
        what = _no_action_loop_what(last, str(last.get("content") or ""), failed)
        entry = dict(record=(item.meta_data or {}).get("idx"), kind="no-action-loop", round=item.current_round, count=n,
                     what=what, applied=True)
        state["events"].append({k: entry[k] for k in ("kind", "round", "count", "applied")})
        self.recovery.log(entry)
        return fill_roles(NO_ACTION_LOOP_NOTE.format(n=n, what=what))

    def _layer_count_rewrite(self, item, state, record):
        from .. import code_checks
        from ..recovery_agent import _answer_object
        answer = record.get("final_answer")
        try:
            hard = code_checks.layer_count_hard(record, _answer_object(answer), str((item.meta_data or {}).get("text") or ""))
        except Exception as error:
            logger.error(f"layer_count failed: {error}")
            return False
        if not hard:
            return False
        text = str(answer or "")
        for h in hard:
            text = code_checks.layer_count_set(text, h["key"], h["count"])
        if text == str(answer or ""):
            return False
        item.recovery["final_answer_override"] = text
        entry = dict(record=(item.meta_data or {}).get("idx"), kind="answer-check", round=item.current_round,
                     findings=[{"check": "layer_count", "evidence": h["evidence"]} for h in hard],
                     note=" ".join(h["note"] for h in hard), applied=True, applied_fix="code re-answer", answer=text)
        state["events"].append({k: entry[k] for k in ("kind", "round", "findings", "applied", "applied_fix")})
        self.recovery.log(entry)
        return True

    def _search_name_crash_note(self, item, api_name, raw_params, response):
        if response_status(response) == "ok":
            return ""
        from ..reviewer_triggers import search_name_crash_note
        try:
            found = search_name_crash_note(api_name, raw_params, response_text(response))
        except Exception as error:
            logger.error(f"search_name_crash_note failed: {error}")
            return ""
        if not found:
            return ""
        recovery = recovery_state(item)
        done = recovery.setdefault("call_rules_done", [])
        if "search_name_crash_note" not in done:
            done.append("search_name_crash_note")
            entry = dict(record=(item.meta_data or {}).get("idx"), kind="call-rule", when="after", round=item.current_round,
                         call=short_call(api_name, raw_params), note=found, applied=True, rule="search_name_crash_note")
            recovery["events"].append(entry)
            self.recovery.log(entry)
        return found

    def _restore_original(self, item, why):
        """After a repair: keep the original answer (the stored record's final answer is overridden)."""
        recovery = item.recovery or {}
        if "original_answer" in recovery and not recovery.get("compared"):
            recovery.update(compared=True, final_answer_override=recovery["original_answer"])
            recovery.setdefault("events", []).append(dict(kind="E4-compare", choice="ORIGINAL", why=why))

    def _review(self, item, kind, event, tool):
        """Ask the reviewer (within the record's budget); None when the budget is used."""
        recovery = recovery_state(item)
        if recovery["reviews"] >= MAX_REVIEWS:
            return None
        recovery["reviews"] += 1
        if recovery.get("replans", 0) >= MAX_REPLANS:
            event = f"{event} (No re-plan is left for this question: choose accept or re-execute.)"
        snap = recovery_snapshot(item, kind, event, tool)
        entry = self.recovery.review(snap)
        recovery["events"].append(entry)
        return entry

    def _apply_review(self, item, entry):
        """Apply a review: a checked replacement call (name, arguments) to run now, or a pending re-plan (done before
        the executor's next turn); None otherwise. The entry is logged either way."""
        if entry is None:
            return None
        decision = entry.get("decision") or {}
        replacement = None
        if decision.get("decision") == "re-execute":
            checked, reason = checked_call(decision, self.available_models, recovery_state(item)["tried"],
                                           **self._call_context(item, entry.get("kind"), entry.get("event")))
            if checked:
                replacement = checked
                entry.update(applied=True, rewritten_turn=rewrite_last_turn(item, *checked))
            else:
                entry["not_applied"] = reason
        elif decision.get("decision") == "re-plan":
            from ..reviewer_triggers import absence_replan_accept
            accepted = absence_replan_accept(entry)
            if accepted:
                entry["not_applied"] = accepted
            elif recovery_state(item)["replans"] < MAX_REPLANS:
                recovery_state(item)["pending_replan"] = str(decision.get("note") or "").strip()
                entry["applied"] = True
            else:
                entry["not_applied"] = "re-plan budget used"
        self.recovery.log(entry)
        return replacement

    def batch_get_tool_response(self):
        for item in self.manager.get_current_batch():
            if item.model_response is None or item.status != "processing":
                continue
            tool_cfg = item.tool_cfg[item.current_round - 1]
            assert len(item.tool_cfg) == item.current_round
            if not tool_cfg:
                item.tool_response.append(None)
                continue
            try:
                assert len(tool_cfg) == 1, "Only one tool is supported for now, but got: {}".format(tool_cfg)
                api_name = tool_cfg[0].get("API_name", tool_cfg[0].get("api_name", ""))
                if (item.recovery or {}).get("fallback_feedback"):
                    item.tool_response.append({"text": item.recovery.pop("fallback_feedback"), "error_code": 0,
                                               "recovery_feedback": True})
                    continue
                if api_name == "Terminate" and (item.recovery or {}).get("final_call"):
                    # Answer-check repair: the Terminate turn is replaced by the concrete call, which runs below.
                    api_name, repair = item.recovery.pop("final_call")
                    recovery_state(item)["repair_call_now"] = True
                    item.recovery["handoff_now"] = item.recovery.pop("final_call_note", None)
                    rewrite_last_turn(item, api_name, repair)
                    tool_cfg = [{"API_name": api_name, "API_params": copy.deepcopy(repair)}]
                    item.tool_cfg[item.current_round - 1] = tool_cfg
                if api_name == "Terminate" and (item.recovery or {}).get("final_feedback"):
                    # The answer check reopened the record: the reviewer's feedback is this round's observation.
                    item.tool_response.append({"text": item.recovery.pop("final_feedback"), "error_code": 0,
                                               "recovery_feedback": True})
                    continue
                if api_name not in self.available_models:
                    if api_name == "Terminate":
                        logger.info("Terminate: the record is finished")
                        continue
                    logger.error(f"API_name {api_name} not in available models, {self.available_models}")
                    unavailable_response = dict(text=f"There is no tool named {api_name}.", error_code=1)
                    if api_name == "AddPoisLayer":
                        unavailable_response = self._handle_addpois_model_retry_result(item, unavailable_response)
                    item.tool_response.append(unavailable_response)
                    self._log_call(item, api_name, tool_cfg[0].get("api_params", tool_cfg[0].get("API_params", {})),
                                   unavailable_response, ran=False, slot=True)
                    continue

                raw_params = tool_cfg[0].get("api_params", tool_cfg[0].get("API_params", {}))
                tool_response, api_name, api_params = self._run_call(item, api_name, raw_params)
                if api_name == "AddPoisLayer":
                    tool_response = self._handle_addpois_model_retry_result(item, tool_response)
                canonical_response = isinstance(tool_response, dict) and set(tool_response) >= {"result", "error"}
                if canonical_response:
                    canonical_result = tool_response.get("result")
                    res_text = canonical_result.get("text") if isinstance(canonical_result, dict) else None
                    if res_text is None and canonical_result is not None:
                        res_text = json.dumps(canonical_result, ensure_ascii=False)
                else:
                    res_text = tool_response.get("text")
                call_succeeded = self._tool_call_succeeded(tool_response)
                if call_succeeded:
                    remember_resources(item, tool_response)
                    if api_name in ANNOTATION_TOOLS:
                        remember_annotation(item, api_params.get("image"), tool_response)

                # Long tool text is fitted to what the executor is shown (tool_text.py): whole rows, list elements or
                # sentences, a note saying how much is shown. The uncut text is kept as "full_text" for the reviewer.
                ext_limit = external_text_limit(item, res_text)
                if ext_limit:
                    fitted_text, cut = fit_tool_text(res_text, prose_limit=ext_limit, list_limit=ext_limit)
                elif data_list_limit(api_name):
                    fitted_text, cut = fit_tool_text(res_text, list_limit=data_list_limit(api_name))
                else:
                    fitted_text, cut = fit_tool_text(res_text)
                if cut is not None:
                    if canonical_response and isinstance(tool_response.get("result"), dict):
                        tool_response["result"]["text"] = fitted_text
                    elif not canonical_response:
                        tool_response["text"] = fitted_text
                    tool_response["full_text"] = res_text
                    tool_response["text_cut"] = cut
                note = self._provenance_note(item, api_name, api_params)
                if note and canonical_response and isinstance(tool_response.get("result"), dict):
                    tool_response["result"]["text"] = f"{tool_response['result'].get('text') or ''}\n{note}"
                elif note and not canonical_response:
                    tool_response["text"] = f"{tool_response.get('text') or ''}\n{note}"
                handoff = self._repair_handoff(item)
                if handoff and canonical_response and isinstance(tool_response.get("result"), dict):
                    tool_response["result"]["text"] = f"{tool_response['result'].get('text') or ''}\n{handoff}"
                elif handoff and not canonical_response:
                    tool_response["text"] = f"{tool_response.get('text') or ''}\n{handoff}"
                logger.info(f"The {api_name} call {'succeeded' if call_succeeded else 'failed'}")
                item.tool_response.append(copy.deepcopy(tool_response))
            except Exception as e:
                logger.error(f"[Tool Error] {api_name} failed. Reason: {e}\n")
                error_response = dict(text=f"Tool {api_name} failed : {e}", error_code=1)
                handoff = self._repair_handoff(item)
                if handoff:
                    error_response["text"] = f"{error_response['text']}\n{handoff}"
                if api_name == "AddPoisLayer":
                    error_response = self._handle_addpois_model_retry_result(item, error_response)
                item.tool_response.append(error_response)
                logged = [x for x in item.call_log if x.get("round") == item.current_round and x.get("slot")]
                if logged:     # the call was logged before the failure: its round result is this error
                    logged[-1].update(status=response_status(error_response), error_code=1)
                else:
                    first = tool_cfg[0] if isinstance(tool_cfg, list) and tool_cfg and isinstance(tool_cfg[0], dict) else {}
                    self._log_call(item, api_name, first.get("api_params", first.get("API_params", {})),
                                   error_response, slot=True)

    def extract_actions(self, text: str):
        try:
            actions_pattern = r'"actions"\s*:\s*(\[(?:[^\[\]]|\[(?:[^\[\]]|\[(?:[^\[\]]|\[[^\[\]]*\])*\])*\])*\])'
            actions_match = re.search(actions_pattern, text)
            if not actions_match:
                actions_list = actions_by_json(text)       # e.g. arguments nested deeper than the pattern above
                if actions_list is not None:
                    return action_extra_keys(actions_list), None
                return None, "No action found."
            return action_extra_keys(json.loads(actions_match.group(1))), None
        except Exception as e:
            actions_list = actions_by_json(text)           # e.g. a bracket inside a string argument
            if actions_list is not None:
                return action_extra_keys(actions_list), None
            repaired = action_brace_repair(text)
            if repaired is not None:
                return repaired, None
            logger.info(f"Invalid action format.: {e}")
            return None, "Invalid action format."

    def batch_parse_tool_config(self):
        for item in self.manager.get_current_batch():
            model_response = item.model_response[item.current_round - 1]
            assert len(item.model_response) == item.current_round
            if model_response is None or item.status != "processing":
                continue
            tool_cfg = None
            try:
                actions, action_parse_error = self.extract_actions(model_response)
                if actions is not None:
                    action = actions[0]
                    assert "name" in action and "arguments" in action, "missing 'name' or 'arguments' in the parsed action."
                    action_parse_error = None
                    tool_cfg = [{"API_name": action["name"], "API_params": action["arguments"]}]
            except Exception as e:
                logger.info(f"Invalid action format.: {e}")
                action_parse_error = "Invalid action format."
                tool_cfg = None
            if tool_cfg is None:
                failed = action_parse_error
                runaway = self._runaway_turn(item)
                if runaway:
                    action_parse_error = runaway
                loop = self._no_action_loop(item, failed)
                if loop:
                    action_parse_error = loop
            item.action_parse_error.append(action_parse_error if item.current_round != 1 else None)
            item.tool_cfg.append(tool_cfg)

    def batch_inference(self, records, store):
        """Run every record (one at a time) to the end and pass each finished record to `store`."""
        records = iter(records)
        self.manager.append_item_to_full(records)
        current_batch = self.manager.get_current_batch()
        self.tp_model.generate(current_batch)
        self.manager.update_item_status()
        self._final_checks()
        while len(current_batch) > 0:
            for result in self.manager.pop_qualified_items():
                store(result)
            self.batch_parse_tool_config()
            self.batch_get_tool_response()
            self.batch_tool_response_to_next_round_input()
            for result in self.manager.pop_qualified_items():
                store(result)
            self.manager.append_item_to_full(records)
            current_batch = self.manager.get_current_batch()
            if not current_batch:
                break
            self.tp_model.generate(current_batch)
            self.manager.update_item_status()
            self._final_checks()
        assert len(self.manager.get_current_batch()) == 0
