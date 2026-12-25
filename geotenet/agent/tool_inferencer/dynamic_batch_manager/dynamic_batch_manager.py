"""The records being run and the state of each (conversation, calls, results, reviewer state)."""
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List

from ...action_json import actions_by_json


@dataclass
class DynamicBatchItem:
    max_rounds: int
    current_round: int
    status: str = "pending"   # pending, processing, finished
    meta_data: Dict = field(default=None)
    conversation: object = field(default=None)
    model_response: List[str] = field(default_factory=list)
    tool_cfg: List[str] = field(default_factory=list)
    tool_response: List[str] = field(default_factory=list)
    action_parse_error: List[str] = field(default_factory=list)
    new_round_input: List[str] = field(default_factory=list)
    gpkg: str = field(default_factory=str)
    img: str = field(default_factory=str)
    cached_gpkg: str = field(default_factory=str)
    cached_layers: Dict[str, str] = field(default_factory=dict)
    runtime_images: List[str] = field(default_factory=list)
    runtime_gpkgs: List[str] = field(default_factory=list)
    # DrawBox/AddText: picture -> its latest annotated copy, and annotated copy -> the picture it was drawn on.
    annotated_images: Dict[str, str] = field(default_factory=dict)
    annotation_sources: Dict[str, str] = field(default_factory=dict)
    cached_gpkg_contexts: Dict = field(default_factory=dict)
    thinker_raw_response: str = field(default_factory=str)    # the planner's raw reply
    thinker_response: Dict = field(default_factory=dict)      # the planner's message as received
    approved_global_plan: object = field(default_factory=list)
    executor_initial_prompt: str = field(default_factory=str)
    thinker_done: bool = False
    executor_initialized: bool = False
    # A record may end early after repeated AddPoisLayer failures (base_inferencer.ADDPOIS_MODEL_RETRIES).
    evaluation_abort_reason: str = field(default_factory=str)
    addpois_model_retries_used: int = 0
    addpois_model_retry_pending: bool = False
    # The reviewer's state (recovery_agent.py): reviews, tried calls, budgets, a pending re-plan, events.
    recovery: Dict = field(default_factory=dict)
    # Every tool call of the run, in order, with its own outcome (base_inferencer._log_call). When the reviewer runs
    # another call instead of the executor's, the round's tool_cfg keeps the executor's call and tool_response the
    # result of the call that ran (what the executor and the reviewer are shown); the scorers read the calls that
    # ran from here (call_log.py).
    call_log: List[Dict] = field(default_factory=list)


class DynamicBatchManager():
    def __init__(self, batch_size, max_rounds, generate_conversation_fn):
        self.dynamic_batch = []
        self.batch_size = batch_size
        self.max_rounds = max_rounds
        self.generate_conversation_fn = generate_conversation_fn

    def extract_action(self, text: str):
        try:
            actions_pattern = r'"actions"\s*:\s*(\[(?:[^\[\]]|\[(?:[^\[\]]|\[(?:[^\[\]]|\[[^\[\]]*\])*\])*\])*\])'
            actions_match = re.search(actions_pattern, text)
            if not actions_match:
                return actions_by_json(text)
            return json.loads(actions_match.group(1))
        except Exception as e:
            actions_list = actions_by_json(text)
            if actions_list is None:
                print(f"Error extracting actions list: {e}")
            return actions_list

    def extract_final_answer(self, final_response: str):
        res = ""
        actions = self.extract_action(final_response)
        if actions:
            action = actions[0]
            if not isinstance(action, dict):
                return res
            if (action.get("name") == "Terminate" and isinstance(action.get("arguments"), dict)
                    and "ans" in action["arguments"]):
                ans = action["arguments"]["ans"]
                return ans.strip() if isinstance(ans, str) else ans
        return res

    def check_terminate(self, response: str):
        actions = self.extract_action(response)
        if actions:
            action = actions[0]
            if "name" in action and "arguments" in action:
                if action["name"] == "Terminate":
                    return True
        return False

    def pop_qualified_items(self):
        """The finished records (as dicts with their final answer), removed from the batch."""
        res, new_batch = [], []
        for item in self.dynamic_batch:
            if item.status == "finished":
                item = asdict(item)
                final_model_output = item["model_response"][-1] if item["model_response"] else ""
                final_answer = self.extract_final_answer(final_model_output)
                override = (item.get("recovery") or {}).get("final_answer_override")
                if override is not None:
                    final_answer = override   # the reviewer kept the original answer after a repair
                item["final_answer"] = final_answer
                res.append(item)
            else:
                new_batch.append(item)
        self.dynamic_batch = new_batch
        return res

    def append_item(self, meta_data: Dict):
        if len(self.dynamic_batch) >= self.batch_size:
            raise ValueError("Batch is full")
        candidate_item = DynamicBatchItem(max_rounds=self.max_rounds, current_round=0, meta_data=meta_data,
                                          status="pending")
        candidate_item.conversation = self.generate_conversation_fn(
            text=meta_data.get("model_input", meta_data["text"]), role="user")
        self.dynamic_batch.append(candidate_item)

    def append_item_to_full(self, records):
        while len(self.dynamic_batch) < self.batch_size:
            try:
                self.append_item(next(records))
            except Exception:
                break

    def get_current_batch(self):
        return self.dynamic_batch

    def update_item_status(self):
        """After the executor's turn: a record that reached its round limit or answered is finished."""
        for item in self.dynamic_batch:
            if item.status == "pending":
                if item.current_round == item.max_rounds or self.check_terminate(item.model_response[-1]):
                    item.status = "finished"
                else:
                    item.current_round += 1
                    item.status = "processing"
            elif item.status == "processing":
                if item.current_round == item.max_rounds or self.check_terminate(item.model_response[-1]):
                    item.status = "finished"
                else:
                    item.current_round += 1
            elif item.status != "finished":
                raise ValueError(f"Invalid status {item.status}")
