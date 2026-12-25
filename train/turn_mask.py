"""Context-only assistant turns ({"train": false}): kept in the conversation, masked from the loss."""
from datasets import load_dataset

from sft_data import CONTEXT_ONLY


def context_only_ordinals(data_files, split):
    """Per row (dataset order): the 0-based ordinals, among the row's assistant messages, of the context-only ones."""
    raw = load_dataset("json", data_files=data_files, split=split)
    if "messages" not in raw.column_names:
        return [[] for _ in range(len(raw))]
    out = []
    for messages in raw["messages"]:
        assistants = [m for m in messages or [] if m.get("role") == "assistant"]
        out.append([k for k, m in enumerate(assistants) if m.get(CONTEXT_ONLY) is False])
    return out


def _find_all(seq, pattern):
    n, p, first = len(seq), len(pattern), pattern[0]
    return [i for i in range(n - p + 1) if seq[i] == first and seq[i:i + p] == pattern]


def mask_turns(input_ids, labels, ordinals, response_ids, instruction_ids, n_assistant):
    """labels with the assistant turns listed in ordinals set to -100: from the end of the k-th response marker to the
    start of the next instruction marker (or the end). The row must hold exactly n_assistant response markers."""
    starts = _find_all(input_ids, response_ids)
    if len(starts) != n_assistant:
        raise ValueError(f"row has {len(starts)} assistant markers, its messages have {n_assistant} assistant turns")
    users = _find_all(input_ids, instruction_ids)
    labels = list(labels)
    for k in ordinals:
        a = starts[k] + len(response_ids)
        b = next((u for u in users if u > a), len(input_ids))
        labels[a:b] = [-100] * (b - a)
    return labels


def apply(dataset, data_files, split, tokenizer, response_part, instruction_part):
    """Mask the context-only turns of a tokenized dataset that already has labels (after train_on_responses_only)."""
    ordinals = context_only_ordinals(data_files, split)
    if not any(ordinals):
        return dataset, 0
    if len(ordinals) != len(dataset):
        raise ValueError(f"tokenized dataset has {len(dataset)} rows, the data file {len(ordinals)}")
    raw = load_dataset("json", data_files=data_files, split=split)
    n_assist = [sum(1 for m in messages if m.get("role") == "assistant") for messages in raw["messages"]]
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)   # a processor holds its text tokenizer
    response_ids = tokenizer.encode(response_part, add_special_tokens=False)
    instruction_ids = tokenizer.encode(instruction_part, add_special_tokens=False)

    def one(example, idx):
        if not ordinals[idx]:
            return {"labels": example["labels"]}
        return {"labels": mask_turns(example["input_ids"], example["labels"], ordinals[idx], response_ids,
                                     instruction_ids, n_assist[idx])}

    return dataset.map(one, with_indices=True), sum(len(o) for o in ordinals)
