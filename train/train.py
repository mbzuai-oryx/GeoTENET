"""Train the GeoTENET planner or executor LoRA adapter on Qwen3.8-27B (Unsloth + TRL SFT; recipe in configs/<role>.yaml)."""

import unsloth  # noqa: F401  (must be imported before transformers / trl so that Unsloth can patch them)

import logging
import math
import os
import sys
from dataclasses import dataclass
from typing import List, Optional

import torch
import yaml
from datasets import load_dataset
from transformers import HfArgumentParser, TrainerCallback, set_seed
from transformers.trainer_utils import IntervalStrategy
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

import turn_mask
from sft_data import record_messages

LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART = "<|im_start|>assistant\n"


@dataclass
class ScriptArguments:
    data_files: str
    role: str                                   # planner | executor: decides the chat-template arguments
    eval_files: Optional[str] = None
    dataset_train_split: str = "train"
    checkpoint_fractions: Optional[str] = None


@dataclass
class ModelArguments:
    model_name_or_path: str
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0


class FractionalCheckpointCallback(TrainerCallback):
    """Request checkpoints at fractions of the optimizer-step budget."""

    def __init__(self, fractions: List[float]):
        if not fractions:
            raise ValueError("At least one checkpoint fraction is required.")
        if any(fraction <= 0.0 or fraction > 1.0 for fraction in fractions):
            raise ValueError("Checkpoint fractions must be in the interval (0, 1].")
        self.fractions = sorted(set(fractions))
        self.milestones: List[int] = []
        self.saved_steps = set()

    def on_train_begin(self, args, state, control, **kwargs):
        if state.max_steps <= 0:
            raise ValueError("Fractional checkpointing requires a positive max_steps.")
        self.milestones = sorted({max(1, min(state.max_steps, math.ceil(state.max_steps * fraction)))
                                  for fraction in self.fractions})
        self.saved_steps = {milestone for milestone in self.milestones if milestone <= state.global_step}
        logging.getLogger(__name__).info("Checkpoint milestones for %d optimizer steps: %s", state.max_steps,
                                         self.milestones)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.milestones and state.global_step not in self.saved_steps:
            logging.getLogger(__name__).info("Saving the checkpoint at optimizer step %d.", state.global_step)
            self.saved_steps.add(state.global_step)
            control.should_save = True
            control.should_evaluate = args.eval_strategy != "no" or getattr(args, "do_eval", False)
        return control

    def on_save(self, args, state, control, **kwargs):
        # The Trainer calls on_save once the checkpoint folder is fully written: a COMPLETE marker tells a resumed
        # run that the checkpoint is whole.
        folder = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if state.is_world_process_zero and os.path.isdir(folder):
            with open(os.path.join(folder, "COMPLETE"), "w") as handle:
                handle.write(f"{state.global_step}\n")
        return control


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S",
                        force=True)
    return logging.getLogger(__name__)


def build_dataset(data_files, split, formatting_func):
    raw = load_dataset("json", data_files=data_files, split=split)
    return raw.map(formatting_func, batched=True, remove_columns=raw.column_names)


def main(script_args, model_args, training_args):
    set_seed(training_args.seed)
    logger = setup_logging()
    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        logger.info(f"Model args: {model_args}")
        logger.info(f"Script args: {script_args}")
        logger.info(f"Training args: {training_args}")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_args.model_name_or_path,
        max_seq_length=training_args.max_seq_length,
        load_in_4bit=False,
        load_in_16bit=True,
        load_in_8bit=False,
        full_finetuning=False,
        device_map={"": local_rank},
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=model_args.lora_r,
        target_modules=LORA_TARGET_MODULES,
        lora_alpha=model_args.lora_alpha,
        lora_dropout=model_args.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=training_args.seed,
        max_seq_length=training_args.max_seq_length,
    )
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("The tokenizer has no chat_template; the model-native template is required.")

    role = script_args.role
    if role not in ("planner", "executor"):
        raise ValueError("--role must be planner or executor")
    thinks = role == "planner"
    template_kwargs = dict(enable_thinking=thinks, preserve_thinking=True, reasoning_effort="medium" if thinks else "none")
    logger.info(f"role {role}: chat template arguments {template_kwargs}")

    def formatting_func(examples):
        texts = []
        columns = list(examples)
        for i in range(len(examples[columns[0]])):
            record = {column: examples[column][i] for column in columns}
            if record.get("role") not in (None, role):
                raise ValueError(f"a {record['role']} example in the {role} data")
            texts.append(tokenizer.apply_chat_template(record_messages(record), tokenize=False,
                                                       add_generation_prompt=False, **template_kwargs))
        return {"text": texts}

    train_dataset = build_dataset(script_args.data_files, script_args.dataset_train_split, formatting_func)
    eval_dataset = build_dataset(script_args.eval_files, "train", formatting_func) if script_args.eval_files else None
    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        logger.info("Loaded %d training records from %s", len(train_dataset), script_args.data_files)

    training_args.dataset_text_field = "text"
    training_args.do_train = True
    training_args.do_eval = eval_dataset is not None
    if eval_dataset is not None:
        training_args.eval_strategy = IntervalStrategy.NO   # evaluated by the checkpoint callback
        training_args.per_device_eval_batch_size = 1
    training_args.dataset_num_proc = 1
    checkpoint_fractions = None
    if script_args.checkpoint_fractions:
        checkpoint_fractions = [float(v.strip()) for v in script_args.checkpoint_fractions.split(",") if v.strip()]
        training_args.save_strategy = IntervalStrategy.NO   # the callback decides when to save

    trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=train_dataset, eval_dataset=eval_dataset,
                         args=training_args)
    # Loss only on assistant turns: every token after "<|im_start|>assistant\n" up to the next
    # "<|im_start|>user\n" (or the end of the sequence) is a label; the rest is -100.
    trainer = train_on_responses_only(trainer, instruction_part=INSTRUCTION_PART, response_part=RESPONSE_PART)
    trainer.train_dataset, n_ctx = turn_mask.apply(trainer.train_dataset, script_args.data_files,
                                                   script_args.dataset_train_split, tokenizer, RESPONSE_PART,
                                                   INSTRUCTION_PART)
    if eval_dataset is not None:
        trainer.eval_dataset, n_eval = turn_mask.apply(trainer.eval_dataset, script_args.eval_files, "train",
                                                       tokenizer, RESPONSE_PART, INSTRUCTION_PART)
        n_ctx += n_eval
    logger.info(f"context-only assistant turns masked: {n_ctx}")
    if checkpoint_fractions is not None:
        trainer.add_callback(FractionalCheckpointCallback(checkpoint_fractions))

    resume_from_checkpoint = getattr(training_args, "resume_from_checkpoint", None)
    if resume_from_checkpoint:
        resume_from_checkpoint = os.path.abspath(resume_from_checkpoint)
        if not os.path.isfile(os.path.join(resume_from_checkpoint, "trainer_state.json")):
            raise ValueError(f"resume_from_checkpoint must be a Trainer checkpoint folder: {resume_from_checkpoint}")
        logger.info("Resuming from %s", resume_from_checkpoint)
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    model_to_save = trainer.accelerator.unwrap_model(trainer.model)
    adapter_dir = os.path.join(training_args.output_dir, "lora_adapter")
    model_to_save.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    logger.info(f"Adapter saved to {adapter_dir}")


def _yaml_to_cli(path: str) -> List[str]:
    """A flat YAML mapping -> "--key value" arguments (command-line options override it)."""
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a mapping of option names to values.")
    arguments = []
    for key, value in config.items():
        if value is None:
            continue
        if isinstance(value, bool):
            value = "true" if value else "false"
        if isinstance(value, (list, tuple)):
            arguments += [f"--{key}"] + [str(item) for item in value]
        else:
            arguments += [f"--{key}", str(value)]
    return arguments


def parse_arguments(argv: List[str]):
    parser = HfArgumentParser((ScriptArguments, ModelArguments, SFTConfig))
    config_arguments = []
    if argv and argv[0].endswith((".yaml", ".yml")):
        config_arguments = _yaml_to_cli(argv[0])
        argv = argv[1:]
    return parser.parse_args_into_dataclasses(args=config_arguments + list(argv))


if __name__ == "__main__":
    main(*parse_arguments(sys.argv[1:]))
