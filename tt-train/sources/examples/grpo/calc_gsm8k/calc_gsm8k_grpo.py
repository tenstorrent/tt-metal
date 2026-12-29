#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""GRPO on Calc-gsm8k with the calculator tool, from a tool-calling SFT checkpoint of Qwen3-1.7B-Base."""

import argparse
import json
import logging
import os

from ttml.common.config import DeviceConfig, TrainingConfig, get_model_config, load_config
from ttml.common.utils import get_tt_metal_runtime_root, set_seed
from ttml.trainers import GRPOTrainer, TrainerCallback, get_grpo_config

from calc_gsm8k_utils import (
    calculator,
    correctness_reward,
    load_calc_gsm8k,
    no_answer_penalty,
    repeated_call_penalty,
    tool_call_stats,
    tool_use_reward,
)


class CompletionsWriter(TrainerCallback):
    """Appends the full text of each logged completion to <output_dir>/completions.jsonl, one line per completion,
    and adds the tool_call_stats of the logged completions to the step metrics.

    The trainer passes completions only when grpo_config.log_completions is set, and at most num_completions_to_print.
    """

    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.path = os.path.join(output_dir, "completions.jsonl")

    def on_train_begin(self, trainer):
        os.makedirs(self.output_dir, exist_ok=True)

    def on_step_end(self, trainer, step, *args, **kwargs):
        metrics = trainer.metrics
        metrics.update(tool_call_stats(metrics.get("completions", []), metrics.get("tool_responses", [])))
        rows = zip(metrics.get("prompts", []), metrics.get("completions", []), metrics.get("rewards", []))
        with open(self.path, "a") as f:
            for i, (prompt, completion, reward) in enumerate(rows):
                f.write(
                    json.dumps({"step": step, "index": i, "reward": reward, "prompt": prompt, "completion": completion})
                    + "\n"
                )


def parse_args():
    parser = argparse.ArgumentParser(description="GRPO calc-gsm8k tool-calling example")
    parser.add_argument(
        "--config",
        default="tt-train/configs/training_configs/grpo_calc_gsm8k_qwen3_1p7b_remote_sync.yaml",
        help="Training config path, relative to TT_METAL_RUNTIME_ROOT or absolute.",
    )
    args, _ = parser.parse_known_args()
    return args


if __name__ == "__main__":
    logging.basicConfig(
        level=os.environ.get("GRPO_LOGLEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )

    args = parse_args()

    tt_metal_root = get_tt_metal_runtime_root()
    config_path = args.config if os.path.isabs(args.config) else os.path.join(tt_metal_root, args.config)
    raw = load_config(config_path)
    training_config = TrainingConfig(raw)
    set_seed(training_config.seed)

    grpo_config = get_grpo_config(raw)

    grpo_trainer = GRPOTrainer(
        transformer_config=get_model_config(training_config.model_config),
        device_config=DeviceConfig(raw),
        model_source=raw["training_config"]["model_source"],
        dataset_func=lambda: load_calc_gsm8k("train").shuffle(seed=training_config.seed),
        config=grpo_config,
        reward_funcs=[correctness_reward, tool_use_reward, no_answer_penalty, repeated_call_penalty],
        optimizer_dict=raw["training_config"]["optimizer"],
        tools=[calculator],
        callbacks=[CompletionsWriter(grpo_config.output_dir)],
    )
    grpo_trainer.train()
    logging.info("CALC-GSM8K GRPO TRAINING COMPLETE")
