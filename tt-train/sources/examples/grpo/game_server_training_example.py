#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Trains a LoRA with GRPO on games from a game server. The server decides which game is played.

The default config is for tic-tac-toe. See game_server/README.md for the setup.
"""

import argparse
import logging
import os

import ttml
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from ttml.common.config import load_config
from ttml.common.utils import get_tt_metal_runtime_root, initialize_device, set_seed
from ttml.models import RunnerType
from ttml.modules import LoraConfig
from ttml.trainers import get_grpo_config

from game_server.specs import GameServerSpec, LoraSyncSpec
from game_server.trainer import ConnectionServerGRPOTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="GRPO on games from a game server")
    parser.add_argument(
        "--config",
        default="tt-train/configs/training_configs/grpo_tic_tac_toe_qwen3_4b.yaml",
        help="Training config path, relative to TT_METAL_RUNTIME_ROOT or absolute.",
    )
    parser.add_argument(
        "--sync-to",
        help="Where to copy the LoRAs on the server's machine, e.g. user@host:/loras. Each run gets its own folder "
        "there. Leave it out if the server runs on this machine.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    raw = load_config(os.path.join(get_tt_metal_runtime_root(), args.config))
    training_config = raw["training_config"]
    grpo_config = get_grpo_config(raw)
    set_seed(training_config["seed"])

    # Check all settings before the slow part: opening the device and loading the model.
    server = GameServerSpec(**raw["game_server_config"])
    run_name = os.path.basename(os.path.normpath(grpo_config.output_dir))
    lora_sync = LoraSyncSpec(
        adapter_dir=os.path.join(grpo_config.output_dir, "adapters"),
        base_model=training_config["model_source"],
        sync_to=f"{args.sync_to.rstrip('/')}/{run_name}" if args.sync_to else None,
    )
    model_dir = snapshot_download(training_config["model_source"])
    model_spec = ttml.models.check_hf(
        model_dir,
        max_sequence_length=grpo_config.max_completion_length,
        lora=LoraConfig(**raw["lora_config"]),
        runner_type=RunnerType.MemoryEfficient,
    )

    initialize_device(raw)
    games_per_step = grpo_config.per_device_train_batch_size * grpo_config.gradient_accumulation_steps
    trainer = ConnectionServerGRPOTrainer(
        ttml.models.from_hf(model_spec),
        AutoTokenizer.from_pretrained(model_dir),
        grpo_config,
        server=server,
        lora_sync=lora_sync,
        num_batches=grpo_config.prompts_to_train // games_per_step,
        optimizer_dict=training_config["optimizer"],
    )
    trainer.train()
    logging.info("Training finished. The LoRAs are in %s", lora_sync.adapter_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    main()
