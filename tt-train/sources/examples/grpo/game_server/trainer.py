# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A GRPO trainer that learns from the games of a game server."""

from __future__ import annotations

from typing import Any, List, Optional

from ttml.models import HfModel
from ttml.trainers.grpo_trainer import GRPOConfig, GRPOTrainer
from ttml.trainers.grpo_trainer.distributed import resolve_batch_layout

from .client import GameServerClient
from .lora_sync import LoraSync
from .rollout_source import GameServerRolloutSource
from .specs import GameServerSpec, LoraSyncSpec


class ConnectionServerGRPOTrainer(GRPOTrainer):
    """Trains a LoRA on games from a game server, which plays with each new version of it.

    Skips games longer than ``max_completion_length`` or played with a LoRA more than ``max_staleness`` steps old.
    """

    def __init__(
        self,
        hf_model: HfModel,
        tokenizer: Any,
        config: GRPOConfig,
        *,
        server: GameServerSpec,
        lora_sync: LoraSyncSpec,
        num_batches: int,
        optimizer_dict: dict,
        callbacks: Optional[List[Any]] = None,
    ) -> None:
        if hf_model.spec.lora_config is None:
            raise ValueError("ConnectionServerGRPOTrainer: the model has no LoRA. Pass 'lora' to ttml.models.from_hf.")
        model_limit = hf_model.spec.config.max_position_embeddings
        if config.max_completion_length > model_limit:
            raise ValueError(
                f"max_completion_length is {config.max_completion_length}, but the model was loaded for at most "
                f"{model_limit} tokens."
            )
        self._client = GameServerClient(server)
        self._lora_sync = LoraSync(lora_sync, self._client, hf_model.hf_spec)
        self._client.connect()
        try:
            self._lora_sync.check()
            games_per_step = config.per_device_train_batch_size * config.gradient_accumulation_steps
            source = GameServerRolloutSource(
                self._client,
                self._lora_sync,
                num_batches=num_batches,
                batch_size=games_per_step * resolve_batch_layout().num_shards,
                max_game_length=config.max_completion_length,
                max_staleness=config.max_staleness,
            )
            super().__init__(
                model=hf_model.model,
                tokenizer=tokenizer,
                rollout_batch_source=source,
                config=config,
                optimizer_dict=optimizer_dict,
                callbacks=callbacks,
            )
        except BaseException:
            self._client.close()
            raise

    def train(self) -> None:
        try:
            super().train()
            # GRPOTrainer sends no weights after the last batch.
            self._lora_sync.publish(self.model, self.global_step)
        finally:
            self._client.close()
