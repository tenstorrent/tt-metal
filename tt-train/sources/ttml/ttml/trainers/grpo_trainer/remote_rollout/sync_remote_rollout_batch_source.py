# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Iterator, List, Optional

from ttml.common.utils import repeat_interleave

from ..grpo_trainer import RolloutBatch
from ..grpo_ttml_model import push_weights
from ..rollout_batch_source import (
    RolloutBatchSource,
    ScoredRolloutBatch,
    pad_logprobs,
    pad_loss_mask,
    score_rollout,
    validate_rollout_batch,
)
from .mpi_rollout import MPIRolloutClient


class SyncRemoteRolloutBatchSource(RolloutBatchSource):
    """Generates each prompt batch on the rollout rank and scores it here.

    The rollout rank boots with dummy weights; the trainer pushes the policy as version 0
    before training, then update_weights pushes it as version ``step`` once ``weight_sync_every`` optimizer steps
    have passed since the last push.
    """

    def __init__(
        self,
        *,
        client: MPIRolloutClient,
        prompts: List[List[int]],
        extra_columns: Dict[str, list],
        batch_prompts: int,
        tokenizer: Any,
        reward_funcs: List[Callable[..., List[float]]],
        num_generations: int,
        max_completion_length: int,
        weight_sync_every: int,
    ) -> None:
        self._prompts = prompts
        self._extra_columns = extra_columns
        self._batch_prompts = batch_prompts
        self._tokenizer = tokenizer
        self._reward_funcs = reward_funcs
        self._num_generations = num_generations
        self._max_completion_length = max_completion_length
        self._weight_sync_every = int(weight_sync_every)
        self._pushed_version: Optional[int] = None
        self._client = client
        self._next_batch_idx = 0

    def get_state_dict(self) -> Dict[str, Any]:
        return {"next_batch_idx": int(self._next_batch_idx), "pushed_version": self._pushed_version}

    def set_state_dict(self, state: Dict[str, Any]) -> None:
        idx = int(state["next_batch_idx"])
        total_batches = len(self._prompts) // self._batch_prompts
        if not (0 <= idx <= total_batches):
            raise ValueError(f"SyncRemoteRolloutBatchSource: next_batch_idx {idx} out of range [0, {total_batches}]")
        self._next_batch_idx = idx
        # Always push restored weights to a fresh remote rollout rank on resume.
        self._pushed_version = None

    def __iter__(self) -> Iterator[ScoredRolloutBatch]:
        n, g = self._batch_prompts, self._num_generations
        total_batches = len(self._prompts) // n
        for batch_idx in range(self._next_batch_idx, total_batches):
            start = batch_idx * n
            prompts = [list(p) for p in self._prompts[start : start + n]]
            extra = {k: list(col[start : start + n]) for k, col in self._extra_columns.items()}
            generate_start = time.perf_counter()
            gen_result = self._client.remote_generate(prompts)
            generation_time_s = time.perf_counter() - generate_start
            if len(gen_result) == 4:
                completions, token_logprobs, version, token_masks = gen_result
            else:
                completions, token_logprobs, version = gen_result
                token_masks = None
            if version != self._pushed_version:
                raise RuntimeError(
                    f"rollout rank generated with weight_version {version}, expected {self._pushed_version}"
                )
            loss_mask = (
                pad_loss_mask(completions, token_masks, self._max_completion_length)
                if token_masks is not None
                else None
            )
            rollout = RolloutBatch(
                weight_version=version,
                prompts=repeat_interleave(prompts, g),
                completions=completions,
                logprobs=pad_logprobs(completions, token_logprobs, self._max_completion_length),
                loss_mask=loss_mask,
            )
            validate_rollout_batch(
                rollout, num_prompts=len(prompts), num_generations=g, max_completion_length=self._max_completion_length
            )
            self._next_batch_idx = batch_idx + 1
            yield score_rollout(
                rollout,
                prompts,
                extra,
                tokenizer=self._tokenizer,
                reward_funcs=self._reward_funcs,
                num_generations=g,
                generation_time_s=generation_time_s,
            )

    def update_weights(self, model: Any, step: int) -> float:
        if self._pushed_version is not None and step - self._pushed_version < self._weight_sync_every:
            return 0.0
        duration = push_weights(self._client, model, step)
        self._pushed_version = step
        return duration

    def close(self) -> None:
        self._client.shutdown()
