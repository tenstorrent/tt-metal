# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, Iterator, Optional, Tuple

from ..grpo_ttml_model import push_weights
from ..rollout_batch_source import RolloutBatchSource, ScoredRolloutBatch, validate_rollout_batch
from .async_rollout import AsyncRolloutClient


class AsyncRemoteRolloutBatchSource(RolloutBatchSource):
    """Yields the scored rollouts the rollout rank generates continuously, dropping stale ones.

    A batch generated with weight version v is dropped when the policy is more than max_staleness optimizer steps
    newer. The trainer pushes the policy as version 0 before training, then update_weights pushes it every
    ``weight_sync_every`` steps, as version ``step``. No push follows the last batch.
    """

    def __init__(
        self,
        *,
        client: AsyncRolloutClient,
        num_batches: int,
        batch_prompts: int,
        num_generations: int,
        max_completion_length: int,
        weight_sync_every: int,
        max_staleness: int,
    ) -> None:
        self._client = client
        self._batches_left = int(num_batches)
        self._batch_prompts = int(batch_prompts)
        self._num_generations = num_generations
        self._max_completion_length = max_completion_length
        self._weight_sync_every = int(weight_sync_every)
        self._max_staleness = int(max_staleness)
        self._step = 0
        self._pushed_version: Optional[int] = None

    def get_state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "batches_left": int(self._batches_left),
            "step": int(self._step),
            "pushed_version": self._pushed_version,
        }
        client_get = getattr(self._client, "get_state_dict", None)
        if client_get is not None:
            state["client_state"] = client_get()
        return state

    def set_state_dict(self, state: dict[str, Any]) -> None:
        self._batches_left = int(state["batches_left"])
        self._step = int(state["step"])
        # Always push restored weights to a fresh remote rollout rank on resume.
        self._pushed_version = None
        client_set = getattr(self._client, "set_state_dict", None)
        if client_set is not None and "client_state" in state:
            client_set(state["client_state"])

    def __iter__(self) -> Iterator[ScoredRolloutBatch]:
        while self._batches_left > 0:
            scored, dropped = self._pop_fresh()
            self._batches_left -= 1
            validate_rollout_batch(
                scored.rollout,
                num_prompts=self._batch_prompts,
                num_generations=self._num_generations,
                max_completion_length=self._max_completion_length,
            )
            scored.rollouts_dropped = dropped
            yield scored

    def _pop_fresh(self) -> Tuple[ScoredRolloutBatch, int]:
        dropped = 0
        while True:
            scored = self._client.pop()
            if scored is None:
                raise RuntimeError("rollout rank closed the rollout queue")
            if self._step - scored.rollout.weight_version <= self._max_staleness:
                return scored, dropped
            dropped += 1

    def update_weights(self, model: Any, step: int) -> float:
        self._step = step
        if self._pushed_version is not None and step - self._pushed_version < self._weight_sync_every:
            return 0.0
        duration = push_weights(self._client, model, step)
        self._pushed_version = step
        return duration

    def close(self) -> None:
        self._client.shutdown()
