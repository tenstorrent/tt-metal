# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Cross-rank queue of scored rollouts (``RolloutQueue``) on a private MPI communicator."""

from __future__ import annotations

import json
import queue
import threading
from typing import Any, Optional

import numpy as np
from ttml.common.utils import repeat_interleave

from ..distributed import exit_on_error
from ..grpo_trainer import RolloutBatch
from ..rollout_batch_source import ScoredRolloutBatch, encode_rollout, pad_logprobs, pad_loss_mask
from .transport import duplicate_distributed_context, recv_frame, send_frame

# Tags are matched only within this queue's own communicator, so they cannot collide with other MPI traffic.
_TAG_LEN, _TAG_BODY = 0, 1

_STOP = object()


class RolloutQueue:
    """Single-producer single-consumer queue of ScoredRolloutBatches between two ranks over a private communicator.

    A transport thread per rank moves batches between a local queue of ``capacity`` items and the wire,
    so a full consumer blocks the producer's push.
    """

    def __init__(self, *, peer_rank: int, capacity: int, num_generations: int, producer: bool) -> None:
        if capacity < 1:
            raise ValueError(f"RolloutQueue: capacity must be >= 1, got {capacity}")
        self._peer_rank = int(peer_rank)
        self._num_generations = int(num_generations)
        self._producer = producer
        self._local: queue.Queue = queue.Queue(maxsize=capacity)
        self._ctx: Any = None
        self._thread: Optional[threading.Thread] = None
        self._drained = False
        self._closed = False

    @classmethod
    def producer(cls, *, peer_rank: int, capacity: int, num_generations: int) -> "RolloutQueue":
        return cls(peer_rank=peer_rank, capacity=capacity, num_generations=num_generations, producer=True)

    @classmethod
    def consumer(cls, *, peer_rank: int, capacity: int, num_generations: int) -> "RolloutQueue":
        return cls(peer_rank=peer_rank, capacity=capacity, num_generations=num_generations, producer=False)

    def connect(self) -> None:
        self._ctx = duplicate_distributed_context()
        loop = self._producer_loop if self._producer else self._consumer_loop
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def push(self, scored: ScoredRolloutBatch, timeout: Optional[float] = None) -> bool:
        """Returns False if the queue stays full for ``timeout`` seconds."""
        try:
            self._local.put(scored, timeout=timeout)
        except queue.Full:
            return False
        return True

    def pop(self) -> Optional[ScoredRolloutBatch]:
        """Returns None once the producer has closed."""
        if self._drained:
            return None
        scored = self._local.get()
        if scored is None:
            self._drained = True
        return scored

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._producer:
            self._local.put(_STOP)
        else:
            while self.pop() is not None:
                pass
        if self._thread is not None:
            self._thread.join()

    def _producer_loop(self) -> None:
        with exit_on_error():
            while (scored := self._local.get()) is not _STOP:
                send_frame(self._ctx.send, _encode(scored, self._num_generations), self._peer_rank, _TAG_LEN, _TAG_BODY)
            send_frame(self._ctx.send, b"", self._peer_rank, _TAG_LEN, _TAG_BODY)

    def _consumer_loop(self) -> None:
        with exit_on_error():
            while (body := recv_frame(self._ctx.recv, self._peer_rank, _TAG_LEN, _TAG_BODY)) is not None:
                self._local.put(_decode(body, self._num_generations))
            self._local.put(None)


def _encode(scored: ScoredRolloutBatch, num_generations: int) -> bytes:
    r = scored.rollout
    payload: dict[str, Any] = {
        **encode_rollout(r),
        "logprobs_width": r.logprobs.shape[1],
        "prompts": r.prompts[::num_generations],
        "rewards": scored.rewards.tolist(),
        "reward_components": {k: v.tolist() for k, v in scored.reward_components.items()},
        "generation_time_s": scored.generation_time_s,
        "reward_time_s": scored.reward_time_s,
    }
    if scored.advantages is not None:
        payload["advantages"] = np.asarray(scored.advantages, dtype=np.float32).tolist()
    return json.dumps(payload).encode("utf-8")


def _decode(body: bytes, num_generations: int) -> ScoredRolloutBatch:
    d = json.loads(body)
    return ScoredRolloutBatch(
        rollout=RolloutBatch(
            weight_version=d["weight_version"],
            prompts=repeat_interleave(d["prompts"], num_generations),
            completions=d["completions"],
            logprobs=pad_logprobs(d["completions"], d["logprobs"], d["logprobs_width"]),
            loss_mask=(
                pad_loss_mask(d["completions"], d["loss_mask"], d["logprobs_width"]) if "loss_mask" in d else None
            ),
        ),
        rewards=np.asarray(d["rewards"], dtype=np.float32),
        reward_components={k: np.asarray(v, dtype=np.float32) for k, v in d["reward_components"].items()},
        generation_time_s=d["generation_time_s"],
        reward_time_s=d["reward_time_s"],
        advantages=np.asarray(d["advantages"], dtype=np.float32) if d.get("advantages") is not None else None,
    )
