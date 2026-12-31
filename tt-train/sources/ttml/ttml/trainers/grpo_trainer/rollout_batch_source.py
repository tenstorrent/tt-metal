# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from ttml.common.utils import repeat_interleave

from .grpo_trainer import RolloutBatch, RolloutSampler, _derive_reward_names, dispatch_reward
from .tool_calling import tool_response_texts


@dataclass
class ScoredRolloutBatch:
    rollout: RolloutBatch
    rewards: np.ndarray
    reward_components: Dict[str, np.ndarray]
    generation_time_s: float
    reward_time_s: float
    rollouts_dropped: int = 0
    advantages: Optional[np.ndarray] = None


class RolloutBatchSource(ABC):
    """Yields scored rollout batches to the trainer and receives its weight updates."""

    @abstractmethod
    def __iter__(self) -> Iterator[ScoredRolloutBatch]: ...

    @abstractmethod
    def update_weights(self, model: Any, step: int) -> float:
        """Push policy weights if due and return push time in seconds (0.0 when no push happened)."""
        ...

    def close(self) -> None:
        pass


def validate_rollout_batch(
    rollout: RolloutBatch, *, num_prompts: int, num_generations: int, max_completion_length: int
) -> None:
    B = num_prompts * num_generations
    if len(rollout.prompts) != B or len(rollout.completions) != B:
        raise RuntimeError(
            f"expected {B} rows, got {len(rollout.prompts)} prompts / {len(rollout.completions)} completions"
        )
    lp = rollout.logprobs
    if not isinstance(lp, np.ndarray) or lp.shape != (B, max_completion_length) or lp.dtype != np.float32:
        raise RuntimeError(
            f"logprobs must be a float32 array of shape [{B}, {max_completion_length}], "
            f"got {getattr(lp, 'dtype', type(lp))} {getattr(lp, 'shape', '')}"
        )
    lm = rollout.loss_mask
    if lm is not None:
        if not isinstance(lm, np.ndarray) or lm.shape != (B, max_completion_length) or lm.dtype != np.float32:
            raise RuntimeError(
                f"loss_mask must be None or a float32 array of shape [{B}, {max_completion_length}], "
                f"got {getattr(lm, 'dtype', type(lm))} {getattr(lm, 'shape', '')}"
            )
        if not np.all((lm == 0.0) | (lm == 1.0)):
            raise RuntimeError("loss_mask values must be binary (0.0 or 1.0)")
    for r, c in enumerate(rollout.completions):
        if len(c) > max_completion_length:
            raise RuntimeError(f"row {r}: completion length {len(c)} > max_completion_length {max_completion_length}")
        valid = lp[r, : len(c)]
        if lm is not None:
            valid = valid[lm[r, : len(c)] > 0]
        if valid.size and (not np.all(np.isfinite(valid)) or np.any(valid > 1e-3)):
            raise RuntimeError(f"row {r}: invalid behavior log-probs (non-finite or > 0)")


def pad_logprobs(completions: List[List[int]], token_logprobs: List[List[float]], width: int) -> np.ndarray:
    """Pack ragged per-token log-probs into a zero-padded float32 [len(completions), width] array."""
    if len(token_logprobs) != len(completions):
        raise RuntimeError(f"{len(token_logprobs)} log-prob rows for {len(completions)} completions")
    logprobs = np.zeros((len(completions), width), dtype=np.float32)
    for r, (c, lp) in enumerate(zip(completions, token_logprobs)):
        if len(lp) != len(c):
            raise RuntimeError(f"row {r}: {len(lp)} log-probs for {len(c)} tokens")
        if len(c) > width:
            raise RuntimeError(f"row {r}: completion length {len(c)} > max_completion_length {width}")
        logprobs[r, : len(c)] = lp
    return logprobs


def pad_loss_mask(completions: List[List[int]], token_masks: List[List[float]], width: int) -> np.ndarray:
    """Pack ragged per-token binary loss masks into a zero-padded float32 [len(completions), width] array."""
    if len(token_masks) != len(completions):
        raise RuntimeError(f"{len(token_masks)} loss-mask rows for {len(completions)} completions")
    mask = np.zeros((len(completions), width), dtype=np.float32)
    for r, (c, m) in enumerate(zip(completions, token_masks)):
        if len(m) != len(c):
            raise RuntimeError(f"row {r}: {len(m)} mask entries for {len(c)} tokens")
        if len(c) > width:
            raise RuntimeError(f"row {r}: completion length {len(c)} > max_completion_length {width}")
        mask[r, : len(c)] = m
    return mask


def encode_rollout(rollout: RolloutBatch) -> Dict[str, Any]:
    """JSON fields of a rollout: completions, their log-probs and loss masks without the padding, and the weight
    version."""
    fields = {
        "completions": [[int(t) for t in c] for c in rollout.completions],
        "logprobs": [rollout.logprobs[r, : len(c)].tolist() for r, c in enumerate(rollout.completions)],
        "weight_version": int(rollout.weight_version),
    }
    if rollout.loss_mask is not None:
        fields["loss_mask"] = [rollout.loss_mask[r, : len(c)].tolist() for r, c in enumerate(rollout.completions)]
    return fields


def tokenize_prompts(
    dataset: Any, tokenizer: Any, num_prompts: int, tools: Sequence[Callable[..., str]] = ()
) -> Tuple[List[List[int]], Dict[str, list]]:
    """A "prompt" that is a list of chat messages gets the chat template, with the tool schemas in the system prompt."""
    dataset = dataset.select(range(num_prompts))
    prompts = [
        (
            tokenizer.apply_chat_template(
                row["prompt"], tools=list(tools) or None, add_generation_prompt=True, tokenize=True, return_dict=False
            )
            if isinstance(row["prompt"], list)
            else tokenizer.encode(row["prompt"], add_special_tokens=False)
        )
        for row in dataset
    ]
    extra_columns = {k: list(dataset[k]) for k in dataset.column_names if k != "prompt"}
    return prompts, extra_columns


def score_rollout(
    rollout: RolloutBatch,
    prompts: List[List[int]],
    extra_columns: Dict[str, list],
    *,
    tokenizer: Any,
    reward_funcs: List[Callable[..., List[float]]],
    num_generations: int,
    generation_time_s: float,
) -> ScoredRolloutBatch:
    start = time.perf_counter()
    g = num_generations
    if [list(p) for p in rollout.prompts] != repeat_interleave(prompts, g):
        raise RuntimeError(
            "RolloutBatch.prompts must hold each prompt repeated num_generations times, in order "
            f"(got {len(rollout.prompts)} prompts for {len(prompts)} x {g})"
        )
    if rollout.rewards is not None:
        env_rewards = np.asarray(rollout.rewards, dtype=np.float32)
        if env_rewards.shape != (len(rollout.completions),):
            raise RuntimeError(
                f"RolloutBatch.rewards must have shape ({len(rollout.completions)},), got {env_rewards.shape}"
            )
        if not np.all(np.isfinite(env_rewards)):
            raise RuntimeError("RolloutBatch.rewards must contain only finite values")
        return ScoredRolloutBatch(
            rollout=rollout,
            rewards=env_rewards,
            reward_components={"env_reward": env_rewards},
            generation_time_s=generation_time_s,
            reward_time_s=time.perf_counter() - start,
        )
    columns_x = {k: repeat_interleave(col, g) for k, col in extra_columns.items()}
    columns_x["tool_responses"] = tool_response_texts(tokenizer, rollout.completions, rollout.loss_mask)
    if rollout.loss_mask is not None:
        columns_x["assistant_completions"] = [
            tokenizer.decode(
                [tok for tok, m in zip(c, mask[: len(c)]) if m > 0.0],
                skip_special_tokens=True,
            )
            for c, mask in zip(rollout.completions, rollout.loss_mask)
        ]
    else:
        columns_x["assistant_completions"] = [
            tokenizer.decode(c, skip_special_tokens=True) for c in rollout.completions
        ]
    prompt_strs = [tokenizer.decode(p) for p in rollout.prompts]
    completion_strs = [tokenizer.decode(c, skip_special_tokens=True) for c in rollout.completions]
    per_func = [
        np.array(dispatch_reward(fn, completion_strs, prompt_strs, columns_x), dtype=np.float32) for fn in reward_funcs
    ]
    return ScoredRolloutBatch(
        rollout=rollout,
        rewards=np.sum(per_func, axis=0).astype(np.float32),
        reward_components=dict(zip(_derive_reward_names(reward_funcs), per_func)),
        generation_time_s=generation_time_s,
        reward_time_s=time.perf_counter() - start,
    )


class InProcessRolloutBatchSource(RolloutBatchSource):
    def __init__(
        self,
        *,
        sampler: RolloutSampler,
        prompts: List[List[int]],
        extra_columns: Dict[str, list],
        batch_prompts: int,
        tokenizer: Any,
        reward_funcs: List[Callable[..., List[float]]],
        num_generations: int,
        max_completion_length: int,
    ) -> None:
        self.sampler = sampler
        self._prompts = prompts
        self._extra_columns = extra_columns
        self._batch_prompts = batch_prompts
        self._tokenizer = tokenizer
        self._reward_funcs = reward_funcs
        self._num_generations = num_generations
        self._max_completion_length = max_completion_length
        self._next_batch_idx = 0

    def get_state_dict(self) -> Dict[str, Any]:
        return {"next_batch_idx": int(self._next_batch_idx)}

    def set_state_dict(self, state: Dict[str, Any]) -> None:
        idx = int(state["next_batch_idx"])
        total_batches = len(self._prompts) // self._batch_prompts
        if not (0 <= idx <= total_batches):
            raise ValueError(f"InProcessRolloutBatchSource: next_batch_idx {idx} out of range [0, {total_batches}]")
        self._next_batch_idx = idx

    def __iter__(self) -> Iterator[ScoredRolloutBatch]:
        n = self._batch_prompts
        total_batches = len(self._prompts) // n
        for batch_idx in range(self._next_batch_idx, total_batches):
            start = batch_idx * n
            prompts = [list(p) for p in self._prompts[start : start + n]]
            extra = {k: list(col[start : start + n]) for k, col in self._extra_columns.items()}
            t0 = time.perf_counter()
            rollout = self.sampler.generate(prompts)
            generation_time_s = time.perf_counter() - t0
            validate_rollout_batch(
                rollout,
                num_prompts=len(prompts),
                num_generations=self._num_generations,
                max_completion_length=self._max_completion_length,
            )
            self._next_batch_idx = batch_idx + 1
            yield score_rollout(
                rollout,
                prompts,
                extra,
                tokenizer=self._tokenizer,
                reward_funcs=self._reward_funcs,
                num_generations=self._num_generations,
                generation_time_s=generation_time_s,
            )
        # A checkpoint taken on the last yielded batch still sees next_batch_idx == total.
        # Reset only after that yield resumes, so a later epoch does not spin on an empty iterator.
        self._next_batch_idx = 0

    def update_weights(self, model: Any, step: int) -> float:
        self.sampler.update_weights(None, version=step)
        return 0.0


def build_rollout_batch_source(
    config: Any,
    *,
    sampler: Optional[RolloutSampler],
    client: Any,
    prompts: List[List[int]],
    extra_columns: Dict[str, list],
    batch_prompts: int,
    tokenizer: Any,
    reward_funcs: List[Callable[..., List[float]]],
) -> RolloutBatchSource:
    common = dict(
        prompts=prompts,
        extra_columns=extra_columns,
        batch_prompts=batch_prompts,
        tokenizer=tokenizer,
        reward_funcs=reward_funcs,
        num_generations=config.num_generations,
        max_completion_length=config.max_completion_length,
    )
    match config.rollout_backend:
        case "ttml_in_process_sync":
            return InProcessRolloutBatchSource(sampler=sampler, **common)
        case "ttt_remote_sync" | "http_remote_sync":
            from .remote_rollout.sync_remote_rollout_batch_source import SyncRemoteRolloutBatchSource

            return SyncRemoteRolloutBatchSource(client=client, weight_sync_every=config.weight_sync_every, **common)
        case "ttt_remote_async":
            from .remote_rollout.async_remote_rollout_batch_source import AsyncRemoteRolloutBatchSource

            return AsyncRemoteRolloutBatchSource(
                client=client,
                num_batches=len(prompts) // batch_prompts,
                batch_prompts=batch_prompts,
                num_generations=config.num_generations,
                max_completion_length=config.max_completion_length,
                weight_sync_every=config.weight_sync_every,
                max_staleness=config.max_staleness,
            )
        case "http_remote_async":
            from .remote_rollout.async_http_rollout_client import AsyncHttpRolloutClient
            from .remote_rollout.async_remote_rollout_batch_source import AsyncRemoteRolloutBatchSource

            async_client = AsyncHttpRolloutClient(
                http_client=client,
                prompts=prompts,
                extra_columns=extra_columns,
                batch_prompts=batch_prompts,
                tokenizer=tokenizer,
                reward_funcs=reward_funcs,
                num_generations=config.num_generations,
                max_completion_length=config.max_completion_length,
                rollout_queue_capacity=config.rollout_queue_capacity,
            )
            return AsyncRemoteRolloutBatchSource(
                client=async_client,
                num_batches=len(prompts) // batch_prompts,
                batch_prompts=batch_prompts,
                num_generations=config.num_generations,
                max_completion_length=config.max_completion_length,
                weight_sync_every=config.weight_sync_every,
                max_staleness=config.max_staleness,
            )
    raise ValueError(f"unsupported rollout_backend {config.rollout_backend!r}")
