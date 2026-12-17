# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""`RolloutBatchSource` implementation over `RLBridgeClient` (BaseManager IPC).

Bridges Process 1 (`ttt-rollout-server` / `RLBridgeManager`) into
`ttml.trainers.GRPOTrainer` by pulling pre-scored multi-turn `WireSample`s,
packing them into a `ScoredRolloutBatch` with `loss_mask`, `logprobs`, and
pre-computed `advantages`, returning token allowance backpressure after each
optimizer step, and optionally exporting + publishing PEFT LoRA adapters.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy as np

from ttml.trainers.grpo_trainer.grpo_trainer import RolloutBatch
from ttml.trainers.grpo_trainer.rollout_batch_source import RolloutBatchSource, ScoredRolloutBatch

try:
    from .bridge_client import RLBridgeClient, WireSample
except ImportError:
    from bridge_client import RLBridgeClient, WireSample

logger = logging.getLogger(__name__)

QWEN3_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def resolve_hf_dir(model_ref: str) -> Path:
    """Resolve a local HuggingFace checkpoint directory or download from HuggingFace Hub."""
    local = Path(model_ref)
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    logger.info("Resolving HuggingFace repo %s via snapshot_download...", model_ref)
    return Path(snapshot_download(model_ref))


def pack_wire_samples_to_scored_batch(
    samples: list[WireSample],
    *,
    generation_time_s: float = 0.0,
    rollouts_dropped: int = 0,
) -> ScoredRolloutBatch:
    """Pack a non-empty list of valid `WireSample`s into a multi-turn `ScoredRolloutBatch`.

    Each `WireSample` carries a full multi-turn trajectory `(input_ids, completion_mask,
    old_log_probs)` of length `S >= 2`. Position 0 has no predecessor token and is placed
    in `prompts[i] = [ids[0]]`; the remaining `L = S - 1` tokens go into `completions[i]`,
    with `loss_mask[i, :L] = completion_mask[1:]` and `logprobs[i, :L] = old_log_probs[1:]`.
    This aligns 1:1 with `layout_microbatch(..., loss_mask=...)` and `place_old_nlog_probs`.
    """
    if not samples:
        raise ValueError("pack_wire_samples_to_scored_batch requires at least one WireSample")

    prompts: list[list[int]] = []
    completions: list[list[int]] = []
    shifted_masks: list[np.ndarray] = []
    shifted_logprobs: list[np.ndarray] = []
    advantages: list[float] = []
    rewards: list[float] = []
    comp_token_counts: list[int] = []
    versions: list[int] = []

    for idx, sample in enumerate(samples):
        ids = np.asarray(sample.input_ids, dtype=np.int64).reshape(-1)
        comp = np.asarray(sample.completion_mask, dtype=bool).reshape(-1)
        old_lp = np.asarray(sample.old_log_probs, dtype=np.float32).reshape(-1)

        seq_len = int(ids.shape[0])
        if seq_len < 2:
            raise ValueError(f"Sample {idx} too short: len(input_ids)={seq_len} < 2")
        if comp.shape[0] != seq_len or old_lp.shape[0] != seq_len:
            raise ValueError(
                f"Sample {idx} array length mismatch: input_ids={seq_len}, "
                f"completion_mask={comp.shape[0]}, old_log_probs={old_lp.shape[0]}"
            )

        comp_shifted = comp[1:]
        n_comp = int(comp_shifted.sum())
        if n_comp == 0:
            raise ValueError(f"Sample {idx} has zero trainable completion tokens after position-0 shift")

        prompts.append([int(ids[0])])
        completions.append(ids[1:].tolist())
        shifted_masks.append(comp_shifted.astype(np.float32))
        shifted_logprobs.append(old_lp[1:].astype(np.float32))
        advantages.append(float(sample.advantage))
        rewards.append(float(sample.metrics.get("reward_trained", 0.0)))
        comp_token_counts.append(n_comp)
        versions.append(int(sample.model_version))

    B = len(samples)
    max_w = max(len(c) for c in completions)
    logprobs_arr = np.zeros((B, max_w), dtype=np.float32)
    loss_mask_arr = np.zeros((B, max_w), dtype=np.float32)
    for i, (lp, m) in enumerate(zip(shifted_logprobs, shifted_masks)):
        L = lp.shape[0]
        logprobs_arr[i, :L] = lp
        loss_mask_arr[i, :L] = m

    rewards_arr = np.asarray(rewards, dtype=np.float32)
    advantages_arr = np.asarray(advantages, dtype=np.float32)
    rollout = RolloutBatch(
        weight_version=min(versions),
        prompts=prompts,
        completions=completions,
        logprobs=logprobs_arr,
        loss_mask=loss_mask_arr,
        advantages=advantages_arr,
    )

    extra_metrics: dict[str, float] = {
        "reward": float(rewards_arr.mean()),
        "win_or_draw": float(np.mean([float(s.metrics.get("ttt/win_or_draw", 0.0)) for s in samples])),
        "win": float(np.mean([float(s.metrics.get("ttt/win", 0.0)) for s in samples])),
        "illegal": float(np.mean([float(s.metrics.get("ttt/had_illegal_move", 0.0)) for s in samples])),
        "n_comp_tokens": float(np.mean(comp_token_counts)),
        "valid_samples": float(B),
    }

    return ScoredRolloutBatch(
        rollout=rollout,
        rewards=rewards_arr,
        reward_components={},
        generation_time_s=generation_time_s,
        reward_time_s=0.0,
        rollouts_dropped=rollouts_dropped,
        extra_metrics=extra_metrics,
    )


def make_peft_weight_sync_hook(
    *,
    client: RLBridgeClient,
    hf_spec: Any,
    adapters_dir: str | Path,
    base_model_name: str,
    sync_interval: int = 1,
    upload_lora_over_bridge: bool = False,
    tokenizer: Any = None,
    export_peft_fn: Optional[Callable[..., Any]] = None,
) -> Callable[[Any, int], dict[str, Any]]:
    """Build a post-step weight-sync hook that exports PEFT LoRA weights and publishes them over BaseManager.

    Every ``sync_interval`` optimizer steps:
      1. Calls ``ttml.formats.peft.export_peft(model, hf_spec, adapter_path, base_model_name_or_path=...)``.
      2. If ``upload_lora_over_bridge`` is True, streams adapter bytes via ``client.publish_lora_bytes(step, ...)``.
         Otherwise saves the tokenizer alongside the adapter and calls ``client.publish_lora(step, str(adapter_path))``.
    """
    if sync_interval < 1:
        raise ValueError(f"sync_interval must be >= 1, got {sync_interval}")
    adapters_root = Path(adapters_dir)
    adapters_root.mkdir(parents=True, exist_ok=True)

    def _sync_hook(model: Any, step: int) -> dict[str, Any]:
        if step <= 0 or step % sync_interval != 0:
            return {}
        exporter = export_peft_fn
        if exporter is None:
            import ttml.formats.peft as peft_format

            exporter = peft_format.export_peft

        adapter_path = adapters_root / f"v{step}"
        exporter(
            model,
            hf_spec,
            adapter_path,
            base_model_name_or_path=base_model_name,
        )
        if upload_lora_over_bridge:
            return client.publish_lora_bytes(step, adapter_path)
        if tokenizer is not None:
            tokenizer.save_pretrained(str(adapter_path))
        return client.publish_lora(step, str(adapter_path))

    return _sync_hook


class BaseManagerRolloutBatchSource(RolloutBatchSource):
    """`RolloutBatchSource` pulling pre-scored multi-turn rollouts from `RLBridgeClient`.

    Handles:
      - Polling `client.get_sample(timeout_s=..., max_staleness=...)` until `samples_per_step`
        valid samples are collected (skipping `int` dropped-group sentinels, samples longer
        than `max_seq_len`, and degenerate samples with no trainable completion tokens).
      - Packing the collected `WireSample`s into a `ScoredRolloutBatch` carrying multi-turn
        `loss_mask`, `logprobs`, and pre-computed `advantages`.
      - Returning consumed completion token allowance via `client.add_token_allowance(...)`
        in `update_weights(model, step)` (and optionally invoking `weight_exporter`).
      - Optional server stop notification in `close()`.
    """

    def __init__(
        self,
        *,
        client: RLBridgeClient,
        num_steps: int,
        samples_per_step: int,
        max_staleness: int = 2,
        max_seq_len: int = 8192,
        poll_timeout_s: float = 5.0,
        sync_interval: int = 1,
        weight_exporter: Optional[Callable[[Any, int], dict[str, Any]]] = None,
        stop_server_on_close: bool = False,
    ) -> None:
        if num_steps <= 0:
            raise ValueError(f"num_steps must be > 0, got {num_steps}")
        if samples_per_step <= 0:
            raise ValueError(f"samples_per_step must be > 0, got {samples_per_step}")
        if max_staleness < 0:
            raise ValueError(f"max_staleness must be >= 0, got {max_staleness}")
        if sync_interval < 1:
            raise ValueError(f"sync_interval must be >= 1, got {sync_interval}")

        self._client = client
        self.num_steps = int(num_steps)
        self.samples_per_step = int(samples_per_step)
        self.max_staleness = int(max_staleness)
        self.max_seq_len = int(max_seq_len)
        self.poll_timeout_s = float(poll_timeout_s)
        self.sync_interval = int(sync_interval)
        self._weight_exporter = weight_exporter
        self._stop_server_on_close = bool(stop_server_on_close)

        self._pending_consumed_tokens: int = 0
        self.last_published_info: dict[str, Any] = {}
        self._closed: bool = False

    def __len__(self) -> int:
        return self.num_steps

    def __iter__(self) -> Iterator[ScoredRolloutBatch]:
        for step_idx in range(1, self.num_steps + 1):
            t0 = time.perf_counter()
            batch: list[WireSample] = []
            dropped = 0
            while len(batch) < self.samples_per_step:
                item = self._client.get_sample(timeout_s=self.poll_timeout_s, max_staleness=self.max_staleness)
                if item is None:
                    hb_age = time.time() - self._client.get_heartbeat()
                    logger.info(
                        "Step %d: waiting for samples (%d/%d, hb_age=%.1fs)",
                        step_idx,
                        len(batch),
                        self.samples_per_step,
                        hb_age,
                    )
                    continue
                if isinstance(item, int):
                    dropped += 1
                    continue

                ids = np.asarray(item.input_ids, dtype=np.int64).reshape(-1)
                comp = np.asarray(item.completion_mask, dtype=bool).reshape(-1)
                seq_len = int(ids.shape[0])
                if seq_len > self.max_seq_len:
                    logger.warning("Skipping sample len=%d > max_seq_len=%d", seq_len, self.max_seq_len)
                    dropped += 1
                    continue
                if seq_len < 2 or int(comp[1:].sum()) == 0:
                    logger.warning("Skipping degenerate sample len=%d with 0 shifted completion tokens", seq_len)
                    self._pending_consumed_tokens += int(comp.sum())
                    dropped += 1
                    continue

                self._pending_consumed_tokens += int(comp.sum())
                batch.append(item)

            yield pack_wire_samples_to_scored_batch(
                batch,
                generation_time_s=time.perf_counter() - t0,
                rollouts_dropped=dropped,
            )

    def update_weights(self, model: Any, step: int) -> float:
        if self._pending_consumed_tokens > 0:
            self._client.add_token_allowance(self._pending_consumed_tokens)
            self._pending_consumed_tokens = 0

        self.last_published_info = {}
        if self._weight_exporter is None or step <= 0 or step % self.sync_interval != 0:
            return 0.0

        t0 = time.perf_counter()
        info = self._weight_exporter(model, step)
        self.last_published_info = dict(info) if isinstance(info, dict) else {}
        return time.perf_counter() - t0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._stop_server_on_close:
            self._client.request_stop()
            logger.info("Requested rollout server stop.")
