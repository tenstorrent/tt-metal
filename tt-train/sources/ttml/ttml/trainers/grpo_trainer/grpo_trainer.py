# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, asdict
import contextlib
import csv
import gc
import inspect
import json
import logging
import math
import random
import sys
import tempfile
import time
import urllib.error
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, List, Literal, Optional, Tuple

import os
from pathlib import Path
import numpy as np
import torch
import ttml
import ttnn
from ttml.common.schedulers import CosineAnnealingScheduler, LambdaScheduler, LinearScheduler, SequentialScheduler
from ttml import checkpointing
from ttml.common.utils import (
    build_causal_mask,
    create_optimizer,
    deallocate_tensors,
    no_grad,
    resolve_pad_token_id,
    round_up_to_tile,
    run_mode,
    validate_precision,
)
from ttml.modules import RunMode
from ttml.modules.lora import LoraConfig, LoraModel

from ..callback import TrainerCallback
from .chunked_loss import chunked_grpo_loss_and_backward, chunked_ref_nlog_probs
from .dcp_io import find_latest_grpo_checkpoint, load_dcp_checkpoint, save_dcp_checkpoint
from .distributed import BatchLayout, exit_on_error, init_distributed_training, is_rollout_rank, resolve_batch_layout
from .grpo_ttml_model import CHECKPOINT_FILE, setup_ttml_model
from .peft_export import export_peft_adapter

if TYPE_CHECKING:
    from .rollout_batch_source import RolloutBatchSource, ScoredRolloutBatch

try:
    import wandb as _wandb  # type: ignore
except ImportError:  # pragma: no cover - wandb is optional
    _wandb = None


@dataclass
class RolloutBatch:
    """Describes multiple rollout samples (not a specific count).

    Fields:
        weight_version: Which theta version produced this batch. The trainer
            can use it to detect / down-weight stale samples.
        prompts: B ragged prompt token IDs.
        completions: B ragged completion token IDs (one per prompt in
            single-generation mode; per prompt-completion pair otherwise).
        logprobs: [B, max_completion_length] float32. Per-generated-token
            log pi_old(a_t | s_t): the full-vocab log_softmax of logits / temperature
            (unscaled at temperature 0), without top_k/top_p. Padding positions are don't-care; the
            trainer masks them out.
        loss_mask: Optional [B, max_completion_length] float32 binary mask
            (1.0 for model-generated assistant tokens, 0.0 for environment/tool
            observation tokens and padding). When ``None``, every completion
            token is treated as model-generated (single-turn behavior).
    """

    weight_version: int
    prompts: List[List[int]]
    completions: List[List[int]]
    logprobs: np.ndarray
    loss_mask: Optional[np.ndarray] = None


class RolloutSampler(ABC):
    """Generates completions and their log-probs with updatable weights.

    weight_version starts at 0, or at -1 for a sampler booted without real weights; generate() then raises
    until the first update_weights. update_weights(weights, version) requires version > weight_version.
    """

    @abstractmethod
    def generate(self, prompts: List[List[int]]) -> RolloutBatch:
        """Generate completions for a batch of tokenised prompts and return them
        packaged (with per-token log pi_old and producer metadata) as a
        :class:`RolloutBatch`.
        """

    @property
    @abstractmethod
    def weight_version(self) -> int:
        ...

    @abstractmethod
    def update_weights(self, weights: Any, version: int) -> None:
        ...

    def close(self) -> None:
        pass


@dataclass(frozen=True)
class RolloutBackend:
    sampler: str
    weight_push_before_training: bool
    transport: Literal["in_process", "mpi", "http"]
    async_rollout: bool
    num_command_queues: int = 1

    @property
    def in_process(self) -> bool:
        return self.transport == "in_process"


ROLLOUT_BACKENDS = {
    "ttml_in_process_sync": RolloutBackend(
        sampler="ttml", weight_push_before_training=False, transport="in_process", async_rollout=False
    ),
    "ttt_remote_sync": RolloutBackend(
        sampler="ttt", weight_push_before_training=True, transport="mpi", async_rollout=False
    ),
    "ttt_remote_async": RolloutBackend(
        sampler="ttt", weight_push_before_training=True, transport="mpi", async_rollout=True, num_command_queues=2
    ),
    "http_remote_sync": RolloutBackend(
        sampler="http", weight_push_before_training=True, transport="http", async_rollout=False
    ),
    "http_remote_async": RolloutBackend(
        sampler="http", weight_push_before_training=True, transport="http", async_rollout=True
    ),
}


_DEFAULT_REMOTE_TOP_K: int = 32
_DEFAULT_REMOTE_TOP_P: float = 1.0


def build_rollout_sampler(
    source: str,
    *,
    max_completion_length: int,
    temperature: float,
    completions_per_prompt: int,
    model: Any = None,
    tokenizer: Any = None,
    batch_layout: Optional[BatchLayout] = None,
    model_source: Optional[str] = None,
    mesh_device: Any = None,
    remote_rollout: Optional[RemoteRolloutConfig] = None,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
) -> RolloutSampler:
    """Build the :class:`RolloutSampler` named by ``source``.

    ``"ttml"`` builds a :class:`TTMLRolloutSampler` that generates with
    ``model`` and ``tokenizer`` (the trainer's own) on the already-open device.
    ``"ttt"`` builds a :class:`TTTRolloutSampler` for ``model_source``
    on the already-open ``mesh_device``, configured by ``remote_rollout``.
    """
    if source == "ttml":
        from .ttml_rollout_sampler import TTMLRolloutSampler

        return TTMLRolloutSampler(
            model, tokenizer, max_completion_length, temperature, completions_per_prompt, batch_layout
        )
    if source == "ttt":
        from .remote_rollout.ttt_presets import bf16_attn_bfp8_mlp_optimizations, stop_and_pad
        from .remote_rollout.ttt_rollout_sampler import TTTRolloutSampler

        if model_source is None or mesh_device is None or remote_rollout is None:
            raise ValueError("rollout sampler 'ttt' needs model_source, mesh_device and remote_rollout")
        effective_top_k = (
            top_k
            if top_k is not None
            else (remote_rollout.top_k if remote_rollout.top_k is not None else _DEFAULT_REMOTE_TOP_K)
        )
        effective_top_p = (
            top_p
            if top_p is not None
            else (remote_rollout.top_p if remote_rollout.top_p is not None else _DEFAULT_REMOTE_TOP_P)
        )
        stop_token_ids, pad_token_id = stop_and_pad(model_source)
        return TTTRolloutSampler(
            mesh_device=mesh_device,
            model_source=model_source,
            max_batch_size=remote_rollout.max_batch_size,
            max_seq_len=remote_rollout.max_seq_len,
            instruct=True,
            optimizations=bf16_attn_bfp8_mlp_optimizations,
            stop_token_ids=stop_token_ids,
            pad_token_id=pad_token_id,
            completions_per_prompt=completions_per_prompt,
            max_completion_length=max_completion_length,
            temperature=temperature,
            top_k=effective_top_k,
            top_p=effective_top_p,
            dummy_weights=True,
        )
    raise ValueError(f"unknown rollout sampler {source!r}")


@dataclass
class RemoteRolloutConfig:
    """Rollout rank settings for rollout_backend="ttt_remote_sync" and "ttt_remote_async"."""

    mesh_shape: List[int]
    max_batch_size: int
    max_seq_len: int
    # Deprecated: set ``top_k`` / ``top_p`` / ``rollout_queue_capacity`` on ``GRPOConfig`` instead.
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    rollout_queue_capacity: Optional[int] = None


@dataclass
class HttpRolloutConfig:
    """Disaggregated HTTP rollout settings for ``http_remote_sync`` and ``http_remote_async``."""

    worker_url: str
    weight_transfer_url: str
    weight_table_path: str
    control_url: Optional[str] = None
    manifest_path: Optional[str] = None
    sender_id: str = "trainer-0"
    receiver_id: Optional[str] = None
    mesh_id: int = 0
    max_chunk_bytes: int = 256 * 1024
    ready_timeout_s: float = 180.0
    protocol: str = "auto"
    model_name: Optional[str] = None
    agent_orchestrator_url: Optional[str] = None
    env_id: str = "calc"
    max_turns: int = 4

    def __post_init__(self) -> None:
        from .remote_rollout.http_rollout_codec import VALID_PROTOCOLS
        from .remote_rollout.weight_table import BF16_TILE_BYTES

        for field_name in ("worker_url", "weight_transfer_url", "weight_table_path", "sender_id", "env_id"):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"http_rollout_config: '{field_name}' must be a non-empty string, got {val!r}")
        for opt_field in ("control_url", "manifest_path", "receiver_id", "model_name", "agent_orchestrator_url"):
            val = getattr(self, opt_field)
            if val is not None and (not isinstance(val, str) or not val.strip()):
                raise ValueError(f"http_rollout_config: '{opt_field}' must be a non-empty string when set, got {val!r}")
        if isinstance(self.max_turns, bool) or not isinstance(self.max_turns, int) or self.max_turns < 1:
            raise ValueError(f"http_rollout_config: 'max_turns' must be an int >= 1, got {self.max_turns!r}")
        if isinstance(self.mesh_id, bool) or not isinstance(self.mesh_id, int):
            raise ValueError(f"http_rollout_config: 'mesh_id' must be an int, got {self.mesh_id!r}")
        if (
            isinstance(self.max_chunk_bytes, bool)
            or not isinstance(self.max_chunk_bytes, int)
            or self.max_chunk_bytes <= 0
            or self.max_chunk_bytes % BF16_TILE_BYTES != 0
        ):
            raise ValueError(
                f"http_rollout_config: 'max_chunk_bytes' must be a positive multiple of {BF16_TILE_BYTES}, "
                f"got {self.max_chunk_bytes!r}"
            )
        if (
            isinstance(self.ready_timeout_s, bool)
            or not isinstance(self.ready_timeout_s, (int, float))
            or not math.isfinite(float(self.ready_timeout_s))
            or float(self.ready_timeout_s) <= 0
        ):
            raise ValueError(
                f"http_rollout_config: 'ready_timeout_s' must be finite and > 0, got {self.ready_timeout_s!r}"
            )
        if str(self.protocol).lower().strip() not in VALID_PROTOCOLS:
            raise ValueError(f"http_rollout_config: 'protocol' must be one of {VALID_PROTOCOLS}, got {self.protocol!r}")


@dataclass
class GRPOConfig:
    epsilon: float
    # Number of completions resident on a single device within one micro-batch.
    # The across-mesh micro-batch size is per_device_train_batch_size *
    # num_devices, and the per micro-batch prompt count is derived from it (see
    # GRPOTrainer.train).
    per_device_train_batch_size: int
    num_iterations: int
    # Number of micro-batches per generation (effective) batch and per optimizer
    # step. The generation batch generates gradient_accumulation_steps *
    # per_device_train_batch_size * num_devices completions, then the trainer
    # accumulates gradients over micro-batches of size per_device_train_batch_size * num_devices
    # before each optimizer step. Larger values mean a larger effective batch per step.
    gradient_accumulation_steps: int
    # Metrics are accumulated every step and emitted every ``logging_steps``
    # steps as an interval-mean (except ``min_completion_len``,
    # ``max_completion_len``, ``logprob_mismatch_max`` and ``rollout_staleness_max``, ``lr`` where minimum,
    # maximum, last value is emitted respectively).
    logging_steps: int
    output_dir: str
    checkpointing: bool
    checkpoint_interval: int
    prompts_to_train: int
    temperature: float
    max_completion_length: int
    num_generations: int
    warmup_steps: int
    # Which engine generates rollouts and how they reach the trainer (see ROLLOUT_BACKENDS above).
    # "ttml_in_process_sync": TTMLRolloutSampler with the trainer's policy model, same process.
    # "ttt_remote_sync": tt-transformers on rank 1 of a 2-rank tt-run job, on request.
    # "ttt_remote_async": tt-transformers on rank 1, generating and scoring continuously with the newest pushed weights.
    rollout_backend: str
    # LR schedule; values follow TRL's ``lr_scheduler_type``:
    #   "constant"             -> flat at base_lr; ``warmup_steps`` is ignored.
    #   "constant_with_warmup" -> linear warmup, then flat at base_lr.
    #   "cosine"               -> linear warmup, then half-cosine anneal to 0.
    #   "cosine_with_min_lr"   -> linear warmup, then half-cosine anneal to base_lr * ``min_lr_rate``.
    lr_scheduler_type: str = "constant_with_warmup"
    min_lr_rate: Optional[float] = None
    # Gradient clipping. Off by default (matches today).
    use_clip_grad_norm: bool = False
    clip_grad_norm_max_norm: float = 1.0
    log_completions: bool = False
    num_completions_to_print: int = 0
    report_to: str = "none"
    # Optional wandb run name, mirrored from TRL's ``TrainingArguments.run_name``.
    # ``None`` lets wandb auto-generate a name. Project / entity / mode
    # come from the ``WANDB_PROJECT`` / ``WANDB_ENTITY`` / ``WANDB_MODE`` env
    # vars, matching TRL + transformers conventions.
    run_name: Optional[str] = None
    # Escape hatch: when True the trainer does NOT auto-append a GRPOMonitor
    # callback (users can still add their own). Kept off by default so the
    # default experience prints step metrics + writes ``grpo_metrics.csv``.
    disable_default_monitor: bool = False
    # Deprecated/unused: the number of prompts per generation batch is now
    # derived at runtime from per_device_train_batch_size, num_devices, and
    # num_generations. Kept only so older configs that still set it construct
    # without error; the trainer ignores any value provided here.
    batch_size: Optional[int] = None
    # ttt_remote_sync and ttt_remote_async: push the policy weights to the rollout rank at a
    # generation-batch boundary once N optimizer steps have passed since the last push.
    weight_sync_every: int = 1
    # ttt_remote_sync and ttt_remote_async: rollout rank settings, from the top-level
    # remote_rollout_config yaml section.
    remote_rollout: Optional[RemoteRolloutConfig] = None
    http_rollout: Optional[HttpRolloutConfig] = None
    # Sampling top-k / nucleus top-p for remote rollout backends (defaults to
    # top_k=32, top_p=1.0 on remote backends; not supported on ttml_in_process_sync).
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    # Async rollout backends: drop a batch generated with weights more than max_staleness optimizer steps older than
    # the policy. None means weight_sync_every.
    max_staleness: Optional[int] = None
    # Async rollout backends: scored batches buffered between the rollout producer and trainer.
    rollout_queue_capacity: int = 2
    # The YAML's training_config.precision block (master_dtype, reduce_dtype) as a dict; get_grpo_config reads it from
    # there. The trainer applies it once, right after the model is built and before its weights or a trainer
    # checkpoint load, so fp32 master weights resume unrounded and the optimizer state follows the stored dtype.
    # None means no block, as in create_optimizer: the parameters keep their dtype and no reduce dtype is stored.
    precision: Optional[dict] = None
    # Asymmetric upper clip offset for the PPO/GRPO ratio: clip(ratio, 1 - epsilon, 1 + epsilon_high).
    # None defaults to symmetric clipping (epsilon_high = epsilon). Set e.g. epsilon_high=0.28 for upper clip 1.28.
    epsilon_high: Optional[float] = None
    # Loss normalization mode:
    #   "per_completion" -> average each completion's per-token loss, then average across completions (default).
    #   "token_mean"     -> mean over all unmasked completion tokens across the entire optimizer step
    #                       (all gradient_accumulation_steps micro-batches and DDP ranks).
    loss_type: str = "per_completion"
    # Weight on the Schulman k3 KL penalty to the base/reference policy:
    #   kl = exp(log pi_ref - log pi_new) - (log pi_ref - log pi_new) - 1.
    # 0.0 disables the reference forward pass entirely.
    kl_coef: float = 0.0
    # Optional probability-ratio bounds [ratio_mask_min, ratio_mask_max] (trainer pi_new / sampler pi_old).
    # Tokens whose ratio falls outside the configured bounds receive zero gradient.
    ratio_mask_min: Optional[float] = None
    ratio_mask_max: Optional[float] = None
    # Optional LoRA / PEFT configuration. When set, setup_ttml_model wraps the base model in LoraModel,
    # freezes all base weights, restricts optimizer / grad sync / grad clipping to trainable adapter params,
    # and enables zero-extra-VRAM KL-to-base via model.disable_adapters().
    peft_config: Optional[LoraConfig] = None
    # When True (default) and peft_config is enabled, each trainer checkpoint also writes a HuggingFace PEFT
    # adapter directory at ``<ckpt_dir>/peft_adapter``.
    export_peft_on_checkpoint: bool = True
    # Checkpoint format for trainer checkpoints:
    #   "dcp"    -> distributed checkpointing (``ttml.distributed_checkpointing``) into ``<ckpt_dir>/state/``
    #               saving model (trainable-only for LoRA), optimizer, LR scheduler, prompt cursor, and RNGs.
    #   "legacy" -> legacy single-file ``checkpoint.pkl`` via ``ttml.checkpointing``.
    checkpoint_format: str = "dcp"
    # Optional path to a GRPO DCP checkpoint directory to resume from, or ``"latest"`` to resume from the
    # newest complete checkpoint under ``<output_dir>/checkpoints/grpo_step_*``.
    resume_from_checkpoint: Optional[str] = None
    # Optional token chunk size for recomputed LM-head + GRPO loss (#69966). When set (e.g. 1024),
    # avoids materializing the full ``[B, Tp, V]`` logits tensor so 32k–150k sequences fit in DRAM
    # with O(B * loss_chunk_size * V) peak logits memory. Must be a positive multiple of 32.
    loss_chunk_size: Optional[int] = None

    def __post_init__(self) -> None:
        validate_precision(self.precision)  # a typo stops here, before a device opens and a model is built

        if isinstance(self.peft_config, dict):
            self.peft_config = LoraConfig(**self.peft_config)
        elif self.peft_config is not None and not isinstance(self.peft_config, LoraConfig):
            raise TypeError(
                f"grpo_config: 'peft_config' must be a LoraConfig, dict, or None, "
                f"got {type(self.peft_config).__name__}."
            )

        if self.epsilon < 0.0:
            raise ValueError(f"grpo_config: 'epsilon' must be >= 0.0 (got {self.epsilon}).")
        if self.epsilon_high is not None and self.epsilon_high < 0.0:
            raise ValueError(f"grpo_config: 'epsilon_high' must be >= 0.0 (got {self.epsilon_high}).")
        _allowed_loss_types = {"per_completion", "token_mean"}
        if not isinstance(self.loss_type, str) or self.loss_type not in _allowed_loss_types:
            raise ValueError(
                f"grpo_config: 'loss_type' must be one of {sorted(_allowed_loss_types)} (got {self.loss_type!r})."
            )
        if self.kl_coef < 0.0:
            raise ValueError(f"grpo_config: 'kl_coef' must be >= 0.0 (got {self.kl_coef}).")
        if self.ratio_mask_min is not None and self.ratio_mask_min <= 0.0:
            raise ValueError(f"grpo_config: 'ratio_mask_min' must be > 0.0 (got {self.ratio_mask_min}).")
        if self.ratio_mask_max is not None and self.ratio_mask_max <= 0.0:
            raise ValueError(f"grpo_config: 'ratio_mask_max' must be > 0.0 (got {self.ratio_mask_max}).")
        if (
            self.ratio_mask_min is not None
            and self.ratio_mask_max is not None
            and self.ratio_mask_min > self.ratio_mask_max
        ):
            raise ValueError(
                f"grpo_config: 'ratio_mask_min' ({self.ratio_mask_min}) must be <= "
                f"'ratio_mask_max' ({self.ratio_mask_max})."
            )

        _allowed_ckpt_formats = {"dcp", "legacy"}
        if not isinstance(self.checkpoint_format, str) or self.checkpoint_format not in _allowed_ckpt_formats:
            raise ValueError(
                f"grpo_config: 'checkpoint_format' must be one of {sorted(_allowed_ckpt_formats)} "
                f"(got {self.checkpoint_format!r})."
            )
        if self.resume_from_checkpoint is not None and not isinstance(self.resume_from_checkpoint, str):
            raise TypeError(
                f"grpo_config: 'resume_from_checkpoint' must be a str or None, "
                f"got {type(self.resume_from_checkpoint).__name__}."
            )
        if self.resume_from_checkpoint is not None and not self.resume_from_checkpoint.strip():
            raise ValueError("grpo_config: 'resume_from_checkpoint' must be a non-empty path or 'latest'.")
        if self.loss_chunk_size is not None:
            if (
                not isinstance(self.loss_chunk_size, int)
                or isinstance(self.loss_chunk_size, bool)
                or self.loss_chunk_size <= 0
                or self.loss_chunk_size % 32 != 0
            ):
                raise ValueError(
                    f"grpo_config: 'loss_chunk_size' must be a positive multiple of 32 (got {self.loss_chunk_size!r})."
                )

        # num_generations is the GRPO group size: each prompt must produce at least
        # one completion to form a group (advantages are computed within a group,
        # and the loss normalizes by the completion count). A value <= 0 yields
        # empty batches and divide-by-zero downstream, so fail fast here.
        if self.num_generations <= 0:
            raise ValueError(
                f"grpo_config: 'num_generations' must be > 0 (got {self.num_generations}); "
                "GRPO needs at least one completion per prompt."
            )

        # Other count fields that must be strictly positive: a value <= 0 produces
        # empty batches / divide-by-zero in batch sizing, loss normalization, or
        # the dataset loop. Fail fast at config-construction time.
        for _name, _val in (
            ("per_device_train_batch_size", self.per_device_train_batch_size),
            ("num_iterations", self.num_iterations),
            ("gradient_accumulation_steps", self.gradient_accumulation_steps),
            ("prompts_to_train", self.prompts_to_train),
        ):
            if _val <= 0:
                raise ValueError(f"grpo_config: '{_name}' must be > 0 (got {_val}).")

        # checkpoint_interval is only consulted when checkpointing is enabled, where
        # it drives ``num_steps % checkpoint_interval`` -- a value <= 0 would be a
        # modulo-by-zero. (When checkpointing is off the value is unused, so don't
        # constrain it.)
        if self.checkpointing and self.checkpoint_interval <= 0:
            raise ValueError(
                f"grpo_config: 'checkpoint_interval' must be > 0 when checkpointing is enabled "
                f"(got {self.checkpoint_interval})."
            )

        if not isinstance(self.warmup_steps, int) or isinstance(self.warmup_steps, bool) or self.warmup_steps < 0:
            raise ValueError(f"grpo_config: 'warmup_steps' must be a non-negative int (got {self.warmup_steps!r}).")

        # LR scheduler name must be one of the TRL ``lr_scheduler_type`` values
        # GRPOTrainer supports.
        _allowed_lr_scheduler = {"constant", "constant_with_warmup", "cosine", "cosine_with_min_lr"}
        if self.lr_scheduler_type not in _allowed_lr_scheduler:
            raise ValueError(
                f"grpo_config: 'lr_scheduler_type' must be one of {sorted(_allowed_lr_scheduler)} "
                f"(got {self.lr_scheduler_type!r})."
            )
        # ``min_lr_rate`` is a fraction of base_lr (TRL semantics). Only
        # consulted by "cosine_with_min_lr"; still validate the range so a
        # misconfigured yaml fails at construction rather than silently.
        if self.lr_scheduler_type == "cosine_with_min_lr" and self.min_lr_rate is None:
            raise ValueError("grpo_config: 'min_lr_rate' is required when 'lr_scheduler_type' is 'cosine_with_min_lr'.")
        if self.min_lr_rate is not None and not (0.0 <= self.min_lr_rate <= 1.0):
            raise ValueError(f"grpo_config: 'min_lr_rate' must be in [0.0, 1.0] (got {self.min_lr_rate}).")
        # Grad clip norm is only consulted when clipping is enabled; guard the
        # positive-only invariant so a misconfigured yaml fails loudly.
        if self.use_clip_grad_norm and self.clip_grad_norm_max_norm <= 0.0:
            raise ValueError(
                f"grpo_config: 'clip_grad_norm_max_norm' must be > 0 when 'use_clip_grad_norm' is True "
                f"(got {self.clip_grad_norm_max_norm})."
            )

        if not isinstance(self.rollout_backend, str):
            raise TypeError(
                f"grpo_config: 'rollout_backend' must be a str, got {type(self.rollout_backend).__name__}. "
                f"Supported values: {list(ROLLOUT_BACKENDS)}."
            )
        if self.rollout_backend not in ROLLOUT_BACKENDS:
            raise ValueError(
                f"grpo_config: 'rollout_backend' must be one of {list(ROLLOUT_BACKENDS)} "
                f"(got {self.rollout_backend!r})."
            )
        if self.weight_sync_every < 1:
            raise ValueError(f"grpo_config: 'weight_sync_every' must be >= 1 (got {self.weight_sync_every}).")
        if self.backend.in_process and self.weight_sync_every != 1:
            raise ValueError(
                f"grpo_config: 'weight_sync_every' does not apply to rollout_backend={self.rollout_backend!r}, "
                f"which shares the trainer's model (got {self.weight_sync_every})."
            )
        if self.max_staleness is None:
            self.max_staleness = self.weight_sync_every
        if self.max_staleness < 0:
            raise ValueError(f"grpo_config: 'max_staleness' must be >= 0 (got {self.max_staleness}).")
        if (
            isinstance(self.rollout_queue_capacity, bool)
            or not isinstance(self.rollout_queue_capacity, int)
            or self.rollout_queue_capacity < 1
        ):
            raise ValueError(
                f"grpo_config: 'rollout_queue_capacity' must be an int >= 1 (got {self.rollout_queue_capacity!r})."
            )
        if self.backend.async_rollout:
            if self.weight_sync_every % self.num_iterations != 0:
                raise ValueError(
                    f"grpo_config: rollout_backend={self.rollout_backend!r} needs 'weight_sync_every' to be a "
                    f"multiple of 'num_iterations' (got {self.weight_sync_every} and {self.num_iterations}), because "
                    "the trainer pushes weights only between generation batches."
                )
            if self.max_staleness < self.weight_sync_every - self.num_iterations:
                raise ValueError(
                    f"grpo_config: max_staleness={self.max_staleness} < weight_sync_every - num_iterations="
                    f"{self.weight_sync_every - self.num_iterations} locks rollout_backend={self.rollout_backend!r}: "
                    "training waits for a fresh batch from inference, and inference waits for new weights from "
                    "training, forever. 'max_staleness' >= 'weight_sync_every' - 'num_iterations' is required."
                )
        if self.backend.transport == "mpi":
            if not isinstance(self.remote_rollout, RemoteRolloutConfig):
                raise ValueError(
                    f"grpo_config: rollout_backend={self.rollout_backend!r} needs a top-level "
                    "'remote_rollout_config' section."
                )
            if self.http_rollout is not None:
                raise ValueError(
                    f"grpo_config: 'http_rollout_config' does not apply to rollout_backend={self.rollout_backend!r}."
                )
        elif self.backend.transport == "http":
            if not isinstance(self.http_rollout, HttpRolloutConfig):
                raise ValueError(
                    f"grpo_config: rollout_backend={self.rollout_backend!r} needs a top-level "
                    "'http_rollout_config' section."
                )
            if self.remote_rollout is not None:
                raise ValueError(
                    f"grpo_config: 'remote_rollout_config' does not apply to rollout_backend={self.rollout_backend!r}."
                )
        else:
            if self.remote_rollout is not None:
                raise ValueError(
                    f"grpo_config: 'remote_rollout_config' does not apply to rollout_backend={self.rollout_backend!r}."
                )
            if self.http_rollout is not None:
                raise ValueError(
                    f"grpo_config: 'http_rollout_config' does not apply to rollout_backend={self.rollout_backend!r}."
                )

        # Reconcile deprecated RemoteRolloutConfig.top_k / top_p onto GRPOConfig.
        if self.remote_rollout is not None:
            if self.remote_rollout.top_k is not None:
                if self.top_k is not None and self.top_k != self.remote_rollout.top_k:
                    raise ValueError(
                        "grpo_config: both 'remote_rollout_config.top_k' (deprecated) and 'grpo_config.top_k' are set "
                        f"with different values ({self.remote_rollout.top_k} vs {self.top_k}); keep only 'grpo_config.top_k'."
                    )
                if self.top_k is None:
                    logging.warning(
                        "remote_rollout_config: 'top_k' is deprecated; set 'top_k' under training_config.grpo_config instead."
                    )
                    self.top_k = self.remote_rollout.top_k
            if self.remote_rollout.top_p is not None:
                if self.top_p is not None and self.top_p != self.remote_rollout.top_p:
                    raise ValueError(
                        "grpo_config: both 'remote_rollout_config.top_p' (deprecated) and 'grpo_config.top_p' are set "
                        f"with different values ({self.remote_rollout.top_p} vs {self.top_p}); keep only 'grpo_config.top_p'."
                    )
                if self.top_p is None:
                    logging.warning(
                        "remote_rollout_config: 'top_p' is deprecated; set 'top_p' under training_config.grpo_config instead."
                    )
                    self.top_p = self.remote_rollout.top_p
            if self.remote_rollout.rollout_queue_capacity is not None:
                legacy_cap = self.remote_rollout.rollout_queue_capacity
                if isinstance(legacy_cap, bool) or not isinstance(legacy_cap, int) or legacy_cap < 1:
                    raise ValueError(
                        f"remote_rollout_config: 'rollout_queue_capacity' must be an int >= 1 (got {legacy_cap!r})."
                    )
                if self.rollout_queue_capacity != 2 and self.rollout_queue_capacity != legacy_cap:
                    raise ValueError(
                        "grpo_config: both 'remote_rollout_config.rollout_queue_capacity' (deprecated) and "
                        f"'grpo_config.rollout_queue_capacity' are set with different values ({legacy_cap} vs "
                        f"{self.rollout_queue_capacity}); keep only 'grpo_config.rollout_queue_capacity'."
                    )
                logging.warning(
                    "remote_rollout_config: 'rollout_queue_capacity' is deprecated; "
                    "set 'rollout_queue_capacity' under training_config.grpo_config instead."
                )
                self.rollout_queue_capacity = legacy_cap

        if self.top_k is not None:
            if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or (self.top_k != -1 and self.top_k < 1):
                raise ValueError(f"grpo_config: 'top_k' must be -1 or an int >= 1 (got {self.top_k!r}).")
            if self.backend.in_process:
                raise ValueError(
                    f"grpo_config: 'top_k' is not supported on rollout_backend={self.rollout_backend!r} "
                    f"(got {self.top_k!r})."
                )
        if self.top_p is not None:
            if (
                isinstance(self.top_p, bool)
                or not isinstance(self.top_p, (int, float))
                or not math.isfinite(float(self.top_p))
                or not (0.0 < float(self.top_p) <= 1.0)
            ):
                raise ValueError(f"grpo_config: 'top_p' must be finite and in (0.0, 1.0] (got {self.top_p!r}).")
            if self.backend.in_process:
                raise ValueError(
                    f"grpo_config: 'top_p' is not supported on rollout_backend={self.rollout_backend!r} "
                    f"(got {self.top_p!r})."
                )

        # ``report_to`` is intentionally a plain string in this framework
        # (unlike TRL, which accepts a list). Reject lists/tuples early so a
        # copy-pasted TRL config surfaces the difference immediately.
        if not isinstance(self.report_to, str):
            raise TypeError(
                f"grpo_config: 'report_to' must be a str, got {type(self.report_to).__name__}. "
                "Supported values: 'none', 'wandb'."
            )
        _allowed_report_to = {"none", "wandb"}
        if self.report_to not in _allowed_report_to:
            raise ValueError(
                f"grpo_config: 'report_to' must be one of {sorted(_allowed_report_to)} " f"(got {self.report_to!r})."
            )

        if not isinstance(self.num_completions_to_print, int) or isinstance(self.num_completions_to_print, bool):
            raise TypeError(
                "grpo_config: 'num_completions_to_print' must be an int, "
                f"got {type(self.num_completions_to_print).__name__}."
            )
        if self.num_completions_to_print < 0:
            raise ValueError(
                f"grpo_config: 'num_completions_to_print' must be >= 0 (got {self.num_completions_to_print})."
            )
        if self.log_completions and self.num_completions_to_print == 0:
            logging.warning(
                "grpo_config: 'log_completions' is True but 'num_completions_to_print' is 0; "
                "no completions will be logged. Set 'num_completions_to_print' > 0 to enable."
            )

        # Warn (once per construction) when a deprecated field is explicitly set.
        # TODO: remove this field and warning once all configs have migrated.
        if self.batch_size is not None:
            logging.warning(
                "grpo_config: 'batch_size' is deprecated and ignored; the generation batch "
                "size is now derived from per_device_train_batch_size, num_devices, "
                "num_generations, and gradient_accumulation_steps. Remove it from your config."
            )

    @property
    def backend(self) -> RolloutBackend:
        return ROLLOUT_BACKENDS[self.rollout_backend]


def get_grpo_config(yaml_config: dict, output_dir: str = "") -> GRPOConfig:
    """Build a :class:`GRPOConfig` from a top-level YAML config dict.

    Looks for ``training_config.grpo_config`` in ``yaml_config`` and constructs
    a :class:`GRPOConfig` from it. ``output_dir`` defaults to an empty string so
    callers can fill it in once they have picked a run directory. The run's
    ``training_config.precision`` block, if any, becomes ``GRPOConfig.precision``.
    """
    tc = yaml_config.get("training_config", {})
    grpo_section = tc.get("grpo_config")
    if grpo_section is None:
        raise ValueError("training_config must contain a 'grpo_config' section")
    fields = dict(grpo_section)
    fields.setdefault("output_dir", output_dir)

    # The precision block has one place in the YAML, next to the optimizer it is applied with.
    if "precision" in fields:
        raise ValueError(
            "grpo_config: 'precision' belongs under training_config.precision, next to training_config.optimizer."
        )
    fields["precision"] = tc.get("precision")

    # Backwards-compatibility shim for the transition period.
    # ``micro_batch_size`` was renamed to ``per_device_train_batch_size``. Accept
    # the old name so existing configs keep working, mapping its value onto the
    # new field. TODO: deprecated — remove this shim (and the warning) once all
    # configs have migrated to ``per_device_train_batch_size``.
    if "micro_batch_size" in fields:
        old_value = fields.pop("micro_batch_size")
        if "per_device_train_batch_size" in fields and fields["per_device_train_batch_size"] != old_value:
            raise ValueError(
                "grpo_config: both 'micro_batch_size' (deprecated) and 'per_device_train_batch_size' are set with different values; "
                "remove 'micro_batch_size' and keep only 'per_device_train_batch_size'."
            )
        logging.warning(
            "grpo_config: 'micro_batch_size' is deprecated and will be removed; "
            "use 'per_device_train_batch_size' instead."
        )
        fields.setdefault("per_device_train_batch_size", old_value)

    remote_section = yaml_config.get("remote_rollout_config")
    if remote_section is not None:
        fields.setdefault("remote_rollout", RemoteRolloutConfig(**remote_section))

    http_section = yaml_config.get("http_rollout_config")
    if http_section is not None:
        fields.setdefault("http_rollout", HttpRolloutConfig(**http_section))

    peft_section = yaml_config.get("peft_config")
    if peft_section is not None:
        fields.setdefault("peft_config", peft_section)

    return GRPOConfig(**fields)


# Fixed base column order in the CSV. Callback-timing columns are appended after
# these; any extra scalar keys populated on ``trainer.metrics`` follow. The
# header line is materialised together with the first row on the first logging
# step (see :meth:`GRPOMonitor._write_csv_header`).
_CSV_BASE_COLUMNS = (
    "step",
    "reward_mean",
    "reward_std",
    "mean_completion_len",
    "min_completion_len",
    "max_completion_len",
    "lr",
    "step_time_s",
    "generation_time_s",
    "reward_time_s",
    "rollout_wait_s",
    "weight_sync_time_s",
    "rollout_weight_version",
    "rollouts_dropped",
    "rollout_staleness_mean",
    "rollout_staleness_max",
    "logprob_mismatch_mean",
    "logprob_mismatch_max",
    "clip_frac",
    "ratio_masked_frac",
    "kl_mean",
)


# Metric keys that carry per-step sample payloads (not scalars) and should
# never be forwarded to the CSV or to wandb as scalars. Kept as a module-level
# constant so both the CSV writer and the wandb sink agree.
_NON_CSV_KEYS = frozenset({"completions", "prompts", "rewards"})


class _MetricStats:
    """Constant-memory running stats for a single metric key."""

    __slots__ = ("sum", "count", "min", "max", "last")

    def __init__(self) -> None:
        self.sum = 0.0
        self.count = 0
        self.min = math.inf
        self.max = -math.inf
        self.last = float("nan")

    def push(self, value: float) -> None:
        self.sum += value
        self.count += 1
        if value < self.min:
            self.min = value
        if value > self.max:
            self.max = value
        self.last = value


# Per-key aggregation policy for interval emission. Anything not listed defaults
# to ``"mean"`` (matching TRL, which averages every metric it logs).
_AGG_POLICY: dict[str, str] = {
    "min_completion_len": "min",
    "max_completion_len": "max",
    "lr": "last",
    "logprob_mismatch_max": "max",
    "rollout_staleness_max": "max",
}


def _aggregate(key: str, r: _MetricStats) -> float:
    policy = _AGG_POLICY.get(key, "mean")
    if policy == "min":
        return r.min
    if policy == "max":
        return r.max
    if policy == "last":
        return r.last
    return r.sum / max(r.count, 1)


class GRPOMonitor(TrainerCallback):
    """CSV + console + optional wandb logger for GRPO training.

    The trainer auto-appends a :class:`GRPOMonitor` to its callback list unless
    the config sets ``disable_default_monitor=True``. It writes a
    ``grpo_metrics.csv`` under the config's ``output_dir``, prints a per-step
    log line, and — when ``report_to == "wandb"`` — calls ``wandb.init(...)``
    itself (matching the TRL / ``transformers`` convention) and forwards scalar
    metrics + a small completions table.

    Args:
        config: The :class:`GRPOConfig` in use. ``output_dir`` (where the CSV
            lands), ``report_to`` (``"none"`` or ``"wandb"``), ``run_name``
            (wandb run name), ``log_completions`` and
            ``num_completions_to_print`` are read from it. The trainer wires
            this up automatically.
    """

    def __init__(self, config: GRPOConfig) -> None:
        self._config = config
        self._output_dir = config.output_dir
        self._report_to = config.report_to
        self._run_name = config.run_name
        self._log_completions = config.log_completions
        self._num_completions_to_print = config.num_completions_to_print

        self._csv_path = os.path.join(self._output_dir, "grpo_metrics.csv") if self._output_dir else None
        # Frozen list of CSV columns; populated on the first ``_write_csv_row``
        # call so that the header reflects the actual contents of ``trainer.metrics``
        # at the first logging step (including keys populated by user callbacks
        # in their ``on_step_end``). Empty means "header not written yet".
        self._columns: list[str] = []
        # Snapshot of the callback classes present at ``on_train_begin`` — used
        # to seed the ``<Callback>_time_s`` columns in the header. Captured then
        # rather than at write time so mutations to ``trainer.callbacks`` after
        # training starts do not silently churn the CSV schema.
        self._callback_time_columns: list[str] = []
        # One-time-warning flags to avoid spamming logs on every step.
        self._warned_missing_wandb = False
        self._warned_unknown_columns: set[str] = set()

        self._wandb_active = False
        # Whether this callback owns the wandb run (i.e. it called
        # ``wandb.init`` itself). If a caller already started a run before the
        # trainer was constructed, we log into it but don't finish it in
        # ``on_train_end`` — that stays the caller's responsibility.
        self._wandb_owned = False

        # Per-key running stats accumulated every step; flushed to CSV / wandb
        # (as interval-mean, or the policy in ``_AGG_POLICY``) every
        # ``logging_steps`` steps.
        self._running: dict[str, _MetricStats] = defaultdict(_MetricStats)

    # -- lifecycle -----------------------------------------------------------

    def on_train_begin(self, trainer: Any) -> None:
        # Skip GRPOMonitor: its cost is deliberately outside step_time_s and it
        # never writes a ``{Callback}_time_s`` entry, so a column would always be empty.
        self._callback_time_columns = [
            f"{type(cb).__name__}_time_s" for cb in trainer.callbacks if not isinstance(cb, GRPOMonitor)
        ]

        if self._csv_path is not None:
            os.makedirs(self._output_dir, exist_ok=True)
            if getattr(trainer, "global_step", 0) > 0 and os.path.isfile(self._csv_path):
                with open(self._csv_path, mode="r", newline="") as f:
                    header_row = next(csv.reader(f), None)
                if header_row:
                    self._columns = list(header_row)

        if self._report_to == "wandb":
            self._start_wandb(trainer)

    def on_step_end(self, trainer: Any, step: int, *args: Any, **kwargs: Any) -> None:
        metrics: dict[str, Any] = getattr(trainer, "metrics", None) or dict(kwargs)
        self._accumulate(metrics)

        if not self._is_logging_step(step):
            return

        row: dict[str, Any] = {k: _aggregate(k, r) for k, r in self._running.items()}
        for key in _NON_CSV_KEYS:
            if key in metrics:
                row[key] = metrics[key]

        self._log_console(step, row)
        self._write_csv_row(step, row)
        self._maybe_log_completions(step, row)
        self._maybe_log_wandb(step, row)
        self._running.clear()

    def _accumulate(self, metrics: dict[str, Any]) -> None:
        for key, value in metrics.items():
            if key in _NON_CSV_KEYS:
                continue
            if isinstance(value, (bool, int, float)) and not (isinstance(value, float) and math.isnan(value)):
                self._running[key].push(float(value))

    def _is_logging_step(self, step: int) -> bool:
        ls = self._config.logging_steps
        return ls > 0 and step % ls == 0

    def on_train_end(self, trainer: Any) -> None:
        logging.info("Training complete.")
        if self._wandb_active and self._wandb_owned:
            _wandb.finish()

    # -- helpers -------------------------------------------------------------

    def _start_wandb(self, trainer: Any) -> None:
        if _wandb is None:
            logging.warning(
                "GRPOMonitor: report_to='wandb' but the 'wandb' package is not installed; "
                "falling back to console + CSV logging only."
            )
            self._warned_missing_wandb = True
            return

        if getattr(_wandb, "run", None) is not None:
            # A run was already opened by the caller — log into it but don't
            # own its lifecycle. This preserves the escape hatch for users who
            # want full control over ``wandb.init`` (custom tags, groups, etc.).
            self._wandb_active = True
            self._wandb_owned = False
            logging.info("GRPOMonitor: reusing existing wandb run (%s).", _wandb.run.name)
            return

        # Project / entity / mode follow the TRL + transformers convention of
        # coming from ``WANDB_*`` env vars; only ``run_name`` is a config field.
        _wandb.init(
            project=os.environ.get("WANDB_PROJECT"),
            name=self._run_name,
            entity=os.environ.get("WANDB_ENTITY"),
            mode=os.environ.get("WANDB_MODE"),
            config=_build_wandb_config(trainer),
        )
        self._wandb_active = True
        self._wandb_owned = True
        logging.info(
            "GRPOMonitor: wandb.init() called (project=%s, run=%s).",
            os.environ.get("WANDB_PROJECT") or "<default>",
            self._run_name or "<auto>",
        )

    def _log_console(self, step: int, metrics: dict[str, Any]) -> None:
        logs = {"step": step, **{k: v for k, v in metrics.items() if k not in _NON_CSV_KEYS}}
        logging.info(logs)

    def _write_csv_row(self, step: int, metrics: dict[str, Any]) -> None:
        if self._csv_path is None:
            return

        if not self._columns:
            self._write_csv_header(metrics)

        row_values = [step if col == "step" else _format_cell(metrics.get(col, float("nan"))) for col in self._columns]
        with open(self._csv_path, mode="a", newline="") as f:
            csv.writer(f).writerow(row_values)

        self._warn_unknown_keys(metrics)

    def _write_csv_header(self, metrics: dict[str, Any]) -> None:
        """Derive the CSV column list from the first row's metrics and write the header.

        Called once, on the first logging step. Columns are the base scalars,
        then the ``<Callback>_time_s`` columns captured in ``on_train_begin``,
        then any other numeric keys already populated on ``trainer.metrics``.
        """
        extras = [
            k
            for k in metrics
            if k not in _NON_CSV_KEYS and k not in _CSV_BASE_COLUMNS and k not in self._callback_time_columns
        ]
        self._columns = list(_CSV_BASE_COLUMNS) + self._callback_time_columns + extras
        with open(self._csv_path, mode="w", newline="") as f:
            csv.writer(f).writerow(self._columns)

    def _warn_unknown_keys(self, metrics: dict[str, Any]) -> None:
        """Log a one-time warning for any metric key that appeared after the header froze.

        On the first row this is a no-op — ``_write_csv_header`` derives the
        columns from ``metrics`` so every key present is already in
        ``self._columns``.
        """
        for key in metrics:
            if key in _NON_CSV_KEYS or key in self._columns or key in self._warned_unknown_columns:
                continue
            self._warned_unknown_columns.add(key)
            logging.warning(
                "GRPOMonitor: metric %r first appeared after the CSV header was frozen; "
                "it will not be written to %s.",
                key,
                self._csv_path,
            )

    def _maybe_log_completions(self, step: int, metrics: dict[str, Any]) -> None:
        if not self._log_completions or self._num_completions_to_print <= 0:
            return
        completions: Iterable[str] = metrics.get("completions", []) or []
        prompts: Iterable[str] = metrics.get("prompts", []) or []
        rewards: Iterable[float] = metrics.get("rewards", []) or []
        for i, (prompt, completion, reward) in enumerate(zip(prompts, completions, rewards)):
            if i >= self._num_completions_to_print:
                break
            logging.info(
                "[completion %d @ step %d] reward=%.4f\n  prompt=%r\n  completion=%r",
                i,
                step,
                _as_float(reward),
                _preview(prompt),
                _preview(completion),
            )

    def _maybe_log_wandb(self, step: int, metrics: dict[str, Any]) -> None:
        if not self._wandb_active:
            return
        # Only forward numeric scalars to wandb — string / list metrics (like
        # ``completions``) are handled separately as a ``wandb.Table`` below.
        scalar_payload: dict[str, Any] = {}
        for key, value in metrics.items():
            if key in _NON_CSV_KEYS:
                continue
            if isinstance(value, (bool, int, float)) and not (isinstance(value, float) and math.isnan(value)):
                scalar_payload[f"grpo/{key}"] = value
        if scalar_payload:
            _wandb.log(scalar_payload, step=step)

        if self._log_completions and self._num_completions_to_print > 0:
            prompts = list(metrics.get("prompts", []) or [])[: self._num_completions_to_print]
            completions = list(metrics.get("completions", []) or [])[: self._num_completions_to_print]
            rewards = list(metrics.get("rewards", []) or [])[: self._num_completions_to_print]
            if prompts and completions:
                table = _wandb.Table(columns=["step", "prompt", "completion", "reward"])
                for prompt, completion, reward in zip(prompts, completions, rewards):
                    table.add_data(step, _preview(prompt), _preview(completion), _as_float(reward))
                _wandb.log({"grpo/completions": table}, step=step)


def _build_wandb_config(trainer: Any) -> dict:
    """Assemble the ``config`` payload logged to wandb at run start.

    Includes the full :class:`GRPOConfig` (via ``asdict``), the model source,
    and the raw optimizer dict — enough to reproduce a run from the wandb
    settings tab.
    """
    payload: dict = {}
    cfg = getattr(trainer, "config", None)
    if cfg is not None:
        try:
            payload.update(asdict(cfg))
        except TypeError:
            pass
    model_source = getattr(trainer, "model_source", None)
    if model_source is not None:
        payload["model_source"] = model_source
    optimizer_dict = getattr(trainer, "optimizer_dict", None)
    if optimizer_dict:
        payload["optimizer"] = dict(optimizer_dict)
    return payload


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _format_cell(value: Any) -> Any:
    if isinstance(value, (int, float, str)) or value is None:
        return value
    return str(value)


def _preview(text: Any, max_len: int = 300) -> str:
    s = str(text).replace("\n", " ")
    return s if len(s) <= max_len else s[: max_len - 1] + "\u2026"


def dispatch_reward(
    reward_func: Callable[..., List[float]],
    completions: List[str],
    prompts: List[str],
    batch_columns: dict,
) -> List[float]:
    sig = inspect.signature(reward_func)
    params = sig.parameters
    has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    data_pool = {"completions": completions, "prompts": prompts, **batch_columns}

    if has_kwargs:
        return reward_func(**data_pool)

    call_kwargs = {name: data_pool[name] for name in params if name in data_pool}
    return reward_func(**call_kwargs)


def _derive_reward_names(funcs: List[Callable]) -> List[str]:
    """Derive a unique, human-readable name per reward function.

    Uses ``fn.__name__`` when available; falls back to ``reward_{i}`` for
    lambdas and other unnamed callables. Duplicate names are disambiguated
    with a ``_2`` / ``_3`` suffix so per-component metric keys stay unique.
    """
    names: List[str] = []
    seen: dict[str, int] = {}
    for i, fn in enumerate(funcs):
        raw = getattr(fn, "__name__", None) or f"reward_{i}"
        if raw == "<lambda>":
            raw = f"reward_{i}"
        if raw in seen:
            seen[raw] += 1
            names.append(f"{raw}_{seen[raw]}")
        else:
            seen[raw] = 1
            names.append(raw)
    return names


def compute_advantages_host(rewards_np: np.ndarray, group_size: int) -> np.ndarray:
    """Compute group-relative advantages on the host, kept in host order.

    ``rewards_np`` has shape ``[B]`` with ``B = num_groups * group_size`` and
    contiguous groups of length ``group_size`` (all completions of prompt 0,
    then prompt 1, ...). Returns an array of the same shape and order where
    each element has had its group (per-prompt) mean subtracted.

    Doing the group reduction on the host means the advantages never need to be
    co-located by group on a device, so groups are free to straddle devices.
    The advantages are deliberately returned in host order (NOT regrouped per
    device) so that each micro-batch slice can later be sharded along axis 0 in
    the exact same group-agnostic, host-order way as the :func:`layout_microbatch`
    token tensors that feed the trainer's policy forward. That alignment is what
    keeps every completion paired with its own advantage on every device; see
    :func:`upload_micro_advantages`.
    """
    B = rewards_np.shape[0]
    assert B % group_size == 0, "rewards length must be divisible by group_size"
    grouped = rewards_np.reshape(-1, group_size).astype(np.float32)
    advantages = grouped - grouped.mean(axis=1, keepdims=True)
    return advantages.reshape(B)


def upload_micro_advantages(adv_np: np.ndarray, mapper: Any, num_devices: int) -> Any:
    """Upload one micro-batch's advantages, sharded to match the policy log-probs.

    ``adv_np`` is the host-order advantage slice for a single micro-batch (shape
    ``[mb]``, where ``mb`` is the micro-batch size). It is sharded along axis 0
    across the mesh, so device ``d`` receives host rows
    ``[d * mb_local : (d + 1) * mb_local]`` — the SAME contiguous,
    group-agnostic split the trainer applies to the :func:`layout_microbatch`
    ``[mb, Tp]`` tensors for the very same micro-batch. Because both
    tensors are sharded the same way over the same host-order list, device-local
    row ``r`` of the advantages corresponds to device-local row ``r`` of the
    log-probs, i.e. the same completion.

    Returns a ``ttnn.Tensor`` of global shape ``[mb, 1]`` (per device
    ``[mb_local, 1]``), ready to broadcast-multiply the per-completion loss.
    """
    mb = adv_np.shape[0]
    assert mb % num_devices == 0, f"micro-batch size ({mb}) must be divisible by num_devices ({num_devices})"
    mb_local = mb // num_devices
    adv_4d = adv_np.reshape(mb, 1, 1, 1).astype(np.float32)
    adv_ttml = ttml.autograd.Tensor.from_numpy(adv_4d, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)
    adv_rm = ttnn.to_layout(adv_ttml.get_value(), ttnn.Layout.ROW_MAJOR)
    return ttnn.reshape(adv_rm, [mb_local, 1])


def iter_micro_batch(
    prompts: List[List[int]],
    completions: List[List[int]],
    micro_batch_size: int = 16,
) -> Iterator[Tuple[List[List[int]], List[List[int]]]]:
    for start in range(0, len(completions), micro_batch_size):
        end = min(start + micro_batch_size, len(completions))

        yield prompts[start:end], completions[start:end]


def _build_lr_scheduler(optimizer: Any, cfg: GRPOConfig, total_steps: int) -> Optional[Any]:
    """LR scheduler for ``cfg.lr_scheduler_type``, or ``None`` for a constant LR.

    Warmup trains 0-indexed step ``i`` at ``base_lr * (i + 1) / warmup_steps``; the cosine types then
    decay to ``base_lr * min_lr_rate`` (0 for ``"cosine"``) at ``total_steps``.
    """
    warmup_steps = cfg.warmup_steps
    # Even a no-op scheduler raises for optimizers with supports_lr_scheduling=False.
    if cfg.lr_scheduler_type == "constant" or (cfg.lr_scheduler_type == "constant_with_warmup" and warmup_steps <= 1):
        return None
    if not getattr(optimizer, "supports_lr_scheduling", True):
        raise ValueError(
            f"{type(optimizer).__name__} does not support LR schedules; use lr_scheduler_type='constant', "
            f"or 'constant_with_warmup' with warmup_steps <= 1 (got lr_scheduler_type="
            f"{cfg.lr_scheduler_type!r}, warmup_steps={warmup_steps})."
        )
    warmup = LinearScheduler(optimizer, 1.0 / warmup_steps, 1.0, max(1, warmup_steps - 1)) if warmup_steps > 0 else None
    decay_steps = total_steps - warmup_steps
    if cfg.lr_scheduler_type == "constant_with_warmup" or decay_steps <= 0:
        return warmup
    if cfg.lr_scheduler_type == "cosine_with_min_lr":
        min_lr_rate = float(cfg.min_lr_rate)

        # Keep the floor relative to each group's own base LR (HF semantics).
        def _cosine_with_floor(step: int) -> float:
            progress = min(step / decay_steps, 1.0)
            return min_lr_rate + (1.0 - min_lr_rate) * 0.5 * (1.0 + math.cos(math.pi * progress))

        decay = LambdaScheduler(optimizer, _cosine_with_floor)
    else:
        decay = CosineAnnealingScheduler(optimizer, decay_steps, 0.0)
    if warmup is None:
        return decay
    return SequentialScheduler(optimizer, [warmup, decay], [warmup_steps, decay_steps])


def layout_microbatch(
    prompts: List[List[int]],
    completions: List[List[int]],
    pad_token: int,
    loss_mask_rows: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Right-padded next-token layout for one micro-batch.

    Row ``i`` holds ``seq = prompts[i] + completions[i]`` shifted for next-token
    prediction: ``inputs[i, :L] = seq[:-1]`` and ``targets[i, :L] = seq[1:]``
    with ``L = len(seq) - 1``; pad tokens fill ``[L, Tp)``. Completion token
    ``j`` is therefore predicted at column ``len(prompts[i]) - 1 + j``, which is
    where ``mask`` is 1.0 (or ``loss_mask_rows[i, j]`` for multi-turn rollouts,
    masking out tool/environment observation tokens while keeping them in causal
    context). ``Tp`` is the tile-rounded max ``L`` over the micro-batch.
    Padding only on the right means a plain causal mask keeps real tokens from
    attending to pads.

    Returns ``(inputs [B, Tp] uint32, targets [B, Tp] uint32, mask [B, Tp] float32, Tp)``.
    """
    assert len(prompts) == len(completions)
    B = len(prompts)
    Tp = round_up_to_tile(max(len(p) + len(c) - 1 for p, c in zip(prompts, completions)))
    inputs = np.full((B, Tp), pad_token, dtype=np.uint32)
    targets = np.full((B, Tp), pad_token, dtype=np.uint32)
    mask = np.zeros((B, Tp), dtype=np.float32)
    for i, (p, c) in enumerate(zip(prompts, completions)):
        if len(p) < 2:
            raise ValueError("Prompt is too short")
        seq = list(p) + list(c)
        if len(seq) < 2:
            raise ValueError("Sequence is too short")
        L = len(seq) - 1
        inputs[i, :L] = np.asarray(seq[:-1], dtype=np.uint32)
        targets[i, :L] = np.asarray(seq[1:], dtype=np.uint32)
        start = len(p) - 1
        if loss_mask_rows is not None:
            mask[i, start : start + len(c)] = loss_mask_rows[i, : len(c)]
        else:
            mask[i, start : start + len(c)] = 1.0
    return inputs, targets, mask, Tp


def policy_nlog_probs(
    model: Any, inputs: np.ndarray, targets: np.ndarray, *, mapper: Any = None, temperature: float = 1.0
) -> ttml.autograd.Tensor:
    """Teacher-forced forward over the :func:`layout_microbatch` tensors.
    Returns ``-log pi(target)`` of shape ``[B_local, Tp]``.
    """
    B, Tp = inputs.shape
    x = ttml.autograd.Tensor.from_numpy(
        inputs.reshape(B, 1, 1, Tp), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, mapper
    )
    # Per-device row count after sharding: correct for DDP, FSDP and single device alike.
    B_local = int(x.shape()[0])
    # The composite SDPA has no causal default, so a model built with it needs the mask.
    mask = build_causal_mask(Tp, device=True) if getattr(model.config, "use_composite_sdpa", False) else None
    logits = model(x, mask)
    if temperature > 0 and temperature != 1.0:
        logits = logits * (1.0 / temperature)
    tgt = ttml.autograd.Tensor.from_numpy(targets, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, mapper)
    nlog = ttml.ops.loss.cross_entropy_loss(logits, tgt, ttml.ops.ReduceType.NONE)
    return ttml.ops.reshape.reshape(nlog, [B_local, Tp])


def place_old_nlog_probs(
    prompts: List[List[int]],
    completions: List[List[int]],
    logprobs_rows: np.ndarray,
    Tp: int,
) -> np.ndarray:
    """Place the sampler's ``log pi_old`` rows into the :func:`layout_microbatch` layout.

    ``logprobs_rows`` is the ``[B, max_completion_length]`` slice of
    ``RolloutBatch.logprobs`` for this micro-batch, holding ``+log pi_old`` of
    completion token ``j`` at column ``j``. Returns ``[B, Tp]`` float32
    NEGATIVE log-probs (the sign the GRPO loss uses) with completion token ``j``
    of row ``r`` at column ``len(prompts[r]) - 1 + j``; every other column is 0.
    """
    old = np.zeros((len(prompts), Tp), dtype=np.float32)
    for r, (p, c) in enumerate(zip(prompts, completions)):
        s = len(p) - 1
        old[r, s : s + len(c)] = -logprobs_rows[r, : len(c)]
    return old


def clipping_stats(
    old_np: np.ndarray,
    new_np: np.ndarray,
    mask_np: np.ndarray,
    adv_np: np.ndarray,
    eps: float,
    *,
    eps_high: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per completion token: ``|log pi - log pi_old|``, and whether the clipped term is the minimum (zero gradient).

    ``old_np`` / ``new_np`` are ``[B, Tp]`` negative log-probs, ``mask_np`` the completion mask, ``adv_np`` ``[B]``.
    ``eps_high`` defaults to ``eps`` (symmetric clipping).
    """
    hi = float(eps if eps_high is None else eps_high)
    log_ratio = old_np - new_np
    ratio = np.exp(log_ratio)
    adv = adv_np[:, None]
    clipped = ((ratio > 1.0 + hi) & (adv > 0)) | ((ratio < 1.0 - eps) & (adv < 0))
    tokens = mask_np > 0
    return np.abs(log_ratio[tokens]), clipped[tokens]


def ratio_mask_stats(
    old_np: np.ndarray,
    new_np: np.ndarray,
    mask_np: np.ndarray,
    *,
    ratio_mask_min: Optional[float] = None,
    ratio_mask_max: Optional[float] = None,
) -> np.ndarray:
    """Per completion token: whether ``ratio = exp(old_np - new_np)`` fell outside ``[ratio_mask_min, ratio_mask_max]``."""
    tokens = mask_np > 0
    if ratio_mask_min is None and ratio_mask_max is None:
        return np.zeros(int(tokens.sum()), dtype=bool)
    ratio = np.exp(old_np[tokens] - new_np[tokens])
    masked = np.zeros_like(ratio, dtype=bool)
    if ratio_mask_min is not None:
        masked |= ratio < float(ratio_mask_min)
    if ratio_mask_max is not None:
        masked |= ratio > float(ratio_mask_max)
    return masked


def kl_stats(new_np: np.ndarray, ref_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
    """Per completion token Schulman k3 KL ``exp(d) - d - 1`` where ``d = new_np - ref_np = log(pi_ref / pi_new)``."""
    tokens = mask_np > 0
    d = np.clip(new_np[tokens] - ref_np[tokens], -20.0, 20.0)
    return np.exp(d) - d - 1.0


def _count_batch_unmasked_tokens(batch: RolloutBatch) -> float:
    """Global count of unmasked completion tokens across all completions in ``batch``."""
    if batch.loss_mask is None:
        return float(sum(len(c) for c in batch.completions))
    return float(sum(float(batch.loss_mask[i, : len(c)].sum()) for i, c in enumerate(batch.completions)))


def save_checkpoint(
    model: Any,
    step: int,
    output_dir: str,
    tokenizer: Any = None,
    grpo_config: Optional[GRPOConfig] = None,
    optimizer: Any = None,
    model_source: Optional[str] = None,
    learning_rate: Optional[float] = None,
    *,
    lr_scheduler: Any = None,
    rollout_batch_source: Any = None,
) -> None:
    if grpo_config is not None and getattr(grpo_config, "checkpoint_format", "dcp") == "dcp":
        save_dcp_checkpoint(
            model,
            step,
            output_dir,
            tokenizer=tokenizer,
            grpo_config=grpo_config,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            rollout_batch_source=rollout_batch_source,
            model_source=model_source,
            learning_rate=learning_rate,
        )
        return

    ckpt_dir = os.path.join(output_dir, "checkpoints", f"grpo_step_{step}")
    os.makedirs(ckpt_dir, exist_ok=True)

    header = {
        "global_step": step,
        "learning_rate": learning_rate,
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.random.get_rng_state()},
        "grpo_config": asdict(grpo_config) if grpo_config is not None else None,
    }
    checkpointing.save_checkpoint(
        os.path.join(ckpt_dir, CHECKPOINT_FILE), header=header, model_params=model.parameters(), optimizer=optimizer
    )

    if model_source:
        try:
            from transformers import AutoConfig

            hf_config = AutoConfig.from_pretrained(model_source)
            hf_config.save_pretrained(ckpt_dir)
        except Exception as exc:
            logging.warning("Could not save HF config for %s: %s", model_source, exc)

    if tokenizer is not None:
        tokenizer.save_pretrained(ckpt_dir)

    if grpo_config is not None:
        gen_config = {
            "temperature": grpo_config.temperature,
            "max_new_tokens": grpo_config.max_completion_length,
        }
        if tokenizer is not None:
            gen_config["eos_token_id"] = tokenizer.eos_token_id
            gen_config["pad_token_id"] = tokenizer.pad_token_id
        with open(os.path.join(ckpt_dir, "generation_config.json"), "w") as f:
            json.dump(gen_config, f, indent=2)

    with open(os.path.join(ckpt_dir, "timestamp.txt"), "w") as f:
        f.write(datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC\n"))


def _trainable_parameters(model: Any) -> Any:
    """Return a ``ttml.NamedParameters`` containing only parameters with ``requires_grad=True``."""
    params = model.parameters()
    if all(t.get_requires_grad() for t in params.values()):
        return params
    trainable = ttml.NamedParameters()
    for name, tensor in params.items():
        if tensor.get_requires_grad():
            trainable[name] = tensor
    return trainable


class _TrainableModelView:
    """Thin adapter exposing only trainable parameters to ``create_optimizer`` and ``validate_clip_grad_norm``."""

    def __init__(self, model: Any) -> None:
        self._model = model

    def parameters(self) -> Any:
        return _trainable_parameters(self._model)


def _validate_remote_inputs(config: GRPOConfig, transformer_config: Any, device_config: Any, model_source: str) -> None:
    if config.backend.sampler in ("ttt", "http") and transformer_config.model_type not in ("llama", "qwen3"):
        raise ValueError(
            f"GRPOTrainer: rollout_backend={config.rollout_backend!r} supports Llama and Qwen3 models only, "
            f"got model_type={transformer_config.model_type!r}."
        )
    if config.backend.in_process:
        return
    if config.backend.transport == "mpi":
        if getattr(device_config, "enable_fsdp", False):
            raise ValueError(
                f"GRPOTrainer: rollout_backend={config.rollout_backend!r} does not support FSDP: "
                "the weight push needs replicated parameters."
            )
        if os.path.exists(model_source):
            raise ValueError(
                f"GRPOTrainer: rollout_backend={config.rollout_backend!r} needs a HuggingFace Hub model id, "
                f"got local path {model_source!r}."
            )


def _is_http_unsupported(exc: RuntimeError) -> bool:
    cause = exc.__cause__
    return isinstance(cause, urllib.error.HTTPError) and cause.code in (404, 405, 501)


def _normalize_model_ref(ref: str) -> str:
    return os.path.realpath(ref) if os.path.exists(ref) else ref.strip()


def _is_local_checkpoint_dir(model_source: str) -> bool:
    return os.path.isdir(model_source) and os.path.exists(os.path.join(model_source, CHECKPOINT_FILE))


def _check_worker_model_match(url: str, worker_model: str, model_source: str) -> None:
    if not worker_model:
        return
    if _is_local_checkpoint_dir(model_source):
        # Resuming GRPO from a local checkpoint directory while the rollout worker booted from
        # the base HuggingFace model id is expected; step-0 weight push overwrites the weights.
        if _normalize_model_ref(worker_model) != _normalize_model_ref(model_source):
            logging.warning(
                "Rollout worker at %s reports model %r while trainer resumes from local checkpoint %r; "
                "assuming compatible architecture (weights will be pushed at step 0).",
                url,
                worker_model,
                model_source,
            )
        return
    if _normalize_model_ref(worker_model) != _normalize_model_ref(model_source):
        raise ValueError(
            f"Rollout worker model mismatch at {url}: worker reports {worker_model!r}, trainer has {model_source!r}."
        )


def _validate_http_worker_info(
    url: str,
    *,
    sender: Any,
    model_source: str,
    timeout_s: float,
    max_completion_length: Optional[int] = None,
) -> None:
    """Best-effort startup check against ``GET /get_server_info`` (with OpenAI ``GET /v1/models`` fallback)."""
    from .remote_rollout.http_client import http_json

    base = url.rstrip("/")
    req_timeout = min(float(timeout_s), 10.0)
    info: Optional[Dict[str, Any]] = None
    try:
        info = http_json(f"{base}/get_server_info", method="GET", timeout_s=req_timeout, strict_json=True)
    except RuntimeError as exc:
        if not _is_http_unsupported(exc):
            raise

    if info is not None:
        for field, expected in (("num_chunks", sender.summary.num_chunks), ("total_bytes", sender.summary.total_bytes)):
            if field in info and info[field] is not None:
                val = info[field]
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ValueError(f"Rollout worker at {url} returned invalid {field}={val!r}; expected integer.")
                if val != expected:
                    raise ValueError(
                        f"Rollout worker weight table mismatch at {url}: {field}={val} != sender {field}={expected}."
                    )
        if max_completion_length is not None and info.get("max_seq_len") is not None:
            max_seq = info["max_seq_len"]
            if isinstance(max_seq, bool) or not isinstance(max_seq, int):
                raise ValueError(f"Rollout worker at {url} returned invalid max_seq_len={max_seq!r}; expected integer.")
            if max_seq < max_completion_length:
                raise ValueError(
                    f"Rollout worker at {url} reports max_seq_len={max_seq} < max_completion_length={max_completion_length}."
                )
        worker_model = info.get("model_path") or info.get("model")
        if isinstance(worker_model, str):
            _check_worker_model_match(url, worker_model, model_source)
        return

    # OpenAI-compatible fallback: check GET /v1/models for model identity.
    models_url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
    try:
        models_resp = http_json(models_url, method="GET", timeout_s=req_timeout, strict_json=True)
    except RuntimeError as exc:
        if _is_http_unsupported(exc):
            return
        raise

    data = models_resp.get("data")
    if isinstance(data, list) and data:
        model_ids = [item.get("id") for item in data if isinstance(item, dict) and isinstance(item.get("id"), str)]
        if model_ids and all(_normalize_model_ref(mid) != _normalize_model_ref(model_source) for mid in model_ids):
            if not _is_local_checkpoint_dir(model_source):
                raise ValueError(
                    f"Rollout worker model mismatch at {url}: /v1/models reports {model_ids!r}, "
                    f"trainer has {model_source!r}."
                )


class GRPOTrainer:
    def __init__(
        self,
        transformer_config: Any,
        device_config: Any,
        model_source: str,
        dataset_func: Callable[[], Any],
        config: GRPOConfig,
        reward_func: Optional[Callable[..., List[float]]] = None,
        optimizer_dict: Optional[dict] = None,
        callbacks: Optional[List[Any]] = None,
        reward_funcs: Optional[List[Callable[..., List[float]]]] = None,
        ref_model: Optional[Any] = None,
        weight_sender_factory: Optional[Callable[[Any, Any], Any]] = None,
    ) -> None:
        """
        Args:
            transformer_config: Model config; ``model_type`` selects the model
                family.
            device_config: Device mesh config the trainer opens.
            model_source: HuggingFace model ID or local checkpoint directory
                the trainer loads the model from, and whose HF config is saved
                with checkpoints.
            dataset_func: Zero-argument callable that returns the training
                dataset. The trainer calls it once, in the constructor.
            config: The run's :class:`GRPOConfig`. Its ``precision`` block is
                applied once, right after the model is built and before its
                weights or a trainer checkpoint load.

        The trainer opens the device and builds the policy model and tokenizer
        (``self.model`` / ``self.tokenizer``) with
        :func:`~ttml.trainers.grpo_trainer.grpo_ttml_model.setup_ttml_model`.
        It also builds the optimizer, LR scheduler and the
        :class:`RolloutBatchSource` over the tokenized prompts
        (``self.rollout_batch_source``), so ``train()`` only runs the loop. With
        ``rollout_backend="ttml_in_process_sync"`` the source generates with ``self.rollout_sampler``,
        built from ``config.rollout_backend`` with the trainer's model and
        tokenizer. The trainer runs its own forward pass with gradients on the
        model and never changes its run mode.

        With ``rollout_backend="ttt_remote_sync"`` the same script runs on both tt-run ranks. Rank
        1 only opens the rollout mesh and builds its :class:`RolloutSampler`
        and RPC server; it never calls ``dataset_func``, and ``train()``
        serves rollouts there. In ``ttt_remote_async`` mode rank 1 also calls
        ``dataset_func`` and generates and scores its batches in a loop.
        """
        if optimizer_dict is None:
            raise ValueError("GRPOTrainer: 'optimizer_dict' is required.")
        if not isinstance(optimizer_dict, dict) or "type" not in optimizer_dict:
            raise ValueError(
                "GRPOTrainer: 'optimizer_dict' must be the optimizer's own dict, with a 'type' key. A whole config "
                "would apply its training_config.precision a second time, after the weights load; that block belongs "
                "in GRPOConfig.precision."
            )
        if not callable(dataset_func):
            raise TypeError("GRPOTrainer: 'dataset_func' must be a zero-argument callable returning the dataset.")
        _validate_remote_inputs(config, transformer_config, device_config, model_source)

        self._init_rewards(reward_func, reward_funcs)

        # Constructor inputs (immutable during ``train``).
        self.config = config
        self.optimizer_dict = optimizer_dict
        self.callbacks: List[Any] = list(callbacks or [])
        self.model_source = model_source
        self._weight_sender_factory = weight_sender_factory

        self.model: Any = None
        self._ref_model: Any = ref_model
        self.tokenizer: Any = None
        self.rollout_sampler: Optional[RolloutSampler] = None

        # Per-step accumulator, reset at the start of each rollout and of each
        # later mini-epoch. Callbacks can inject additional keys here
        # (e.g. an eval callback writing ``trainer.metrics["eval_similarity"]``)
        # and later callbacks (notably ``GRPOMonitor``) read the merged view.
        self.metrics: dict = {}
        self.global_step: int = 0

        # Transient timing state used to bracket ``step_time_s`` — written by
        # ``train()``, read by ``_publish_step_metrics``.
        self._step_start_time: float = 0.0
        self._weight_sync_time_s: float = 0.0

        # Resolved-at-setup state. Pre-declared with ``None`` sentinels so the
        # full trainer lifecycle is visible in one place; populated by
        # ``_setup()`` at the end of the constructor.
        self._train_called: bool = False
        self._pad_token: int = 0
        self._optimizer: Any = None
        self._lr_scheduler: Any = None
        self._monitor_cb: Optional[GRPOMonitor] = None
        self._batch_layout: Optional[BatchLayout] = None
        self._completions_per_microbatch: int = 0
        self._num_generation_batches: int = 0
        self.rollout_batch_source: Optional[RolloutBatchSource] = None
        self._rollout_client: Any = None
        self._rollout_mesh: Any = None
        self._rollout_server: Any = None

        init_distributed_training(config, device_config)
        if is_rollout_rank(config):
            # Rank 0 is blocked waiting for the handshake, terminating processes on a failure before handshake.
            with exit_on_error():
                self._init_remote_rollout(device_config, dataset_func)
        else:
            self._build_policy(transformer_config, device_config, dataset_func)

    def _build_policy(self, transformer_config: Any, device_config: Any, dataset_func: Callable[[], Any]) -> None:
        cfg = self.config

        # Auto-append the framework's default GRPOMonitor unless the config
        # opts out. Placed last so any user-supplied callbacks (e.g. eval)
        # get a chance to populate ``self.metrics`` before the monitor writes
        # a row.
        if not cfg.disable_default_monitor:
            # Detect the framework GRPOMonitor (or a subclass) by isinstance, and
            # a legacy local class also named ``GRPOMonitor`` by class name — pre-
            # refactor forks used to define their own monitor with that name.
            # Either way we skip auto-appending to avoid duplicate CSV writes.
            if not any(isinstance(cb, GRPOMonitor) or type(cb).__name__ == "GRPOMonitor" for cb in self.callbacks):
                self.callbacks.append(GRPOMonitor(cfg))

        if cfg.backend.in_process:
            self.model, self.tokenizer = setup_ttml_model(
                transformer_config,
                device_config,
                self.model_source,
                precision=self.config.precision,
                peft_config=self.config.peft_config,
            )
            self._batch_layout = resolve_batch_layout()
            self.rollout_sampler = build_rollout_sampler(
                cfg.backend.sampler,
                model=self.model,
                tokenizer=self.tokenizer,
                batch_layout=self._batch_layout,
                max_completion_length=cfg.max_completion_length,
                temperature=cfg.temperature,
                completions_per_prompt=cfg.num_generations,
            )
            self._setup(dataset_func())
        else:
            use_mpi = cfg.backend.transport == "mpi"
            ctx_mgr = exit_on_error() if use_mpi else contextlib.nullcontext()
            with ctx_mgr:
                autograd_ctx = ttml.autograd.AutoContext.get_instance()
                if use_mpi:
                    autograd_ctx.initialize_distributed_context(*sys.argv)
                self.model, self.tokenizer = setup_ttml_model(
                    transformer_config,
                    device_config,
                    self.model_source,
                    cfg.backend.num_command_queues,
                    precision=self.config.precision,
                    peft_config=self.config.peft_config,
                )
                self._batch_layout = resolve_batch_layout()
                self._rollout_client = self._build_rollout_client(autograd_ctx.get_device())
            try:
                self._setup(dataset_func())
            except BaseException:
                self._rollout_client.shutdown()
                raise

    def _build_rollout_client(self, mesh_device: Any) -> Any:
        cfg = self.config
        match cfg.rollout_backend:
            case "ttt_remote_sync":
                from .remote_rollout.mpi_rollout import MPIRolloutClient
                from .remote_rollout.weight_bridge import TTT_RANK, HostWeightBridge

                bridge = HostWeightBridge.init_sender(mesh=mesh_device, peer_rank=TTT_RANK)
                return MPIRolloutClient(peer_rank=TTT_RANK, bridge=bridge)
            case "ttt_remote_async":
                from .remote_rollout.async_rollout import AsyncRolloutClient
                from .remote_rollout.rollout_queue import RolloutQueue
                from .remote_rollout.threaded_weight_bridge import ThreadedWeightBridge
                from .remote_rollout.weight_bridge import TTT_RANK

                return AsyncRolloutClient(
                    bridge=ThreadedWeightBridge.sender(peer_rank=TTT_RANK, mesh_device=mesh_device),
                    queue=RolloutQueue.consumer(
                        peer_rank=TTT_RANK,
                        capacity=cfg.rollout_queue_capacity,
                        num_generations=cfg.num_generations,
                    ),
                )
            case "http_remote_sync" | "http_remote_async":
                from .grpo_ttml_model import weights_ref_hf_dict
                from .remote_rollout.disaggregated_weight_bridge import DisaggregatedWeightSender
                from .remote_rollout.http_rollout_client import HttpRolloutClient, wait_for_worker_ready

                hc = cfg.http_rollout
                sender_factory = getattr(self, "_weight_sender_factory", None)
                if sender_factory is not None:
                    sender = sender_factory(self.model, mesh_device)
                else:
                    os.makedirs(os.path.dirname(os.path.abspath(hc.weight_table_path)), exist_ok=True)
                    template_weights = weights_ref_hf_dict(self.model)
                    try:
                        sender = DisaggregatedWeightSender(
                            mesh_device=mesh_device,
                            template_weights=template_weights,
                            transfer_url=hc.weight_transfer_url,
                            host_name=hc.sender_id,
                            receiver_id=hc.receiver_id,
                            mesh_id_override=hc.mesh_id,
                            max_chunk_bytes=hc.max_chunk_bytes,
                            pb_path=hc.weight_table_path,
                        )
                    finally:
                        del template_weights
                        gc.collect()

                try:
                    if hc.manifest_path and getattr(sender, "manifest", None):
                        manifest_dir = os.path.dirname(os.path.abspath(hc.manifest_path))
                        os.makedirs(manifest_dir, exist_ok=True)
                        tmp_fd, tmp_path = tempfile.mkstemp(dir=manifest_dir, prefix=".manifest_", suffix=".tmp")
                        try:
                            with os.fdopen(tmp_fd, "w", encoding="utf-8") as mf:
                                json.dump(sender.manifest, mf)
                            os.replace(tmp_path, hc.manifest_path)
                        except BaseException:
                            if os.path.exists(tmp_path):
                                os.unlink(tmp_path)
                            raise
                    sender.wait_ready(timeout_s=hc.ready_timeout_s)
                    wait_for_worker_ready(hc.worker_url, timeout_s=hc.ready_timeout_s)
                    if hc.control_url and hc.control_url.rstrip("/") != hc.worker_url.rstrip("/"):
                        wait_for_worker_ready(hc.control_url, timeout_s=hc.ready_timeout_s)
                    if hc.agent_orchestrator_url:
                        wait_for_worker_ready(hc.agent_orchestrator_url, timeout_s=hc.ready_timeout_s)
                    _validate_http_worker_info(
                        hc.control_url or hc.worker_url,
                        sender=sender,
                        model_source=self.model_source,
                        timeout_s=hc.ready_timeout_s,
                        max_completion_length=cfg.max_completion_length,
                    )
                    return HttpRolloutClient(
                        worker_url=hc.worker_url,
                        control_url=hc.control_url,
                        weight_sender=sender,
                        num_generations=cfg.num_generations,
                        max_completion_length=cfg.max_completion_length,
                        temperature=cfg.temperature,
                        top_k=cfg.top_k if cfg.top_k is not None else _DEFAULT_REMOTE_TOP_K,
                        top_p=cfg.top_p if cfg.top_p is not None else _DEFAULT_REMOTE_TOP_P,
                        protocol=hc.protocol,
                        model_name=hc.model_name,
                        agent_orchestrator_url=hc.agent_orchestrator_url,
                        env_id=hc.env_id,
                        max_turns=hc.max_turns,
                    )
                except BaseException:
                    sender.close()
                    raise
        raise ValueError(f"unsupported rollout_backend {cfg.rollout_backend!r}")

    def _init_remote_rollout(self, device_config: Any, dataset_func: Callable[[], Any]) -> None:
        cfg = self.config
        rr = cfg.remote_rollout
        self._rollout_mesh = ttnn.open_mesh_device(
            mesh_shape=ttnn.MeshShape(*rr.mesh_shape),
            offset=ttnn.MeshCoordinate(0, 0),
            num_command_queues=cfg.backend.num_command_queues,
        )
        self.rollout_sampler = build_rollout_sampler(
            cfg.backend.sampler,
            model_source=self.model_source,
            mesh_device=self._rollout_mesh,
            remote_rollout=rr,
            max_completion_length=cfg.max_completion_length,
            temperature=cfg.temperature,
            completions_per_prompt=cfg.num_generations,
            top_k=cfg.top_k,
            top_p=cfg.top_p,
        )
        self._rollout_server = self._build_rollout_server(device_config, dataset_func)

    def _build_rollout_server(self, device_config: Any, dataset_func: Callable[[], Any]) -> Any:
        from transformers import AutoTokenizer

        from .remote_rollout.async_rollout import AsyncRolloutServer
        from .remote_rollout.mpi_rollout import MPIRolloutServer
        from .remote_rollout.rollout_queue import RolloutQueue
        from .remote_rollout.threaded_weight_bridge import ThreadedWeightBridge
        from .remote_rollout.weight_bridge import TTML_RANK, HostWeightBridge
        from .rollout_batch_source import InProcessRolloutBatchSource

        cfg = self.config
        match cfg.rollout_backend:
            case "ttt_remote_sync":
                bridge = HostWeightBridge.init_receiver(
                    mesh=self._rollout_mesh, peer_rank=TTML_RANK, submeshes=self.rollout_sampler.submeshes
                )
                return MPIRolloutServer(peer_rank=TTML_RANK, bridge=bridge, sampler=self.rollout_sampler)
            case "ttt_remote_async":
                dataset = dataset_func()
                if len(dataset) == 0:
                    raise ValueError(f"GRPOTrainer: rollout_backend={cfg.rollout_backend!r} needs a non-empty dataset.")
                ttml.autograd.AutoContext.get_instance().initialize_distributed_context(*sys.argv)
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_source, trust_remote_code=True)
                num_devices = device_config.total_devices() if device_config.enable_ddp else 1
                prompts, extra_columns, batch_prompts = self._prompt_batches(dataset, self.tokenizer, num_devices)
                return AsyncRolloutServer(
                    bridge=ThreadedWeightBridge.receiver(peer_rank=TTML_RANK, submeshes=self.rollout_sampler.submeshes),
                    queue=RolloutQueue.producer(
                        peer_rank=TTML_RANK,
                        capacity=cfg.rollout_queue_capacity,
                        num_generations=cfg.num_generations,
                    ),
                    rollout_batch_source=InProcessRolloutBatchSource(
                        sampler=self.rollout_sampler,
                        prompts=prompts,
                        extra_columns=extra_columns,
                        batch_prompts=batch_prompts,
                        tokenizer=self.tokenizer,
                        reward_funcs=self.reward_funcs,
                        num_generations=cfg.num_generations,
                        max_completion_length=cfg.max_completion_length,
                    ),
                )
        raise ValueError(f"unsupported rollout_backend {cfg.rollout_backend!r}")

    def _init_rewards(
        self,
        reward_func: Optional[Callable[..., List[float]]],
        reward_funcs: Optional[List[Callable[..., List[float]]]],
    ) -> None:
        """Validate reward inputs (exactly one of ``reward_func`` /
        ``reward_funcs`` must be provided) and normalize onto a list.

        When ``reward_funcs`` is given, per-completion rewards from each
        function are summed element-wise at train time; per-component means
        are logged separately under ``{fn.__name__}_mean`` keys.
        """
        if (reward_func is None) == (reward_funcs is None):
            raise ValueError(
                "GRPOTrainer: pass exactly one of 'reward_func' (single callable) "
                "or 'reward_funcs' (non-empty list of callables)."
            )
        if reward_funcs is not None and not reward_funcs:
            raise ValueError("GRPOTrainer: 'reward_funcs' must be a non-empty list.")

        self.reward_funcs = list(reward_funcs) if reward_funcs is not None else [reward_func]
        self.reward_func = reward_func
        self._reward_func_names = _derive_reward_names(self.reward_funcs)

    def _time_callback(self, cb: Any, method_name: str, *args: Any, **kwargs: Any) -> None:
        """Fire ``cb.<method_name>(*args, **kwargs)`` and accumulate its wall-clock
        time into ``self.metrics[<ClassName>_time_s]`` for the current step.

        ``GRPOMonitor`` is intentionally excluded from the accumulator: it runs
        last, after ``step_time_s`` has been sealed, and its own cost sits
        outside the step wall time by design.
        """
        cb_t0 = time.perf_counter()
        getattr(cb, method_name)(*args, **kwargs)
        if not isinstance(cb, GRPOMonitor):
            key = f"{type(cb).__name__}_time_s"
            self.metrics[key] = self.metrics.get(key, 0.0) + (time.perf_counter() - cb_t0)

    def _compute_grpo_loss(
        self,
        nlog_probs_old: ttml.autograd.Tensor,
        nlog_probs_new: ttml.autograd.Tensor,
        mask: ttml.autograd.Tensor,
        adv_ttml: ttml.autograd.Tensor,
        completions_batch_len: int,
        eps: float,
        ddp_world_size: int = 1,
        *,
        eps_high: Optional[float] = None,
        loss_type: str = "per_completion",
        step_total_tokens: Optional[float] = None,
        nlog_probs_ref: Optional[ttml.autograd.Tensor] = None,
        kl_coef: float = 0.0,
        ratio_mask_min: Optional[float] = None,
        ratio_mask_max: Optional[float] = None,
    ) -> ttml.autograd.Tensor:
        """Compute the configurable clipped GRPO loss.

        Supports:
          * Asymmetric ratio clipping via ``eps_high`` (defaults to ``eps``):
            ``clip(ratio, 1 - eps, 1 + eps_high)``.
          * ``loss_type="per_completion"`` (each completion's token-mean averaged
            over ``completions_batch_len``) or ``loss_type="token_mean"`` (mean
            over all ``step_total_tokens`` unmasked tokens across the whole
            optimizer step).
          * Schulman k3 KL penalty ``kl_coef * (exp(d) - d - 1)`` where
            ``d = nlog_probs_new - nlog_probs_ref = log(pi_ref / pi_new)``.
          * Probability-ratio masking: tokens with ``ratio`` outside
            ``[ratio_mask_min, ratio_mask_max]`` receive zero weight and thus
            identically zero gradient.

        Under DDP, ``ttml.core.distributed.synchronize_gradients`` *averages*
        (not sums) the per-device gradients, so normalising by the *per-device*
        denominator (``global_denom / ddp_world_size``) keeps gradients invariant
        to device count.
        """
        B_local, Tp = nlog_probs_old.shape()
        hi = float(eps if eps_high is None else eps_high)
        ratio = ttml.ops.unary.exp(nlog_probs_old - nlog_probs_new)
        clipped_ratio = ttml.ops.unary.clip(ratio, 1.0 - eps, 1.0 + hi)

        surr1 = ratio * adv_ttml
        surr2 = clipped_ratio * adv_ttml
        surr = ttml.ops.binary.min(surr1, surr2)

        per_token_obj = surr
        if kl_coef > 0.0 and nlog_probs_ref is not None:
            log_ref_over_new = ttml.ops.unary.clip(nlog_probs_new - nlog_probs_ref, -20.0, 20.0)
            ones = ttml.autograd.create_tensor(ttml.core.ones_like(log_ref_over_new.get_value()), requires_grad=False)
            kl = ttml.ops.unary.exp(log_ref_over_new) - log_ref_over_new - ones
            per_token_obj = surr - (kl * float(kl_coef))

        mask_val = mask.get_value()
        effective_mask_val = mask_val
        if ratio_mask_min is not None or ratio_mask_max is not None:
            ratio_val = ratio.get_value()
            in_bounds = None
            if ratio_mask_min is not None:
                in_bounds = ttnn.ge(ratio_val, float(ratio_mask_min))
            if ratio_mask_max is not None:
                le_max = ttnn.le(ratio_val, float(ratio_mask_max))
                in_bounds = le_max if in_bounds is None else ttnn.multiply(in_bounds, le_max)
            if in_bounds.layout != mask_val.layout:
                in_bounds = ttnn.to_layout(in_bounds, mask_val.layout)
            if in_bounds.dtype != mask_val.dtype:
                in_bounds = ttnn.typecast(in_bounds, mask_val.dtype)
            effective_mask_val = ttnn.multiply(mask_val, in_bounds)

        if loss_type == "token_mean":
            global_denom = max(float(step_total_tokens if step_total_tokens is not None else 1.0), 1.0)
            weight_tt = ttml.autograd.create_tensor(effective_mask_val, requires_grad=False)
        else:
            # Per-completion normalised weight: w[i,t] = eff_mask[i,t] / max(sum_t(mask[i,t]), 1)
            tokens_per_completion = ttnn.maximum(ttnn.sum(mask_val, dim=1, keepdim=True), 1.0)
            weight_tt = ttml.autograd.create_tensor(
                ttnn.div(effective_mask_val, tokens_per_completion), requires_grad=False
            )
            global_denom = float(completions_batch_len)

        weighted_obj = per_token_obj * weight_tt
        weighted_obj_4d = ttml.ops.reshape.reshape(weighted_obj, [1, 1, B_local, Tp])
        per_device_denom = global_denom / ddp_world_size
        return ttml.ops.unary.mean(weighted_obj_4d) * (-float(B_local) * float(Tp) / per_device_denom)

    def _setup(self, dataset: Any) -> None:
        """One-shot training setup: validate config, build optimizer, resolve
        the device-parallelism topology, and tokenize ``dataset``.

        Populates the ``self._foo`` attributes pre-declared in ``__init__`` (all
        the parallelism-topology and batching state that every phase helper
        below reads).
        """
        grpo_cfg = self.config
        tt_model = self.model
        tokenizer = self.tokenizer
        pad_token = resolve_pad_token_id(tokenizer)

        trainable_view = _TrainableModelView(tt_model) if isinstance(tt_model, LoraModel) else tt_model
        optimizer = create_optimizer(trainable_view, self.optimizer_dict)
        if grpo_cfg.kl_coef > 0.0 and self._ref_model is None and not hasattr(tt_model, "disable_adapters"):
            raise ValueError(
                "GRPOTrainer: kl_coef > 0 requires either a LoRA model with disable_adapters() "
                "or an explicit ref_model."
            )

        num_devices = self._batch_layout.num_shards
        prompts, extra_columns, generation_batch_prompts = self._prompt_batches(dataset, tokenizer, num_devices)
        completions_per_microbatch = grpo_cfg.per_device_train_batch_size * num_devices
        total_prompts = len(prompts)
        from .rollout_batch_source import build_rollout_batch_source

        # Publish outputs onto self for the per-batch helpers.
        self._pad_token = int(pad_token)
        self._optimizer = optimizer
        self._completions_per_microbatch = completions_per_microbatch
        self._num_generation_batches = total_prompts // generation_batch_prompts
        self._monitor_cb = next((cb for cb in self.callbacks if isinstance(cb, GRPOMonitor)), None)
        self.rollout_batch_source = build_rollout_batch_source(
            grpo_cfg,
            sampler=self.rollout_sampler,
            client=self._rollout_client,
            prompts=prompts,
            extra_columns=extra_columns,
            batch_prompts=generation_batch_prompts,
            tokenizer=tokenizer,
            reward_funcs=self.reward_funcs,
        )
        total_optimizer_steps = self._num_generation_batches * grpo_cfg.num_iterations
        self._lr_scheduler = _build_lr_scheduler(optimizer, grpo_cfg, total_optimizer_steps)
        self._maybe_resume_from_checkpoint()

    def _maybe_resume_from_checkpoint(self) -> None:
        """Restore full training state (model, optimizer, LR scheduler, prompt cursor, RNGs) when configured."""
        resume_spec = self.config.resume_from_checkpoint
        if not resume_spec:
            return
        if resume_spec == "latest":
            ckpt_path = find_latest_grpo_checkpoint(self.config.output_dir)
            if ckpt_path is None:
                logging.info(
                    "GRPOTrainer: resume_from_checkpoint='latest' found no complete checkpoint under %s; starting fresh.",
                    os.path.join(self.config.output_dir, "checkpoints"),
                )
                return
        else:
            ckpt_path = resume_spec
            if not os.path.isdir(ckpt_path):
                raise FileNotFoundError(f"GRPOTrainer: resume_from_checkpoint path does not exist: {ckpt_path!r}")

        header = load_dcp_checkpoint(
            ckpt_path,
            model=self.model,
            optimizer=self._optimizer,
            lr_scheduler=self._lr_scheduler,
            rollout_batch_source=self.rollout_batch_source,
            grpo_config=self.config,
        )
        restored_step = int(header.get("global_step", 0))
        self.global_step = restored_step
        if self.rollout_sampler is not None and restored_step > self.rollout_sampler.weight_version:
            self.rollout_sampler.update_weights(None, restored_step)
        logging.info("GRPOTrainer: resumed from %s at global_step=%d.", ckpt_path, self.global_step)

    def _prompt_batches(
        self, dataset: Any, tokenizer: Any, num_devices: int
    ) -> Tuple[List[List[int]], Dict[str, list], int]:
        """Check the batch sizes and tokenize the prompts; returns (prompts, extra_columns, generation_batch_prompts)."""
        from .rollout_batch_source import tokenize_prompts

        grpo_cfg = self.config
        # Derive the across-mesh micro-batch size (in completions), the per
        # micro-batch prompt count, and the generation (effective) batch size up
        # front, and validate the divisibility relationships so misconfigurations
        # fail with a clear message instead of a cryptic shard assert when the
        # :func:`layout_microbatch` tensors are uploaded for the trainer's
        # policy forward (or a silently ragged final micro-batch).
        #
        # ``per_device_train_batch_size`` is the number of completions resident
        # on a single device within one micro-batch, so the whole mesh handles
        # ``completions_per_microbatch = per_device_train_batch_size *
        # num_devices`` completions per micro-batch. The per micro-batch prompt
        # count is ``completions_per_microbatch // num_generations``. By
        # construction ``completions_per_microbatch`` is divisible by
        # ``num_devices``, so each micro-batch always shards evenly along axis 0.
        #
        # The generation (effective) batch spans ``gradient_accumulation_steps``
        # micro-batches: each batch generates ``grad_accum`` times the per
        # micro-batch prompt count, then the trainer runs one forward/backward
        # pass per micro-batch accumulating gradients before a single optimizer
        # step. Increasing ``gradient_accumulation_steps`` therefore generates
        # proportionally more completions per batch and trains over that many
        # micro-batches between optimizer steps.
        if grpo_cfg.per_device_train_batch_size <= 0:
            raise ValueError(
                f"per_device_train_batch_size must be positive, got {grpo_cfg.per_device_train_batch_size}"
            )
        grad_accum = grpo_cfg.gradient_accumulation_steps
        if grad_accum <= 0:
            raise ValueError(f"gradient_accumulation_steps must be positive, got {grad_accum}")
        if grpo_cfg.num_generations <= 0:
            raise ValueError(f"num_generations must be positive, got {grpo_cfg.num_generations}")
        completions_per_microbatch = grpo_cfg.per_device_train_batch_size * num_devices
        if completions_per_microbatch % grpo_cfg.num_generations != 0:
            raise ValueError(
                f"per_device_train_batch_size * num_devices ({grpo_cfg.per_device_train_batch_size} * "
                f"{num_devices} = {completions_per_microbatch}) must be divisible by "
                f"num_generations ({grpo_cfg.num_generations}) so the per micro-batch prompt count is an integer"
            )
        prompts_per_microbatch = completions_per_microbatch // grpo_cfg.num_generations
        generation_batch_prompts = prompts_per_microbatch * grad_accum

        total_prompts = min(int(grpo_cfg.prompts_to_train), len(dataset))
        if total_prompts % generation_batch_prompts != 0:
            raise ValueError(
                f"prompts_to_train ({total_prompts}) must be divisible by the generation batch size "
                f"(prompts_per_microbatch * gradient_accumulation_steps = {prompts_per_microbatch} * "
                f"{grad_accum} = {generation_batch_prompts}) to avoid a ragged final batch that can break "
                "micro-batch sharding"
            )
        prompts, extra_columns = tokenize_prompts(dataset, tokenizer, total_prompts)
        return prompts, extra_columns, generation_batch_prompts

    # -- phase helpers -------------------------------------------------------
    #
    # Each helper maps to one phase of GRPO training. They take a few raw args,
    # return one primitive or nothing, and write any metrics they produce
    # directly into ``self.metrics``. ``train()`` composes them.

    def _iter_scored_batches(self) -> Iterator[ScoredRolloutBatch]:
        """Yield the rollout batch source's batches, starting a fresh
        ``self.metrics`` (and the ``step_time_s`` timer) for each one and
        recording its metrics. ``self.metrics`` is not reset once the source is
        exhausted, so ``on_train_end`` sees the final step's metrics.
        """
        batches = iter(self.rollout_batch_source)
        while True:
            start = time.perf_counter()
            scored = next(batches, None)
            if scored is None:
                return
            self.metrics = {"weight_sync_time_s": self._weight_sync_time_s}
            self._step_start_time = start - self._weight_sync_time_s
            self._weight_sync_time_s = 0.0
            self._record_batch_metrics(scored, wait_s=time.perf_counter() - start)
            yield scored

    def _record_batch_metrics(self, scored: ScoredRolloutBatch, wait_s: float) -> None:
        rollout, rewards = scored.rollout, scored.rewards
        self.metrics["generation_time_s"] = scored.generation_time_s
        self.metrics["reward_time_s"] = scored.reward_time_s
        self.metrics["rollout_wait_s"] = wait_s
        if len(self.reward_funcs) > 1:
            for name, arr in scored.reward_components.items():
                self.metrics[f"{name}_mean"] = float(arr.mean()) if arr.size else 0.0

        self.metrics["reward_mean"] = float(rewards.mean())
        self.metrics["reward_std"] = float(rewards.std())

        lens = [len(c) for c in rollout.completions]
        self.metrics["mean_completion_len"] = (sum(lens) / len(lens)) if lens else 0.0
        self.metrics["min_completion_len"] = min(lens) if lens else 0
        self.metrics["max_completion_len"] = max(lens) if lens else 0
        self.metrics["rollout_weight_version"] = rollout.weight_version
        self.metrics["rollouts_dropped"] = scored.rollouts_dropped

        cfg = self.config
        if cfg.log_completions and cfg.num_completions_to_print > 0:
            k = cfg.num_completions_to_print
            self.metrics["prompts"] = [self.tokenizer.decode(p) for p in rollout.prompts[:k]]
            self.metrics["completions"] = [
                self.tokenizer.decode(c, skip_special_tokens=True) for c in rollout.completions[:k]
            ]
            self.metrics["rewards"] = rewards[:k].tolist()

    def _record_clipping_stats(
        self,
        micro_batch_logprobs: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        micro_batch_ref_logprobs: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    ) -> None:
        """Write ``logprob_mismatch_{mean,max}``, ``clip_frac``, ``ratio_masked_frac``, and ``kl_mean``.

        Each entry of ``micro_batch_logprobs`` is one micro-batch's
        ``(old_np, new_np, mask_np, adv_np)``, as :func:`clipping_stats` takes them.
        """
        cfg = self.config
        stats = [clipping_stats(*mb, cfg.epsilon, eps_high=cfg.epsilon_high) for mb in micro_batch_logprobs]
        mismatch = np.concatenate([m for m, _ in stats])
        clipped = np.concatenate([c for _, c in stats])
        self.metrics["logprob_mismatch_mean"] = float(mismatch.mean()) if mismatch.size else 0.0
        self.metrics["logprob_mismatch_max"] = float(mismatch.max()) if mismatch.size else 0.0
        self.metrics["clip_frac"] = float(clipped.mean()) if clipped.size else 0.0

        masked_list = [
            ratio_mask_stats(
                old_np,
                new_np,
                mask_np,
                ratio_mask_min=cfg.ratio_mask_min,
                ratio_mask_max=cfg.ratio_mask_max,
            )
            for old_np, new_np, mask_np, _ in micro_batch_logprobs
        ]
        masked = np.concatenate(masked_list) if masked_list else np.array([], dtype=bool)
        self.metrics["ratio_masked_frac"] = float(masked.mean()) if masked.size else 0.0

        if micro_batch_ref_logprobs:
            kl_list = [kl_stats(new_np, ref_np, mask_np) for new_np, ref_np, mask_np in micro_batch_ref_logprobs]
            kl_all = np.concatenate(kl_list) if kl_list else np.array([], dtype=np.float32)
            self.metrics["kl_mean"] = float(kl_all.mean()) if kl_all.size else 0.0
        else:
            self.metrics["kl_mean"] = 0.0

    def _compute_advantages(self, rewards_np: np.ndarray) -> np.ndarray:
        """Group-relative advantages on host (per-prompt mean subtracted)."""
        return compute_advantages_host(rewards_np, self.config.num_generations)

    def _optimize(self, batch: RolloutBatch, advantages_np: np.ndarray) -> None:
        """Per-micro-batch forward-with-grad + GRPO loss + backward.

        ``pi_old`` comes from ``batch.logprobs`` (the sampler's per-token
        ``log pi_old``) and stays on the host until its micro-batch runs, so it
        is fixed across ``num_iterations`` passes. Accumulates gradients across
        the whole generation batch; does NOT call ``optimizer.step()`` — that is
        ``_apply_gradients``.
        """
        assert (
            self.model.get_run_mode() == RunMode.TRAIN
        ), "GRPOTrainer: model left in eval mode (a sampler or callback didn't restore it)"
        self._optimizer.zero_grad()
        cfg = self.config
        mb = self._completions_per_microbatch
        global_len = len(batch.completions)
        step_total_tokens = _count_batch_unmasked_tokens(batch) if cfg.loss_type == "token_mean" else None
        micro_batch_logprobs = []
        micro_batch_ref_logprobs = []
        for i, (p, c) in enumerate(iter_micro_batch(batch.prompts, batch.completions, mb)):
            rows = slice(i * mb, i * mb + len(c))
            loss_mask_rows = batch.loss_mask[rows] if batch.loss_mask is not None else None
            inputs, targets, mask_np, Tp = layout_microbatch(p, c, self._pad_token, loss_mask_rows=loss_mask_rows)
            old_np = place_old_nlog_probs(p, c, batch.logprobs[rows], Tp)
            if cfg.loss_chunk_size is not None:
                ref_np = None
                if cfg.kl_coef > 0.0:
                    ref_source = self._ref_model if self._ref_model is not None else self.model
                    ref_np = chunked_ref_nlog_probs(
                        ref_source,
                        inputs,
                        targets,
                        chunk_size=cfg.loss_chunk_size,
                        mapper=self._batch_layout.mapper,
                        composer=self._batch_layout.composer,
                        temperature=cfg.temperature,
                        use_disable_adapters=(self._ref_model is None),
                    )
                new_np = chunked_grpo_loss_and_backward(
                    self,
                    inputs,
                    targets,
                    mask_np,
                    old_np,
                    advantages_np[rows],
                    global_len,
                    chunk_size=cfg.loss_chunk_size,
                    ref_np=ref_np,
                    step_total_tokens=step_total_tokens,
                )
                if ref_np is not None:
                    micro_batch_ref_logprobs.append((new_np, ref_np, mask_np))
                micro_batch_logprobs.append((old_np, new_np, mask_np, advantages_np[rows]))
                continue
            nlog_ref = self._compute_ref_nlog_probs(inputs, targets) if cfg.kl_coef > 0.0 else None
            nlog_new = self._compute_policy_nlog_probs(inputs, targets)
            loss_kwargs: dict[str, Any] = {}
            if nlog_ref is not None:
                loss_kwargs["nlog_ref"] = nlog_ref
            if step_total_tokens is not None:
                loss_kwargs["step_total_tokens"] = step_total_tokens
            self._compute_loss_and_backward(nlog_new, mask_np, old_np, advantages_np[rows], global_len, **loss_kwargs)
            new_np = nlog_new.to_numpy(ttnn.DataType.FLOAT32, composer=self._batch_layout.composer)
            if nlog_ref is not None:
                ref_np = nlog_ref.to_numpy(ttnn.DataType.FLOAT32, composer=self._batch_layout.composer)
                micro_batch_ref_logprobs.append((new_np, ref_np, mask_np))
                deallocate_tensors([nlog_new, nlog_ref])
            else:
                deallocate_tensors([nlog_new])
            micro_batch_logprobs.append((old_np, new_np, mask_np, advantages_np[rows]))
        self._record_clipping_stats(micro_batch_logprobs, micro_batch_ref_logprobs or None)

    def _compute_ref_nlog_probs(self, inputs: np.ndarray, targets: np.ndarray) -> ttml.autograd.Tensor:
        """Teacher-forced ``no_grad`` forward for the base/reference policy.

        Uses ``self._ref_model`` when explicitly provided; otherwise disables
        LoRA adapters on ``self.model`` for zero-extra-VRAM KL-to-base.
        """
        if self._ref_model is not None:
            ctx = run_mode(self._ref_model, RunMode.EVAL) if hasattr(self._ref_model, "get_run_mode") else None
            with no_grad():
                if ctx is not None:
                    with ctx:
                        nlog_ref = policy_nlog_probs(
                            self._ref_model,
                            inputs,
                            targets,
                            mapper=self._batch_layout.mapper,
                            temperature=self.config.temperature,
                        )
                else:
                    nlog_ref = policy_nlog_probs(
                        self._ref_model,
                        inputs,
                        targets,
                        mapper=self._batch_layout.mapper,
                        temperature=self.config.temperature,
                    )
        elif hasattr(self.model, "disable_adapters"):
            with run_mode(self.model, RunMode.EVAL), no_grad(), self.model.disable_adapters():
                nlog_ref = policy_nlog_probs(
                    self.model,
                    inputs,
                    targets,
                    mapper=self._batch_layout.mapper,
                    temperature=self.config.temperature,
                )
        else:
            raise ValueError(
                "GRPOTrainer: kl_coef > 0 requires either a LoRA model with disable_adapters() "
                "or an explicit ref_model."
            )
        nlog_ref.set_requires_grad(False)
        return nlog_ref

    def _compute_policy_nlog_probs(self, inputs: np.ndarray, targets: np.ndarray) -> ttml.autograd.Tensor:
        """Teacher-forced forward with grad over the :func:`layout_microbatch`
        tensors. Returns ``-log pi(target)`` of shape ``[B_local, Tp]``.
        """
        return policy_nlog_probs(
            self.model, inputs, targets, mapper=self._batch_layout.mapper, temperature=self.config.temperature
        )

    def _compute_loss_and_backward(
        self,
        nlog_new: ttml.autograd.Tensor,
        mask_np: np.ndarray,
        old_np: np.ndarray,
        adv_slice: np.ndarray,
        global_len: int,
        *,
        nlog_ref: Optional[ttml.autograd.Tensor] = None,
        step_total_tokens: Optional[float] = None,
    ) -> None:
        """One autograd transaction: upload advantages, ``pi_old`` and the
        completion mask, build the clipped GRPO surrogate on ``nlog_new``,
        backward, and free the intermediates.

        ``global_len`` is the completion count across the whole generation
        batch (all ``grad_accum`` micro-batches); the loss normalization uses
        it to yield a mean-over-effective-batch gradient after all micro-batch
        contributions accumulate.
        """
        # Advantages, pi_old, the mask and the policy log-probs are all sharded
        # along axis 0 over the identical host-order rows, so device-local row r
        # of every tensor refers to the same completion.
        adv_slice_val = upload_micro_advantages(adv_slice, self._batch_layout.mapper, self._batch_layout.num_shards)
        adv_ttml = ttml.autograd.create_tensor(adv_slice_val, requires_grad=False)
        mask = ttml.autograd.Tensor.from_numpy(
            mask_np, ttnn.Layout.ROW_MAJOR, ttnn.DataType.BFLOAT16, self._batch_layout.mapper
        )
        mask.set_requires_grad(False)

        new_val = nlog_new.get_value()
        nlog_old = ttml.autograd.Tensor.from_numpy(old_np, new_val.layout, new_val.dtype, self._batch_layout.mapper)
        nlog_old.set_requires_grad(False)
        assert list(nlog_old.shape()) == list(
            nlog_new.shape()
        ), f"pi_old shape {nlog_old.shape()} != pi shape {nlog_new.shape()}"

        cfg = self.config
        loss = self._compute_grpo_loss(
            nlog_old,
            nlog_new,
            mask,
            adv_ttml,
            global_len,
            cfg.epsilon,
            ddp_world_size=self._batch_layout.grad_sync_world_size,
            eps_high=cfg.epsilon_high,
            loss_type=cfg.loss_type,
            step_total_tokens=step_total_tokens,
            nlog_probs_ref=nlog_ref,
            kl_coef=cfg.kl_coef,
            ratio_mask_min=cfg.ratio_mask_min,
            ratio_mask_max=cfg.ratio_mask_max,
        )
        loss.backward(retain_graph=False)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        deallocate_tensors([nlog_old, mask, adv_ttml, loss])

    def _apply_gradients(self) -> None:
        """Grad sync + ``on_before_optimizer_step`` + optional grad clip +
        ``optimizer.step()`` + ``zero_grad`` + LR scheduler step.
        Writes ``lr`` and per-callback timings to ``self.metrics``.

        Ordering:
          1. Grad sync (FSDP / parallelism-context DDP / named-mesh DDP).
          2. Callback ``on_before_optimizer_step`` fires (sees unclipped grads).
          3. ``ttml.core.clip_grad_norm`` AFTER grad sync, so replicated grads
             match on every rank and every rank clips by the norm of the whole
             model (FSDP shards included). Guarded by ``config.use_clip_grad_norm``.
          4. ``optimizer.step()`` + ``zero_grad``.
          5. ``self._lr_scheduler.step()`` sets the next step's LR.
        """
        trainable_params = (
            _trainable_parameters(self.model) if isinstance(self.model, LoraModel) else self.model.parameters()
        )
        if self._batch_layout.fsdp_enabled:
            ttml.sync_gradients(trainable_params)
        elif self._batch_layout.ddp_context_enabled:
            # Parallelism-context DDP (Llama): a parallelism context
            # is initialized, so use its gradient sync. ``sync_gradients`` would
            # be a silent no-op here — it reduces over named mesh axes, and this
            # path opens no named mesh (``maybe_mesh()`` is None), so it would
            # leave gradients un-averaged.
            ttml.core.distributed.synchronize_gradients(trainable_params)
        elif self._batch_layout.ddp_enabled:
            # Named-mesh DDP (Qwen3): no parallelism context exists,
            # so all-reduce + average grads over the "dp" mesh axis — the same
            # primitive FSDP uses. The loss normalization divides by
            # ``grad_sync_world_size`` (= the "dp" axis size here), matched to
            # this reduction.
            ttml.sync_gradients(trainable_params)

        for cb in self.callbacks:
            self._time_callback(cb, "on_before_optimizer_step", self)

        if self.config.use_clip_grad_norm:
            ttml.core.clip_grad_norm(
                trainable_params,
                self.config.clip_grad_norm_max_norm,
            )

        self.metrics["lr"] = self._optimizer.get_lr()
        self._optimizer.step()
        self._optimizer.zero_grad()
        if self._lr_scheduler is not None:
            self._lr_scheduler.step()

    def _update_rollout_weights(self) -> None:
        self._weight_sync_time_s = self.rollout_batch_source.update_weights(self.model, self.global_step)

    def _publish_step_metrics(self) -> None:
        """Fire ``on_step_end`` for every non-monitor callback (their timings
        fold into ``self.metrics`` via ``_time_callback``), save a checkpoint
        if due, seal ``step_time_s``, and finally fire the monitor callback's
        ``on_step_end`` OUTSIDE the ``step_time_s`` window.
        """
        step = self.global_step

        for cb in self.callbacks:
            if cb is self._monitor_cb:
                continue
            self._time_callback(cb, "on_step_end", self, step, **self.metrics)

        self._maybe_checkpoint()

        # Seal step_time_s after all non-monitor work is done, so it covers
        # the full per-step wall time (rollout, host post-gen, training loop,
        # non-monitor callbacks, checkpoint). GRPOMonitor's own cost is
        # deliberately outside this window.
        self.metrics["step_time_s"] = time.perf_counter() - self._step_start_time

        if self._monitor_cb is not None:
            self._time_callback(self._monitor_cb, "on_step_end", self, step, **self.metrics)

    def export_peft(self, out_dir: str | os.PathLike, *, dtype: Any = np.float32) -> Path:
        """Export the policy's LoRA adapters in HuggingFace PEFT format (``adapter_config.json`` +
        ``adapter_model.safetensors``). Callable after any optimizer step or from a callback."""
        return export_peft_adapter(
            self.model,
            out_dir,
            base_model_name_or_path=self.model_source,
            lora_config=self.config.peft_config,
            dtype=dtype,
        )

    def _maybe_checkpoint(self) -> None:
        """Save a checkpoint on interval + fire ``on_save`` for non-monitor
        callbacks (their timings fold into ``self.metrics``).
        """
        step = self.global_step
        cfg = self.config
        if not cfg.checkpointing or step % cfg.checkpoint_interval != 0:
            return
        save_checkpoint(
            self.model,
            step,
            cfg.output_dir,
            tokenizer=self.tokenizer,
            grpo_config=cfg,
            optimizer=self._optimizer,
            model_source=self.model_source,
            learning_rate=self.metrics["lr"],
            lr_scheduler=self._lr_scheduler,
            rollout_batch_source=self.rollout_batch_source,
        )
        ckpt_dir = os.path.join(cfg.output_dir, "checkpoints", f"grpo_step_{step}")
        if isinstance(self.model, LoraModel) and cfg.export_peft_on_checkpoint:
            self.export_peft(os.path.join(ckpt_dir, "peft_adapter"))
        for cb in self.callbacks:
            if cb is self._monitor_cb:
                continue
            self._time_callback(cb, "on_save", self, step, ckpt_dir)

    # -- training loop -------------------------------------------------------

    def train(self) -> None:
        if self._train_called:
            raise RuntimeError("GRPOTrainer.train() can only be called once. Build a new GRPOTrainer to train again.")
        self._train_called = True
        if is_rollout_rank(self.config):
            self._serve_rollouts()
        else:
            self._train_policy()

    def _serve_rollouts(self) -> None:
        try:
            self._rollout_server.serve_forever()
        finally:
            self._rollout_server = None
            self.rollout_sampler.close()
            self.rollout_sampler = None
            gc.collect()
            ttnn.close_mesh_device(self._rollout_mesh)
            self._rollout_mesh = None

    def _train_policy(self) -> None:
        try:
            for cb in self.callbacks:
                cb.on_train_begin(self)
            resumed_batch_offset = self.global_step // self.config.num_iterations
            if self.config.backend.weight_push_before_training and resumed_batch_offset < self._num_generation_batches:
                self._update_rollout_weights()
            for batch_idx, scored in enumerate(self._iter_scored_batches()):
                advantages_np = self._compute_advantages(scored.rewards)
                batch_metrics = dict(self.metrics)
                for mini_epoch in range(self.config.num_iterations):
                    if mini_epoch > 0:
                        # Metrics are averaged over steps; later mini-epochs don't generate, so they report 0.
                        self.metrics = {
                            **batch_metrics,
                            "generation_time_s": 0.0,
                            "reward_time_s": 0.0,
                            "rollout_wait_s": 0.0,
                            "weight_sync_time_s": 0.0,
                            "rollouts_dropped": 0,
                        }
                        self._step_start_time = time.perf_counter()
                    staleness = self.global_step - scored.rollout.weight_version
                    self.metrics["rollout_staleness_mean"] = self.metrics["rollout_staleness_max"] = staleness
                    self._optimize(scored.rollout, advantages_np)
                    self._apply_gradients()
                    self.global_step += 1
                    self._publish_step_metrics()
                if resumed_batch_offset + batch_idx < self._num_generation_batches - 1:
                    self._update_rollout_weights()
        finally:
            self.rollout_batch_source.close()
        for cb in self.callbacks:
            cb.on_train_end(self)
