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
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, List, Literal, Optional, Sequence, Tuple

import os
from pathlib import Path
import numpy as np
import torch
import ttml
import ttnn
from ttml.common.config import TrainingConfig
from ttml.common.schedulers import CosineAnnealingScheduler, LambdaScheduler, LinearScheduler, SequentialScheduler
from ttml import checkpointing
from ttml.common.utils import (
    build_causal_mask,
    create_optimizer,
    deallocate_tensors,
    get_tt_metal_runtime_root,
    no_grad,
    resolve_pad_token_id,
    round_up_to_tile,
    run_mode,
    validate_precision,
)
from ttml.modules import RunMode
from ttml.modules.lora import LoraBlocks, LoraConfig, LoraModel

from ..callback import TrainerCallback
from .chunked_loss import chunked_grpo_loss_and_backward, chunked_ref_nlog_probs
from .dcp_io import (
    find_latest_grpo_checkpoint,
    is_dcp_checkpoint_dir,
    load_dcp_checkpoint,
    resolve_state_dir,
    save_dcp_checkpoint,
)
from .distributed import BatchLayout, exit_on_error, init_distributed_training, is_rollout_rank, resolve_batch_layout
from .grpo_ttml_model import CHECKPOINT_FILE, setup_ttml_model
from .peft_export import export_peft_adapter
from .tool_calling import tool_response_texts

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
    def weight_version(self) -> int: ...

    @abstractmethod
    def update_weights(self, weights: Any, version: int) -> None: ...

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
    multi_turn: Optional[MultiTurnConfig] = None,
    tools: Sequence[Callable[..., str]] = (),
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
            seed=remote_rollout.seed,
            dummy_weights=True,
            multi_turn=multi_turn,
            tools=tools,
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
    # Seed of the on-device sampling; get_grpo_config sets training_config.seed when the yaml has no key.
    seed: Optional[int] = None


@dataclass
class MultiTurnConfig:
    """Multi-turn tool-calling rollouts, from the grpo_config.multi_turn yaml section."""

    max_turns: int
    max_tool_response_chars: int = 2048

    def __post_init__(self) -> None:
        if self.max_turns < 1:
            raise ValueError(f"grpo_config.multi_turn: 'max_turns' must be >= 1 (got {self.max_turns}).")
        if self.max_tool_response_chars < 1:
            raise ValueError(
                f"grpo_config.multi_turn: 'max_tool_response_chars' must be >= 1 (got {self.max_tool_response_chars})."
            )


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
    env_id: Optional[str] = None
    max_turns: int = 4

    def __post_init__(self) -> None:
        from .remote_rollout.http_rollout_codec import VALID_PROTOCOLS
        from .remote_rollout.weight_table import BF16_TILE_BYTES

        for field_name in ("worker_url", "weight_transfer_url", "weight_table_path", "sender_id"):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"http_rollout_config: '{field_name}' must be a non-empty string, got {val!r}")
        for opt_field in (
            "control_url",
            "manifest_path",
            "receiver_id",
            "model_name",
            "agent_orchestrator_url",
            "env_id",
        ):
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
    # num_devices. The generation batch must hold whole prompt groups; a group
    # can span micro-batches (see GRPOTrainer._prompt_batches).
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
    # ``max_completion_len``, ``logprob_mismatch_max``, ``rollout_staleness_max`` and ``tis_weight_max``, ``lr`` where
    # minimum, maximum, last value is emitted respectively).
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
    # Token aggregation of the clipped surrogate; values follow TRL's ``loss_type``:
    #   "grpo" / "per_completion" -> divide each completion's token sum by its length, then average over completions.
    #   "dr_grpo"                 -> divide the token sum of all completions by completions * ``max_completion_length``.
    #   "token_mean"              -> mean over all unmasked completion tokens across the entire optimizer step.
    loss_type: str = "grpo"
    # Asymmetric upper clip offset for the PPO/GRPO ratio: clip(ratio, 1 - epsilon, 1 + epsilon_high).
    # None defaults to symmetric clipping (epsilon_high = epsilon). Set e.g. epsilon_high=0.28 for upper clip 1.28.
    epsilon_high: Optional[float] = None
    # Weight on the C^1 tangent-capped Schulman k3 KL penalty to the base/reference policy:
    #   kl(d) = exp(d_c) - d_c - 1 + (d - d_c) * (exp(cap) - 1), d = log pi_ref - log pi_new.
    # 0.0 disables the reference forward pass entirely.
    kl_coef: float = 0.0
    # Upper tangent-continuation cap for k3 KL log-ratio d = log(pi_ref / pi_new) (default 2.0 -> max slope ~6.39).
    kl_log_ratio_cap: float = 2.0
    # Optional probability-ratio bounds [ratio_mask_min, ratio_mask_max] (trainer pi_new / sampler pi_old).
    # Tokens whose ratio falls outside the configured bounds receive zero surrogate gradient (KL stays active).
    ratio_mask_min: Optional[float] = None
    ratio_mask_max: Optional[float] = None
    # How the loss corrects the gap between the rollout log-probs and the trainer's (see GRPO_TRAINER.md):
    #   "ppo-is"        -> the PPO ratio is pi / pi_rollout.
    #   "decoupled-tis" -> the trainer recomputes pi_prox once per generation batch; the PPO ratio is pi / pi_prox,
    #                      and each token's loss is multiplied by min(pi_prox / pi_rollout, tis_cap).
    importance_sampling: str = "ppo-is"
    tis_cap: float = 2.0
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
    rollout_queue_capacity: Optional[int] = None
    # The YAML's training_config.precision block (master_dtype, reduce_dtype) as a dict; get_grpo_config reads it from
    # there. The trainer applies it once, right after the model is built and before its weights or a trainer
    # checkpoint load, so fp32 master weights resume unrounded and the optimizer state follows the stored dtype.
    # None means no block, as in create_optimizer: the parameters keep their dtype and no reduce dtype is stored.
    precision: Optional[dict] = None
    # Multi-turn tool-calling rollouts (ttt_remote_* only), from the grpo_config.multi_turn yaml section.
    multi_turn: Optional[MultiTurnConfig] = None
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
    # Optional token chunk size for flat token-chunked LM-head + GRPO loss. When set (e.g. 1024),
    # avoids materializing the full ``[B, Tp, V]`` logits tensor so long sequences fit in DRAM
    # with O(B_local * loss_chunk_size * V / tp) peak logits memory. Must be a positive multiple of 32.
    loss_chunk_size: Optional[int] = None

    def __post_init__(self) -> None:
        validate_precision(self.precision)  # a typo stops here, before a device opens and a model is built

        if not isinstance(self.export_peft_on_checkpoint, bool):
            raise TypeError(
                f"grpo_config: 'export_peft_on_checkpoint' must be a bool, "
                f"got {type(self.export_peft_on_checkpoint).__name__}."
            )

        if isinstance(self.peft_config, dict):
            peft_dict = dict(self.peft_config)
            raw_blocks = peft_dict.get("target_blocks")
            if isinstance(raw_blocks, dict):
                peft_dict["target_blocks"] = {
                    k: (LoraBlocks(**v) if isinstance(v, dict) else v) for k, v in raw_blocks.items()
                }
            self.peft_config = LoraConfig(**peft_dict)
        elif self.peft_config is not None and not isinstance(self.peft_config, LoraConfig):
            raise TypeError(
                f"grpo_config: 'peft_config' must be a LoraConfig, dict, or None, "
                f"got {type(self.peft_config).__name__}."
            )

        def _is_finite_num(v: Any) -> bool:
            return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))

        if not _is_finite_num(self.epsilon) or not (0.0 <= float(self.epsilon) < 1.0):
            raise ValueError(f"grpo_config: 'epsilon' must be >= 0.0 and < 1.0 and finite (got {self.epsilon!r}).")
        if self.epsilon_high is not None and (not _is_finite_num(self.epsilon_high) or float(self.epsilon_high) < 0.0):
            raise ValueError(f"grpo_config: 'epsilon_high' must be >= 0.0 and finite (got {self.epsilon_high!r}).")
        if not _is_finite_num(self.kl_coef) or float(self.kl_coef) < 0.0:
            raise ValueError(f"grpo_config: 'kl_coef' must be >= 0.0 and finite (got {self.kl_coef!r}).")
        if not _is_finite_num(self.kl_log_ratio_cap) or not (0.0 < float(self.kl_log_ratio_cap) <= 20.0):
            raise ValueError(
                f"grpo_config: 'kl_log_ratio_cap' must be in (0.0, 20.0] and finite (got {self.kl_log_ratio_cap!r})."
            )
        if self.ratio_mask_min is not None and (
            not _is_finite_num(self.ratio_mask_min) or float(self.ratio_mask_min) <= 0.0
        ):
            raise ValueError(f"grpo_config: 'ratio_mask_min' must be > 0.0 and finite (got {self.ratio_mask_min!r}).")
        if self.ratio_mask_max is not None and (
            not _is_finite_num(self.ratio_mask_max) or float(self.ratio_mask_max) <= 0.0
        ):
            raise ValueError(f"grpo_config: 'ratio_mask_max' must be > 0.0 and finite (got {self.ratio_mask_max!r}).")
        if (
            self.ratio_mask_min is not None
            and self.ratio_mask_max is not None
            and float(self.ratio_mask_min) >= float(self.ratio_mask_max)
        ):
            raise ValueError(
                f"grpo_config: 'ratio_mask_min' ({self.ratio_mask_min}) must be < "
                f"'ratio_mask_max' ({self.ratio_mask_max})."
            )

        _allowed_ckpt_formats = {"dcp", "legacy"}
        if not isinstance(self.checkpoint_format, str) or self.checkpoint_format not in _allowed_ckpt_formats:
            raise ValueError(
                f"grpo_config: 'checkpoint_format' must be one of {sorted(_allowed_ckpt_formats)} "
                f"(got {self.checkpoint_format!r})."
            )
        if self.resume_from_checkpoint is not None:
            if not isinstance(self.resume_from_checkpoint, str):
                raise TypeError(
                    f"grpo_config: 'resume_from_checkpoint' must be a str or None, "
                    f"got {type(self.resume_from_checkpoint).__name__}."
                )
            stripped_resume = self.resume_from_checkpoint.strip()
            if not stripped_resume:
                raise ValueError("grpo_config: 'resume_from_checkpoint' must be a non-empty path or 'latest'.")
            self.resume_from_checkpoint = stripped_resume
            if self.checkpoint_format != "dcp":
                raise ValueError(
                    "grpo_config: 'resume_from_checkpoint' requires checkpoint_format='dcp' "
                    f"(got checkpoint_format={self.checkpoint_format!r})."
                )
            if self.resume_from_checkpoint == "latest" and not str(self.output_dir or "").strip():
                raise ValueError("grpo_config: resume_from_checkpoint='latest' requires a non-empty 'output_dir'.")
            if self.rollout_backend == "ttt_remote_async":
                raise ValueError(
                    "grpo_config: 'resume_from_checkpoint' is not yet supported with "
                    "rollout_backend='ttt_remote_async' (rank-1 prompt cursor restore is not wired)."
                )
        if (
            self.checkpointing
            and self.checkpoint_format == "dcp"
            and self.num_iterations > 1
            and self.checkpoint_interval % self.num_iterations != 0
        ):
            raise ValueError(
                f"grpo_config: with checkpoint_format='dcp' and num_iterations={self.num_iterations}, "
                f"'checkpoint_interval' ({self.checkpoint_interval}) must be a multiple of 'num_iterations' "
                "so checkpoints land on prompt-batch boundaries."
            )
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
            ("max_completion_length", self.max_completion_length),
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
        _allowed_loss_types = ("dr_grpo", "grpo", "per_completion", "token_mean")
        if not isinstance(self.loss_type, str) or self.loss_type not in _allowed_loss_types:
            raise ValueError(
                f"grpo_config: 'loss_type' must be one of {list(_allowed_loss_types)} (got {self.loss_type!r})."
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
        if self.importance_sampling not in ("ppo-is", "decoupled-tis"):
            raise ValueError(
                "grpo_config: 'importance_sampling' must be one of ['decoupled-tis', 'ppo-is'] "
                f"(got {self.importance_sampling!r})."
            )
        if self.importance_sampling == "decoupled-tis" and not (math.isfinite(self.tis_cap) and self.tis_cap > 0.0):
            raise ValueError(f"grpo_config: 'tis_cap' must be a finite number > 0 (got {self.tis_cap}).")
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
        if self.rollout_queue_capacity is not None and (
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
        if self.multi_turn is not None and self.backend.sampler != "ttt":
            raise ValueError(
                f"grpo_config: 'multi_turn' needs a ttt_remote_* rollout_backend (got {self.rollout_backend!r})."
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
                if self.rollout_queue_capacity is not None and self.rollout_queue_capacity != legacy_cap:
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

        if self.rollout_queue_capacity is None:
            self.rollout_queue_capacity = 2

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


def get_grpo_config(yaml_config: dict) -> GRPOConfig:
    """Build a :class:`GRPOConfig` from a top-level YAML config dict.

    Looks for ``training_config.grpo_config`` in ``yaml_config`` and constructs
    a :class:`GRPOConfig` from it. ``output_dir`` is ``grpo_config.output_dir`` when the YAML sets it; otherwise
    ``<TT_METAL_RUNTIME_ROOT>/generated/tt-train/grpo_run/<UTC time>``.
    The run's ``training_config.precision`` block, if any, becomes ``GRPOConfig.precision``.
    """
    tc = yaml_config.get("training_config", {})
    grpo_section = tc.get("grpo_config")
    if grpo_section is None:
        raise ValueError("training_config must contain a 'grpo_config' section")
    fields = dict(grpo_section)
    if not fields.get("output_dir"):
        fields["output_dir"] = os.path.join(
            get_tt_metal_runtime_root(),
            "generated/tt-train/grpo_run",
            datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
        )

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
        remote_section = {"seed": TrainingConfig(yaml_config).seed, **remote_section}
        fields.setdefault("remote_rollout", RemoteRolloutConfig(**remote_section))

    http_section = yaml_config.get("http_rollout_config")
    if http_section is not None:
        fields.setdefault("http_rollout", HttpRolloutConfig(**http_section))

    if "multi_turn" in fields:
        multi_turn = fields.pop("multi_turn")
        if not isinstance(multi_turn, dict):
            raise ValueError("grpo_config: 'multi_turn' must be a section; remove it for single-turn rollouts.")
        fields["multi_turn"] = MultiTurnConfig(**multi_turn)

    peft_section = yaml_config.get("peft_config")
    if peft_section is not None:
        if "peft_config" in fields and fields["peft_config"] is not None:
            raise ValueError(
                "grpo_config: 'peft_config' was set both at top-level and under training_config.grpo_config; "
                "specify it in only one place."
            )
        fields["peft_config"] = peft_section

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
    "ratio_masked_below_frac",
    "ratio_masked_above_frac",
    "kl_mean",
)


# Metric keys that carry per-step sample payloads (not scalars) and should
# never be forwarded to the CSV or to wandb as scalars. Kept as a module-level
# constant so both the CSV writer and the wandb sink agree.
_NON_CSV_KEYS = frozenset({"completions", "prompts", "rewards", "tool_responses"})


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
    "tis_weight_max": "max",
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
            resumed_step = int(getattr(trainer, "global_step", 0) or 0)
            if resumed_step > 0 and os.path.isfile(self._csv_path):
                with open(self._csv_path, mode="r", newline="") as f:
                    rows = list(csv.reader(f))
                if rows:
                    header_row = rows[0]
                    self._columns = list(header_row)
                    step_idx = header_row.index("step") if "step" in header_row else None
                    if step_idx is not None:
                        kept = [header_row]
                        truncated = False
                        for r in rows[1:]:
                            if step_idx < len(r):
                                try:
                                    if int(float(r[step_idx])) > resumed_step:
                                        truncated = True
                                        continue
                                except ValueError:
                                    pass
                            kept.append(r)
                        if truncated:
                            tmp_fd, tmp_path = tempfile.mkstemp(
                                dir=self._output_dir, prefix=".grpo_metrics_", suffix=".tmp"
                            )
                            try:
                                with os.fdopen(tmp_fd, mode="w", newline="") as out_f:
                                    csv.writer(out_f).writerows(kept)
                                os.replace(tmp_path, self._csv_path)
                            except BaseException:
                                if os.path.exists(tmp_path):
                                    os.unlink(tmp_path)
                                raise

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
        mask[i, len(p) - 1 : len(p) - 1 + len(c)] = 1.0 if loss_mask_rows is None else loss_mask_rows[i, : len(c)]
    return inputs, targets, mask, Tp


def completion_weights(
    mask_np: np.ndarray, *, loss_type: str = "grpo", max_completion_length: Optional[int] = None
) -> np.ndarray:
    """Weight of each token in the loss, float32 ``[B, Tp]``:
      * ``"grpo"`` / ``"per_completion"``: ``mask[i,t] / max(sum_t(mask[i,t]), 1)``
      * ``"dr_grpo"``: ``mask[i,t] / max_completion_length``
      * ``"token_mean"``: ``mask[i,t]`` (normalized later by global ``step_total_tokens``)

    Computed on the host so that the token count and the division are not rounded to BF16.
    """
    mask_np = np.asarray(mask_np, dtype=np.float32)
    if loss_type == "dr_grpo":
        return mask_np / np.float32(max_completion_length)
    if loss_type == "token_mean":
        return mask_np
    return mask_np / np.maximum(mask_np.sum(axis=1, keepdims=True), 1.0)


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
    nlog = ttml.parallel.cross_entropy_loss(logits, tgt, ttml.ops.ReduceType.NONE)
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
) -> np.ndarray:
    """Per completion token: whether the clipped term is the minimum (zero gradient).

    ``old_np`` / ``new_np`` are ``[B, Tp]`` negative log-probs, ``mask_np`` the completion mask, ``adv_np`` ``[B]``.
    ``eps_high`` defaults to ``eps`` (symmetric clipping).
    """
    hi = float(eps if eps_high is None else eps_high)
    tokens = mask_np > 0
    if not np.any(tokens):
        return np.empty(0, dtype=bool)
    log_ratio = old_np[tokens] - new_np[tokens]
    ratio = np.exp(np.clip(log_ratio, -80.0, 80.0))
    adv = np.broadcast_to(adv_np[:, None], mask_np.shape)[tokens]
    clipped = ((ratio > 1.0 + hi) & (adv > 0)) | ((ratio < 1.0 - eps) & (adv < 0))
    return clipped


def ratio_mask_split_stats(
    old_np: np.ndarray,
    new_np: np.ndarray,
    mask_np: np.ndarray,
    *,
    ratio_mask_min: Optional[float] = None,
    ratio_mask_max: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per completion token ``(below_min, above_max)`` boolean masks evaluated in log space (overflow-safe)."""
    tokens = mask_np > 0
    n = int(tokens.sum())
    if n == 0 or (ratio_mask_min is None and ratio_mask_max is None):
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    log_ratio = old_np[tokens] - new_np[tokens]
    below = log_ratio < math.log(float(ratio_mask_min)) if ratio_mask_min is not None else np.zeros(n, dtype=bool)
    above = log_ratio > math.log(float(ratio_mask_max)) if ratio_mask_max is not None else np.zeros(n, dtype=bool)
    return below, above


def ratio_mask_stats(
    old_np: np.ndarray,
    new_np: np.ndarray,
    mask_np: np.ndarray,
    *,
    ratio_mask_min: Optional[float] = None,
    ratio_mask_max: Optional[float] = None,
) -> np.ndarray:
    """Per completion token: whether ``ratio = exp(old_np - new_np)`` fell outside ``[ratio_mask_min, ratio_mask_max]``."""
    below, above = ratio_mask_split_stats(
        old_np, new_np, mask_np, ratio_mask_min=ratio_mask_min, ratio_mask_max=ratio_mask_max
    )
    return below | above


def kl_stats(
    new_np: np.ndarray,
    ref_np: np.ndarray,
    mask_np: np.ndarray,
    *,
    kl_log_ratio_cap: float = 2.0,
) -> np.ndarray:
    """Per completion token C^1 tangent-capped Schulman k3 KL where ``d = new_np - ref_np = log(pi_ref / pi_new)``."""
    tokens = mask_np > 0
    if not np.any(tokens):
        return np.empty(0, dtype=np.float32)
    cap = float(kl_log_ratio_cap)
    d = new_np[tokens] - ref_np[tokens]
    d_c = np.clip(d, -20.0, cap)
    slope = math.exp(cap) - 1.0
    return (np.exp(d_c) - d_c - 1.0) + (d - d_c) * slope


def _count_batch_unmasked_tokens(batch: RolloutBatch) -> float:
    """Global count of unmasked completion tokens across all completions in ``batch``."""
    if batch.loss_mask is None:
        return float(sum(len(c) for c in batch.completions))
    return float(sum(float(batch.loss_mask[i, : len(c)].sum()) for i, c in enumerate(batch.completions)))


def grpo_per_token_objective(
    nlog_probs_old: ttml.autograd.Tensor,
    nlog_probs_new: ttml.autograd.Tensor,
    weights: ttml.autograd.Tensor,
    adv_ttml: ttml.autograd.Tensor,
    *,
    eps: float,
    eps_high: Optional[float] = None,
    tis_weights: Optional[ttml.autograd.Tensor] = None,
    nlog_probs_ref: Optional[ttml.autograd.Tensor] = None,
    kl_coef: float = 0.0,
    kl_log_ratio_cap: float = 2.0,
    ratio_mask_min: Optional[float] = None,
    ratio_mask_max: Optional[float] = None,
) -> ttml.autograd.Tensor:
    """Compute the per-token weighted GRPO objective ``surr * surr_weight - kl_term * kl_weight``.

    Standalone helper shared by :meth:`GRPOTrainer._compute_grpo_loss` and token-chunked GRPO loss.
    Keeps all tensor operations in ``nlog_probs_new``'s layout (``TILE``) with zero layout round-trips,
    clamps ``log_ratio`` before ``exp`` to prevent ``inf * 0 = NaN`` on extreme off-policy tokens,
    uses C^1 tangent-capped Schulman k3 KL, and applies ``ratio_mask``/``tis_weights`` only to ``surr``
    so KL-to-base remains active across the full completion mask.
    """
    if kl_coef > 0.0 and nlog_probs_ref is None:
        raise ValueError("kl_coef > 0 requires nlog_probs_ref")

    hi = float(eps if eps_high is None else eps_high)
    log_cap = 20.0
    if ratio_mask_max is not None:
        log_cap = min(max(log_cap, math.log(float(ratio_mask_max)) + 1.0), 80.0)
    log_ratio = ttml.ops.unary.clip(nlog_probs_old - nlog_probs_new, -log_cap, log_cap)
    ratio = ttml.ops.unary.exp(log_ratio)
    clipped_ratio = ttml.ops.unary.clip(ratio, 1.0 - eps, 1.0 + hi)

    surr1 = ratio * adv_ttml
    surr2 = clipped_ratio * adv_ttml
    surr = ttml.ops.binary.min(surr1, surr2)

    kl_term = None
    if kl_coef > 0.0 and nlog_probs_ref is not None:
        cap = float(kl_log_ratio_cap)
        d = nlog_probs_new - nlog_probs_ref
        d_c = ttml.ops.unary.clip(d, -20.0, cap)
        ones = ttml.autograd.create_tensor(ttml.core.ones_like(d_c.get_value()), requires_grad=False)
        slope = float(math.exp(cap) - 1.0)
        kl = (ttml.ops.unary.exp(d_c) - d_c - ones) + (d - d_c) * slope
        kl_term = kl * float(kl_coef)

    new_val = nlog_probs_new.get_value()
    target_layout = new_val.layout
    target_dtype = new_val.dtype

    base_weight_val = weights.get_value()
    if base_weight_val.layout != target_layout:
        base_weight_val = ttnn.to_layout(base_weight_val, target_layout)
    if base_weight_val.dtype != target_dtype:
        base_weight_val = ttnn.typecast(base_weight_val, target_dtype)

    surr_weight_val = base_weight_val
    if ratio_mask_min is not None or ratio_mask_max is not None:
        ratio_val = ratio.get_value()
        in_bounds = None
        if ratio_mask_min is not None:
            in_bounds = ttnn.ge(ratio_val, float(ratio_mask_min))
        if ratio_mask_max is not None:
            le_max = ttnn.le(ratio_val, float(ratio_mask_max))
            in_bounds = le_max if in_bounds is None else ttnn.multiply(in_bounds, le_max)
        if in_bounds.layout != target_layout:
            in_bounds = ttnn.to_layout(in_bounds, target_layout)
        if in_bounds.dtype != target_dtype:
            in_bounds = ttnn.typecast(in_bounds, target_dtype)
        surr_weight_val = ttnn.multiply(surr_weight_val, in_bounds)

    if tis_weights is not None:
        tis_val = tis_weights.get_value()
        if tis_val.layout != target_layout:
            tis_val = ttnn.to_layout(tis_val, target_layout)
        if tis_val.dtype != target_dtype:
            tis_val = ttnn.typecast(tis_val, target_dtype)
        surr_weight_val = ttnn.multiply(surr_weight_val, tis_val)

    surr_weight_tt = ttml.autograd.create_tensor(surr_weight_val, requires_grad=False)
    weighted_obj = surr * surr_weight_tt
    if kl_term is not None:
        kl_weight_tt = ttml.autograd.create_tensor(base_weight_val, requires_grad=False)
        weighted_obj = weighted_obj - kl_term * kl_weight_tt
    return weighted_obj


def compute_tis_weights(old_np: np.ndarray, prox_np: np.ndarray, mask_np: np.ndarray, cap: float) -> np.ndarray:
    """Per token ``min(pi_prox / pi_rollout, cap)`` from ``[B, Tp]`` negative log-probs; 0 where ``mask_np`` is 0."""
    safe_old = np.where(mask_np > 0, old_np, np.float32(0.0))
    safe_prox = np.where(mask_np > 0, prox_np, np.float32(0.0))
    return np.minimum(np.exp(np.clip(safe_old - safe_prox, -20.0, 20.0)), cap) * mask_np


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
    """Thin adapter exposing only trainable parameters to ``create_optimizer``."""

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
    if config.multi_turn is not None and transformer_config.model_type != "qwen3":
        raise ValueError(
            "GRPOTrainer: grpo_config.multi_turn supports Qwen3 models only, "
            f"got model_type={transformer_config.model_type!r}."
        )
    # Only Llama reads dropout_prob; Qwen3 has no dropout.
    if (
        config.importance_sampling == "decoupled-tis"
        and transformer_config.model_type == "llama"
        and transformer_config.dropout_prob > 0.0
    ):
        raise ValueError("GRPOTrainer: importance_sampling='decoupled-tis' does not support a model with dropout.")
    if config.backend.in_process:
        return
    if getattr(device_config, "enable_fsdp", False):
        raise ValueError(
            f"GRPOTrainer: rollout_backend={config.rollout_backend!r} does not support FSDP: "
            "the weight push needs replicated parameters."
        )
    if config.backend.transport == "mpi" and os.path.exists(model_source):
        raise ValueError(
            f"GRPOTrainer: rollout_backend={config.rollout_backend!r} needs a HuggingFace Hub model id, "
            f"got local path {model_source!r}."
        )
    if config.backend.transport == "http":
        num_devices = device_config.total_devices()
        if num_devices != 1:
            raise NotImplementedError(
                f"GRPOTrainer: rollout_backend={config.rollout_backend!r} currently supports a single-device "
                f"trainer mesh (got {num_devices} devices); multi-device meshes are tracked in #70992."
            )


def _is_http_unsupported(exc: RuntimeError) -> bool:
    cause = exc.__cause__
    return isinstance(cause, urllib.error.HTTPError) and cause.code in (404, 405, 501)


def _normalize_model_ref(ref: str) -> str:
    return os.path.realpath(ref) if os.path.exists(ref) else ref.strip()


def _is_local_checkpoint_dir(model_source: str) -> bool:
    return os.path.isdir(model_source) and (
        os.path.exists(os.path.join(model_source, CHECKPOINT_FILE)) or is_dcp_checkpoint_dir(model_source)
    )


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
    max_sequence_length: Optional[int] = None,
    expected_model_name: Optional[str] = None,
) -> str:
    """Validate worker metadata via ``GET /get_server_info`` (with OpenAI ``GET /v1/models`` fallback).

    Returns the resolved ``model_name`` to send on generation requests.
    """
    from .remote_rollout.http_client import http_json
    from .remote_rollout.http_rollout_codec import service_root_url
    from .remote_rollout.weight_table import verify_matching_weight_table_layout

    base = service_root_url(url)
    expected_model = expected_model_name or model_source
    req_timeout = min(float(timeout_s), 10.0)
    info: Optional[Dict[str, Any]] = None
    try:
        info = http_json(f"{base}/get_server_info", method="GET", timeout_s=req_timeout, strict_json=True)
    except RuntimeError as exc:
        if not _is_http_unsupported(exc):
            raise

    if info is not None:
        has_table_meta = any(
            k in info and info[k] is not None
            for k in ("weight_table_layout_digest", "layout_digest", "num_chunks", "total_bytes")
        )
        for field, expected in (("num_chunks", sender.summary.num_chunks), ("total_bytes", sender.summary.total_bytes)):
            if field in info and info[field] is not None:
                val = info[field]
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ValueError(f"Rollout worker at {url} returned invalid {field}={val!r}; expected integer.")
                if val != expected:
                    raise ValueError(
                        f"Rollout worker weight table mismatch at {url}: {field}={val} != sender {field}={expected}."
                    )
        if has_table_meta:
            worker_digest = info.get("weight_table_layout_digest") or info.get("layout_digest")
            verify_matching_weight_table_layout(
                sender.summary.layout_digest,
                worker_digest if isinstance(worker_digest, str) else None,
                context=f"Rollout worker at {url}",
            )
        seq_bounds = [v for v in (max_sequence_length, max_completion_length) if v is not None]
        if seq_bounds and info.get("max_seq_len") is not None:
            max_seq = info["max_seq_len"]
            if isinstance(max_seq, bool) or not isinstance(max_seq, int):
                raise ValueError(f"Rollout worker at {url} returned invalid max_seq_len={max_seq!r}; expected integer.")
            required_seq = max(seq_bounds)
            bound_name = (
                "max_sequence_length"
                if max_sequence_length is not None and required_seq == max_sequence_length
                else "max_completion_length"
            )
            if max_seq < required_seq:
                raise ValueError(
                    f"Rollout worker at {url} reports max_seq_len={max_seq} < {bound_name}={required_seq}."
                )
        worker_model = info.get("model_path") or info.get("model")
        if isinstance(worker_model, str):
            _check_worker_model_match(url, worker_model, expected_model)
        return expected_model

    # OpenAI-compatible fallback: check GET /v1/models for model identity.
    models_url = f"{base}/v1/models"
    try:
        models_resp = http_json(models_url, method="GET", timeout_s=req_timeout, strict_json=True)
    except RuntimeError as exc:
        if _is_http_unsupported(exc):
            if expected_model_name is None and _is_local_checkpoint_dir(expected_model):
                raise ValueError(
                    f"Rollout worker at {url} did not expose /v1/models and model_source={expected_model!r} is a "
                    "local checkpoint directory; set http_rollout_config.model_name explicitly."
                ) from exc
            return expected_model
        raise

    data = models_resp.get("data")
    if isinstance(data, list) and data:
        model_ids = [item.get("id") for item in data if isinstance(item, dict) and isinstance(item.get("id"), str)]
        if model_ids and all(_normalize_model_ref(mid) != _normalize_model_ref(expected_model) for mid in model_ids):
            if expected_model_name is None and _is_local_checkpoint_dir(expected_model):
                if len(model_ids) == 1:
                    logging.info(
                        "Resuming from local checkpoint %s against OpenAI worker at %s; using served model id %r.",
                        expected_model,
                        url,
                        model_ids[0],
                    )
                    return model_ids[0]
                raise ValueError(
                    f"Resuming from local checkpoint {expected_model!r} against OpenAI worker at {url} serving "
                    f"multiple models {model_ids!r}; set http_rollout_config.model_name explicitly."
                )
            raise ValueError(
                f"Rollout worker model mismatch at {url}: /v1/models reports {model_ids!r}, "
                f"trainer expects {expected_model!r}."
            )
    return expected_model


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
        tools: Sequence[Callable[..., str]] = (),
        ref_model: Optional[Any] = None,
        ref_model_factory: Optional[Callable[[], Any]] = None,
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
            tools: Functions the model can call; needs ``config.multi_turn``.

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
        tools = list(tools)
        if (config.multi_turn is None) != (not tools):
            raise ValueError("GRPOTrainer: 'tools' and grpo_config.multi_turn go together; set both or neither.")
        if len({tool.__name__ for tool in tools}) != len(tools):
            raise ValueError("GRPOTrainer: two tools have the same name.")

        # Constructor inputs (immutable during ``train``).
        self.config = config
        self.transformer_config = transformer_config
        self.tools: List[Callable[..., str]] = tools
        self.optimizer_dict = optimizer_dict
        self.callbacks: List[Any] = list(callbacks or [])
        self.model_source = model_source

        if ref_model is not None and ref_model_factory is not None:
            raise ValueError("GRPOTrainer: pass at most one of 'ref_model' or 'ref_model_factory', not both.")
        if config.kl_coef > 0.0 and ref_model is None and ref_model_factory is None and config.peft_config is None:
            raise ValueError(
                "GRPOTrainer: kl_coef > 0 requires either 'peft_config' (for zero-VRAM disable_adapters() "
                "KL-to-base) or an explicit 'ref_model' / 'ref_model_factory'."
            )
        if (ref_model is not None or ref_model_factory is not None) and config.kl_coef == 0.0:
            logging.warning(
                "GRPOTrainer: ref_model/ref_model_factory was provided while config.kl_coef == 0.0; "
                "the reference model will not be used."
            )
        if config.resume_from_checkpoint is not None and config.resume_from_checkpoint != "latest":
            import ttml.distributed_checkpointing as dcp

            resume_path = config.resume_from_checkpoint
            if not os.path.isdir(resume_path):
                raise FileNotFoundError(f"GRPOTrainer: resume_from_checkpoint path does not exist: {resume_path!r}")
            state_dir = resolve_state_dir(resume_path)
            if not dcp.is_complete(str(state_dir)):
                raise ValueError(
                    f"GRPOTrainer: resume_from_checkpoint directory is not a complete DCP checkpoint: {resume_path!r}"
                )

        self.model: Any = None
        self._ref_model: Any = ref_model
        self._ref_model_factory: Optional[Callable[[], Any]] = ref_model_factory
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
            self._init_ref_model()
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
                self._init_ref_model()
                self._rollout_client = self._build_rollout_client(autograd_ctx.get_device())
            try:
                self._setup(dataset_func())
            except BaseException:
                self._rollout_client.shutdown()
                raise

    def _init_ref_model(self) -> None:
        """Build ``ref_model_factory`` (if set) after device open and validate ``kl_coef > 0`` upfront."""
        if self._ref_model is None and self._ref_model_factory is not None and self.config.kl_coef > 0.0:
            self._ref_model = self._ref_model_factory()
        if self.config.kl_coef > 0.0 and self._ref_model is None:
            if not hasattr(self.model, "disable_adapters"):
                raise ValueError(
                    "GRPOTrainer: kl_coef > 0 requires either a LoRA model with disable_adapters() "
                    "or an explicit ref_model / ref_model_factory."
                )
            if hasattr(self.model, "parameters"):
                non_lora_trainable = [
                    name
                    for name, tensor in self.model.parameters().items()
                    if tensor.get_requires_grad() and not (name.endswith("/lora_A") or name.endswith("/lora_B"))
                ]
                if non_lora_trainable:
                    raise ValueError(
                        "GRPOTrainer: kl_coef > 0 with disable_adapters() requires all non-LoRA parameters "
                        f"to be frozen (otherwise the reference drifts during training); found trainable: "
                        f"{non_lora_trainable[:4]}. Pass an explicit ref_model / ref_model_factory instead."
                    )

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
                os.makedirs(os.path.dirname(os.path.abspath(hc.weight_table_path)), exist_ok=True)
                template_weights = weights_ref_hf_dict(self.model, merge_lora=False)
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
                    if hc.manifest_path:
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
                    from .remote_rollout.http_rollout_codec import service_root_url
                    import hashlib

                    with open(hc.weight_table_path, "rb") as pb_f:
                        pb_sha256 = hashlib.sha256(pb_f.read()).hexdigest()
                    transfer_health = sender.wait_ready(timeout_s=hc.ready_timeout_s)
                    reported_pb_sha = transfer_health.get("weight_table_sha256") or transfer_health.get(
                        "train_weight_table_sha256"
                    )
                    if isinstance(reported_pb_sha, str) and reported_pb_sha != pb_sha256:
                        raise RuntimeError(
                            f"Transfer service at {hc.weight_transfer_url} is loaded with stale weight table "
                            f"sha256={reported_pb_sha!r} != freshly exported {hc.weight_table_path!r} "
                            f"sha256={pb_sha256!r}; restart or reload the transfer service after trainer restart."
                        )
                    wait_for_worker_ready(hc.worker_url, timeout_s=hc.ready_timeout_s)
                    if hc.control_url and service_root_url(hc.control_url) != service_root_url(hc.worker_url):
                        wait_for_worker_ready(hc.control_url, timeout_s=hc.ready_timeout_s)
                    if hc.agent_orchestrator_url:
                        wait_for_worker_ready(hc.agent_orchestrator_url, timeout_s=hc.ready_timeout_s)
                    trainer_max_seq = getattr(getattr(self, "transformer_config", None), "max_sequence_length", None)
                    resolved_model_name = _validate_http_worker_info(
                        hc.control_url or hc.worker_url,
                        sender=sender,
                        model_source=self.model_source,
                        timeout_s=hc.ready_timeout_s,
                        max_completion_length=cfg.max_completion_length,
                        max_sequence_length=trainer_max_seq,
                        expected_model_name=hc.model_name,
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
                        model_name=resolved_model_name,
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
            multi_turn=cfg.multi_turn,
            tools=self.tools,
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
        weights: ttml.autograd.Tensor,
        adv_ttml: ttml.autograd.Tensor,
        completions_batch_len: int,
        eps: float,
        ddp_world_size: int = 1,
        tis_weights: Optional[ttml.autograd.Tensor] = None,
        *,
        eps_high: Optional[float] = None,
        loss_type: str = "grpo",
        step_total_tokens: Optional[float] = None,
        nlog_probs_ref: Optional[ttml.autograd.Tensor] = None,
        kl_coef: float = 0.0,
        kl_log_ratio_cap: float = 2.0,
        ratio_mask_min: Optional[float] = None,
        ratio_mask_max: Optional[float] = None,
    ) -> ttml.autograd.Tensor:
        """Compute the configurable clipped GRPO surrogate loss.

        ``weights`` is :func:`completion_weights` of the completion mask (for ``"token_mean"``,
        the unnormalized completion mask; for ``"grpo"``/``"per_completion"``/``"dr_grpo"``,
        the per-token completion weights).

        Supports asymmetric clipping (``eps_high``), ``loss_type`` in
        ``{"grpo", "per_completion", "dr_grpo", "token_mean"}``, C^1 tangent-capped
        Schulman k3 KL penalty (``kl_coef`` / ``kl_log_ratio_cap``), probability-ratio
        masking (``ratio_mask_min`` / ``ratio_mask_max``), and decoupled TIS (``tis_weights``).

        Under DDP, ``ttml.core.distributed.synchronize_gradients`` *averages*
        (not sums) the per-device gradients, so normalising by the *per-device*
        denominator (``global_denom / ddp_world_size``) keeps gradients invariant
        to device count.
        """
        if loss_type == "token_mean":
            if step_total_tokens is None:
                raise ValueError("loss_type='token_mean' requires step_total_tokens")
            global_denom = max(float(step_total_tokens), 1.0)
        else:
            global_denom = float(completions_batch_len)

        B_local, Tp = nlog_probs_old.shape()
        weighted_obj = grpo_per_token_objective(
            nlog_probs_old,
            nlog_probs_new,
            weights,
            adv_ttml,
            eps=eps,
            eps_high=eps_high,
            tis_weights=tis_weights,
            nlog_probs_ref=nlog_probs_ref,
            kl_coef=kl_coef,
            kl_log_ratio_cap=kl_log_ratio_cap,
            ratio_mask_min=ratio_mask_min,
            ratio_mask_max=ratio_mask_max,
        )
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
            if not str(self.config.output_dir or "").strip():
                raise ValueError("GRPOTrainer: resume_from_checkpoint='latest' requires a non-empty output_dir.")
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
        restored_step = int(header.get("global_step", header.get("step", 0)))
        if self.config.num_iterations > 1 and restored_step % self.config.num_iterations != 0:
            raise ValueError(
                f"GRPOTrainer: resumed checkpoint at global_step={restored_step} is not aligned with "
                f"num_iterations={self.config.num_iterations}; cannot resume mid-batch."
            )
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
        # num_devices`` completions per micro-batch. By construction
        # ``completions_per_microbatch`` is divisible by ``num_devices``, so each
        # micro-batch always shards evenly along axis 0. A prompt's group may span
        # micro-batches: the advantages are computed on the host over the whole
        # generation batch, so only the generation batch must hold whole groups.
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
        completions_per_batch = grpo_cfg.per_device_train_batch_size * num_devices * grad_accum
        if completions_per_batch % grpo_cfg.num_generations != 0:
            raise ValueError(
                f"per_device_train_batch_size * num_devices * gradient_accumulation_steps "
                f"({grpo_cfg.per_device_train_batch_size} * {num_devices} * {grad_accum} = {completions_per_batch}) "
                f"must be divisible by num_generations ({grpo_cfg.num_generations}) so the generation batch "
                "holds whole prompt groups"
            )
        generation_batch_prompts = completions_per_batch // grpo_cfg.num_generations

        total_prompts = min(int(grpo_cfg.prompts_to_train), len(dataset))
        if total_prompts % generation_batch_prompts != 0:
            raise ValueError(
                f"prompts_to_train ({total_prompts}) must be divisible by the generation batch size "
                f"(completions per batch / num_generations = {completions_per_batch} / "
                f"{grpo_cfg.num_generations} = {generation_batch_prompts}) to avoid a ragged final batch that can "
                "break micro-batch sharding"
            )
        prompts, extra_columns = tokenize_prompts(dataset, tokenizer, total_prompts, tools=self.tools)
        remote = grpo_cfg.remote_rollout
        if remote is not None:
            # With multi_turn, each turn decodes all rows for the largest row limit.
            needed = max(map(len, prompts)) + grpo_cfg.max_completion_length * (2 if grpo_cfg.multi_turn else 1)
            if needed > remote.max_seq_len:
                raise ValueError(
                    f"remote_rollout_config.max_seq_len ({remote.max_seq_len}) must be >= {needed}: the longest "
                    f"prompt + {'2 x ' if grpo_cfg.multi_turn else ''}max_completion_length."
                )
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
            self.metrics["tool_responses"] = tool_response_texts(
                self.tokenizer, rollout.completions[:k], None if rollout.loss_mask is None else rollout.loss_mask[:k]
            )
            self.metrics["rewards"] = rewards[:k].tolist()

    def _record_clipping_stats(
        self,
        micro_batch_logprobs: List[Tuple[np.ndarray, ...]],
        micro_batch_ref_logprobs: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    ) -> None:
        """Write ``logprob_mismatch_{mean,max}``, ``clip_frac``, ``ppo_kl``, ratio-mask, KL, and TIS metrics.

        Each entry of ``micro_batch_logprobs`` is one micro-batch's
        ``(old_np, ppo_old_np, new_np, mask_np, adv_np, tis_np)``; ``ppo_old_np`` is
        the PPO ratio's ``pi_old`` and ``tis_np`` is ``None`` with ``"ppo-is"``.
        """
        cfg = self.config
        eps = cfg.epsilon
        mismatch = np.concatenate([np.abs(o - n)[m > 0] for o, _, n, m, _, _ in micro_batch_logprobs])
        clipped = np.concatenate(
            [clipping_stats(p, n, m, a, eps, eps_high=cfg.epsilon_high) for _, p, n, m, a, _ in micro_batch_logprobs]
        )
        ppo_kl = np.concatenate([(n - p)[m > 0] for _, p, n, m, _, _ in micro_batch_logprobs])
        self.metrics["logprob_mismatch_mean"] = float(mismatch.mean()) if mismatch.size else 0.0
        self.metrics["logprob_mismatch_max"] = float(mismatch.max()) if mismatch.size else 0.0
        self.metrics["clip_frac"] = float(clipped.mean()) if clipped.size else 0.0
        self.metrics["ppo_kl"] = float(ppo_kl.mean()) if ppo_kl.size else 0.0

        split_stats = [
            ratio_mask_split_stats(
                p,
                n,
                m,
                ratio_mask_min=cfg.ratio_mask_min,
                ratio_mask_max=cfg.ratio_mask_max,
            )
            for _, p, n, m, _, _ in micro_batch_logprobs
        ]
        below = np.concatenate([b for b, _ in split_stats]) if split_stats else np.empty(0, dtype=bool)
        above = np.concatenate([a for _, a in split_stats]) if split_stats else np.empty(0, dtype=bool)
        masked = below | above
        self.metrics["ratio_masked_frac"] = float(masked.mean()) if masked.size else 0.0
        self.metrics["ratio_masked_below_frac"] = float(below.mean()) if below.size else 0.0
        self.metrics["ratio_masked_above_frac"] = float(above.mean()) if above.size else 0.0

        if micro_batch_ref_logprobs:
            kl_list = [
                kl_stats(new_np, ref_np, mask_np, kl_log_ratio_cap=cfg.kl_log_ratio_cap)
                for new_np, ref_np, mask_np in micro_batch_ref_logprobs
            ]
            kl_all = np.concatenate(kl_list) if kl_list else np.empty(0, dtype=np.float32)
            self.metrics["kl_mean"] = float(kl_all.mean()) if kl_all.size else float("nan")
        else:
            self.metrics["kl_mean"] = float("nan")

        if cfg.importance_sampling == "decoupled-tis":
            gap = np.concatenate([np.abs(o - p)[m > 0] for o, p, _, m, _, _ in micro_batch_logprobs])
            w = np.concatenate([t[m > 0] for _, _, _, m, _, t in micro_batch_logprobs])
            self.metrics["prox_mismatch_mean"] = float(gap.mean()) if gap.size else 0.0
            self.metrics["tis_weight_mean"] = float(w.mean()) if w.size else 1.0
            self.metrics["tis_weight_max"] = float(w.max()) if w.size else 1.0
            self.metrics["tis_truncated_frac"] = float((w >= cfg.tis_cap).mean()) if w.size else 0.0

    def _compute_advantages(self, rewards_np: np.ndarray) -> np.ndarray:
        """Group-relative advantages on host (per-prompt mean subtracted)."""
        return compute_advantages_host(rewards_np, self.config.num_generations)

    def _optimize(
        self,
        batch: RolloutBatch,
        advantages_np: np.ndarray,
        prox_nlogs: Optional[List[np.ndarray]] = None,
        ref_nlogs: Optional[List[np.ndarray]] = None,
    ) -> None:
        """Per-micro-batch forward-with-grad + GRPO loss + backward.

        ``pi_old`` comes from ``batch.logprobs`` (the sampler's per-token
        ``log pi_old``) and stays on the host until its micro-batch runs, so it
        is fixed across ``num_iterations`` passes. With ``prox_nlogs`` (decoupled TIS), ``pi_old`` is
        ``prox_nlogs[i]`` and each token gets the weight of :func:`compute_tis_weights`. With ``ref_nlogs``
        (``kl_coef > 0``), the frozen reference forward runs once on the first mini-epoch and its host
        arrays are reused across subsequent mini-epochs. Accumulates gradients across the whole generation
        batch; does NOT call ``optimizer.step()`` — that is ``_apply_gradients``.
        """
        assert (
            self.model.get_run_mode() == RunMode.TRAIN
        ), "GRPOTrainer: model left in eval mode (a sampler or callback didn't restore it)"
        self._optimizer.zero_grad()
        cfg = self.config
        mb = self._completions_per_microbatch
        global_len = len(batch.completions)
        loss_mask = batch.loss_mask
        step_total_tokens = _count_batch_unmasked_tokens(batch) if cfg.loss_type == "token_mean" else None
        micro_batch_logprobs = []
        micro_batch_ref_logprobs = []
        for i, (p, c) in enumerate(iter_micro_batch(batch.prompts, batch.completions, mb)):
            rows = slice(i * mb, i * mb + len(c))
            loss_mask_rows = None if loss_mask is None else loss_mask[rows]
            inputs, targets, mask_np, Tp = layout_microbatch(p, c, self._pad_token, loss_mask_rows)
            old_np = place_old_nlog_probs(p, c, batch.logprobs[rows], Tp)
            # Zero masked-out positions so sentinel logprobs (e.g. NaN/-inf on tool output tokens)
            # cannot poison BF16 autograd (0 * NaN == NaN), TIS weights, or clipping_stats.
            old_np = np.where(mask_np > 0, old_np, np.float32(0.0))
            ppo_old_np, tis_np = old_np, None
            if cfg.loss_chunk_size is not None:
                ref_np = None
                if cfg.kl_coef > 0.0:
                    if ref_nlogs is not None and i < len(ref_nlogs):
                        ref_np = ref_nlogs[i]
                    else:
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
                        if ref_nlogs is not None:
                            ref_nlogs.append(ref_np)
                if prox_nlogs is not None:
                    if len(prox_nlogs) == i:
                        prox_nlogs.append(
                            chunked_ref_nlog_probs(
                                self.model,
                                inputs,
                                targets,
                                chunk_size=cfg.loss_chunk_size,
                                mapper=self._batch_layout.mapper,
                                composer=self._batch_layout.composer,
                                temperature=cfg.temperature,
                                use_disable_adapters=False,
                            )
                        )
                    ppo_old_np = prox_nlogs[i]
                    tis_np = compute_tis_weights(old_np, ppo_old_np, mask_np, cfg.tis_cap)
                new_np = chunked_grpo_loss_and_backward(
                    self.model,
                    self._batch_layout,
                    cfg,
                    inputs,
                    targets,
                    mask_np,
                    ppo_old_np,
                    advantages_np[rows],
                    global_len,
                    chunk_size=cfg.loss_chunk_size,
                    ref_np=ref_np,
                    tis_np=tis_np,
                    step_total_tokens=step_total_tokens,
                )
                if ref_np is not None:
                    micro_batch_ref_logprobs.append((new_np, ref_np, mask_np))
                micro_batch_logprobs.append((old_np, ppo_old_np, new_np, mask_np, advantages_np[rows], tis_np))
                continue
            nlog_ref = None
            cached_ref_np = None
            if cfg.kl_coef > 0.0:
                if ref_nlogs is not None and i < len(ref_nlogs):
                    cached_ref_np = ref_nlogs[i]
                else:
                    nlog_ref = self._compute_ref_nlog_probs(inputs, targets)
            nlog_new = self._compute_policy_nlog_probs(inputs, targets)
            new_np = nlog_new.to_numpy(ttnn.DataType.FLOAT32, composer=self._batch_layout.composer)
            if prox_nlogs is not None:
                if len(prox_nlogs) == i:  # First pass: the weights are still those of pi_prox.
                    prox_nlogs.append(new_np)
                ppo_old_np = prox_nlogs[i]
                tis_np = compute_tis_weights(old_np, ppo_old_np, mask_np, cfg.tis_cap)
            loss_kwargs: dict[str, Any] = {}
            if tis_np is not None:
                loss_kwargs["tis_np"] = tis_np
            if nlog_ref is not None:
                loss_kwargs["nlog_ref"] = nlog_ref
            elif cached_ref_np is not None:
                loss_kwargs["ref_np"] = cached_ref_np
            if step_total_tokens is not None:
                loss_kwargs["step_total_tokens"] = step_total_tokens
            self._compute_loss_and_backward(
                nlog_new, mask_np, ppo_old_np, advantages_np[rows], global_len, **loss_kwargs
            )
            if nlog_ref is not None:
                ref_np = nlog_ref.to_numpy(ttnn.DataType.FLOAT32, composer=self._batch_layout.composer)
                if ref_nlogs is not None:
                    ref_nlogs.append(ref_np)
                micro_batch_ref_logprobs.append((new_np, ref_np, mask_np))
                deallocate_tensors([nlog_new, nlog_ref])
            elif cached_ref_np is not None:
                micro_batch_ref_logprobs.append((new_np, cached_ref_np, mask_np))
                deallocate_tensors([nlog_new])
            else:
                deallocate_tensors([nlog_new])
            micro_batch_logprobs.append((old_np, ppo_old_np, new_np, mask_np, advantages_np[rows], tis_np))
        self._record_clipping_stats(micro_batch_logprobs, micro_batch_ref_logprobs or None)

    def _compute_ref_nlog_probs(self, inputs: np.ndarray, targets: np.ndarray) -> ttml.autograd.Tensor:
        """Teacher-forced ``no_grad`` forward for the base/reference policy.

        Uses ``self._ref_model`` when explicitly provided; otherwise disables
        LoRA adapters on ``self.model`` for zero-extra-VRAM KL-to-base.
        """
        if self._ref_model is not None:
            supports_run_mode = all(hasattr(self._ref_model, a) for a in ("modules", "get_run_mode", "set_run_mode"))
            ctx = run_mode(self._ref_model, RunMode.EVAL) if supports_run_mode else contextlib.nullcontext()
            with no_grad(), ctx:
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
                "or an explicit ref_model / ref_model_factory."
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
        tis_np: Optional[np.ndarray] = None,
        *,
        nlog_ref: Optional[ttml.autograd.Tensor] = None,
        ref_np: Optional[np.ndarray] = None,
        step_total_tokens: Optional[float] = None,
    ) -> None:
        """One autograd transaction: upload advantages, ``pi_old`` and the
        completion weights, build the clipped GRPO surrogate on ``nlog_new``,
        backward, and free the intermediates.

        ``global_len`` is the completion count across the whole generation
        batch (all ``grad_accum`` micro-batches); the loss normalization uses
        it to yield a mean-over-effective-batch gradient after all micro-batch
        contributions accumulate.
        """
        # Advantages, pi_old, the weights and the policy log-probs are all sharded
        # along axis 0 over the identical host-order rows, so device-local row r
        # of every tensor refers to the same completion.
        cfg = self.config
        new_val = nlog_new.get_value()
        adv_slice_val = upload_micro_advantages(adv_slice, self._batch_layout.mapper, self._batch_layout.num_shards)
        adv_ttml = ttml.autograd.create_tensor(adv_slice_val, requires_grad=False)
        weights = ttml.autograd.Tensor.from_numpy(
            completion_weights(
                mask_np,
                loss_type=cfg.loss_type,
                max_completion_length=cfg.max_completion_length,
            ),
            new_val.layout,
            new_val.dtype,
            self._batch_layout.mapper,
        )
        weights.set_requires_grad(False)
        tis = None
        if tis_np is not None:
            tis = ttml.autograd.Tensor.from_numpy(tis_np, new_val.layout, new_val.dtype, self._batch_layout.mapper)
            tis.set_requires_grad(False)

        uploaded_ref = None
        if nlog_ref is None and ref_np is not None:
            safe_ref_np = np.where(mask_np > 0, ref_np, np.float32(0.0))
            uploaded_ref = ttml.autograd.Tensor.from_numpy(
                safe_ref_np, new_val.layout, new_val.dtype, self._batch_layout.mapper
            )
            uploaded_ref.set_requires_grad(False)
            nlog_ref = uploaded_ref

        # Zero masked-out positions so sentinel logprobs (e.g. NaN/-inf/-100 on tool output tokens)
        # cannot poison BF16 autograd (0 * NaN == NaN).
        safe_old_np = np.where(mask_np > 0, old_np, np.float32(0.0))
        nlog_old = ttml.autograd.Tensor.from_numpy(
            safe_old_np, new_val.layout, new_val.dtype, self._batch_layout.mapper
        )
        nlog_old.set_requires_grad(False)
        assert list(nlog_old.shape()) == list(
            nlog_new.shape()
        ), f"pi_old shape {nlog_old.shape()} != pi shape {nlog_new.shape()}"

        loss = self._compute_grpo_loss(
            nlog_old,
            nlog_new,
            weights,
            adv_ttml,
            global_len,
            cfg.epsilon,
            ddp_world_size=self._batch_layout.grad_sync_world_size,
            tis_weights=tis,
            eps_high=getattr(cfg, "epsilon_high", None),
            loss_type=getattr(cfg, "loss_type", "grpo"),
            step_total_tokens=step_total_tokens,
            nlog_probs_ref=nlog_ref,
            kl_coef=getattr(cfg, "kl_coef", 0.0),
            kl_log_ratio_cap=getattr(cfg, "kl_log_ratio_cap", 2.0),
            ratio_mask_min=getattr(cfg, "ratio_mask_min", None),
            ratio_mask_max=getattr(cfg, "ratio_mask_max", None),
        )
        loss.backward(retain_graph=False)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        deallocate_tensors([nlog_old, weights, adv_ttml, loss, tis, uploaded_ref])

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
        needs_params = (
            self._batch_layout.fsdp_enabled
            or self._batch_layout.ddp_context_enabled
            or self._batch_layout.ddp_enabled
            or self.config.use_clip_grad_norm
        )
        trainable_params = None
        if needs_params:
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

    def export_peft(
        self,
        out_dir: str | os.PathLike,
        *,
        dtype: Any = np.float32,
        base_model_name_or_path: Optional[str] = None,
    ) -> Path:
        """Export the policy's LoRA adapters in HuggingFace PEFT format (``adapter_config.json`` +
        ``adapter_model.safetensors``). Callable after any optimizer step or from a callback."""
        return export_peft_adapter(
            self.model,
            out_dir,
            base_model_name_or_path=base_model_name_or_path or self.model_source,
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

    def _resolve_advantages(self, scored: ScoredRolloutBatch) -> np.ndarray:
        """Return validated precomputed advantages if provided, else compute group advantages from rewards."""
        if scored.advantages is not None:
            advantages_np = np.asarray(scored.advantages, dtype=np.float32)
            expected_shape = (len(scored.rollout.completions),)
            if advantages_np.shape != expected_shape or advantages_np.shape != scored.rewards.shape:
                raise ValueError(
                    f"Precomputed advantages shape {advantages_np.shape} does not match "
                    f"completions {expected_shape} / rewards {scored.rewards.shape}"
                )
            if not np.all(np.isfinite(advantages_np)):
                raise ValueError("Precomputed advantages must be finite")
            return advantages_np
        return self._compute_advantages(scored.rewards)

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
            if self.config.backend.weight_push_before_training and (
                self.global_step == 0 or resumed_batch_offset < self._num_generation_batches
            ):
                self._update_rollout_weights()
            for batch_idx, scored in enumerate(self._iter_scored_batches()):
                advantages_np = self._resolve_advantages(scored)
                # The forward pass of the first mini-epoch gives pi_prox and (when kl_coef > 0) caches pi_ref.
                prox_nlogs = [] if self.config.importance_sampling == "decoupled-tis" else None
                ref_nlogs = [] if self.config.kl_coef > 0.0 else None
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
                    self._optimize(scored.rollout, advantages_np, prox_nlogs, ref_nlogs)
                    self._apply_gradients()
                    self.global_step += 1
                    self._publish_step_metrics()
                if batch_idx + resumed_batch_offset < self._num_generation_batches - 1:
                    self._update_rollout_weights()
        finally:
            self.rollout_batch_source.close()
        for cb in self.callbacks:
            cb.on_train_end(self)
