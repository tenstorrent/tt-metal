# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A run's config: the YAML ``train.py`` and the GRPO examples read, with the strategy's own block.

    training_config:              # same keys train.py and GRPO read, with TrainingConfig's defaults
      model_source: meta-llama/Llama-3.2-1B   # the model: a HuggingFace directory or hub id (GRPO's key)
      seed: 0
      batch_size: 8               # global: data parallel splits it
      validation_batch_size: 8
      max_steps: 30               # and/or num_epochs: the run ends at whichever comes first
      gradient_accumulation_steps: 1
      eval_every: 10              # validate every that many steps; 0: never
      optimizer: {type: AdamW, lr: 1.0e-4, weight_decay: 0.01}
      precision: {master_dtype: float32}   # optional, as train.py applies it
      use_clip_grad_norm: false
      clip_grad_norm_max_norm: 1.0
      scheduler_type: identity    # or warmup_linear: warmup_steps (or warmup_ratio), then down to min_lr_ratio
      sft_config: {...}           # the strategy's own block (ttml.jobs.strategies.sft); unknown keys are refused
    transformer_config:           # or a file of it, training_config.model_config
      model_type: llama           # the built-in implementation that builds the model; by default the checkpoint's
      runner_type: default        # memory_efficient: gradient checkpointing
      embedding_placement: vocab_parallel  # optional TP embedding layout (defaults to vocab_parallel for tied Llama)
      max_sequence_length: 64
    device_config: {mesh_shape: [1, 1], enable_ddp: false, enable_tp: false}

``training_config``, ``transformer_config``, and ``device_config`` are validated with strict Pydantic ``Block``
schemas (unknown keys refused; ``training_config.model_config`` YAML files may retain legacy from-scratch architecture
fields). ``read_config`` checks every value with no device open.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Optional

import ml_dtypes
import numpy as np
from pydantic import ConfigDict, Field, StrictStr, field_validator, model_validator

from ttml.common.schedulers import (
    DEFAULT_MIN_LR_RATIO,
    DEFAULT_WARMUP_RATIO,
    build_lr_lambda,
    resolve_effective_max_steps,
)
from ttml.common.utils import NON_SEQ_ITERABLES, UINT32_MAX, validate_non_empty_str

from ._block import (
    Block,
    DefaultedBlock,
    FiniteFloat,
    NonEmptyStr,
    OptionalNonEmptyStr,
    StrictBool,
    StrictInt,
    read_block,
)

_TOP_LEVEL_KEYS = frozenset({"training_config", "transformer_config", "device_config", "multihost_config"})

# Defaults matching ttml.common.config.TrainingConfig.
DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 64
DEFAULT_EVAL_EVERY = 200
DEFAULT_GRAD_ACCUM = 1


# ── Pydantic config schemas ──


def _check_finite_extra(value: Any, path: str) -> None:
    if isinstance(value, (float, np.floating, ml_dtypes.bfloat16)) and not math.isfinite(float(value)):
        raise ValueError(f"{path} must be finite, got {value!r}")
    if isinstance(value, Mapping):
        for k, v in value.items():
            _check_finite_extra(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _check_finite_extra(item, f"{path}[{i}]")


class OptimizerBlock(Block):
    """``training_config.optimizer``: requires non-empty ``type`` and allows optimizer-specific hyperparameters."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False, protected_namespaces=())

    type: NonEmptyStr

    @model_validator(mode="after")
    def _check_extra_finite(self) -> "OptimizerBlock":
        if self.model_extra:
            _check_finite_extra(self.model_extra, "optimizer")
        return self


class TrainingConfigBlock(DefaultedBlock):
    """Shared ``training_config`` keys read by every strategy; strategies subclass this to add their own block."""

    model_source: OptionalNonEmptyStr = None
    model_config_path: OptionalNonEmptyStr = Field(default=None, alias="model_config")
    multihost_config: Any = None
    seed: StrictInt = Field(default=DEFAULT_SEED, ge=0, le=UINT32_MAX)
    batch_size: StrictInt = Field(default=DEFAULT_BATCH_SIZE, ge=1)
    validation_batch_size: Optional[StrictInt] = Field(default=None, ge=1)
    max_steps: Optional[StrictInt] = Field(default=None, ge=0)
    num_epochs: Optional[StrictInt] = Field(default=None, ge=0)
    gradient_accumulation_steps: StrictInt = Field(default=DEFAULT_GRAD_ACCUM, ge=1)
    eval_every: StrictInt = Field(default=DEFAULT_EVAL_EVERY, ge=0)
    optimizer: OptimizerBlock
    precision: Optional[dict[str, Any]] = None
    use_clip_grad_norm: StrictBool = False
    clip_grad_norm_max_norm: FiniteFloat = Field(default=1.0, gt=0.0)
    scheduler_type: Literal["identity", "warmup_linear"] = "identity"
    warmup_steps: Optional[StrictInt] = Field(default=None, ge=0)
    warmup_ratio: FiniteFloat = Field(default=DEFAULT_WARMUP_RATIO, ge=0.0, le=1.0)
    min_lr_ratio: FiniteFloat = Field(default=DEFAULT_MIN_LR_RATIO, ge=0.0, le=1.0)
    lr_schedule_steps: StrictInt = Field(default=0, ge=0)

    @field_validator("precision", mode="before")
    @classmethod
    def _check_precision(cls, value: Any) -> Any:
        from ttml.common.utils import validate_precision

        try:
            validate_precision(value)
        except (TypeError, RuntimeError, ValueError) as error:
            raise ValueError(str(error)) from None
        return dict(value) if isinstance(value, Mapping) else value

    @model_validator(mode="after")
    def _require_stop_condition(self) -> "TrainingConfigBlock":
        if not (self.max_steps or self.num_epochs):
            raise ValueError(
                "set training_config.max_steps or training_config.num_epochs: the run ends at whichever comes first"
            )
        return self


class TransformerConfigBlock(DefaultedBlock):
    """Inline ``transformer_config``: implementation override, runner, TP embedding layout, and sequence length."""

    model_type: OptionalNonEmptyStr = None
    runner_type: Optional[Literal["default", "memory_efficient"]] = None
    embedding_placement: OptionalNonEmptyStr = None
    max_sequence_length: StrictInt = Field(default=128, ge=32, multiple_of=32)

    @field_validator("embedding_placement", mode="after")
    @classmethod
    def _check_embedding_placement(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        from ttml.models import EmbeddingPlacement

        return EmbeddingPlacement.from_string(value).value


class _ModelConfigFileBlock(TransformerConfigBlock):
    """``transformer_config`` loaded from a ``training_config.model_config`` YAML file (ignores from-scratch sizes)."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)


class DeviceConfigBlock(DefaultedBlock):
    """``device_config`` schema matching ``ttml.common.config.DeviceConfig``."""

    mesh_shape: tuple[StrictInt, StrictInt] = (1, 1)
    device_ids: Optional[list[StrictInt]] = None
    enable_tp: StrictBool = False
    enable_ddp: StrictBool = False
    enable_cp: StrictBool = False
    cp_sharding: Optional[StrictStr] = None
    cp_reuse_forward_kv: StrictBool = False
    moe_axis: StrictInt = Field(default=-1, ge=-1)
    enable_fsdp: StrictBool = False
    enable_sp: StrictBool = False
    lazy_parameter_init: StrictBool = True
    fsdp_replicate_params: Optional[list[StrictStr]] = None

    @field_validator("fsdp_replicate_params", mode="before")
    @classmethod
    def _check_fsdp_replicate_seq(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, NON_SEQ_ITERABLES) or not isinstance(value, Sequence):
            raise ValueError(f"must be a sequence of regex patterns, got {value!r}")
        return list(value)

    @field_validator("mesh_shape", mode="before")
    @classmethod
    def _check_mesh_shape_seq(cls, value: Any) -> Any:
        if isinstance(value, NON_SEQ_ITERABLES) or not isinstance(value, Sequence) or len(value) != 2:
            raise ValueError(f"must be two positive sizes, got {value!r}")
        return tuple(value)

    @field_validator("mesh_shape", mode="after")
    @classmethod
    def _check_mesh_shape_positive(cls, value: tuple[int, int]) -> tuple[int, int]:
        if value[0] < 1 or value[1] < 1:
            raise ValueError(f"each dimension must be at least 1, got {list(value)!r}")
        return value

    @field_validator("device_ids", mode="before")
    @classmethod
    def _check_device_ids_seq(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, NON_SEQ_ITERABLES) or not isinstance(value, Sequence):
            raise ValueError(f"must be a sequence of device indices, got {value!r}")
        return list(value)

    @field_validator("device_ids", mode="after")
    @classmethod
    def _check_device_ids_values(cls, value: Optional[list[int]]) -> Optional[list[int]]:
        if value is None:
            return None
        if any(idx < 0 for idx in value):
            raise ValueError(f"must contain non-negative device indices, got {value!r}")
        if len(set(value)) != len(value):
            raise ValueError(f"must not contain duplicates, got {value!r}")
        return value

    @model_validator(mode="after")
    def _check_mesh_consistency(self) -> "DeviceConfigBlock":
        total = self.mesh_shape[0] * self.mesh_shape[1]
        if self.device_ids is not None and len(self.device_ids) != total:
            raise ValueError(
                f"device_config.device_ids has {len(self.device_ids)} device(s), expected {total} "
                f"for mesh_shape {list(self.mesh_shape)}"
            )
        return self


@dataclass(frozen=True)
class RunSettings:
    """How long and how the run trains: what ``training_config`` says about it, and the strategy's validation at the
    start and end. ``max_steps`` and ``num_epochs`` each cap the run (None: no cap); it ends at whichever comes first.
    The LR schedule is train.py's: ``identity`` holds the optimizer's rate, ``warmup_linear`` warms up for
    ``warmup_steps`` (or ``warmup_ratio`` of the schedule), then decays linearly to ``min_lr_ratio`` of it at
    ``lr_schedule_steps`` (0: the run's last step)."""

    max_steps: Optional[int]
    num_epochs: Optional[int]
    gradient_accumulation_steps: int
    max_grad_norm: float  # 0: no clipping
    seed: int
    eval_interval: int  # 0: never
    eval_on_start: bool
    eval_on_end: bool
    scheduler_type: str
    warmup_steps: Optional[int]
    warmup_ratio: float
    min_lr_ratio: float
    lr_schedule_steps: int


def run_length(run: RunSettings, batches_per_epoch: int) -> int:
    """The run's steps: ``max_steps``, or ``num_epochs`` passes over *batches_per_epoch* batches at
    ``gradient_accumulation_steps`` a step (exact integer ceiling), whichever comes first."""
    return resolve_effective_max_steps(
        run.max_steps,
        run.num_epochs,
        epoch_units=(batches_per_epoch, run.gradient_accumulation_steps),
    )


def lr_lambda(run: RunSettings, total_steps: int) -> Callable[[int], float]:
    """The learning rate's factor at each 0-based step: shared schedule over *total_steps* (or ``lr_schedule_steps``)."""
    return build_lr_lambda(
        run.scheduler_type,
        total_steps,
        warmup_steps=run.warmup_steps,
        warmup_ratio=run.warmup_ratio,
        min_lr_ratio=run.min_lr_ratio,
        lr_schedule_steps=run.lr_schedule_steps,
    )


def check_optimizer(optimizer: Mapping[str, Any]) -> None:
    """Refuse an optimizer ``type`` ttml has no optimizer registered for (built-in or via
    ``ttml.optimizers.register_optimizer``), with no device. Its other keys are the optimizer's own and not checked."""
    import ttml

    kind = optimizer.get("type")
    if kind not in (registered := list(ttml.optimizers.registered_optimizer_types())):
        raise ValueError(
            f"training_config.optimizer.type {kind!r} is not an optimizer ttml has; it has {registered} "
            "(add one with ttml.optimizers.register_optimizer)"
        )


# ── Reading the shared blocks ──


def _check_top_level_keys(yaml_config: Mapping[str, Any]) -> None:
    if unknown := sorted(set(yaml_config) - _TOP_LEVEL_KEYS, key=str):
        raise ValueError(f"unknown top-level config key(s): {unknown}; expected subset of {sorted(_TOP_LEVEL_KEYS)}")


def _load_yaml_file(path: str) -> Any:
    """Load YAML from *path* with ``${VAR}`` expansion; reads absolute or existing paths without ``TT_METAL_RUNTIME_ROOT``."""
    expanded = os.path.expandvars(os.path.expanduser(path))
    if os.path.isabs(expanded) or os.path.exists(expanded):
        import yaml

        with open(expanded, encoding="utf-8") as handle:
            return yaml.safe_load(os.path.expandvars(handle.read()))
    from ttml.common.config import load_config

    return load_config(path)


def training_block(yaml_config: Mapping[str, Any]) -> dict:
    """The config's ``training_config`` block; ``ValueError`` when it has none."""
    block = yaml_config.get("training_config")
    if not isinstance(block, Mapping):
        raise ValueError("the config has no training_config block (see ttml.jobs.config)")
    return dict(block)


def run_settings_from_block(tc: TrainingConfigBlock, eval_on_start: bool, eval_on_end: bool) -> RunSettings:
    """Build :class:`RunSettings` from an already-validated :class:`TrainingConfigBlock`."""
    return RunSettings(
        max_steps=tc.max_steps or None,
        num_epochs=tc.num_epochs or None,
        gradient_accumulation_steps=tc.gradient_accumulation_steps,
        max_grad_norm=tc.clip_grad_norm_max_norm if tc.use_clip_grad_norm else 0.0,
        seed=tc.seed,
        eval_interval=tc.eval_every,
        eval_on_start=eval_on_start,
        eval_on_end=eval_on_end,
        scheduler_type=tc.scheduler_type,
        warmup_steps=tc.warmup_steps,
        warmup_ratio=tc.warmup_ratio,
        min_lr_ratio=tc.min_lr_ratio,
        lr_schedule_steps=tc.lr_schedule_steps,
    )


def read_precision(yaml_config: Mapping[str, Any]) -> Optional[dict]:
    """``training_config.precision``, checked once with ``validate_precision``, for the trainer to apply."""
    from ttml.common.utils import validate_precision

    precision = training_block(yaml_config).get("precision")
    try:
        validate_precision(precision)
    except (TypeError, RuntimeError, ValueError) as error:
        raise ValueError(str(error)) from None
    return dict(precision) if isinstance(precision, Mapping) else precision


@dataclass(frozen=True)
class TransformerSettings:
    """What ``transformer_config`` picks: the implementation (None: the checkpoint's own ``model_type``), the runner
    (None: the implementation's default), the sequence length, and optional TP ``embedding_placement``."""

    model_type: Optional[str]
    runner_type: Optional[str]
    max_sequence_length: int
    embedding_placement: Optional[str] = None


def read_transformer(yaml_config: Mapping[str, Any]) -> TransformerSettings:
    """``transformer_config``, inline (strict) or from the file ``training_config.model_config`` names (ignoring
    legacy from-scratch sizes because the architecture comes from the model's HuggingFace config)."""
    inline = yaml_config.get("transformer_config")
    path = training_block(yaml_config).get("model_config")
    if inline is not None and path is not None:
        raise ValueError("set transformer_config or training_config.model_config, not both")
    if path is not None:
        try:
            validate_non_empty_str(path, name="training_config.model_config")
        except (TypeError, ValueError):
            raise ValueError(f"training_config.model_config must be a file path, got {path!r}") from None
        loaded = _load_yaml_file(path)
        if not isinstance(loaded, Mapping):
            raise ValueError(f"{path} must contain a YAML mapping, got {type(loaded).__name__}")
        raw_block = loaded.get("transformer_config")
        if not isinstance(raw_block, Mapping):
            raise ValueError(f"{path} must contain a 'transformer_config' mapping")
        parsed = read_block(_ModelConfigFileBlock, raw_block, f"transformer_config of {path}")
    else:
        block = {} if inline is None else inline
        parsed = read_block(TransformerConfigBlock, block, "transformer_config")
    return TransformerSettings(
        parsed.model_type,
        parsed.runner_type,
        parsed.max_sequence_length,
        embedding_placement=parsed.embedding_placement,
    )


def _parse_multihost_entry(value: Any, where: str) -> bool:
    if isinstance(value, Mapping):
        mh_dict: Mapping[str, Any] = value
    elif isinstance(value, str) and value.strip():
        loaded = _load_yaml_file(value)
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, Mapping):
            raise ValueError(f"{where} file {value!r} must contain a YAML mapping, got {type(loaded).__name__}")
        raw_mh = loaded.get("multihost_config")
        if raw_mh is None:
            return False
        if not isinstance(raw_mh, Mapping):
            raise ValueError(f"{where} file {value!r} multihost_config must be a mapping, got {raw_mh!r}")
        mh_dict = raw_mh
    else:
        raise ValueError(f"{where} must be a mapping or file path, got {value!r}")
    if "enabled" in mh_dict and not isinstance(mh_dict["enabled"], bool):
        raise ValueError(f"{where}.enabled must be true or false, got {mh_dict['enabled']!r}")
    return bool(mh_dict.get("enabled", False))


def _multihost_enabled(yaml_config: Mapping[str, Any]) -> bool:
    top = yaml_config.get("multihost_config")
    if top is not None and _parse_multihost_entry(top, "multihost_config"):
        return True
    tc = yaml_config.get("training_config")
    mh = tc.get("multihost_config") if isinstance(tc, Mapping) else None
    if mh is not None and _parse_multihost_entry(mh, "training_config.multihost_config"):
        return True
    return False


def _multi_rank_active() -> bool:
    import ttnn

    if ttnn.distributed_context_is_initialized():
        return int(ttnn.distributed_context_get_size()) > 1
    if os.environ.get("TT_METAL_MPI_INIT") != "never":
        for var in ("OMPI_COMM_WORLD_SIZE", "PMIX_SIZE"):
            raw = os.environ.get(var)
            if raw is not None:
                stripped = raw.strip()
                if stripped.isascii() and stripped.isdigit() and int(stripped) > 1:
                    return True
    return False


def read_device(yaml_config: Mapping[str, Any]) -> Any:
    """``device_config``, validated with :class:`DeviceConfigBlock` and converted to ``ttml.common.config.DeviceConfig``:
    data parallel (``enable_ddp``), with tensor parallel (``enable_tp``) or not. Unsupported parallelisms are refused
    here before constructing C++ ``DeviceConfig`` or opening a device."""
    from ttml.common.config import DeviceConfig
    from ttml.common.utils import build_mesh

    raw_dc = yaml_config.get("device_config")
    parsed = read_block(DeviceConfigBlock, {} if raw_dc is None else raw_dc, "device_config")
    refused = {
        "device_config.enable_fsdp": parsed.enable_fsdp,
        "device_config.enable_cp": parsed.enable_cp or parsed.cp_sharding is not None or parsed.cp_reuse_forward_kv,
        "device_config.enable_sp": parsed.enable_sp,
        "device_config.moe_axis": parsed.moe_axis >= 0,
        "multihost_config": _multihost_enabled(yaml_config),
        "multi-rank distributed context": _multi_rank_active(),
    }
    if on := [key for key, value in refused.items() if value]:
        raise ValueError(f"ttml.jobs doesn't run {', '.join(on)} yet")

    total = parsed.mesh_shape[0] * parsed.mesh_shape[1]
    if total > 1 and not (parsed.enable_ddp or parsed.enable_tp):
        raise ValueError(
            f"device_config.mesh_shape {list(parsed.mesh_shape)} opens {total} devices with no parallelism enabled: "
            "set enable_ddp or enable_tp"
        )

    dc_dict: dict[str, Any] = {
        "mesh_shape": list(parsed.mesh_shape),
        "device_ids": parsed.device_ids,
        "enable_tp": parsed.enable_tp,
        "enable_ddp": parsed.enable_ddp,
        "moe_axis": parsed.moe_axis,
        "enable_fsdp": parsed.enable_fsdp,
        "enable_sp": parsed.enable_sp,
        "lazy_parameter_init": parsed.lazy_parameter_init,
        "fsdp_replicate_params": parsed.fsdp_replicate_params,
    }
    try:
        device = DeviceConfig({"device_config": dc_dict})
    except TypeError as error:
        raise ValueError(str(error)) from error
    build_mesh(device)
    return device


def read_config(yaml_config: Mapping[str, Any]) -> Any:
    """The settings of the run *yaml_config* describes, checked with no device. Its ``training_config`` selects a
    registered :class:`~ttml.jobs.strategies.JobStrategy` by its ``config_key`` (``sft_config`` is built in)."""
    from .strategies import strategy_config_keys, strategy_for_block

    if not isinstance(yaml_config, Mapping):
        raise ValueError(f"the config must be a mapping, got {yaml_config!r}")
    yaml_config = dict(yaml_config)
    _check_top_level_keys(yaml_config)
    block = training_block(yaml_config)
    if "grpo_config" in block and "grpo_config" not in strategy_config_keys():
        raise ValueError("ttml.jobs doesn't run GRPO yet: its examples run it (tt-train/sources/examples/grpo)")
    strategy = strategy_for_block(block)
    if strategy is not None:
        parsed = strategy.read_config(yaml_config)
        if getattr(parsed, "strategy", None) != strategy.name:
            raise ValueError(
                f"strategy {strategy.name!r}.read_config() must return settings with .strategy == {strategy.name!r}, "
                f"got {getattr(parsed, 'strategy', None)!r}"
            )
        return parsed
    raise ValueError(f"training_config has no strategy block: ttml.jobs runs {', '.join(strategy_config_keys())}")
