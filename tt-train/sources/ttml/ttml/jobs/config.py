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
      model_save_interval: 10     # save every that many steps; 0: never (sft_config.checkpoint.save_last saves the last)
      checkpoint_dir: runs/sst2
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
    device_config: {mesh_shape: [1, 1], enable_ddp: false, enable_fsdp: false, enable_tp: false}

``training_config`` and ``device_config`` mean what they mean to every tool that reads them, defaults included
(matching ``TrainingConfig`` and ``DeviceConfig``). As in GRPO, the architecture comes from the model's HuggingFace
config: ``transformer_config`` only picks the implementation (``model_type``), the runner, the TP embedding layout
and the sequence length. A strategy's block names what the run is: ``sft_config`` (supervised fine-tuning) is the
only one so far.

``read_config`` reads a config into the run's settings with no device, checking every value it reads; the components
the settings name (a model provider, a dataset provider, an optimizer, a loss) are looked up after the plug-ins load,
still before a device opens.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from ttml.common.utils import NON_SEQ_ITERABLES, validate_finite_float, validate_int_arg, validate_non_empty_str

# The training_config keys train.py's LR schedule reads, and the schedules ttml.jobs runs.
SCHEDULERS = ("identity", "warmup_linear")
RUNNERS = ("default", "memory_efficient")

_TOP_LEVEL_KEYS = frozenset({"training_config", "transformer_config", "device_config", "multihost_config"})
_DEVICE_CONFIG_KEYS = frozenset(
    {
        "mesh_shape",
        "device_ids",
        "enable_tp",
        "enable_ddp",
        "enable_cp",
        "cp_sharding",
        "cp_reuse_forward_kv",
        "moe_axis",
        "enable_fsdp",
        "enable_sp",
        "lazy_parameter_init",
        "fsdp_replicate_params",
    }
)
_DEVICE_BOOL_KEYS = (
    "enable_tp",
    "enable_ddp",
    "enable_cp",
    "cp_reuse_forward_kv",
    "enable_fsdp",
    "enable_sp",
    "lazy_parameter_init",
)

# Defaults matching ttml.common.config.TrainingConfig.
DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 64
DEFAULT_EVAL_EVERY = 200
DEFAULT_SAVE_INTERVAL = 0
DEFAULT_GRAD_ACCUM = 1
DEFAULT_CHECKPOINT_DIR = "checkpoints"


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
    """The run's steps, as ``train.py`` counts them: ``max_steps``, or ``num_epochs`` passes over *batches_per_epoch*
    batches at ``gradient_accumulation_steps`` a step, rounded up once over the whole run, whichever comes first."""
    caps = []
    if run.max_steps:
        caps.append(run.max_steps)
    if run.num_epochs:
        caps.append(max(1, math.ceil(run.num_epochs * batches_per_epoch / run.gradient_accumulation_steps)))
    return min(caps)


def lr_lambda(run: RunSettings, total_steps: int) -> Callable[[int], float]:
    """The learning rate's factor at each 0-based step: train.py's schedule over *total_steps* (or
    ``lr_schedule_steps``)."""
    if run.scheduler_type != "warmup_linear":
        return lambda _step: 1.0
    from ttml.common.config import SpeedrunSchedulerConfig
    from ttml.common.schedulers import SpeedrunScheduler

    horizon = run.lr_schedule_steps or total_steps
    warmup = round(horizon * run.warmup_ratio) if run.warmup_steps is None else run.warmup_steps
    return SpeedrunScheduler(
        SpeedrunSchedulerConfig(
            max_lr=1.0,
            min_lr=run.min_lr_ratio,
            warmup_steps=max(0, min(warmup, horizon)),
            hold_steps=0,
            total_steps=horizon,
        )
    ).lr_at


def check_optimizer(optimizer: Mapping[str, Any]) -> None:
    """Refuse an optimizer ``type`` ttml has no optimizer registered for (ttml's or a plug-in's), with no device.
    Its other keys are the optimizer's own and not checked."""
    import ttml

    kind = optimizer.get("type")
    if kind not in (registered := list(ttml.optimizers.registered_optimizer_types())):
        raise ValueError(
            f"training_config.optimizer.type {kind!r} is not an optimizer ttml has; it has {registered} "
            "(a plug-in adds one with ttml.optimizers.register_optimizer)"
        )


# ── Reading the shared blocks ──


def _whole(value: Any, field: str, minimum: int, *, maximum: Optional[int] = None) -> int:
    """*value* as an exact integer of at least *minimum* (and at most *maximum* when given); ``ValueError`` otherwise."""
    try:
        num = validate_int_arg(value, field)
    except TypeError:
        raise ValueError(f"{field} must be a whole number of at least {minimum}, got {value!r}") from None
    if num < minimum:
        raise ValueError(f"{field} must be a whole number of at least {minimum}, got {value!r}")
    if maximum is not None and num > maximum:
        raise ValueError(f"{field} must be at most {maximum}, got {value!r}")
    return num


def _number(
    value: Any, field: str, minimum: float, *, maximum: Optional[float] = None, exclusive_min: bool = False
) -> float:
    """*value* as a finite real number within bounds; ``ValueError`` naming *field* otherwise."""
    try:
        num = validate_finite_float(value, name=field)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a finite number, got {value!r}") from None
    if (exclusive_min and num <= minimum) or (not exclusive_min and num < minimum):
        op = "greater than" if exclusive_min else "of at least"
        raise ValueError(f"{field} must be a finite number {op} {minimum}, got {value!r}")
    if maximum is not None and num > maximum:
        raise ValueError(f"{field} must be at most {maximum}, got {value!r}")
    return num


def _check_top_level_keys(yaml_config: Mapping[str, Any]) -> None:
    if unknown := sorted(set(yaml_config) - _TOP_LEVEL_KEYS):
        raise ValueError(f"unknown top-level config key(s): {unknown}; expected subset of {sorted(_TOP_LEVEL_KEYS)}")


def _get_or(mapping: Mapping[str, Any], key: str, default: Any) -> Any:
    """``mapping[key]`` when present and not ``None``, otherwise *default*."""
    value = mapping.get(key)
    return default if value is None else value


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


def read_run(yaml_config: Mapping[str, Any], eval_on_start: bool, eval_on_end: bool) -> RunSettings:
    """``training_config``'s run length, accumulation, clipping, seed, validation interval and LR schedule."""
    raw = training_block(yaml_config)
    tc = "training_config"
    caps = {}
    for key in ("max_steps", "num_epochs"):
        value = raw.get(key)
        caps[key] = (_whole(value, f"{tc}.{key}", 0) or None) if value is not None else None  # 0: no cap
    if not any(caps.values()):
        raise ValueError(f"set {tc}.max_steps or {tc}.num_epochs: the run ends at whichever comes first")
    scheduler = _get_or(raw, "scheduler_type", "identity")
    if scheduler not in SCHEDULERS:
        raise ValueError(f"{tc}.scheduler_type {scheduler!r}: ttml.jobs runs {list(SCHEDULERS)}")
    warmup_steps = raw.get("warmup_steps")
    clip = _get_or(raw, "use_clip_grad_norm", False)
    if not isinstance(clip, bool):
        raise ValueError(f"{tc}.use_clip_grad_norm must be true or false, got {clip!r}")

    return RunSettings(
        max_steps=caps["max_steps"],
        num_epochs=caps["num_epochs"],
        gradient_accumulation_steps=_whole(
            _get_or(raw, "gradient_accumulation_steps", DEFAULT_GRAD_ACCUM),
            f"{tc}.gradient_accumulation_steps",
            1,
        ),
        max_grad_norm=_number(
            _get_or(raw, "clip_grad_norm_max_norm", 1.0), f"{tc}.clip_grad_norm_max_norm", 0.0, exclusive_min=True
        )
        if clip
        else 0.0,
        seed=_whole(_get_or(raw, "seed", DEFAULT_SEED), f"{tc}.seed", 0, maximum=2**32 - 1),
        eval_interval=_whole(_get_or(raw, "eval_every", DEFAULT_EVAL_EVERY), f"{tc}.eval_every", 0),
        eval_on_start=eval_on_start,
        eval_on_end=eval_on_end,
        scheduler_type=scheduler,
        warmup_steps=None if warmup_steps is None else _whole(warmup_steps, f"{tc}.warmup_steps", 0),
        warmup_ratio=_number(_get_or(raw, "warmup_ratio", 0.1), f"{tc}.warmup_ratio", 0.0, maximum=1.0),
        min_lr_ratio=_number(_get_or(raw, "min_lr_ratio", 0.01), f"{tc}.min_lr_ratio", 0.0, maximum=1.0),
        lr_schedule_steps=_whole(_get_or(raw, "lr_schedule_steps", 0), f"{tc}.lr_schedule_steps", 0),
    )


def read_optimizer(yaml_config: Mapping[str, Any]) -> dict:
    """``training_config.optimizer``: the dict ``ttml.optimizers.create_optimizer`` takes, its ``type`` first."""
    optimizer = training_block(yaml_config).get("optimizer")
    if (
        not isinstance(optimizer, Mapping)
        or not isinstance(optimizer.get("type"), str)
        or not optimizer["type"].strip()
    ):
        raise ValueError(
            "training_config.optimizer must name its type, then the optimizer's own keys: {type: AdamW, lr: 1.0e-4}"
        )
    return dict(optimizer)


def read_precision(yaml_config: Mapping[str, Any]) -> Optional[dict]:
    """``training_config.precision``, checked once with ``validate_precision``, for the trainer to apply."""
    from ttml.common.utils import validate_precision

    precision = training_block(yaml_config).get("precision")
    validate_precision(precision)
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
    """``transformer_config``, inline or from the file ``training_config.model_config`` names. Its other keys (the
    sizes of a from-scratch model) are not read: the architecture comes from the model's HuggingFace config."""
    from ttml.models import EmbeddingPlacement

    inline = yaml_config.get("transformer_config")
    path = training_block(yaml_config).get("model_config")
    if inline is not None and path is not None:
        raise ValueError("set transformer_config or training_config.model_config, not both")
    if path is not None:
        try:
            validate_non_empty_str(path, name="training_config.model_config")
        except (TypeError, ValueError):
            raise ValueError(f"training_config.model_config must be a file path, got {path!r}") from None
        loaded = _load_yaml_file(path) or {}
        if not isinstance(loaded, Mapping):
            raise ValueError(f"{path} must contain a YAML mapping, got {type(loaded).__name__}")
        raw_block = loaded.get("transformer_config")
        block = {} if raw_block is None else raw_block
        where = f"transformer_config of {path}"
    else:
        block = {} if inline is None else inline
        where = "transformer_config"
    if not isinstance(block, Mapping):
        raise ValueError(f"{where} must be a mapping, got {block!r}")
    runner = block.get("runner_type")
    if runner is not None and runner not in RUNNERS:
        raise ValueError(f"{where}.runner_type {runner!r}: it is one of {list(RUNNERS)}")
    model_type = block.get("model_type")
    if model_type is not None:
        try:
            validate_non_empty_str(model_type, name=f"{where}.model_type")
        except (TypeError, ValueError):
            raise ValueError(f"{where}.model_type must name a supported model type, got {model_type!r}") from None
    placement = block.get("embedding_placement")
    if placement is not None:
        if not isinstance(placement, str) or not placement.strip():
            raise ValueError(f"{where}.embedding_placement must be a placement name, got {placement!r}")
        placement = EmbeddingPlacement.from_string(placement).value
    length = _whole(_get_or(block, "max_sequence_length", 128), f"{where}.max_sequence_length", 32)
    if length % 32:
        raise ValueError(
            f"{where}.max_sequence_length ({length}) must be a multiple of 32: every batch is padded to it, and device "
            "attention takes whole 32-token tiles"
        )
    return TransformerSettings(model_type, runner, length, embedding_placement=placement)


def _parse_multihost_entry(value: Any, where: str) -> bool:
    if isinstance(value, Mapping):
        mh_dict: Mapping[str, Any] = value
    elif isinstance(value, str) and value.strip():
        loaded = _load_yaml_file(value) or {}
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


def read_device(yaml_config: Mapping[str, Any], *, _check_runtime_env: bool = True) -> Any:
    """``device_config``, read with ``ttml.common.config.DeviceConfig``: data parallel (``enable_ddp``), with tensor
    parallel (``enable_tp``) or not, or FSDP (``enable_fsdp``, with ``fsdp_replicate_params``). The parallelism
    ``ttml.jobs`` doesn't run yet is refused here, before a device opens: FSDP with tensor parallel has no test yet."""
    from ttml.common.config import DeviceConfig
    from ttml.common.utils import build_mesh

    raw_dc = yaml_config.get("device_config")
    if raw_dc is None:
        dc: dict[str, Any] = {}
    elif isinstance(raw_dc, Mapping):
        dc = dict(raw_dc)
    else:
        raise ValueError(f"device_config must be a mapping, got {raw_dc!r}")
    if unknown := sorted(set(dc) - _DEVICE_CONFIG_KEYS):
        raise ValueError(f"unknown device_config key(s): {unknown}; expected subset of {sorted(_DEVICE_CONFIG_KEYS)}")
    for key in _DEVICE_BOOL_KEYS:
        if key in dc and not isinstance(dc[key], bool):
            raise ValueError(f"device_config.{key} must be true or false, got {dc[key]!r}")
    if "moe_axis" in dc:
        if dc["moe_axis"] is None:
            dc["moe_axis"] = -1
        else:
            _whole(dc["moe_axis"], "device_config.moe_axis", -1)

    try:
        device = DeviceConfig({"device_config": dc})
    except TypeError as error:
        raise ValueError(str(error)) from error
    refused = {
        "device_config.enable_ddp with enable_fsdp (HSDP)": device.enable_ddp and device.enable_fsdp,
        "device_config.enable_tp with enable_fsdp": device.enable_tp and device.enable_fsdp,
        "device_config.enable_cp": device.enable_cp,
        "device_config.enable_sp": device.enable_sp,
        "device_config.moe_axis": device.moe_axis >= 0,
        "multihost_config": _multihost_enabled(yaml_config),
        "multi-rank distributed context": _check_runtime_env and _multi_rank_active(),
    }
    if on := [key for key, value in refused.items() if value]:
        raise ValueError(f"ttml.jobs doesn't run {', '.join(on)} yet")
    shape = device.mesh_shape
    if not isinstance(shape, (list, tuple)) or len(shape) != 2:
        raise ValueError(f"device_config.mesh_shape must be two sizes, got {shape!r}")
    dims = [_whole(size, "device_config.mesh_shape", 1) for size in shape]
    device.mesh_shape = dims
    total = dims[0] * dims[1]
    if total > 1 and not (device.enable_ddp or device.enable_tp or device.enable_fsdp):
        raise ValueError(
            f"device_config.mesh_shape {dims} opens {total} devices with no parallelism enabled: "
            "set enable_ddp, enable_fsdp or enable_tp"
        )
    if device.device_ids is not None:
        if isinstance(device.device_ids, NON_SEQ_ITERABLES) or not isinstance(device.device_ids, Sequence):
            raise ValueError(
                f"device_config.device_ids must be a sequence of device indices, got {device.device_ids!r}"
            )
        ids = [_whole(idx, "device_config.device_ids", 0) for idx in device.device_ids]
        if len(set(ids)) != len(ids):
            raise ValueError(f"device_config.device_ids must not contain duplicates, got {ids!r}")
        if ids and len(ids) != total:
            raise ValueError(
                f"device_config.device_ids has {len(ids)} device(s), expected {total} for mesh_shape {dims}"
            )
        device.device_ids = ids
    build_mesh(device)
    return device


def read_config(yaml_config: Mapping[str, Any], *, _load_plugins: bool = True) -> Any:
    """The settings of the run *yaml_config* describes, checked with no device. Its ``training_config`` selects a
    registered :class:`~ttml.jobs.strategies.JobStrategy` by its ``config_key`` (``sft_config`` is built in). Plug-ins
    are loaded once before dispatching so plug-in strategies work in standalone calls."""
    from .plugins import load_plugins
    from .strategies import strategy_config_keys, strategy_for_block

    if not isinstance(yaml_config, Mapping):
        raise ValueError(f"the config must be a mapping, got {yaml_config!r}")
    yaml_config = dict(yaml_config)
    _check_top_level_keys(yaml_config)
    block = training_block(yaml_config)
    if block and _load_plugins:
        load_plugins()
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
