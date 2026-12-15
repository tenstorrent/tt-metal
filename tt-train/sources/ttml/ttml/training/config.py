# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A run's config: the YAML ``train.py`` and the GRPO examples read, with the strategy's own block.

    training_config:              # read with ttml.common.config.TrainingConfig, and the keys train.py and GRPO read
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
      sft_config: {...}           # the strategy's own block (ttml.training.sft); unknown keys are refused
    transformer_config:           # or a file of it, training_config.model_config
      model_type: llama           # the registered implementation that builds the model; by default the checkpoint's
      runner_type: default        # memory_efficient: gradient checkpointing
      max_sequence_length: 64
    device_config: {mesh_shape: [1, 1], enable_ddp: false, enable_fsdp: false, enable_tp: false}

``training_config`` and ``device_config`` mean what they mean to every tool that reads them, defaults included:
``TrainingConfig`` and ``DeviceConfig`` read them. As in GRPO, the architecture comes from the model's HuggingFace
config: ``transformer_config`` only picks the implementation (``model_type``), the runner and the sequence length. A
strategy's block names what the run is: ``sft_config`` (supervised fine-tuning) is the only one so far.

``read_config`` reads a config into the run's settings with no device, checking every value it reads; the components
the settings name (a model provider, a dataset provider, an optimizer, a loss) are looked up after the plug-ins load,
still before a device opens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

# The training_config keys train.py's LR schedule reads, and the schedules ttml.training runs.
SCHEDULERS = ("identity", "warmup_linear")
RUNNERS = ("default", "memory_efficient")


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


def _whole(value: Any, field: str, minimum: int) -> int:
    """*value* as a whole number of at least *minimum*; ``ValueError`` naming *field* otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value or value < minimum:
        raise ValueError(f"{field} must be a whole number of at least {minimum}, got {value!r}")
    return int(value)


def _number(value: Any, field: str, minimum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < minimum:
        raise ValueError(f"{field} must be a number of at least {minimum}, got {value!r}")
    return float(value)


def training_block(yaml_config: Mapping[str, Any]) -> dict:
    """The config's ``training_config`` block; ``ValueError`` when it has none."""
    block = yaml_config.get("training_config")
    if not isinstance(block, Mapping):
        raise ValueError("the config has no training_config block (see ttml.training.config)")
    return dict(block)


def read_run(yaml_config: Mapping[str, Any], eval_on_start: bool, eval_on_end: bool) -> RunSettings:
    """``training_config``'s run length, accumulation, clipping, seed, validation interval and LR schedule."""
    from ttml.common.config import TrainingConfig

    raw = training_block(yaml_config)
    known = TrainingConfig(yaml_config)
    tc = "training_config"
    caps = {}
    for key in ("max_steps", "num_epochs"):
        value = raw.get(key)
        caps[key] = (_whole(value, f"{tc}.{key}", 0) or None) if value is not None else None  # 0: no cap
    if not any(caps.values()):
        raise ValueError(f"set {tc}.max_steps or {tc}.num_epochs: the run ends at whichever comes first")
    scheduler = raw.get("scheduler_type", "identity")
    if scheduler not in SCHEDULERS:
        raise ValueError(f"{tc}.scheduler_type {scheduler!r}: ttml.training runs {list(SCHEDULERS)}")
    warmup_steps = raw.get("warmup_steps")
    clip = raw.get("use_clip_grad_norm", False)
    if not isinstance(clip, bool):
        raise ValueError(f"{tc}.use_clip_grad_norm must be true or false, got {clip!r}")
    return RunSettings(
        max_steps=caps["max_steps"],
        num_epochs=caps["num_epochs"],
        gradient_accumulation_steps=_whole(known.gradient_accumulation_steps, f"{tc}.gradient_accumulation_steps", 1),
        max_grad_norm=_number(raw.get("clip_grad_norm_max_norm", 1.0), f"{tc}.clip_grad_norm_max_norm", 0.0)
        if clip
        else 0.0,
        seed=_whole(known.seed, f"{tc}.seed", 0),
        eval_interval=_whole(known.eval_every, f"{tc}.eval_every", 0),
        eval_on_start=eval_on_start,
        eval_on_end=eval_on_end,
        scheduler_type=scheduler,
        warmup_steps=None if warmup_steps is None else _whole(warmup_steps, f"{tc}.warmup_steps", 0),
        warmup_ratio=_number(raw.get("warmup_ratio", 0.1), f"{tc}.warmup_ratio", 0.0),
        min_lr_ratio=_number(raw.get("min_lr_ratio", 0.01), f"{tc}.min_lr_ratio", 0.0),
        lr_schedule_steps=_whole(raw.get("lr_schedule_steps", 0), f"{tc}.lr_schedule_steps", 0),
    )


def read_optimizer(yaml_config: Mapping[str, Any]) -> dict:
    """``training_config.optimizer``: the dict ``ttml.optimizers.create_optimizer`` takes, its ``type`` first."""
    optimizer = training_block(yaml_config).get("optimizer")
    if not isinstance(optimizer, Mapping) or not optimizer.get("type"):
        raise ValueError(
            "training_config.optimizer must name its type, then the optimizer's own keys: {type: AdamW, lr: 1.0e-4}"
        )
    return dict(optimizer)


def read_precision(yaml_config: Mapping[str, Any]) -> Optional[dict]:
    """``training_config.precision`` (``TrainingConfig`` checks it), for the trainer to apply."""
    from ttml.common.config import TrainingConfig

    return TrainingConfig(yaml_config).precision


@dataclass(frozen=True)
class TransformerSettings:
    """What ``transformer_config`` picks: the implementation (None: the checkpoint's own ``model_type``), the runner
    (None: the implementation's default) and the sequence length."""

    model_type: Optional[str]
    runner_type: Optional[str]
    max_sequence_length: int


def read_transformer(yaml_config: Mapping[str, Any]) -> TransformerSettings:
    """``transformer_config``, inline or from the file ``training_config.model_config`` names. Its other keys (the
    sizes of a from-scratch model) are not read: the architecture comes from the model's HuggingFace config."""
    from ttml.common.config import load_config

    inline = yaml_config.get("transformer_config")
    path = training_block(yaml_config).get("model_config")
    if inline is not None and path is not None:
        raise ValueError("set transformer_config or training_config.model_config, not both")
    if path is not None:
        block = load_config(path).get("transformer_config") or {}
        where = f"transformer_config of {path}"
    else:
        block = inline or {}
        where = "transformer_config"
    if not isinstance(block, Mapping):
        raise ValueError(f"{where} must be a mapping, got {block!r}")
    runner = block.get("runner_type")
    if runner is not None and runner not in RUNNERS:
        raise ValueError(f"{where}.runner_type {runner!r}: it is one of {list(RUNNERS)}")
    model_type = block.get("model_type")
    if model_type is not None and (not isinstance(model_type, str) or not model_type):
        raise ValueError(f"{where}.model_type must name a registered model type, got {model_type!r}")
    length = _whole(block.get("max_sequence_length", 128), f"{where}.max_sequence_length", 32)
    if length % 32:
        raise ValueError(
            f"{where}.max_sequence_length ({length}) must be a multiple of 32: every batch is padded to it, and device "
            "attention takes whole 32-token tiles"
        )
    return TransformerSettings(model_type, runner, length)


def _multihost_enabled(yaml_config: Mapping[str, Any]) -> bool:
    from ttml.common.config import MultiHostConfig

    tc = yaml_config.get("training_config")
    mh = tc.get("multihost_config") if isinstance(tc, Mapping) else None
    return MultiHostConfig(mh).enabled if mh is not None else False


def read_device(yaml_config: Mapping[str, Any]) -> Any:
    """``device_config``, read with ``ttml.common.config.DeviceConfig``: data parallel (``enable_ddp``), with tensor
    parallel (``enable_tp``) or not, or FSDP (``enable_fsdp``, with ``fsdp_replicate_params``). The parallelism
    ttml.training doesn't run yet is refused here, before a device opens: FSDP with tensor parallel has no test yet."""
    from ttml.common.config import DeviceConfig

    device = DeviceConfig(dict(yaml_config))
    refused = {
        "device_config.enable_ddp with enable_fsdp (HSDP)": device.enable_ddp and device.enable_fsdp,
        "device_config.enable_tp with enable_fsdp": device.enable_tp and device.enable_fsdp,
        "device_config.enable_cp": device.enable_cp,
        "device_config.enable_sp": device.enable_sp,
        "device_config.moe_axis": device.moe_axis >= 0,
        "training_config.multihost_config": _multihost_enabled(yaml_config),
    }
    if on := [key for key, value in refused.items() if value]:
        raise ValueError(f"ttml.training doesn't run {', '.join(on)} yet")
    shape = device.mesh_shape
    if not isinstance(shape, (list, tuple)) or len(shape) != 2:
        raise ValueError(f"device_config.mesh_shape must be two sizes, got {shape!r}")
    for size in shape:
        _whole(size, "device_config.mesh_shape", 1)
    return device


def read_config(yaml_config: Mapping[str, Any]) -> Any:
    """The settings of the run *yaml_config* describes, checked with no device. Its ``training_config`` names the
    strategy by its block: ``sft_config``."""
    yaml_config = dict(yaml_config)  # TrainingConfig and DeviceConfig read a dict
    block = training_block(yaml_config)
    if "sft_config" in block:
        from .sft import read_sft

        return read_sft(yaml_config)
    if "grpo_config" in block:
        raise ValueError("ttml.training doesn't run GRPO yet: its examples run it (tt-train/sources/examples/grpo)")
    raise ValueError("training_config has no strategy block: ttml.training runs sft_config (supervised fine-tuning)")
