# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Supervised fine-tuning: ``ttml.trainers.SFTTrainer`` on prompt/response examples.

A config is SFT when its ``training_config`` has an ``sft_config`` block: what the shared blocks have no key for.

    training_config:
      ...                         # the shared keys (ttml.jobs.config)
      sft_config:
        model: {provider: hf, revision: null, options: {}}    # how training_config.model_source is found
        lora: {r: 8, alpha: 16, target_modules: [q_proj, v_proj]}   # unset: every weight trains
        data: {provider: sst2, options: {}, shuffle: true}
        loss: {type: my_loss, options: {}}                    # unset: the trainer's own loss
        eval_on_start: true       # validate before the first step
        eval_on_end: true         # and after the last
        checkpoint: {format: peft, save_last: true, resume_state: false, keep_last: 2}   # unset: no checkpoints

Unknown keys in it are refused. ``read_sft`` reads a config into ``SFTSettings``; ``build_trainer`` makes the trainer
from the built pieces, and ``TrainingJob`` calls both. ``loss.type`` names a loss ``register_loss`` registered;
without it the trainer's own loss trains: cross-entropy over the response tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Optional, Sequence

from pydantic import Field, ValidationError

from .._block import Block, NonEmptyStr, OptionalNonEmptyStr, StrictBool, StrictInt
from ..checkpoint import CheckpointSettings
from ..config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_SAVE_INTERVAL,
    RunSettings,
    _whole,
    lr_lambda,
    read_device,
    read_optimizer,
    read_precision,
    read_run,
    read_transformer,
    training_block,
)
from ..data import DataSettings
from ..model import LoraSettings, ModelSettings
from ..registry import Registry

if TYPE_CHECKING:
    from ..checkpoint import Checkpoints
    from ..data import Examples
    from ..device import MeshPlan
    from ..model import BuiltModel

BLOCK = "training_config.sft_config"


class ModelSource(Block):
    """``sft_config.model``: the model provider that finds ``training_config.model_source``, and its ``revision`` and
    ``options``."""

    provider: NonEmptyStr = "hf"
    revision: OptionalNonEmptyStr = None
    options: dict[str, Any] = Field(default_factory=dict)


class DataSource(Block):
    """``sft_config.data``: the dataset provider registered as ``provider``, given ``options``; ``shuffle`` the
    training examples each epoch."""

    provider: NonEmptyStr
    options: dict[str, Any] = Field(default_factory=dict)
    shuffle: StrictBool = True


class LossSettings(Block):
    """``sft_config.loss``: the loss registered as ``type``, given ``options``."""

    type: NonEmptyStr
    options: dict[str, Any] = Field(default_factory=dict)


class CheckpointFormat(Block):
    """``sft_config.checkpoint``: the format (``peft``, ``hf`` or ``tt``; see ``ttml.jobs.CheckpointSettings``),
    whether the last step saves too, whether each holds the dcp state a run resumes from, how many to keep, and the
    base model an adapter names."""

    format: Literal["peft", "hf", "tt"]
    save_last: StrictBool = True
    resume_state: StrictBool = False
    keep_last: Optional[StrictInt] = Field(default=None, gt=0)
    base_model_name_or_path: OptionalNonEmptyStr = None


class SFTBlock(Block):
    """``training_config.sft_config``, as written."""

    model: ModelSource = Field(default_factory=ModelSource)
    lora: Optional[LoraSettings] = None
    data: DataSource
    loss: Optional[LossSettings] = None
    eval_on_start: StrictBool = True
    eval_on_end: StrictBool = True
    checkpoint: Optional[CheckpointFormat] = None


@dataclass(frozen=True)
class SFTSettings:
    """An SFT run, as ``read_sft`` reads it from its config: what each component builds from."""

    model: ModelSettings
    device: Any  # ttml.common.config.DeviceConfig
    data: DataSettings
    optimizer: dict
    run: RunSettings
    checkpoint: Optional[CheckpointSettings]
    loss: Optional[LossSettings]
    precision: Optional[dict]


def _block(raw: Mapping[str, Any]) -> SFTBlock:
    """``sft_config`` checked field by field; errors name each field by its place in the config."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{BLOCK} must be a mapping, got {raw!r}")
    try:
        return SFTBlock.model_validate(dict(raw))
    except ValidationError as error:
        problems = [
            f"{BLOCK}.{'.'.join(str(part) for part in issue['loc'])}: {issue['msg']}" for issue in error.errors()
        ]
        raise ValueError("\n".join(problems)) from None


def read_sft(yaml_config: Mapping[str, Any]) -> SFTSettings:
    """The SFT run *yaml_config* describes, checked with no device: the shared blocks (``ttml.jobs.config``) and
    ``sft_config``."""
    yaml_config = dict(yaml_config)
    raw = training_block(yaml_config)
    block = _block(raw["sft_config"])
    source = raw.get("model_source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("training_config.model_source must name the model: a HuggingFace directory or hub id")

    raw_batch = raw.get("batch_size")
    batch_size = _whole(DEFAULT_BATCH_SIZE if raw_batch is None else raw_batch, "training_config.batch_size", 1)
    raw_val_batch = raw.get("validation_batch_size")
    default_val_batch = max(batch_size // 2, 1)
    validation_batch_size = _whole(
        default_val_batch if raw_val_batch is None else raw_val_batch,
        "training_config.validation_batch_size",
        1,
    )

    transformer = read_transformer(yaml_config)
    fmt = block.checkpoint.format if block.checkpoint is not None else None
    if fmt == "peft" and block.lora is None:
        raise ValueError(f"{BLOCK}.checkpoint.format 'peft' writes a LoRA adapter, so it needs {BLOCK}.lora")
    if fmt == "hf" and block.lora is not None:
        raise ValueError(
            f"{BLOCK}.checkpoint.format 'hf' writes a full model, and a LoRA run's adapters are not merged into it: "
            "use 'peft' for the adapter or 'tt' for the dcp state"
        )
    checkpoint = None
    if block.checkpoint is not None:
        checkpoint_dir = raw.get("checkpoint_dir", DEFAULT_CHECKPOINT_DIR)
        if not isinstance(checkpoint_dir, str) or not checkpoint_dir.strip():
            raise ValueError(f"training_config.checkpoint_dir must be a directory, got {checkpoint_dir!r}")
        raw_save = raw.get("model_save_interval")
        save_every = _whole(
            DEFAULT_SAVE_INTERVAL if raw_save is None else raw_save, "training_config.model_save_interval", 0
        )
        checkpoint = CheckpointSettings(
            output_dir=checkpoint_dir,
            format=block.checkpoint.format,
            every=save_every or None,
            save_last=block.checkpoint.save_last,
            resume_state=block.checkpoint.resume_state,
            keep_last=block.checkpoint.keep_last,
            base_model_name_or_path=block.checkpoint.base_model_name_or_path,
        )
    return SFTSettings(
        model=ModelSettings(
            provider=block.model.provider,
            name=source,
            max_sequence_length=transformer.max_sequence_length,
            revision=block.model.revision,
            options=dict(block.model.options),
            model_type=transformer.model_type,
            runner_type=transformer.runner_type,
            lora=block.lora,
            embedding_placement=transformer.embedding_placement,
        ),
        device=read_device(yaml_config),
        data=DataSettings(
            provider=block.data.provider,
            batch_size=batch_size,
            validation_batch_size=validation_batch_size,
            options=dict(block.data.options),
            shuffle=block.data.shuffle,
        ),
        optimizer=read_optimizer(yaml_config),
        run=read_run(yaml_config, block.eval_on_start, block.eval_on_end),
        checkpoint=checkpoint,
        loss=block.loss,
        precision=read_precision(yaml_config),
    )


@dataclass(frozen=True)
class LossContext:
    """What a loss factory gets besides its options."""

    model: Any  # the model being trained, on the device
    tokenizer: Any  # the model's tokenizer, or None
    config: SFTSettings


_LOSSES: Registry = Registry("loss", f"{BLOCK}.loss.type")


def register_loss(name: str, factory: Callable[[dict, LossContext], Callable]) -> None:
    """Make ``sft_config.loss: {type: <name>, options: {...}}`` train with ``factory(options, context)``, a callable
    ``(logits, batch) -> loss``: ``SFTTrainer``'s ``compute_loss_func``. The loss is a scalar ``ttml.autograd.Tensor``,
    and applying ``batch.loss_mask`` is up to it. The factory runs once the model is on the device; the name is looked
    up before a device opens."""
    _LOSSES.register(name, factory)


def loss_names() -> list[str]:
    return _LOSSES.names()


def check(config: SFTSettings) -> None:
    """The strategy's checks before a device opens: the loss is registered."""
    if config.loss is not None:
        _LOSSES.get(config.loss.type)


def _pad_token_id(tokenizer: Any) -> int:
    if tokenizer is None:
        return 0
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(tokenizer, "eos_token_id", None)
    if pad is None:
        return 0
    from ttml.common.utils import validate_int_arg

    pad_int = validate_int_arg(pad, "pad_token_id")
    if pad_int < 0:
        raise ValueError(f"tokenizer pad/eos token id must be non-negative, got {pad_int}")
    return pad_int


def build_trainer(
    config: SFTSettings,
    built: "BuiltModel",
    examples: "Examples",
    mesh: "MeshPlan",
    tokenizer: Any,
    total_steps: int,
    callbacks: Sequence[Any],
    checkpoints: Optional["Checkpoints"],
) -> Any:
    """The run's ``SFTTrainer``, on the open device: the data loaders, the optimizer and the precision it is applied
    with, the LR schedule, the loss, the validation and saving at the start and end of the run, and the checkpoints'
    saver and loader."""
    from ttml.datasets import InMemoryDataloader, sft_collate_fn
    from ttml.trainers import SFTConfig, SFTTrainer

    run, ckpt = config.run, config.checkpoint
    max_len = config.model.max_sequence_length
    pad_id = _pad_token_id(tokenizer)
    # One tile-aligned length for every batch: device attention needs it, and the programs compile once.
    collate = partial(
        sft_collate_fn, max_seq_len=max_len, pad_token_id=pad_id, mapper=mesh.batch_mapper(), pad_to=max_len
    )
    batch_size = config.data.batch_size
    train_loader = InMemoryDataloader(
        examples.train, collate, batch_size=batch_size, shuffle=config.data.shuffle, drop_last=True, seed=run.seed
    )
    val_loader = None
    if examples.validation:
        val_batch = config.data.validation_batch_size
        val_loader = InMemoryDataloader(
            examples.validation, partial(collate, batch_size=val_batch), batch_size=val_batch, drop_last=False
        )
    loss = None
    if config.loss is not None:
        context = LossContext(model=built.model, tokenizer=tokenizer, config=config)
        loss = _LOSSES.get(config.loss.type)(dict(config.loss.options), context)
    return SFTTrainer(
        built.model,
        train_loader,
        val_loader,
        SFTConfig(
            max_steps=total_steps,
            gradient_accumulation_steps=run.gradient_accumulation_steps,
            eval_interval=run.eval_interval if val_loader is not None else 0,
            save_interval=(ckpt.every or 0) if ckpt else 0,
            checkpoint_dir=ckpt.output_dir if ckpt else "checkpoints",
            max_grad_norm=run.max_grad_norm,
            disable_progress_bar=True,
            eval_on_start=run.eval_on_start,
            eval_on_end=run.eval_on_end,
            save_on_end=ckpt is not None and ckpt.save_last,
        ),
        # The trainer applies the precision (master weights' dtype) to the model, then creates the optimizer.
        optimizer=dict(config.optimizer),
        precision=config.precision,
        lr_lambda=lr_lambda(run, total_steps),
        callbacks=([checkpoints.losses] if checkpoints else []) + list(callbacks),
        compute_loss_func=loss,
        checkpoint_saver=checkpoints.save if checkpoints else None,
        checkpoint_loader=checkpoints.load if checkpoints else None,
    )
