# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Supervised fine-tuning strategy: ``ttml.trainers.SFTTrainer`` on prompt/response examples.

A config selects SFT when its ``training_config`` has an ``sft_config`` block:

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

Unknown keys in it are refused. ``SFTStrategy`` registers with :mod:`ttml.jobs.strategies` so :class:`TrainingJob`
orchestrates SFT through the generic strategy contract. :mod:`ttml.jobs.sft_data` holds the built-in SFT dataset
providers (``sst2``, ``alpaca``, ``custom``) and their prompt templates.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Optional, Sequence

from pydantic import Field

from .._block import Block, FiniteFloat, NonEmptyStr, OptionalNonEmptyStr, StrictBool, StrictInt, read_block
from .._registry import Registry
from ..checkpoint import (
    Checkpoints,
    CheckpointSettings,
    optimizer_identity,
    precision_identity,
    validate_checkpoint_format,
)
from ..config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_SAVE_INTERVAL,
    RunSettings,
    _whole,
    check_optimizer,
    lr_lambda,
    read_device,
    read_optimizer,
    read_precision,
    read_run,
    read_transformer,
    run_length,
    training_block,
)
from .. import sft_data  # noqa: F401 -- registers the sst2, alpaca and custom dataset providers
from ..data import DataSettings, build_dataset_provider, check_dataset_options, load_examples
from ..device import plan_mesh
from ..model import ModelSettings, build_model_provider, check_model_options
from . import PreparedRun, register_strategy

if TYPE_CHECKING:
    from ttml.modules import LoraConfig

    from ..data import Examples
    from ..device import MeshPlan
    from ..model import BuiltModel

logger = logging.getLogger(__name__)

BLOCK = "training_config.sft_config"


class _LoraBlock(Block):
    """YAML schema for ``sft_config.lora``; converted to :class:`ttml.modules.LoraConfig` in :func:`read_sft`."""

    r: StrictInt = Field(gt=0)
    alpha: FiniteFloat = Field(gt=0)
    dropout: FiniteFloat = Field(default=0.0, ge=0.0, lt=1.0)
    target_modules: list[NonEmptyStr] = Field(min_length=1)
    use_rslora: StrictBool = False


class ModelSource(Block):
    """``sft_config.model``: the model provider that builds the model, and its ``revision`` and ``options``."""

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
    whether the last step saves too, whether each holds the dcp state a run resumes from, which to keep (the newest
    ``keep_last``, and the ``keep_best`` best by ``best_metric``), and the base model an adapter names."""

    format: Literal["peft", "hf", "tt"]
    save_last: StrictBool = True
    resume_state: StrictBool = False
    keep_last: Optional[StrictInt] = Field(default=None, gt=0)
    keep_best: Optional[StrictInt] = Field(default=None, gt=0)
    # The trainer metric that ranks them (val_loss, or one a callback sets in trainer.metrics), and which way is better.
    best_metric: NonEmptyStr = "val_loss"
    best_mode: Literal["min", "max"] = "min"
    base_model_name_or_path: OptionalNonEmptyStr = None


class SFTBlock(Block):
    """``training_config.sft_config``, as written."""

    model: ModelSource = Field(default_factory=ModelSource)
    lora: Optional[_LoraBlock] = None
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
    strategy: str = "sft"


def _block(raw: Mapping[str, Any]) -> SFTBlock:
    """``sft_config`` checked field by field; errors name each field by its place in the config."""
    return read_block(SFTBlock, raw, BLOCK)


_SFT_TRAINING_KEYS = frozenset(
    {
        "model_source",
        "model_config",
        "multihost_config",
        "seed",
        "batch_size",
        "validation_batch_size",
        "max_steps",
        "num_epochs",
        "gradient_accumulation_steps",
        "eval_every",
        "model_save_interval",
        "checkpoint_dir",
        "optimizer",
        "precision",
        "use_clip_grad_norm",
        "clip_grad_norm_max_norm",
        "scheduler_type",
        "warmup_steps",
        "warmup_ratio",
        "min_lr_ratio",
        "lr_schedule_steps",
        "sft_config",
    }
)


def read_sft(yaml_config: Mapping[str, Any]) -> SFTSettings:
    """The SFT run *yaml_config* describes, checked with no device: the shared blocks (``ttml.jobs.config``) and
    ``sft_config``."""
    yaml_config = dict(yaml_config)
    raw = training_block(yaml_config)
    if unknown := sorted(set(raw) - _SFT_TRAINING_KEYS):
        raise ValueError(f"unknown training_config key(s): {unknown}; expected subset of {sorted(_SFT_TRAINING_KEYS)}")
    block = _block(raw["sft_config"])
    source = raw.get("model_source")
    if block.model.provider == "hf":
        if not isinstance(source, str) or not source.strip():
            raise ValueError("training_config.model_source must name the model: a HuggingFace directory or hub id")
    elif source is not None and (not isinstance(source, str) or not source.strip()):
        raise ValueError("training_config.model_source must be a non-empty string when provided")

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
    if block.checkpoint is not None:
        validate_checkpoint_format(
            block.checkpoint.format,
            has_lora=block.lora is not None,
            where=f"{BLOCK}.checkpoint",
            lora_where=f"{BLOCK}.lora",
        )
    device = read_device(yaml_config)
    if device.enable_fsdp and block.lora is not None:
        raise ValueError(
            f"LoRA under FSDP isn't supported yet: shard a full fine-tune (no {BLOCK}.lora), or train LoRA without "
            "device_config.enable_fsdp"
        )
    checkpoint = None
    if block.checkpoint is not None:
        raw_dir = raw.get("checkpoint_dir")
        checkpoint_dir = DEFAULT_CHECKPOINT_DIR if raw_dir is None else raw_dir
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
            keep_best=block.checkpoint.keep_best,
            best_metric=block.checkpoint.best_metric,
            best_mode=block.checkpoint.best_mode,
            base_model_name_or_path=block.checkpoint.base_model_name_or_path,
        )
    lora_cfg: Optional[LoraConfig] = None
    if block.lora is not None:
        from ttml.modules import LoraConfig

        lora_cfg = LoraConfig(
            rank=block.lora.r,
            alpha=block.lora.alpha,
            target_modules=list(block.lora.target_modules),
            use_rslora=block.lora.use_rslora,
            lora_dropout=block.lora.dropout,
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
            lora=lora_cfg,
            embedding_placement=transformer.embedding_placement,
        ),
        device=device,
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


def _lora_identity(lora: Optional[LoraConfig]) -> Optional[dict[str, Any]]:
    if lora is None:
        return None
    return {
        "r": lora.rank,
        "alpha": lora.alpha,
        "dropout": lora.lora_dropout,
        "target_modules": list(lora.target_modules),
        "use_rslora": lora.use_rslora,
    }


def sft_resume_identity(config: SFTSettings) -> dict[str, Any]:
    """What a run resuming an SFT DCP state must share with the run that saved it."""
    model, data = config.model, config.data
    return {
        "training_config": {
            "model_source": model.name,
            "seed": config.run.seed,
            "batch_size": data.batch_size,
            "gradient_accumulation_steps": config.run.gradient_accumulation_steps,
            "optimizer": optimizer_identity(config.optimizer),
            "precision": precision_identity(config.precision),
            "sft_config": {
                "model": {"provider": model.provider, "revision": model.revision, "options": dict(model.options)},
                "lora": _lora_identity(model.lora),
                "data": {"provider": data.provider, "options": dict(data.options), "shuffle": data.shuffle},
            },
        },
        "transformer_config": {"model_type": model.model_type, "max_sequence_length": model.max_sequence_length},
    }


@dataclass(frozen=True)
class LossContext:
    """What a loss factory gets besides its options."""

    model: Any  # the model being trained, on the device
    tokenizer: Any  # the model's tokenizer, or None
    config: Any  # the strategy's parsed settings


_LOSSES: Registry = Registry("loss", "loss.type")


def register_loss(name: str, factory: Callable[[dict, LossContext], Callable]) -> None:
    """Make ``loss: {type: <name>, options: {...}}`` train with ``factory(options, context)``, a callable
    ``(logits, batch) -> loss``: ``SFTTrainer``'s ``compute_loss_func``. The loss is a scalar ``ttml.autograd.Tensor``,
    and applying ``batch.loss_mask`` is up to it. The factory runs once the model is on the device; the name is looked
    up before a device opens."""
    _LOSSES.register(name, factory)


class _EmptyOptions(Block):
    """Built-in ``cross_entropy`` takes no options."""


def _builtin_cross_entropy(options: dict, context: LossContext) -> Callable:
    """Built-in masked cross-entropy matching ``SFTTrainer``'s default loss (TP placement-aware)."""
    import ttml

    def loss(logits, batch):
        per_token = ttml.parallel.cross_entropy_loss(logits, batch.labels, ttml.ops.ReduceType.NONE)
        return ttml.ops.unary.mean(ttml.ops.binary.mul(per_token, batch.loss_mask))

    return loss


_builtin_cross_entropy.Options = _EmptyOptions  # type: ignore[attr-defined]
register_loss("cross_entropy", _builtin_cross_entropy)


def loss_names() -> list[str]:
    return _LOSSES.names()


def check(config: SFTSettings) -> None:
    """The strategy's checks before a device opens: the loss is registered and its options match its schema."""
    if config.loss is not None:
        _LOSSES.validate_options(config.loss.type, config.loss.options, f"{BLOCK}.loss.options")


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
    if pad_int < 0 or pad_int > 2**32 - 1:
        raise ValueError(f"tokenizer pad/eos token id must be in [0, {2**32 - 1}], got {pad_int}")
    return pad_int


def build_trainer(
    config: SFTSettings,
    built: "BuiltModel",
    examples: "Examples",
    mesh: "MeshPlan",
    tokenizer: Any,
    total_steps: int,
    callbacks: Sequence[Any],
    checkpoints: Optional[Checkpoints],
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
        sft_collate_fn,
        max_seq_len=max_len,
        pad_token_id=pad_id,
        mapper=mesh.batch_mapper(),
        pad_to_max_seq_len=True,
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
        callbacks=list(callbacks),
        compute_loss_func=loss,
        checkpoint_saver=checkpoints.save if checkpoints else None,
        checkpoint_loader=checkpoints.load if checkpoints else None,
    )


class SFTStrategy:
    """Built-in ``sft`` :class:`~ttml.jobs.strategies.JobStrategy` backed by :class:`ttml.trainers.SFTTrainer`."""

    name = "sft"
    config_key = "sft_config"

    def read_config(self, yaml_config: Mapping[str, Any]) -> SFTSettings:
        return read_sft(yaml_config)

    def resume_identity(self, config: SFTSettings) -> dict[str, Any]:
        return sft_resume_identity(config)

    def prepare(self, config: SFTSettings, *, dataset: Any = None) -> PreparedRun:
        # Pure in-memory checks first so config/option typos fail before downloading checkpoints or loading data.
        mesh = plan_mesh(config.device)
        mesh.check_batch(config.data.batch_size, "training_config.batch_size")
        check_optimizer(config.optimizer)
        check(config)
        check_model_options(config.model, f"{BLOCK}.model.options")
        if dataset is None:
            check_dataset_options(config.data, f"{BLOCK}.data.options")

        # Resolve model, checkpoints, and data (still with no device open).
        model = build_model_provider(config.model, mesh)
        tokenizer = getattr(model, "tokenizer", None)
        checkpoints = (
            Checkpoints(
                config.checkpoint,
                self.resume_identity(config),
                model,
                lora=config.model.lora,
                revision=config.model.revision,
                provider_name=config.model.provider,
            )
            if config.checkpoint is not None
            else None
        )
        data_provider = (
            dataset
            if dataset is not None
            else build_dataset_provider(config.data, tokenizer, config.model.max_sequence_length)
        )
        if checkpoints is not None:
            from ..checkpoint import _read_dataset_metadata

            checkpoints.dataset = data_provider
            _read_dataset_metadata(data_provider)
        examples = load_examples(data_provider, config.data)
        if examples.validation:
            mesh.check_batch(
                config.data.validation_batch_size,
                "training_config.validation_batch_size (by default half of training_config.batch_size)",
            )
        elif config.run.eval_interval:
            logger.warning(
                "training_config.eval_every is %d, but the data has no validation examples: the run won't validate",
                config.run.eval_interval,
            )
        total_steps = run_length(config.run, examples.batches_per_epoch)
        resume_path = checkpoints.find_resume(total_steps) if checkpoints is not None else None
        if checkpoints is not None:
            checkpoints.check_ranking(config.run, bool(examples.validation), total_steps, resume_path=resume_path)
        return PreparedRun(
            strategy=self,
            config=config,
            seed=config.run.seed,
            mesh=mesh,
            model_provider=model,
            total_steps=total_steps,
            checkpoints=checkpoints,
            resume_path=resume_path,
            state=examples,
        )

    def build_trainer(self, prepared: PreparedRun, built: Optional["BuiltModel"], callbacks: Sequence[Any]) -> Any:
        return build_trainer(
            prepared.config,
            built,
            prepared.state,
            prepared.mesh,
            getattr(prepared.model_provider, "tokenizer", None),
            prepared.total_steps,
            callbacks,
            prepared.checkpoints,
        )


register_strategy(SFTStrategy())
