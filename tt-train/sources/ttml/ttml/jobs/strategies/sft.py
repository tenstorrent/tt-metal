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
        data: {provider: <registered>, options: {}, shuffle: true}  # or pass TrainingJob(dataset=InMemoryProvider(...))
        loss: {type: cross_entropy, options: {}}              # unset: SFTTrainer's default loss
        eval_on_start: true       # validate before the first step
        eval_on_end: true         # and after the last

Unknown keys in it are refused. ``SFTStrategy`` registers with :mod:`ttml.jobs.strategies` so :class:`TrainingJob`
orchestrates SFT through the generic strategy contract. :mod:`ttml.jobs.sft_data` holds the built-in SFT dataset
providers (``sst2``, ``alpaca``, ``custom``) and their prompt templates.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence

import numpy as np
from pydantic import Field, field_validator

from ttml.common.utils import NON_SEQ_ITERABLES, UINT32_MAX

from .._block import (
    Block,
    EmptyOptions,
    FiniteFloat,
    NonEmptyStr,
    OptionalNonEmptyStr,
    StrictBool,
    StrictInt,
    read_block,
)
from .._registry import Registry
from ..checkpoint import (
    CheckpointFormat,
    Checkpoints,
    CheckpointSettings,
    optimizer_identity,
    precision_identity,
    validate_checkpoint_format,
)
from ..config import (
    RunSettings,
    TrainingConfigBlock,
    _check_finite_extra,
    check_optimizer,
    lr_lambda,
    read_device,
    read_transformer,
    run_length,
    run_settings_from_block,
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

    @field_validator("target_modules", mode="before")
    @classmethod
    def _reject_non_sequence(cls, value: Any) -> Any:
        if isinstance(value, NON_SEQ_ITERABLES) or not isinstance(value, Sequence):
            raise ValueError(f"must be a sequence of projection names, got {value!r}")
        return list(value)


class ModelSource(Block):
    """``sft_config.model``: the model provider that builds the model, and its ``revision`` and ``options``."""

    provider: NonEmptyStr = "hf"
    revision: OptionalNonEmptyStr = None
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("options")
    @classmethod
    def _check_options_finite(cls, value: dict[str, Any]) -> dict[str, Any]:
        _check_finite_extra(value, "options")
        return value


class DataSource(Block):
    """``sft_config.data``: the dataset provider registered as ``provider``, given ``options``; ``shuffle`` the
    training examples each epoch."""

    provider: NonEmptyStr
    options: dict[str, Any] = Field(default_factory=dict)
    shuffle: StrictBool = True

    @field_validator("options")
    @classmethod
    def _check_options_finite(cls, value: dict[str, Any]) -> dict[str, Any]:
        _check_finite_extra(value, "options")
        return value


class LossSettings(Block):
    """``sft_config.loss``: the loss registered as ``type``, given ``options``."""

    type: NonEmptyStr
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("options")
    @classmethod
    def _check_options_finite(cls, value: dict[str, Any]) -> dict[str, Any]:
        _check_finite_extra(value, "options")
        return value


class SFTBlock(Block):
    """``training_config.sft_config``, as written."""

    model: ModelSource = Field(default_factory=ModelSource)
    lora: Optional[_LoraBlock] = None
    data: DataSource
    loss: Optional[LossSettings] = None
    eval_on_start: StrictBool = True
    eval_on_end: StrictBool = True
    checkpoint: Optional[CheckpointFormat] = None


class SFTTrainingBlock(TrainingConfigBlock):
    """Full ``training_config`` schema for SFT jobs (shared keys plus ``sft_config``)."""

    sft_config: SFTBlock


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


def read_sft(yaml_config: Mapping[str, Any], *, check_dataset: bool = True) -> SFTSettings:
    """The SFT run *yaml_config* describes, fully validated with no I/O and no device: the shared blocks
    (``ttml.jobs.config``), ``sft_config``, mesh batch divisibility, optimizer, loss, model options, and dataset
    options (unless *check_dataset* is ``False`` for an injected ``TrainingJob(dataset=...)``)."""
    yaml_config = dict(yaml_config)
    tc = read_block(SFTTrainingBlock, training_block(yaml_config), "training_config")
    block = tc.sft_config
    if block.model.provider == "hf" and tc.model_source is None:
        raise ValueError("training_config.model_source must name the model: a HuggingFace directory or hub id")

    validation_batch_size = tc.validation_batch_size if tc.validation_batch_size is not None else tc.batch_size
    transformer = read_transformer(yaml_config)

    checkpoint: Optional[CheckpointSettings] = None
    if block.checkpoint is None and tc.model_save_interval > 0:
        raise ValueError(
            f"training_config.model_save_interval is {tc.model_save_interval}, but {BLOCK}.checkpoint is not set; "
            f"set {BLOCK}.checkpoint (with format 'peft', 'hf', or 'tt') or set model_save_interval: 0"
        )
    if block.checkpoint is not None:
        validate_checkpoint_format(
            block.checkpoint.format,
            has_lora=block.lora is not None,
            where=f"{BLOCK}.checkpoint",
            lora_where=f"{BLOCK}.lora",
        )
        checkpoint = read_block(
            CheckpointSettings,
            {**block.checkpoint.model_dump(), "output_dir": tc.checkpoint_dir, "every": tc.model_save_interval or None},
            f"{BLOCK}.checkpoint",
        )

    device = read_device(yaml_config)
    if device.enable_fsdp and block.lora is not None:
        raise ValueError(
            f"LoRA under FSDP isn't supported yet: shard a full fine-tune (no {BLOCK}.lora), or train LoRA without "
            "device_config.enable_fsdp"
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
    settings = SFTSettings(
        model=ModelSettings(
            provider=block.model.provider,
            name=tc.model_source,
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
            batch_size=tc.batch_size,
            validation_batch_size=validation_batch_size,
            options=dict(block.data.options),
            shuffle=block.data.shuffle,
        ),
        optimizer=tc.optimizer.model_dump(),
        run=run_settings_from_block(tc, block.eval_on_start, block.eval_on_end),
        checkpoint=checkpoint,
        loss=block.loss,
        precision=dict(tc.precision) if tc.precision is not None else None,
    )
    validate_sft(settings, check_dataset=check_dataset)
    return settings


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


def _hash_examples(examples: "Examples") -> str:
    """Deterministic SHA-256 digest of in-memory training/validation examples (for ``TrainingJob(dataset=...)``)."""
    digest = hashlib.sha256()
    for split_name, split in (("train", examples.train), ("val", examples.validation)):
        digest.update(split_name.encode("ascii"))
        if split is None:
            digest.update(b"\x00")
            continue
        n = len(split)
        digest.update(n.to_bytes(8, "little"))
        for idx in range(n):
            ex = split[idx]
            ids = np.asarray(ex["input_ids"], dtype=np.int64)
            lbs = np.asarray(ex["labels"], dtype=np.int64)
            digest.update(ids.size.to_bytes(8, "little"))
            digest.update(ids.tobytes())
            digest.update(lbs.tobytes())
    return digest.hexdigest()


def sft_run_config(config: SFTSettings) -> dict[str, Any]:
    """Non-identity SFT run settings recorded in the checkpoint header so resume can log what changed."""
    run = config.run
    return {
        "max_steps": run.max_steps,
        "num_epochs": run.num_epochs,
        "max_grad_norm": run.max_grad_norm,
        "eval_interval": run.eval_interval,
        "eval_on_start": run.eval_on_start,
        "eval_on_end": run.eval_on_end,
        "scheduler_type": run.scheduler_type,
        "warmup_steps": run.warmup_steps,
        "warmup_ratio": run.warmup_ratio,
        "min_lr_ratio": run.min_lr_ratio,
        "lr_schedule_steps": run.lr_schedule_steps,
        "validation_batch_size": config.data.validation_batch_size,
        "optimizer": dict(config.optimizer),
        "loss": {"type": config.loss.type, "options": dict(config.loss.options)} if config.loss is not None else None,
        "model_save_interval": config.checkpoint.every if config.checkpoint is not None else 0,
        "checkpoint_format": config.checkpoint.format if config.checkpoint is not None else None,
    }


JOB_HEADER_SCHEMA_VERSION = 1


def sft_resume_identity(config: SFTSettings, *, examples: Optional["Examples"] = None) -> dict[str, Any]:
    """What a run resuming an SFT DCP state must share with the run that saved it.

    Keyed by canonical component concepts with an explicit ``schema_version`` (independent of the transitional
    ``training_config`` / ``sft_config`` YAML layout).
    """
    model, data = config.model, config.data
    data_id: dict[str, Any] = {"provider": data.provider, "options": dict(data.options), "shuffle": data.shuffle}
    if examples is not None:
        data_id["examples_sha256"] = _hash_examples(examples)
    return {
        "schema_version": JOB_HEADER_SCHEMA_VERSION,
        "strategy": config.strategy,
        "model": {
            "source": model.name,
            "provider": model.provider,
            "revision": model.revision,
            "options": dict(model.options),
            "model_type": model.model_type,
            "max_sequence_length": model.max_sequence_length,
        },
        "lora": _lora_identity(model.lora),
        "data": data_id,
        "optimizer": optimizer_identity(config.optimizer),
        "precision": precision_identity(config.precision),
        "run": {
            "seed": config.run.seed,
            "batch_size": data.batch_size,
            "gradient_accumulation_steps": config.run.gradient_accumulation_steps,
        },
    }


_LOSSES: Registry = Registry("loss", "loss.type")
_TRAINER_DEFAULT_LOSS = object()


def register_loss(name: str, factory: Callable[[Any], Callable]) -> None:
    """Provisional (see #71311): make ``loss: {type: <name>, options: {...}}`` train with ``factory(options)``,
    where *options* is the parsed ``factory.Options`` block and the return value is ``SFTTrainer``'s
    ``compute_loss_func`` ``(logits, batch) -> loss``."""
    _LOSSES.register(name, factory)


def _builtin_cross_entropy(options: EmptyOptions) -> Any:
    """Select ``SFTTrainer``'s own default masked cross-entropy loss (no duplicate implementation)."""
    return _TRAINER_DEFAULT_LOSS


_builtin_cross_entropy.Options = EmptyOptions  # type: ignore[attr-defined]
register_loss("cross_entropy", _builtin_cross_entropy)


def loss_names() -> list[str]:
    return _LOSSES.names()


def check(config: SFTSettings) -> None:
    """The strategy's checks before a device opens: the loss is registered and its options match its schema."""
    if config.loss is not None:
        _LOSSES.validate_options(config.loss.type, config.loss.options, f"{BLOCK}.loss.options")


def validate_sft(config: SFTSettings, *, check_dataset: bool = True) -> "MeshPlan":
    """Pure in-memory, zero-I/O, zero-device checks on a parsed :class:`SFTSettings`."""
    mesh = plan_mesh(config.device)
    mesh.check_batch(config.data.batch_size, "training_config.batch_size")
    mesh.check_batch(
        config.data.validation_batch_size,
        "training_config.validation_batch_size (defaults to training_config.batch_size)",
    )
    check_optimizer(config.optimizer)
    check(config)
    check_model_options(config.model, f"{BLOCK}.model.options")
    if config.model.provider == "hf" and config.model.embedding_placement is not None:
        from ..model import _validate_placement

        _validate_placement(config.model.embedding_placement, config.model.model_type, mesh)
    if check_dataset:
        check_dataset_options(config.data, f"{BLOCK}.data.options")
    return mesh


def _pad_token_id(tokenizer: Any, *, vocab_size: Optional[int] = None) -> int:
    if tokenizer is None:
        return 0
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(tokenizer, "eos_token_id", None)
    if pad is None:
        return 0
    from ttml.common.utils import validate_int_arg, validate_positive_int

    pad_int = validate_int_arg(pad, "pad_token_id")
    upper = (
        min(UINT32_MAX, validate_positive_int(vocab_size, what="vocab_size") - 1)
        if vocab_size is not None
        else UINT32_MAX
    )
    if pad_int < 0 or pad_int > upper:
        raise ValueError(f"tokenizer pad/eos token id must be in [0, {upper}], got {pad_int}")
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
    *,
    vocab_size: Optional[int] = None,
) -> Any:
    """The run's ``SFTTrainer``, on the open device: the data loaders, the optimizer and the precision it is applied
    with, the LR schedule, the loss, validation at the start and end of the run, saving on interval and at the end, and
    the checkpoints' saver and loader."""
    from ttml.datasets import InMemoryDataloader, sft_collate_fn
    from ttml.trainers import SFTConfig, SFTTrainer

    run, ckpt = config.run, config.checkpoint
    max_len = config.model.max_sequence_length
    pad_id = _pad_token_id(tokenizer, vocab_size=vocab_size)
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
    if examples.validation is not None and len(examples.validation) > 0:
        val_batch = config.data.validation_batch_size
        val_loader = InMemoryDataloader(
            examples.validation, partial(collate, batch_size=val_batch), batch_size=val_batch, drop_last=False
        )
    loss = None
    if config.loss is not None:
        parsed_loss_options = _LOSSES.validate_options(config.loss.type, config.loss.options, f"{BLOCK}.loss.options")
        loss = _LOSSES.get(config.loss.type)(parsed_loss_options)
        if loss is _TRAINER_DEFAULT_LOSS:
            loss = None
        elif not callable(loss):
            raise TypeError(f"loss factory {config.loss.type!r} must return a callable, got {type(loss).__name__}")
    return SFTTrainer(
        built.model,
        train_loader,
        val_loader,
        SFTConfig(
            max_steps=total_steps,
            gradient_accumulation_steps=run.gradient_accumulation_steps,
            eval_interval=run.eval_interval if val_loader is not None else 0,
            save_interval=(ckpt.every or 0) if ckpt else 0,
            checkpoint_dir=str(checkpoints.output_dir) if checkpoints else "checkpoints",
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

    def read_config(self, yaml_config: Mapping[str, Any], *, has_dataset: bool = False) -> SFTSettings:
        return read_sft(yaml_config, check_dataset=not has_dataset)

    def resume_identity(self, config: SFTSettings) -> dict[str, Any]:
        return sft_resume_identity(config)

    def prepare(self, config: SFTSettings, *, dataset: Any = None) -> PreparedRun:
        # Pure in-memory checks (also run by read_config(); repeated here for direct prepare() callers).
        mesh = validate_sft(config, check_dataset=dataset is None)

        # Resolve model, checkpoints, and data (still with no device open).
        model = build_model_provider(config.model, mesh)
        tokenizer = getattr(model, "tokenizer", None)
        vocab_size = getattr(model, "vocab_size", None)
        _pad_token_id(tokenizer, vocab_size=vocab_size)
        run_cfg = sft_run_config(config)
        checkpoints: Optional[Checkpoints] = None
        resume_path: Optional[str] = None
        if config.checkpoint is not None and dataset is None:
            checkpoints = Checkpoints(
                config.checkpoint,
                self.resume_identity(config),
                model,
                lora=config.model.lora,
                revision=config.model.revision,
                provider_name=config.model.provider,
                run_config=run_cfg,
            )
            # Validate any existing local resume state before loading/tokenizing the dataset.
            resume_path = checkpoints.find_resume()
        data_provider = (
            dataset
            if dataset is not None
            else build_dataset_provider(config.data, tokenizer, config.model.max_sequence_length)
        )
        # Re-check after building the dataset provider in case it mutated tokenizer.pad_token_id.
        _pad_token_id(tokenizer, vocab_size=vocab_size)
        if config.checkpoint is not None:
            from ..checkpoint import _read_dataset_metadata

            _read_dataset_metadata(data_provider)
            if checkpoints is not None:
                checkpoints.dataset = data_provider
        examples = load_examples(
            data_provider,
            config.data,
            vocab_size=vocab_size,
            max_sequence_length=config.model.max_sequence_length,
        )
        has_validation = examples.validation is not None and len(examples.validation) > 0
        if not has_validation and config.run.eval_interval:
            logger.warning(
                "training_config.eval_every is %d, but the data has no validation examples: the run won't validate",
                config.run.eval_interval,
            )
        total_steps = run_length(config.run, examples.batches_per_epoch)
        if config.checkpoint is not None:
            if checkpoints is None:
                checkpoints = Checkpoints(
                    config.checkpoint,
                    sft_resume_identity(config, examples=examples),
                    model,
                    lora=config.model.lora,
                    revision=config.model.revision,
                    provider_name=config.model.provider,
                    run_config=run_cfg,
                )
                checkpoints.dataset = data_provider
                resume_path = checkpoints.find_resume(total_steps)
            elif resume_path is not None:
                checkpoints.warn_if_finished(resume_path, total_steps)
            checkpoints.check_ranking(config.run, has_validation, total_steps, resume_path=resume_path)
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
        if built is None:
            raise ValueError("SFTStrategy.build_trainer requires a built model")
        return build_trainer(
            prepared.config,
            built,
            prepared.state,
            prepared.mesh,
            getattr(prepared.model_provider, "tokenizer", None),
            prepared.total_steps,
            callbacks,
            prepared.checkpoints,
            vocab_size=getattr(prepared.model_provider, "vocab_size", None),
        )


register_strategy(SFTStrategy())
