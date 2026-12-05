# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The configuration of a training job.

A job's config is one class per strategy (``SFTJobConfig`` for supervised fine-tuning; a ``GRPOJobConfig`` can follow)
built from blocks every strategy shares: the model, the device mesh, the data, the optimizer, the run and the
checkpoints. They are pydantic models, so a config read from YAML or a request is checked field by field before
anything runs, and unknown fields are refused.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Block(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoraSettings(_Block):
    """LoRA adapters on the HF projections named in ``target_modules`` (``q_proj``, ``v_proj``, ...)."""

    r: int = Field(gt=0)
    alpha: float = Field(gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(min_length=1)
    use_rslora: bool = False


class ModelSettings(_Block):
    """The model to fine-tune: a HuggingFace checkpoint directory or hub id, and LoRA (None trains every weight)."""

    name: str = Field(min_length=1)
    revision: Optional[str] = None
    # Every batch is padded to it, and device attention takes whole 32-token tiles.
    max_sequence_length: int = Field(gt=0, multiple_of=32)
    lora: Optional[LoraSettings] = None


class DeviceSettings(_Block):
    """The device mesh, with the keys of ``train.py``'s ``device_config``: ``mesh_shape`` and which parallelism its
    axes carry. Data parallel splits each batch over ``enable_ddp``'s axis; tensor parallel (Llama) the layers."""

    mesh_shape: list[int] = Field(default_factory=lambda: [1, 1])
    enable_ddp: bool = False
    enable_tp: bool = False
    device_ids: Optional[list[int]] = None

    def to_device_config(self):
        from ttml.common.config import DeviceConfig

        return DeviceConfig({"device_config": self.model_dump()})


class DataSettings(_Block):
    """Where the examples come from (a provider registered under ``provider``, given ``options``) and how they are
    batched. ``batch_size`` is global: data parallel splits it over the devices."""

    provider: str = Field(min_length=1)
    options: dict[str, Any] = Field(default_factory=dict)
    batch_size: int = Field(gt=0)
    validation_batch_size: Optional[int] = Field(default=None, gt=0)
    shuffle: bool = True


class RunSettings(_Block):
    """How long and how the run trains. Exactly one of ``max_steps`` and ``epochs`` sets its length; epochs become
    steps as ``train.py`` counts them (a step is ``gradient_accumulation_steps`` batches)."""

    max_steps: Optional[int] = Field(default=None, gt=0)
    epochs: Optional[int] = Field(default=None, gt=0)
    gradient_accumulation_steps: int = Field(default=1, gt=0)
    max_grad_norm: float = Field(default=0.0, ge=0.0)
    seed: int = Field(default=0, ge=0)
    # Validation: every eval_interval steps (0: never), and before the first step and after the last.
    eval_interval: int = Field(default=0, ge=0)
    eval_on_start: bool = True
    eval_on_end: bool = True
    # The learning rate: warmup_steps linearly from 0, then constant or decaying linearly to 0 at the last step.
    warmup_steps: int = Field(default=0, ge=0)
    lr_schedule: Literal["constant", "linear"] = "constant"

    @model_validator(mode="after")
    def _one_length(self) -> "RunSettings":
        if (self.max_steps is None) == (self.epochs is None):
            raise ValueError("set exactly one of run.max_steps and run.epochs")
        return self


class CheckpointSettings(_Block):
    """Checkpoints of the run, ``<output_dir>/ckpt-step-<N>``, in the ``format`` the config names:

    - ``peft``: the LoRA adapter (``adapter_config.json`` + ``adapter_model.safetensors``). A LoRA run only.
    - ``hf``: a HuggingFace model directory, with the config and tokenizer files of ``model.name``. A full fine-tune
      only: a LoRA run's adapters are not merged into the model.
    - ``tt``: the dcp state alone (``state/``): the weights the run trains (a LoRA run's adapters, or every weight),
      the optimizer state, the data position and the generators. The cheapest save, written by every device at once.

    ``every`` saves each that many steps; ``save_last`` saves the last step too. With ``resume_state`` a ``peft`` or
    ``hf`` checkpoint also holds the dcp state; a ``tt`` checkpoint is that state. Either way, a job started on an
    ``output_dir`` that holds one resumes from the newest. ``keep_last`` and ``keep_best`` rotate them."""

    output_dir: str = Field(min_length=1)
    format: Literal["peft", "hf", "tt"]
    every: Optional[int] = Field(default=None, gt=0)
    save_last: bool = True
    resume_state: bool = False
    keep_last: Optional[int] = Field(default=None, gt=0)
    # Also keep this many with the best best_metric, measured at their own step; the newest is always kept.
    keep_best: Optional[int] = Field(default=None, gt=0)
    # The trainer metric that ranks them (val_loss, or one a callback sets in trainer.metrics), and which way is better.
    best_metric: str = Field(default="val_loss", min_length=1)
    best_mode: Literal["min", "max"] = "min"
    # The base model an adapter applies to, as adapter_config.json names it; by default model.name.
    base_model_name_or_path: Optional[str] = None

    @property
    def saves_state(self) -> bool:
        """Whether each checkpoint holds the dcp state a run resumes from."""
        return self.format == "tt" or self.resume_state


class JobConfig(_Block):
    """What every strategy's config has."""

    model: ModelSettings
    device: DeviceSettings = Field(default_factory=DeviceSettings)
    data: DataSettings
    optimizer: dict[str, Any] = Field(default_factory=lambda: {"type": "AdamW", "lr": 1e-4})
    run: RunSettings
    checkpoint: Optional[CheckpointSettings] = None

    @model_validator(mode="after")
    def _format_suits_the_model(self) -> "JobConfig":
        fmt = self.checkpoint.format if self.checkpoint is not None else None
        if fmt == "peft" and self.model.lora is None:
            raise ValueError("checkpoint.format 'peft' writes a LoRA adapter, so it needs model.lora")
        if fmt == "hf" and self.model.lora is not None:
            raise ValueError(
                "checkpoint.format 'hf' writes a full model, and a LoRA run's adapters are not merged into it: use "
                "'peft' for the adapter or 'tt' for the dcp state"
            )
        return self


class SFTJobConfig(JobConfig):
    """Supervised fine-tuning: ``ttml.trainers.SFTTrainer`` on prompt/completion examples."""

    strategy: Literal["sft"] = "sft"
