# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``TrainingJob``: one config in, one training run out, on the existing trainers.

A job builds what its strategy's trainer needs from the config (the device mesh, the model from a HuggingFace
checkpoint with its LoRA adapters, the tokenized data, the optimizer, the checkpoint writer) and runs the trainer.
It holds no training loop: SFT runs ``ttml.trainers.SFTTrainer``. The job owns what is around the loop:

- ``setup(config)`` checks everything that needs no device first (``ttml.models.check_hf``, the data), so a bad
  request fails before a device opens; any failure goes to ``on_setup_error`` and is re-raised.
- ``train()`` runs the trainer, which also validates before the first step and validates and saves the last step
  (``run.eval_on_start``, ``run.eval_on_end`` and ``checkpoint.save_last`` set ``SFTConfig``'s ``eval_on_start``,
  ``eval_on_end`` and ``save_on_end``). Any exception, a callback's included, goes to ``on_train_error`` and is
  re-raised; the trainer's ``on_train_end`` fires only when its run finished.
- ``cleanup()`` frees the run and closes the device; it can run twice, and after any failure. The callbacks stay,
  so one job object runs one config after another, as a service does.

Checkpoints go to ``<output_dir>/ckpt-step-<N>``, in the format the config names: a PEFT adapter (``peft``, a LoRA
run), a HuggingFace model directory (``hf``, a full fine-tune) or the dcp state alone (``tt``). Each also holds a
``trainer_state.json`` with the step's train and validation loss and the trainer's ``metrics``, and a
``dataset_metadata.json`` naming the prompt template the data was rendered with (when the data has one). With
``resume_state`` a ``peft`` or ``hf`` checkpoint also holds the dcp state the run resumes from. ``keep_last`` and
``keep_best`` rotate them.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import shutil
from functools import partial
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

import ttml
import ttml.distributed_checkpointing as dcp
from ttml.trainers import DcpCheckpointing, TrainerCallback

from .config import SFTJobConfig
from .datasets import DatasetProvider, build_provider

logger = logging.getLogger(__name__)

STATE_DIR = "state"
TRAINER_STATE = "trainer_state.json"
DATASET_METADATA = "dataset_metadata.json"


class JobCallback(TrainerCallback):
    """A trainer callback that a ``TrainingJob`` also tells about the job around the trainer.

    ``self.job`` is the job (its config, ``total_steps``, ``epoch``) once ``setup`` starts. The two hooks the trainer
    has no use for are the job's: ``on_setup_error(job, exception)``, before a trainer exists, and
    ``on_train_error(trainer, exception)``, when ``train`` fails. The job fires them; the trainer never does.
    """

    job: Optional["TrainingJob"] = None

    def bind_job(self, job: "TrainingJob") -> None:
        self.job = job

    def on_setup_error(self, job: "TrainingJob", exception: BaseException) -> None:
        pass

    def on_train_error(self, trainer: Any, exception: BaseException) -> None:
        pass


def _resolve_model_dir(name: str, revision: Optional[str]) -> str:
    """A local HuggingFace directory as is; a hub id (``org/name``) downloaded (weights, config and tokenizer files
    only). A name that is a path but no directory is refused rather than looked up on the hub."""
    if Path(name).is_dir():
        return str(name)
    if name.startswith(("/", ".", "~")) or name.count("/") > 1:
        raise FileNotFoundError(f"model.name {name!r} is not a directory (nor a hub id: org/name)")
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=name,
        revision=revision,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"],
    )


def _tokenizer(model_dir: str) -> Any:
    """The checkpoint's tokenizer, or None when it ships none (data that comes tokenized needs none)."""
    if not any((Path(model_dir) / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "vocab.json")):
        return None
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir)


def _lr_lambda(run, total_steps: int):
    """The learning rate's factor at each 0-based step: warmup from 0, then constant or linear decay to 0."""
    warmup = run.warmup_steps

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if run.lr_schedule == "linear":
            return max(0.0, (total_steps - step) / max(1, total_steps - warmup))
        return 1.0

    return factor


class TrainingJob:
    """Runs training jobs from configs (``SFTJobConfig``), one at a time, on the existing trainers.

    Args:
        callbacks: Trainer callbacks for every job; ``JobCallback`` subclasses also get the job and its error hooks.
        dataset: A ``DatasetProvider`` to use instead of the registered provider the config names (tests, a service
            with its own data).
    """

    def __init__(self, callbacks: Sequence[TrainerCallback] = (), dataset: Optional[DatasetProvider] = None) -> None:
        self.callbacks = list(callbacks)
        self._dataset = dataset
        self._reset()

    def _reset(self) -> None:
        self.config: Optional[SFTJobConfig] = None
        self.trainer: Any = None
        self.built: Any = None
        self.tokenizer: Any = None
        self.total_steps: Optional[int] = None
        self.steps_per_epoch: Optional[int] = None
        self._model_dir: Optional[str] = None
        self._provider: Any = None
        self._mesh_open = False
        self._trained = False

    @property
    def model(self) -> Any:
        """The model being trained (a ``LoraModel`` for a LoRA run)."""
        return self.built.model if self.built is not None else None

    @property
    def epoch(self) -> int:
        """The 0-based epoch of the trainer's current step."""
        if self.trainer is None or not self.steps_per_epoch:
            return 0
        return min(self.trainer.step, max(0, self.total_steps - 1)) // self.steps_per_epoch

    def _job_callbacks(self) -> list[JobCallback]:
        return [cb for cb in self.callbacks if isinstance(cb, JobCallback)]

    def _fire(self, hook: str, *args: Any) -> None:
        """An error hook on every job callback: one that raises is logged, and the others still run."""
        for cb in self._job_callbacks():
            try:
                getattr(cb, hook)(*args)
            except Exception:  # noqa: BLE001 -- the original failure is what the caller must see
                logger.exception("%s.%s failed", type(cb).__name__, hook)

    # ── setup ──

    def setup(self, config: SFTJobConfig | Mapping[str, Any]) -> None:
        """Check *config*, then open the device and build the run. A config may be a mapping (a request, a YAML
        file's content); it is validated here. Any failure goes to ``on_setup_error`` and is re-raised."""
        try:
            if self.config is not None:
                self.cleanup()
            if not isinstance(config, SFTJobConfig):
                config = SFTJobConfig.model_validate(dict(config))
            self.config = config
            for cb in self._job_callbacks():
                cb.bind_job(self)
            self._build(config)
        except BaseException as exception:
            self._fire("on_setup_error", self, exception)
            raise

    def _build(self, config: SFTJobConfig) -> None:
        from ttml.common.utils import build_mesh
        from ttml.datasets import InMemoryDataloader, sft_collate_fn
        from ttml.models import HfLora, check_hf, from_hf
        from ttml.parallel import TPStrategy
        from ttml.trainers import SFTConfig, SFTTrainer

        # Everything that needs no device first.
        model_dir = self._model_dir = _resolve_model_dir(config.model.name, config.model.revision)
        lora = config.model.lora
        hf_lora = (
            HfLora(tuple(lora.target_modules), lora.r, lora.alpha, lora.dropout, lora.use_rslora) if lora else None
        )
        tp_strategy = TPStrategy.TENSOR if config.device.enable_tp else None
        max_len = config.model.max_sequence_length
        # The mesh the config describes, still closed: its "tp" axis is the split check_hf checks the model against.
        device_config = config.device.to_device_config()
        mesh = build_mesh(device_config)
        tp_size = mesh.axis_size("tp") if tp_strategy is not None else None
        check_hf(model_dir, max_sequence_length=max_len, tp_strategy=tp_strategy, tp_size=tp_size, lora=hf_lora)
        self.tokenizer = _tokenizer(model_dir)
        provider = self._dataset or build_provider(config.data.provider, config.data.options, self.tokenizer, max_len)
        self._provider = provider
        train_examples, val_examples = provider.train_examples(), provider.validation_examples()
        data, run = config.data, config.run
        batches = len(train_examples) // data.batch_size
        if batches == 0:
            raise ValueError(f"{len(train_examples)} training examples do not fill one batch of {data.batch_size}")
        self.steps_per_epoch = max(1, math.ceil(batches / run.gradient_accumulation_steps))
        self.total_steps = run.max_steps if run.max_steps is not None else run.epochs * self.steps_per_epoch
        pad_id = 0
        if self.tokenizer is not None:
            pad_id = (
                self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
            )

        # The device, then the run.
        ttml.open_device_mesh(mesh, tuple(device_config.device_ids) if device_config.device_ids else None)
        self._mesh_open = True
        ttml.manual_seed(run.seed)
        np.random.seed(run.seed)
        self.built = from_hf(model_dir, max_sequence_length=max_len, tp_strategy=tp_strategy, lora=hf_lora)

        mapper = mesh.axis_mapper("dp", tdim=0) if config.device.enable_ddp else None
        # One tile-aligned length for every batch: device attention needs it, and the programs compile once.
        collate = partial(sft_collate_fn, max_seq_len=max_len, pad_token_id=pad_id, mapper=mapper, pad_to=max_len)
        train_loader = InMemoryDataloader(
            train_examples, collate, batch_size=data.batch_size, shuffle=data.shuffle, drop_last=True, seed=run.seed
        )
        val_loader = None
        if val_examples:
            val_batch = data.validation_batch_size or data.batch_size
            val_loader = InMemoryDataloader(
                val_examples, partial(collate, batch_size=val_batch), batch_size=val_batch, drop_last=False
            )

        ckpt = config.checkpoint
        optimizer = ttml.optimizers.create_optimizer(dict(config.optimizer), self.built.model.parameters())
        self.trainer = SFTTrainer(
            self.built.model,
            train_loader,
            val_loader,
            SFTConfig(
                max_steps=self.total_steps,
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
            optimizer=optimizer,
            lr_lambda=_lr_lambda(run, self.total_steps),
            callbacks=list(self.callbacks),
            checkpoint_saver=self._save if ckpt else None,
            checkpoint_loader=self._load_state if ckpt else None,
        )
        if ckpt is not None and ckpt.saves_state and (latest := self.latest_state()) is not None:
            self.trainer.load_checkpoint(latest)
            logger.info("resumed from %s at step %d", latest, self.trainer.step)

    # ── train ──

    def train(self) -> None:
        """Run the job set up last on its trainer. Runs once per ``setup``. Any exception goes to ``on_train_error``
        and is re-raised."""
        if self.trainer is None:
            raise RuntimeError("TrainingJob.setup(config) must succeed before train()")
        if self._trained:
            raise RuntimeError("train() runs once per setup(); call setup(config) again")
        self._trained = True
        try:
            self.trainer.train()
        except BaseException as exception:
            self._fire("on_train_error", self.trainer, exception)
            raise

    # ── checkpoints ──

    def _save(self, trainer: Any, path: Optional[str] = None) -> str:
        """Write ``<output_dir>/ckpt-step-<N>`` for the trainer's current step; returns it."""
        from ttml.models.hf import export_hf
        from ttml.models.peft import export_peft
        from ttml.trainers.dcp_checkpointing import measured_at, recorded_metrics, tt_metal_version

        config, ckpt = self.config, self.config.checkpoint
        step = int(trainer.step)
        directory = Path(ckpt.output_dir) / f"ckpt-step-{step}"
        fmt = ckpt.format
        metrics = recorded_metrics(trainer)
        if fmt == "peft":
            export_peft(
                self.built.model,
                self.built.layout,
                directory,
                base_model_name_or_path=ckpt.base_model_name_or_path or config.model.name,
                use_rslora=config.model.lora.use_rslora,
                lora_dropout=config.model.lora.dropout,
            )
        elif fmt == "hf":
            export_hf(self.built.base, self.built.layout, directory, hf_source_dir=self._model_dir)
        else:  # "tt": the dcp state below is the whole checkpoint
            directory.mkdir(parents=True, exist_ok=True)
        if ckpt.saves_state:
            self._state_io().save(trainer, directory / STATE_DIR)  # its header records the same metrics
        state = {
            "step": step,
            "epoch": self.epoch,
            "train_loss": metrics.get("train_loss"),
            "val_loss": measured_at(metrics, step, "val_loss"),  # None when this step wasn't validated
            "metrics": metrics,
            "format": fmt,
            "base_model": ckpt.base_model_name_or_path or config.model.name,
            "tt_metal_version": tt_metal_version(),
        }
        (directory / TRAINER_STATE).write_text(json.dumps(state, indent=2) + "\n")
        # The template the data was rendered with, which a server applies to prompts at inference.
        metadata = getattr(self._provider, "metadata", None)
        if callable(metadata) and (metadata := metadata()):
            (directory / DATASET_METADATA).write_text(json.dumps(metadata, indent=2) + "\n")
        if ckpt.keep_last is not None or ckpt.keep_best is not None:
            self._rotate()
        return str(directory)

    @staticmethod
    def _checkpoints(output_dir: Path) -> list[tuple[int, Path]]:
        found = []
        if output_dir.is_dir():
            for path in output_dir.iterdir():
                if path.is_dir() and path.name.startswith("ckpt-step-") and path.name[10:].isdigit():
                    found.append((int(path.name[10:]), path))
        return sorted(found)

    def _rotate(self) -> None:
        """Delete the checkpoints ``select_checkpoints`` doesn't keep, ranked by ``best_metric`` as each recorded it
        at its own step."""
        from ttml.trainers.dcp_checkpointing import measured_at, select_checkpoints

        ckpt = self.config.checkpoint
        checkpoints = self._checkpoints(Path(ckpt.output_dir))
        entries = []
        for step, path in checkpoints:
            try:
                metrics = json.loads((path / TRAINER_STATE).read_text()).get("metrics") or {}
            except (OSError, ValueError):
                metrics = {}
            entries.append((step, measured_at(metrics, step, ckpt.best_metric)))
        keep = select_checkpoints(entries, ckpt.keep_last, ckpt.keep_best, ckpt.best_mode)
        for step, path in checkpoints:
            if step not in keep:
                shutil.rmtree(path, ignore_errors=True)

    def latest_state(self) -> Optional[str]:
        """The newest checkpoint of the configured output directory with a complete resume state, or None."""
        ckpt = self.config.checkpoint if self.config else None
        if ckpt is None:
            return None
        for _, path in reversed(self._checkpoints(Path(ckpt.output_dir))):
            if dcp.is_complete(str(path / STATE_DIR)):
                return str(path)
        return None

    def _state_io(self) -> DcpCheckpointing:
        """Saves and restores a checkpoint's ``state``: what the run trains (a LoRA run's adapters, or every weight), the
        optimizer state, the data position and the generators."""
        return DcpCheckpointing(trainable_only=self.config.model.lora is not None)

    def _load_state(self, trainer: Any, path: str) -> int:
        """Restore the run from ``<path>/state``; returns its step."""
        return self._state_io().load(trainer, os.path.join(path, STATE_DIR))

    # ── cleanup ──

    def cleanup(self) -> None:
        """Free the run and close the device. Safe to call more than once, and after a failure anywhere in ``setup``
        or ``train``; the callbacks are kept for the next job."""
        try:
            ttml.autograd.AutoContext.get_instance().reset_graph()
        except Exception:  # noqa: BLE001 -- nothing to reset without a device
            pass
        mesh_open = self._mesh_open
        self._reset()
        gc.collect()
        if mesh_open:
            ttml.close_device_mesh()
