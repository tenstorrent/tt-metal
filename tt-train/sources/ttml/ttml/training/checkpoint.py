# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A run's checkpoints: their settings, the three formats, rotation, and resuming from one.

Checkpoints go to ``<training_config.checkpoint_dir>/ckpt-step-<N>``, every ``training_config.model_save_interval``
steps, in the format ``training_config.sft_config.checkpoint.format`` names: a PEFT adapter (``peft``, a LoRA run), a
HuggingFace model directory (``hf``, a full fine-tune) or the dcp state alone (``tt``). Each also holds a
``trainer_state.json``: the step, its epoch, its train loss and validation loss (None when the step wasn't
validated), the trainer's ``metrics`` and the base model; and a ``dataset_metadata.json`` with what the data
provider records (the prompt template the data was rendered with, which a server applies at inference), when it
records anything.

A checkpoint with the dcp state (``state/``: every ``tt`` one, and a ``peft`` or ``hf`` one with ``resume_state``) is
one a run resumes from. Its header records what the run that saved it must share with a run that resumes it
(``resume_identity``): a run resumes from the newest such checkpoint in its ``checkpoint_dir`` only when that record
matches its config, which it checks from the header alone, before a device opens. ``keep_last`` and ``keep_best``
rotate the checkpoints after each save. ``keep_best`` by ``val_loss`` is refused before a device opens when no step
the run saves is one it validates: no checkpoint would rank.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import ttml.distributed_checkpointing as dcp
from ttml.trainers import DcpCheckpointing

if TYPE_CHECKING:
    from .config import RunSettings
    from .data import DatasetProvider
    from .model import BuiltModel, ModelProvider
    from .sft import SFTSettings

logger = logging.getLogger(__name__)

STATE_DIR = "state"
TRAINER_STATE = "trainer_state.json"
DATASET_METADATA = "dataset_metadata.json"
STEP_PREFIX = "ckpt-step-"
IDENTITY = "training"  # the state header's record of resume_identity


@dataclass(frozen=True)
class CheckpointSettings:
    """Checkpoints of the run, ``<output_dir>/ckpt-step-<N>``, in the ``format`` the config names:

    - ``peft``: the LoRA adapter (``adapter_config.json`` + ``adapter_model.safetensors``). A LoRA run only.
    - ``hf``: a HuggingFace model directory, with the config and tokenizer files of the model it started from. A full
      fine-tune only: a LoRA run's adapters are not merged into the model.
    - ``tt``: the dcp state alone (``state/``): the weights the run trains (a LoRA run's adapters, or every weight),
      the optimizer state, the data position and the generators. The cheapest save, written by every device at once.

    ``every`` saves each that many steps; ``save_last`` saves the last step too. With ``resume_state`` a ``peft`` or
    ``hf`` checkpoint also holds the dcp state; a ``tt`` checkpoint is that state. Either way, a run started on an
    ``output_dir`` that holds one resumes from the newest. ``keep_last`` and ``keep_best`` rotate them.

    ``sft_config.checkpoint`` sets them, but for where and how often: ``training_config.checkpoint_dir`` and
    ``model_save_interval``."""

    output_dir: str
    format: str  # "peft", "hf" or "tt"
    every: Optional[int] = None
    save_last: bool = True
    resume_state: bool = False
    keep_last: Optional[int] = None
    # Also keep this many with the best best_metric, measured at their own step; the newest is always kept.
    keep_best: Optional[int] = None
    # The trainer metric that ranks them (val_loss, or one a callback sets in trainer.metrics), and which way is better.
    best_metric: str = "val_loss"
    best_mode: str = "min"  # "min" or "max"
    # The base model an adapter applies to, as adapter_config.json names it; by default the model provider's name.
    base_model_name_or_path: Optional[str] = None

    @property
    def saves_state(self) -> bool:
        """Whether each checkpoint holds the dcp state a run resumes from."""
        return self.format == "tt" or self.resume_state


def resume_identity(config: "SFTSettings") -> dict:
    """What a run that resumes a saved state must share with the run that saved it, by where its config sets it: the
    model, its implementation and its adapters (what the saved weights belong to), the optimizer type (what its saved
    state is), and the data and its order (what the saved position counts). The rest may change: the run length, the
    validation and checkpoint cadence, the LR schedule, the optimizer's hyperparameters, the loss, accumulation,
    clipping, the runner and the mesh."""
    model, data = config.model, config.data
    return {
        "training_config": {
            "model_source": model.name,
            "seed": config.run.seed,
            "batch_size": data.batch_size,
            "optimizer": {"type": config.optimizer.get("type")},
            "sft_config": {
                "model": {"provider": model.provider, "revision": model.revision, "options": dict(model.options)},
                "lora": model.lora.model_dump() if model.lora is not None else None,
                "data": {"provider": data.provider, "options": dict(data.options), "shuffle": data.shuffle},
            },
        },
        "transformer_config": {"model_type": model.model_type, "max_sequence_length": model.max_sequence_length},
    }


def _differences(saved: Any, now: Any, field: str = "") -> list[str]:
    if isinstance(saved, dict) and isinstance(now, dict):
        found = []
        for key in sorted(set(saved) | set(now)):
            found += _differences(saved.get(key), now.get(key), f"{field}.{key}" if field else key)
        return found
    return [] if saved == now else [f"{field}: {saved!r} when it was saved, {now!r} now"]


def validated_save(
    eval_interval: int, eval_on_end: bool, save_every: Optional[int], save_last: bool, total_steps: int
) -> bool:
    """Whether a run of *total_steps* validates a step it saves, which is where a ``val_loss`` ranks a checkpoint: a
    step on both intervals, or the last step when it is both validated (at the end, or on the interval) and saved."""
    every = save_every or 0
    if eval_interval and every and math.lcm(eval_interval, every) <= total_steps:
        return True
    last_validated = eval_on_end or bool(eval_interval and total_steps % eval_interval == 0)
    last_saved = save_last or bool(every and total_steps % every == 0)
    return last_validated and last_saved


class Checkpoints:
    """A run's checkpoints: the trainer's ``checkpoint_saver`` (``save``) and ``checkpoint_loader`` (``load``), and
    the state to resume from (``find_resume``). Made with no device open: it refuses a format the model can't be
    saved in. ``built`` is set once the model is, and ``dataset`` to the data provider."""

    def __init__(self, config: "SFTSettings", model: "ModelProvider") -> None:
        self.config = config
        self.settings: CheckpointSettings = config.checkpoint
        self.output_dir = Path(self.settings.output_dir)
        # As the header stores it: JSON.
        self.identity = json.loads(json.dumps(resume_identity(config), default=str))
        self.base_model = self.settings.base_model_name_or_path or model.base_model
        self.built: Optional["BuiltModel"] = None
        self.dataset: Optional["DatasetProvider"] = None
        self._metric_checked = False  # whether best_metric was checked against the trainer's metrics (first save)
        fmt = self.settings.format
        if fmt in ("peft", "hf") and not getattr(model, "exports_hf", False):
            raise ValueError(
                f"training_config.sft_config.checkpoint.format {fmt!r} writes the model's HuggingFace form, which the "
                f"{config.model.provider!r} model provider doesn't give: save 'tt' checkpoints"
            )

    def checkpoints(self) -> list[tuple[int, Path]]:
        """The run's checkpoint directories, oldest first."""
        found = []
        if self.output_dir.is_dir():
            for path in self.output_dir.iterdir():
                step = path.name[len(STEP_PREFIX) :]
                if path.is_dir() and path.name.startswith(STEP_PREFIX) and step.isdigit():
                    found.append((int(step), path))
        return sorted(found)

    def latest_state(self) -> Optional[str]:
        """The newest checkpoint with a complete dcp state, or None."""
        for _, path in reversed(self.checkpoints()):
            if dcp.is_complete(str(path / STATE_DIR)):
                return str(path)
        return None

    def find_resume(self, total_steps: int) -> Optional[str]:
        """The checkpoint to resume from, checked against the config from its header: the newest with a complete
        state, or None when there is none or the run saves no state. Raises ``ValueError`` for a state another model,
        optimizer or data saved; warns about one at or past the run's last step."""
        if not self.settings.saves_state or (latest := self.latest_state()) is None:
            return None
        header = dcp.read_header(os.path.join(latest, STATE_DIR))
        saved = header.get(IDENTITY)
        differences = _differences(saved, self.identity) if saved is not None else ["no ttml.training run saved it"]
        if differences:
            raise ValueError(
                f"{latest} holds a state this run can't resume:\n  "
                + "\n  ".join(differences)
                + f"\nTrain into another training_config.checkpoint_dir than {self.output_dir}, or with the settings it "
                "was saved with."
            )
        if (step := int(header["step"])) >= total_steps:
            logger.warning(
                "%s is at step %d, and the run ends at step %d: it has nothing left to train", latest, step, total_steps
            )
        return latest

    def check_ranking(self, run: "RunSettings", validates: bool, total_steps: int) -> None:
        """Refuse ``keep_best`` by ``val_loss`` when no checkpoint the run saves is validated (*validates*: the data
        has validation examples): none would rank, and each rotation would keep only the newest (and ``keep_last``'s),
        deleting the rest. Runs with no device open."""
        settings = self.settings
        if settings.keep_best is None or settings.best_metric != "val_loss":
            return
        if not validates:
            why = "the data has no validation examples"
        elif not (run.eval_interval or run.eval_on_end):
            why = "it never validates: training_config.eval_every is 0 and sft_config.eval_on_end is false"
        elif not validated_save(run.eval_interval, run.eval_on_end, settings.every, settings.save_last, total_steps):
            why = f"none of the steps it saves in its {total_steps} steps is one it validates"
        else:
            return
        raise ValueError(
            "training_config.sft_config.checkpoint.keep_best ranks checkpoints by val_loss, but no checkpoint this run "
            f"saves is validated ({why}): none would rank, and keep_best would keep only the newest, deleting the rest. "
            "Validate a step the run saves (training_config.eval_every, sft_config.eval_on_end), or rank by another "
            "best_metric."
        )

    def _state_io(self, trainer: Any) -> DcpCheckpointing:
        """Saves and restores the dcp state: what the run trains (a LoRA run's adapters, or every weight), the
        optimizer state, the data position and the generators, with ``resume_identity`` in the header."""
        frozen = any(not tensor.get_requires_grad() for tensor in trainer.model.parameters().values())
        return DcpCheckpointing(header={IDENTITY: self.identity}, trainable_only=frozen)

    def save(self, trainer: Any, path: Optional[str] = None) -> str:
        """The trainer's ``checkpoint_saver``: write ``<output_dir>/ckpt-step-<N>`` for its current step; returns it."""
        from ttml.formats import hf
        from ttml.formats.peft import export_peft
        from ttml.trainers.dcp_checkpointing import measured_at, recorded_metrics, tt_metal_version, unrecorded_metric

        settings, built = self.settings, self.built
        step = int(trainer.step)
        directory = self.output_dir / f"{STEP_PREFIX}{step}"
        metrics = recorded_metrics(trainer)
        if settings.format == "peft":
            lora = self.config.model.lora
            export_peft(
                built.model,
                built.hf_spec,
                directory,
                base_model_name_or_path=self.base_model,
                use_rslora=lora.use_rslora,
                lora_dropout=lora.dropout,
            )
        elif settings.format == "hf":
            hf.export(built.base, directory, hf_source_dir=built.hf_source_dir, spec=built.hf_spec)
        else:  # "tt": the dcp state below is the whole checkpoint
            directory.mkdir(parents=True, exist_ok=True)
        if settings.saves_state:
            self._state_io(trainer).save(trainer, directory / STATE_DIR)  # its header records the same metrics
        state = {
            "step": step,
            "epoch": trainer.epoch,
            "train_loss": metrics.get("train_loss"),
            "val_loss": measured_at(metrics, step, "val_loss"),  # None when this step wasn't validated
            "metrics": metrics,
            "format": settings.format,
            "base_model": self.base_model,
            "tt_metal_version": tt_metal_version(),
        }
        (directory / TRAINER_STATE).write_text(json.dumps(state, indent=2) + "\n")
        metadata = getattr(self.dataset, "metadata", None)
        if callable(metadata) and (metadata := metadata()):
            (directory / DATASET_METADATA).write_text(json.dumps(metadata, indent=2) + "\n")
        if settings.keep_best is not None and not self._metric_checked:
            self._metric_checked = True  # at the run's first save
            if (problem := unrecorded_metric(trainer, settings.best_metric)) is not None:
                logger.warning("training_config.sft_config.checkpoint.%s", problem)
        if settings.keep_last is not None or settings.keep_best is not None:
            self._rotate()
        return str(directory)

    def _rotate(self) -> None:
        """Delete the checkpoints ``select_checkpoints`` doesn't keep, ranked by ``best_metric`` as each recorded it
        at its own step."""
        from ttml.trainers.dcp_checkpointing import measured_at, select_checkpoints

        settings = self.settings
        checkpoints = self.checkpoints()
        entries = []
        for step, path in checkpoints:
            try:
                metrics = json.loads((path / TRAINER_STATE).read_text()).get("metrics") or {}
            except (OSError, ValueError):
                metrics = {}
            entries.append((step, measured_at(metrics, step, settings.best_metric)))
        keep = select_checkpoints(entries, settings.keep_last, settings.keep_best, settings.best_mode)
        for step, path in checkpoints:
            if step not in keep:
                shutil.rmtree(path, ignore_errors=True)

    def load(self, trainer: Any, path: str) -> int:
        """The trainer's ``checkpoint_loader``: restore the run from ``<path>/state``; returns its step."""
        return self._state_io(trainer).load(trainer, os.path.join(path, STATE_DIR))
