# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Resumable ``SFTTrainer`` checkpoints with ``ttml.distributed_checkpointing``.

``DcpCheckpointing`` is a ``checkpoint_saver`` / ``checkpoint_loader`` pair. Each save is a dcp step directory
(``<checkpoint_dir>/<prefix>_step_<N>``) holding the model, the optimizer state, the dataloader's position and every
random generator, so a run resumes where it stopped, on the mesh it was saved on or another one (see the
``ttml.distributed_checkpointing`` docstring for the few layouts that reshard only between equal sizes). The header
records the step, the tt-metal version that wrote it and whatever the caller adds (the run's config, the model's).

    io = DcpCheckpointing(header={"model_config": ...}, trainable_only=True, keep_last=2)
    trainer = SFTTrainer(..., checkpoint_saver=io.saver, checkpoint_loader=io.loader)
    if (latest := io.latest(config.checkpoint_dir, config.checkpoint_prefix)) is not None:
        trainer.load_checkpoint(latest)

With ``trainable_only`` a run saves only the parameters that take a gradient, with their optimizer state: a LoRA run
writes its adapters, not the frozen base it loads from elsewhere at every start.

``saver`` and ``loader`` are ``save`` and ``load`` on the step directory. A caller that lays its checkpoints out
another way calls those two with a directory of its own: ``ttml.training`` keeps the state in
``ckpt-step-<N>/state``, next to the PEFT adapter or HuggingFace model it exports.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import ttnn

import ttml.distributed_checkpointing as dcp


def tt_metal_version() -> str:
    """The version of the tt-metal (ttnn) build in use, with its git hash, or ``"unknown"``."""
    try:
        from importlib.metadata import version

        return version("ttnn")
    except Exception:  # noqa: BLE001 -- an uninstalled build still trains
        return "unknown"


def _stateful(loader: Any) -> Any:
    """*loader* when dcp can save its position, else None (a plain list, say)."""
    return loader if hasattr(loader, "get_state_dict") and hasattr(loader, "set_state_dict") else None


def _is_coordinator() -> bool:
    """True on rank 0 of the active distributed context (or when no distributed context is initialized)."""
    if not ttnn.distributed_context_is_initialized():
        return True
    return int(ttnn.distributed_context_get_rank()) == 0


def _parse_header_step(header: Mapping[str, Any], directory: str) -> int:
    if "step" not in header:
        raise ValueError(f"checkpoint header in {directory!r} is missing required 'step' field")
    raw_step = header["step"]
    if isinstance(raw_step, bool) or not isinstance(raw_step, int):
        raise ValueError(f"checkpoint header 'step' in {directory!r} must be an int, got {raw_step!r}")
    if raw_step < 0:
        raise ValueError(f"checkpoint header 'step' in {directory!r} must be non-negative, got {raw_step}")
    return int(raw_step)


@dataclass
class DcpCheckpointing:
    """Save and resume ``SFTTrainer`` runs with dcp. Pass ``saver`` and ``loader`` to the trainer.

    Attributes:
        header: JSON-encodable fields every checkpoint's header carries, next to ``step`` and ``tt_metal_version``.
        trainable_only: Save and load only the parameters that require a gradient (dcp's ``trainable_only``).
        keep_last: Keep the newest this many checkpoints of the run and delete older ones; None keeps all.
    """

    header: dict[str, Any] = field(default_factory=dict)
    trainable_only: bool = False
    keep_last: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.header, Mapping):
            raise TypeError(f"header must be a mapping, got {type(self.header).__name__}")
        self.header = dict(self.header)
        if not isinstance(self.trainable_only, bool):
            raise TypeError(f"trainable_only must be a bool, got {type(self.trainable_only).__name__}")
        if self.keep_last is not None:
            if isinstance(self.keep_last, bool) or not isinstance(self.keep_last, int):
                raise TypeError(f"keep_last must be a positive int or None, got {type(self.keep_last).__name__}")
            if self.keep_last < 1:
                raise ValueError(
                    f"keep_last must be at least 1 (or None to keep every checkpoint), got {self.keep_last}"
                )

    def directory(self, trainer: Any) -> str:
        """Where the trainer's checkpoint of its current step goes."""
        return os.path.join(
            trainer.config.checkpoint_dir, dcp.step_dir_name(trainer.step, trainer.config.checkpoint_prefix)
        )

    def save(self, trainer: Any, directory: str | os.PathLike) -> str:
        """Save the trainer's state at its current step into the checkpoint *directory*; returns it."""
        directory = os.fspath(directory)
        header = {**self.header, "step": int(trainer.step), "tt_metal_version": tt_metal_version()}
        dcp.save(
            directory,
            model=trainer.model,
            optimizer=trainer.optimizer,
            dataloader=_stateful(trainer.train_dataloader),
            header=header,
            overwrite=True,
            trainable_only=self.trainable_only,
        )
        return directory

    def load(self, trainer: Any, directory: str | os.PathLike) -> int:
        """Restore the trainer's state from the checkpoint *directory*; returns its step."""
        directory = os.fspath(directory)
        step: int | None = None
        try:
            step = _parse_header_step(dcp.read_header(directory), directory)
        except dcp.CheckpointError:
            # Let dcp.load() report missing/incomplete directories collectively across all ranks without hanging.
            pass
        dcp.load(
            directory,
            model=trainer.model,
            optimizer=trainer.optimizer,
            dataloader=_stateful(trainer.train_dataloader),
            trainable_only=self.trainable_only,
        )
        if step is None:
            step = _parse_header_step(dcp.read_header(directory), directory)
        return step

    def saver(self, trainer: Any, path: str | None = None) -> str:
        """The trainer's ``checkpoint_saver``: ``save`` into the step's directory under its ``checkpoint_dir``, then
        rotate; returns the directory. *path* (the file name the trainer proposes) is ignored: a dcp checkpoint is a
        directory named by the step."""
        directory = self.save(trainer, self.directory(trainer))
        if self.keep_last is not None:
            self._rotate(trainer.config.checkpoint_dir, trainer.config.checkpoint_prefix)
        return directory

    def loader(self, trainer: Any, path: str) -> int:
        """The trainer's ``checkpoint_loader``: ``load`` from the checkpoint directory *path*; returns its step."""
        return self.load(trainer, path)

    @staticmethod
    def latest(checkpoint_dir: str | os.PathLike, prefix: str = "") -> str | None:
        """The newest complete checkpoint of a run in *checkpoint_dir*, or None; a save cut short is skipped."""
        checkpoint_dir = os.fspath(checkpoint_dir)
        if not os.path.isdir(checkpoint_dir):
            return None
        return dcp.find_latest(checkpoint_dir, prefix)

    def _rotate(self, checkpoint_dir: str, prefix: str) -> None:
        """Delete the run's complete checkpoints older than the newest ``keep_last``, from the active context's
        coordinator rank only (the directory is shared)."""
        if not _is_coordinator():
            return
        steps = []
        for name in os.listdir(checkpoint_dir):
            parsed = dcp.parse_dir_name(name)
            path = os.path.join(checkpoint_dir, name)
            if parsed is not None and parsed[0] == prefix and dcp.is_complete(path):
                steps.append((parsed[1], path))
        for _, path in sorted(steps)[: -self.keep_last]:
            shutil.rmtree(path, ignore_errors=True)
