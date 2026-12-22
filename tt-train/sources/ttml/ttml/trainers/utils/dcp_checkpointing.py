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

import copy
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


def _validate_step(raw_step: Any, *, what: str) -> int:
    if isinstance(raw_step, bool) or not isinstance(raw_step, int):
        raise ValueError(f"{what} must be an int, got {raw_step!r}")
    if raw_step < 0:
        raise ValueError(f"{what} must be non-negative, got {raw_step}")
    return int(raw_step)


def _parse_header_step(header: Mapping[str, Any], directory: str) -> int:
    if "step" not in header:
        raise ValueError(f"checkpoint header in {directory!r} is missing required 'step' field")
    return _validate_step(header["step"], what=f"checkpoint header 'step' in {directory!r}")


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
        self.header = copy.deepcopy(dict(self.header))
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
        step = _validate_step(trainer.step, what="trainer.step")
        return os.path.join(trainer.config.checkpoint_dir, dcp.step_dir_name(step, trainer.config.checkpoint_prefix))

    def save(self, trainer: Any, directory: str | os.PathLike[str]) -> str:
        """Save the trainer's state at its current step into the checkpoint *directory*; returns it."""
        step = _validate_step(trainer.step, what="trainer.step")
        header = {**self.header, "step": step, "tt_metal_version": tt_metal_version()}
        dcp.save(
            directory,
            model=trainer.model,
            optimizer=trainer.optimizer,
            dataloader=_stateful(trainer.train_dataloader),
            header=header,
            overwrite=True,
            trainable_only=self.trainable_only,
        )
        return os.fspath(directory)

    def load(self, trainer: Any, directory: str | os.PathLike[str]) -> int:
        """Restore the trainer's state from the checkpoint *directory*; returns its step."""
        result = dcp.load(
            directory,
            model=trainer.model,
            optimizer=trainer.optimizer,
            dataloader=_stateful(trainer.train_dataloader),
            rng=True,
            trainable_only=self.trainable_only,
            validate_header=lambda header: _parse_header_step(header, str(directory)),
        )
        return _parse_header_step(result.header, result.path)

    def saver(self, trainer: Any, path: str | None = None) -> str:
        """The trainer's ``checkpoint_saver``: ``save`` into the step's directory under its ``checkpoint_dir``, then
        rotate; returns the directory. *path* (the file name the trainer proposes) is ignored: a dcp checkpoint is a
        directory named by the step."""
        directory = self.save(trainer, self.directory(trainer))
        if self.keep_last is not None:
            self._rotate(trainer.config.checkpoint_dir, trainer.config.checkpoint_prefix, keep=directory)
        return directory

    def loader(self, trainer: Any, path: str | os.PathLike[str]) -> int:
        """The trainer's ``checkpoint_loader``: ``load`` from the checkpoint directory *path*; returns its step."""
        return self.load(trainer, path)

    @staticmethod
    def latest(checkpoint_dir: str | os.PathLike[str], prefix: str = "") -> str | None:
        """The newest complete checkpoint of a run in *checkpoint_dir*, or None; a save cut short is skipped."""
        resolved = os.fspath(checkpoint_dir)
        if not isinstance(resolved, str):
            raise TypeError(f"checkpoint_dir must be str or os.PathLike[str], got {type(resolved).__name__}")
        return dcp.find_latest(resolved, prefix)

    def _rotate(self, checkpoint_dir: str, prefix: str, *, keep: str | os.PathLike[str] | None = None) -> None:
        """Delete the run's complete checkpoints older than the newest ``keep_last``, from the active context's
        coordinator rank only (the directory is shared). Symlinks and *keep* (the just-saved checkpoint) are preserved.
        """
        if not _is_coordinator():
            return
        keep_abs = os.path.abspath(os.fspath(keep)) if keep is not None else None
        scan_dir = os.path.dirname(keep_abs) if keep_abs is not None else (checkpoint_dir or ".")
        steps = []
        for name in os.listdir(scan_dir):
            parsed = dcp.parse_dir_name(name)
            path = os.path.join(scan_dir, name)
            if parsed is not None and parsed[0] == prefix and not os.path.islink(path) and dcp.is_complete(path):
                steps.append((parsed[1], path))
        for _, path in sorted(steps)[: -self.keep_last]:
            if keep_abs is not None and os.path.abspath(path) == keep_abs:
                continue
            shutil.rmtree(path, ignore_errors=True)
