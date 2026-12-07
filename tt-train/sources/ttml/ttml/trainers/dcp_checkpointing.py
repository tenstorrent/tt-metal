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

Each header also holds ``metrics``, the trainer's ``metrics`` when it saved: ``train_loss``, ``val_loss`` with the
``val_step`` it was measured at, and whatever a callback adds. ``keep_best`` keeps the checkpoints with the best
``best_metric`` measured at their own step, next to the newest ``keep_last``.

``saver`` and ``loader`` are ``save`` and ``load`` on the step directory. A caller that lays its checkpoints out
another way calls those two with a directory of its own: ``ttml.training`` keeps the state in
``ckpt-step-<N>/state``, next to the PEFT adapter or HuggingFace model it exports.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Mapping, Optional

import numpy as np

import ttml.distributed_checkpointing as dcp

logger = logging.getLogger(__name__)

# The metrics SFTTrainer records itself: the train loss at each step, the validation loss at each validation.
TRAINER_METRICS = ("train_loss", "val_loss")


def tt_metal_version() -> str:
    """The version of the tt-metal (ttnn) build in use, with its git hash, or ``"unknown"``."""
    try:
        from importlib.metadata import version

        return version("ttnn")
    except Exception:  # noqa: BLE001 -- an uninstalled build still trains
        return "unknown"


def recorded_metrics(trainer: Any) -> dict:
    """The trainer's ``metrics`` as a checkpoint records them: numpy scalars become Python numbers, for JSON."""
    metrics = getattr(trainer, "metrics", None) or {}
    return {name: value.item() if isinstance(value, np.generic) else value for name, value in metrics.items()}


def measured_at(metrics: Mapping[str, Any], step: int, name: str) -> Optional[float]:
    """Metric *name* of a checkpoint of *step*, from the metrics it recorded; None when it has no number for it. A
    validation loss counts only at the step it was measured at (``val_step``): the last validation of an earlier
    step says nothing about this checkpoint."""
    value = metrics.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if name == "val_loss" and metrics.get("val_step") != step:
        return None
    return float(value)


def select_checkpoints(
    entries: Iterable[tuple[int, Optional[float]]],
    keep_last: Optional[int],
    keep_best: Optional[int],
    mode: Literal["min", "max"] = "min",
) -> set[int]:
    """The steps to keep of a run's checkpoints, ``(step, metric)`` each (None when the metric was not measured at that
    step): the newest ``keep_last``, the ``keep_best`` best by the metric, and always the newest, which a resume needs.
    A metric that isn't a finite number never ranks. With neither ``keep_last`` nor ``keep_best``, every step."""
    entries = sorted(entries, key=lambda entry: entry[0])
    if keep_last is None and keep_best is None:
        return {step for step, _ in entries}
    keep = {entries[-1][0]} if entries else set()
    if keep_last is not None:
        keep.update(step for step, _ in entries[-keep_last:])
    if keep_best is not None:
        measured = [(metric, step) for step, metric in entries if metric is not None and math.isfinite(metric)]
        measured.sort(key=lambda entry: entry[0], reverse=(mode == "max"))
        keep.update(step for _, step in measured[:keep_best])
    return keep


def unrecorded_metric(trainer: Any, name: str) -> Optional[str]:
    """Why no checkpoint can rank by metric *name*: it is neither one the trainer records itself (``train_loss``,
    ``val_loss``) nor one in its ``metrics`` now, which a callback sets. None when it is one of those."""
    recorded = set(TRAINER_METRICS) | set(getattr(trainer, "metrics", None) or {})
    if name in recorded:
        return None
    return (
        f"best_metric {name!r} is not a metric the trainer records ({', '.join(sorted(recorded))} so far): until a "
        "callback sets it in trainer.metrics, no checkpoint ranks by it, so keep_best keeps none and only the newest "
        "(and keep_last's) stay"
    )


def _stateful(loader: Any) -> Any:
    """*loader* when dcp can save its position, else None (a plain list, say)."""
    return loader if hasattr(loader, "get_state_dict") and hasattr(loader, "set_state_dict") else None


@dataclass
class DcpCheckpointing:
    """Save and resume ``SFTTrainer`` runs with dcp. Pass ``saver`` and ``loader`` to the trainer.

    Attributes:
        header: JSON-encodable fields every checkpoint's header carries, next to ``step`` and ``tt_metal_version``.
        trainable_only: Save and load only the parameters that require a gradient (dcp's ``trainable_only``).
        keep_last: Keep the newest this many checkpoints of the run; None keeps all (unless ``keep_best`` is set).
        keep_best: Also keep this many with the best ``best_metric``, measured at their own step; the newest is always
            kept.
        best_metric: The name in the trainer's ``metrics`` that ranks checkpoints: ``val_loss`` (the default), or one
            a callback sets. One the trainer doesn't record by the first save is logged as a warning: no checkpoint
            would rank by it.
        best_mode: ``"min"`` when lower is better, ``"max"`` otherwise.
    """

    header: dict = field(default_factory=dict)
    trainable_only: bool = False
    keep_last: int | None = None
    keep_best: int | None = None
    best_metric: str = "val_loss"
    best_mode: Literal["min", "max"] = "min"
    _metric_checked: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("keep_last", "keep_best"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be at least 1 (or None), got {value}")
        if self.best_mode not in ("min", "max"):
            raise ValueError(f"best_mode must be 'min' or 'max', got {self.best_mode!r}")

    def directory(self, trainer: Any) -> str:
        """Where the trainer's checkpoint of its current step goes."""
        return os.path.join(
            trainer.config.checkpoint_dir, dcp.step_dir_name(trainer.step, trainer.config.checkpoint_prefix)
        )

    def save(self, trainer: Any, directory: str | os.PathLike) -> str:
        """Save the trainer's state at its current step into the checkpoint *directory*; returns it."""
        directory = os.fspath(directory)
        header = {
            **self.header,
            "step": int(trainer.step),
            "tt_metal_version": tt_metal_version(),
            "metrics": recorded_metrics(trainer),
        }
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
        dcp.load(
            directory,
            model=trainer.model,
            optimizer=trainer.optimizer,
            dataloader=_stateful(trainer.train_dataloader),
            trainable_only=self.trainable_only,
        )
        return int(dcp.read_header(directory)["step"])

    def saver(self, trainer: Any, path: str | None = None) -> str:
        """The trainer's ``checkpoint_saver``: ``save`` into the step's directory under its ``checkpoint_dir``, then
        rotate; returns the directory. *path* (the file name the trainer proposes) is ignored: a dcp checkpoint is a
        directory named by the step."""
        directory = self.save(trainer, self.directory(trainer))
        if self.keep_best is not None and not self._metric_checked:
            self._metric_checked = True  # at the first save
            if (problem := unrecorded_metric(trainer, self.best_metric)) is not None:
                logger.warning(problem)
        if self.keep_last is not None or self.keep_best is not None:
            self._rotate(trainer.config.checkpoint_dir, trainer.config.checkpoint_prefix)
        return directory

    def loader(self, trainer: Any, path: str) -> int:
        """The trainer's ``checkpoint_loader``: ``load`` from the checkpoint directory *path*; returns its step."""
        return self.load(trainer, path)

    @staticmethod
    def latest(checkpoint_dir: str, prefix: str = "") -> str | None:
        """The newest complete checkpoint of a run in *checkpoint_dir*, or None; a save cut short is skipped."""
        if not os.path.isdir(checkpoint_dir):
            return None
        return dcp.find_latest(checkpoint_dir, prefix)

    def _rotate(self, checkpoint_dir: str, prefix: str) -> None:
        """Delete the run's complete checkpoints that ``select_checkpoints`` doesn't keep, from world rank 0 only (the
        directory is shared)."""
        from ttml.distributed_checkpointing._coordinator import current_group
        from ttml.distributed_checkpointing._index import parse_dir_name

        if current_group().world_rank != 0:
            return
        paths, entries = {}, []
        for name in os.listdir(checkpoint_dir):
            parsed = parse_dir_name(name)
            path = os.path.join(checkpoint_dir, name)
            if parsed is not None and parsed[0] == prefix and dcp.is_complete(path):
                step = parsed[1]
                paths[step] = path
                entries.append((step, measured_at(dcp.read_header(path).get("metrics", {}), step, self.best_metric)))
        keep = select_checkpoints(entries, self.keep_last, self.keep_best, self.best_mode)
        for step, path in paths.items():
            if step not in keep:
                shutil.rmtree(path, ignore_errors=True)
