# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Resumable trainer checkpoints with ``ttml.distributed_checkpointing``.

``DcpCheckpointing`` saves and restores a trainer run (``SFTTrainer``, ``GRPOTrainer``, etc.) into a given directory:
the model, the optimizer state, optional LR scheduler state, the dataloader's position (when the dataloader implements
stateful ``get_state_dict`` / ``set_state_dict``) and every random generator, so a run resumes where it stopped, on the
mesh it was saved on or another one (see the
``ttml.distributed_checkpointing`` docstring for the few layouts that reshard only between equal sizes). The header
records the managed ``step`` and ``tt_metal_version`` keys alongside whatever caller fields are in ``header`` (the
run's config, the model's), and ``load`` checks that every caller key in ``header`` (excluding ``step`` and
``tt_metal_version``) matches the checkpoint's stored header before mutating state.

With ``trainable_only`` a run saves only the parameters that take a gradient, with their optimizer state: a LoRA run
writes its adapters, not the frozen base it loads from elsewhere at every start.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import ttml.distributed_checkpointing as dcp
from ttml.common.utils import resolve_str_path, tt_metal_version, validate_int_arg
from ttml.datasets import TTMLDataloader
from ttml.distributed_checkpointing import _coordinator

logger = logging.getLogger(__name__)


def _stateful(loader: Any) -> Any:
    """*loader* when it implements stateful ``get_state_dict`` / ``set_state_dict``, else None."""
    get_sd = getattr(loader, "get_state_dict", None)
    set_sd = getattr(loader, "set_state_dict", None)
    if not (callable(get_sd) and callable(set_sd)):
        return None
    if isinstance(loader, TTMLDataloader) and (
        getattr(get_sd, "__func__", None) is TTMLDataloader.get_state_dict
        or getattr(set_sd, "__func__", None) is TTMLDataloader.set_state_dict
    ):
        return None
    return loader


def _json_equal(a: Any, b: Any) -> bool:
    """Strict JSON equality: never conflates ``bool`` with ``int`` and treats ``tuple`` identically to ``list``."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    return a == b


def _validate_step(raw_step: Any, *, what: str) -> int:
    try:
        step = validate_int_arg(raw_step, what)
    except TypeError:
        raise ValueError(f"{what} must be an int, got {raw_step!r}") from None
    if step < 0:
        raise ValueError(f"{what} must be non-negative, got {step}")
    return step


def _parse_header_step(header: Mapping[str, Any], directory: str) -> int:
    if "step" not in header:
        raise ValueError(f"checkpoint header in {directory!r} is missing required 'step' field")
    return _validate_step(header["step"], what=f"checkpoint header 'step' in {directory!r}")


def _validate_header(expected: Mapping[str, Any], saved: Mapping[str, Any], directory: str) -> None:
    _parse_header_step(saved, directory)
    mismatches: list[str] = []
    for key, value in expected.items():
        if key in ("step", "tt_metal_version"):
            continue
        if key not in saved:
            mismatches.append(f"{key}: missing (expected {value!r})")
        elif not _json_equal(saved[key], value):
            mismatches.append(f"{key}: saved {saved[key]!r} != expected {value!r}")
    if mismatches:
        raise ValueError(f"checkpoint header in {directory!r} does not match expected header: " + "; ".join(mismatches))


@dataclass
class DcpCheckpointing:
    """Save and resume ``SFTTrainer`` runs into a checkpoint directory with dcp.

    Attributes:
        header: JSON-encodable fields every checkpoint's header carries (alongside the managed ``step`` and
            ``tt_metal_version`` keys) and that ``load`` verifies match the checkpoint's stored header before
            restoring state. ``step`` and ``tt_metal_version`` are always overwritten by ``save`` and excluded from
            equality matching in ``load``.
        trainable_only: Save and load only the parameters that require a gradient (dcp's ``trainable_only``).
        overwrite: When ``True`` (default), ``save`` atomically replaces an existing complete checkpoint (or empty
            directory) at its target path while refusing non-empty non-checkpoint directories, files, and symlinks.
            Pass ``False`` to refuse overwriting any existing destination.
        ranks: Optional sorted list of MPI world ranks participating in the checkpoint collective (``None`` uses every
            rank in the current distributed context). Useful when non-training ranks (e.g. rollout workers) share the
            MPI world.
    """

    header: dict[str, Any] = field(default_factory=dict)
    trainable_only: bool = False
    overwrite: bool = True
    ranks: list[int] | None = None
    _warned_stateless_save: bool = field(default=False, init=False, repr=False, compare=False)
    _warned_stateless_load: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.header, Mapping):
            raise TypeError(f"header must be a mapping, got {type(self.header).__name__}")
        self.header = dcp.check_json("header", self.header)
        if not isinstance(self.trainable_only, bool):
            raise TypeError(f"trainable_only must be a bool, got {type(self.trainable_only).__name__}")
        if not isinstance(self.overwrite, bool):
            raise TypeError(f"overwrite must be a bool, got {type(self.overwrite).__name__}")

    def _prepare_save(self, trainer: Any, directory: str | os.PathLike[str]) -> tuple[str, Any, Any, dict[str, Any]]:
        step = _validate_step(trainer.step, what="trainer.step")
        target = resolve_str_path(directory, "directory")
        loader = _stateful(trainer.train_dataloader)
        scheduler = _stateful(getattr(trainer, "lr_scheduler", None) or getattr(trainer, "scheduler", None))
        header = {**self.header, "step": step, "tt_metal_version": tt_metal_version()}
        return target, loader, scheduler, header

    def save(self, trainer: Any, directory: str | os.PathLike[str]) -> str:
        """Save the trainer's state at its current step into the checkpoint *directory*; returns it."""
        group = _coordinator.current_group(self.ranks)
        target, loader, scheduler, header = group.phase(
            "preparing the checkpoint", lambda: self._prepare_save(trainer, directory)
        )
        group.agree("trainer.step", _coordinator.state_hash(header["step"]), shown=header["step"])
        save_kwargs: dict[str, Any] = {
            "model": trainer.model,
            "optimizer": trainer.optimizer,
            "dataloader": loader,
            "header": header,
            "overwrite": self.overwrite,
            "trainable_only": self.trainable_only,
        }
        if scheduler is not None:
            save_kwargs["scheduler"] = scheduler
        if self.ranks is not None:
            save_kwargs["ranks"] = self.ranks
        dcp.save(target, **save_kwargs)
        if loader is None and trainer.train_dataloader is not None and not self._warned_stateless_save:
            self._warned_stateless_save = True
            logger.warning(
                "train_dataloader (%s) does not implement stateful get_state_dict/set_state_dict methods; "
                "checkpoint will not record dataloader position and resuming will restart from batch 0",
                type(trainer.train_dataloader).__name__,
            )
        return target

    def load(self, trainer: Any, directory: str | os.PathLike[str]) -> int:
        """Restore the trainer's state from the checkpoint *directory*; returns its step."""
        loader = _stateful(trainer.train_dataloader)
        scheduler = _stateful(getattr(trainer, "lr_scheduler", None) or getattr(trainer, "scheduler", None))
        load_kwargs: dict[str, Any] = {
            "model": trainer.model,
            "optimizer": trainer.optimizer,
            "dataloader": loader,
            "rng": True,
            "trainable_only": self.trainable_only,
            "validate_header": lambda header: _validate_header(self.header, header, os.fspath(directory)),
        }
        if scheduler is not None:
            load_kwargs["scheduler"] = scheduler
        if self.ranks is not None:
            load_kwargs["ranks"] = self.ranks
        result = dcp.load(directory, **load_kwargs)
        if (
            loader is None
            and trainer.train_dataloader is not None
            and ("dataloader" in result.train_state or "dataloader_ranks" in result.train_state)
            and not self._warned_stateless_load
        ):
            self._warned_stateless_load = True
            logger.warning(
                "checkpoint %r holds saved dataloader state, but train_dataloader (%s) does not implement "
                "stateful get_state_dict/set_state_dict methods; resuming will restart from batch 0",
                result.path,
                type(trainer.train_dataloader).__name__,
            )
        return _parse_header_step(result.header, result.path)
