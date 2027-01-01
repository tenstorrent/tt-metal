# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Resumable ``SFTTrainer`` checkpoints with ``ttml.distributed_checkpointing``.

``DcpCheckpointing`` is a ``checkpoint_saver`` / ``checkpoint_loader`` pair. Each save is a dcp step directory
(``<checkpoint_dir>/<prefix>_step_<N>``) holding the model, the optimizer state, the dataloader's position (when the
dataloader implements stateful ``get_state_dict`` / ``set_state_dict``) and every random generator, so a run resumes
where it stopped, on the mesh it was saved on or another one (see the ``ttml.distributed_checkpointing`` docstring for
the few layouts that reshard only between equal sizes). The header records the managed ``step``,
``tt_metal_version``, and ``metrics`` keys alongside whatever caller fields are in ``header`` (the run's config, the
model's), and ``load`` checks that every caller key in ``header`` (excluding ``step``, ``tt_metal_version``, and
``metrics``) matches the checkpoint's stored header before mutating state.

    io = DcpCheckpointing(header={"model_config": ...}, trainable_only=True, keep_last=2)
    trainer = SFTTrainer(..., checkpoint_saver=io.saver, checkpoint_loader=io.load)
    if (latest := io.latest(config.checkpoint_dir, config.checkpoint_prefix)) is not None:
        trainer.load_checkpoint(latest)

With ``trainable_only`` a run saves only the parameters that take a gradient, with their optimizer state: a LoRA run
writes its adapters, not the frozen base it loads from elsewhere at every start.

Each header also holds ``metrics``, the trainer's ``metrics`` when it saved: ``train_loss``, ``val_loss`` with the
``val_step`` it was measured at, and whatever a callback adds (a callback computing a metric less often than every step
should also set ``<name>_step`` to the measured step so stale values do not rank intervening saves). ``keep_best``
keeps the checkpoints with the best ``best_metric`` measured at their own step, next to the newest ``keep_last``.

``saver`` is ``save`` on the step directory followed by rotation. A caller that lays its checkpoints out another way
(for example storing DCP state in a subdirectory next to exported adapter or model files) calls ``save`` and ``load``
directly with its own directory.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Optional

import numpy as np
import ttnn

import ttml.distributed_checkpointing as dcp
from ttml.common.utils import (
    resolve_str_path,
    tt_metal_version,
    validate_int_arg,
    validate_non_empty_str,
    validate_positive_int,
)
from ttml.datasets import TTMLDataloader
from ttml.distributed_checkpointing import _coordinator, _index

logger = logging.getLogger(__name__)
_AUTO_DIR = object()

# The metrics SFTTrainer records itself: the train loss at each step, the validation loss at each validation.
TRAINER_METRICS = ("train_loss", "val_loss")


def _finite_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        out = float(value)
    except OverflowError:
        return None
    return out if math.isfinite(out) else None


def _json_metric(value: Any, _seen: set[int]) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in _seen:
            raise dcp.CheckpointError("trainer.metrics contains a cyclic container")
        _seen.add(obj_id)
        try:
            return {k: _json_metric(v, _seen) for k, v in value.items()}
        finally:
            _seen.remove(obj_id)
    if isinstance(value, (list, tuple)):
        obj_id = id(value)
        if obj_id in _seen:
            raise dcp.CheckpointError("trainer.metrics contains a cyclic container")
        _seen.add(obj_id)
        try:
            return [_json_metric(item, _seen) for item in value]
        finally:
            _seen.remove(obj_id)
    return value


def recorded_metrics(trainer: Any) -> dict:
    """The trainer's ``metrics`` as a checkpoint records them: recursively converts numpy scalars to Python values and
    non-finite floats to ``None``, for strict JSON."""
    raw = getattr(trainer, "metrics", None)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise dcp.CheckpointError(f"trainer.metrics must be a mapping, got {type(raw).__name__}")
    seen: set[int] = set()
    return {name: _json_metric(value, seen) for name, value in raw.items()}


def measured_at(metrics: Mapping[str, Any], step: int, name: str) -> Optional[float]:
    """Metric *name* of a checkpoint of *step*, from the metrics it recorded; None when it has no finite number for
    it. A validation loss counts only at the step it was measured at (``val_step``), and any custom metric paired with
    a ``<name>_step`` stamp counts only at that step."""
    if not isinstance(metrics, Mapping):
        return None
    out = _finite_float(metrics.get(name))
    if out is None:
        return None
    if name == "val_loss":
        val_step = metrics.get("val_step")
        if isinstance(val_step, bool) or val_step != step:
            return None
    step_key = f"{name}_step"
    if step_key in metrics:
        stamp = metrics.get(step_key)
        if isinstance(stamp, bool) or stamp != step:
            return None
    return out


def _validate_selection_policy(keep_last: Optional[int], keep_best: Optional[int], mode: str) -> None:
    if mode not in ("min", "max"):
        raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
    if keep_last is not None:
        validate_positive_int(keep_last, what="keep_last")
    if keep_best is not None:
        validate_positive_int(keep_best, what="keep_best")


def _top_best_steps(entries: list[tuple[int, Optional[float]]], keep_best: int, mode: str) -> set[int]:
    measured = []
    for step, metric in entries:
        val = _finite_float(metric)
        if val is not None:
            measured.append((val, step))
    measured.sort(key=lambda entry: entry[0], reverse=(mode == "max"))
    return {step for _, step in measured[:keep_best]}


def select_checkpoints(
    entries: Iterable[tuple[int, Optional[float]]],
    keep_last: Optional[int],
    keep_best: Optional[int],
    mode: Literal["min", "max"] = "min",
) -> set[int]:
    """The steps to keep of a run's checkpoints, ``(step, metric)`` each (None when the metric was not measured at that
    step): the newest ``keep_last``, the ``keep_best`` best by the metric, and always the newest, which a resume needs.
    A metric that isn't a finite number never ranks. With neither ``keep_last`` nor ``keep_best``, every step."""
    _validate_selection_policy(keep_last, keep_best, mode)
    by_step: dict[int, Optional[float]] = {}
    for step, metric in entries:
        val = _finite_float(metric)
        prev = by_step.get(step)
        if step not in by_step or (
            val is not None and (prev is None or ((val > prev) if mode == "max" else (val < prev)))
        ):
            by_step[step] = val
    deduped = sorted(by_step.items(), key=lambda entry: entry[0])
    if keep_last is None and keep_best is None:
        return {step for step, _ in deduped}
    keep = {deduped[-1][0]} if deduped else set()
    if keep_last is not None:
        keep.update(step for step, _ in deduped[-keep_last:])
    if keep_best is not None:
        keep.update(_top_best_steps(deduped, keep_best, mode))
    return keep


def validated_save(
    eval_interval: int,
    eval_on_end: bool,
    save_every: Optional[int],
    save_last: bool,
    total_steps: int,
    *,
    start_step: int = 1,
) -> bool:
    """Whether a run over steps ``[start_step, total_steps]`` validates a step it saves, which is where a ``val_loss``
    ranks a checkpoint: a step on both intervals, or the last step when it is both validated (at the end, or on the
    interval) and saved."""
    if total_steps <= 0 or start_step > total_steps:
        return False
    eval_every = eval_interval if eval_interval > 0 else 0
    every = save_every if (save_every is not None and save_every > 0) else 0
    if eval_every and every:
        step_lcm = math.lcm(eval_every, every)
        first_hit = ((max(1, start_step) + step_lcm - 1) // step_lcm) * step_lcm
        if first_hit <= total_steps:
            return True
    last_validated = eval_on_end or bool(eval_every and total_steps % eval_every == 0)
    last_saved = save_last or bool(every and total_steps % every == 0)
    return last_validated and last_saved


def _remove_dcp_dir(path: str) -> None:
    """Uncommit a DCP directory by unlinking ``index.json`` before deleting shards, logging any failure."""
    index_path = os.path.join(path, _index.INDEX_NAME)
    try:
        os.unlink(index_path)
    except FileNotFoundError:
        pass
    except OSError as error:
        logger.warning("failed to unlink %s during checkpoint rotation: %s", index_path, error)
        return

    def _on_error(_func, target, exc_info) -> None:
        logger.warning("failed to remove %s during checkpoint rotation: %s", target, exc_info[1])

    shutil.rmtree(path, onerror=_on_error)


def rotate_checkpoints(
    step_paths: Iterable[tuple[int, str | os.PathLike[str]]],
    *,
    keep_last: Optional[int],
    keep_best: Optional[int],
    best_metric: str,
    best_mode: Literal["min", "max"],
    read_metrics: Callable[[str], Mapping[str, Any]],
    keep: str | os.PathLike[str] | None = None,
    remove: Optional[Callable[[str], None]] = None,
) -> None:
    """Delete complete checkpoints that :func:`select_checkpoints` drops, deduplicating duplicate step directories and
    skipping *read_metrics* when *keep_best* is ``None``. Never deletes *keep* (the just-saved checkpoint)."""
    _validate_selection_policy(keep_last, keep_best, best_mode)
    if keep_last is None and keep_best is None:
        return
    keep_real = os.path.realpath(os.fspath(keep)) if keep is not None else None
    remover = remove if remove is not None else (lambda p: shutil.rmtree(p, ignore_errors=True))
    paths: dict[int, list[str]] = {}
    metrics_by_step: dict[int, Optional[float]] = {}
    for step, raw_path in step_paths:
        path = os.fspath(raw_path)
        paths.setdefault(step, []).append(path)
        if keep_best is not None:
            val = measured_at(read_metrics(path), step, best_metric)
            prev = metrics_by_step.get(step)
            if prev is None or (val is not None and ((val > prev) if best_mode == "max" else (val < prev))):
                metrics_by_step[step] = val
        else:
            metrics_by_step.setdefault(step, None)
    keep_steps = (
        {step for step, cands in paths.items() if any(os.path.realpath(p) == keep_real for p in cands)}
        if keep_real is not None
        else set()
    )
    if keep_steps:
        recency = keep_last if keep_last is not None else 1
        other_steps = sorted(step for step in metrics_by_step if step not in keep_steps)
        keep_others = max(0, recency - len(keep_steps))
        selected = set(keep_steps) | (set(other_steps[-keep_others:]) if keep_others > 0 else set())
        if keep_best is not None:
            selected.update(_top_best_steps(sorted(metrics_by_step.items()), keep_best, best_mode))
    else:
        selected = select_checkpoints(metrics_by_step.items(), keep_last, keep_best, best_mode)
    for step, candidates in paths.items():
        if step not in selected:
            for path in candidates:
                if keep_real is None or os.path.realpath(path) != keep_real:
                    remover(path)


def unrecorded_metric(trainer: Any, name: str) -> Optional[str]:
    """Why no checkpoint can rank by metric *name*: it is neither one the trainer records itself (``train_loss``,
    ``val_loss``) nor one in its ``metrics`` now, which a callback sets. None when it is one of those."""
    raw = getattr(trainer, "metrics", None)
    extra = raw.keys() if isinstance(raw, Mapping) else ()
    recorded = set(TRAINER_METRICS) | set(extra)
    if name in recorded:
        return None
    return (
        f"best_metric {name!r} is not a metric the trainer records ({', '.join(sorted(recorded))} so far): until a "
        "callback sets it in trainer.metrics, no checkpoint ranks by it, so keep_best keeps none and only the newest "
        "(and keep_last's) stay"
    )


def _unvalidated_val_loss_warning(trainer: Any, *, start_step: int = 1) -> Optional[str]:
    """Warning when standalone ``DcpCheckpointing`` ranks by ``val_loss`` on a trainer that never validates a saved
    step (or has no ``eval_dataloader``)."""
    if getattr(trainer, "eval_dataloader", None) is None:
        return (
            "best_metric 'val_loss' has no eval_dataloader on the trainer: no checkpoint will rank by val_loss, so "
            "keep_best will keep only the newest (and keep_last's)"
        )
    cfg = getattr(trainer, "config", None)
    if cfg is None:
        return None
    eval_interval = getattr(cfg, "eval_interval", 0) or 0
    eval_on_end = bool(getattr(cfg, "eval_on_end", False))
    save_interval = getattr(cfg, "save_interval", None)
    save_on_end = bool(getattr(cfg, "save_on_end", False))
    max_steps = getattr(cfg, "max_steps", None)
    if isinstance(max_steps, int) and not isinstance(max_steps, bool) and max_steps > 0:
        if not validated_save(eval_interval, eval_on_end, save_interval, save_on_end, max_steps, start_step=start_step):
            return (
                "best_metric 'val_loss' never overlaps a validated step with a saved step in this run "
                f"(eval_interval={eval_interval}, eval_on_end={eval_on_end}, save_interval={save_interval}, "
                f"save_on_end={save_on_end}, max_steps={max_steps}): no checkpoint will rank by val_loss, so "
                "keep_best will keep only the newest (and keep_last's)"
            )
    return None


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


_MISSING = object()


def header_differences(saved: Any, expected: Any, field: str = "") -> list[str]:
    """Compare two JSON-normalized header values and return nested field-path mismatch descriptions."""
    if isinstance(saved, Mapping) and isinstance(expected, Mapping):
        found: list[str] = []
        for key in sorted(set(saved) | set(expected), key=str):
            sub = f"{field}.{key}" if field else str(key)
            s_val = saved.get(key, _MISSING)
            e_val = expected.get(key, _MISSING)
            if s_val is _MISSING:
                found.append(f"{sub}: missing (expected {e_val!r})")
            elif e_val is _MISSING:
                found.append(f"{sub}: saved {s_val!r} (missing now)")
            else:
                found += header_differences(s_val, e_val, sub)
        return found
    if isinstance(saved, (list, tuple)) and isinstance(expected, (list, tuple)):
        if len(saved) != len(expected):
            return [f"{field}: saved {list(saved)!r} != expected {list(expected)!r}"]
        found = []
        for idx, (s_item, e_item) in enumerate(zip(saved, expected)):
            found += header_differences(s_item, e_item, f"{field}[{idx}]")
        return found
    if isinstance(saved, bool) != isinstance(expected, bool) or saved != expected:
        return [f"{field}: saved {saved!r} != expected {expected!r}"]
    return []


def _is_coordinator() -> bool:
    """True on rank 0 of the active distributed context (or when no distributed context is initialized)."""
    if not ttnn.distributed_context_is_initialized():
        return True
    return int(ttnn.distributed_context_get_rank()) == 0


def validate_step(raw_step: Any, *, what: str) -> int:
    try:
        step = validate_int_arg(raw_step, what)
    except TypeError:
        raise ValueError(f"{what} must be an int, got {raw_step!r}") from None
    if step < 0:
        raise ValueError(f"{what} must be non-negative, got {step}")
    return step


def parse_header_step(header: Mapping[str, Any], directory: str) -> int:
    if "step" not in header:
        raise ValueError(f"checkpoint header in {directory!r} is missing required 'step' field")
    return validate_step(header["step"], what=f"checkpoint header 'step' in {directory!r}")


_MANAGED_HEADER_KEYS = frozenset({"step", "tt_metal_version", "metrics"})


def _list_complete_checkpoints(scan_dir: str, expected_prefix: str) -> list[tuple[int, str]]:
    """Return ``(step, path)`` pairs for complete non-symlink DCP checkpoints matching *expected_prefix*."""
    if not os.path.isdir(scan_dir):
        return []
    step_paths: list[tuple[int, str]] = []
    for name in sorted(os.listdir(scan_dir)):
        parsed = dcp.parse_dir_name(name)
        path = os.path.join(scan_dir, name)
        if parsed is not None and parsed[0] == expected_prefix and not os.path.islink(path) and dcp.is_complete(path):
            step_paths.append((parsed[1], path))
    return step_paths


def _read_header_metrics(path: str) -> Mapping[str, Any]:
    try:
        raw = dcp.read_header(path).get("metrics")
    except (dcp.CheckpointError, OSError):
        return {}
    return raw if isinstance(raw, Mapping) else {}


def validate_header(expected: Mapping[str, Any], saved: Mapping[str, Any], directory: str) -> None:
    parse_header_step(saved, directory)
    mismatches: list[str] = []
    for key, value in expected.items():
        if key in _MANAGED_HEADER_KEYS:
            continue
        if key not in saved:
            mismatches.append(f"{key}: missing (expected {value!r})")
        else:
            mismatches += header_differences(saved[key], value, str(key))
    if mismatches:
        raise ValueError(f"checkpoint header in {directory!r} does not match expected header: " + "; ".join(mismatches))


@dataclass
class DcpCheckpointing:
    """Save and resume ``SFTTrainer`` runs with dcp. Pass ``saver`` and ``load`` to the trainer.

    Attributes:
        header: JSON-encodable fields every checkpoint's header carries (alongside the managed ``step``,
            ``tt_metal_version``, and ``metrics`` keys) and that ``load`` verifies match the checkpoint's stored
            header before restoring state. ``step``, ``tt_metal_version``, and ``metrics`` are always overwritten by
            ``save`` and excluded from equality matching in ``load``.
        metadata: Optional informational JSON-encodable header fields written on ``save`` (e.g. non-identity run
            settings for logging what changed on resume) that ``load`` does not require to match.
        trainable_only: Save and load only the parameters that require a gradient (dcp's ``trainable_only``).
        overwrite: When ``True`` (default), ``save`` atomically replaces an existing complete checkpoint (or empty
            directory) at its target path while refusing non-empty non-checkpoint directories, files, and symlinks.
            Pass ``False`` to refuse overwriting any existing destination.
        keep_last: Keep the newest this many checkpoints of the run; None keeps all (unless ``keep_best`` is set).
        keep_best: Also keep this many with the best ``best_metric``, measured at their own step; the newest is always
            kept.
        best_metric: The name in the trainer's ``metrics`` that ranks checkpoints: ``val_loss`` (the default), or one
            a callback sets (a callback computing a metric less often than every step should also set
            ``trainer.metrics[f"{name}_step"] = step``). One the trainer doesn't record by the first save—or
            ``val_loss`` when no saved step is validated—is logged as a warning: no checkpoint would rank by it.
        best_mode: ``"min"`` when lower is better, ``"max"`` otherwise.
    """

    header: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    trainable_only: bool = False
    overwrite: bool = True
    keep_last: int | None = None
    keep_best: int | None = None
    best_metric: str = "val_loss"
    best_mode: Literal["min", "max"] = "min"
    _warned_stateless_save: bool = field(default=False, init=False, repr=False, compare=False)
    _warned_stateless_load: bool = field(default=False, init=False, repr=False, compare=False)
    _metric_checked: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.header, Mapping):
            raise TypeError(f"header must be a mapping, got {type(self.header).__name__}")
        self.header = dcp.check_json("header", self.header)
        if not isinstance(self.metadata, Mapping):
            raise TypeError(f"metadata must be a mapping, got {type(self.metadata).__name__}")
        self.metadata = dcp.check_json("metadata", self.metadata)
        if overlap := sorted(set(self.metadata) & set(self.header)):
            raise ValueError(f"metadata key(s) {overlap} collide with header keys")
        if reserved := sorted(set(self.metadata) & _MANAGED_HEADER_KEYS):
            raise ValueError(f"metadata must not use reserved header key(s): {reserved}")
        if not isinstance(self.trainable_only, bool):
            raise TypeError(f"trainable_only must be a bool, got {type(self.trainable_only).__name__}")
        if not isinstance(self.overwrite, bool):
            raise TypeError(f"overwrite must be a bool, got {type(self.overwrite).__name__}")
        for name in ("keep_last", "keep_best"):
            value = getattr(self, name)
            if value is not None:
                validate_positive_int(value, what=name)
        validate_non_empty_str(self.best_metric, name="best_metric")
        if self.best_mode not in ("min", "max"):
            raise ValueError(f"best_mode must be 'min' or 'max', got {self.best_mode!r}")

    def _directory(self, trainer: Any) -> str:
        """Where the trainer's checkpoint of its current step goes."""
        step = validate_step(trainer.step, what="trainer.step")
        ckpt_dir = resolve_str_path(trainer.config.checkpoint_dir, "checkpoint_dir")
        prefix = trainer.config.checkpoint_prefix
        if prefix is not None:
            _index.validate_prefix(prefix)
        return os.path.join(ckpt_dir, dcp.step_dir_name(step, prefix or ""))

    def _prepare_save(self, trainer: Any, directory: Any) -> tuple[str, Any, dict[str, Any]]:
        step = validate_step(trainer.step, what="trainer.step")
        target = self._directory(trainer) if directory is _AUTO_DIR else resolve_str_path(directory, "directory")
        loader = _stateful(trainer.train_dataloader)
        header = {
            **self.metadata,
            **self.header,
            "step": step,
            "tt_metal_version": tt_metal_version(),
            "metrics": recorded_metrics(trainer),
        }
        return target, loader, header

    def _save_impl(self, trainer: Any, directory: Any) -> str:
        group = _coordinator.current_group()
        target, loader, header = group.phase("preparing the checkpoint", lambda: self._prepare_save(trainer, directory))
        group.agree("trainer.step", _coordinator.state_hash(header["step"]), shown=header["step"])
        dcp.save(
            target,
            model=trainer.model,
            optimizer=trainer.optimizer,
            dataloader=loader,
            header=header,
            overwrite=self.overwrite,
            trainable_only=self.trainable_only,
        )
        if loader is None and trainer.train_dataloader is not None and not self._warned_stateless_save:
            self._warned_stateless_save = True
            logger.warning(
                "train_dataloader (%s) does not implement stateful get_state_dict/set_state_dict methods; "
                "checkpoint will not record dataloader position and resuming will restart from batch 0",
                type(trainer.train_dataloader).__name__,
            )
        return target

    def save(self, trainer: Any, directory: str | os.PathLike[str]) -> str:
        """Save the trainer's state at its current step into the checkpoint *directory*; returns it."""
        return self._save_impl(trainer, directory)

    def load(self, trainer: Any, directory: str | os.PathLike[str]) -> int:
        """Restore the trainer's state from the checkpoint *directory*; returns its step."""
        loader = _stateful(trainer.train_dataloader)
        result = dcp.load(
            directory,
            model=trainer.model,
            optimizer=trainer.optimizer,
            dataloader=loader,
            rng=True,
            trainable_only=self.trainable_only,
            validate_header=lambda header: validate_header(self.header, header, os.fspath(directory)),
        )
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
        return parse_header_step(result.header, result.path)

    def saver(self, trainer: Any, path: str | None = None) -> str:
        """The trainer's ``checkpoint_saver``: ``save`` into the step's directory under its ``checkpoint_dir``, then
        rotate; returns the directory. *path* (the file name the trainer proposes) is ignored: a dcp checkpoint is a
        directory named by the step."""
        directory = self._save_impl(trainer, _AUTO_DIR)
        if self.keep_best is not None and not self._metric_checked and _is_coordinator():
            self._metric_checked = True  # at the first save
            problem = unrecorded_metric(trainer, self.best_metric)
            if problem is None and self.best_metric == "val_loss":
                raw_step = getattr(trainer, "step", 0)
                step = raw_step if isinstance(raw_step, int) and not isinstance(raw_step, bool) and raw_step > 0 else 0
                has_measured = step > 0 and measured_at(recorded_metrics(trainer), step, "val_loss") is not None
                if not has_measured and step > 1:
                    scan_dir = os.path.dirname(os.path.abspath(directory))
                    prefix = getattr(getattr(trainer, "config", None), "checkpoint_prefix", None) or ""
                    for prev_step, prev_path in _list_complete_checkpoints(scan_dir, prefix):
                        if measured_at(_read_header_metrics(prev_path), prev_step, "val_loss") is not None:
                            has_measured = True
                            break
                if not has_measured:
                    problem = _unvalidated_val_loss_warning(trainer, start_step=step + 1 if step > 0 else 1)
            if problem is not None:
                logger.warning(problem)
        if self.keep_last is not None or self.keep_best is not None:
            self._rotate(trainer.config.checkpoint_dir, trainer.config.checkpoint_prefix, keep=directory)
        return directory

    @staticmethod
    def latest(checkpoint_dir: str | os.PathLike[str], prefix: str | None = "") -> str | None:
        """The newest complete checkpoint of a run in *checkpoint_dir*, or None; a save cut short is skipped."""
        resolved = resolve_str_path(checkpoint_dir, "checkpoint_dir")
        if prefix is not None:
            _index.validate_prefix(prefix)
        return dcp.find_latest(resolved, prefix or "")

    def _rotate(
        self, checkpoint_dir: str, prefix: str | None = "", *, keep: str | os.PathLike[str] | None = None
    ) -> None:
        """Delete the run's complete checkpoints that ``select_checkpoints`` doesn't keep, from the active context's
        coordinator rank only (the directory is shared). Symlinks and *keep* (the just-saved checkpoint) are preserved.
        """
        if not _is_coordinator():
            return
        expected_prefix = prefix or ""
        keep_abs = os.path.abspath(os.fspath(keep)) if keep is not None else None
        scan_dir = os.path.dirname(keep_abs) if keep_abs is not None else (checkpoint_dir or ".")
        step_paths = _list_complete_checkpoints(scan_dir, expected_prefix)

        rotate_checkpoints(
            step_paths,
            keep_last=self.keep_last,
            keep_best=self.keep_best,
            best_metric=self.best_metric,
            best_mode=self.best_mode,
            read_metrics=_read_header_metrics,
            keep=keep,
            remove=_remove_dcp_dir,
        )
