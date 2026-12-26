# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A run's checkpoints: their settings, the three formats, rotation, and resuming from one.

Checkpoints go to ``<training_config.checkpoint_dir>/ckpt-step-<N>``, every ``training_config.model_save_interval``
steps, in the format ``checkpoint.format`` names: a PEFT adapter (``peft``, a LoRA run), a HuggingFace model directory
(``hf``, a full fine-tune) or the dcp state alone (``tt``). Each also holds a ``trainer_state.json``: the step, its
epoch, its train loss and validation loss (None when the step wasn't validated), the trainer's ``metrics`` and the
base model (when applicable); and a ``dataset_metadata.json`` with what the data provider records (the prompt template
the data was rendered with, which a server applies at inference), when it records anything.

A checkpoint with the dcp state (``state/``: every ``tt`` one, and a ``peft`` or ``hf`` one with ``resume_state``) is
one a run resumes from. Its header records the strategy's ``resume_identity``: a run resumes from the newest such
checkpoint in its ``checkpoint_dir`` only when that record matches its config, checked from the header alone before a
device opens. ``keep_last`` and ``keep_best`` rotate the checkpoints after each save. ``keep_best`` by ``val_loss`` is
refused before a device opens when no step the run saves is one it validates: no checkpoint would rank.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional

import ttml.distributed_checkpointing as dcp
from ttml.common.utils import resolve_str_path, tt_metal_version, validate_non_empty_str, validate_positive_int
from ttml.trainers import DcpCheckpointing
from ttml.trainers.dcp_checkpointing import (
    measured_at,
    recorded_metrics,
    rotate_checkpoints,
    unrecorded_metric,
    validated_save,
)

if TYPE_CHECKING:
    from ttml.modules import LoraConfig

    from .config import RunSettings
    from .data import DatasetProvider
    from .model import BuiltModel, ModelProvider

logger = logging.getLogger(__name__)

STATE_DIR = "state"
TRAINER_STATE = "trainer_state.json"
DATASET_METADATA = "dataset_metadata.json"
STEP_PREFIX = "ckpt-step-"
IDENTITY = "job"  # the state header's record of resume_identity

# Strict allowlist for re-applying mutable optimizer hyperparameters on resume (never resets progress scalars like
# "steps", "param_groups.0.steps", "loss_scale", or per-parameter state in custom Python optimizers).
_PARAM_GROUP_OPTION_RE = re.compile(
    r"^param_groups\.\d+\.(?:lr|initial_lr|beta1|beta2|epsilon|weight_decay|momentum|dampening)$"
)
_TOP_LEVEL_CONFIG_SCALARS = frozenset({"stochastic_rounding", "nesterov", "ns_steps"})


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
    ``output_dir`` that holds one resumes from the newest. ``keep_last`` and ``keep_best`` rotate them."""

    output_dir: str
    format: str  # "peft", "hf" or "tt"
    every: Optional[int] = None
    save_last: bool = True
    resume_state: bool = False
    keep_last: Optional[int] = None
    # The base model an adapter applies to, as adapter_config.json names it; by default the model provider's name.
    base_model_name_or_path: Optional[str] = None
    # Also keep this many with the best best_metric, measured at their own step; the newest is always kept.
    keep_best: Optional[int] = None
    # The trainer metric that ranks them (val_loss, or one a callback sets in trainer.metrics — set <name>_step too
    # when computed less often than every step), and which way is better.
    best_metric: str = "val_loss"
    best_mode: str = "min"  # "min" or "max"

    @property
    def saves_state(self) -> bool:
        """Whether each checkpoint holds the dcp state a run resumes from."""
        return self.format == "tt" or self.resume_state


_MISSING = object()
_CHECKPOINT_FORMATS = frozenset({"peft", "hf", "tt"})


def optimizer_identity(optimizer: Mapping[str, Any]) -> dict[str, Any]:
    """Canonical structural optimizer fields that govern which state tensors exist on disk."""
    opt_type = optimizer.get("type")
    identity: dict[str, Any] = {"type": opt_type}
    for flag in ("amsgrad", "kahan_summation"):
        if bool(optimizer.get(flag, False)):
            identity[flag] = True
    is_sgd = opt_type in ("SGD", "SGDComposite")
    top_momentum = bool(optimizer.get("momentum", 0.0)) if is_sgd else False
    if top_momentum:
        identity["has_momentum"] = True
    raw_groups = optimizer.get("param_groups")
    if isinstance(raw_groups, list) and raw_groups:
        if is_sgd:
            identity["param_groups"] = [
                {
                    "modules": g.get("modules"),
                    "has_momentum": bool(g.get("momentum", optimizer.get("momentum", 0.0))),
                }
                if isinstance(g, Mapping)
                else g
                for g in raw_groups
            ]
        else:
            identity["param_groups"] = [g.get("modules") if isinstance(g, Mapping) else g for g in raw_groups]
    if opt_type == "MuonWithAdamW":
        adamw_modules = optimizer.get("adamw_modules")
        if adamw_modules is not None:
            if isinstance(adamw_modules, (list, tuple, set, frozenset)) and all(
                isinstance(m, str) for m in adamw_modules
            ):
                from ttml.common.muon_optimizer import DEFAULT_ADAMW_MODULES

                normalized = sorted(set(adamw_modules))
                if normalized != sorted(DEFAULT_ADAMW_MODULES):
                    identity["adamw_modules"] = normalized
            else:
                identity["adamw_modules"] = adamw_modules
        # Match MuonWithAdamW's effective sub-optimizer defaults (ttml/common/muon_optimizer.py).
        for subkey, sub_defaults in (
            ("adamw", {"type": "AdamW"}),
            ("muon", {"type": "MuonComposite", "momentum": 0.95}),
        ):
            if isinstance(optimizer.get(subkey), Mapping):
                sub_type = sub_defaults["type"]
                nested = optimizer_identity({**sub_defaults, **optimizer[subkey]})
                if nested.get("type") == sub_type:
                    nested.pop("type", None)
                if nested:
                    identity[subkey] = nested
    return identity


def precision_identity(precision: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    if not precision:
        return None
    from ttml.common.utils import _precision_block_as_yaml

    raw = _precision_block_as_yaml(precision)
    normalized = {k: v for k, v in raw.items() if v is not None} if raw else {}
    return normalized or None


def validate_checkpoint_format(
    fmt: Any, *, has_lora: bool, where: str = "checkpoint", lora_where: str = "lora settings"
) -> str:
    """Verify *fmt* is a known checkpoint format and suits whether the run trains LoRA adapters."""
    if fmt not in _CHECKPOINT_FORMATS:
        raise ValueError(f"{where}.format must be one of {sorted(_CHECKPOINT_FORMATS)}, got {fmt!r}")
    if fmt == "peft" and not has_lora:
        raise ValueError(f"{where}.format 'peft' writes a LoRA adapter, so it needs {lora_where}")
    if fmt == "hf" and has_lora:
        raise ValueError(
            f"{where}.format 'hf' writes a full model, and a LoRA run's adapters are not merged into it: "
            "use 'peft' for the adapter or 'tt' for the dcp state"
        )
    return fmt


def _differences(saved: Any, now: Any, field: str = "") -> list[str]:
    if isinstance(saved, dict) and isinstance(now, dict):
        found = []
        for key in sorted(set(saved) | set(now)):
            sub = f"{field}.{key}" if field else key
            s_val = saved.get(key, _MISSING)
            n_val = now.get(key, _MISSING)
            if s_val is _MISSING:
                found.append(f"{sub}: missing when it was saved, {n_val!r} now")
            elif n_val is _MISSING:
                found.append(f"{sub}: {s_val!r} when it was saved, missing now")
            else:
                found += _differences(s_val, n_val, sub)
        return found
    if isinstance(saved, list) and isinstance(now, list):
        if len(saved) != len(now):
            return [f"{field}: {saved!r} when it was saved, {now!r} now"]
        found = []
        for idx, (s_item, n_item) in enumerate(zip(saved, now)):
            found += _differences(s_item, n_item, f"{field}[{idx}]")
        return found
    if isinstance(saved, bool) != isinstance(now, bool) or saved != now:
        return [f"{field}: {saved!r} when it was saved, {now!r} now"]
    return []


def _read_state_metrics(path: str) -> Mapping[str, Any]:
    """Read ``metrics`` from ``<path>/trainer_state.json``, returning ``{}`` when missing, corrupt, or non-object."""
    try:
        loaded = json.loads((Path(path) / TRAINER_STATE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(loaded, Mapping):
        return {}
    raw = loaded.get("metrics")
    return raw if isinstance(raw, Mapping) else {}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    try:
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def _is_config_scalar_key(path: tuple[str, ...]) -> bool:
    leaf = path[-1]
    return bool(_PARAM_GROUP_OPTION_RE.match(leaf) or leaf in _TOP_LEVEL_CONFIG_SCALARS)


def _snapshot_optimizer_config_scalars(optimizer: Any) -> dict[tuple[str, ...], Any]:
    """Capture the freshly built optimizer's hyperparameter scalars before ``dcp.load`` overwrites them."""
    if optimizer is None or not callable(getattr(optimizer, "get_state_dict", None)):
        return {}
    scalars: dict[tuple[str, ...], Any] = {}

    def walk(node: dict, path: tuple[str, ...]) -> None:
        for name, child in node.items():
            key_path = path + (str(name),)
            if isinstance(child, dict):
                walk(child, key_path)
            elif isinstance(child, (bool, int, float)) and _is_config_scalar_key(key_path):
                scalars[key_path] = child

    walk(optimizer.get_state_dict(), ())
    return scalars


def _apply_optimizer_config_scalars(optimizer: Any, scalars: dict[tuple[str, ...], Any]) -> None:
    """Re-install the new config's optimizer hyperparameters on top of the loaded moments and step count."""
    if not scalars or optimizer is None or not callable(getattr(optimizer, "set_state_dict", None)):
        return
    state = optimizer.get_state_dict()
    changed = False

    def walk(node: dict, path: tuple[str, ...]) -> None:
        nonlocal changed
        for name in list(node):
            child = node[name]
            key_path = path + (str(name),)
            if isinstance(child, dict):
                walk(child, key_path)
            elif key_path in scalars and isinstance(child, (bool, int, float)):
                desired = scalars[key_path]
                coerced = bool(desired) if isinstance(child, bool) else type(child)(desired)
                if node[name] != coerced:
                    node[name] = coerced
                    changed = True

    walk(state, ())
    if changed:
        optimizer.set_state_dict(state)


def _read_dataset_metadata(dataset: Any) -> Optional[dict[str, Any]]:
    """Validate and return *dataset*'s JSON metadata dict, or ``None`` when it records none."""
    meta_fn = getattr(dataset, "metadata", None)
    if not callable(meta_fn):
        return None
    raw_meta = meta_fn()
    if raw_meta is None:
        return None
    if not isinstance(raw_meta, Mapping):
        raise ValueError(f"dataset provider metadata() must return a mapping or None, got {type(raw_meta).__name__}")
    if not raw_meta:
        return None
    try:
        return dcp.check_json("dataset_metadata", dict(raw_meta))
    except dcp.CheckpointError as error:
        raise ValueError(f"dataset_metadata is not valid JSON: {error}") from error


class Checkpoints:
    """Strategy-agnostic checkpoint manager: the trainer's ``checkpoint_saver`` (``save``) and ``checkpoint_loader``
    (``load``), and the state to resume from (``find_resume``). Made with no device open: it refuses a format the
    model can't be saved in. ``built`` is set once the model is, and ``dataset`` to the data provider."""

    def __init__(
        self,
        settings: CheckpointSettings,
        identity: Mapping[str, Any],
        model: "ModelProvider",
        *,
        lora: Optional["LoraConfig"] = None,
        revision: Optional[str] = None,
        provider_name: Optional[str] = None,
    ) -> None:
        self.settings = settings
        try:
            out_str = resolve_str_path(settings.output_dir, "checkpoint.output_dir")
            validate_non_empty_str(out_str, name="checkpoint.output_dir")
        except TypeError as error:
            raise ValueError(f"checkpoint.output_dir must be a non-empty path, got {settings.output_dir!r}") from error
        self.output_dir = Path(out_str)
        if (self.output_dir.exists() or self.output_dir.is_symlink()) and not self.output_dir.is_dir():
            raise ValueError(f"checkpoint output_dir {str(self.output_dir)!r} exists and is not a directory")
        # As the header stores it: strict finite JSON validated up front before opening a device.
        try:
            self.identity = dcp.check_json(IDENTITY, dict(identity))
        except dcp.CheckpointError as error:
            raise ValueError(f"checkpoint identity is not valid JSON: {error}") from error
        for field_name in ("keep_last", "keep_best"):
            raw_keep = getattr(settings, field_name)
            if raw_keep is not None:
                try:
                    validate_positive_int(raw_keep, what=f"checkpoint.{field_name}")
                except TypeError as error:
                    raise ValueError(f"checkpoint.{field_name} must be a positive integer, got {raw_keep!r}") from error
        try:
            validate_non_empty_str(settings.best_metric, name="checkpoint.best_metric")
        except TypeError as error:
            raise ValueError(
                f"checkpoint.best_metric must be a non-empty string, got {settings.best_metric!r}"
            ) from error
        if settings.best_mode not in ("min", "max"):
            raise ValueError(f"checkpoint.best_mode must be 'min' or 'max', got {settings.best_mode!r}")
        self.lora = lora
        self.revision = revision
        fmt = validate_checkpoint_format(settings.format, has_lora=lora is not None, where="checkpoint")
        if fmt in ("peft", "hf") and not getattr(model, "exports_hf", False):
            who = provider_name or type(model).__name__
            raise ValueError(
                f"checkpoint.format {fmt!r} writes the model's HuggingFace form, which the {who!r} model provider "
                "doesn't give: save 'tt' checkpoints"
            )
        raw_base = settings.base_model_name_or_path
        if raw_base is not None:
            validate_non_empty_str(raw_base, name="checkpoint.base_model_name_or_path")
            self.base_model: Optional[str] = raw_base
        else:
            model_base = getattr(model, "base_model", None)
            self.base_model = model_base if (model_base is not None or fmt == "peft") else provider_name
        if fmt == "peft":
            if self.base_model is None:
                raise ValueError(
                    "checkpoint.format 'peft' needs checkpoint.base_model_name_or_path "
                    "(or a model provider with base_model)"
                )
            validate_non_empty_str(self.base_model, name="checkpoint.base_model_name_or_path")
        elif self.base_model is not None:
            validate_non_empty_str(self.base_model, name="checkpoint.base_model_name_or_path")
        self.built: Optional["BuiltModel"] = None
        self.dataset: Optional["DatasetProvider"] = None
        self._dcp_io: Optional[DcpCheckpointing] = None
        self._metric_checked = False  # whether best_metric was checked against the trainer's metrics (first save)

    def checkpoints(self) -> list[tuple[int, Path]]:
        """The run's checkpoint directories (excluding symlinks), oldest first."""
        found = []
        if self.output_dir.is_dir():
            for path in self.output_dir.iterdir():
                if path.is_symlink() or not path.is_dir() or not path.name.startswith(STEP_PREFIX):
                    continue
                step = path.name[len(STEP_PREFIX) :]
                if step.isascii() and step.isdigit():
                    found.append((int(step), path))
        return sorted(found)

    def _is_complete_checkpoint(self, path: Path) -> bool:
        if not (path / TRAINER_STATE).is_file():
            return False
        if self.settings.saves_state and not dcp.is_complete(str(path / STATE_DIR)):
            return False
        return True

    def latest_state(self) -> Optional[str]:
        """The newest committed checkpoint with a complete dcp state, or None."""
        for _, path in reversed(self.checkpoints()):
            if (path / TRAINER_STATE).is_file() and dcp.is_complete(str(path / STATE_DIR)):
                return str(path)
        return None

    def find_resume(self, total_steps: Optional[int] = None) -> Optional[str]:
        """The checkpoint to resume from, checked against the config from its header: the newest with a complete
        state, or None when there is none or the run saves no state. Raises ``ValueError`` for a state another model,
        optimizer or data saved; warns about one at or past the run's last step."""
        if not self.settings.saves_state or (latest := self.latest_state()) is None:
            return None
        header = dcp.read_header(os.path.join(latest, STATE_DIR))
        saved = header.get(IDENTITY)
        differences = _differences(saved, self.identity) if saved is not None else ["no ttml.jobs run saved it"]
        if differences:
            raise ValueError(
                f"{latest} holds a state this run can't resume:\n  "
                + "\n  ".join(differences)
                + f"\nTrain into another training_config.checkpoint_dir than {self.output_dir}, or with the settings it "
                "was saved with."
            )
        raw_step = header.get("step")
        if isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step < 0:
            raise ValueError(f"{latest} checkpoint header has invalid 'step': {raw_step!r}")
        if total_steps is not None and raw_step >= total_steps:
            logger.warning(
                "%s is at step %d, and the run ends at step %d: it has nothing left to train",
                latest,
                raw_step,
                total_steps,
            )
        return latest

    def check_ranking(
        self,
        run: "RunSettings",
        validates: bool,
        total_steps: int,
        *,
        resume_path: Optional[str] = None,
    ) -> None:
        """Refuse ``keep_best`` by ``val_loss`` when no checkpoint the run saves is validated (*validates*: the data
        has validation examples): none would rank, and each rotation would keep only the newest (and ``keep_last``'s),
        deleting the rest. Runs with no device open."""
        settings = self.settings
        if settings.keep_best is None or settings.best_metric != "val_loss":
            return
        start_step = 1
        if resume_path is not None:
            # If an existing complete checkpoint already has a measured val_loss, resume can still rank against it.
            if any(
                measured_at(_read_state_metrics(str(p)), s, "val_loss") is not None
                for s, p in self.checkpoints()
                if self._is_complete_checkpoint(p)
            ):
                return
            header = dcp.read_header(os.path.join(resume_path, STATE_DIR))
            raw_step = header.get("step")
            if isinstance(raw_step, int) and not isinstance(raw_step, bool) and raw_step >= 0:
                start_step = raw_step + 1
        if not validates:
            why = "the data has no validation examples"
        elif not (run.eval_interval or run.eval_on_end):
            why = "it never validates: training_config.eval_every is 0 and sft_config.eval_on_end is false"
        elif not validated_save(
            run.eval_interval,
            run.eval_on_end,
            settings.every,
            settings.save_last,
            total_steps,
            start_step=start_step,
        ):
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
        if self._dcp_io is None:
            self._dcp_io = DcpCheckpointing(header={IDENTITY: self.identity}, trainable_only=self.lora is not None)
        return self._dcp_io

    def save(self, trainer: Any, path: Optional[str] = None) -> str:
        """The trainer's ``checkpoint_saver``: write ``<output_dir>/ckpt-step-<N>`` for its current step; returns it."""
        from ttml.formats import hf
        from ttml.formats.peft import export_peft

        settings, built = self.settings, self.built
        if settings.format in ("peft", "hf") and built is None:
            raise RuntimeError(f"Checkpoints.built must be set before saving {settings.format!r} checkpoints")
        step = int(trainer.step)
        directory = self.output_dir / f"{STEP_PREFIX}{step}"
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise ValueError(f"checkpoint target {str(directory)!r} exists and is a file or symlink")
        if settings.format == "hf" and built.model is not built.base:
            raise ValueError("checkpoint.format 'hf' does not export wrapped/LoRA models; use 'peft' or 'tt'")
        meta_path = directory / DATASET_METADATA
        if meta_path.is_dir() and not meta_path.is_symlink():
            raise ValueError(f"dataset metadata target {str(meta_path)!r} exists and is a directory")
        checked_meta = _read_dataset_metadata(self.dataset)
        try:
            metrics = dcp.check_json("metrics", recorded_metrics(trainer))
        except dcp.CheckpointError as error:
            raise ValueError(f"trainer.metrics is not valid JSON: {error}") from error
        # Invalidate any prior commit marker before overwriting weights/state so a partial failure is never complete.
        state_marker = directory / TRAINER_STATE
        if state_marker.is_dir() and not state_marker.is_symlink():
            raise ValueError(f"checkpoint state marker target {str(state_marker)!r} exists and is a directory")
        if state_marker.is_symlink() or state_marker.is_file():
            state_marker.unlink()
        if settings.saves_state:
            self._state_io(trainer).save(trainer, directory / STATE_DIR)  # its header records the same metrics
        if settings.format == "peft":
            export_peft(
                built.model,
                built.hf_spec,
                directory,
                base_model_name_or_path=self.base_model,
                revision=self.revision,
                use_rslora=self.lora.use_rslora,
                lora_dropout=self.lora.lora_dropout,
            )
        elif settings.format == "hf":
            hf.export(built.base, directory, hf_source_dir=built.hf_source_dir, spec=built.hf_spec)
        if not settings.saves_state:
            stale_state = directory / STATE_DIR
            if stale_state.is_symlink() or stale_state.is_file():
                stale_state.unlink()
            elif stale_state.is_dir():
                shutil.rmtree(stale_state)
        state = {
            "step": step,
            "epoch": getattr(trainer, "epoch", None),
            "train_loss": measured_at(metrics, step, "train_loss"),
            "val_loss": measured_at(metrics, step, "val_loss"),  # None when this step wasn't validated
            "metrics": metrics,
            "format": settings.format,
            "base_model": self.base_model,
            "tt_metal_version": tt_metal_version(),
        }
        directory.mkdir(parents=True, exist_ok=True)
        if checked_meta is not None:
            _write_json_atomic(meta_path, checked_meta)
        elif meta_path.is_symlink() or meta_path.is_file():
            meta_path.unlink()
        _write_json_atomic(directory / TRAINER_STATE, state)
        if settings.keep_best is not None and not self._metric_checked:
            self._metric_checked = True  # at the run's first save
            if (problem := unrecorded_metric(trainer, settings.best_metric)) is not None:
                logger.warning("training_config.sft_config.checkpoint.%s", problem)
        if settings.keep_last is not None or settings.keep_best is not None:
            self._rotate(keep=directory)
        return str(directory)

    def _rotate(self, *, keep: Optional[Path] = None) -> None:
        """Delete the complete checkpoints ``select_checkpoints`` doesn't keep, ranked by ``best_metric`` as each
        recorded it at its own step. Never deletes *keep* (the just-saved checkpoint)."""
        settings = self.settings
        checkpoints = [(s, p) for s, p in self.checkpoints() if self._is_complete_checkpoint(p)]
        rotate_checkpoints(
            checkpoints,
            keep_last=settings.keep_last,
            keep_best=settings.keep_best,
            best_metric=settings.best_metric,
            best_mode=settings.best_mode,
            read_metrics=_read_state_metrics,
            keep=keep,
        )

    def load(self, trainer: Any, path: str) -> int:
        """The trainer's ``checkpoint_loader``: restore the run from ``<path>/state`` and re-apply the new config's
        optimizer hyperparameters; returns its step."""
        optimizer = getattr(trainer, "optimizer", None)
        fresh_scalars = _snapshot_optimizer_config_scalars(optimizer)
        step = self._state_io(trainer).load(trainer, os.path.join(path, STATE_DIR))
        if fresh_scalars:
            _apply_optimizer_config_scalars(optimizer, fresh_scalars)
        return step
