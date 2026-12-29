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

Each run owns its ``checkpoint_dir``: starting on a directory that already holds complete checkpoints either resumes
from the newest compatible dcp state (for ``tt``, or ``peft``/``hf`` with ``resume_state``), or refuses the directory
unless ``checkpoint.fresh: true`` clears the prior checkpoints first. ``keep_last`` and ``keep_best`` rotate the
checkpoints after each save. ``keep_best`` by ``val_loss`` is refused before a device opens when no step the run saves
is one it validates: no checkpoint would rank.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import secrets
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Mapping, Optional

from pydantic import BeforeValidator, ConfigDict, Field, model_validator

import ttml.distributed_checkpointing as dcp
from ttml.common.utils import (
    atomic_write_text,
    resolve_str_path,
    tt_metal_version,
    validate_non_empty_str,
)
from ttml.trainers import DcpCheckpointing
from ttml.trainers.dcp_checkpointing import (
    header_differences,
    measured_at,
    parse_header_step,
    recorded_metrics,
    rotate_checkpoints,
    unrecorded_metric,
    validate_header,
    validate_step,
    validated_save,
)

from ._block import Block, NonEmptyStr, OptionalNonEmptyStr, StrictBool, StrictInt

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
IDENTITY = "job"  # validated resume_identity in the dcp state header
RUN_CONFIG = "job_config"  # non-identity run settings logged when they change across a resume

# Single allowlist of mutable optimizer hyperparameters that may change across a resume and are re-applied on load
# (never resets progress scalars like "steps", "param_groups.0.steps", "loss_scale", or custom optimizer state).
_MUTABLE_GROUP_OPTIONS = frozenset(
    {"lr", "initial_lr", "beta1", "beta2", "epsilon", "weight_decay", "momentum", "dampening"}
)
_TOP_LEVEL_CONFIG_SCALARS = frozenset({"stochastic_rounding", "nesterov", "ns_steps"})
_MUTABLE_TOP_LEVEL_OPTIONS = _MUTABLE_GROUP_OPTIONS | _TOP_LEVEL_CONFIG_SCALARS
_PARAM_GROUP_OPTION_RE = re.compile(r"^param_groups\.\d+\.(?:" + "|".join(sorted(_MUTABLE_GROUP_OPTIONS)) + r")$")


def _resolve_output_dir(value: Any) -> str:
    try:
        out_str = resolve_str_path(value, "checkpoint.output_dir")
        return validate_non_empty_str(out_str, name="checkpoint.output_dir")
    except (TypeError, ValueError) as error:
        raise ValueError(str(error)) from None


class CheckpointFormat(Block):
    """``sft_config.checkpoint`` fields: format (``peft``, ``hf`` or ``tt``), ``save_last``, ``resume_state``,
    ``keep_last``, ``keep_best`` / ``best_metric`` / ``best_mode``, ``fresh`` (clears all prior ``ckpt-step-*``
    checkpoints in ``checkpoint_dir`` on every start — including restarts after a crash, even with
    ``resume_state: true`` — instead of resuming or refusing them), and optional ``base_model_name_or_path``."""

    format: Literal["peft", "hf", "tt"]
    save_last: StrictBool = True
    resume_state: StrictBool = False
    keep_last: Optional[StrictInt] = Field(default=None, gt=0)
    keep_best: Optional[StrictInt] = Field(default=None, gt=0)
    best_metric: NonEmptyStr = "val_loss"
    best_mode: Literal["min", "max"] = "min"
    fresh: StrictBool = False
    base_model_name_or_path: OptionalNonEmptyStr = None


class CheckpointSettings(CheckpointFormat):
    """Validated checkpoint settings for a run (``CheckpointFormat`` plus ``output_dir`` and ``every``):

    - ``peft``: the LoRA adapter (``adapter_config.json`` + ``adapter_model.safetensors``). A LoRA run only.
    - ``hf``: a HuggingFace model directory, with the config and tokenizer files of the model it started from. A full
      fine-tune only: a LoRA run's adapters are not merged into the model.
    - ``tt``: the dcp state alone (``state/``): the weights the run trains (a LoRA run's adapters, or every weight),
      the optimizer state, the data position and the generators.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=(), frozen=True)

    output_dir: Annotated[str, BeforeValidator(_resolve_output_dir)]
    every: Optional[StrictInt] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _require_save_trigger(self) -> "CheckpointSettings":
        if self.every is None and not self.save_last:
            raise ValueError(
                "checkpoint has save_last=False and no save interval (training_config.model_save_interval=0), "
                "so no checkpoints would be saved; set model_save_interval > 0, save_last: true, or omit checkpoint"
            )
        return self

    @property
    def saves_state(self) -> bool:
        """Whether each checkpoint holds the dcp state a run resumes from."""
        return self.format == "tt" or self.resume_state


_CHECKPOINT_FORMATS = frozenset({"peft", "hf", "tt"})


def _has_positive_momentum(value: Any) -> bool:
    """Match C++ ``SGD::SGD`` (``sgd.cpp``) and ``yaml-cpp`` ``node.as<float>()``, which allocate momentum buffers
    only for ``momentum > 0.0`` (including YAML 1.1 scientific-notation strings like ``'9e-1'``)."""
    if isinstance(value, bool):
        return False
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return False
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0.0


_BUILTIN_OPTIMIZERS = frozenset(
    {"AdamW", "AdamWComposite", "MorehAdamW", "SGD", "SGDComposite", "MuonComposite", "NoOp"}
)
_ADAMW_OPTIMIZERS = frozenset({"AdamW", "AdamWComposite", "MorehAdamW"})


def optimizer_identity(optimizer: Mapping[str, Any]) -> dict[str, Any]:
    """The optimizer block minus mutable hyperparameters that may change across a resume, so structural options and
    custom registered-optimizer options are compared while mutable scalars (``lr``, ``weight_decay``, ...) stay free."""
    opt_type = optimizer.get("type")
    is_sgd = opt_type == "SGD"
    is_muon_adamw = opt_type == "MuonWithAdamW"
    skip = _MUTABLE_TOP_LEVEL_OPTIONS | {"param_groups"}
    if opt_type in _BUILTIN_OPTIMIZERS:
        skip = skip | {"allow_empty_param_groups"}
    if is_muon_adamw:
        skip = skip | {"adamw_modules", "adamw", "muon"}

    identity: dict[str, Any] = {k: v for k, v in optimizer.items() if k not in skip}
    # Normalize explicit default booleans on built-in AdamW variants so omitting them matches setting them to False.
    if opt_type in _ADAMW_OPTIMIZERS and identity.get("amsgrad") in (False, None):
        identity.pop("amsgrad", None)
    if opt_type == "AdamWComposite" and identity.get("kahan_summation") in (False, None):
        identity.pop("kahan_summation", None)
    if is_sgd and _has_positive_momentum(optimizer.get("momentum", 0.0)):
        identity["has_momentum"] = True

    raw_groups = optimizer.get("param_groups")
    if isinstance(raw_groups, list) and raw_groups:
        groups_id = []
        for g in raw_groups:
            if isinstance(g, Mapping):
                entry: dict[str, Any] = {k: v for k, v in g.items() if k not in _MUTABLE_GROUP_OPTIONS}
                if is_sgd:
                    entry["has_momentum"] = _has_positive_momentum(g.get("momentum", optimizer.get("momentum", 0.0)))
                groups_id.append(entry)
            else:
                groups_id.append(g)
        identity["param_groups"] = groups_id

    if is_muon_adamw:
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


def _finite_or_none(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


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
    atomic_write_text(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _is_config_scalar_key(path: tuple[str, ...]) -> bool:
    leaf = path[-1]
    return bool(_PARAM_GROUP_OPTION_RE.match(leaf) or leaf in _MUTABLE_TOP_LEVEL_OPTIONS)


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
                if type(node[name]) is not type(desired) or node[name] != desired:
                    node[name] = desired
                    changed = True

    walk(state, ())
    if changed:
        optimizer.set_state_dict(state)


def _read_dataset_metadata(dataset: Any) -> Optional[dict[str, Any]]:
    """Validate and return *dataset*'s JSON metadata dict, or ``None`` when it records none."""
    meta_fn = getattr(dataset, "metadata", None)
    if meta_fn is None:
        return None
    if not callable(meta_fn):
        raise TypeError(f"dataset provider metadata must be callable or None, got {type(meta_fn).__name__}")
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


def _unlink_if_file(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()


def _remove_checkpoint_dir(directory: Path, *, strict: bool = False) -> None:
    """Atomically uncommit *directory* (unlinking ``trainer_state.json`` first) and remove its contents.

    When *strict* is ``True`` (used by ``clear_for_fresh`` and pre-write ``save`` overwrites), unlinking the commit
    marker and vacating *directory* via atomic sibling rename must succeed (raising ``OSError`` on failure), while
    cleanup of the moved-aside sibling remains best-effort (safe for NFS silly-renames).
    """
    marker = directory / TRAINER_STATE
    if strict:
        _unlink_if_file(marker)
        trash = directory.parent / f".{directory.name}.removing-{secrets.token_hex(6)}"
        os.rename(directory, trash)
        target = trash
    else:
        try:
            _unlink_if_file(marker)
        except FileNotFoundError:
            pass
        except OSError as error:
            logger.warning("could not unlink %s during checkpoint rotation; skipping removal: %s", marker, error)
            return
        target = directory
    failed: list[str] = []
    shutil.rmtree(target, onerror=lambda _fn, path, _exc: failed.append(path))
    if failed:
        logger.warning(
            "could not fully remove checkpoint directory %s (%d entries left, first: %s)",
            target,
            len(failed),
            failed[0],
        )


def _check_source_not_in_output_dir(source_dir: Any, output_dir: Path) -> None:
    if not source_dir:
        return
    src = Path(source_dir).expanduser().resolve()
    out = output_dir.resolve()
    if src == out or src.is_relative_to(out):
        raise ValueError(
            f"model source {str(src)!r} is inside training_config.checkpoint_dir {str(out)!r}; "
            "use a distinct training_config.checkpoint_dir so saving or rotating checkpoints cannot overwrite or "
            "delete the base model"
        )


class Checkpoints:
    """Strategy-agnostic checkpoint manager: the trainer's ``checkpoint_saver`` (``save``) and ``checkpoint_loader``
    (``load``), and the state to resume from (``find_resume``). Made with no device open: it refuses a format the
    model can't be saved in or a ``model_source`` inside ``checkpoint_dir``. ``built`` is set once the model is, and
    ``dataset`` to the data provider."""

    def __init__(
        self,
        settings: CheckpointSettings,
        identity: Mapping[str, Any],
        model: "ModelProvider",
        *,
        lora: Optional["LoraConfig"] = None,
        revision: Optional[str] = None,
        provider_name: Optional[str] = None,
        run_config: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not isinstance(settings, CheckpointSettings):
            raise TypeError(f"settings must be a CheckpointSettings, got {type(settings).__name__}")
        self.settings = settings
        self.output_dir = Path(settings.output_dir).expanduser()
        from ttml.formats import validate_out_dir

        try:
            validate_out_dir(self.output_dir)
        except NotADirectoryError as error:
            raise ValueError(
                f"checkpoint output_dir {str(self.output_dir)!r} exists and is not a directory: {error}"
            ) from error
        _check_source_not_in_output_dir(
            getattr(model, "hf_source_dir", None) or getattr(model, "directory", None), self.output_dir
        )
        # As the header stores it: strict finite JSON validated up front before opening a device.
        try:
            self.identity = dcp.check_json(IDENTITY, dict(identity))
        except dcp.CheckpointError as error:
            raise ValueError(f"checkpoint identity is not valid JSON: {error}") from error
        try:
            self.run_config: Optional[dict[str, Any]] = (
                dcp.check_json(RUN_CONFIG, dict(run_config)) if run_config is not None else None
            )
        except dcp.CheckpointError as error:
            raise ValueError(f"checkpoint run_config is not valid JSON: {error}") from error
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
        self._resume_step: Optional[tuple[str, int]] = None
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

    def _has_marker(self, path: Path) -> bool:
        marker = path / TRAINER_STATE
        return not marker.is_symlink() and marker.is_file()

    def _is_complete_checkpoint(self, path: Path) -> bool:
        if not self._has_marker(path):
            return False
        if self.settings.saves_state:
            state_dir = path / STATE_DIR
            if state_dir.is_symlink() or not dcp.is_complete(str(state_dir)):
                return False
        return True

    def clear_for_fresh(self) -> None:
        """Remove existing ``ckpt-step-*`` directories when ``checkpoint.fresh: true`` was requested.

        Runs on every start (after device open and trainer build), refuses ``hf_source_dir`` inside ``output_dir``
        first, and logs the directories removed."""
        if not self.settings.fresh:
            return
        if self.built is not None:
            _check_source_not_in_output_dir(self.built.hf_source_dir, self.output_dir)
        existing = [path for _, path in self.checkpoints()]
        if not existing:
            return
        logger.info(
            "checkpoint.fresh is true; clearing %d prior checkpoint(s) in %s: %s",
            len(existing),
            self.output_dir,
            ", ".join(path.name for path in existing),
        )
        for path in existing:
            _remove_checkpoint_dir(path, strict=True)

    def warn_if_finished(self, resume_path: str, total_steps: int) -> None:
        """Warn when *resume_path* is already at or past *total_steps* (reusing the step parsed by ``find_resume``)."""
        if self._resume_step is not None and self._resume_step[0] == resume_path:
            step = self._resume_step[1]
        else:
            state_dir = os.path.join(resume_path, STATE_DIR)
            step = parse_header_step(dcp.read_header(state_dir), state_dir)
        if step >= total_steps:
            logger.warning(
                "%s is at step %d, and the run ends at step %d: it has nothing left to train "
                "(set checkpoint.fresh: true to start over)",
                resume_path,
                step,
                total_steps,
            )

    def find_resume(self, total_steps: Optional[int] = None) -> Optional[str]:
        """The checkpoint to resume from, checked against the config from its header.

        - With ``checkpoint.fresh: true``, returns ``None`` (existing checkpoints are cleared before training starts).
        - When ``checkpoint_dir`` already holds complete checkpoints and this run has nothing resumable to continue
          from (``saves_state=False`` or the newest committed checkpoint lacks a complete ``state/``), raises
          ``ValueError`` so runs never silently mix, rewind past, or rotate another run's checkpoints.
        - Otherwise validates the newest committed state's header with :func:`validate_header` and warns when the saved
          step is already at or past *total_steps*.
        """
        self._resume_step = None
        if self.settings.fresh:
            return None
        committed = [p for _, p in self.checkpoints() if self._has_marker(p)]
        if not self.settings.saves_state:
            if committed:
                names = ", ".join(p.name for p in committed)
                raise ValueError(
                    f"{self.output_dir} already holds complete checkpoints ({names}) and this run "
                    "saves no resume state; train into another training_config.checkpoint_dir or set "
                    "checkpoint.fresh: true to clear them"
                )
            return None
        if not committed:
            return None
        newest = committed[-1]
        newest_state = newest / STATE_DIR
        if newest_state.is_symlink() or not dcp.is_complete(str(newest_state)):
            names = ", ".join(p.name for p in committed)
            raise ValueError(
                f"{self.output_dir} already holds complete checkpoints ({names}) with no resumable "
                f"state in newest checkpoint {newest.name}; train into another training_config.checkpoint_dir or set "
                "checkpoint.fresh: true to clear them"
            )
        latest = str(newest)
        state_dir = str(newest_state)
        header = dcp.read_header(state_dir)
        if header.get(IDENTITY) is None:
            raise ValueError(
                f"{latest} holds a state this run can't resume (no ttml.jobs run saved it). "
                f"Train into another training_config.checkpoint_dir than {self.output_dir}, or set "
                "checkpoint.fresh: true."
            )
        try:
            validate_header({IDENTITY: self.identity}, header, state_dir)
        except ValueError as error:
            raise ValueError(
                f"{latest} holds a state this run can't resume: {error}\n"
                f"Train into another training_config.checkpoint_dir than {self.output_dir}, set "
                "checkpoint.fresh: true, or use the settings it was saved with."
            ) from None
        step = parse_header_step(header, state_dir)
        self._resume_step = (latest, step)
        if total_steps is not None:
            self.warn_if_finished(latest, total_steps)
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

    def _state_io(self) -> DcpCheckpointing:
        """Saves and restores the dcp state: what the run trains (a LoRA run's adapters, or every weight), the
        optimizer state, the data position and the generators, with ``resume_identity`` in the header."""
        if self._dcp_io is None:
            meta = {RUN_CONFIG: self.run_config} if self.run_config is not None else {}
            self._dcp_io = DcpCheckpointing(
                header={IDENTITY: self.identity},
                metadata=meta,
                trainable_only=self.lora is not None,
            )
        return self._dcp_io

    def save(self, trainer: Any, path: Optional[str] = None) -> str:
        """The trainer's ``checkpoint_saver``: write ``<output_dir>/ckpt-step-<N>`` for its current step; returns it."""
        from ttml.formats import hf
        from ttml.formats.peft import export_peft

        settings, built = self.settings, self.built
        if settings.format in ("peft", "hf") and built is None:
            raise RuntimeError(f"Checkpoints.built must be set before saving {settings.format!r} checkpoints")
        step = validate_step(trainer.step, what="trainer.step")
        directory = self.output_dir / f"{STEP_PREFIX}{step}"
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise ValueError(f"checkpoint target {str(directory)!r} exists and is a file or symlink")
        if built is not None:
            _check_source_not_in_output_dir(built.hf_source_dir, self.output_dir)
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
        state_marker = directory / TRAINER_STATE
        if state_marker.is_dir() and not state_marker.is_symlink():
            raise ValueError(f"checkpoint state marker target {str(state_marker)!r} exists and is a directory")
        # Remove the whole step directory (unlinking trainer_state.json first) so overwrites never leave stale
        # cross-format artifacts, stale state/, or a killed save's state.partial-* directories behind.
        if directory.exists():
            _remove_checkpoint_dir(directory, strict=True)
        directory.mkdir(parents=True, exist_ok=True)
        if settings.saves_state:
            self._state_io().save(trainer, directory / STATE_DIR)  # its header records the same metrics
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
        if checked_meta is not None:
            _write_json_atomic(meta_path, checked_meta)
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
        src_resolved = (
            Path(self.built.hf_source_dir).expanduser().resolve()
            if self.built is not None and self.built.hf_source_dir is not None
            else None
        )
        checkpoints = [
            (s, p)
            for s, p in self.checkpoints()
            if (src_resolved is None or p.resolve() != src_resolved) and self._is_complete_checkpoint(p)
        ]
        rotate_checkpoints(
            checkpoints,
            keep_last=settings.keep_last,
            keep_best=settings.keep_best,
            best_metric=settings.best_metric,
            best_mode=settings.best_mode,
            read_metrics=_read_state_metrics,
            keep=keep,
            remove=lambda p: _remove_checkpoint_dir(Path(p)),
        )

    def load(self, trainer: Any, path: str) -> int:
        """The trainer's ``checkpoint_loader``: restore the run from ``<path>/state``, re-apply the new config's
        optimizer hyperparameters, and log any non-identity settings that changed since the save; returns its step."""
        state_dir = os.path.join(path, STATE_DIR)
        optimizer = getattr(trainer, "optimizer", None)
        fresh_scalars = _snapshot_optimizer_config_scalars(optimizer)
        step = self._state_io().load(trainer, state_dir)
        if fresh_scalars:
            _apply_optimizer_config_scalars(optimizer, fresh_scalars)
        if self.run_config is not None:
            saved_cfg = dcp.read_header(state_dir).get(RUN_CONFIG)
            if isinstance(saved_cfg, Mapping):
                diffs = header_differences(saved_cfg, self.run_config)
                if diffs:
                    logger.info(
                        "resumed from %s (step %d) with changed settings: %s",
                        path,
                        step,
                        "; ".join(diffs),
                    )
        return step
