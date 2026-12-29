# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A run's checkpoints: their settings, the three formats, rotation, and resuming from one.

Checkpoints go to ``<training_config.checkpoint_dir>/ckpt-step-<N>``, every ``training_config.model_save_interval``
steps, in the format ``checkpoint.format`` names: a PEFT adapter (``peft``, a LoRA run), a HuggingFace model directory
(``hf``, a full fine-tune) or the dcp state alone (``tt``). Each also holds a ``trainer_state.json``: the step, its
epoch, its train loss and validation loss (None when the step wasn't validated), and the base model (when applicable).

A checkpoint with the dcp state (``state/``: every ``tt`` one, and a ``peft`` or ``hf`` one with ``resume_state``) is
one a run resumes from. Its header records the strategy's ``resume_identity``: a run resumes from the newest such
checkpoint in its ``checkpoint_dir`` only when that record matches its config, checked from the header alone before a
device opens.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import secrets
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional

import ttml.distributed_checkpointing as dcp
from ttml.common.utils import resolve_str_path, tt_metal_version, validate_non_empty_str, validate_positive_int
from ttml.trainers import DcpCheckpointing, TrainerCallback

if TYPE_CHECKING:
    from ttml.modules import LoraConfig

    from .model import BuiltModel, ModelProvider

logger = logging.getLogger(__name__)

STATE_DIR = "state"
TRAINER_STATE = "trainer_state.json"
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
    ``output_dir`` that holds one resumes from the newest. ``keep_last`` deletes all but the newest that many."""

    output_dir: str
    format: str  # "peft", "hf" or "tt"
    every: Optional[int] = None
    save_last: bool = True
    resume_state: bool = False
    keep_last: Optional[int] = None
    # The base model an adapter applies to, as adapter_config.json names it; by default the model provider's name.
    base_model_name_or_path: Optional[str] = None

    @property
    def saves_state(self) -> bool:
        """Whether each checkpoint holds the dcp state a run resumes from."""
        return self.format == "tt" or self.resume_state


_MISSING = object()
_CHECKPOINT_FORMATS = frozenset({"peft", "hf", "tt"})


def _has_positive_momentum(value: Any) -> bool:
    """Match C++ ``SGD::SGD`` (``sgd.cpp``), which allocates momentum buffers only for ``momentum > 0.0``."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0.0


def optimizer_identity(optimizer: Mapping[str, Any]) -> dict[str, Any]:
    """Canonical structural optimizer fields that govern which state tensors exist on disk."""
    opt_type = optimizer.get("type")
    identity: dict[str, Any] = {"type": opt_type}
    for flag in ("amsgrad", "kahan_summation"):
        if bool(optimizer.get(flag, False)):
            identity[flag] = True
    is_sgd = opt_type == "SGD"
    top_momentum = _has_positive_momentum(optimizer.get("momentum", 0.0)) if is_sgd else False
    if top_momentum:
        identity["has_momentum"] = True
    raw_groups = optimizer.get("param_groups")
    if isinstance(raw_groups, list) and raw_groups:
        if is_sgd:
            identity["param_groups"] = [
                {
                    "modules": g.get("modules"),
                    "has_momentum": _has_positive_momentum(g.get("momentum", optimizer.get("momentum", 0.0))),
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


def _finite_or_none(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return value if math.isfinite(value) else None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp_path = path.parent / f".{path.name}.{secrets.token_hex(6)}.tmp"
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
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
                if type(node[name]) is not type(desired) or node[name] != desired:
                    node[name] = desired
                    changed = True

    walk(state, ())
    if changed:
        optimizer.set_state_dict(state)


class _RunLosses(TrainerCallback):
    """What the checkpoints record: the last step's train loss + step, and the last validation loss + step."""

    def __init__(self) -> None:
        self.train_loss: Optional[float] = None
        self.train_step: Optional[int] = None
        self.eval_loss: Optional[float] = None
        self.eval_step: Optional[int] = None

    def on_step_end(self, trainer, step, *args, **kwargs):
        raw = args[0] if args else kwargs.get("loss", kwargs.get("metrics"))
        if isinstance(raw, Mapping):
            raw = raw.get("train_loss", raw.get("loss"))
        if raw is not None:
            self.train_loss, self.train_step = float(raw), int(step)

    def on_eval_end(self, trainer, step, eval_loss):
        if eval_loss is not None:
            self.eval_loss, self.eval_step = float(eval_loss), int(step)


def _unlink_if_file(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()


def _cleanup_stale_format_files(directory: Path, fmt: str, *, hf_source_dir: Any = None) -> None:
    """Remove artifacts left by a different checkpoint format so overwriting a step dir never leaves mixed weights."""
    from ttml.formats.hf import HF_CONFIG_FILES, WEIGHTS_INDEX_NAME, WEIGHTS_NAME
    from ttml.formats.peft import ADAPTER_CONFIG_NAME, ADAPTER_WEIGHTS_NAME

    if fmt != "peft":
        for name in (ADAPTER_CONFIG_NAME, ADAPTER_WEIGHTS_NAME, "adapter_model.bin"):
            _unlink_if_file(directory / name)
    else:
        _unlink_if_file(directory / "adapter_model.bin")
    if fmt != "hf":
        for name in (WEIGHTS_NAME, WEIGHTS_INDEX_NAME, *HF_CONFIG_FILES):
            _unlink_if_file(directory / name)
        for shard in directory.glob("model-*-of-*.safetensors"):
            _unlink_if_file(shard)
    elif hf_source_dir is None:
        for name in HF_CONFIG_FILES:
            _unlink_if_file(directory / name)


class Checkpoints:
    """Strategy-agnostic checkpoint manager: the trainer's ``checkpoint_saver`` (``save``) and ``checkpoint_loader``
    (``load``), and the state to resume from (``find_resume``). Made with no device open: it refuses a format the
    model can't be saved in. ``built`` is set once the model is."""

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
        if not isinstance(settings.save_last, bool):
            raise ValueError(f"checkpoint.save_last must be a bool, got {settings.save_last!r}")
        if not isinstance(settings.resume_state, bool):
            raise ValueError(f"checkpoint.resume_state must be a bool, got {settings.resume_state!r}")
        if settings.every is not None:
            try:
                validate_positive_int(settings.every, what="checkpoint.every")
            except TypeError as error:
                raise ValueError(
                    f"checkpoint.every must be a positive integer or None, got {settings.every!r}"
                ) from error
        if settings.every is None and not settings.save_last:
            raise ValueError(
                "checkpoint has save_last=False and no save interval (training_config.model_save_interval=0), "
                "so no checkpoints would be saved; set model_save_interval > 0, save_last: true, or omit checkpoint"
            )
        try:
            out_str = resolve_str_path(settings.output_dir, "checkpoint.output_dir")
            validate_non_empty_str(out_str, name="checkpoint.output_dir")
        except TypeError as error:
            raise ValueError(f"checkpoint.output_dir must be a non-empty path, got {settings.output_dir!r}") from error
        self.output_dir = Path(out_str).expanduser()
        from ttml.formats import validate_out_dir

        try:
            validate_out_dir(self.output_dir)
        except NotADirectoryError as error:
            raise ValueError(
                f"checkpoint output_dir {str(self.output_dir)!r} exists and is not a directory: {error}"
            ) from error
        # As the header stores it: strict finite JSON validated up front before opening a device.
        try:
            self.identity = dcp.check_json(IDENTITY, dict(identity))
        except dcp.CheckpointError as error:
            raise ValueError(f"checkpoint identity is not valid JSON: {error}") from error
        if settings.keep_last is not None:
            try:
                validate_positive_int(settings.keep_last, what="checkpoint.keep_last")
            except TypeError as error:
                raise ValueError(
                    f"checkpoint.keep_last must be a positive integer, got {settings.keep_last!r}"
                ) from error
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
        self.losses = _RunLosses()
        self._dcp_io: Optional[DcpCheckpointing] = None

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
        marker = path / TRAINER_STATE
        if marker.is_symlink() or not marker.is_file():
            return False
        if self.settings.saves_state:
            state_dir = path / STATE_DIR
            if state_dir.is_symlink() or not dcp.is_complete(str(state_dir)):
                return False
        return True

    def latest_state(self) -> Optional[str]:
        """The newest committed checkpoint with a complete dcp state (excluding symlinks), or None."""
        for _, path in reversed(self.checkpoints()):
            marker = path / TRAINER_STATE
            state_dir = path / STATE_DIR
            if (
                not marker.is_symlink()
                and marker.is_file()
                and not state_dir.is_symlink()
                and dcp.is_complete(str(state_dir))
            ):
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

    def _state_io(self) -> DcpCheckpointing:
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
        # Invalidate any prior commit marker before overwriting weights/state so a partial failure is never complete.
        state_marker = directory / TRAINER_STATE
        if state_marker.is_dir() and not state_marker.is_symlink():
            raise ValueError(f"checkpoint state marker target {str(state_marker)!r} exists and is a directory")
        _unlink_if_file(state_marker)
        if settings.saves_state:
            self._state_io().save(trainer, directory / STATE_DIR)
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
        _cleanup_stale_format_files(
            directory, settings.format, hf_source_dir=built.hf_source_dir if built is not None else None
        )
        if not settings.saves_state:
            stale_state = directory / STATE_DIR
            if stale_state.is_symlink() or stale_state.is_file():
                stale_state.unlink()
            elif stale_state.is_dir():
                shutil.rmtree(stale_state)
        losses = self.losses
        state = {
            "step": step,
            "epoch": getattr(trainer, "epoch", None),
            "train_loss": _finite_or_none(losses.train_loss) if losses.train_step == step else None,
            "val_loss": _finite_or_none(losses.eval_loss) if losses.eval_step == step else None,
            "format": settings.format,
            "base_model": self.base_model,
            "tt_metal_version": tt_metal_version(),
        }
        directory.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(directory / TRAINER_STATE, state)
        if settings.keep_last is not None:
            keep_resolved = directory.resolve()
            others = [
                p for _, p in self.checkpoints() if p.resolve() != keep_resolved and self._is_complete_checkpoint(p)
            ]
            keep_others = settings.keep_last - 1
            for old in others if keep_others <= 0 else others[:-keep_others]:
                shutil.rmtree(old, ignore_errors=True)
        return str(directory)

    def load(self, trainer: Any, path: str) -> int:
        """The trainer's ``checkpoint_loader``: restore the run from ``<path>/state`` and re-apply the new config's
        optimizer hyperparameters; returns its step."""
        optimizer = getattr(trainer, "optimizer", None)
        fresh_scalars = _snapshot_optimizer_config_scalars(optimizer)
        step = self._state_io().load(trainer, os.path.join(path, STATE_DIR))
        if fresh_scalars:
            _apply_optimizer_config_scalars(optimizer, fresh_scalars)
        return step
