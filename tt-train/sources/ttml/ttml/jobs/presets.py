# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Trainable models and training presets: what models are offered as trainable, how each trains on a kind of hardware
with a strategy and method, and the limits verified during bring-up.

Each trainable model is registered separately (under ``tt-train/configs/training_models/`` or via
``register_trainable_model``), once per model id, with its optional ``hf_config`` covering local copies and exported
fine-tunes:

    model:
      id: meta-llama/Llama-3.1-8B-Instruct
      hf_config:
        model_type: llama
        hidden_size: 4096
        ...

Each preset binds one registered trainable model to its ``device`` (``type`` plus mesh/parallelism), bring-up
``limits`` (partitioned into ``general``, ``model``, ``optimizer``, ``loss``), and optional ``components`` — decoupled
from ``train.py``'s ``training_config`` / ``transformer_config`` layout:

    preset:
      name: llama-3.1-8b-instruct/sft-p150-lora-1k
      model: meta-llama/Llama-3.1-8B-Instruct
      strategy: sft
      method: lora
    device:
      type: p150
      mesh_shape: [1, 1]
    limits:
      general:
        max_sequence_length: 1024
    components:
      model:
        runner_type: memory_efficient   # gradient checkpointing: recompute each block in the backward pass

Under ``components``, the general trainer uses ``model``, ``loss``, and ``optimizer`` (each registered independently in
ttml, built-in or external). Each component owns its own validator and applier so future specialized trainers
(``components.trainer``) can reuse the exact same contract for whichever components remain composable (e.g.
``optimizer`` when only forward and loss are fused).

Note: ``register_trainable_model``, ``register_preset``, and the preset schema here are provisional while the
generalized job config (#71314) and strategy-rules registration contract (#71316) are finalized.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, Optional

from pydantic import ConfigDict, Field, field_validator, model_validator

from ttml.common.utils import NON_SEQ_ITERABLES

from ._block import Block, NonEmptyStr, StrictInt, check_finite_values, read_block

logger = logging.getLogger(__name__)

# Top-level blocks a preset YAML may contain alongside `preset`.
PRESET_BLOCKS = ("device", "limits", "components")

# Transformer-level keys inside `components.model`.
_MODEL_TRANSFORMER_KEYS = ("model_type", "runner_type", "embedding_placement")


@dataclass(frozen=True)
class _StrategyPresetRules:
    """Strategy-specific preset rules, isolated so future strategies (e.g. GRPO or specialized/fused trainers) can
    register their own component schema and job mapping without changing ``Preset.from_mapping`` or ``apply_preset``."""

    config_key: str
    validate_components: Callable[[Mapping[str, Any], Any, str, Optional["TrainableModel"]], dict[str, Any]]
    apply_components: Callable[["Preset", dict[str, Any]], None]
    method_of: Callable[[Mapping[str, Any]], str]


def _strict_equal(a: Any, b: Any) -> bool:
    """Recursive JSON equality that never conflates ``bool`` with ``int`` (including inside nested dicts and lists)."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
    return a == b


def _freeze(value: Any) -> Any:
    """Recursively wrap mappings in ``MappingProxyType``, sequences in tuples, and sets in frozensets so registered
    objects stay immutable."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(v) for v in value)
    if isinstance(value, bytearray):
        return bytes(value)
    return copy.deepcopy(value)


def _thaw(value: Any) -> Any:
    """Convert frozen ``MappingProxyType`` / ``tuple`` preset fragments back into plain mutable dicts / lists."""
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(v) for v in value]
    return copy.deepcopy(value)


# ── Trainable model catalog ──


class TrainableModelHeader(Block):
    """A registered trainable model's ``model`` block."""

    id: NonEmptyStr
    hf_config: Optional[dict[str, Any]] = Field(default=None, min_length=1)
    description: Optional[str] = None


@dataclass(frozen=True)
class TrainableModel:
    """One model registered as trainable: its canonical id, optional ``hf_config`` for local checkpoints, and source."""

    id: str
    source: str
    hf_config: Optional[Mapping[str, Any]] = None
    description: Optional[str] = None

    def covers(self, model: str) -> bool:
        """Whether *model* matches this trainable model: its exact ``id``, or a local HuggingFace directory whose
        ``config.json`` has every value ``hf_config`` lists. A hub id is matched by name only: nothing is downloaded."""
        return self._not_covered(model) is None

    def _not_covered(self, model: Any) -> Optional[str]:
        """None when *model* matches; else the end of a refusal saying why ("" when the name alone says it)."""
        if not isinstance(model, str):
            return ""
        stripped = model.strip()
        if stripped == self.id:
            return None
        if self.hf_config is None or not stripped:
            return ""
        try:
            expanded = Path(stripped).expanduser()
            if not expanded.is_dir():
                return ""
        except OSError:
            return ""
        try:
            config = json.loads((expanded / "config.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return ": it has no config.json"
        except (OSError, ValueError) as error:
            return f": its config.json can't be read ({error})"
        if not isinstance(config, dict):
            return ": its config.json is not a JSON object"
        wrong = [
            f"{key} {config[key]!r}, not {_thaw(value)!r}" if key in config else f"no {key}"
            for key, value in self.hf_config.items()
            if key not in config or not _strict_equal(config[key], value)
        ]
        return f": its config.json has {'; '.join(wrong)}" if wrong else None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], source: str) -> "TrainableModel":
        """Parse a ``TrainableModel`` from ``{"model": {"id": ..., ...}}`` or flat ``{"id": ..., ...}``."""
        if not isinstance(raw, Mapping):
            raise ValueError(f"{source}: a trainable model needs a mapping (id, optional hf_config)")
        if "model" in raw:
            if extra := sorted(set(raw) - {"model"}, key=str):
                raise ValueError(f"{source}: a trainable model file sets 'model' only; unexpected {extra}")
            body = raw["model"]
        else:
            body = raw
        try:
            header = read_block(TrainableModelHeader, body, "model")
        except ValueError as error:
            raise ValueError(f"{source}: {error}") from None
        if header.hf_config is not None:
            try:
                check_finite_values(header.hf_config, "model.hf_config")
            except ValueError as error:
                raise ValueError(f"{source}: {error}") from None
        return cls(
            id=header.id.strip(),
            source=source,
            hf_config=_freeze(header.hf_config) if header.hf_config is not None else None,
            description=header.description,
        )


# ── Presets & limits ──


class _FrozenBlock(Block):
    """Immutable strict Pydantic block so registered presets cannot be mutated in place."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class GeneralLimits(_FrozenBlock):
    """Run-wide bring-up bounds checked against every job using the preset."""

    max_sequence_length: StrictInt = Field(gt=0, multiple_of=32)


class LoraLimits(_FrozenBlock):
    """Model LoRA bring-up bounds checked against ``sft_config.lora``."""

    max_rank: Optional[StrictInt] = Field(default=None, gt=0)
    target_modules: Optional[tuple[NonEmptyStr, ...]] = Field(default=None, min_length=1)

    @field_validator("target_modules", mode="before")
    @classmethod
    def _reject_non_sequence(cls, value: Any) -> Any:
        if value is not None and (isinstance(value, NON_SEQ_ITERABLES) or not isinstance(value, Sequence)):
            raise ValueError(f"must be a sequence of projection names, got {value!r}")
        return value

    @field_validator("target_modules", mode="after")
    @classmethod
    def _normalize_targets(cls, value: Optional[tuple[str, ...]]) -> Optional[tuple[str, ...]]:
        if value is None:
            return None
        return tuple(dict.fromkeys(v.strip() for v in value))

    @model_validator(mode="after")
    def _at_least_one_bound(self) -> "LoraLimits":
        if self.max_rank is None and self.target_modules is None:
            raise ValueError("limits.model.lora must set 'max_rank' and/or 'target_modules'")
        return self


class ModelLimits(_FrozenBlock):
    """Model-scoped bring-up bounds (e.g. LoRA rank and allowed projection targets)."""

    lora: Optional[LoraLimits] = None


class OptimizerLimits(_FrozenBlock):
    """Optimizer-scoped bring-up bounds (extensible for future optimizer constraints)."""


class LossLimits(_FrozenBlock):
    """Loss-scoped bring-up bounds (extensible for future loss constraints)."""


class Limits(_FrozenBlock):
    """Bring-up bounds verified for a preset, partitioned by scope: ``general``, ``model``, ``optimizer``, ``loss``."""

    general: GeneralLimits
    model: Optional[ModelLimits] = None
    optimizer: Optional[OptimizerLimits] = None
    loss: Optional[LossLimits] = None

    @property
    def max_sequence_length(self) -> int:
        return self.general.max_sequence_length


class PresetHeader(Block):
    """A preset's ``preset`` identity block."""

    name: NonEmptyStr
    model: NonEmptyStr
    strategy: NonEmptyStr = "sft"
    method: Literal["lora", "full"]
    description: Optional[str] = None


@dataclass(frozen=True)
class Preset:
    """A registered preset: one trainable model, its strategy/method, hardware device, bring-up limits, and components."""

    name: str
    trainable_model: TrainableModel
    device_type: str
    method: str
    limits: Limits
    device: Mapping[str, Any]
    components: Mapping[str, Any]
    source: str
    description: Optional[str] = None
    strategy: str = "sft"

    @property
    def model_id(self) -> str:
        """The registered trainable model id this preset targets."""
        return self.trainable_model.id

    @property
    def hf_config(self) -> Optional[Mapping[str, Any]]:
        """The ``hf_config`` from this preset's registered trainable model, or None."""
        return self.trainable_model.hf_config

    @property
    def device_config(self) -> Mapping[str, Any]:
        """The ``device_config`` fields (``device`` minus ``type``) forwarded to ``ttml.jobs``."""
        return MappingProxyType({k: v for k, v in self.device.items() if k != "type"})

    @property
    def model_component(self) -> Mapping[str, Any]:
        """The ``components.model`` block pinned by this preset (empty mapping when unset)."""
        return self.components.get("model") or MappingProxyType({})

    @property
    def model_provider(self) -> Optional[str]:
        """The ``components.model.provider`` this preset pins, or None when the job picks it."""
        return self.model_component.get("provider")

    @property
    def model_options(self) -> Mapping[str, Any]:
        """The ``components.model.options`` this preset pins (empty mapping when unset)."""
        return self.model_component.get("options") or MappingProxyType({})

    @property
    def model_type(self) -> Optional[str]:
        """The ``components.model.model_type`` override this preset pins, or None."""
        return self.model_component.get("model_type")

    @property
    def runner_type(self) -> Optional[str]:
        """The ``components.model.runner_type`` this preset pins, or None."""
        return self.model_component.get("runner_type")

    @property
    def embedding_placement(self) -> Optional[str]:
        """The ``components.model.embedding_placement`` this preset pins, or None."""
        return self.model_component.get("embedding_placement")

    @property
    def reduce_dtype(self) -> Optional[str]:
        """The ``components.model.reduce_dtype`` this preset pins, or None."""
        return self.model_component.get("reduce_dtype")

    @property
    def optimizer_component(self) -> Mapping[str, Any]:
        """The ``components.optimizer`` block pinned by this preset (empty mapping when unset)."""
        return self.components.get("optimizer") or MappingProxyType({})

    @property
    def optimizer_type(self) -> Optional[str]:
        """The ``components.optimizer.type`` this preset pins, or None when the job picks it."""
        return self.optimizer_component.get("type")

    @property
    def optimizer_options(self) -> Mapping[str, Any]:
        """The ``components.optimizer.options`` this preset pins (empty mapping when unset)."""
        return self.optimizer_component.get("options") or MappingProxyType({})

    @property
    def master_dtype(self) -> Optional[str]:
        """The ``components.optimizer.master_dtype`` this preset pins, or None."""
        return self.optimizer_component.get("master_dtype")

    @property
    def optimizer_config(self) -> Mapping[str, Any]:
        """The flat ``training_config.optimizer`` keys pinned by this preset (``type`` plus ``options``)."""
        if self.optimizer_type is None and not self.optimizer_options:
            return MappingProxyType({})
        merged: dict[str, Any] = {}
        if self.optimizer_type is not None:
            merged["type"] = self.optimizer_type
        merged.update(self.optimizer_options)
        return MappingProxyType(merged)

    @property
    def loss_component(self) -> Mapping[str, Any]:
        """The ``components.loss`` block pinned by this preset (empty mapping when unset)."""
        return self.components.get("loss") or MappingProxyType({})

    @property
    def loss_type(self) -> Optional[str]:
        """The ``components.loss.type`` this preset pins, or None when the job picks it."""
        return self.loss_component.get("type")

    @property
    def loss_options(self) -> Mapping[str, Any]:
        """The ``components.loss.options`` this preset pins (empty mapping when unset)."""
        return self.loss_component.get("options") or MappingProxyType({})

    @property
    def allowed_lora_targets(self) -> Optional[tuple[str, ...]]:
        """The LoRA target projection allowlist from ``limits.model.lora.target_modules``, or None."""
        lora = self.limits.model.lora if self.limits.model is not None else None
        return tuple(lora.target_modules) if lora is not None and lora.target_modules is not None else None

    @property
    def max_lora_rank(self) -> Optional[int]:
        """The max LoRA rank from ``limits.model.lora.max_rank``, or None."""
        lora = self.limits.model.lora if self.limits.model is not None else None
        return lora.max_rank if lora is not None else None

    @property
    def precision(self) -> Mapping[str, Any]:
        """Derived ``training_config.precision`` mapping from ``model.reduce_dtype`` and ``optimizer.master_dtype``."""
        prec: dict[str, Any] = {}
        if self.reduce_dtype is not None:
            prec["reduce_dtype"] = self.reduce_dtype
        if self.master_dtype is not None:
            prec["master_dtype"] = self.master_dtype
        return MappingProxyType(prec)

    def covers(self, model: str) -> bool:
        """Whether the preset trains *model* (delegates to its registered ``TrainableModel``)."""
        return self.trainable_model.covers(model)

    def _not_covered(self, model: Any) -> Optional[str]:
        return self.trainable_model._not_covered(model)

    @classmethod
    def from_mapping(
        cls, raw: Mapping[str, Any], source: str, *, resolve_model: Optional[Callable[[str], TrainableModel]] = None
    ) -> "Preset":
        """A preset from its YAML's content; ``ValueError`` naming what's wrong and *source*."""
        from .config import read_device

        if not isinstance(raw, Mapping) or "preset" not in raw:
            raise ValueError(f"{source}: a preset needs preset, device, and limits blocks")
        try:
            header = read_block(PresetHeader, raw["preset"], "preset")
        except ValueError as error:
            raise ValueError(f"{source}: {error}") from None

        strategy = header.strategy.strip()
        rules = _strategy_rules(strategy, source)

        lookup = resolve_model or get_trainable_model
        try:
            trainable = lookup(header.model.strip())
        except ValueError as error:
            raise ValueError(f"{source}: preset.model: {error}") from None

        extra_blocks = sorted(set(raw) - {"preset", *PRESET_BLOCKS}, key=str)
        if extra_blocks:
            raise ValueError(f"{source}: a preset sets {list(PRESET_BLOCKS)} only; {extra_blocks} are the job's")

        raw_device = raw.get("device")
        if not isinstance(raw_device, Mapping):
            raise ValueError(f"{source}: device must be a mapping with 'type'")
        raw_device_type = raw_device.get("type")
        if not isinstance(raw_device_type, str) or not raw_device_type.strip():
            raise ValueError(f"{source}: device.type must be a non-empty string")
        device_type = raw_device_type.strip().lower()
        for key, value in raw_device.items():
            if value is None:
                raise ValueError(f"{source}: device.{key} must not be null")
        device_cfg_fields = {k: v for k, v in raw_device.items() if k != "type"}
        device_block = {"type": device_type, **device_cfg_fields}

        if "limits" not in raw:
            raise ValueError(f"{source}: a preset needs a limits block (limits.general.max_sequence_length)")
        try:
            limits = read_block(Limits, raw["limits"], "limits")
        except ValueError as error:
            raise ValueError(f"{source}: {error}") from None
        if header.method == "full" and limits.model is not None and limits.model.lora is not None:
            raise ValueError(f"{source}: limits.model.lora is only valid for method 'lora', not 'full'")

        raw_components = raw.get("components")
        if raw_components is None:
            components_block: dict[str, Any] = {}
        elif isinstance(raw_components, Mapping):
            components_block = dict(raw_components)
        else:
            raise ValueError(f"{source}: components must be a mapping")

        probe: dict[str, Any] = {"training_config": {}}
        if device_cfg_fields:
            probe["device_config"] = dict(device_cfg_fields)
        try:
            device = read_device(probe, _check_runtime_env=False)
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError(f"{source}: {error}") from None
        if device.enable_fsdp and header.method == "lora":
            raise ValueError(f"{source}: LoRA under FSDP isn't supported yet")

        if components_block:
            components_block = rules.validate_components(components_block, device, source, trainable)

        return cls(
            name=header.name.strip(),
            trainable_model=trainable,
            device_type=device_type,
            method=header.method,
            limits=limits,
            device=_freeze(device_block),
            components=_freeze(components_block),
            source=source,
            description=header.description,
            strategy=strategy,
        )


# ── Registries & built-in loading ──

_MODELS: dict[str, TrainableModel] = {}
_builtin_models_loaded = False
_PRESETS: dict[str, Preset] = {}
_builtins_loaded = False
_lock = threading.RLock()


def _configs_subdir(name: str) -> Optional[Path]:
    candidates = []
    if root := os.environ.get("TT_METAL_RUNTIME_ROOT"):
        candidates.append(Path(root) / "tt-train" / "configs" / name)
    resolved = Path(__file__).resolve()
    if len(resolved.parents) > 4:
        candidates.append(resolved.parents[4] / "configs" / name)  # tt-train/
    return next((path for path in candidates if path.is_dir()), None)


def builtin_models_dir() -> Optional[Path]:
    """``tt-train/configs/training_models``: under ``$TT_METAL_RUNTIME_ROOT``, or next to this source tree."""
    return _configs_subdir("training_models")


def builtin_presets_dir() -> Optional[Path]:
    """``tt-train/configs/training_presets``: under ``$TT_METAL_RUNTIME_ROOT``, or next to this source tree."""
    return _configs_subdir("training_presets")


def _load_yaml_source(path: Path) -> Any:
    import yaml

    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML: {error}") from error


def _parse_model_source(source: str | os.PathLike | Mapping[str, Any]) -> TrainableModel:
    if isinstance(source, Mapping):
        return TrainableModel.from_mapping(source, "a trainable model mapping")
    path = Path(source)
    return TrainableModel.from_mapping(_load_yaml_source(path), str(path))


def _parse_preset_source(
    source: str | os.PathLike | Mapping[str, Any], *, resolve_model: Optional[Callable[[str], TrainableModel]] = None
) -> Preset:
    lookup = resolve_model or _get_trainable_model_unlocked
    if isinstance(source, Mapping):
        return Preset.from_mapping(source, "a preset mapping", resolve_model=lookup)
    path = Path(source)
    return Preset.from_mapping(_load_yaml_source(path), str(path), resolve_model=lookup)


def _load_builtin_models() -> None:
    global _builtin_models_loaded
    with _lock:
        if _builtin_models_loaded:
            return
        directory = builtin_models_dir()
        if directory is None:
            _builtin_models_loaded = True
            logger.warning("no tt-train/configs/training_models found: only registered trainable models are available")
            return
        staged: dict[str, TrainableModel] = {}
        for path in sorted(directory.rglob("*.yaml")):
            entry = _parse_model_source(path)
            if entry.id in staged:
                raise ValueError(
                    f"a trainable model named {entry.id!r} is already registered ({staged[entry.id].source})"
                )
            if entry.id in _MODELS:
                raise ValueError(
                    f"a trainable model named {entry.id!r} is already registered ({_MODELS[entry.id].source})"
                )
            staged[entry.id] = entry
        _MODELS.update(staged)
        _builtin_models_loaded = True


def _load_builtins() -> None:
    global _builtins_loaded
    with _lock:
        _load_builtin_models()
        if _builtins_loaded:
            return
        directory = builtin_presets_dir()
        if directory is None:
            _builtins_loaded = True
            logger.warning("no tt-train/configs/training_presets found: only registered presets are available")
            return
        staged: dict[str, Preset] = {}
        for path in sorted(directory.rglob("*.yaml")):
            preset = _parse_preset_source(path)
            if preset.name in staged:
                raise ValueError(f"a preset named {preset.name!r} is already registered ({staged[preset.name].source})")
            if preset.name in _PRESETS:
                raise ValueError(
                    f"a preset named {preset.name!r} is already registered ({_PRESETS[preset.name].source})"
                )
            staged[preset.name] = preset
        _PRESETS.update(staged)
        _builtins_loaded = True


def register_trainable_model(source: str | os.PathLike | Mapping[str, Any]) -> TrainableModel:
    """Register the trainable model in the YAML file or mapping *source*, and return it. Each model id is registered
    once: registering it again raises ``ValueError``.

    Provisional while the generalized job config (#71314) and trainer-registration contract (#71316) are finalized."""
    with _lock:
        _load_builtin_models()
        entry = _parse_model_source(source)
        if entry.id in _MODELS:
            raise ValueError(f"a trainable model named {entry.id!r} is already registered ({_MODELS[entry.id].source})")
        _MODELS[entry.id] = entry
        return entry


def _get_trainable_model_unlocked(model_id: str) -> TrainableModel:
    with _lock:
        _load_builtin_models()
        if isinstance(model_id, str) and model_id in _MODELS:
            return _MODELS[model_id]
        registered = sorted(_MODELS)
    raise ValueError(
        f"no trainable model named {model_id!r}; registered: {registered} "
        "(register it with ttml.jobs.register_trainable_model)"
    )


def trainable_models() -> list[TrainableModel]:
    """Every registered trainable model, built-ins and plug-ins included, sorted by id."""
    from .plugins import load_plugins

    load_plugins()
    with _lock:
        _load_builtin_models()
        return [_MODELS[model_id] for model_id in sorted(_MODELS)]


def get_trainable_model(model_id: str) -> TrainableModel:
    """The trainable model registered as *model_id* (loading plug-ins first); ``ValueError`` naming the registered ones
    when missing."""
    from .plugins import load_plugins

    load_plugins()
    return _get_trainable_model_unlocked(model_id)


def register_preset(source: str | os.PathLike | Mapping[str, Any]) -> Preset:
    """Register the preset in the YAML file *source*, or in the mapping *source*, and return it. Its ``preset.model``
    must already be registered via ``register_trainable_model``. A preset name is registered once.

    Provisional while the generalized job config (#71314) and strategy-rules contract (#71316) are finalized."""
    with _lock:
        _load_builtins()
        preset = _parse_preset_source(source)
        if preset.name in _PRESETS:
            raise ValueError(f"a preset named {preset.name!r} is already registered ({_PRESETS[preset.name].source})")
        _PRESETS[preset.name] = preset
        return preset


def presets() -> list[Preset]:
    """Every registered preset, built-ins and plug-ins included, by name."""
    from .plugins import load_plugins

    load_plugins()
    with _lock:
        _load_builtins()
        return [_PRESETS[name] for name in sorted(_PRESETS)]


def get_preset(name: str) -> Preset:
    """The preset registered as *name* (loading plug-ins first); ``ValueError`` naming the registered ones when there
    is none."""
    from .plugins import load_plugins

    load_plugins()
    with _lock:
        _load_builtins()
        if isinstance(name, str) and name in _PRESETS:
            return _PRESETS[name]
        registered = sorted(_PRESETS)
    raise ValueError(f"no preset named {name!r}; registered: {registered}")


def find_presets(model: str, device_type: str, method: str, *, strategy: Optional[str] = None) -> list[Preset]:
    """The presets that train *model* (a hub id, or a local directory: ``Preset.covers``) on *device_type* with
    *method* (``lora`` or ``full``), optionally filtered to *strategy* (loading plug-ins first)."""
    from .plugins import load_plugins

    load_plugins()
    wanted_device = device_type.strip().lower()
    wanted_strategy = strategy.strip() if strategy is not None else None
    return [
        p
        for p in presets()
        if p.device_type == wanted_device
        and p.method == method
        and (wanted_strategy is None or p.strategy == wanted_strategy)
        and p.covers(model)
    ]


def method_of(config: Mapping[str, Any]) -> str:
    """``lora`` when the config's ``sft_config`` sets LoRA, else ``full``."""
    training = config.get("training_config")
    sft = training.get("sft_config") if isinstance(training, Mapping) else None
    if not isinstance(sft, Mapping):
        return "full"
    return "lora" if sft.get("lora") is not None else "full"


# ── Shared component validators & appliers (reusable across general and future specialized trainers) ──


class _NonNullBlock(_FrozenBlock):
    """Frozen Pydantic block that rejects explicit YAML ``null`` on any provided key."""

    @model_validator(mode="before")
    @classmethod
    def _reject_null_values(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            for key, value in data.items():
                if value is None and key in cls.model_fields:
                    raise ValueError(f"{key} must not be null")
        return data


class ModelComponentBlock(_NonNullBlock):
    """``components.model`` schema: provider, transformer overrides, ``reduce_dtype``, and finite options."""

    provider: Optional[NonEmptyStr] = None
    model_type: Optional[NonEmptyStr] = None
    runner_type: Optional[NonEmptyStr] = None
    embedding_placement: Optional[NonEmptyStr] = None
    reduce_dtype: Optional[NonEmptyStr] = None
    options: Optional[dict[str, Any]] = None

    @field_validator("options")
    @classmethod
    def _finite_options(cls, value: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if value is not None:
            check_finite_values(value, "options")
        return value

    @field_validator("provider", "model_type", "runner_type", "embedding_placement", "reduce_dtype")
    @classmethod
    def _strip_str(cls, value: Optional[str]) -> Optional[str]:
        return value.strip() if value is not None else None

    @field_validator("reduce_dtype")
    @classmethod
    def _valid_reduce_dtype(cls, value: Optional[str]) -> Optional[str]:
        if value is not None:
            from ttml.common.utils import validate_precision

            try:
                validate_precision({"reduce_dtype": value})
            except (TypeError, ValueError, RuntimeError) as error:
                raise ValueError(str(error)) from None
        return value

    @model_validator(mode="after")
    def _non_empty(self) -> "ModelComponentBlock":
        if not self.model_fields_set:
            raise ValueError("components.model must be a non-empty mapping")
        return self


class OptimizerComponentBlock(_NonNullBlock):
    """``components.optimizer`` schema: optimizer ``type``, ``master_dtype``, and finite options."""

    type: Optional[NonEmptyStr] = None
    master_dtype: Optional[NonEmptyStr] = None
    options: Optional[dict[str, Any]] = None

    @field_validator("type", "master_dtype")
    @classmethod
    def _strip_str(cls, value: Optional[str]) -> Optional[str]:
        return value.strip() if value is not None else None

    @field_validator("master_dtype")
    @classmethod
    def _valid_master_dtype(cls, value: Optional[str]) -> Optional[str]:
        if value is not None:
            from ttml.common.utils import validate_precision

            try:
                validate_precision({"master_dtype": value})
            except (TypeError, ValueError, RuntimeError) as error:
                raise ValueError(str(error)) from None
        return value

    @field_validator("options")
    @classmethod
    def _valid_options(cls, value: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if value is not None:
            if forbidden := sorted(set(value) & {"type", "master_dtype"}):
                raise ValueError(f"may not contain {forbidden} (set them directly on components.optimizer)")
            check_finite_values(value, "options")
        return value

    @model_validator(mode="after")
    def _check_fields(self) -> "OptimizerComponentBlock":
        if self.options is not None and self.type is None:
            raise ValueError("components.optimizer.options requires components.optimizer.type")
        if self.type is None and self.master_dtype is None:
            raise ValueError("components.optimizer must set 'type' and/or 'master_dtype'")
        return self


class LossComponentBlock(_NonNullBlock):
    """``components.loss`` schema: loss ``type`` and optional finite options."""

    type: NonEmptyStr
    options: Optional[dict[str, Any]] = None

    @field_validator("type")
    @classmethod
    def _strip_type(cls, value: str) -> str:
        return value.strip()

    @field_validator("options")
    @classmethod
    def _finite_options(cls, value: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if value is not None:
            check_finite_values(value, "options")
        return value


class SFTComponentsBlock(_NonNullBlock):
    """``components`` schema for the built-in ``sft`` preset strategy."""

    model: Optional[ModelComponentBlock] = None
    optimizer: Optional[OptimizerComponentBlock] = None
    loss: Optional[LossComponentBlock] = None


def _validate_sft_components(
    components: Mapping[str, Any],
    device: Any,
    source: str,
    trainable: Optional[TrainableModel] = None,
) -> dict[str, Any]:
    """Validate ``components`` for the built-in ``sft`` preset strategy via strict Pydantic ``Block`` schemas."""
    from .config import read_transformer

    try:
        parsed = read_block(SFTComponentsBlock, components, "components")
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from None

    normalized: dict[str, Any] = {}
    if parsed.model is not None:
        model_out = parsed.model.model_dump(exclude_unset=True)
        tf_fields = {k: model_out[k] for k in _MODEL_TRANSFORMER_KEYS if k in model_out}
        if tf_fields:
            try:
                transformer = read_transformer({"training_config": {}, "transformer_config": tf_fields})
            except (TypeError, ValueError, RuntimeError) as error:
                raise ValueError(f"{source}: {error}") from None
            if parsed.model.provider in (None, "hf") and transformer.embedding_placement is not None:
                known_type = transformer.model_type
                if known_type is None and trainable is not None and trainable.hf_config is not None:
                    raw_hf_type = trainable.hf_config.get("model_type")
                    if isinstance(raw_hf_type, str) and raw_hf_type.strip():
                        known_type = raw_hf_type.strip()
                if known_type is not None and known_type != "llama":
                    raise ValueError(
                        f"{source}: components.model.embedding_placement is only supported for 'llama' models, "
                        f"not {known_type!r}"
                    )
            if transformer.embedding_placement not in (None, "replicated") and not device.enable_tp:
                raise ValueError(
                    f"{source}: components.model.embedding_placement {transformer.embedding_placement!r} "
                    "requires device.enable_tp: true"
                )
            if transformer.embedding_placement is not None:
                model_out["embedding_placement"] = transformer.embedding_placement
        normalized["model"] = model_out
    if parsed.optimizer is not None:
        normalized["optimizer"] = parsed.optimizer.model_dump(exclude_unset=True)
    if parsed.loss is not None:
        normalized["loss"] = parsed.loss.model_dump(exclude_unset=True)
    return normalized


def _ensure_mapping(parent: dict[str, Any], key: str, path: str) -> dict[str, Any]:
    raw = parent.get(key)
    if raw is None:
        target: dict[str, Any] = {}
        parent[key] = target
        return target
    if isinstance(raw, Mapping):
        target = dict(raw)
        parent[key] = target
        return target
    raise ValueError(f"{path} must be a mapping, got {raw!r}")


def _merge_pinned_mapping(
    preset_name: str,
    parent: dict[str, Any],
    key: str,
    pinned: Mapping[str, Any],
    *,
    path: str,
    empty_mapping_keys: tuple[str, ...] = (),
) -> None:
    """Merge *pinned* keys into ``parent[key]`` (creating it if absent or None), preserving unpinned job keys and
    refusing a job that explicitly sets a key pinned by the preset."""
    if not pinned:
        return
    target = _ensure_mapping(parent, key, path)
    clash = []
    for k in pinned:
        if k not in target:
            continue
        val = target[k]
        if val is None or (k in empty_mapping_keys and isinstance(val, Mapping) and not val):
            continue
        clash.append(k)
    if clash:
        raise ValueError(f"the preset {preset_name!r} sets {path} {sorted(clash)}: the job may not")
    target.update(_thaw(pinned))


def _apply_model_component(preset: Preset, config: dict[str, Any], *, strategy_key: str) -> None:
    tf_pinned = {k: preset.model_component[k] for k in _MODEL_TRANSFORMER_KEYS if k in preset.model_component}
    if tf_pinned:
        raw_training = config.get("training_config")
        if isinstance(raw_training, Mapping) and raw_training.get("model_config") is not None:
            raise ValueError(
                f"the preset {preset.name!r} sets model settings ({sorted(tf_pinned)}): a job using it may not also "
                "set training_config.model_config (use inline transformer_config instead)"
            )
        _merge_pinned_mapping(preset.name, config, "transformer_config", tf_pinned, path="transformer_config")

    pinned_model = {k: preset.model_component[k] for k in ("provider", "options") if k in preset.model_component}
    if preset.reduce_dtype is not None or pinned_model:
        training = _ensure_mapping(config, "training_config", "training_config")
        if preset.reduce_dtype is not None:
            _merge_pinned_mapping(
                preset.name,
                training,
                "precision",
                {"reduce_dtype": preset.reduce_dtype},
                path="training_config.precision",
            )
        if pinned_model:
            strat_block = _ensure_mapping(training, strategy_key, f"training_config.{strategy_key}")
            _merge_pinned_mapping(
                preset.name,
                strat_block,
                "model",
                pinned_model,
                path=f"training_config.{strategy_key}.model",
                empty_mapping_keys=("options",),
            )


def _apply_optimizer_component(preset: Preset, config: dict[str, Any]) -> None:
    if preset.master_dtype is None and not preset.optimizer_config:
        return
    training = _ensure_mapping(config, "training_config", "training_config")
    if preset.master_dtype is not None:
        _merge_pinned_mapping(
            preset.name,
            training,
            "precision",
            {"master_dtype": preset.master_dtype},
            path="training_config.precision",
        )
    if preset.optimizer_config:
        _merge_pinned_mapping(
            preset.name, training, "optimizer", preset.optimizer_config, path="training_config.optimizer"
        )


_DEFAULT_SFT_LOSS = MappingProxyType({"type": "cross_entropy"})


def _apply_loss_component(preset: Preset, config: dict[str, Any], *, strategy_key: str) -> None:
    pinned_loss = {k: preset.loss_component[k] for k in LossComponentBlock.model_fields if k in preset.loss_component}
    training = _ensure_mapping(config, "training_config", "training_config")
    strat_block = _ensure_mapping(training, strategy_key, f"training_config.{strategy_key}")
    if not pinned_loss:
        # Presets that do not define a custom loss default to built-in cross_entropy when the job leaves loss unset.
        if strat_block.get("loss") is None:
            strat_block["loss"] = _thaw(_DEFAULT_SFT_LOSS)
        return
    _merge_pinned_mapping(
        preset.name,
        strat_block,
        "loss",
        pinned_loss,
        path=f"training_config.{strategy_key}.loss",
        empty_mapping_keys=("options",),
    )


def _apply_sft_components(preset: Preset, config: dict[str, Any]) -> None:
    """Translate ``preset.components`` into the current ``train.py``-style SFT job config."""
    _apply_model_component(preset, config, strategy_key="sft_config")
    _apply_optimizer_component(preset, config)
    _apply_loss_component(preset, config, strategy_key="sft_config")


_STRATEGY_PRESET_RULES: dict[str, _StrategyPresetRules] = {
    "sft": _StrategyPresetRules(
        config_key="sft_config",
        validate_components=_validate_sft_components,
        apply_components=_apply_sft_components,
        method_of=method_of,
    ),
}


def _strategy_rules(strategy: str, source: str) -> _StrategyPresetRules:
    if (rules := _STRATEGY_PRESET_RULES.get(strategy)) is None:
        raise ValueError(
            f"{source}: preset.strategy {strategy!r}: supported preset strategies are {sorted(_STRATEGY_PRESET_RULES)}"
        )
    return rules


def _target_allowed(target: str, allowed: set[str]) -> bool:
    """Return True when *target* is in *allowed*, or is a dot-qualified HF path whose leaf projection is in *allowed*."""
    if target in allowed:
        return True
    if "." in target:
        parts = target.split(".")
        if all(parts) and parts[-1] in allowed:
            return True
    return False


def _check_model_limits(preset: Preset, config: Mapping[str, Any], *, strategy_key: str) -> None:
    """Check ``limits.model`` bounds (currently LoRA rank and allowed projection targets) against *config*."""
    model_limits = preset.limits.model
    if model_limits is None or model_limits.lora is None:
        return
    lora_limits = model_limits.lora
    name = f"the preset {preset.name!r}"
    training = config.get("training_config") or {}
    strat_block = training.get(strategy_key) or {}
    raw_lora = strat_block.get("lora")
    if raw_lora is None:
        return
    if not isinstance(raw_lora, Mapping):
        raise ValueError(f"training_config.{strategy_key}.lora must be a mapping, got {raw_lora!r}")
    if lora_limits.max_rank is not None:
        rank = raw_lora.get("r")
        if rank is not None:
            if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
                raise ValueError(f"training_config.{strategy_key}.lora.r must be a positive integer, got {rank!r}")
            if rank > lora_limits.max_rank:
                raise ValueError(
                    f"training_config.{strategy_key}.lora.r {rank} is past {name}'s limits.model.lora.max_rank "
                    f"({lora_limits.max_rank})"
                )
    if lora_limits.target_modules is not None:
        allowed = set(lora_limits.target_modules)
        targets = raw_lora.get("target_modules")
        if targets is not None:
            if isinstance(targets, NON_SEQ_ITERABLES) or not isinstance(targets, Sequence):
                raise ValueError(
                    f"training_config.{strategy_key}.lora.target_modules must be a sequence of projection names, "
                    f"got {targets!r}"
                )
            if not targets:
                raise ValueError(f"training_config.{strategy_key}.lora.target_modules must not be empty")
            bad_items = [t for t in targets if not isinstance(t, str) or not t.strip()]
            if bad_items:
                raise ValueError(
                    f"training_config.{strategy_key}.lora.target_modules must contain non-empty strings, "
                    f"got {bad_items!r}"
                )
            disallowed = sorted({t.strip() for t in targets if not _target_allowed(t.strip(), allowed)})
            if disallowed:
                raise ValueError(
                    f"training_config.{strategy_key}.lora.target_modules {disallowed} are not in {name}'s "
                    f"limits.model.lora.target_modules ({list(lora_limits.target_modules)})"
                )


def apply_preset(preset: Preset | str, job: Mapping[str, Any]) -> dict:
    """The config of *job* laid over *preset* (a ``Preset`` or a registered name), checked with no device: the job
    may not set what the preset sets, and its model, method and bounds must stay within the preset's limits."""
    from .config import read_transformer
    from .plugins import load_plugins
    from .strategies import strategy_config_keys

    if not isinstance(job, Mapping):
        raise ValueError(f"the job config must be a mapping, got {job!r}")
    load_plugins()
    if isinstance(preset, str):
        preset = get_preset(preset)
    elif not isinstance(preset, Preset):
        raise TypeError(f"preset must be a Preset or str, got {type(preset).__name__}")
    rules = _strategy_rules(preset.strategy, preset.source)
    config = _thaw(job)
    raw_training = config.get("training_config")
    if raw_training is not None and not isinstance(raw_training, Mapping):
        raise ValueError(f"training_config must be a mapping, got {raw_training!r}")
    if raw_training is None:
        raise ValueError(
            f"the preset {preset.name!r} is for strategy {preset.strategy!r}: "
            f"job needs a mapping at training_config.{rules.config_key}"
        )
    foreign = sorted(k for k in strategy_config_keys() if k != rules.config_key and k in raw_training)
    if foreign:
        raise ValueError(
            f"the preset {preset.name!r} is for strategy {preset.strategy!r} "
            f"(training_config.{rules.config_key}), not {foreign}"
        )
    if not isinstance(raw_training.get(rules.config_key), Mapping):
        raise ValueError(
            f"the preset {preset.name!r} is for strategy {preset.strategy!r}: "
            f"job needs a mapping at training_config.{rules.config_key}"
        )

    # 1. Apply device topology (device minus `type`). The preset owns device_config unconditionally.
    device_cfg = preset.device_config
    raw_device = config.get("device_config")
    if raw_device is None:
        if device_cfg:
            config["device_config"] = _thaw(device_cfg)
    elif isinstance(raw_device, Mapping):
        if raw_device:
            raise ValueError(
                f"the preset {preset.name!r} sets device_config; the job may not set {sorted(raw_device, key=str)}"
            )
        if device_cfg:
            config["device_config"] = _thaw(device_cfg)
    else:
        raise ValueError(f"device_config must be a mapping, got {raw_device!r}")

    # 2. Apply strategy-scoped components (and strategy defaults such as cross_entropy loss).
    rules.apply_components(preset, config)

    # 3. Validate coverage, method, and bring-up limits.
    training = config.get("training_config") or {}
    name = f"the preset {preset.name!r}"
    source = training.get("model_source")
    if (why := preset._not_covered(source)) is not None:
        local = " or a local directory whose config.json has its hf_config" if preset.hf_config else ""
        raise ValueError(f"{name} trains {preset.model_id!r}{local}, not {source!r}{why}")
    if (method := rules.method_of(config)) != preset.method:
        raise ValueError(f"{name} is for {preset.method} training, and the job's is {method}")
    length = read_transformer(config).max_sequence_length
    max_seq = preset.limits.general.max_sequence_length
    if length > max_seq:
        raise ValueError(f"transformer_config.max_sequence_length {length} is past {name}'s {max_seq}")
    _check_model_limits(preset, config, strategy_key=rules.config_key)
    return config
