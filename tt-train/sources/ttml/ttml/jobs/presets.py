# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Presets: how to train a model on a kind of hardware with a method, and the limits it was tested at.

A preset is decoupled from ``train.py``'s ``training_config`` / ``transformer_config`` layout. It holds three top-level
blocks:

- ``preset``: identity, covered models (hub ids and optional ``hf_config`` for local checkpoints), ``device_type``,
  ``method`` (``lora`` or ``full``), ``strategy`` (default ``sft``), and tested ``limits``;
- ``device``: the mesh and parallelism (``mesh_shape``, ``enable_ddp``, ``enable_fsdp``, ``enable_tp``, ...);
- ``components``: optional pinned implementations and execution settings per component:
  - ``model``: ``provider``, ``model_type``, ``runner_type``, ``embedding_placement``, ``reduce_dtype``, ``options``;
  - ``optimizer``: ``type``, ``master_dtype``, ``options`` (merged at key level so the job still supplies
    hyperparameters such as ``lr``);
  - ``loss``: ``type``, ``options``.

``tt-train/configs/training_presets/llama_3_1_8b/p150_lora.yaml``:

    preset:
      name: llama-3.1-8b/p150-lora
      models: [meta-llama/Llama-3.1-8B-Instruct, meta-llama/Llama-3.1-8B]
      hf_config:                      # the values in their config.json the limits depend on: a local directory
        model_type: llama             # whose config.json has them (a copy or a fine-tune) is covered too
        hidden_size: 4096
        intermediate_size: 14336
        num_hidden_layers: 32
        num_attention_heads: 32
        num_key_value_heads: 8
        vocab_size: 128256
        tie_word_embeddings: false
      device_type: p150
      method: lora                    # lora: sft_config.lora is set; full: every weight trains
      limits:                         # the largest job it was run at
        max_sequence_length: 1024     # transformer_config.max_sequence_length
        max_tokens_per_device: 2048   # training_config.batch_size per data-parallel device, times that length
    device:
      mesh_shape: [1, 1]
    components:
      model:
        runner_type: memory_efficient   # gradient checkpointing: recompute each block in the backward pass

``register_preset`` registers one, from a YAML file or a mapping: a plug-in registers its own from its plug-in module.
The built-in ones are the files under ``tt-train/configs/training_presets``. ``apply_preset(name, job)`` lays a job over
a preset, with no device and before anything is downloaded: the job may not set what the preset sets, its model must
be one the preset covers (a hub id it names, or a local directory whose ``config.json`` has its ``hf_config``) and its
method the preset's, and it must stay within the limits.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, Optional

from pydantic import Field, model_validator

from ._block import Block, NonEmptyStr, StrictInt, read_block

logger = logging.getLogger(__name__)

# Top-level blocks a preset YAML may contain alongside `preset`.
PRESET_BLOCKS = ("device", "components")

# Component keys allowed by the built-in `sft` preset strategy.
_SFT_COMPONENTS = ("model", "optimizer", "loss")
_MODEL_KEYS = ("provider", "model_type", "runner_type", "embedding_placement", "reduce_dtype", "options")
_MODEL_TRANSFORMER_KEYS = ("model_type", "runner_type", "embedding_placement")
_OPTIMIZER_KEYS = ("type", "master_dtype", "options")
_LOSS_KEYS = ("type", "options")


@dataclass(frozen=True)
class _StrategyPresetRules:
    """Strategy-specific preset rules, isolated so future strategies (e.g. GRPO or specialized/fused trainers) can
    register their own component schema and job mapping without changing ``Preset.from_mapping`` or ``apply_preset``."""

    config_key: str
    validate_components: Callable[[Mapping[str, Any], Any, str], None]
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


def _check_finite_values(value: Any, path: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path} must not contain non-finite float {value!r}")
    if isinstance(value, Mapping):
        for k, v in value.items():
            _check_finite_values(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _check_finite_values(item, f"{path}[{idx}]")


def _freeze(value: Any) -> Any:
    """Recursively wrap mappings in ``MappingProxyType`` and sequences in tuples so registered presets stay immutable."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return copy.deepcopy(value)


def _thaw(value: Any) -> Any:
    """Convert frozen ``MappingProxyType`` / ``tuple`` preset fragments back into plain mutable dicts / lists."""
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(v) for v in value]
    return copy.deepcopy(value)


class Limits(Block):
    """The largest job a preset was run at: its sequence length, and its tokens per data-parallel device a step
    (``training_config.batch_size`` over those devices, times the sequence length)."""

    max_sequence_length: StrictInt = Field(gt=0, multiple_of=32)
    max_tokens_per_device: StrictInt = Field(gt=0)

    @model_validator(mode="after")
    def _tokens_fit_one_sequence(self) -> "Limits":
        if self.max_tokens_per_device < self.max_sequence_length:
            raise ValueError(
                f"max_tokens_per_device ({self.max_tokens_per_device}) must be at least "
                f"max_sequence_length ({self.max_sequence_length})"
            )
        return self


class PresetHeader(Block):
    """A preset's ``preset`` block."""

    name: NonEmptyStr
    models: list[NonEmptyStr] = Field(min_length=1)
    hf_config: Optional[dict[str, Any]] = Field(default=None, min_length=1)
    device_type: NonEmptyStr
    method: Literal["lora", "full"]
    limits: Limits
    strategy: NonEmptyStr = "sft"
    description: Optional[str] = None


@dataclass(frozen=True)
class Preset:
    """A registered preset: its header, device topology, pinned components, and where it came from."""

    name: str
    models: tuple[str, ...]
    device_type: str
    method: str
    limits: Limits
    device: Mapping[str, Any]
    components: Mapping[str, Any]
    source: str
    description: Optional[str] = None
    hf_config: Optional[Mapping[str, Any]] = None
    strategy: str = "sft"

    @property
    def model(self) -> Mapping[str, Any]:
        """The ``components.model`` block pinned by this preset (empty mapping when unset)."""
        return self.components.get("model") or MappingProxyType({})

    @property
    def model_provider(self) -> Optional[str]:
        """The ``components.model.provider`` this preset pins, or None when the job picks it."""
        return self.model.get("provider")

    @property
    def model_options(self) -> Mapping[str, Any]:
        """The ``components.model.options`` this preset pins (empty mapping when unset)."""
        return self.model.get("options") or MappingProxyType({})

    @property
    def model_type(self) -> Optional[str]:
        """The ``components.model.model_type`` override this preset pins, or None."""
        return self.model.get("model_type")

    @property
    def runner_type(self) -> Optional[str]:
        """The ``components.model.runner_type`` this preset pins, or None."""
        return self.model.get("runner_type")

    @property
    def embedding_placement(self) -> Optional[str]:
        """The ``components.model.embedding_placement`` this preset pins, or None."""
        return self.model.get("embedding_placement")

    @property
    def reduce_dtype(self) -> Optional[str]:
        """The ``components.model.reduce_dtype`` this preset pins, or None."""
        return self.model.get("reduce_dtype")

    @property
    def optimizer(self) -> Mapping[str, Any]:
        """The ``components.optimizer`` block pinned by this preset (empty mapping when unset)."""
        return self.components.get("optimizer") or MappingProxyType({})

    @property
    def optimizer_type(self) -> Optional[str]:
        """The ``components.optimizer.type`` this preset pins, or None when the job picks it."""
        return self.optimizer.get("type")

    @property
    def optimizer_options(self) -> Mapping[str, Any]:
        """The ``components.optimizer.options`` this preset pins (empty mapping when unset)."""
        return self.optimizer.get("options") or MappingProxyType({})

    @property
    def master_dtype(self) -> Optional[str]:
        """The ``components.optimizer.master_dtype`` this preset pins, or None."""
        return self.optimizer.get("master_dtype")

    @property
    def optimizer_config(self) -> Mapping[str, Any]:
        """The flat ``training_config.optimizer`` keys pinned by this preset (``type`` plus ``options``)."""
        if self.optimizer_type is None and not self.optimizer_options:
            return MappingProxyType({})
        merged: dict[str, Any] = {}
        if self.optimizer_type is not None:
            merged["type"] = self.optimizer_type
        merged.update(_thaw(self.optimizer_options))
        return _freeze(merged)

    @property
    def loss(self) -> Mapping[str, Any]:
        """The ``components.loss`` block pinned by this preset (empty mapping when unset)."""
        return self.components.get("loss") or MappingProxyType({})

    @property
    def loss_type(self) -> Optional[str]:
        """The ``components.loss.type`` this preset pins, or None when the job picks it."""
        return self.loss.get("type")

    @property
    def loss_options(self) -> Mapping[str, Any]:
        """The ``components.loss.options`` this preset pins (empty mapping when unset)."""
        return self.loss.get("options") or MappingProxyType({})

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
        """Whether the preset trains *model*: a name in ``models``, or a local HuggingFace directory whose
        ``config.json`` has every value ``hf_config`` lists (a copy or a fine-tune of one of them). A hub id is
        covered by its name only: nothing is downloaded."""
        return self._not_covered(model) is None

    def _not_covered(self, model: Any) -> Optional[str]:
        """None when the preset covers *model*; else the end of a refusal saying why ("" when the name says it)."""
        if not isinstance(model, str):
            return ""
        stripped = model.strip()
        if stripped in self.models:
            return None
        expanded = Path(stripped).expanduser() if stripped else None
        if self.hf_config is None or expanded is None or not expanded.is_dir():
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
    def from_mapping(cls, raw: Mapping[str, Any], source: str) -> "Preset":
        """A preset from its YAML's content; ``ValueError`` naming what's wrong and *source*."""
        from .config import read_device

        if not isinstance(raw, Mapping) or "preset" not in raw:
            raise ValueError(f"{source}: a preset needs a preset block (name, models, device_type, method, limits)")
        try:
            header = read_block(PresetHeader, raw["preset"], "preset")
        except ValueError as error:
            raise ValueError(f"{source}: {error}") from None
        if header.hf_config is not None:
            try:
                _check_finite_values(header.hf_config, "preset.hf_config")
            except ValueError as error:
                raise ValueError(f"{source}: {error}") from None
        strategy = header.strategy.strip()
        rules = _strategy_rules(strategy, source)

        extra_blocks = sorted(set(raw) - {"preset", *PRESET_BLOCKS})
        if extra_blocks:
            raise ValueError(f"{source}: a preset sets {list(PRESET_BLOCKS)} only; {extra_blocks} are the job's")

        raw_device = raw.get("device")
        if raw_device is None:
            device_block: dict[str, Any] = {}
        elif isinstance(raw_device, Mapping):
            device_block = dict(raw_device)
        else:
            raise ValueError(f"{source}: device must be a mapping")

        raw_components = raw.get("components")
        if raw_components is None:
            components_block: dict[str, Any] = {}
        elif isinstance(raw_components, Mapping):
            components_block = dict(raw_components)
        else:
            raise ValueError(f"{source}: components must be a mapping")

        probe = {"training_config": {}}
        if device_block:
            probe["device_config"] = dict(device_block)
        try:
            device = read_device(probe)
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError(f"{source}: {error}") from None
        if device.enable_fsdp and header.method == "lora":
            raise ValueError(f"{source}: LoRA under FSDP isn't supported yet")

        if components_block:
            rules.validate_components(components_block, device, source)

        return cls(
            name=header.name.strip(),
            models=tuple(m.strip() for m in header.models),
            device_type=header.device_type.strip().lower(),
            method=header.method,
            limits=header.limits,
            device=_freeze(device_block),
            components=_freeze(components_block),
            source=source,
            description=header.description,
            hf_config=_freeze(header.hf_config) if header.hf_config is not None else None,
            strategy=strategy,
        )


_PRESETS: dict[str, Preset] = {}
_builtins_loaded = False
_lock = threading.RLock()


def builtin_presets_dir() -> Optional[Path]:
    """``tt-train/configs/training_presets``: under ``$TT_METAL_RUNTIME_ROOT``, or next to this source tree."""
    candidates = []
    if root := os.environ.get("TT_METAL_RUNTIME_ROOT"):
        candidates.append(Path(root) / "tt-train" / "configs" / "training_presets")
    resolved = Path(__file__).resolve()
    if len(resolved.parents) > 4:
        candidates.append(resolved.parents[4] / "configs" / "training_presets")  # tt-train/
    return next((path for path in candidates if path.is_dir()), None)


def _parse_preset_source(source: str | os.PathLike | Mapping[str, Any]) -> Preset:
    if isinstance(source, Mapping):
        return Preset.from_mapping(source, "a preset mapping")
    import yaml

    path = Path(source)
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML: {error}") from error
    return Preset.from_mapping(loaded, str(path))


def _load_builtins() -> None:
    global _builtins_loaded
    with _lock:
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


def register_preset(source: str | os.PathLike | Mapping[str, Any]) -> Preset:
    """Register the preset in the YAML file *source*, or in the mapping *source*, and return it. A name is
    registered once: registering it again raises ``ValueError``."""
    with _lock:
        _load_builtins()
        preset = _parse_preset_source(source)
        if preset.name in _PRESETS:
            raise ValueError(f"a preset named {preset.name!r} is already registered ({_PRESETS[preset.name].source})")
        _PRESETS[preset.name] = preset
        return preset


def presets() -> list[Preset]:
    """Every registered preset, the built-in ones included, by name."""
    with _lock:
        _load_builtins()
        return [_PRESETS[name] for name in sorted(_PRESETS)]


def get_preset(name: str) -> Preset:
    """The preset registered as *name*; ``ValueError`` naming the registered ones when there is none."""
    with _lock:
        _load_builtins()
        if isinstance(name, str) and name in _PRESETS:
            return _PRESETS[name]
        registered = sorted(_PRESETS)
    raise ValueError(f"no preset named {name!r}; registered: {registered}")


def find_presets(model: str, device_type: str, method: str, *, strategy: Optional[str] = None) -> list[Preset]:
    """The presets that train *model* (a hub id, or a local directory: ``Preset.covers``) on *device_type* with
    *method* (``lora`` or ``full``), optionally filtered to *strategy*."""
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


def _validate_sft_components(components: Mapping[str, Any], device: Any, source: str) -> None:
    """Validate ``components`` for the built-in ``sft`` preset strategy: ``model``, ``optimizer``, and ``loss``."""
    from .config import read_precision, read_transformer

    if extra := sorted(set(components) - set(_SFT_COMPONENTS)):
        raise ValueError(
            f"{source}: of components, an sft preset sets {list(_SFT_COMPONENTS)} only; {extra} are unsupported"
        )

    if "model" in components:
        model = components["model"]
        if not isinstance(model, Mapping) or not model:
            raise ValueError(f"{source}: components.model must be a non-empty mapping")
        if extra := sorted(set(model) - set(_MODEL_KEYS)):
            raise ValueError(
                f"{source}: of components.model, a preset sets {list(_MODEL_KEYS)} only; {extra} are the job's"
            )
        if "provider" in model and (not isinstance(model["provider"], str) or not model["provider"].strip()):
            raise ValueError(f"{source}: components.model.provider must be a non-empty string")
        if "options" in model:
            if not isinstance(model["options"], Mapping):
                raise ValueError(f"{source}: components.model.options must be a mapping")
            try:
                _check_finite_values(model["options"], "components.model.options")
            except ValueError as error:
                raise ValueError(f"{source}: {error}") from None
        tf_fields = {k: model[k] for k in _MODEL_TRANSFORMER_KEYS if k in model}
        if tf_fields:
            try:
                transformer = read_transformer({"training_config": {}, "transformer_config": tf_fields})
            except (TypeError, ValueError, RuntimeError) as error:
                raise ValueError(f"{source}: {error}") from None
            if transformer.embedding_placement not in (None, "replicated") and not device.enable_tp:
                raise ValueError(
                    f"{source}: components.model.embedding_placement {transformer.embedding_placement!r} "
                    "requires device.enable_tp: true"
                )
        if "reduce_dtype" in model:
            try:
                read_precision({"training_config": {"precision": {"reduce_dtype": model["reduce_dtype"]}}})
            except (TypeError, ValueError, RuntimeError) as error:
                raise ValueError(f"{source}: components.model.reduce_dtype: {error}") from None

    if "optimizer" in components:
        opt = components["optimizer"]
        if not isinstance(opt, Mapping) or not opt:
            raise ValueError(f"{source}: components.optimizer must be a non-empty mapping")
        if extra := sorted(set(opt) - set(_OPTIMIZER_KEYS)):
            raise ValueError(
                f"{source}: of components.optimizer, a preset sets {list(_OPTIMIZER_KEYS)} only; {extra} are the job's"
            )
        if "type" in opt and (not isinstance(opt["type"], str) or not opt["type"].strip()):
            raise ValueError(f"{source}: components.optimizer.type must be a non-empty string")
        if "master_dtype" in opt:
            try:
                read_precision({"training_config": {"precision": {"master_dtype": opt["master_dtype"]}}})
            except (TypeError, ValueError, RuntimeError) as error:
                raise ValueError(f"{source}: components.optimizer.master_dtype: {error}") from None
        if "options" in opt:
            if "type" not in opt:
                raise ValueError(f"{source}: components.optimizer.options requires components.optimizer.type")
            if not isinstance(opt["options"], Mapping):
                raise ValueError(f"{source}: components.optimizer.options must be a mapping")
            if forbidden := sorted(set(opt["options"]) & {"type", "master_dtype"}):
                raise ValueError(
                    f"{source}: components.optimizer.options may not contain {forbidden} "
                    "(set them directly on components.optimizer)"
                )
            try:
                _check_finite_values(opt["options"], "components.optimizer.options")
            except ValueError as error:
                raise ValueError(f"{source}: {error}") from None
        if "type" not in opt and "master_dtype" not in opt:
            raise ValueError(f"{source}: components.optimizer must set 'type' and/or 'master_dtype'")

    if "loss" in components:
        loss = components["loss"]
        if not isinstance(loss, Mapping):
            raise ValueError(f"{source}: components.loss must be a mapping")
        if extra := sorted(set(loss) - set(_LOSS_KEYS)):
            raise ValueError(
                f"{source}: of components.loss, a preset sets {list(_LOSS_KEYS)} only; {extra} are the job's"
            )
        loss_type = loss.get("type")
        if not isinstance(loss_type, str) or not loss_type.strip():
            raise ValueError(f"{source}: components.loss.type must be a non-empty string")
        if "options" in loss:
            if not isinstance(loss["options"], Mapping):
                raise ValueError(f"{source}: components.loss.options must be a mapping")
            try:
                _check_finite_values(loss["options"], "components.loss.options")
            except ValueError as error:
                raise ValueError(f"{source}: {error}") from None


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


def _apply_sft_components(preset: Preset, config: dict[str, Any]) -> None:
    """Translate ``preset.components`` into the current ``train.py``-style SFT job config."""
    # 1. Model transformer fields (model_type, runner_type, embedding_placement) -> transformer_config.
    tf_pinned = {k: preset.model[k] for k in _MODEL_TRANSFORMER_KEYS if k in preset.model}
    if tf_pinned:
        raw_training = config.get("training_config")
        if isinstance(raw_training, Mapping) and raw_training.get("model_config") is not None:
            raise ValueError(
                f"the preset {preset.name!r} sets model settings ({sorted(tf_pinned)}): a job using it may not also "
                "set training_config.model_config (use inline transformer_config instead)"
            )
        _merge_pinned_mapping(preset.name, config, "transformer_config", tf_pinned, path="transformer_config")

    # 2. Precision derived from model.reduce_dtype & optimizer.master_dtype -> training_config.precision.
    pinned_precision = preset.precision
    pinned_opt = preset.optimizer_config
    pinned_model = {k: preset.model[k] for k in ("provider", "options") if k in preset.model}
    pinned_loss = {k: preset.loss[k] for k in _LOSS_KEYS if k in preset.loss}

    if not (pinned_precision or pinned_opt or pinned_model or pinned_loss):
        return

    training = _ensure_mapping(config, "training_config", "training_config")
    if pinned_precision:
        _merge_pinned_mapping(preset.name, training, "precision", pinned_precision, path="training_config.precision")
    if pinned_opt:
        _merge_pinned_mapping(preset.name, training, "optimizer", pinned_opt, path="training_config.optimizer")
    if pinned_model or pinned_loss:
        sft = _ensure_mapping(training, "sft_config", "training_config.sft_config")
        if pinned_model:
            _merge_pinned_mapping(
                preset.name,
                sft,
                "model",
                pinned_model,
                path="training_config.sft_config.model",
                empty_mapping_keys=("options",),
            )
        if pinned_loss:
            _merge_pinned_mapping(
                preset.name,
                sft,
                "loss",
                pinned_loss,
                path="training_config.sft_config.loss",
                empty_mapping_keys=("options",),
            )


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


def apply_preset(preset: Preset | str, job: Mapping[str, Any]) -> dict:
    """The config of *job* laid over *preset* (a ``Preset`` or a registered name), checked with no device: the job
    may not set what the preset sets, and its model, method and size must be ones the preset was run at."""
    from .config import DEFAULT_BATCH_SIZE, _get_or, _whole, read_device, read_transformer
    from .device import plan_mesh

    if not isinstance(job, Mapping):
        raise ValueError(f"the job config must be a mapping, got {job!r}")
    if isinstance(preset, str):
        preset = get_preset(preset)
    elif not isinstance(preset, Preset):
        raise TypeError(f"preset must be a Preset or str, got {type(preset).__name__}")
    rules = _strategy_rules(preset.strategy, preset.source)
    config = _thaw(job)
    raw_training = config.get("training_config")
    if raw_training is not None and not isinstance(raw_training, Mapping):
        raise ValueError(f"training_config must be a mapping, got {raw_training!r}")
    from .strategies import strategy_config_keys

    if isinstance(raw_training, Mapping):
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

    # 1. Apply device topology.
    if preset.device:
        raw_device = config.get("device_config")
        if raw_device is None:
            config["device_config"] = _thaw(preset.device)
        elif isinstance(raw_device, Mapping):
            if raw_device:
                raise ValueError(f"the preset {preset.name!r} sets device_config {sorted(raw_device)}: the job may not")
            config["device_config"] = _thaw(preset.device)
        else:
            raise ValueError(f"device_config must be a mapping, got {raw_device!r}")

    # 2. Apply strategy-scoped components.
    if preset.components:
        rules.apply_components(preset, config)

    # 3. Validate coverage, method, and hardware limits.
    training = config.get("training_config") or {}
    name = f"the preset {preset.name!r}"
    source = training.get("model_source")
    if (why := preset._not_covered(source)) is not None:
        local = " or a local directory whose config.json has its hf_config" if preset.hf_config else ""
        raise ValueError(f"{name} trains {list(preset.models)}{local}, not {source!r}{why}")
    if (method := rules.method_of(config)) != preset.method:
        raise ValueError(f"{name} is for {preset.method} training, and the job's is {method}")
    length = read_transformer(config).max_sequence_length
    limits = preset.limits
    if length > limits.max_sequence_length:
        raise ValueError(
            f"transformer_config.max_sequence_length {length} is past {name}'s {limits.max_sequence_length}"
        )
    devices = plan_mesh(read_device(config)).dp_size
    batch = _whole(_get_or(training, "batch_size", DEFAULT_BATCH_SIZE), "training_config.batch_size", 1)
    tokens = math.ceil(batch / devices) * length
    if tokens > limits.max_tokens_per_device:
        raise ValueError(
            f"training_config.batch_size {batch} over {devices} data-parallel device(s), times "
            f"{length} tokens, is {tokens} tokens a device: past {name}'s {limits.max_tokens_per_device}"
        )
    if (raw_val_batch := training.get("validation_batch_size")) is not None:
        val_batch = _whole(raw_val_batch, "training_config.validation_batch_size", 1)
        val_tokens = math.ceil(val_batch / devices) * length
        if val_tokens > limits.max_tokens_per_device:
            raise ValueError(
                f"training_config.validation_batch_size {val_batch} over {devices} data-parallel device(s), times "
                f"{length} tokens, is {val_tokens} tokens a device: past {name}'s {limits.max_tokens_per_device}"
            )
    return config
