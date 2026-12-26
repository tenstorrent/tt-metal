# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Presets: how to train a model on a kind of hardware with a method, as a fragment of the config, and the limits it
was tested at.

A preset holds what depends on the model, the hardware and the method, and not on the job: the mesh and its
parallelism (``device_config``), the implementation, runner and TP embedding placement (``transformer_config``'s
``model_type``, ``runner_type`` and ``embedding_placement``), the precision (``training_config.precision``), and
optionally a pinned optimizer (``training_config.optimizer``, merged at key level so the job may still supply
hyperparameters such as ``lr``), model provider (``training_config.sft_config.model``'s ``provider`` and ``options``),
or loss (``training_config.sft_config.loss``'s ``type`` and ``options``). A job (the data, the hyperparameters, the run
length, validation and checkpoints) is laid over it.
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
    device_config:
      mesh_shape: [1, 1]
    transformer_config:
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

# What a preset may set, by block: the rest of the config is the job's.
_PRESET_TRAINING_SHARED_KEYS = ("precision", "optimizer")
PRESET_KEYS = {
    "device_config": None,  # all of it
    "transformer_config": ("model_type", "runner_type", "embedding_placement"),
    "training_config": (*_PRESET_TRAINING_SHARED_KEYS, "sft_config"),
}
_PRESET_SFT_KEYS = ("model", "loss")
_PRESET_SFT_MODEL_KEYS = ("provider", "options")
_PRESET_SFT_LOSS_KEYS = ("type", "options")


@dataclass(frozen=True)
class _StrategyPresetRules:
    """Strategy-specific preset rules, isolated so future strategies (e.g. GRPO or specialized trainers) can plug in
    or own these hooks on ``JobStrategy`` without changing ``Preset.from_mapping`` or ``apply_preset``."""

    config_key: str
    validate_block: Callable[[Any, str], None]
    merge_block: Callable[[str, dict[str, Any], Mapping[str, Any]], None]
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
    """A registered preset: its header's fields, the config fragment it sets, and where it came from."""

    name: str
    models: tuple[str, ...]
    device_type: str
    method: str
    limits: Limits
    config: Mapping[str, Any]
    source: str
    description: Optional[str] = None
    hf_config: Optional[Mapping[str, Any]] = None
    strategy: str = "sft"

    @property
    def model_provider(self) -> Optional[str]:
        """The ``sft_config.model.provider`` this preset pins, or None when the job picks it."""
        sft = (self.config.get("training_config") or {}).get("sft_config") or {}
        return (sft.get("model") or {}).get("provider")

    @property
    def model_options(self) -> Mapping[str, Any]:
        """The ``sft_config.model.options`` this preset pins (empty mapping when unset)."""
        sft = (self.config.get("training_config") or {}).get("sft_config") or {}
        return (sft.get("model") or {}).get("options") or MappingProxyType({})

    @property
    def loss_type(self) -> Optional[str]:
        """The ``sft_config.loss.type`` this preset pins, or None when the job picks it."""
        sft = (self.config.get("training_config") or {}).get("sft_config") or {}
        return (sft.get("loss") or {}).get("type")

    @property
    def loss_options(self) -> Mapping[str, Any]:
        """The ``sft_config.loss.options`` this preset pins (empty mapping when unset)."""
        sft = (self.config.get("training_config") or {}).get("sft_config") or {}
        return (sft.get("loss") or {}).get("options") or MappingProxyType({})

    @property
    def optimizer(self) -> Mapping[str, Any]:
        """The ``training_config.optimizer`` keys this preset pins (empty mapping when unset)."""
        return (self.config.get("training_config") or {}).get("optimizer") or MappingProxyType({})

    @property
    def optimizer_type(self) -> Optional[str]:
        """The ``training_config.optimizer.type`` this preset pins, or None when the job picks it."""
        return self.optimizer.get("type")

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
        from .config import read_device, read_precision, read_transformer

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
        allowed_training = (*_PRESET_TRAINING_SHARED_KEYS, rules.config_key)
        config = {key: value for key, value in raw.items() if key != "preset"}
        for block, value in config.items():
            if block not in PRESET_KEYS:
                raise ValueError(f"{source}: a preset sets {list(PRESET_KEYS)} only; {block} is the job's")
            if not isinstance(value, Mapping):
                raise ValueError(f"{source}: {block} must be a mapping")
            allowed = allowed_training if block == "training_config" else PRESET_KEYS[block]
            if allowed is not None and (extra := sorted(set(value) - set(allowed))):
                raise ValueError(f"{source}: of {block}, a preset sets {list(allowed)} only; {extra} are the job's")
            if block == "training_config":
                if "optimizer" in value:
                    _validate_preset_optimizer(value["optimizer"], source)
                if rules.config_key in value:
                    rules.validate_block(value[rules.config_key], source)
        probe = {"training_config": dict(config.get("training_config") or {})}
        if "device_config" in config:
            probe["device_config"] = dict(config["device_config"])
        if "transformer_config" in config:
            probe["transformer_config"] = dict(config["transformer_config"])
        transformer = None
        try:
            device = read_device(probe)
            if "transformer_config" in config:
                transformer = read_transformer(probe)
            if "precision" in probe["training_config"]:
                read_precision(probe)
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError(f"{source}: {error}") from None
        if device.enable_fsdp and header.method == "lora":
            raise ValueError(f"{source}: LoRA under FSDP isn't supported yet")
        if (
            transformer is not None
            and transformer.embedding_placement not in (None, "replicated")
            and not device.enable_tp
        ):
            raise ValueError(
                f"{source}: transformer_config.embedding_placement {transformer.embedding_placement!r} "
                "requires device_config.enable_tp: true"
            )
        return cls(
            name=header.name.strip(),
            models=tuple(m.strip() for m in header.models),
            device_type=header.device_type.strip().lower(),
            method=header.method,
            limits=header.limits,
            config=_freeze(config),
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


def _validate_preset_optimizer(raw: Any, source: str) -> None:
    """Validate ``training_config.optimizer`` inside a preset: requires a non-empty ``type`` string and finite values."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{source}: training_config.optimizer must be a mapping")
    opt_type = raw.get("type")
    if not isinstance(opt_type, str) or not opt_type.strip():
        raise ValueError(f"{source}: training_config.optimizer.type must be a non-empty string")
    try:
        _check_finite_values(raw, "training_config.optimizer")
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from None


def _validate_preset_sft_config(raw: Any, source: str) -> None:
    """Validate ``training_config.sft_config`` inside a preset: only ``model.{provider, options}`` and
    ``loss.{type, options}`` may be pinned."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{source}: training_config.sft_config must be a mapping")
    if extra := sorted(set(raw) - set(_PRESET_SFT_KEYS)):
        raise ValueError(
            f"{source}: of training_config.sft_config, a preset sets {list(_PRESET_SFT_KEYS)} only; {extra} are the job's"
        )
    if "model" in raw:
        model = raw["model"]
        if not isinstance(model, Mapping):
            raise ValueError(f"{source}: training_config.sft_config.model must be a mapping")
        if extra := sorted(set(model) - set(_PRESET_SFT_MODEL_KEYS)):
            raise ValueError(
                f"{source}: of training_config.sft_config.model, a preset sets {list(_PRESET_SFT_MODEL_KEYS)} only; "
                f"{extra} are the job's"
            )
        if "provider" in model and (not isinstance(model["provider"], str) or not model["provider"].strip()):
            raise ValueError(f"{source}: training_config.sft_config.model.provider must be a non-empty string")
        if "options" in model:
            if not isinstance(model["options"], Mapping):
                raise ValueError(f"{source}: training_config.sft_config.model.options must be a mapping")
            try:
                _check_finite_values(model["options"], "training_config.sft_config.model.options")
            except ValueError as error:
                raise ValueError(f"{source}: {error}") from None
    if "loss" in raw:
        loss = raw["loss"]
        if not isinstance(loss, Mapping):
            raise ValueError(f"{source}: training_config.sft_config.loss must be a mapping")
        if extra := sorted(set(loss) - set(_PRESET_SFT_LOSS_KEYS)):
            raise ValueError(
                f"{source}: of training_config.sft_config.loss, a preset sets {list(_PRESET_SFT_LOSS_KEYS)} only; "
                f"{extra} are the job's"
            )
        loss_type = loss.get("type")
        if not isinstance(loss_type, str) or not loss_type.strip():
            raise ValueError(f"{source}: training_config.sft_config.loss.type must be a non-empty string")
        if "options" in loss:
            if not isinstance(loss["options"], Mapping):
                raise ValueError(f"{source}: training_config.sft_config.loss.options must be a mapping")
            try:
                _check_finite_values(loss["options"], "training_config.sft_config.loss.options")
            except ValueError as error:
                raise ValueError(f"{source}: {error}") from None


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
    raw_target = parent.get(key)
    if raw_target is None:
        target: dict[str, Any] = {}
        parent[key] = target
    elif isinstance(raw_target, Mapping):
        target = dict(raw_target)
        parent[key] = target
    else:
        raise ValueError(f"{path} must be a mapping, got {raw_target!r}")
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


def _merge_preset_sft_config(preset_name: str, held_training: dict[str, Any], preset_sft: Mapping[str, Any]) -> None:
    """Merge a preset's ``training_config.sft_config`` (``model`` and ``loss``) into *held_training*, preserving
    unpinned job keys and refusing clashes."""
    if not any(preset_sft.get(section) for section in _PRESET_SFT_KEYS):
        return
    raw_sft = held_training.get("sft_config")
    if raw_sft is None:
        held_sft: dict[str, Any] = {}
        held_training["sft_config"] = held_sft
    elif isinstance(raw_sft, Mapping):
        held_sft = dict(raw_sft)
        held_training["sft_config"] = held_sft
    else:
        raise ValueError(f"training_config.sft_config must be a mapping, got {raw_sft!r}")
    if preset_model := preset_sft.get("model"):
        _merge_pinned_mapping(
            preset_name,
            held_sft,
            "model",
            preset_model,
            path="training_config.sft_config.model",
            empty_mapping_keys=("options",),
        )
    if preset_loss := preset_sft.get("loss"):
        _merge_pinned_mapping(
            preset_name,
            held_sft,
            "loss",
            preset_loss,
            path="training_config.sft_config.loss",
            empty_mapping_keys=("options",),
        )


_STRATEGY_PRESET_RULES: dict[str, _StrategyPresetRules] = {
    "sft": _StrategyPresetRules(
        config_key="sft_config",
        validate_block=_validate_preset_sft_config,
        merge_block=_merge_preset_sft_config,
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
    from .strategies import strategy_config_keys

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
    if not isinstance(raw_training, Mapping):
        raise ValueError(
            f"the preset {preset.name!r} is for strategy {preset.strategy!r}: "
            f"job requires training_config.{rules.config_key} as a mapping"
        )
    other_strategies = sorted(
        k for k in strategy_config_keys() if k != rules.config_key and raw_training.get(k) is not None
    )
    if other_strategies:
        raise ValueError(
            f"the preset {preset.name!r} is for strategy {preset.strategy!r} (training_config.{rules.config_key}), "
            f"but the job sets {other_strategies}"
        )
    if not isinstance(raw_training.get(rules.config_key), Mapping):
        raise ValueError(
            f"the preset {preset.name!r} is for strategy {preset.strategy!r}: "
            f"job requires training_config.{rules.config_key} as a mapping"
        )
    if raw_training.get("model_config") is not None and preset.config.get("transformer_config") is not None:
        raise ValueError(
            f"the preset {preset.name!r} sets transformer_config: a job using it may not also set "
            "training_config.model_config (use inline transformer_config instead)"
        )
    for block, keys in PRESET_KEYS.items():
        fragment = preset.config.get(block)
        if fragment is None:
            continue
        raw_held = config.get(block)
        if raw_held is None:
            held: dict[str, Any] = {}
            config[block] = held
        elif isinstance(raw_held, Mapping):
            held = dict(raw_held)
            config[block] = held
        else:
            raise ValueError(f"{block} must be a mapping, got {raw_held!r}")
        if block == "training_config":
            merged_keys = {"optimizer", rules.config_key}
            other = {k: v for k, v in fragment.items() if k not in merged_keys}
            if clash := sorted(set(held) & set(other)):
                raise ValueError(f"the preset {preset.name!r} sets {block} {clash}: the job may not")
            held.update(_thaw(other))
            if "optimizer" in fragment:
                _merge_pinned_mapping(
                    preset.name,
                    held,
                    "optimizer",
                    fragment["optimizer"],
                    path="training_config.optimizer",
                )
            if rules.config_key in fragment:
                rules.merge_block(preset.name, held, fragment[rules.config_key])
            continue
        clash = sorted(held if keys is None else set(held) & set(fragment))
        if clash:
            raise ValueError(f"the preset {preset.name!r} sets {block} {clash}: the job may not")
        if keys is None:
            config[block] = _thaw(fragment)
        else:
            held.update(_thaw(fragment))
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
