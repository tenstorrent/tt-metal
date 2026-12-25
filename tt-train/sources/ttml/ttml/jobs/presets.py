# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Presets: how to train a model on a kind of hardware with a method, as a fragment of the config, and the limits it
was tested at.

A preset holds what depends on the model, the hardware and the method, and not on the job: the mesh and its
parallelism (``device_config``), the implementation, runner and TP embedding placement (``transformer_config``'s
``model_type``, ``runner_type`` and ``embedding_placement``), the precision (``training_config.precision``), and
optionally the model provider that builds the model (``training_config.sft_config.model``'s ``provider`` and
``options``). A job (the data, the hyperparameters, the run length, validation and checkpoints) is laid over it.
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
from typing import Any, Literal, Mapping, Optional

from pydantic import Field, model_validator

from ._block import Block, NonEmptyStr, StrictInt, read_block

logger = logging.getLogger(__name__)

# What a preset may set, by block: the rest of the config is the job's.
PRESET_KEYS = {
    "device_config": None,  # all of it
    "transformer_config": ("model_type", "runner_type", "embedding_placement"),
    "training_config": ("precision", "sft_config"),
}
_PRESET_SFT_KEYS = ("model",)
_PRESET_SFT_MODEL_KEYS = ("provider", "options")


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
        config = {key: value for key, value in raw.items() if key != "preset"}
        for block, value in config.items():
            if block not in PRESET_KEYS:
                raise ValueError(f"{source}: a preset sets {list(PRESET_KEYS)} only; {block} is the job's")
            if not isinstance(value, Mapping):
                raise ValueError(f"{source}: {block} must be a mapping")
            allowed = PRESET_KEYS[block]
            if allowed is not None and (extra := sorted(set(value) - set(allowed))):
                raise ValueError(f"{source}: of {block}, a preset sets {list(allowed)} only; {extra} are the job's")
            if block == "training_config" and "sft_config" in value:
                _validate_preset_sft_config(value["sft_config"], source)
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


def find_presets(model: str, device_type: str, method: str) -> list[Preset]:
    """The presets that train *model* (a hub id, or a local directory: ``Preset.covers``) on *device_type* with
    *method* (``lora`` or ``full``)."""
    return [
        p for p in presets() if p.device_type == device_type.strip().lower() and p.method == method and p.covers(model)
    ]


def method_of(config: Mapping[str, Any]) -> str:
    """``lora`` when the config's ``sft_config`` sets LoRA, else ``full``."""
    training = config.get("training_config")
    sft = training.get("sft_config") if isinstance(training, Mapping) else None
    if not isinstance(sft, Mapping):
        return "full"
    return "lora" if sft.get("lora") is not None else "full"


def _validate_preset_sft_config(raw: Any, source: str) -> None:
    """Validate ``training_config.sft_config`` inside a preset: only ``model.{provider, options}`` may be pinned."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{source}: training_config.sft_config must be a mapping")
    if extra := sorted(set(raw) - set(_PRESET_SFT_KEYS)):
        raise ValueError(
            f"{source}: of training_config.sft_config, a preset sets {list(_PRESET_SFT_KEYS)} only; {extra} are the job's"
        )
    if "model" not in raw:
        return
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
    if "options" in model and not isinstance(model["options"], Mapping):
        raise ValueError(f"{source}: training_config.sft_config.model.options must be a mapping")


def _merge_preset_sft_model(preset_name: str, held_training: dict[str, Any], preset_sft: Mapping[str, Any]) -> None:
    """Merge a preset's ``training_config.sft_config.model`` keys into *held_training*, preserving job keys such as
    ``revision`` and refusing a job that explicitly sets a key the preset pins."""
    preset_model = preset_sft.get("model")
    if not preset_model:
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
    raw_model = held_sft.get("model")
    if raw_model is None:
        held_model: dict[str, Any] = {}
        held_sft["model"] = held_model
    elif isinstance(raw_model, Mapping):
        held_model = dict(raw_model)
        held_sft["model"] = held_model
    else:
        raise ValueError(f"training_config.sft_config.model must be a mapping, got {raw_model!r}")
    clash = []
    for key in preset_model:
        if key not in held_model:
            continue
        val = held_model[key]
        if val is None or (key == "options" and isinstance(val, Mapping) and not val):
            continue
        clash.append(key)
    if clash:
        raise ValueError(
            f"the preset {preset_name!r} sets training_config.sft_config.model {sorted(clash)}: the job may not"
        )
    held_model.update(_thaw(preset_model))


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
    config = _thaw(job)
    raw_training = config.get("training_config")
    if raw_training is not None and not isinstance(raw_training, Mapping):
        raise ValueError(f"training_config must be a mapping, got {raw_training!r}")
    if (
        isinstance(raw_training, Mapping)
        and raw_training.get("model_config") is not None
        and preset.config.get("transformer_config") is not None
    ):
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
        if block == "training_config" and "sft_config" in fragment:
            other = {k: v for k, v in fragment.items() if k != "sft_config"}
            if clash := sorted(set(held) & set(other)):
                raise ValueError(f"the preset {preset.name!r} sets {block} {clash}: the job may not")
            held.update(_thaw(other))
            _merge_preset_sft_model(preset.name, held, fragment["sft_config"])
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
    if (method := method_of(config)) != preset.method:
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
