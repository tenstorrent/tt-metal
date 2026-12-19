# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Presets: how to train a model on a kind of hardware with a method, as a fragment of the config, and the limits it
was tested at.

A preset holds what depends on the model, the hardware and the method, and not on the job: the mesh and its
parallelism (``device_config``), the implementation and the runner (``transformer_config``'s ``model_type`` and
``runner_type``) and the precision (``training_config.precision``). A job (the data, the hyperparameters, the run
length, validation and checkpoints) is laid over it. ``tt-train/configs/training_presets/llama_3_1_8b/p150_lora.yaml``:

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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Optional

from pydantic import Field, ValidationError

from ._block import Block

logger = logging.getLogger(__name__)

# What a preset may set, by block: the rest of the config is the job's.
PRESET_KEYS = {
    "device_config": None,  # all of it
    "transformer_config": ("model_type", "runner_type"),
    "training_config": ("precision",),
}


class Limits(Block):
    """The largest job a preset was run at: its sequence length, and its tokens per data-parallel device a step
    (``training_config.batch_size`` over those devices, times the sequence length)."""

    max_sequence_length: int = Field(gt=0, multiple_of=32)
    max_tokens_per_device: int = Field(gt=0)


class PresetHeader(Block):
    """A preset's ``preset`` block."""

    name: str = Field(min_length=1)
    models: list[str] = Field(min_length=1)
    hf_config: Optional[dict[str, Any]] = Field(default=None, min_length=1)
    device_type: str = Field(min_length=1)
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

    def covers(self, model: str) -> bool:
        """Whether the preset trains *model*: a name in ``models``, or a local HuggingFace directory whose
        ``config.json`` has every value ``hf_config`` lists (a copy or a fine-tune of one of them). A hub id is
        covered by its name only: nothing is downloaded."""
        return self._not_covered(model) is None

    def _not_covered(self, model: Any) -> Optional[str]:
        """None when the preset covers *model*; else the end of a refusal saying why ("" when the name says it)."""
        if model in self.models:
            return None
        if self.hf_config is None or not isinstance(model, str) or not Path(model).is_dir():
            return ""
        try:
            config = json.loads((Path(model) / "config.json").read_text())
        except FileNotFoundError:
            return ": it has no config.json"
        except (OSError, ValueError) as error:
            return f": its config.json can't be read ({error})"
        wrong = [
            f"{key} {config[key]!r}, not {value!r}" if key in config else f"no {key}"
            for key, value in self.hf_config.items()
            if key not in config or config[key] != value
        ]
        return f": its config.json has {'; '.join(wrong)}" if wrong else None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], source: str) -> "Preset":
        """A preset from its YAML's content; ``ValueError`` naming what's wrong and *source*."""
        if not isinstance(raw, Mapping) or "preset" not in raw:
            raise ValueError(f"{source}: a preset needs a preset block (name, models, device_type, method, limits)")
        try:
            header = PresetHeader.model_validate(raw["preset"])
        except ValidationError as error:
            problems = "; ".join(f"preset.{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
            raise ValueError(f"{source}: {problems}") from None
        config = {key: value for key, value in raw.items() if key != "preset"}
        for block, value in config.items():
            if block not in PRESET_KEYS:
                raise ValueError(f"{source}: a preset sets {list(PRESET_KEYS)} only; {block} is the job's")
            if not isinstance(value, Mapping):
                raise ValueError(f"{source}: {block} must be a mapping")
            allowed = PRESET_KEYS[block]
            if allowed is not None and (extra := sorted(set(value) - set(allowed))):
                raise ValueError(f"{source}: of {block}, a preset sets {list(allowed)} only; {extra} are the job's")
        return cls(
            name=header.name,
            models=tuple(header.models),
            device_type=header.device_type.lower(),
            method=header.method,
            limits=header.limits,
            config=copy.deepcopy(config),
            source=source,
            description=header.description,
            hf_config=copy.deepcopy(header.hf_config),
        )


_PRESETS: dict[str, Preset] = {}
_builtins_loaded = False


def builtin_presets_dir() -> Optional[Path]:
    """``tt-train/configs/training_presets``: under ``$TT_METAL_RUNTIME_ROOT``, or next to this source tree."""
    candidates = []
    if root := os.environ.get("TT_METAL_RUNTIME_ROOT"):
        candidates.append(Path(root) / "tt-train" / "configs" / "training_presets")
    candidates.append(Path(__file__).resolve().parents[4] / "configs" / "training_presets")  # tt-train/
    return next((path for path in candidates if path.is_dir()), None)


def _load_builtins() -> None:
    global _builtins_loaded
    if _builtins_loaded:
        return
    _builtins_loaded = True
    directory = builtin_presets_dir()
    if directory is None:
        logger.warning("no tt-train/configs/training_presets found: only registered presets are available")
        return
    for path in sorted(directory.rglob("*.yaml")):
        register_preset(path)


def register_preset(source: str | os.PathLike | Mapping[str, Any]) -> Preset:
    """Register the preset in the YAML file *source*, or in the mapping *source*, and return it. A name is
    registered once: registering it again raises ``ValueError``."""
    if isinstance(source, Mapping):
        preset = Preset.from_mapping(source, "a preset mapping")
    else:
        import yaml

        path = Path(source)
        preset = Preset.from_mapping(yaml.safe_load(path.read_text()), str(path))
    if preset.name in _PRESETS:
        raise ValueError(f"a preset named {preset.name!r} is already registered ({_PRESETS[preset.name].source})")
    _PRESETS[preset.name] = preset
    return preset


def presets() -> list[Preset]:
    """Every registered preset, the built-in ones included, by name."""
    _load_builtins()
    return [_PRESETS[name] for name in sorted(_PRESETS)]


def get_preset(name: str) -> Preset:
    """The preset registered as *name*; ``ValueError`` naming the registered ones when there is none."""
    _load_builtins()
    try:
        return _PRESETS[name]
    except KeyError:
        raise ValueError(f"no preset named {name!r}; registered: {sorted(_PRESETS)}") from None


def find_presets(model: str, device_type: str, method: str) -> list[Preset]:
    """The presets that train *model* (a hub id, or a local directory: ``Preset.covers``) on *device_type* with
    *method* (``lora`` or ``full``)."""
    return [p for p in presets() if p.device_type == device_type.lower() and p.method == method and p.covers(model)]


def method_of(config: Mapping[str, Any]) -> str:
    """``lora`` when the config's ``sft_config`` sets LoRA, else ``full``."""
    sft = (config.get("training_config") or {}).get("sft_config") or {}
    return "lora" if sft.get("lora") else "full"


def apply_preset(preset: Preset | str, job: Mapping[str, Any]) -> dict:
    """The config of *job* laid over *preset* (a ``Preset`` or a registered name), checked with no device: the job
    may not set what the preset sets, and its model, method and size must be ones the preset was run at."""
    from .config import read_device, read_transformer
    from .device import plan_mesh

    preset = get_preset(preset) if isinstance(preset, str) else preset
    config = copy.deepcopy(dict(job))
    for block, keys in PRESET_KEYS.items():
        fragment = preset.config.get(block)
        if fragment is None:
            continue
        held = config.setdefault(block, {})
        clash = sorted(held if keys is None else set(held) & set(fragment))
        if clash:
            raise ValueError(f"the preset {preset.name!r} sets {block} {clash}: the job may not")
        if keys is None:
            config[block] = copy.deepcopy(dict(fragment))
        else:
            held.update(copy.deepcopy(dict(fragment)))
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
    batch = training.get("batch_size", 64)
    tokens = math.ceil(batch / devices) * length
    if tokens > limits.max_tokens_per_device:
        raise ValueError(
            f"training_config.batch_size {batch} over {devices} data-parallel device(s), times "
            f"{length} tokens, is {tokens} tokens a device: past {name}'s {limits.max_tokens_per_device}"
        )
    return config
