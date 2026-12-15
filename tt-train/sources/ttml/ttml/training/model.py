# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The model a run fine-tunes: its settings, and the providers that find, check and build it.

A model provider makes the model in two steps, so a bad request fails before a device opens. Its factory,
``factory(settings, mesh)``, runs with no device open: it finds or fetches the model and checks it against the mesh
(``MeshPlan``). Its ``build()`` then runs on the open device. ``training_config.sft_config.model.provider`` names it:

- ``hf`` (the default) builds a HuggingFace checkpoint, a local directory or a hub id (``training_config.model_source``),
  with ``ttml.models.check_hf`` and ``from_hf``: every ``model_type`` registered with ``ttml.models.register_hf_model``
  trains through it, and ``transformer_config.model_type`` picks a registered one other than the checkpoint's own.
- ``register_model_provider`` adds one, for a model that comes from elsewhere (a service's own store, say) or in
  another format.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol

from pydantic import Field

from ._block import Block
from .device import MeshPlan
from .registry import Registry


class LoraSettings(Block):
    """``training_config.sft_config.lora``: LoRA adapters on the HF projections named in ``target_modules``
    (``q_proj``, ``v_proj``, ...)."""

    r: int = Field(gt=0)
    alpha: float = Field(gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(min_length=1)
    use_rslora: bool = False


@dataclass(frozen=True)
class ModelSettings:
    """The model a run trains, as its config names it: the provider that builds it (``sft_config.model.provider``) and
    from what (``training_config.model_source``, and ``sft_config.model``'s ``revision`` and ``options``), the
    implementation and runner (``transformer_config.model_type`` and ``runner_type``; None for the defaults), the
    sequence length, and LoRA (``sft_config.lora``; None trains every weight)."""

    provider: str
    name: str
    max_sequence_length: int
    revision: Optional[str] = None
    options: Mapping[str, Any] = field(default_factory=dict)
    model_type: Optional[str] = None
    runner_type: Optional[str] = None
    lora: Optional[LoraSettings] = None


@dataclass
class BuiltModel:
    """A model on the device, as a provider's ``build()`` returns it.

    Attributes:
        model: What trains: a ``LoraModel`` with LoRA, whose adapters alone take a gradient.
        base: The model under the adapters; ``model`` itself without LoRA.
        hf_spec: The base model's declarative HuggingFace spec (``ttml.formats.hf.HfSpec``), which the ``peft`` and
            ``hf`` checkpoint formats write by; None when the model has no HF form (it saves ``tt`` checkpoints alone).
        hf_source_dir: An HF directory whose config and tokenizer files an ``hf`` checkpoint copies.
    """

    model: Any
    base: Any
    hf_spec: Optional[Any] = None
    hf_source_dir: Optional[str] = None


class ModelProvider(Protocol):
    """A model a run fine-tunes, as its factory ``factory(settings: ModelSettings, mesh: MeshPlan)`` returns it with no
    device open, after every check it can make there.

    Attributes:
        tokenizer: What the data is tokenized with; None when the model ships none.
        base_model: The base model's name in checkpoints (``adapter_config.json``, ``trainer_state.json``).
        exports_hf: Whether ``build()`` gives an ``hf_spec``, which the ``peft`` and ``hf`` formats need. Such a
            provider also gives, with no device, ``hf_source_dir`` (the HF directory whose config and tokenizer files
            an ``hf`` checkpoint copies) and ``hf_spec(parameter_names)``, which ``ttml.training.export`` writes a
            ``tt`` checkpoint by.
    """

    tokenizer: Any
    base_model: str
    exports_hf: bool

    def build(self) -> BuiltModel:
        """The model, on the open device."""
        ...


_MODEL_PROVIDERS: Registry = Registry("model provider", "training_config.sft_config.model.provider")


def register_model_provider(name: str, factory: Any) -> None:
    """Make ``sft_config.model.provider: <name>`` build the model with ``factory(settings, mesh)``, a
    ``ModelProvider``."""
    _MODEL_PROVIDERS.register(name, factory)


def model_provider_names() -> list[str]:
    return _MODEL_PROVIDERS.names()


def build_model_provider(settings: ModelSettings, mesh: MeshPlan) -> ModelProvider:
    """The provider ``settings.provider`` names, made with no device open."""
    return _MODEL_PROVIDERS.get(settings.provider)(settings, mesh)


def resolve_hf_dir(name: str, revision: Optional[str] = None) -> str:
    """A local HuggingFace directory as is; a hub id (``org/name``) downloaded at *revision* (weights, config and
    tokenizer files only). A name that is a path but no directory is refused rather than looked up on the hub, and so
    is a revision of a local directory."""
    if Path(name).is_dir():
        if revision is not None:
            raise ValueError(
                f"training_config.sft_config.model.revision ({revision!r}) picks a version of a hub model, but "
                f"training_config.model_source {name!r} is a local directory"
            )
        return str(name)
    if name.startswith(("/", ".", "~")) or name.count("/") > 1:
        raise FileNotFoundError(f"training_config.model_source {name!r} is not a directory (nor a hub id: org/name)")
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=name,
        revision=revision,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"],
    )


def hf_tokenizer(directory: str) -> Any:
    """The checkpoint's tokenizer, or None when it ships none (data that comes tokenized needs none)."""
    if not any((Path(directory) / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "vocab.json")):
        return None
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(directory)


def runner_overrides(settings: ModelSettings) -> dict:
    """The model-config field ``transformer_config.runner_type`` sets, for ``check_hf`` / ``from_hf``: none when
    unset, so the implementation's default runs."""
    if settings.runner_type is None:
        return {}
    import ttml

    runner = ttml.models.RunnerType
    return {"runner_type": runner.MemoryEfficient if settings.runner_type == "memory_efficient" else runner.Default}


class HfModelProvider:
    """``hf``: a HuggingFace checkpoint, a local directory or a hub id (``name``, at ``revision``), built with
    ``ttml.models.from_hf`` by the implementation ``model_type`` names (by default the checkpoint's), with
    ``runner_type``. Its checks (``check_hf``: the model type, the tensors, the TP split, the LoRA targets) run before
    a device opens. It takes no ``options``."""

    exports_hf = True

    def __init__(self, settings: ModelSettings, mesh: MeshPlan) -> None:
        from ttml.models import HfLora, check_hf

        if settings.options:
            raise ValueError(
                f"the hf model provider takes no training_config.sft_config.model.options, got {sorted(settings.options)}"
            )
        self.settings, self.mesh = settings, mesh
        self.overrides = runner_overrides(settings)
        self.directory = resolve_hf_dir(settings.name, settings.revision)
        lora = settings.lora
        self.lora = (
            HfLora(tuple(lora.target_modules), lora.r, lora.alpha, lora.dropout, lora.use_rslora) if lora else None
        )
        self.spec = check_hf(
            self.directory,
            max_sequence_length=settings.max_sequence_length,
            tp_strategy=mesh.tp_strategy,
            tp_size=mesh.tp_size if mesh.tensor_parallel else None,
            lora=self.lora,
            model_type=settings.model_type,
            **self.overrides,
        )
        self.tokenizer = hf_tokenizer(self.directory)
        self.base_model = settings.name

    @property
    def hf_source_dir(self) -> str:
        return self.directory

    def hf_spec(self, parameter_names: Any) -> Any:
        """The declarative HF spec for this model's parameters, from its config, with no device."""
        from ttml.models import hf_architecture

        arch = hf_architecture(self.spec.model_type)
        assert arch.spec is not None
        return arch.spec(self.spec.config, parameter_names)

    def build(self) -> BuiltModel:
        from ttml.models import from_hf

        built = from_hf(
            self.directory,
            max_sequence_length=self.settings.max_sequence_length,
            tp_strategy=self.mesh.tp_strategy,
            lora=self.lora,
            model_type=self.settings.model_type,
            fsdp=self.mesh.fsdp_replicate if self.mesh.fsdp else None,
            **self.overrides,
        )
        return BuiltModel(built.model, built.base, built.hf_spec, hf_source_dir=self.directory)


register_model_provider("hf", HfModelProvider)
