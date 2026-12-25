# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The model a run trains: its settings, and the providers that find, check and build it.

A model provider makes the model in two steps, so a bad request fails before a device opens. Its factory,
``factory(settings, mesh)``, runs with no device open: it finds or fetches the model and checks it against the mesh
(``MeshPlan``). Its ``build()`` then runs on the open device. ``model.provider`` names it:

- ``hf`` (the default) builds a HuggingFace checkpoint, a local directory or a hub id (``training_config.model_source``),
  with ``ttml.models.check_hf`` and ``from_hf`` (built-in architectures ``llama`` and ``qwen3``;
  ``transformer_config.model_type`` overrides the checkpoint's ``model_type`` when needed).
- ``register_model_provider`` adds one, for a model from elsewhere (a service's store, random init, or a non-HF
  architecture). Non-HF providers set ``exports_hf = False`` and return ``BuiltModel(model, base, hf_spec=None)``;
  they train with ``tt`` checkpoints (or no checkpoints) and do not need ``model_source`` or ``hf_spec``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional, Protocol

from ._registry import Registry
from .device import MeshPlan

if TYPE_CHECKING:
    from ttml.modules import LoraConfig


@dataclass(frozen=True)
class ModelSettings:
    """The model a run trains, as its config names it: the provider that builds it (``model.provider``) and from what
    (``training_config.model_source`` — optional for non-HF providers — plus ``revision`` and ``options``), the
    implementation and runner (``transformer_config.model_type`` and ``runner_type``; None for defaults), the
    sequence length, optional TP ``embedding_placement``, and LoRA (None trains every weight)."""

    provider: str
    name: Optional[str]
    max_sequence_length: int
    revision: Optional[str] = None
    options: Mapping[str, Any] = field(default_factory=dict)
    model_type: Optional[str] = None
    runner_type: Optional[str] = None
    lora: Optional["LoraConfig"] = None
    embedding_placement: Optional[str] = None


@dataclass
class BuiltModel:
    """A model on the device, as a provider's ``build()`` returns it.

    Attributes:
        model: What trains: a ``LoraModel`` with LoRA, whose adapters alone take a gradient.
        base: The model under the adapters; ``model`` itself without LoRA.
        hf_spec: The base model's declarative HuggingFace spec (``ttml.formats.hf.HfSpec``), which the ``peft`` and
            ``hf`` checkpoint formats write by; None when the model has no HF form (it saves ``tt`` checkpoints alone).
        hf_source_dir: An HF directory whose config and tokenizer files an ``hf`` checkpoint copies.
        loaded: Optional :class:`ttml.formats.hf.LoadResult` returned by ``ttml.formats.hf.load`` so
            ``ttml.jobs.bringup`` can verify no parameter was left at initialization; None when a provider does not
            report a load result.
    """

    model: Any
    base: Any
    hf_spec: Optional[Any] = None
    hf_source_dir: Optional[str] = None
    loaded: Optional[Any] = None


class ModelProvider(Protocol):
    """A model a run trains, as its factory ``factory(settings: ModelSettings, mesh: MeshPlan)`` returns it with no
    device open, after every check it can make there.

    Attributes:
        tokenizer: What the data is tokenized with; None when the model ships none.
        base_model: The base model's name in checkpoints (``adapter_config.json``, ``trainer_state.json``); may be
            None for non-HF providers using ``tt`` checkpoints.
        exports_hf: Whether ``build()`` gives an ``hf_spec``, which the ``peft`` and ``hf`` formats need. Such a
            provider also gives, with no device, ``hf_source_dir`` (the HF directory whose config and tokenizer files
            an ``hf`` checkpoint copies) and ``hf_spec(parameter_names)``, which ``ttml.jobs.export`` writes a
            ``tt`` checkpoint by.
    """

    tokenizer: Any
    base_model: Optional[str]
    exports_hf: bool

    def build(self) -> BuiltModel:
        """The model, on the open device."""
        ...


_MODEL_PROVIDERS: Registry = Registry("model provider", "model.provider")


def register_model_provider(name: str, factory: Any) -> None:
    """Make ``model.provider: <name>`` build the model with ``factory(settings, mesh)``, a ``ModelProvider``."""
    _MODEL_PROVIDERS.register(name, factory)


def model_provider_names() -> list[str]:
    return _MODEL_PROVIDERS.names()


def check_model_options(settings: ModelSettings, where: str = "training_config.sft_config.model.options") -> None:
    """Verify ``settings.provider`` is registered and check ``settings.options`` against its ``Options`` schema."""
    _MODEL_PROVIDERS.validate_options(settings.provider, settings.options, where)


def build_model_provider(settings: ModelSettings, mesh: MeshPlan) -> ModelProvider:
    """The provider ``settings.provider`` names, made with no device open."""
    return _MODEL_PROVIDERS.get(settings.provider)(settings, mesh)


def resolve_hf_dir(name: str, revision: Optional[str] = None, *, include_weights: bool = True) -> str:
    """A local HuggingFace directory as is (expanding ``~``); a hub id (``org/name``) downloaded at *revision*
    (weights, config and tokenizer files when *include_weights* is ``True``, else config and tokenizer files only). A
    name that is a path (or an existing local file) rather than a directory is refused instead of looked up on the hub,
    and so is a revision of a local directory."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("training_config.model_source must be a non-empty directory path or hub id")
    stripped = name.strip()
    expanded = Path(stripped).expanduser()
    if expanded.is_dir():
        if revision is not None:
            raise ValueError(
                f"model.revision ({revision!r}) picks a version of a hub model, but "
                f"training_config.model_source {name!r} is a local directory"
            )
        return str(expanded)
    if (
        expanded.exists()
        or expanded.is_symlink()
        or stripped.startswith(("/", ".", "~"))
        or stripped.endswith("/")
        or stripped.count("/") > 1
    ):
        raise FileNotFoundError(f"training_config.model_source {name!r} is not a directory (nor a hub id: org/name)")
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.model", "*.txt", "*.jinja"]
    if include_weights:
        patterns.insert(1, "*.safetensors")
    return snapshot_download(
        repo_id=stripped,
        revision=revision,
        allow_patterns=patterns,
    )


def _hf_tokenizer(directory: str) -> Any:
    """The checkpoint's tokenizer, or None when it ships none (data that comes tokenized needs none)."""
    if not any((Path(directory) / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "vocab.json")):
        return None
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(directory)


def _runner_overrides(settings: ModelSettings) -> dict:
    """The model-config field ``transformer_config.runner_type`` sets, for ``check_hf`` / ``from_hf``: none when
    unset, so the implementation's default runs."""
    if settings.runner_type is None:
        return {}
    import ttml

    runner = ttml.models.RunnerType
    return {"runner_type": runner.MemoryEfficient if settings.runner_type == "memory_efficient" else runner.Default}


def _placement_overrides(settings: ModelSettings, mesh: MeshPlan, directory: str) -> dict:
    """Resolve ``embedding_placement`` for ``check_hf`` / ``from_hf``: explicit config wins (validated against the
    model architecture and TP mode); otherwise tied Llama checkpoints default to ``VocabParallel`` under tensor
    parallel so models like Llama-3.2-1B run out of the box."""
    from ttml.models import EmbeddingPlacement

    hf_cfg: dict[str, Any] = {}
    config_path = Path(directory) / "config.json"
    if config_path.is_file():
        from ttml.formats import hf as hf_format

        try:
            hf_cfg = hf_format.read_hf_config(config_path)
        except Exception:  # noqa: BLE001 -- let check_hf report malformed config.json
            hf_cfg = {}

    resolved_type = settings.model_type if settings.model_type is not None else hf_cfg.get("model_type")
    if settings.embedding_placement is not None:
        placement = EmbeddingPlacement.from_string(settings.embedding_placement)
        if resolved_type is not None and resolved_type != "llama":
            raise ValueError(
                f"transformer_config.embedding_placement is only supported for 'llama' models, not {resolved_type!r}"
            )
        if not mesh.tensor_parallel and placement != EmbeddingPlacement.Replicated:
            raise ValueError(
                f"transformer_config.embedding_placement {placement.value!r} requires device_config.enable_tp: true"
            )
        return {"embedding_placement": placement} if resolved_type == "llama" else {}
    if mesh.tensor_parallel and resolved_type == "llama" and hf_cfg.get("tie_word_embeddings") is True:
        return {"embedding_placement": EmbeddingPlacement.VocabParallel}
    return {}


class HfModelProvider:
    """``hf``: a HuggingFace checkpoint, a local directory or a hub id (``name``, at ``revision``), built with
    ``ttml.models.from_hf`` by the implementation ``model_type`` names (by default the checkpoint's), with
    ``runner_type``. Its checks (``check_hf``: the model type, the tensors, the TP split, the LoRA targets) run before
    a device opens. It takes no ``options``."""

    exports_hf = True

    def __init__(self, settings: ModelSettings, mesh: MeshPlan) -> None:
        from ttml.models import check_hf

        if not isinstance(settings.name, str) or not settings.name.strip():
            raise ValueError("training_config.model_source must name the model: a HuggingFace directory or hub id")
        if settings.options:
            raise ValueError(f"the hf model provider takes no model.options, got {sorted(settings.options)}")
        self.settings, self.mesh = settings, mesh
        self.directory = resolve_hf_dir(settings.name, settings.revision)
        self.overrides = {**_runner_overrides(settings), **_placement_overrides(settings, mesh, self.directory)}
        self.lora = settings.lora
        self.spec = check_hf(
            self.directory,
            max_sequence_length=settings.max_sequence_length,
            tp_strategy=mesh.tp_strategy,
            tp_size=mesh.tp_size if mesh.tensor_parallel else None,
            lora=self.lora,
            model_type=settings.model_type,
            **self.overrides,
        )
        self.tokenizer = _hf_tokenizer(self.directory)
        self.base_model = settings.name.strip()

    @classmethod
    def for_export(
        cls,
        settings: ModelSettings,
        mesh: MeshPlan,
        *,
        hf_source_dir: Optional[str | Path] = None,
    ) -> "HfModelProvider":
        """Build a lightweight provider for offline checkpoint export: reads ``config.json`` only (never downloads or
        validates base ``.safetensors`` weights and never loads ``AutoTokenizer``)."""
        from ttml.models.builder import _resolve_spec

        if settings.options:
            raise ValueError(f"the hf model provider takes no model.options, got {sorted(settings.options)}")
        if hf_source_dir is not None:
            from ttml.common.utils import resolve_str_path

            source = resolve_str_path(hf_source_dir, "hf_source_dir")
            revision = None
        else:
            if not isinstance(settings.name, str) or not settings.name.strip():
                raise ValueError("training_config.model_source must name the model: a HuggingFace directory or hub id")
            source = settings.name
            revision = settings.revision
        directory = resolve_hf_dir(source, revision, include_weights=False)
        overrides = {**_runner_overrides(settings), **_placement_overrides(settings, mesh, directory)}
        spec = _resolve_spec(
            directory,
            max_sequence_length=settings.max_sequence_length,
            tp_strategy=mesh.tp_strategy,
            tp_size=mesh.tp_size if mesh.tensor_parallel else None,
            lora=None,
            model_type=settings.model_type,
            overrides=overrides,
            require_tp_size=False,
            check_checkpoint=False,
        )
        obj = cls.__new__(cls)
        obj.settings, obj.mesh = settings, mesh
        obj.directory = directory
        obj.overrides = overrides
        obj.lora = settings.lora
        obj.spec = spec
        obj.tokenizer = None
        obj.base_model = (
            settings.name.strip() if isinstance(settings.name, str) and settings.name.strip() else directory
        )
        return obj

    @property
    def hf_source_dir(self) -> str:
        return self.directory

    def hf_spec(self, parameter_names: Any) -> Any:
        """The declarative HF spec for this model's parameters, from its config, with no device."""
        return self.spec.model_cls.hf_spec(self.spec.config, parameter_names)

    def build(self) -> BuiltModel:
        from ttml.models import from_hf

        built = from_hf(
            self.spec,
            fsdp=self.mesh.fsdp_replicate if self.mesh.fsdp else None,
            fsdp_lazy_init=self.mesh.lazy_parameter_init,
        )
        return BuiltModel(built.model, built.base, built.hf_spec, hf_source_dir=self.directory, loaded=built.loaded)


register_model_provider("hf", HfModelProvider)
