# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Build a ttml model from a HuggingFace checkpoint directory.

The architecture comes from ``config.json``: its ``model_type`` picks a registered ``HfArchitecture`` (Llama and Qwen3
are built in; ``register_hf_model`` adds one, from any module). ``model_type=`` picks another registered one instead:
a second implementation of an architecture, registered under its own name, builds that architecture's checkpoints.
The weights come from its ``.safetensors`` files through the model's ``hf_spec``, and LoRA adapters go on the HF
projections named (``q_proj``, ``v_proj``, ...): an adapter per projection on a fused layer, as PEFT has it.

``check_hf`` runs every check that needs no device (a supported model type, a valid config, every tensor present with
the shape the config implies, LoRA targets the model has), so a job fails on a bad request before it opens a device.
``from_hf`` runs them and builds the model.

    spec = ttml.models.check_hf(path, max_sequence_length=1024, lora=ttml.models.HfLora(("q_proj", "v_proj")))
    built = ttml.models.from_hf(path, max_sequence_length=1024, lora=...)   # after opening the device
    trainer = SFTTrainer(built.model, ...)
    ttml.formats.peft.export_peft(built.model, built.hf_spec, out_dir, base_model_name_or_path=...)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence

from ttml.formats import hf as hf_format
from ttml.formats.hf import HfCheckpoint, HfSpec

_DEEPSEEK = ("deepseek_v3", "deepseek_v2", "deepseek")


@dataclass(frozen=True)
class HfArchitecture:
    """How ttml builds the models of one HF ``model_type``; ``register_hf_model`` makes ``check_hf`` and ``from_hf``
    use it.

    Attributes:
        config: ``config(hf_config, max_sequence_length, **overrides)``: the ttml config of the model ``config.json``
            (a dict) describes, for sequences up to *max_sequence_length*, with *overrides* (fields of that config)
            applied. Raises ``ValueError`` for a model ttml can't build. Needs no device.
        model: ``model(config)``: the model class/factory, built on the open device.
        spec: ``spec(config, parameter_names=None) -> HfSpec``: the model's declarative HuggingFace spec. Defaults to
            ``model.hf_spec`` when omitted; raises ``TypeError`` if neither is provided. Needs no device.
        load: ``load(model, hf_dir, config)``: load the checkpoint into *model*, returning its ``LoadResult``. None
            loads with ``ttml.formats.hf.load`` over ``spec``.
        check_tensor_parallel: ``check_tensor_parallel(config, tp_size)``: raise ``ValueError`` unless *tp_size*
            devices can split the model. None for a model with no tensor parallel, which ``check_hf`` then refuses.
            With it, ``from_hf`` sets the config's ``tp_strategy`` (a dataclass field) before building.
    """

    config: Callable[..., Any]
    model: Callable[[Any], Any]
    spec: Optional[Callable[..., HfSpec]] = None
    load: Optional[Callable[[Any, str, Any], Any]] = None
    check_tensor_parallel: Optional[Callable[[Any, int], None]] = None

    def __post_init__(self) -> None:
        if self.spec is None:
            model_spec = getattr(self.model, "hf_spec", None)
            if not callable(model_spec):
                raise TypeError(
                    f"HfArchitecture requires spec=... or a model defining hf_spec(config, parameter_names); "
                    f"{self.model!r} defines neither"
                )
            object.__setattr__(self, "spec", model_spec)


_ARCHITECTURES: dict[str, HfArchitecture] = {}


def register_hf_model(model_type: str, architecture: HfArchitecture) -> None:
    """Make ``check_hf`` and ``from_hf`` build the HF checkpoints whose ``config.json`` names *model_type* with
    *architecture*. A type is registered once: registering it again raises ``ValueError``."""
    if not isinstance(architecture, HfArchitecture):
        raise TypeError(f"register_hf_model takes an HfArchitecture, not {type(architecture).__name__}")
    if not model_type or model_type in _ARCHITECTURES:
        raise ValueError(f"model_type {model_type!r} is already registered" if model_type else "model_type is empty")
    _ARCHITECTURES[model_type] = architecture


def hf_model_types() -> list[str]:
    """The ``model_type``s ``from_hf`` builds."""
    return sorted(_ARCHITECTURES)


def hf_architecture(model_type: str) -> HfArchitecture:
    """The architecture registered for *model_type*: its pieces build a model type like it."""
    try:
        return _ARCHITECTURES[model_type]
    except KeyError:
        raise ValueError(f"no model_type {model_type!r} is registered; there are {hf_model_types()}") from None


@dataclass(frozen=True)
class HfLora:
    """LoRA adapters on the HF projections named in *targets* (``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``,
    ``gate_proj``, ``up_proj``, ``down_proj``)."""

    targets: tuple[str, ...]
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    use_rslora: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "targets", tuple(self.targets))
        if not self.targets:
            raise ValueError("HfLora needs at least one target projection")
        if self.rank < 1:
            raise ValueError(f"LoRA rank must be positive, got {self.rank}")
        if not self.alpha > 0:
            raise ValueError(f"LoRA alpha must be positive, got {self.alpha}")
        if not 0 <= self.dropout < 1:
            raise ValueError(f"LoRA dropout must be in [0, 1), got {self.dropout}")


@dataclass(frozen=True)
class HfModelSpec:
    """What ``check_hf`` found: the model type, the ttml config, the HF spec, and the LoRA config to apply."""

    model_type: str
    config: Any  # LlamaConfig or Qwen3Config
    hf_spec: HfSpec
    lora_config: Any = None  # ttml.modules.LoraConfig, or None for full fine-tuning
    lora: HfLora | None = None
    tp_strategy: Any = None


@dataclass
class HfModel:
    """A model ``from_hf`` built: ``model`` is what trains (a ``LoraModel`` with LoRA), ``base`` the model under it,
    ``hf_spec`` the base model's declarative HF spec (for ``ttml.formats.hf.export`` and ``ttml.formats.peft``)."""

    model: Any
    base: Any
    spec: HfModelSpec
    loaded: Any  # the loader's report

    @property
    def hf_spec(self) -> HfSpec:
        return self.spec.hf_spec


def read_hf_config(hf_dir: str | os.PathLike) -> dict:
    """The ``config.json`` of the HF checkpoint at *hf_dir*."""
    path = Path(hf_dir) / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"{Path(hf_dir)} has no config.json; is it a HuggingFace model directory?")
    return json.loads(path.read_text())


def _qwen3_config(hf_config: Mapping[str, Any], max_sequence_length: int):
    from .qwen3 import create_qwen3_config_from_hf

    fields = dict(hf_config)
    fields.setdefault("attention_bias", False)
    return create_qwen3_config_from_hf(SimpleNamespace(**fields), max_sequence_length)


def check_hf(
    hf_dir: str | os.PathLike,
    *,
    max_sequence_length: int,
    tp_strategy: Any = None,
    tp_size: int | None = None,
    lora: HfLora | None = None,
    model_type: str | None = None,
    **overrides: Any,
) -> HfModelSpec:
    """Check, with no device, that the HF checkpoint at *hf_dir* builds a ttml model and loads into it."""
    from ttml.formats.peft import lora_targets

    hf_config = read_hf_config(hf_dir)
    model_type = model_type or hf_config.get("model_type")
    architecture = _ARCHITECTURES.get(model_type)
    if architecture is None and model_type in _DEEPSEEK:
        raise NotImplementedError(
            "DeepSeek has no HuggingFace loader in tt-train yet; train it from a ttml.distributed_checkpointing "
            "checkpoint instead"
        )
    if architecture is None:
        raise ValueError(
            f"model_type {model_type!r} is not supported; from_hf builds {hf_model_types()} "
            "(ttml.models.register_hf_model adds one)"
        )
    tensor_parallel = bool(tp_strategy is not None and tp_strategy.tensor_parallel)
    config = architecture.config(hf_config, max_sequence_length, **overrides)
    if tensor_parallel:
        if architecture.check_tensor_parallel is None:
            raise ValueError(
                f"the {model_type} model runs on one device per data-parallel replica; it has no tensor parallel"
            )
        if tp_size is not None:
            architecture.check_tensor_parallel(config, tp_size)
    assert architecture.spec is not None
    hf_spec = architecture.spec(config)

    with HfCheckpoint(hf_dir, canonical_name=hf_spec.canonical_name) as checkpoint:
        missing, mismatched = [], []
        for rule in hf_spec.rules:
            for ref in rule.target.tensors:
                if ref.name not in checkpoint.names:
                    missing.append(ref.name)
                elif (shape := checkpoint.shape(ref.name)) != ref.shape:
                    mismatched.append(f"{ref.name}: {list(shape)}, the config implies {list(ref.shape)}")
    if missing or mismatched:
        detail = "".join(f"\n  missing {name}" for name in missing[:8]) + "".join(f"\n  {m}" for m in mismatched[:8])
        raise RuntimeError(f"{Path(hf_dir)} does not hold the model its config.json describes:{detail}")

    lora_config = None
    if lora is not None:
        from ttml.modules import LoraConfig

        targets, blocks = lora_targets(hf_spec, lora.targets)
        lora_config = LoraConfig(
            rank=lora.rank,
            alpha=lora.alpha,
            target_modules=targets,
            target_blocks=blocks,
            use_rslora=lora.use_rslora,
            lora_dropout=lora.dropout,
        )
    return HfModelSpec(model_type, config, hf_spec, lora_config, lora, tp_strategy)


def from_hf(
    hf_dir: str | os.PathLike,
    *,
    max_sequence_length: int,
    tp_strategy: Any = None,
    lora: HfLora | None = None,
    model_type: str | None = None,
    fsdp: Sequence[str] | None = None,
    **overrides: Any,
) -> HfModel:
    """Build the ttml model the HF checkpoint at *hf_dir* describes, load its weights, and wrap it with LoRA
    adapters on *lora*'s targets (all base weights frozen). Runs ``check_hf`` first; needs an open device.

    *fsdp*, the patterns of parameters to keep replicated (``fully_shard``'s ``replicate``), shards the model over the
    open mesh's ``"fsdp"`` axis: built lazily, each block and then the model ``fully_shard``ed, parameters allocated
    already sharded, and weights streamed directly into their shards via ``ttml.formats.hf.load``. LoRA and tensor
    parallel aren't supported with it yet."""
    from ttml.modules import LoraModel

    if fsdp is not None and lora is not None:
        raise ValueError("LoRA under FSDP isn't supported yet: shard a full fine-tune, or train LoRA without fsdp")
    if fsdp is not None and tp_strategy is not None:
        raise ValueError(
            "FSDP with tensor parallel isn't supported yet: shard over the fsdp axis alone, or use tp_strategy"
        )
    spec = check_hf(
        hf_dir,
        max_sequence_length=max_sequence_length,
        tp_strategy=tp_strategy,
        lora=lora,
        model_type=model_type,
        **overrides,
    )
    architecture = _ARCHITECTURES[spec.model_type]
    assert architecture.spec is not None
    if tp_strategy is not None and architecture.check_tensor_parallel is not None:
        spec = replace(spec, config=replace(spec.config, tp_strategy=tp_strategy))
    if fsdp is not None:
        base = _sharded(architecture, spec.config, fsdp)
        live_hf_spec = architecture.spec(spec.config, base.parameters())
        loaded = hf_format.load(base, hf_dir, spec=live_hf_spec)
    else:
        base = architecture.model(spec.config)
        live_hf_spec = architecture.spec(spec.config, base.parameters())
        if architecture.load is not None:
            loaded = architecture.load(base, hf_dir, spec.config)
        else:
            loaded = hf_format.load(base, hf_dir, spec=live_hf_spec)
    if loaded.left_at_init:
        names = "".join(f"\n  {name}" for name in loaded.left_at_init[:8])
        raise RuntimeError(
            f"{Path(hf_dir)} has no tensor for {len(loaded.left_at_init)} parameters of the model, which would "
            f"train from their initial values:{names}"
        )
    spec = replace(spec, hf_spec=live_hf_spec)
    model = LoraModel(base, spec.lora_config) if spec.lora_config is not None else base
    return HfModel(model, base, spec, loaded)


def _sharded(architecture: HfArchitecture, config: Any, replicate: Sequence[str]) -> Any:
    """The model, its parameters allocated already sharded over the ``"fsdp"`` axis: built as metadata, each block
    (``model.blocks``, when it has them) and then the model ``fully_shard``ed, then materialized."""
    import ttml

    with ttml.lazy_init():
        model = architecture.model(config)
    for block in getattr(model, "blocks", ()):
        ttml.fsdp.fully_shard(block, replicate=list(replicate))
    ttml.fsdp.fully_shard(model, replicate=list(replicate))
    ttml.materialize_module(model)
    return model


# ── The built-in architectures ──


def _llama() -> HfArchitecture:
    from .llama import Llama, LlamaConfig, load_from_safetensors

    return HfArchitecture(
        config=lambda hf_config, max_sequence_length, **overrides: LlamaConfig.from_hf(
            hf_config, max_position_embeddings=max_sequence_length, **overrides
        ),
        model=Llama,
        load=lambda model, hf_dir, config: load_from_safetensors(model, hf_dir),
        check_tensor_parallel=LlamaConfig.check_tensor_parallel,
    )


def _qwen3() -> HfArchitecture:
    from .qwen3 import Qwen3, load_from_safetensors

    return HfArchitecture(
        config=lambda hf_config, max_sequence_length, **overrides: replace(
            _qwen3_config(hf_config, max_sequence_length), **overrides
        ),
        model=Qwen3,
        load=load_from_safetensors,
    )


register_hf_model("llama", _llama())
register_hf_model("qwen3", _qwen3())
