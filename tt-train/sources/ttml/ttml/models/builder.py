# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Build a built-in ttml model from a HuggingFace checkpoint directory on top of ``ttml.formats.{hf,peft}``.

Reads ``config.json`` to pick the built-in model class (``llama`` or ``qwen3``), validates the checkpoint through
:func:`ttml.formats.hf.check` against ``Model.hf_spec(...)``, loads weights with :func:`ttml.formats.hf.load`, and
optionally wraps the model with LoRA adapters using :func:`ttml.formats.peft.lora_targets` (one adapter per
projection on fused layers, as PEFT expects).

``check_hf`` runs every check that needs no device so a run fails fast on a bad request before opening hardware.
``from_hf`` accepts either the :class:`HfModelSpec` returned by ``check_hf`` or a checkpoint directory with options,
builds the model, delegates safetensors validation and streaming weight placement to :func:`ttml.formats.hf.load`,
and applies LoRA when requested.

    spec = ttml.models.check_hf(
        path, max_sequence_length=1024, lora=LoraConfig(target_modules=["q_proj", "v_proj"])
    )
    built = ttml.models.from_hf(spec)  # after opening the device
    trainer = SFTTrainer(built.model, ...)
    ttml.formats.peft.export_peft(built.model, built.hf_spec, out_dir, base_model_name_or_path=...)
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .llama import Llama, LlamaConfig
from .qwen3 import Qwen3, Qwen3Config

if TYPE_CHECKING:
    from ttml.formats.hf import HfSpec
    from ttml.modules import LoraConfig

logger = logging.getLogger(__name__)

_BUILTINS: Mapping[str, tuple[type, type]] = {
    "llama": (LlamaConfig, Llama),
    "qwen3": (Qwen3Config, Qwen3),
}


@dataclass(frozen=True)
class HfModelSpec:
    """What ``check_hf`` found: the directory, model type, model class, ttml config, HF spec, and LoRA config."""

    hf_dir: Path
    model_type: str
    model_cls: type
    config: Any  # LlamaConfig or Qwen3Config
    hf_spec: HfSpec
    lora_config: LoraConfig | None = None  # resolved ttml.modules.LoraConfig, or None for full fine-tuning


@dataclass
class HfModel:
    """A model ``from_hf`` built: ``model`` is what trains (a ``LoraModel`` with LoRA), ``base`` the model under it,
    ``hf_spec`` the base model's declarative HF spec (for ``ttml.formats.hf.export`` and ``ttml.formats.peft``)."""

    model: Any
    base: Any
    spec: HfModelSpec
    loaded: Any  # ttml.formats.hf.LoadResult

    @property
    def hf_spec(self) -> HfSpec:
        return self.spec.hf_spec


def _build_lora_config(hf_spec: HfSpec, lora: LoraConfig) -> LoraConfig:
    from ttml.formats.peft import lora_targets

    if lora.target_blocks:
        raise ValueError("pass HF projection names in lora.target_modules, not lora.target_blocks")
    if lora.trainable_modules:
        raise ValueError(
            "from_hf / check_hf do not support lora.trainable_modules (PEFT adapters cover LoRA projections only)"
        )
    if lora.is_bias_trainable:
        raise ValueError(
            "from_hf / check_hf do not support lora.is_bias_trainable=True (PEFT adapters write bias='none')"
        )
    targets, blocks = lora_targets(hf_spec, lora.target_modules)
    return replace(lora, target_modules=targets, target_blocks=blocks)


def _resolve_spec(
    hf_dir: str | os.PathLike[str],
    *,
    max_sequence_length: int,
    tp_strategy: Any = None,
    tp_size: int | None = None,
    lora: LoraConfig | None = None,
    model_type: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    require_tp_size: bool = False,
    check_checkpoint: bool = True,
) -> HfModelSpec:
    from ttml.common.utils import validate_positive_int
    from ttml.formats import hf as hf_format
    from ttml.modules import LoraConfig
    from ttml.parallel import TPStrategy

    overrides = overrides or {}
    max_sequence_length = validate_positive_int(max_sequence_length, what="max_sequence_length")
    if "max_position_embeddings" in overrides:
        raise ValueError("pass max_sequence_length instead of max_position_embeddings")
    if tp_strategy is not None and not isinstance(tp_strategy, TPStrategy):
        raise TypeError(f"tp_strategy must be a TPStrategy or None, got {type(tp_strategy).__name__}")
    if lora is not None and not isinstance(lora, LoraConfig):
        raise TypeError(f"lora must be a LoraConfig or None, got {type(lora).__name__}")

    tensor_parallel = bool(tp_strategy is not None and tp_strategy.tensor_parallel)
    if not tensor_parallel and tp_size is not None:
        raise ValueError("tp_size requires a tensor-parallel tp_strategy")

    hf_path = Path(hf_dir)
    config_path = hf_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"{hf_path} has no config.json; is it a HuggingFace model directory?")
    hf_config = hf_format.read_hf_config(config_path)

    resolved_type = hf_config.get("model_type") if model_type is None else model_type
    entry = _BUILTINS.get(resolved_type) if isinstance(resolved_type, str) else None
    if entry is None:
        raise ValueError(f"model_type {resolved_type!r} is not supported; from_hf builds {sorted(_BUILTINS)}")
    config_cls, model_cls = entry
    check_tp = getattr(config_cls, "check_tensor_parallel", None)

    if tensor_parallel and check_tp is None:
        raise ValueError(
            f"the {resolved_type} model runs on one device per data-parallel replica; it has no tensor parallel"
        )
    if require_tp_size and tensor_parallel and tp_size is None:
        raise ValueError("check_hf requires tp_size when tp_strategy is tensor-parallel")

    config_overrides = dict(overrides)
    if tp_strategy is not None and check_tp is not None:
        config_overrides["tp_strategy"] = tp_strategy
    effective_hf_config = {**hf_config, "model_type": resolved_type} if model_type is not None else hf_config
    config = config_cls.from_hf(effective_hf_config, max_sequence_length, **config_overrides)
    if tensor_parallel and tp_size is not None:
        check_tp(config, tp_size)

    hf_spec = model_cls.hf_spec(config)
    lora_config = _build_lora_config(hf_spec, lora) if lora is not None else None
    if check_checkpoint:
        hf_format.check(hf_path, hf_spec)

    return HfModelSpec(hf_path, resolved_type, model_cls, config, hf_spec, lora_config)


def check_hf(
    hf_dir: str | os.PathLike[str],
    *,
    max_sequence_length: int,
    tp_strategy: Any = None,
    tp_size: int | None = None,
    lora: LoraConfig | None = None,
    model_type: str | None = None,
    check_checkpoint: bool = True,
    **overrides: Any,
) -> HfModelSpec:
    """Check, with no device, that the HF checkpoint at *hf_dir* builds a supported ttml model and loads into it.
    Pass ``check_checkpoint=False`` to validate ``config.json`` and build ``hf_spec`` without reading base weights."""
    return _resolve_spec(
        hf_dir,
        max_sequence_length=max_sequence_length,
        tp_strategy=tp_strategy,
        tp_size=tp_size,
        lora=lora,
        model_type=model_type,
        overrides=overrides,
        require_tp_size=check_checkpoint,
        check_checkpoint=check_checkpoint,
    )


def from_hf(
    hf_dir_or_spec: str | os.PathLike[str] | HfModelSpec,
    *,
    max_sequence_length: int | None = None,
    tp_strategy: Any = None,
    lora: LoraConfig | None = None,
    model_type: str | None = None,
    fsdp: Sequence[str] | None = None,
    fsdp_lazy_init: bool = True,
    **overrides: Any,
) -> HfModel:
    """Build the ttml model described by *hf_dir_or_spec*, load its weights through :func:`ttml.formats.hf.load`, and
    wrap it with LoRA adapters when *lora* is given (with HF projection names in ``lora.target_modules``; all base
    weights frozen).

    *fsdp*, the patterns of parameters to keep replicated (``fully_shard``'s ``replicate``), shards the model over the
    open mesh's ``"fsdp"`` axis: built lazily when *fsdp_lazy_init* is ``True`` (the default) or eagerly when ``False``,
    each block and then the model ``fully_shard``ed, parameters allocated already sharded, and weights streamed directly
    into their shards via ``ttml.formats.hf.load``. LoRA and tensor parallel aren't supported with it yet.

    Pass either an :class:`HfModelSpec` returned by :func:`check_hf` (reusing its parsed config and LoRA setup with no
    extra option kwargs other than *fsdp* and *fsdp_lazy_init*) or a checkpoint directory with *max_sequence_length* and
    optional settings. In multi-rank ``tt-run`` jobs, the checkpoint directory must be identically readable on every
    rank."""
    from ttml.formats import hf as hf_format
    from ttml.modules import LoraConfig, LoraModel
    from ttml.parallel import TPStrategy

    if not isinstance(fsdp_lazy_init, bool):
        raise TypeError(f"fsdp_lazy_init must be bool, got {type(fsdp_lazy_init).__name__}")

    replicate: list[str] | None = None
    if fsdp is not None:
        from ttml.fsdp import _compile_replicate_patterns

        _compile_replicate_patterns(fsdp, what="fsdp")
        replicate = list(fsdp)

    def _check_fsdp_compat(*, has_lora: bool, has_tp: bool) -> None:
        if replicate is None:
            return
        if has_lora:
            raise ValueError("LoRA under FSDP isn't supported yet: shard a full fine-tune, or train LoRA without fsdp")
        if has_tp:
            raise ValueError(
                "FSDP with tensor parallel isn't supported yet: shard over the fsdp axis alone, or use tp_strategy"
            )

    if isinstance(hf_dir_or_spec, HfModelSpec):
        if (
            max_sequence_length is not None
            or tp_strategy is not None
            or lora is not None
            or model_type is not None
            or overrides
        ):
            raise ValueError("pass either an HfModelSpec from check_hf or a directory with options, not both")
        spec = hf_dir_or_spec
        cfg_tp = getattr(spec.config, "tp_strategy", None)
        _check_fsdp_compat(
            has_lora=spec.lora_config is not None,
            has_tp=bool(isinstance(cfg_tp, TPStrategy) and cfg_tp.tensor_parallel),
        )
    else:
        if tp_strategy is not None and not isinstance(tp_strategy, TPStrategy):
            raise TypeError(f"tp_strategy must be a TPStrategy or None, got {type(tp_strategy).__name__}")
        if lora is not None and not isinstance(lora, LoraConfig):
            raise TypeError(f"lora must be a LoraConfig or None, got {type(lora).__name__}")
        _check_fsdp_compat(
            has_lora=lora is not None,
            has_tp=bool(tp_strategy is not None and tp_strategy.tensor_parallel),
        )
        if max_sequence_length is None:
            raise TypeError("from_hf requires max_sequence_length when passed a checkpoint directory")
        spec = _resolve_spec(
            hf_dir_or_spec,
            max_sequence_length=max_sequence_length,
            tp_strategy=tp_strategy,
            lora=lora,
            model_type=model_type,
            overrides=overrides,
            require_tp_size=False,
            check_checkpoint=False,
        )
    base = (
        _sharded(spec.model_cls, spec.config, replicate, lazy_init=fsdp_lazy_init)
        if replicate is not None
        else spec.model_cls(spec.config)
    )
    live_hf_spec = spec.model_cls.hf_spec(spec.config, base.parameters())
    loaded = hf_format.load(base, spec.hf_dir, spec=live_hf_spec)
    spec = replace(spec, hf_spec=live_hf_spec)
    model = LoraModel(base, spec.lora_config) if spec.lora_config is not None else base
    return HfModel(model, base, spec, loaded)


def _sharded(model_cls: type, config: Any, replicate: Sequence[str], *, lazy_init: bool = True) -> Any:
    """The model, its parameters sharded over the ``"fsdp"`` axis: built lazily (when *lazy_init*) or eagerly, each
    block (``model.blocks``, when it has them) and then the model ``fully_shard``ed, then materialized."""
    import ttml

    mesh = ttml.mesh()
    if not mesh.has_axis("fsdp"):
        raise ValueError("FSDP requires an open mesh with an 'fsdp' axis")

    if lazy_init:
        with ttml.lazy_init():
            model = model_cls(config)
    else:
        model = model_cls(config)
    patterns = list(replicate)
    for block in getattr(model, "blocks", ()):
        ttml.fsdp.fully_shard(block, replicate=patterns)
    ttml.fsdp.fully_shard(model, replicate=patterns)
    if patterns:
        unmatched = ttml.fsdp.unmatched_replicate_patterns(model, patterns)
        if unmatched:
            logger.warning("fsdp replicate patterns matched no parameters: %s", unmatched)
    if lazy_init:
        ttml.materialize_module(model)
    return model


__all__ = [
    "HfModel",
    "HfModelSpec",
    "check_hf",
    "from_hf",
]
