# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Build a built-in ttml model from a HuggingFace checkpoint directory on top of ``ttml.formats.{hf,peft}``.

Reads ``config.json`` to pick the built-in model class (``llama`` or ``qwen3``), validates the checkpoint through
:func:`ttml.formats.hf.check` against ``Model.hf_spec(...)``, loads weights with :func:`ttml.formats.hf.load`, and
optionally wraps the model with LoRA adapters using :func:`ttml.formats.peft.lora_targets` (one adapter per
projection on fused layers, as PEFT expects).

``check_hf`` runs every check that needs no device so a run fails fast on a bad request before opening hardware.
``from_hf`` validates arguments, ``config.json``, tensor-parallel constraints, and LoRA targets, builds the model,
delegates safetensors validation and streaming weight placement to :func:`ttml.formats.hf.load`, and applies LoRA
when requested.

    spec = ttml.models.check_hf(path, max_sequence_length=1024, lora=ttml.models.HfLora(("q_proj", "v_proj")))
    built = ttml.models.from_hf(path, max_sequence_length=1024, lora=...)   # after opening the device
    trainer = SFTTrainer(built.model, ...)
    ttml.formats.peft.export_peft(built.model, built.hf_spec, out_dir, base_model_name_or_path=...)
"""

from __future__ import annotations

import functools
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ttml.formats.hf import HfSpec


@dataclass(frozen=True)
class _BuiltinHfModel:
    config: Callable[..., Any]
    model: type
    check_tensor_parallel: Callable[[Any, int], None] | None = None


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
        if isinstance(self.targets, (str, bytes, bytearray, memoryview, Mapping)):
            raise TypeError(f"HfLora.targets must be a sequence of projection names, not {type(self.targets).__name__}")
        targets = tuple(self.targets)
        if not targets:
            raise ValueError("HfLora needs at least one target projection")
        for target in targets:
            if not isinstance(target, str) or not target:
                raise ValueError(f"HfLora target names must be non-empty strings, got {target!r}")
        object.__setattr__(self, "targets", targets)
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError(f"LoRA rank must be a positive int, got {self.rank!r}")
        if (
            isinstance(self.alpha, bool)
            or not isinstance(self.alpha, (int, float))
            or not math.isfinite(self.alpha)
            or self.alpha <= 0
        ):
            raise ValueError(f"LoRA alpha must be a finite positive number, got {self.alpha!r}")
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not math.isfinite(self.dropout)
            or not 0 <= self.dropout < 1
        ):
            raise ValueError(f"LoRA dropout must be in [0, 1), got {self.dropout!r}")
        if not isinstance(self.use_rslora, bool):
            raise TypeError(f"LoRA use_rslora must be bool, got {type(self.use_rslora).__name__}")


@dataclass(frozen=True)
class HfModelSpec:
    """What ``check_hf`` found: the model type, model class, ttml config, HF spec, and LoRA config to apply."""

    model_type: str
    model_cls: type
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
    loaded: Any  # ttml.formats.hf.LoadResult

    @property
    def hf_spec(self) -> HfSpec:
        return self.spec.hf_spec


def read_hf_config(hf_dir: str | os.PathLike) -> dict[str, Any]:
    """Read and validate ``config.json`` of the HF checkpoint at *hf_dir*."""
    from ttml.formats import reject_json_constant

    path = Path(hf_dir) / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"{Path(hf_dir)} has no config.json; is it a HuggingFace model directory?")
    data = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=functools.partial(reject_json_constant, filename="config.json"),
    )
    if not isinstance(data, Mapping):
        raise ValueError(f"{path} must contain a JSON object, got {type(data).__name__}")
    return dict(data)


def _llama_config(
    hf_config: Mapping[str, Any],
    max_sequence_length: int,
    overrides: Mapping[str, Any] | None = None,
    *,
    override_model_type: bool = False,
):
    from .llama import LlamaConfig

    if override_model_type:
        hf_config = {**hf_config, "model_type": "llama"}
    return LlamaConfig.from_hf(hf_config, max_position_embeddings=max_sequence_length, **(overrides or {}))


def _qwen3_config(
    hf_config: Mapping[str, Any],
    max_sequence_length: int,
    overrides: Mapping[str, Any] | None = None,
    *,
    override_model_type: bool = False,
):
    from .qwen3 import create_qwen3_config_from_hf

    del override_model_type
    fields = dict(hf_config)
    if fields.get("attention_bias") is None:
        fields["attention_bias"] = False
    if "num_attention_heads" in fields and fields.get("num_key_value_heads") is None:
        fields["num_key_value_heads"] = fields["num_attention_heads"]
    if fields.get("rms_norm_eps") is None:
        fields["rms_norm_eps"] = 1e-6
    return replace(create_qwen3_config_from_hf(SimpleNamespace(**fields), max_sequence_length), **(overrides or {}))


def _builtins() -> dict[str, _BuiltinHfModel]:
    from .llama import Llama, LlamaConfig
    from .qwen3 import Qwen3

    return {
        "llama": _BuiltinHfModel(
            config=_llama_config,
            model=Llama,
            check_tensor_parallel=LlamaConfig.check_tensor_parallel,
        ),
        "qwen3": _BuiltinHfModel(
            config=_qwen3_config,
            model=Qwen3,
        ),
    }


def _build_lora_config(hf_spec: HfSpec, lora: HfLora):
    from ttml.formats.peft import lora_targets
    from ttml.modules import LoraConfig

    targets, blocks = lora_targets(hf_spec, lora.targets)
    return LoraConfig(
        rank=lora.rank,
        alpha=lora.alpha,
        target_modules=targets,
        target_blocks=blocks,
        use_rslora=lora.use_rslora,
        lora_dropout=lora.dropout,
    )


def _resolve_spec(
    hf_dir: str | os.PathLike,
    *,
    max_sequence_length: int,
    tp_strategy: Any = None,
    tp_size: int | None = None,
    lora: HfLora | None = None,
    model_type: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    resolve_live_tp: bool = False,
    check_checkpoint: bool = True,
) -> HfModelSpec:
    from ttml.formats import hf as hf_format, validate_positive_int
    from ttml.parallel import TPStrategy

    overrides = overrides or {}
    validate_positive_int(max_sequence_length, what="max_sequence_length")
    if "max_position_embeddings" in overrides:
        raise ValueError("pass max_sequence_length instead of max_position_embeddings")
    if tp_strategy is not None and not isinstance(tp_strategy, TPStrategy):
        raise TypeError(f"tp_strategy must be a TPStrategy or None, got {type(tp_strategy).__name__}")
    if lora is not None and not isinstance(lora, HfLora):
        raise TypeError(f"lora must be an HfLora or None, got {type(lora).__name__}")

    tensor_parallel = bool(tp_strategy is not None and tp_strategy.tensor_parallel)
    if not tensor_parallel and tp_size is not None:
        raise ValueError("tp_size requires a tensor-parallel tp_strategy")

    hf_config = read_hf_config(hf_dir)
    if (quantization := hf_config.get("quantization_config")) is not None:
        method = quantization.get("quant_method", "unknown") if isinstance(quantization, Mapping) else "unknown"
        raise ValueError(f"quantized checkpoints ({method}) are not supported")

    resolved_type = hf_config.get("model_type") if model_type is None else model_type
    builtins = _builtins()
    entry = builtins.get(resolved_type) if isinstance(resolved_type, str) else None
    if entry is None:
        raise ValueError(f"model_type {resolved_type!r} is not supported; from_hf builds {sorted(builtins)}")

    if tensor_parallel and entry.check_tensor_parallel is None:
        raise ValueError(
            f"the {resolved_type} model runs on one device per data-parallel replica; it has no tensor parallel"
        )

    config_overrides = dict(overrides)
    if tp_strategy is not None and entry.check_tensor_parallel is not None:
        config_overrides["tp_strategy"] = tp_strategy
    config = entry.config(
        hf_config,
        max_sequence_length,
        config_overrides,
        override_model_type=model_type is not None,
    )
    if tensor_parallel:
        if resolve_live_tp:
            import ttml

            effective_tp_size = ttml.mesh().axis_size("tp")
        else:
            effective_tp_size = 1 if tp_size is None else tp_size
        entry.check_tensor_parallel(config, effective_tp_size)

    hf_spec = entry.model.hf_spec(config)
    if check_checkpoint:
        hf_format.check(hf_dir, hf_spec)

    lora_config = _build_lora_config(hf_spec, lora) if lora is not None else None
    return HfModelSpec(resolved_type, entry.model, config, hf_spec, lora_config, lora, tp_strategy)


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
    """Check, with no device, that the HF checkpoint at *hf_dir* builds a supported ttml model and loads into it."""
    return _resolve_spec(
        hf_dir,
        max_sequence_length=max_sequence_length,
        tp_strategy=tp_strategy,
        tp_size=tp_size,
        lora=lora,
        model_type=model_type,
        overrides=overrides,
        resolve_live_tp=False,
        check_checkpoint=True,
    )


def from_hf(
    hf_dir: str | os.PathLike,
    *,
    max_sequence_length: int,
    tp_strategy: Any = None,
    lora: HfLora | None = None,
    model_type: str | None = None,
    ranks: Sequence[int] | None = None,
    **overrides: Any,
) -> HfModel:
    """Build the ttml model the HF checkpoint at *hf_dir* describes, load its weights through
    :func:`ttml.formats.hf.load`, and wrap it with LoRA adapters on *lora*'s targets (all base weights frozen).

    Validates arguments, ``config.json``, tensor-parallel constraints, and LoRA targets before allocating device
    tensors, then lets :func:`ttml.formats.hf.load` perform safetensors validation and streaming weight placement
    collectively. In multi-rank ``tt-run`` jobs, *hf_dir* must be identically readable on every participating rank
    (pass *ranks* when only a subset of ranks owns the model)."""
    from ttml.formats import hf as hf_format
    from ttml.modules import LoraModel

    spec = _resolve_spec(
        hf_dir,
        max_sequence_length=max_sequence_length,
        tp_strategy=tp_strategy,
        lora=lora,
        model_type=model_type,
        overrides=overrides,
        resolve_live_tp=True,
        check_checkpoint=False,
    )
    entry = _builtins()[spec.model_type]
    base = entry.model(spec.config)
    live_hf_spec = entry.model.hf_spec(spec.config, base.parameters())
    loaded = hf_format.load(base, hf_dir, spec=live_hf_spec, ranks=ranks)
    if loaded.left_at_init:
        names = "".join(f"\n  {name}" for name in loaded.left_at_init[:8])
        raise RuntimeError(
            f"{Path(hf_dir)} has no tensor for {len(loaded.left_at_init)} parameters of the model, which would "
            f"train from their initial values:{names}"
        )
    lora_config = _build_lora_config(live_hf_spec, spec.lora) if spec.lora is not None else None
    spec = replace(spec, hf_spec=live_hf_spec, lora_config=lora_config)
    model = LoraModel(base, spec.lora_config) if spec.lora_config is not None else base
    return HfModel(model, base, spec, loaded)


__all__ = [
    "HfLora",
    "HfModel",
    "HfModelSpec",
    "check_hf",
    "from_hf",
    "read_hf_config",
]
