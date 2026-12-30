# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""LoRA target resolution and HuggingFace PEFT adapter export for GRPO.

Delegates directly to :mod:`ttml.formats.peft` (``lora_targets`` and
``export_peft``) and each model's ``hf_spec``, so fused projections
(``kv_proj``, ``qkv_linear``, ``w_gate_up``), subset ``target_modules`` via
:class:`~ttml.modules.LoraBlocks`, TP/FSDP canonical gathers, RoPE row
unpermutation, finiteness checks, and atomic staging all follow the canonical
``ttml`` PEFT implementation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ttml.formats import peft as ttml_peft
from ttml.formats.peft import ADAPTER_CONFIG_NAME, ADAPTER_WEIGHTS_NAME, PEFT_PREFIX
from ttml.modules.lora import LoraBlocks, LoraConfig, LoraModel

ALL_LINEAR_PROJECTIONS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

_REGEX_META_CHARS = frozenset(r"\^$*+?[]()|{}")


def _looks_like_regex(pattern: str) -> bool:
    return any(ch in _REGEX_META_CHARS for ch in pattern)


def _model_hf_spec(model: Any) -> Any:
    """Resolve the :class:`~ttml.formats.FormatSpec` for a base or ``LoraModel``-wrapped model."""
    base = model.model if isinstance(model, LoraModel) else model
    hf_spec = getattr(type(base), "hf_spec", None)
    if not callable(hf_spec):
        raise TypeError(
            f"Model {type(base).__name__} does not define a callable hf_spec classmethod for PEFT target resolution / export"
        )
    return hf_spec(base.config, base.parameters().keys())


def resolve_lora_targets(
    model_or_spec: Any,
    target_modules: Sequence[str] | str,
    *,
    existing_blocks: Optional[Dict[str, LoraBlocks]] = None,
    per_projection: bool = True,
) -> Tuple[List[str], Dict[str, LoraBlocks]]:
    """Resolve HF projection names (or ``"all-linear"``) into ``(target_modules, target_blocks)``.

    Uses :func:`ttml.formats.peft.lora_targets` against the model's ``hf_spec``
    so fused layers (e.g. ``kv_proj``, ``qkv_linear``, ``w_gate_up``) get
    per-projection :class:`~ttml.modules.LoraBlocks` and subset requests like
    ``["q_proj", "v_proj"]`` never silently adapt unrequested projections.

    Raw ``ttml`` regex patterns (containing regex metacharacters) pass through
    unchanged alongside ``existing_blocks``.
    """
    if isinstance(target_modules, str):
        requested: List[str] = list(ALL_LINEAR_PROJECTIONS) if target_modules == "all-linear" else [target_modules]
    else:
        requested = list(target_modules)
        if not requested:
            requested = list(ALL_LINEAR_PROJECTIONS)

    expanded: List[str] = []
    for item in requested:
        if item == "all-linear":
            expanded.extend(ALL_LINEAR_PROJECTIONS)
        else:
            expanded.append(item)

    if any(_looks_like_regex(item) for item in expanded):
        return list(dict.fromkeys(expanded)), dict(existing_blocks or {})

    spec = model_or_spec if hasattr(model_or_spec, "rules") else _model_hf_spec(model_or_spec)
    targets, blocks = ttml_peft.lora_targets(spec, expanded, per_projection=per_projection)
    if existing_blocks:
        merged_blocks = dict(blocks)
        merged_blocks.update(existing_blocks)
        blocks = merged_blocks
    return targets, blocks


def _to_export_numpy_dtype(dtype: Any) -> Any:
    if dtype in (np.float32, torch.float32, "float32", "fp32"):
        return np.float32
    if dtype in (np.float16, torch.float16, "float16", "fp16"):
        return np.float16
    if dtype in (torch.bfloat16, "bfloat16", "bf16") or getattr(dtype, "__name__", "") == "bfloat16":
        import ml_dtypes

        return ml_dtypes.bfloat16
    raise ValueError(f"export_peft_adapter: unsupported export dtype {dtype!r}; expected float32, float16, or bfloat16")


def export_peft_adapter(
    model: LoraModel,
    out_dir: str | os.PathLike,
    base_model_name_or_path: str,
    *,
    lora_config: Optional[LoraConfig] = None,
    dtype: Any = np.float32,
    revision: Optional[str] = None,
) -> Path:
    """Export a ``LoraModel``'s adapters as a HuggingFace PEFT directory via :func:`ttml.formats.peft.export_peft`.

    Writes ``adapter_config.json`` and ``adapter_model.safetensors`` atomically
    into ``out_dir`` and returns ``Path(out_dir)``.
    """
    if not isinstance(model, LoraModel):
        raise TypeError(f"export_peft_adapter expects a LoraModel, got {type(model).__name__}")
    if not isinstance(base_model_name_or_path, str) or not base_model_name_or_path.strip():
        raise ValueError("export_peft_adapter: base_model_name_or_path must be a non-empty string")

    cfg = lora_config or getattr(model, "lora_config", None)
    if cfg is None:
        raise ValueError("export_peft_adapter: lora_config could not be inferred from model; pass lora_config=")

    spec = _model_hf_spec(model)
    np_dtype = _to_export_numpy_dtype(dtype)
    return ttml_peft.export_peft(
        model,
        spec,
        out_dir,
        base_model_name_or_path=base_model_name_or_path,
        use_rslora=bool(cfg.use_rslora),
        lora_dropout=float(cfg.lora_dropout),
        revision=revision,
        dtype=np_dtype,
    )


__all__ = [
    "ADAPTER_CONFIG_NAME",
    "ADAPTER_WEIGHTS_NAME",
    "ALL_LINEAR_PROJECTIONS",
    "PEFT_PREFIX",
    "export_peft_adapter",
    "resolve_lora_targets",
]
