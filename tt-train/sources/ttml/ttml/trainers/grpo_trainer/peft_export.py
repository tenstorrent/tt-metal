# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""LoRA target resolution and HuggingFace PEFT adapter export for GRPO.

Produces standard PEFT adapter directories (``adapter_config.json`` +
``adapter_model.safetensors``) loadable via ``peft.PeftModel.from_pretrained``
onto the HuggingFace base model.

When ``ttml.formats.peft`` is present (stacked PR #68104) and the wrapped base
model exposes ``hf_spec``, :func:`export_peft_adapter` delegates directly to
``ttml.formats.peft.export_peft``. Otherwise it exports the identical PEFT
layout directly for ``Qwen3`` and ``Llama`` ``LoraModel`` instances, including
splitting fused projections (``kv_proj``, ``qkv_linear``, ``w_gate_up``) and
inverting the ttml RoPE row permutation on ``q_proj`` / ``k_proj`` ``lora_B``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import ttml
import ttnn
from safetensors.torch import save_file as save_safetensors_torch

from ttml.models.llama import Llama, compute_swiglu_intermediate_size
from ttml.models.qwen3 import Qwen3
from ttml.modules.lora import LoraConfig, LoraModel

PEFT_PREFIX = "base_model.model."
ADAPTER_CONFIG_NAME = "adapter_config.json"
ADAPTER_WEIGHTS_NAME = "adapter_model.safetensors"

ALL_LINEAR_PROJECTIONS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

QWEN38_ALL_LINEAR_PROJECTIONS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# Map HF projection leaf names to ttml module patterns per model architecture.
_HF_TO_TTML_TARGETS: Dict[str, Dict[str, str]] = {
    "qwen3": {
        "q_proj": r"\bq_proj$",
        "k_proj": r"\bkv_proj$",
        "v_proj": r"\bkv_proj$",
        "o_proj": r"\bo_proj$",
        "gate_proj": r"\bgate_proj$",
        "up_proj": r"\bup_proj$",
        "down_proj": r"\bdown_proj$",
    },
    "qwen38": {
        "q_proj": r"self_attn\.q_proj$",
        "k_proj": r"self_attn\.k_proj$",
        "v_proj": r"self_attn\.v_proj$",
        "o_proj": r"self_attn\.o_proj$",
        "in_proj_qkv": r"linear_attn\.in_proj_qkv$",
        "in_proj_z": r"linear_attn\.in_proj_z$",
        "out_proj": r"linear_attn\.out_proj$",
        "gate_proj": r"mlp\.gate_proj$",
        "up_proj": r"mlp\.up_proj$",
        "down_proj": r"mlp\.down_proj$",
    },
    "llama": {
        "q_proj": r"\bqkv_linear$",
        "k_proj": r"\bqkv_linear$",
        "v_proj": r"\bqkv_linear$",
        "o_proj": r"\bout_linear$",
        "gate_proj": r"\bw_gate_up$",
        "up_proj": r"\bw_gate_up$",
        "down_proj": r"\bw2$",
    },
}


def resolve_lora_target_modules(model_type: str, target_modules: Sequence[str] | str) -> List[str]:
    """Translate HF projection names (or ``"all-linear"``) into ttml ``LoraConfig.target_modules`` regexes.

    Raw ttml regexes (e.g. ``"kv_proj"``, ``"qkv_linear"``, ``"w_gate_up"``) pass
    through unchanged. Duplicate resolved patterns are deduplicated while
    preserving order.
    """
    all_leaves = QWEN38_ALL_LINEAR_PROJECTIONS if model_type == "qwen38" else ALL_LINEAR_PROJECTIONS
    if isinstance(target_modules, str):
        requested: Sequence[str] = all_leaves if target_modules == "all-linear" else [target_modules]
    else:
        requested = list(target_modules)
        if not requested:
            requested = all_leaves

    mapping = _HF_TO_TTML_TARGETS.get(model_type, {})
    resolved: List[str] = []
    seen = set()
    for target in requested:
        if target == "all-linear":
            for leaf in all_leaves:
                pat = mapping.get(leaf, leaf)
                if pat not in seen:
                    seen.add(pat)
                    resolved.append(pat)
            continue
        pat = mapping.get(target, target)
        if pat not in seen:
            seen.add(pat)
            resolved.append(pat)
    return resolved


def rope_ttml_to_hf_rows(weight: np.ndarray, num_heads: int) -> np.ndarray:
    """Inverse of ``unpermute_proj_rows``: ttml interleaved ``[r0,i0,r1,i1,...]`` -> HF ``[real_half, imag_half]``."""
    rows, cols = weight.shape
    head_dim = rows // num_heads
    half = head_dim // 2
    w = weight.reshape(num_heads, half, 2, cols)
    return np.concatenate([w[:, :, 0, :], w[:, :, 1, :]], axis=1).reshape(rows, cols)


def _tensor_to_2d_float32(tensor: Any) -> np.ndarray:
    """Gather a live ttml parameter tensor to host as a 2-D float32 numpy array."""
    if hasattr(ttml, "Sharding"):
        arr = ttml.Sharding.from_tensor(tensor).gather(tensor)
        arr = np.asarray(arr, dtype=np.float32)
    else:
        arr = np.asarray(tensor.to_numpy(ttnn.DataType.FLOAT32), dtype=np.float32)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D LoRA matrix after squeezing unit dims, got shape {arr.shape}")
    return arr


def _is_lora_layer(module: Any) -> bool:
    return hasattr(module, "lora_A") and hasattr(module, "lora_B") and hasattr(module, "scaling")


def _extract_qwen3_peft_tensors(base_model: Qwen3) -> Tuple[Dict[str, np.ndarray], List[str]]:
    cfg = base_model.config
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    kv_dim = n_kv * cfg.head_dim

    tensors: Dict[str, np.ndarray] = {}
    targets: List[str] = []

    def _add_target(leaf: str) -> None:
        if leaf not in targets:
            targets.append(leaf)

    def _record(hf_mod: str, a: np.ndarray, b: np.ndarray, leaf: str) -> None:
        tensors[f"{PEFT_PREFIX}{hf_mod}.lora_A.weight"] = a
        tensors[f"{PEFT_PREFIX}{hf_mod}.lora_B.weight"] = b
        _add_target(leaf)

    for i, block in enumerate(base_model.blocks):
        hp = f"model.layers.{i}"
        attn = block.self_attn
        mlp = block.mlp

        if _is_lora_layer(attn.q_proj):
            a = _tensor_to_2d_float32(attn.q_proj.lora_A.tensor)
            b = rope_ttml_to_hf_rows(_tensor_to_2d_float32(attn.q_proj.lora_B.tensor), n_heads)
            _record(f"{hp}.self_attn.q_proj", a, b, "q_proj")

        if _is_lora_layer(attn.kv_proj):
            a = _tensor_to_2d_float32(attn.kv_proj.lora_A.tensor)
            b_full = _tensor_to_2d_float32(attn.kv_proj.lora_B.tensor)
            b_k = rope_ttml_to_hf_rows(b_full[:kv_dim, :], n_kv)
            b_v = b_full[kv_dim : 2 * kv_dim, :].copy()
            _record(f"{hp}.self_attn.k_proj", a.copy(), b_k, "k_proj")
            _record(f"{hp}.self_attn.v_proj", a.copy(), b_v, "v_proj")

        if _is_lora_layer(attn.o_proj):
            a = _tensor_to_2d_float32(attn.o_proj.lora_A.tensor)
            b = _tensor_to_2d_float32(attn.o_proj.lora_B.tensor)
            _record(f"{hp}.self_attn.o_proj", a, b, "o_proj")

        for leaf in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(mlp, leaf, None)
            if proj is not None and _is_lora_layer(proj):
                a = _tensor_to_2d_float32(proj.lora_A.tensor)
                b = _tensor_to_2d_float32(proj.lora_B.tensor)
                _record(f"{hp}.mlp.{leaf}", a, b, leaf)

    return tensors, targets


def _extract_llama_peft_tensors(base_model: Llama) -> Tuple[Dict[str, np.ndarray], List[str]]:
    cfg = base_model.config
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    H = cfg.hidden_size
    head_dim = H // n_heads
    kv_dim = n_kv * head_dim
    intermediate = cfg.intermediate_size or compute_swiglu_intermediate_size(H)

    tensors: Dict[str, np.ndarray] = {}
    targets: List[str] = []

    def _add_target(leaf: str) -> None:
        if leaf not in targets:
            targets.append(leaf)

    def _record(hf_mod: str, a: np.ndarray, b: np.ndarray, leaf: str) -> None:
        tensors[f"{PEFT_PREFIX}{hf_mod}.lora_A.weight"] = a
        tensors[f"{PEFT_PREFIX}{hf_mod}.lora_B.weight"] = b
        _add_target(leaf)

    for i, block in enumerate(base_model.blocks):
        hp = f"model.layers.{i}"
        attn = block.attention
        mlp = block.mlp

        if _is_lora_layer(attn.qkv_linear):
            a = _tensor_to_2d_float32(attn.qkv_linear.lora_A.tensor)
            b_full = _tensor_to_2d_float32(attn.qkv_linear.lora_B.tensor)
            b_q = rope_ttml_to_hf_rows(b_full[:H, :], n_heads)
            b_k = rope_ttml_to_hf_rows(b_full[H : H + kv_dim, :], n_kv)
            b_v = b_full[H + kv_dim : H + 2 * kv_dim, :].copy()
            _record(f"{hp}.self_attn.q_proj", a.copy(), b_q, "q_proj")
            _record(f"{hp}.self_attn.k_proj", a.copy(), b_k, "k_proj")
            _record(f"{hp}.self_attn.v_proj", a.copy(), b_v, "v_proj")

        if _is_lora_layer(attn.out_linear):
            a = _tensor_to_2d_float32(attn.out_linear.lora_A.tensor)
            b = _tensor_to_2d_float32(attn.out_linear.lora_B.tensor)
            _record(f"{hp}.self_attn.o_proj", a, b, "o_proj")

        if _is_lora_layer(mlp.w_gate_up):
            a = _tensor_to_2d_float32(mlp.w_gate_up.lora_A.tensor)
            b_full = _tensor_to_2d_float32(mlp.w_gate_up.lora_B.tensor)
            b_gate = b_full[:intermediate, :].copy()
            b_up = b_full[intermediate : 2 * intermediate, :].copy()
            _record(f"{hp}.mlp.gate_proj", a.copy(), b_gate, "gate_proj")
            _record(f"{hp}.mlp.up_proj", a.copy(), b_up, "up_proj")

        if _is_lora_layer(mlp.w2):
            a = _tensor_to_2d_float32(mlp.w2.lora_A.tensor)
            b = _tensor_to_2d_float32(mlp.w2.lora_B.tensor)
            _record(f"{hp}.mlp.down_proj", a, b, "down_proj")

    return tensors, targets


def build_adapter_config(
    lora_config: LoraConfig,
    target_modules: Sequence[str],
    base_model_name_or_path: str,
    *,
    task_type: str = "CAUSAL_LM",
    revision: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a HuggingFace PEFT ``adapter_config.json`` dict matching ``PeftModel.save_pretrained``."""
    alpha_val = float(lora_config.alpha)
    return {
        "peft_type": "LORA",
        "task_type": task_type,
        "base_model_name_or_path": base_model_name_or_path,
        "revision": revision,
        "r": int(lora_config.rank),
        "lora_alpha": int(alpha_val) if alpha_val.is_integer() else alpha_val,
        "lora_dropout": float(lora_config.lora_dropout),
        "target_modules": list(target_modules),
        "bias": "all" if lora_config.is_bias_trainable else "none",
        "fan_in_fan_out": False,
        "use_rslora": bool(lora_config.use_rslora),
        "use_dora": False,
        "modules_to_save": None,
        "init_lora_weights": True,
        "layers_to_transform": None,
        "layers_pattern": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "inference_mode": True,
    }


def _extract_qwen38_peft_tensors(base: Any) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Extract HuggingFace PEFT tensors from a Qwen3.8 hybrid LoraModel (Gated Attention + Gated DeltaNet + MLP)."""
    tensors: Dict[str, np.ndarray] = {}
    targets_seen: List[str] = []

    def _record_target(leaf: str) -> None:
        if leaf not in targets_seen:
            targets_seen.append(leaf)

    for i, layer in enumerate(base.layers):
        prefix = f"{PEFT_PREFIX}model.layers.{i}"
        if layer.is_full_attention:
            attn = layer.self_attn
            for leaf in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(attn, leaf)
                if _is_lora_layer(mod):
                    a_np = _tensor_to_2d_float32(mod.lora_A.tensor)
                    b_np = _tensor_to_2d_float32(mod.lora_B.tensor)
                    tensors[f"{prefix}.self_attn.{leaf}.lora_A.weight"] = a_np
                    tensors[f"{prefix}.self_attn.{leaf}.lora_B.weight"] = b_np
                    _record_target(leaf)
        else:
            gdn = layer.linear_attn
            for leaf in ("in_proj_qkv", "in_proj_z", "out_proj"):
                mod = getattr(gdn, leaf)
                if _is_lora_layer(mod):
                    a_np = _tensor_to_2d_float32(mod.lora_A.tensor)
                    b_np = _tensor_to_2d_float32(mod.lora_B.tensor)
                    tensors[f"{prefix}.linear_attn.{leaf}.lora_A.weight"] = a_np
                    tensors[f"{prefix}.linear_attn.{leaf}.lora_B.weight"] = b_np
                    _record_target(leaf)

        mlp = layer.mlp
        for leaf in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(mlp, leaf)
            if _is_lora_layer(mod):
                a_np = _tensor_to_2d_float32(mod.lora_A.tensor)
                b_np = _tensor_to_2d_float32(mod.lora_B.tensor)
                tensors[f"{prefix}.mlp.{leaf}.lora_A.weight"] = a_np
                tensors[f"{prefix}.mlp.{leaf}.lora_B.weight"] = b_np
                _record_target(leaf)

    return tensors, targets_seen


def _to_torch_dtype(dtype: Any) -> torch.dtype:
    if dtype in (np.float32, torch.float32, "float32", "fp32"):
        return torch.float32
    if dtype in (np.float16, torch.float16, "float16", "fp16"):
        return torch.float16
    if dtype in (torch.bfloat16, "bfloat16", "bf16") or getattr(dtype, "__name__", "") == "bfloat16":
        return torch.bfloat16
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
    """Export a ``LoraModel``'s adapters as a HuggingFace PEFT directory.

    Writes ``adapter_config.json`` and ``adapter_model.safetensors`` into
    ``out_dir`` (creating it if needed) and returns ``Path(out_dir)``.
    """
    if not isinstance(model, LoraModel):
        raise TypeError(f"export_peft_adapter expects a LoraModel, got {type(model).__name__}")
    if not isinstance(base_model_name_or_path, str) or not base_model_name_or_path.strip():
        raise ValueError("export_peft_adapter: base_model_name_or_path must be a non-empty string")

    cfg = lora_config or getattr(model, "lora_config", None)
    if cfg is None:
        raise ValueError("export_peft_adapter: lora_config could not be inferred from model; pass lora_config=")

    base = model.model

    # Forward-compatibility with ttml.formats.peft (PR #68104): delegate when both module and hf_spec exist.
    try:
        from ttml.formats import peft as ttml_peft  # type: ignore

        hf_spec = getattr(base, "hf_spec", None)
        if hf_spec is not None and hasattr(ttml_peft, "export_peft"):
            return ttml_peft.export_peft(
                model,
                hf_spec,
                out_dir,
                base_model_name_or_path=base_model_name_or_path,
                use_rslora=bool(cfg.use_rslora),
                lora_dropout=float(cfg.lora_dropout),
                revision=revision,
                dtype=dtype,
            )
    except ImportError:
        pass

    if isinstance(base, Qwen3):
        np_tensors, target_leaves = _extract_qwen3_peft_tensors(base)
    elif type(base).__name__ == "Qwen38Transformer":
        np_tensors, target_leaves = _extract_qwen38_peft_tensors(base)
    elif isinstance(base, Llama):
        np_tensors, target_leaves = _extract_llama_peft_tensors(base)
    else:
        raise TypeError(
            f"export_peft_adapter supports Qwen3, Qwen38Transformer, and Llama LoraModel instances, "
            f"got base {type(base).__name__}"
        )

    if not np_tensors:
        raise ValueError("export_peft_adapter: no LoRA adapter layers found on model")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    torch_dtype = _to_torch_dtype(dtype)
    torch_tensors = {k: torch.from_numpy(np.ascontiguousarray(v)).to(dtype=torch_dtype) for k, v in np_tensors.items()}
    save_safetensors_torch(torch_tensors, str(out_path / ADAPTER_WEIGHTS_NAME))

    adapter_cfg = build_adapter_config(
        cfg,
        target_leaves,
        base_model_name_or_path,
        revision=revision,
    )
    with open(out_path / ADAPTER_CONFIG_NAME, "w", encoding="utf-8") as f:
        json.dump(adapter_cfg, f, indent=2)
        f.write("\n")

    return out_path
