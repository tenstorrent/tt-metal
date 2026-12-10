# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Safetensors I/O for Python Qwen3, through one HF <-> ttml table (``hf_layout``).

- :func:`load_from_safetensors` loads HuggingFace ``Qwen3ForCausalLM`` safetensors into a :class:`Qwen3`,
  un-permuting Q/K rows and QK-norm weights for TTML's RoPE, fusing k_proj and v_proj into ``kv_proj``, and
  padding the vocab to a tile.
- Exporting back to HuggingFace goes through ``ttml.export.export_hf`` (live) and
  ``ttml.export.export_hf_from_checkpoint`` (offline) using ``Qwen3.hf_layout`` / ``Qwen3Config.hf_layout``.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Iterable

import numpy as np

from ttml.common.utils import permute_proj_rows, unpermute_proj_rows

from .. import WeightTyingType
from ..hf_layout import HfCheckpoint, HfTensor, HfTensors, LoadResult, load_hf

if TYPE_CHECKING:
    from . import Qwen3, Qwen3Config

# ---------------------------------------------------------------------------
# Weight-permutation helpers (module-private)
# ---------------------------------------------------------------------------


def _unpermute_norm_weights(w: np.ndarray) -> np.ndarray:
    """QK-Norm: HF ``[x1, x2, ..., y1, y2, ...]`` → ttml ``[x1, y1, x2, y2, ...]``."""
    head_dim = w.shape[0]
    if head_dim % 2 != 0:
        raise ValueError(f"QK-Norm weight dim must be even; got {head_dim}")
    half = head_dim // 2
    return w.reshape(2, half).T.reshape(-1)


def _repermute_norm_weights(w: np.ndarray) -> np.ndarray:
    head_dim = w.shape[0]
    if head_dim % 2 != 0:
        raise ValueError(f"QK-Norm weight dim must be even; got {head_dim}")
    half = head_dim // 2
    return w.reshape(half, 2).T.reshape(-1)


# ---------------------------------------------------------------------------
# The HF <-> ttml table, used by load and export
# ---------------------------------------------------------------------------


def _hf_shapes(config: Qwen3Config) -> dict[str, tuple[int, ...]]:
    """Every tensor of an HF ``Qwen3ForCausalLM`` checkpoint built from *config*, as HF names and shapes it."""
    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim
    hidden, vocab = config.hidden_size, config.vocab_size
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (vocab, hidden),
        "lm_head.weight": (vocab, hidden),
        "model.norm.weight": (hidden,),
    }
    for i in range(config.num_hidden_layers):
        p = f"model.layers.{i}"
        shapes[f"{p}.self_attn.q_proj.weight"] = (q_dim, hidden)
        shapes[f"{p}.self_attn.k_proj.weight"] = (kv_dim, hidden)
        shapes[f"{p}.self_attn.v_proj.weight"] = (kv_dim, hidden)
        shapes[f"{p}.self_attn.o_proj.weight"] = (hidden, q_dim)
        shapes[f"{p}.self_attn.q_proj.bias"] = (q_dim,)
        shapes[f"{p}.self_attn.k_proj.bias"] = (kv_dim,)
        shapes[f"{p}.self_attn.v_proj.bias"] = (kv_dim,)
        shapes[f"{p}.self_attn.o_proj.bias"] = (hidden,)
        shapes[f"{p}.self_attn.q_norm.weight"] = (config.head_dim,)
        shapes[f"{p}.self_attn.k_norm.weight"] = (config.head_dim,)
        shapes[f"{p}.input_layernorm.weight"] = (hidden,)
        shapes[f"{p}.post_attention_layernorm.weight"] = (hidden,)
        shapes[f"{p}.mlp.gate_proj.weight"] = (config.intermediate_size, hidden)
        shapes[f"{p}.mlp.up_proj.weight"] = (config.intermediate_size, hidden)
        shapes[f"{p}.mlp.down_proj.weight"] = (hidden, config.intermediate_size)
    return shapes


# The model walks fc before tok_emb, so a tied model's one embedding parameter goes by fc's name.
_TIED_NAMES = ("fc/weight", "tok_emb/weight")


def hf_layout(
    config: Qwen3Config,
    parameter_names: Iterable[str] | None = None,
    root: str = "Qwen3",
) -> dict[str, HfTensors]:
    """Map each parameter of a ``Qwen3`` built from *config* to the HF tensors it holds.

    The one table load and export both read: q (and k) rows in TTML's RoPE order, QK-norm weights likewise, k and v
    fused into ``kv_proj`` as ``[K; V]``, and a tied embedding written once as ``model.embed_tokens.weight``. Shapes
    are HF's, which a canonical parameter matches (``tok_emb`` declares its vocab padding). *parameter_names* gives
    the root name and which name a tied embedding goes by; by default ``root`` and ``fc``.
    """
    if isinstance(parameter_names, (str, bytes)):
        raise TypeError(f"parameter_names must be an iterable of parameter names, not {type(parameter_names).__name__}")
    names = set(parameter_names) if parameter_names is not None else None
    if names:
        root = min(names).split("/", 1)[0]
    shapes = _hf_shapes(config)
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads

    def held(*hf_names: str, from_hf=None, to_hf=None) -> HfTensors:
        return HfTensors(tuple(HfTensor(n, shapes[n]) for n in hf_names), from_hf=from_hf, to_hf=to_hf)

    def rope_q(q):
        return [unpermute_proj_rows(q, heads)]

    def unrope_q(q):
        return [permute_proj_rows(q, heads)]

    def rope_kv(k, v):
        return [unpermute_proj_rows(k, kv_heads), v]

    def unrope_kv(k, v):
        return [permute_proj_rows(k, kv_heads), v]

    def rope_norm(w):
        return [_unpermute_norm_weights(w)]

    def unrope_norm(w):
        return [_repermute_norm_weights(w)]

    layout: dict[str, HfTensors] = {}
    if config.weight_tying == WeightTyingType.Enabled:
        tied = next(
            (f"{root}/{n}" for n in _TIED_NAMES if names and f"{root}/{n}" in names), f"{root}/{_TIED_NAMES[0]}"
        )
        layout[tied] = held("model.embed_tokens.weight")
    else:
        layout[f"{root}/fc/weight"] = held("lm_head.weight")
        layout[f"{root}/tok_emb/weight"] = held("model.embed_tokens.weight")
    layout[f"{root}/ln_fc/weight"] = held("model.norm.weight")
    kinds = ("weight", "bias") if config.attention_bias else ("weight",)
    for i in range(config.num_hidden_layers):
        p, hf = f"{root}/blocks/{i}", f"model.layers.{i}"
        for kind in kinds:
            layout[f"{p}/self_attn/q_proj/{kind}"] = held(
                f"{hf}.self_attn.q_proj.{kind}", from_hf=rope_q, to_hf=unrope_q
            )
            layout[f"{p}/self_attn/kv_proj/{kind}"] = held(
                f"{hf}.self_attn.k_proj.{kind}", f"{hf}.self_attn.v_proj.{kind}", from_hf=rope_kv, to_hf=unrope_kv
            )
            layout[f"{p}/self_attn/o_proj/{kind}"] = held(f"{hf}.self_attn.o_proj.{kind}")
        for norm in ("q_norm", "k_norm"):
            layout[f"{p}/self_attn/{norm}/weight"] = held(
                f"{hf}.self_attn.{norm}.weight", from_hf=rope_norm, to_hf=unrope_norm
            )
        for norm in ("input_layernorm", "post_attention_layernorm"):
            layout[f"{p}/{norm}/weight"] = held(f"{hf}.{norm}.weight")
        for proj in ("gate_proj", "up_proj", "down_proj"):
            layout[f"{p}/mlp/{proj}/weight"] = held(f"{hf}.mlp.{proj}.weight")
    return layout


def _check_checkpoint(checkpoint: HfCheckpoint, config: Qwen3Config) -> None:
    """Fail with actionable diagnostics when the checkpoint disagrees with *config* on attention dims or weight tying,
    before the generic shape check reports only the mismatch."""
    for suffix, heads, what in (
        (".self_attn.q_proj.weight", config.num_attention_heads, "num_attention_heads"),
        (".self_attn.k_proj.weight", config.num_key_value_heads, "num_key_value_heads"),
    ):
        name = next((n for n in sorted(checkpoint.names) if n.endswith(suffix)), None)
        if name is None:
            continue
        shape = checkpoint.shape(name)
        if len(shape) != 2:
            continue
        rows = shape[0]
        if rows != heads * config.head_dim:
            hint = (
                f"Likely fix: set head_dim={rows // heads} (or adjust {what}) so they multiply to {rows}."
                if heads > 0 and rows % heads == 0
                else f"Adjust {what} and head_dim so they multiply to {rows}."
            )
            raise RuntimeError(
                f"Qwen3Config does not match the HF checkpoint: {name} has {rows} output rows, but config implies "
                f"{what} * head_dim = {heads} * {config.head_dim} = {heads * config.head_dim}. {hint}"
            )
    for suffix in (".self_attn.q_norm.weight", ".self_attn.k_norm.weight"):
        name = next((n for n in sorted(checkpoint.names) if n.endswith(suffix)), None)
        if name is None:
            continue
        shape = checkpoint.shape(name)
        if len(shape) == 1 and shape[0] != config.head_dim:
            raise RuntimeError(
                f"Qwen3Config does not match the HF checkpoint: {name} has shape {shape}, but "
                f"config.head_dim = {config.head_dim}. Set head_dim={shape[0]}."
            )
    if (
        config.weight_tying == WeightTyingType.Enabled
        and "lm_head.weight" in checkpoint.names
        and "model.embed_tokens.weight" in checkpoint.names
    ):
        if checkpoint.shape("lm_head.weight") != checkpoint.shape("model.embed_tokens.weight") or not np.array_equal(
            checkpoint["lm_head.weight"], checkpoint["model.embed_tokens.weight"]
        ):
            raise RuntimeError(
                "the checkpoint ships an lm_head.weight that differs from model.embed_tokens.weight, which a "
                "weight-tied model has no parameter for; load it with weight_tying=Disabled."
            )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_from_safetensors(
    model: Qwen3,
    safetensors_path: str | os.PathLike,
    config: Qwen3Config,
) -> LoadResult:
    """Load HuggingFace ``Qwen3ForCausalLM`` safetensors into a Python Qwen3 model, through ``hf_layout``.

    Every check runs before any parameter is written: a missing tensor, or one whose shape is not what *config*
    implies, raises. Parameters the table does not map (LoRA adapters, say) keep their values and are reported.

    Args:
        model: A :class:`~ttml.models.qwen3.Qwen3` instance.
        safetensors_path: Directory containing one or more ``.safetensors`` shards.
        config: The :class:`~ttml.models.qwen3.Qwen3Config` used to build the model.
    """
    parameters = model.parameters()
    if not parameters:
        raise RuntimeError("model has no parameters; cannot infer root prefix")
    with HfCheckpoint(safetensors_path) as checkpoint:
        _check_checkpoint(checkpoint, config)
        result = load_hf(model, hf_layout(config, parameters), checkpoint)
    if result.left_at_init or result.unused:
        print(result)
    return result
