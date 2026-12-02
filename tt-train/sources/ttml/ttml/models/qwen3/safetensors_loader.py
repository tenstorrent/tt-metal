# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Safetensors I/O for Python Qwen3, through one HF <-> ttml table (``hf_layout``).

  - :func:`load_from_safetensors` loads HuggingFace ``Qwen3ForCausalLM`` safetensors into a :class:`Qwen3`,
    un-permuting Q/K rows and QK-norm weights for TTML's RoPE, fusing k_proj and v_proj into ``kv_proj``, and
    padding the vocab to a tile.
  - :func:`export_hf_model` writes a model back as a directory ``AutoModelForCausalLM.from_pretrained`` loads, and
    :func:`export_hf_checkpoint` does the same for a dcp checkpoint, on the host with no device.

Both directions read the same table and the shared reader and writer in ``ttml.models.hf``.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, Optional

import ml_dtypes
import numpy as np

from ttml.common.utils import unpermute_proj_rows

from .. import WeightTyingType
from ..hf import HfCheckpoint, HfTensor, HfTensors, LoadResult, export_hf, export_hf_from_checkpoint, load_hf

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


def _repermute_proj_rows(w: np.ndarray, n_heads: int) -> np.ndarray:
    if w.ndim == 1:
        total = w.shape[0]
        D = total // n_heads
        wv = w.reshape(n_heads, D)
        reals = wv[:, 0::2]
        imags = wv[:, 1::2]
        return np.concatenate([reals, imags], axis=1).reshape(total)
    if w.ndim == 2:
        rows, cols = w.shape
        D = rows // n_heads
        wv = w.reshape(n_heads, D, cols)
        reals = wv[:, 0::2, :]
        imags = wv[:, 1::2, :]
        return np.concatenate([reals, imags], axis=1).reshape(rows, cols)
    raise ValueError(f"Expected 1D or 2D tensor, got {w.ndim}D")


def _repermute_norm_weights(w: np.ndarray) -> np.ndarray:
    head_dim = w.shape[0]
    if head_dim % 2 != 0:
        raise ValueError(f"QK-Norm weight dim must be even; got {head_dim}")
    half = head_dim // 2
    return w.reshape(half, 2).T.reshape(-1)


def _fuse_kv(k: np.ndarray, v: np.ndarray, num_kv_heads: int) -> np.ndarray:
    """Build the fused ``kv_proj`` array from HF k_proj (K) and v_proj (V).

    The ttml Qwen3 attention uses a single ``kv_proj`` of width ``2*kv_out`` whose
    rows are ``[all-K ; all-V]`` (single-device; grouped_heads_creation splits the
    last dim at its midpoint into K then V). K carries the RoPE row-permute (like
    q_proj), so it is un-permuted here; V is left as-is. Weights are 2-D
    ``[kv_out, hidden]`` and biases are 1-D ``[kv_out]``.
    """
    k = unpermute_proj_rows(k, num_kv_heads)
    return np.concatenate([k, v], axis=0)


def _split_kv(fused: np.ndarray, kv_out: int, num_kv_heads: int):
    """Inverse of :func:`_fuse_kv`: fused ``kv_proj`` -> (HF k_proj, HF v_proj).

    Takes the first ``kv_out`` rows as K and the next ``kv_out`` as V (tolerating
    any TILE tail padding by using the config-derived ``kv_out`` rather than the
    padded row count), then re-permutes K back to HF RoPE layout; V is untouched.
    Returns ``(k_hf, v_hf)``.
    """
    k = fused[:kv_out]
    v = fused[kv_out : 2 * kv_out]
    k = _repermute_proj_rows(k, num_kv_heads)
    return k, v


# k_proj / v_proj weight & bias, capturing (layer, "k"|"v", "weight"|"bias").
_KV_RE = re.compile(r"^model\.layers\.(\d+)\.self_attn\.(k|v)_proj\.(weight|bias)$")


def _kv_match(hf_name: str):
    """Return (layer_idx, which, kind) for a k_proj/v_proj tensor, else None.

    ``which`` is "k" or "v"; ``kind`` is "weight" or "bias".
    """
    m = _KV_RE.match(hf_name)
    if m is None:
        return None
    return int(m.group(1)), m.group(2), m.group(3)


# ---------------------------------------------------------------------------
# The HF <-> ttml table, used by load and export
# ---------------------------------------------------------------------------


def _hf_shapes(config) -> Dict[str, tuple]:
    """Every tensor of an HF ``Qwen3ForCausalLM`` checkpoint built from *config*, as HF names and shapes it."""
    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim
    hidden, vocab = config.hidden_size, config.vocab_size
    shapes: Dict[str, tuple] = {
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


def hf_layout(config, parameter_names: Optional[Iterable[str]] = None, root: str = "Qwen3") -> Dict[str, HfTensors]:
    """Map each parameter of a ``Qwen3`` built from *config* to the HF tensors it holds.

    The one table load and export both read: q (and k) rows in TTML's RoPE order, QK-norm weights likewise, k and v
    fused into ``kv_proj`` as ``[K; V]``, and a tied embedding written once as ``model.embed_tokens.weight``. Shapes
    are HF's, which a canonical parameter matches (``tok_emb`` declares its vocab padding). *parameter_names* gives
    the root name and which name a tied embedding goes by; by default ``root`` and ``fc``.
    """
    names = set(parameter_names) if parameter_names is not None else None
    if names:
        root = next(iter(names)).split("/", 1)[0]
    shapes = _hf_shapes(config)
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads

    def held(*hf_names: str, transform=None, inverse=None) -> HfTensors:
        return HfTensors(tuple(HfTensor(n, shapes[n]) for n in hf_names), transform=transform, inverse=inverse)

    def rope_q(q):
        return [unpermute_proj_rows(q, heads)]

    def unrope_q(q):
        return [_repermute_proj_rows(q, heads)]

    def rope_kv(k, v):
        return [unpermute_proj_rows(k, kv_heads), v]

    def unrope_kv(k, v):
        return [_repermute_proj_rows(k, kv_heads), v]

    def rope_norm(w):
        return [_unpermute_norm_weights(w)]

    def unrope_norm(w):
        return [_repermute_norm_weights(w)]

    layout: Dict[str, HfTensors] = {}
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
                f"{hf}.self_attn.q_proj.{kind}", transform=rope_q, inverse=unrope_q
            )
            layout[f"{p}/self_attn/kv_proj/{kind}"] = held(
                f"{hf}.self_attn.k_proj.{kind}", f"{hf}.self_attn.v_proj.{kind}", transform=rope_kv, inverse=unrope_kv
            )
            layout[f"{p}/self_attn/o_proj/{kind}"] = held(f"{hf}.self_attn.o_proj.{kind}")
        for norm in ("q_norm", "k_norm"):
            layout[f"{p}/self_attn/{norm}/weight"] = held(
                f"{hf}.self_attn.{norm}.weight", transform=rope_norm, inverse=unrope_norm
            )
        for norm in ("input_layernorm", "post_attention_layernorm"):
            layout[f"{p}/{norm}/weight"] = held(f"{hf}.{norm}.weight")
        for proj in ("gate_proj", "up_proj", "down_proj"):
            layout[f"{p}/mlp/{proj}/weight"] = held(f"{hf}.mlp.{proj}.weight")
    return layout


def _check_attention_dims(directory, config) -> None:
    """Fail with the likely fix when the config's heads and head_dim disagree with the checkpoint, before the
    generic shape check reports only the mismatch."""
    with HfCheckpoint(directory) as checkpoint:
        for suffix, heads, what in (
            (".self_attn.q_proj.weight", config.num_attention_heads, "num_attention_heads"),
            (".self_attn.k_proj.weight", config.num_key_value_heads, "num_key_value_heads"),
        ):
            name = next((n for n in sorted(checkpoint.names) if n.endswith(suffix)), None)
            if name is None:
                continue
            rows = checkpoint.shape(name)[0]
            if rows != heads * config.head_dim:
                raise RuntimeError(
                    f"Qwen3Config does not match the HF checkpoint: {name} has {rows} output rows, but config implies "
                    f"{what} * head_dim = {heads} * {config.head_dim} = {heads * config.head_dim}. Likely fix: set "
                    f"head_dim={rows // heads} (or adjust {what}) so they multiply to {rows}."
                )
        name = next((n for n in sorted(checkpoint.names) if n.endswith(".self_attn.q_norm.weight")), None)
        if name is not None and checkpoint.shape(name)[0] != config.head_dim:
            raise RuntimeError(
                f"Qwen3Config does not match the HF checkpoint: {name} has shape {checkpoint.shape(name)}, but "
                f"config.head_dim = {config.head_dim}. Set head_dim={checkpoint.shape(name)[0]}."
            )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_from_safetensors(model, safetensors_path, config) -> LoadResult:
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
    _check_attention_dims(safetensors_path, config)
    result = load_hf(model, hf_layout(config, parameters), safetensors_path)
    if result.left_at_init or result.unused:
        print(result)
    return result


def export_hf_model(
    model,
    config,
    out_dir,
    hf_source_dir=None,
    max_shard_size: int | str = "5GB",
    dtype=ml_dtypes.bfloat16,
) -> str:
    """Write the model as a HuggingFace ``Qwen3ForCausalLM`` directory, the inverse of ``load_from_safetensors``.

    Q/K rows and QK-norm weights are re-permuted, ``kv_proj`` is split into k_proj and v_proj, the vocab padding is
    cut, and a tied embedding is written once as ``model.embed_tokens.weight``. Weights are written as *dtype*
    (bfloat16, as HF ships Qwen3). The files are laid out by ``ttml.models.hf.export_hf``; with *hf_source_dir* the
    tokenizer and config files are copied alongside so the directory loads with
    ``AutoModelForCausalLM.from_pretrained``.
    """
    path = export_hf(model, hf_layout(config, model.parameters()), out_dir, hf_source_dir, max_shard_size, dtype)
    return str(path)


def export_hf_checkpoint(
    ckpt_dir,
    config,
    out_dir,
    hf_source_dir=None,
    max_shard_size: int | str = "5GB",
    dtype=ml_dtypes.bfloat16,
) -> str:
    """Write the Qwen3 in the dcp checkpoint at *ckpt_dir* as a HuggingFace directory, on the host with no device."""
    from ttml.distributed_checkpointing import read_index

    names = [key[len("model/") :] for key in read_index(str(ckpt_dir)).entries if key.startswith("model/")]
    layout = hf_layout(config, names)
    return str(export_hf_from_checkpoint(ckpt_dir, layout, out_dir, hf_source_dir, max_shard_size, dtype))
