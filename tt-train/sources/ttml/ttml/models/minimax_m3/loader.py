# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Filling a :class:`~ttml.models.minimax_m3.MiniMaxM3` from a MiniMax-M3.1 checkpoint.

A checkpoint is a directory of safetensors shards and their ``model.safetensors.index.json``, in bf16 or with MXFP8
linears and NVFP4 routed experts, which are dequantized to bf16 (``models.common.quantized_checkpoint``). Each tensor is
read when its parameter is filled and written whole, so the parameter's mesh mapper gives each device its slice. The
RMSNorm weights get M3.1's ``1 + w``, and the router's correction bias is centered.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

import ttml
from models.common.quantized_checkpoint import SafetensorsWeights
from ttml.common.utils import round_up_to_tile
from ttml.models.deepseek.moe_sparse_ep import SparseMoEEP
from ttml.models.deepseek.transformer import DeepSeekMLP

from .attention import weights_from_hf

_ATTENTION_WEIGHTS = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "o_proj.weight",
    "q_norm.weight",
    "k_norm.weight",
)


def checkpoint_reader(directory, prefix: str = "language_model.") -> Callable[[str], np.ndarray]:
    """Reads a sharded safetensors checkpoint's tensors by their model-facing names, as fp32 numpy arrays.

    A quantized weight is read with its scales, which may sit in another shard, and dequantized to bf16 first.

    Args:
        directory: Holds ``model.safetensors.index.json`` and the shards it lists.
        prefix: The text model's key prefix, ``language_model.`` in M3.1's multimodal checkpoint.

    Returns:
        A function from a name such as ``model.layers.3.self_attn.q_proj.weight`` to the tensor.
    """
    weights = SafetensorsWeights(directory, prefix)
    return lambda name: weights.get(name).numpy()


def _without_leading_ones(shape) -> tuple[int, ...]:
    dims = tuple(shape)
    while dims and dims[0] == 1:
        dims = dims[1:]
    return dims


def _check_shape(array: np.ndarray, target_shape, what: str) -> None:
    if _without_leading_ones(array.shape) != _without_leading_ones(target_shape):
        raise ValueError(f"{what}: checkpoint tensor {array.shape} does not match parameter {tuple(target_shape)}")


def _assign(tensor: ttml.autograd.Tensor, array: np.ndarray, what: str) -> None:
    """``array``, whole, into ``tensor``; each device gets its slice as ``tensor`` is laid out on the mesh.

    Raises:
        ValueError: ``array``'s shape isn't ``tensor``'s whole shape, leading 1s aside; ``what`` names it.
    """
    array = np.ascontiguousarray(array, dtype=np.float32)
    if ttml.maybe_mesh() is None:
        _check_shape(array, tensor.shape(), what)
        ttml.autograd.assign_numpy(tensor, array.reshape(tensor.shape()))
        return
    sharding = ttml.Sharding.from_tensor(tensor)
    _check_shape(array, sharding.global_shape, what)
    ttml.autograd.assign_numpy(tensor, array.reshape(sharding.global_shape), mapper=sharding.derive_mapper())


def _load(tensor: ttml.autograd.Tensor, read: Callable[[str], np.ndarray], name: str) -> None:
    """Checkpoint tensor ``name`` into ``tensor``."""
    _assign(tensor, read(name), name)


def _load_swiglu(mlp: DeepSeekMLP, read: Callable[[str], np.ndarray], prefix: str) -> None:
    """The gate (``w1``), up (``w3``) and down (``w2``) projections of an MLP."""
    _load(mlp.w1.weight.tensor, read, prefix + "gate_proj.weight")
    _load(mlp.w3.weight.tensor, read, prefix + "up_proj.weight")
    _load(mlp.w2.weight.tensor, read, prefix + "down_proj.weight")


def load_router(moe: SparseMoEEP, read: Callable[[str], np.ndarray], prefix: str) -> None:
    """The router of a ``block_sparse_moe``: the gate and the correction bias, centered.

    The top-k of ``sigmoid(logits) + bias`` doesn't change when the bias moves by a constant, and the combine weights
    use the unbiased scores. M3.1's bias sits at 10 to 37, where bf16 steps by 0.06 to 0.25 and loses the per-expert
    differences the top-k depends on; centered, it stays close to the scores.

    Args:
        moe: The layer's mixture of experts.
        read: Reads a checkpoint tensor by name, as :func:`checkpoint_reader`'s result does.
        prefix: The layer's ``block_sparse_moe.`` key prefix.
    """
    _load(moe.gate.weight.tensor, read, prefix + "gate.weight")
    bias = read(prefix + "e_score_correction_bias").astype(np.float64)
    _assign(moe._expert_bias.tensor, (bias - bias.mean())[None, None, None, :], prefix + "e_score_correction_bias")


def _load_moe(moe: SparseMoEEP, read: Callable[[str], np.ndarray], prefix: str) -> None:
    """The router, the routed experts and the shared expert of a ``block_sparse_moe``."""
    load_router(moe, read, prefix)
    ep_size = moe.num_experts // moe.e_local
    for i in range(moe.e_local):
        # The i-th parameter of each kind holds expert r * e_local + i on expert-parallel shard r.
        for params, name in ((moe.w_gate, "w1"), (moe.w_up, "w3"), (moe.w_down, "w2")):
            experts = [read(f"{prefix}experts.{r * moe.e_local + i}.{name}.weight") for r in range(ep_size)]
            _assign(params[i].tensor, np.stack(experts)[:, None], f"{prefix}experts.*.{name}.weight")
    if moe.shared_experts is not None:
        _load_swiglu(moe.shared_experts, read, prefix + "shared_experts.")


def load_block(block, config, read: Callable[[str], np.ndarray], layer: int) -> None:
    """Fill a decoder layer from checkpoint layer ``layer``.

    Args:
        block: A :class:`~ttml.models.minimax_m3.MiniMaxM3Block` built from ``config``.
        config: The block's :class:`~ttml.models.minimax_m3.MiniMaxM3Config`.
        read: Reads a checkpoint tensor by name, as :func:`checkpoint_reader`'s result does.
        layer: The checkpoint layer.
    """
    prefix = f"model.layers.{layer}."
    for norm in ("input_layernorm", "post_attention_layernorm"):
        name = f"{prefix}{norm}.weight"
        _assign(getattr(block, norm).weight.tensor, 1.0 + read(name), name)

    attention = {name: read(prefix + "self_attn." + name) for name in _ATTENTION_WEIGHTS}
    for name, array in weights_from_hf(config, attention).items():
        proj = getattr(block.self_attn, name.removesuffix(".weight"))
        _assign(proj.weight.tensor, array, f"{prefix}self_attn.{name}")

    if isinstance(block.mlp, SparseMoEEP):
        _load_moe(block.mlp, read, prefix + "block_sparse_moe.")
    else:
        _load_swiglu(block.mlp, read, prefix + "mlp.")


def load_hf_checkpoint(
    model, directory, *, layers: Sequence[int] | None = None, prefix: str = "language_model."
) -> None:
    """Fill ``model`` from a MiniMax-M3.1 checkpoint.

    Args:
        model: A :class:`~ttml.models.minimax_m3.MiniMaxM3` built from
            ``MiniMaxM3Config.from_hf_config(text_config, layers=layers, ...)`` of the same checkpoint.
        directory: The checkpoint: ``model.safetensors.index.json`` and the shards it lists.
        layers: The checkpoint layer each block loads, in block order; all of them by default.
        prefix: The text model's key prefix, ``language_model.`` in M3.1's multimodal checkpoint.

    Raises:
        ValueError: ``layers`` doesn't name one checkpoint layer per block, or a checkpoint tensor doesn't have its
            parameter's shape.
    """
    config = model.config
    layers = range(config.num_hidden_layers) if layers is None else layers
    if len(layers) != len(model.blocks):
        raise ValueError(f"{len(layers)} checkpoint layers for {len(model.blocks)} blocks")
    read = checkpoint_reader(directory, prefix)

    # The model pads the vocabulary to whole tiles. The padded size comes from the config: the tensor's own shape is
    # one device's part when the vocabulary is sharded.
    rows = read("model.embed_tokens.weight")
    padding = round_up_to_tile(config.vocab_size) - rows.shape[0]
    _assign(model.tok_emb.weight.tensor, np.pad(rows, ((0, padding), (0, 0))), "model.embed_tokens.weight")
    _load(model.fc.weight.tensor, read, "lm_head.weight")
    _assign(model.ln_fc.weight.tensor, 1.0 + read("model.norm.weight"), "model.norm.weight")
    for block, layer in zip(model.blocks, layers):
        load_block(block, config, read, layer)
