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

import json
import os
from collections.abc import Callable, Sequence

import numpy as np
from safetensors import safe_open

import ttml
from models.common.quantized_checkpoint import checkpoint_key_for, load_plain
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


class CheckpointReader:
    """The tensors of a sharded safetensors checkpoint by their model-facing names, as fp32 numpy arrays.

    A quantized weight is read with its scales, which may sit in another shard, and dequantized to bf16 first.

    Args:
        directory: Holds ``model.safetensors.index.json`` and the shards it lists.
        prefix: The text model's key prefix, ``language_model.`` in M3.1's multimodal checkpoint.
    """

    def __init__(self, directory, prefix: str = "language_model.") -> None:
        self._directory = str(directory)
        self._prefix = prefix
        with open(os.path.join(self._directory, "model.safetensors.index.json")) as f:
            self._weight_map = json.load(f)["weight_map"]
        self._shards = {}

    def _get(self, key: str):
        shard = self._weight_map[key]
        if shard not in self._shards:
            self._shards[shard] = safe_open(os.path.join(self._directory, shard), framework="pt")
        return self._shards[shard].get_tensor(key)

    def __call__(self, name: str) -> np.ndarray:
        """Tensor ``name``, such as ``model.layers.3.self_attn.q_proj.weight``."""
        key = checkpoint_key_for(self._prefix + name, self._weight_map.__contains__)
        return load_plain(key, self._get).float().numpy()


def _assign(tensor: ttml.autograd.Tensor, array: np.ndarray) -> None:
    """``array``, whole, into ``tensor``; each device gets its slice as ``tensor`` is laid out on the mesh."""
    array = np.ascontiguousarray(array, dtype=np.float32)
    if ttml.maybe_mesh() is None:
        ttml.autograd.assign_numpy(tensor, array.reshape(tensor.shape()))
        return
    sharding = ttml.Sharding.from_tensor(tensor)
    ttml.autograd.assign_numpy(tensor, array.reshape(sharding.global_shape), mapper=sharding.derive_mapper())


def _load_swiglu(mlp: DeepSeekMLP, read: Callable[[str], np.ndarray], prefix: str) -> None:
    """The gate (``w1``), up (``w3``) and down (``w2``) projections of an MLP."""
    _assign(mlp.w1.weight.tensor, read(prefix + "gate_proj.weight"))
    _assign(mlp.w3.weight.tensor, read(prefix + "up_proj.weight"))
    _assign(mlp.w2.weight.tensor, read(prefix + "down_proj.weight"))


def load_router(moe: SparseMoEEP, read: Callable[[str], np.ndarray], prefix: str) -> None:
    """The router of a ``block_sparse_moe``: the gate and the correction bias, centered.

    The top-k of ``sigmoid(logits) + bias`` doesn't change when the bias moves by a constant, and the combine weights
    use the unbiased scores. M3.1's bias sits at 10 to 37, where bf16 steps by 0.06 to 0.25 and loses the per-expert
    differences the top-k depends on; centered, it stays close to the scores.

    Args:
        moe: The layer's mixture of experts.
        read: Reads a checkpoint tensor by name, as a :class:`CheckpointReader` does.
        prefix: The layer's ``block_sparse_moe.`` key prefix.
    """
    _assign(moe.gate.weight.tensor, read(prefix + "gate.weight"))
    bias = read(prefix + "e_score_correction_bias").astype(np.float64)
    _assign(moe._expert_bias.tensor, (bias - bias.mean())[None, None, None, :])


def _load_moe(moe: SparseMoEEP, read: Callable[[str], np.ndarray], prefix: str) -> None:
    """The router, the routed experts and the shared expert of a ``block_sparse_moe``."""
    load_router(moe, read, prefix)
    ep_size = moe.num_experts // moe.e_local
    for i in range(moe.e_local):
        # The i-th parameter of each kind holds expert r * e_local + i on expert-parallel shard r.
        for params, name in ((moe.w_gate, "w1"), (moe.w_up, "w3"), (moe.w_down, "w2")):
            experts = [read(f"{prefix}experts.{r * moe.e_local + i}.{name}.weight") for r in range(ep_size)]
            _assign(params[i].tensor, np.stack(experts)[:, None])
    if moe.shared_experts is not None:
        _load_swiglu(moe.shared_experts, read, prefix + "shared_experts.")


def load_block(block, config, read: Callable[[str], np.ndarray], layer: int) -> None:
    """Fill a decoder layer from checkpoint layer ``layer``.

    Args:
        block: A :class:`~ttml.models.minimax_m3.MiniMaxM3Block` built from ``config``.
        config: The block's :class:`~ttml.models.minimax_m3.MiniMaxM3Config`.
        read: Reads a checkpoint tensor by name, as a :class:`CheckpointReader` does.
        layer: The checkpoint layer.
    """
    prefix = f"model.layers.{layer}."
    _assign(block.input_layernorm.weight.tensor, 1.0 + read(prefix + "input_layernorm.weight"))
    _assign(block.post_attention_layernorm.weight.tensor, 1.0 + read(prefix + "post_attention_layernorm.weight"))

    attention = {name: read(prefix + "self_attn." + name) for name in _ATTENTION_WEIGHTS}
    tp_size = ttml.mesh().axis_size("tp") if config.tp_strategy.tensor_parallel else 1
    for name, array in weights_from_hf(config, attention, tp_size).items():
        _assign(getattr(block.self_attn, name.removesuffix(".weight")).weight.tensor, array)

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
        ValueError: ``layers`` doesn't name one checkpoint layer per block.
    """
    config = model.config
    layers = range(config.num_hidden_layers) if layers is None else layers
    if len(layers) != len(model.blocks):
        raise ValueError(f"{len(layers)} checkpoint layers for {len(model.blocks)} blocks")
    read = CheckpointReader(directory, prefix)

    embedding = model.tok_emb.weight.tensor
    rows = read("model.embed_tokens.weight")
    _assign(embedding, np.pad(rows, ((0, embedding.shape()[-2] - rows.shape[0]), (0, 0))))
    _assign(model.fc.weight.tensor, read("lm_head.weight"))
    _assign(model.ln_fc.weight.tensor, 1.0 + read("model.norm.weight"))
    for block, layer in zip(model.blocks, layers):
        load_block(block, config, read, layer)
