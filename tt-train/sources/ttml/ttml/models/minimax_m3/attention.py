# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-M3.1 attention: Qwen3's attention layer with RoPE on part of each head.

Differences from Qwen3:
  - RoPE turns only the first ``rotary_dim`` channels of each head (64 of 128) and passes the rest through. The layer
    takes RoPE params built with ``rotary_dim``, and only the turned rows of each Q and K head are reordered into
    ttml's RoPE pairs (:func:`weights_from_hf`).
  - The per-head QK-norm scales by ``1 + w``. The 1 is folded into the norm weight at load, so a new layer, whose
    norm weights are ones, is M3.1 with ``w = 0``.
  - No projection biases.
  - M3.1's sparse attention keeps every key block up to ``sparse_topk_blocks * sparse_block_size`` tokens (2,048),
    where it is exactly causal attention. A config with longer RoPE tables (``max_position_embeddings``) is refused,
    and the layer checks that the RoPE tables it gets match the config.
  - Under tensor parallelism every device computes all K and V heads: its query heads pair with every KV head
    (:func:`query_head_order`), so it needs all of them.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

import ttml
from ttml.common.utils import unpermute_proj_rows
from ttml.models.qwen3.attention import Qwen3Attention
from ttml.modules import ColumnParallelLinear, LinearLayer, RowParallelLinear
from ttml.modules.linear import replicate_for_tp
from ttml.parallel import mark_partial


def _tp_size(config) -> int:
    """The size of the mesh's ``tp`` axis the layer splits across under ``config.tp_strategy``, 1 without TP."""
    return ttml.mesh().axis_size("tp") if config.tp_strategy.tensor_parallel else 1


def _query_heads_per_device(num_heads: int, num_kv_heads: int, tp_size: int) -> int:
    """How many of each KV head's query heads one device holds; ``tp_size`` must divide the query heads per KV head."""
    group = num_heads // num_kv_heads
    if group % tp_size != 0:
        raise ValueError(
            f"the tp size {tp_size} must divide the {group} query heads per KV head, so every device pairs the "
            "same number of query heads with each KV head"
        )
    return group // tp_size


def query_head_order(num_heads: int, num_kv_heads: int, tp_size: int) -> np.ndarray:
    """The HF query head at each position of ``q_proj``'s heads under ``tp_size``-way tensor parallelism.

    Device ``t`` holds the ``t``-th contiguous block of heads: for each KV head ``g`` in order, its query heads
    ``g * group + t * per_device`` to ``g * group + (t + 1) * per_device - 1``, where ``group`` is the query heads per KV
    head and ``per_device = group / tp_size``. So every device's heads pair evenly with all KV heads, in the order
    ``grouped_heads_creation`` reads them. With ``tp_size`` 1 this is HF's order.

    Raises:
        ValueError: ``tp_size`` doesn't divide the query heads per KV head.
    """
    group = num_heads // num_kv_heads
    per_device = _query_heads_per_device(num_heads, num_kv_heads, tp_size)
    return np.array(
        [g * group + t * per_device + i for t in range(tp_size) for g in range(num_kv_heads) for i in range(per_device)]
    )


def weights_from_hf(config, hf: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """One layer's attention weights, from the HF checkpoint layout to this layer's parameters.

    Reorders the rows of each Q and K head that RoPE turns into ttml's pair order, reorders the QK-norm weights the
    same way and adds 1 to them in fp32, and stacks K over V into ``kv_proj``. Under tensor parallelism
    (``config.tp_strategy``) the query heads, the rows of ``q_proj`` and the columns of ``o_proj``, go in
    :func:`query_head_order` for the size of the mesh's ``tp`` axis. The sparse attention's index weights
    (``index_*``) are not used: up to 2,048 tokens every key block is kept.

    Args:
        config: Needs ``num_attention_heads``, ``num_key_value_heads``, ``head_dim``, ``rotary_dim`` and
            ``tp_strategy``.
        hf: Arrays under the HF names of one layer's ``self_attn``: ``q_proj.weight``
            ``[num_attention_heads * head_dim, hidden_size]``, ``k_proj.weight`` and ``v_proj.weight``
            ``[num_key_value_heads * head_dim, hidden_size]``, ``o_proj.weight``
            ``[hidden_size, num_attention_heads * head_dim]``, ``q_norm.weight`` and ``k_norm.weight`` ``[head_dim]``.

    Returns:
        Whole arrays under this layer's parameter names (``named_parameters()``): ``q_proj.weight``,
        ``kv_proj.weight``, ``o_proj.weight``, ``q_norm.weight``, ``k_norm.weight``. Each parameter's mesh mapper
        splits them across devices.
    """
    num_heads, head_dim, rotary_dim = config.num_attention_heads, config.head_dim, config.rotary_dim
    order = query_head_order(num_heads, config.num_key_value_heads, _tp_size(config))

    def qk_rows(name, heads):
        return unpermute_proj_rows(np.asarray(hf[name]), heads, rotary_dim)

    def qk_norm(name):
        return unpermute_proj_rows(1.0 + np.asarray(hf[name], dtype=np.float32), 1, rotary_dim)

    q_proj = qk_rows("q_proj.weight", num_heads)
    q_proj = q_proj.reshape(num_heads, head_dim, -1)[order].reshape(q_proj.shape)
    o_proj = np.asarray(hf["o_proj.weight"])
    o_proj = o_proj.reshape(-1, num_heads, head_dim)[:, order].reshape(o_proj.shape)
    k_proj = qk_rows("k_proj.weight", config.num_key_value_heads)
    return {
        "q_proj.weight": q_proj,
        "kv_proj.weight": np.concatenate([k_proj, np.asarray(hf["v_proj.weight"])], axis=0),
        "o_proj.weight": o_proj,
        "q_norm.weight": qk_norm("q_norm.weight"),
        "k_norm.weight": qk_norm("k_norm.weight"),
    }


class MiniMaxM3Attention(Qwen3Attention):
    """Attention of one MiniMax-M3.1 layer, for sequences of up to 2,048 tokens.

    Qwen3Attention on weights in the layout of :func:`weights_from_hf`. Inputs must not be longer than
    ``max_position_embeddings`` tokens.

    Under tensor parallelism ``q_proj`` is split by output rows and ``o_proj`` by input columns, so each device takes
    ``num_attention_heads / tp`` query heads in :func:`query_head_order`. Every device computes every KV head: the K|V
    projection and the QK-norms are copied on each device, and their gradients are partial sums across the ``tp`` axis
    (:func:`ttml.parallel.mark_partial`) until :func:`ttml.sync_gradients` adds them up, so a run calls it every step.
    ``q_proj``'s rows and ``o_proj``'s columns are declared as one fused segment per KV head, with or without TP, so
    ``ttml.distributed_checkpointing`` stores them in HF head order and loads them onto any TP size or none;
    ``ttml.checkpointing`` does not read the declaration and loads them correctly only onto the TP size they were
    saved from. LoRA adapters on them (``ttml.modules.LoraModel``) are split and declared the same way.

    Args:
        config: A ``MiniMaxM3Config``. Its ``tp_strategy``, ``TENSOR`` or ``TENSOR_SEQUENCE``, splits the layer across
            the mesh's ``tp`` axis, whose size must divide the query heads per KV head (16 for M3.1).
        layer_idx: The layer's index, used by the KV cache.
        rope_params: ``ttml.common.utils.build_rope_params_from_config(config, config.head_dim)``, shared by all
            layers.

    Raises:
        NotImplementedError: ``max_position_embeddings`` is above 2,048.
        ValueError: ``rope_params`` don't match ``config`` (their length, rotary_dim, theta or RoPE scaling differ), or
            the ``tp`` size doesn't divide the query heads per KV head.
    """

    def __init__(self, config, layer_idx: int, rope_params: ttml.ops.rope.RotaryEmbeddingParams) -> None:
        dense_tokens = config.sparse_topk_blocks * config.sparse_block_size
        if config.max_position_embeddings > dense_tokens:
            raise NotImplementedError(
                f"max_position_embeddings {config.max_position_embeddings} is above {dense_tokens}: M3.1's sparse "
                "attention drops key blocks past sparse_topk_blocks * sparse_block_size tokens, and this layer "
                "computes causal attention over all of them"
            )
        tables = (
            rope_params.sequence_length,
            rope_params.head_dim,
            rope_params.rotary_dim,
            rope_params.theta,
            rope_params.rope_scaling_params.scaling_factor,
        )
        # build_rope_params keeps theta as an fp32 value. M3.1 doesn't scale RoPE, which is scaling_factor 1.
        wanted = (
            config.max_position_embeddings,
            config.head_dim,
            config.rotary_dim,
            float(np.float32(config.rope_theta)),
            1.0,
        )
        if tables != wanted:
            raise ValueError(
                f"rope_params have (positions, head_dim, rotary_dim, theta, scaling_factor) = {tables}, the config "
                f"needs {wanted}: build them with build_rope_params_from_config(config, config.head_dim)"
            )
        tp_size = _tp_size(config)
        _query_heads_per_device(config.num_attention_heads, config.num_key_value_heads, tp_size)
        super().__init__(config, layer_idx, rope_params)
        self.tp_strategy = config.tp_strategy
        if self.tp_strategy.tensor_parallel:
            self.num_heads //= tp_size  # this device's query heads; it keeps every KV head
            for copied in (self.kv_proj, self.q_norm, self.k_norm):
                mark_partial(copied, "tp")

    def _projections(self, config, q_out: int, kv_out: int):
        bias, init, zeros = config.attention_bias, ttml.init.normal(0.0, 0.02), ttml.init.zeros()
        # q_proj's rows and o_proj's columns are one segment per KV head, named for the KV head whose query heads it
        # holds. Both configs declare them: their canonical order is HF's, so a checkpoint of either loads into the other.
        rows_per_kv_head = q_out // config.num_key_value_heads
        per_kv_head = tuple((f"kv_head{i}", rows_per_kv_head) for i in range(config.num_key_value_heads))
        if not config.tp_strategy.tensor_parallel:
            # Qwen3Attention's three layers, in its order, with q_proj's segments declared.
            q_proj = LinearLayer(
                self.hidden_size, q_out, bias, weight_init=init, bias_init=zeros, fused_segments=per_kv_head
            )
            kv_proj = LinearLayer(self.hidden_size, 2 * kv_out, bias, weight_init=init, bias_init=zeros)
            o_proj = LinearLayer(q_out, self.hidden_size, bias, weight_init=init, bias_init=zeros)
        else:
            # Each device's rows of q_proj (and columns of o_proj) hold a piece of every KV head's query heads.
            # forward() runs the input through replicate_for_tp once for q_proj and kv_proj, so one all-reduce sums
            # the input gradients of both; a broadcast per projection would cost one more.
            q_proj = ColumnParallelLinear(
                self.hidden_size,
                q_out,
                bias,
                weight_init=init,
                bias_init=zeros,
                fused_segments=per_kv_head,
                replicate_input=False,
            )
            kv_proj = LinearLayer(self.hidden_size, 2 * kv_out, bias, weight_init=init, bias_init=zeros)
            o_proj = RowParallelLinear(
                q_out,
                self.hidden_size,
                bias,
                weight_init=init,
                bias_init=zeros,
                sequence_parallel=config.tp_strategy.sequence_parallel,
            )
        o_proj.weight.checkpoint_layout = {"fused": (3, per_kv_head)}
        return q_proj, kv_proj, o_proj

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        past_key_values=None,
        position_offset: int = 0,
        rope_positions=None,
    ):
        """Qwen3Attention's forward; under tensor parallelism on ``hidden_states`` made whole on every device first.

        ``hidden_states`` is ``[B, 1, S, hidden_size]``: replicated across the ``tp`` axis, or split along the sequence
        under ``TENSOR_SEQUENCE``, and the output is laid out the same way. ``rope_positions`` covers the whole
        sequence, ``[B, S]``, under ``TENSOR_SEQUENCE`` too.
        """
        if self.tp_strategy.tensor_parallel:
            hidden_states = replicate_for_tp(
                hidden_states, self.q_proj.cluster_axis, self.tp_strategy.sequence_parallel
            )
        return super().forward(hidden_states, attention_mask, past_key_values, position_offset, rope_positions)
