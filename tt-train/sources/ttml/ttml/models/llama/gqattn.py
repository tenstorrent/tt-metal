# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Grouped-query attention layer for Llama."""

from __future__ import annotations

from typing import Callable, Optional

import ttnn
import ttml
from ttml._mesh import context_parallel_axis
from ttml.common.utils import scaled_dot_product_attention_auto
from ttml.modules import AbstractModuleBase, LinearLayer, ColumnParallelLinear, RowParallelLinear, RunMode

from ttml.parallel import TPStrategy

# The fused QKV projection's segments in row order, the order heads_creation reads them in. The layer's
# fused_segments declaration and the HF loader take the order from here, and
# tt-train/tests/python/test_fused_projections.py checks the declaration against heads_creation.
QKV_SEGMENTS = ("q", "k", "v")


def qkv_segments(num_heads: int, num_kv_heads: int, head_dim: int) -> tuple[tuple[str, int], ...]:
    """The fused QKV projection's named segments, ``(name, rows)`` in ``QKV_SEGMENTS`` order: ``num_heads`` query
    heads, then ``num_kv_heads`` key and value heads, of ``head_dim`` rows each. The layer declares them, and the HF
    loader and export spec cut the projection by them."""
    heads = {"q": num_heads, "k": num_kv_heads, "v": num_kv_heads}
    return tuple((name, heads[name] * head_dim) for name in QKV_SEGMENTS)


class GroupedQueryAttention(AbstractModuleBase):
    """Grouped-query attention (GQA) with optional tensor-parallel linear layers.

    Under tensor parallelism the fused QKV projection uses ``ColumnParallelLinear``
    (output features sharded) with ``gather_output=False``, and the output projection
    uses ``RowParallelLinear``, which takes the heads sharded as they are. This avoids
    redundant communication between the two matmuls.

    ``use_composite_sdpa`` selects ``scaled_dot_product_attention_composite`` for the
    forward without a KV cache; it also accepts non-broadcast masks such as ``(B, 1, S, S)``.
    The KV-cache forward picks the fused SDPA for a ``[1, 1, S, S]`` mask and the composite otherwise.
    When the parallelism context has CP at construction, the forward without a KV cache runs ``ring_attention_sdpa``
    over the context-parallel axis, as the RoPE tables built then hold the CP positions.
    """

    def __init__(
        self,
        embedding_size: int,
        num_heads: int,
        num_groups: int,
        dropout: float,
        rope_params: ttml.ops.rope.RotaryEmbeddingParams,
        bias_linears: bool = False,
        tp_strategy: TPStrategy = TPStrategy.NONE,
        out_proj_init: Optional[Callable] = None,
        use_composite_sdpa: bool = False,
    ) -> None:
        super().__init__()

        if embedding_size % num_heads != 0:
            raise ValueError(
                "Embedding size must be divisible by the number of attention heads. "
                f"Provided embedding_size={embedding_size}, num_heads={num_heads}"
            )

        use_tp = tp_strategy.tensor_parallel
        sequence_parallel = tp_strategy.sequence_parallel

        self.embedding_size = embedding_size
        self.dropout_prob = dropout
        self.rope_params = rope_params
        if context_parallel_axis() is not None:
            if use_composite_sdpa:
                raise ValueError("use_composite_sdpa is not supported under context parallelism")
            self.sdpa_op = ttml.ops.distributed.ring_attention_sdpa
        elif use_composite_sdpa:
            self.sdpa_op = ttml.ops.attention.scaled_dot_product_attention_composite
        else:
            self.sdpa_op = ttml.ops.attention.scaled_dot_product_attention

        head_dim = embedding_size // num_heads
        # Fused Q+K+V: on one device the rows are [Q | K | V]. Under TP, device d takes a contiguous
        # slice and reads it as [Q_d | K_d | V_d], so the full weight is
        # [Q_0 | K_0 | V_0 | Q_1 | K_1 | V_1 | ...] and its row order changes with the TP size.
        # ttml.checkpointing re-shards it without knowing this order
        # (https://github.com/tenstorrent/tt-metal/issues/60900); ttml.distributed_checkpointing knows it from the
        # fused_segments declared on both paths below.
        segments = qkv_segments(num_heads, num_groups, head_dim)
        qkv_dim = (num_heads + 2 * num_groups) * head_dim  # == embedding_size + 2 * num_groups * head_dim

        # Head/group counts stored here are LOCAL (per-device) so that splitting
        # in heads_creation matches the sharded activation width.
        if use_tp:
            tp_size = ttml.mesh().axis_size("tp")
            if num_heads % tp_size != 0:
                raise ValueError(f"num_heads ({num_heads}) must be divisible by the tensor-parallel size ({tp_size})")
            if num_groups % tp_size != 0:
                raise ValueError(f"num_groups ({num_groups}) must be divisible by the tensor-parallel size ({tp_size})")
            self.num_heads = num_heads // tp_size
            self.num_groups = num_groups // tp_size
        else:
            self.num_heads = num_heads
            self.num_groups = num_groups

        if use_tp:
            self.qkv_linear = ColumnParallelLinear(
                embedding_size,
                qkv_dim,
                has_bias=bias_linears,
                bias_init=ttml.init.zeros(),
                gather_output=False,
                sequence_parallel=sequence_parallel,
                axis_name="tp",
                fused_segments=segments,
            )
            self.out_linear = RowParallelLinear(
                embedding_size,
                embedding_size,
                has_bias=bias_linears,
                weight_init=out_proj_init,
                bias_init=ttml.init.zeros(),
                sequence_parallel=sequence_parallel,
                axis_name="tp",
            )
        else:
            self.qkv_linear = LinearLayer(
                embedding_size,
                qkv_dim,
                bias_linears,
                bias_init=ttml.init.zeros(),
                fused_segments=segments,
            )
            self.out_linear = LinearLayer(
                embedding_size,
                embedding_size,
                bias_linears,
                weight_init=out_proj_init,
                bias_init=ttml.init.zeros(),
            )

    def forward_no_kv(
        self,
        input: ttml.autograd.Tensor,
        mask: ttml.autograd.Tensor,
        rope_positions: Optional[ttml.ops.rope.RotaryEmbeddingPositions] = None,
    ) -> ttml.autograd.Tensor:
        qkv = self.qkv_linear(input)

        q_heads, k_heads, v_heads = ttml.ops.multi_head_utils.heads_creation(qkv, self.num_heads, self.num_groups)

        token_pos = 0 if rope_positions is None else rope_positions

        q_heads = ttml.ops.rope.rope(q_heads, self.rope_params, token_pos)
        k_heads = ttml.ops.rope.rope(k_heads, self.rope_params, token_pos)

        attention = self.sdpa_op(q_heads, k_heads, v_heads, mask)
        attention = ttml.ops.multi_head_utils.heads_fusion(attention)

        out = self.out_linear(attention)

        if self.get_run_mode() == RunMode.TRAIN and self.dropout_prob > 0.0:
            out = ttml.ops.dropout.dropout(out, self.dropout_prob)

        return out

    def forward_kv(
        self,
        input: ttml.autograd.Tensor,
        mask: ttml.autograd.Tensor,
        kv_cache: ttml.models.KvCache,
        layer_idx: int,
        new_tokens: int,
        rope_positions: Optional[ttml.ops.rope.RotaryEmbeddingPositions] = None,
    ) -> ttml.autograd.Tensor:
        qkv = self.qkv_linear(input)

        q_heads, k_heads, v_heads = ttml.ops.multi_head_utils.heads_creation(qkv, self.num_heads, self.num_groups)

        token_pos = kv_cache.get_cache_position() if rope_positions is None else rope_positions

        q_heads = ttml.ops.rope.rope(q_heads, self.rope_params, token_pos)
        k_heads = ttml.ops.rope.rope(k_heads, self.rope_params, token_pos)

        kv_cache.update(layer_idx, k_heads.get_value(), v_heads.get_value(), new_tokens)

        k_cache = kv_cache.get_k_cache(layer_idx)
        v_cache = kv_cache.get_v_cache(layer_idx)

        token_end = [
            k_cache.shape[0],
            k_cache.shape[1],
            mask.shape()[-1],
            k_cache.shape[3],
        ]

        step = [1, 1, 1, 1]
        k_cache_slice = ttnn.slice(k_cache, [0, 0, 0, 0], token_end, step)
        v_cache_slice = ttnn.slice(v_cache, [0, 0, 0, 0], token_end, step)

        k_cache_to_process = ttml.autograd.create_tensor(k_cache_slice)
        v_cache_to_process = ttml.autograd.create_tensor(v_cache_slice)

        attention = scaled_dot_product_attention_auto(q_heads, k_cache_to_process, v_cache_to_process, mask)
        attention = ttml.ops.multi_head_utils.heads_fusion(attention)

        out = self.out_linear(attention)

        if self.get_run_mode() == RunMode.TRAIN and self.dropout_prob > 0.0:
            out = ttml.ops.dropout.dropout(out, self.dropout_prob)

        return out

    def forward(
        self,
        input: ttml.autograd.Tensor,
        mask: ttml.autograd.Tensor,
        kv_cache: Optional[ttml.models.KvCache] = None,
        layer_idx: Optional[int] = None,
        new_tokens: Optional[int] = None,
        rope_positions: Optional[ttml.ops.rope.RotaryEmbeddingPositions] = None,
    ) -> ttml.autograd.Tensor:
        if kv_cache is None:
            return self.forward_no_kv(input, mask, rope_positions)
        if layer_idx is None or new_tokens is None:
            raise ValueError("forward with kv_cache requires layer_idx and new_tokens to be set")
        return self.forward_kv(input, mask, kv_cache, layer_idx, new_tokens, rope_positions)
