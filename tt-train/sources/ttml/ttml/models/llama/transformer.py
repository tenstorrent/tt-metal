# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Llama transformer block."""

from __future__ import annotations

from typing import Callable, Optional

import ttnn
import ttml
from ttml.modules import AbstractModuleBase, Parameter, RunMode, LinearLayer, ColumnParallelLinear, RowParallelLinear

from .gqattn import GroupedQueryAttention
from ttml.parallel import TPStrategy, mark_partial

# The fused gate+up projection's segments in row order, the order swiglu_packed reads them in. The layer's
# fused_segments declaration and the HF loader take the order from here, and
# tt-train/tests/python/test_fused_projections.py checks the declaration against swiglu_packed.
GATE_UP_SEGMENTS = ("gate", "up")


def compute_swiglu_intermediate_size(hidden_size: int, multiple_of: int = 256) -> int:
    """Compute the default MLP intermediate size for Llama.

    Meta's Llama uses SwiGLU which has 3 matrices (w1, w2, w3) instead of 2 in a
    standard MLP. To match the parameter count of a conventional 4x MLP, the
    intermediate size is scaled to 2/3 of 4*hidden = 8/3*hidden, then rounded up
    to ``multiple_of`` for hardware alignment.
    """
    unrounded = (4 * hidden_size * 2) // 3
    return ((unrounded + multiple_of - 1) // multiple_of) * multiple_of


class RMSNormLayer(AbstractModuleBase):
    def __init__(
        self,
        features: int,
        epsilon: float = 1e-5,
        use_composite: bool = False,
    ) -> None:
        super().__init__()

        self.epsilon = epsilon
        self.use_composite = use_composite

        gamma_shape = (1, 1, 1, features)
        self.gamma = Parameter(ttml.init.ones()(gamma_shape))

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        """Forward pass of RMSNorm.

        Args:
            x: Input tensor

        Returns:
            Normalized output tensor
        """

        if self.use_composite:
            rmsnorm_op = ttml.ops.rmsnorm.rmsnorm_composite
        else:
            rmsnorm_op = ttml.ops.rmsnorm.rmsnorm

        return rmsnorm_op(x, self.gamma.tensor, self.epsilon)


class LlamaMLP(AbstractModuleBase):
    """Llama-style MLP (feed-forward) layer."""

    def __init__(
        self,
        embedding_size: int,
        intermediate_size: Optional[int] = None,
        dropout: float = 0.0,
        tp_strategy: TPStrategy = TPStrategy.NONE,
        down_proj_init: Optional[Callable] = None,
    ) -> None:
        super().__init__()

        use_tp = tp_strategy.tensor_parallel
        sequence_parallel = tp_strategy.sequence_parallel

        self.embedding_size = embedding_size
        self.dropout_prob = dropout

        if intermediate_size is None:
            intermediate_size = compute_swiglu_intermediate_size(embedding_size)

        # Fused gate+up: on one device the rows are [gate | up]. Under TP, device d takes a contiguous
        # slice and reads it as [gate_d | up_d], so the full weight is
        # [gate_0 | up_0 | gate_1 | up_1 | ...] and its row order changes with the TP size.
        # ttml.checkpointing re-shards it without knowing this order
        # (https://github.com/tenstorrent/tt-metal/issues/60900); ttml.distributed_checkpointing knows it from the
        # fused_segments declared on both paths below.
        gate_up_segments = tuple((name, intermediate_size) for name in GATE_UP_SEGMENTS)
        gate_up_size = 2 * intermediate_size

        # Each device's gate|up half is I/tp wide and must stay tile-aligned, or the packed
        # SwiGLU op's two halves straddle a tile boundary.
        tp_size = ttml.mesh().axis_size("tp") if use_tp else 1
        if intermediate_size % tp_size != 0:
            raise ValueError(
                f"intermediate_size ({intermediate_size}) must be divisible by the tensor-parallel size ({tp_size})"
            )
        if (intermediate_size // tp_size) % ttnn.TILE_SIZE != 0:
            raise ValueError(
                f"intermediate_size per device ({intermediate_size // tp_size}) must be a "
                f"multiple of {ttnn.TILE_SIZE} so the packed gate|up halves stay tile-aligned"
            )

        if use_tp:
            self.w_gate_up = ColumnParallelLinear(
                embedding_size,
                gate_up_size,
                has_bias=False,
                gather_output=False,
                sequence_parallel=sequence_parallel,
                axis_name="tp",
                fused_segments=gate_up_segments,
            )
            self.w2 = RowParallelLinear(
                intermediate_size,
                embedding_size,
                has_bias=False,
                weight_init=down_proj_init,
                sequence_parallel=sequence_parallel,
                axis_name="tp",
            )
        else:
            self.w_gate_up = LinearLayer(
                embedding_size,
                gate_up_size,
                False,
                fused_segments=gate_up_segments,
            )
            self.w2 = LinearLayer(
                intermediate_size,
                embedding_size,
                False,
                weight_init=down_proj_init,
            )

    def forward(self, input: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        """Forward pass of MLP.

        Args:
            x: Input tensor

        Returns:
            Output tensor after MLP
        """
        gu = self.w_gate_up(input)
        h = ttml.ops.swiglu_packed.swiglu_packed(gu)
        x = self.w2(h)

        if self.get_run_mode() == RunMode.TRAIN and self.dropout_prob > 0.0:
            x = ttml.ops.dropout.dropout(x, self.dropout_prob)

        return x


class LlamaBlock(AbstractModuleBase):
    """Pre-norm residual transformer block (attention + MLP)."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        rope_params: ttml.ops.rope.RotaryEmbeddingParams,
        attention_dropout: float = 0.0,
        mlp_dropout: float = 0.0,
        intermediate_size: Optional[int] = None,
        attention_bias: bool = False,
        rms_norm_eps: float = 1e-5,
        tp_strategy: TPStrategy = TPStrategy.NONE,
        out_proj_init: Optional[Callable] = None,
        down_proj_init: Optional[Callable] = None,
        use_composite_sdpa: bool = False,
    ) -> None:
        super().__init__()

        self.mlp = LlamaMLP(
            hidden_size,
            intermediate_size,
            mlp_dropout,
            tp_strategy=tp_strategy,
            down_proj_init=down_proj_init,
        )
        self.attention_norm = RMSNormLayer(hidden_size, rms_norm_eps)
        self.mlp_norm = RMSNormLayer(hidden_size, rms_norm_eps)
        if tp_strategy.sequence_parallel:
            # They normalize the sequence-sharded stream, so each sees only its rank's tokens.
            mark_partial(self.attention_norm, "tp")
            mark_partial(self.mlp_norm, "tp")
        self.attention = GroupedQueryAttention(
            embedding_size=hidden_size,
            num_heads=num_attention_heads,
            num_groups=num_key_value_heads,
            dropout=attention_dropout,
            rope_params=rope_params,
            bias_linears=attention_bias,
            tp_strategy=tp_strategy,
            out_proj_init=out_proj_init,
            use_composite_sdpa=use_composite_sdpa,
        )

    def forward(
        self,
        input: ttml.autograd.Tensor,
        mask: ttml.autograd.Tensor,
        kv_cache: Optional[ttml.models.KvCache] = None,
        layer_idx: Optional[int] = None,
        new_tokens: Optional[int] = None,
        rope_positions: Optional[ttml.ops.rope.RotaryEmbeddingPositions] = None,
    ) -> ttml.autograd.Tensor:
        residual = input
        h = self.attention_norm(input)
        h = self.attention(h, mask, kv_cache, layer_idx, new_tokens, rope_positions)
        h = ttml.ops.binary.add(h, residual)

        residual = h
        x = self.mlp_norm(h)
        x = self.mlp(x)
        x = ttml.ops.binary.add(x, residual)

        return x
