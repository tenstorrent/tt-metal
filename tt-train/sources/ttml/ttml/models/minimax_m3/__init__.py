# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-M3.1 model package.

So far only the attention layer, for sequences of up to 2,048 tokens: there M3.1's sparse attention keeps every key
block, so it is exactly causal attention.
"""

from __future__ import annotations

from dataclasses import dataclass

from ttml.parallel import TPStrategy

from .attention import MiniMaxM3Attention, query_head_order, weights_from_hf


@dataclass(frozen=True)
class MiniMaxM3Config:
    """The MiniMax-M3.1 fields the attention layer reads; the defaults are M3.1's.

    ``max_position_embeddings`` is the length of the RoPE tables, so the longest sequence a run uses, not the
    model's trained context. ``sparse_block_size`` and ``sparse_topk_blocks`` come from the checkpoint's
    ``sparse_attention_config``: up to their product, sparse attention keeps every key block. ``tp_strategy`` is how
    a run splits the layer across the mesh's ``tp`` axis.
    """

    hidden_size: int = 6144
    num_attention_heads: int = 64
    num_key_value_heads: int = 4
    head_dim: int = 128
    rotary_dim: int = 64
    rope_theta: float = 10_000_000.0
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 2048
    sparse_block_size: int = 128
    sparse_topk_blocks: int = 16
    tp_strategy: TPStrategy = TPStrategy.NONE

    @property
    def attention_bias(self) -> bool:
        """M3.1's attention projections have no bias."""
        return False


__all__ = [
    "MiniMaxM3Attention",
    "MiniMaxM3Config",
    "query_head_order",
    "weights_from_hf",
]
