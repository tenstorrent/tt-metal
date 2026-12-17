# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Rotary tables for ``ttnn.experimental.rotary_embedding_llama``, which rotates adjacent pairs of a head's
dims; the HF checkpoint rotates dim ``i`` with dim ``i + head_dim / 2``. The q and k projections' output
columns, and so the cached keys, are put in pair order (``to_pair_order``), and so are the tables. Attention
scores are dot products of a query and a key in the same order, so they are unchanged."""

import torch

import ttnn
from models.experimental.alpamayo2_edge.common.config import TextConfig
from models.experimental.alpamayo2_edge.common.rope import mrope_cos_sin
from models.experimental.alpamayo2_edge.tt.model_config import TILE
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_ROWS,
    decode_heads_memory_config,
    prefill_chunk_spans,
)


def pair_order(head_dim: int) -> torch.Tensor:
    """The HF dims of a head in pair order: dim ``2i`` is HF dim ``i`` and ``2i + 1`` is HF dim ``i + head_dim / 2``."""
    half = torch.arange(head_dim // 2)
    return torch.stack([half, half + head_dim // 2], dim=-1).flatten()


def to_pair_order(t: torch.Tensor, head_dim: int) -> torch.Tensor:
    """``t`` with every head of its last dim, whole heads of ``head_dim``, in pair order."""
    return t.unflatten(-1, (-1, head_dim))[..., pair_order(head_dim)].flatten(-2)


def from_pair_order(t: torch.Tensor, head_dim: int) -> torch.Tensor:
    return t.unflatten(-1, (-1, head_dim))[..., pair_order(head_dim).argsort()].flatten(-2)


def transformation_matrix(device, memory_config=ttnn.DRAM_MEMORY_CONFIG) -> ttnn.Tensor:
    """``[1, 1, TILE, TILE]``: a tile row times it is the rotation's other term in pair order, each pair
    ``(x_2i, x_2i+1)`` becoming ``(-x_2i+1, x_2i)``."""
    m = torch.zeros(1, 1, TILE, TILE)
    m[..., torch.arange(0, TILE, 2), torch.arange(1, TILE, 2)] = 1
    m[..., torch.arange(1, TILE, 2), torch.arange(0, TILE, 2)] = -1
    return ttnn.from_torch(m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def mrope_pair_tables(config, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``mrope_cos_sin`` in pair order."""
    return tuple(to_pair_order(t, config.head_dim) for t in mrope_cos_sin(config, position_ids))


def host_prefill_tables(
    config, position_ids: torch.Tensor, rows: int, chunk_rows: int
) -> tuple[list[ttnn.Tensor], list[ttnn.Tensor]]:
    """Each chunk's ``cos`` and each chunk's ``sin`` ``[1, 1, chunk rows, head_dim]`` of a ``rows``-row
    prefill of prompt positions ``[3, prompt_len]``, on host; the padding rows rotate by angle zero."""
    cos, sin = mrope_pair_tables(config, position_ids)
    pad = rows - cos.shape[0]
    cos = torch.nn.functional.pad(cos, (0, 0, 0, pad), value=1.0)
    sin = torch.nn.functional.pad(sin, (0, 0, 0, pad))

    def tiles(t, start, n):
        return ttnn.from_torch(t[None, None, start : start + n], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    spans = prefill_chunk_spans(rows, chunk_rows)
    return [tiles(cos, *span) for span in spans], [tiles(sin, *span) for span in spans]


class TtDecodeRope:
    """``cos``, ``sin`` of decoded tokens and of the expert's action tokens, looked up on device by
    their rotary positions below ``max_position``.

    Both are text positions, equal on the three M-RoPE axes, so one row of a plain 1D table serves
    each token.
    """

    def __init__(self, device, config: TextConfig, max_position: int):
        positions = torch.arange(max_position).expand(3, -1)
        cos, sin = mrope_pair_tables(config, positions)
        self.head_dim = config.head_dim
        self.max_position = max_position

        def upload(t):
            return ttnn.from_torch(
                t[None, None],
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.cos_table = upload(cos)
        self.sin_table = upload(sin)
        # The decode rotary reads it from the token's core.
        self.decode_trans_mat = transformation_matrix(device, decode_heads_memory_config(TILE))

    @staticmethod
    def host_position(position: int) -> ttnn.Tensor:
        """A rotary position as ``decode_tables`` reads it, on host: repeated over the token's padded rows."""
        return ttnn.from_torch(torch.full((1, DECODE_ROWS), position, dtype=torch.int32), dtype=ttnn.uint32)

    def rows(self, positions: ttnn.Tensor, memory_config=None) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """``cos``, ``sin`` ``[1, 1, n, head_dim]`` of uint32 ``positions`` ``[1, n]``, interleaved."""

        def lookup(table):
            rows = ttnn.embedding(positions, table, layout=ttnn.TILE_LAYOUT, memory_config=memory_config)
            return ttnn.reshape(rows, (1, 1, positions.shape[-1], self.head_dim))

        return lookup(self.cos_table), lookup(self.sin_table)

    def decode_tables(self, position: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """``cos``, ``sin`` ``[1, 1, DECODE_ROWS, head_dim]`` of ``host_position``'s layout, sharded like the
        decode heads, and ``decode_trans_mat``."""
        sharded = []
        for rows in self.rows(position):
            sharded.append(ttnn.to_memory_config(rows, decode_heads_memory_config(self.head_dim)))
            ttnn.deallocate(rows)
        return (*sharded, self.decode_trans_mat)
