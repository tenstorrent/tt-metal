# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Rotary tables for ``ttnn.experimental.rotary_embedding_hf``, which rotates in the HF
half-split layout, so the checkpoint's q and k projections are used unpermuted."""

import torch

import ttnn
from models.experimental.alpamayo2_edge.common.config import TextConfig
from models.experimental.alpamayo2_edge.common.rope import mrope_cos_sin
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_ROWS,
    decode_heads_memory_config,
    prefill_chunk_spans,
)


def host_prefill_tables(
    config, position_ids: torch.Tensor, rows: int, chunk_rows: int
) -> tuple[list[ttnn.Tensor], list[ttnn.Tensor]]:
    """Each chunk's ``cos`` and each chunk's ``sin`` ``[1, 1, chunk rows, head_dim]`` of a ``rows``-row
    prefill of prompt positions ``[3, prompt_len]``, on host; the padding rows rotate by angle zero."""
    cos, sin = mrope_cos_sin(config, position_ids)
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
        cos, sin = mrope_cos_sin(config, positions)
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

    @staticmethod
    def host_position(position: int) -> ttnn.Tensor:
        """A rotary position as ``cos_sin`` reads it, on host: repeated over the token's padded rows."""
        return ttnn.from_torch(torch.full((1, DECODE_ROWS), position, dtype=torch.int32), dtype=ttnn.uint32)

    def rows(self, positions: ttnn.Tensor, memory_config=None) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """``cos``, ``sin`` ``[1, 1, n, head_dim]`` of uint32 ``positions`` ``[1, n]``, interleaved."""

        def lookup(table):
            rows = ttnn.embedding(positions, table, layout=ttnn.TILE_LAYOUT, memory_config=memory_config)
            return ttnn.reshape(rows, (1, 1, positions.shape[-1], self.head_dim))

        return lookup(self.cos_table), lookup(self.sin_table)

    def cos_sin(self, position: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """``cos``, ``sin`` ``[1, 1, DECODE_ROWS, head_dim]`` of ``host_position``'s layout, sharded like the
        decode heads."""
        sharded = []
        for rows in self.rows(position):
            sharded.append(ttnn.to_memory_config(rows, decode_heads_memory_config(self.head_dim)))
            ttnn.deallocate(rows)
        return tuple(sharded)
