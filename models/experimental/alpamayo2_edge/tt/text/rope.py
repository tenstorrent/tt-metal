# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Rotary tables for ``ttnn.experimental.rotary_embedding_hf``, which rotates in the HF
half-split layout, so the checkpoint's q and k projections are used unpermuted."""

from dataclasses import dataclass

import torch

import ttnn
from models.experimental.alpamayo2_edge.host.mrope import mrope_cos_sin
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_ROWS,
    PREFILL_CHUNK,
    PREFILL_INPUT_MEMORY_CONFIG,
    decode_heads_memory_config,
    prefill_chunk_starts,
)


@dataclass
class PrefillChunk:
    """Rows ``[start, start + rows)`` of a prefill, which are also their cache indices, and their
    M-RoPE ``cos``, ``sin`` ``[1, 1, rows, head_dim]``: the rotary op reads its table from row 0."""

    start: int
    rows: int
    cos: ttnn.Tensor
    sin: ttnn.Tensor

    def deallocate(self):
        ttnn.deallocate(self.cos)
        ttnn.deallocate(self.sin)


def host_prefill_tables(config, position_ids: torch.Tensor, rows: int) -> list[tuple[ttnn.Tensor, ttnn.Tensor]]:
    """Each chunk's ``cos``, ``sin`` of a ``rows``-row prefill of prompt positions ``[3, prompt_len]``, on
    host; the padding rows rotate by angle zero."""
    cos, sin = mrope_cos_sin(config, position_ids)
    pad = rows - cos.shape[0]
    cos = torch.nn.functional.pad(cos, (0, 0, 0, pad), value=1.0)
    sin = torch.nn.functional.pad(sin, (0, 0, 0, pad))

    def tiles(t):
        return ttnn.from_torch(t[None, None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    return [
        (tiles(cos[start : start + PREFILL_CHUNK]), tiles(sin[start : start + PREFILL_CHUNK]))
        for start in prefill_chunk_starts(rows)
    ]


def prefill_chunks(device, config, position_ids: torch.Tensor, rows: int) -> list[PrefillChunk]:
    """The chunks of a ``rows``-row prefill, with their rotary tables (``host_prefill_tables``) in DRAM."""
    chunks = []
    for start, (cos, sin) in zip(prefill_chunk_starts(rows), host_prefill_tables(config, position_ids, rows)):
        chunks.append(
            PrefillChunk(
                start,
                min(PREFILL_CHUNK, rows - start),
                ttnn.to_device(cos, device, memory_config=PREFILL_INPUT_MEMORY_CONFIG),
                ttnn.to_device(sin, device, memory_config=PREFILL_INPUT_MEMORY_CONFIG),
            )
        )
    return chunks


class TtDecodeRope:
    """``cos``, ``sin`` of one decoded token, looked up on device by its rotary position.

    Decoded tokens are text, whose three M-RoPE positions are equal, so one row of a plain
    1D table serves them.
    """

    def __init__(self, device, config, max_position: int):
        positions = torch.arange(max_position).expand(3, -1)
        cos, sin = mrope_cos_sin(config, positions)
        self.head_dim = config.head_dim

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

    def cos_sin(self, position: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """``cos``, ``sin`` ``[1, 1, DECODE_ROWS, head_dim]`` sharded like the decode heads."""

        def lookup(table):
            rows = ttnn.embedding(position, table, layout=ttnn.TILE_LAYOUT)
            rows = ttnn.reshape(rows, (1, 1, DECODE_ROWS, self.head_dim))
            return ttnn.to_memory_config(rows, decode_heads_memory_config(self.head_dim))

        return lookup(self.cos_table), lookup(self.sin_table)
