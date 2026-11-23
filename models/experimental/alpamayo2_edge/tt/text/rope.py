# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Rotary tables for ``ttnn.experimental.rotary_embedding_hf``, which rotates in the HF
half-split layout, so the checkpoint's q and k projections are used unpermuted."""

import torch

import ttnn
from models.experimental.alpamayo2_edge.reference.text import mrope_cos_sin
from models.experimental.alpamayo2_edge.tt.model_config import TILE
from models.experimental.alpamayo2_edge.tt.text.model_config import decode_heads_memory_config


def prefill_cos_sin(config, position_ids: torch.Tensor, rows: int, device) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """M-RoPE ``cos``, ``sin`` ``[1, 1, rows, head_dim]`` in DRAM for prompt positions ``[3, prompt_len]``;
    the padding rows rotate by angle zero."""
    cos, sin = mrope_cos_sin(config, position_ids)
    pad = rows - cos.shape[0]
    cos = torch.nn.functional.pad(cos, (0, 0, 0, pad), value=1.0)
    sin = torch.nn.functional.pad(sin, (0, 0, 0, pad))

    def upload(t):
        return ttnn.from_torch(
            t[None, None],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    return upload(cos), upload(sin)


class DecodeRope:
    """``cos``, ``sin`` of one decoded token, looked up on device by its rotary position.

    Decoded tokens are text, whose three M-RoPE positions are equal, so one row of a plain
    1D table serves them.
    """

    def __init__(self, config, max_position: int, device):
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

    def position_tensor(self, position: int, device) -> ttnn.Tensor:
        """The rotary position, repeated over the token's tile row, for ``cos_sin``."""
        return ttnn.from_torch(
            torch.full((1, TILE), position, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
        )

    def cos_sin(self, position: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """``cos``, ``sin`` ``[1, 1, TILE, head_dim]`` sharded like the decode heads."""

        def lookup(table):
            rows = ttnn.embedding(position, table, layout=ttnn.TILE_LAYOUT)
            rows = ttnn.reshape(rows, (1, 1, TILE, self.head_dim))
            return ttnn.to_memory_config(rows, decode_heads_memory_config(self.head_dim))

        return lookup(self.cos_table), lookup(self.sin_table)
