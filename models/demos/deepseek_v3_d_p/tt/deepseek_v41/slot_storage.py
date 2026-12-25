# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Private per-slot buffers. Only ServedCache's separate record sets are published."""

from functools import cached_property

import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import CHUNK_START_ALIGN
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import CHUNK, KV_HEAD, PAIR_LAYERS

from .window_transfer import WindowDispatch, WindowTransfer

DEPTH = CHUNK + 128
KV_ROW_BYTES = 320
STRIPE_ROWS = 32
SLAB_ROWS = 32 * STRIPE_ROWS


def history_stride(capacity):
    """Each chip owns one 32-pair stripe in every slab, including the last partial slab."""
    return (capacity + SLAB_ROWS - 1) // SLAB_ROWS * STRIPE_ROWS


def history_shard(mesh, slots, stride, width, dtype):
    """Rows or native key tiles striped across both mesh axes in row-major chip order."""
    shard = ttnn.zeros(
        (slots, 1, stride, width),
        dtype=dtype,
        device=mesh,
        layout=ttnn.TILE_LAYOUT if dtype == ttnn.bfloat8_b else ttnn.ROW_MAJOR_LAYOUT,
    )
    # A replicated allocation may describe the mesh with a single flat
    # axis. Both the distribution and its placements must use the 8x4 mesh.
    rows, cols = mesh.shape
    coords = [ttnn.MeshCoordinate([r, c]) for r in range(rows) for c in range(cols)]
    shard.update_tensor_topology(
        ttnn.TensorTopology(ttnn.MeshShape(rows, cols), [ttnn.PlacementShard(2), ttnn.PlacementShard(2)], coords)
    )
    return shard


def uint32_buffer(mesh, *shape):
    return ttnn.from_torch(
        torch.zeros(shape, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class SlotStorage:
    """Allocate once in stage construction order, before warmup and capture."""

    def __init__(self, mesh, slots, max_seq_len):
        if slots < 1 or max_seq_len < CHUNK or max_seq_len % CHUNK_START_ALIGN:
            raise ValueError("Invalid slot count or history capacity")
        self.mesh, self.slots, self.max_seq_len = mesh, slots, max_seq_len
        self._rings = {}
        self._histories = {}

    @cached_property
    def window_transfer(self):
        return WindowTransfer(self.mesh)

    @cached_property
    def tokens(self):
        return uint32_buffer(self.mesh, self.slots, self.max_seq_len // CHUNK_START_ALIGN, CHUNK_START_ALIGN)

    @cached_property
    def committed(self):
        return uint32_buffer(self.mesh, self.slots, 16)

    @cached_property
    def window_dispatch(self):
        return WindowDispatch(self)

    def ring(self, layer):
        if not 0 <= layer < KV_HEAD:
            raise ValueError("Expected an encoder window")
        if layer not in self._rings:
            self._rings[layer] = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, self.slots * DEPTH, 512]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                self.mesh,
                ttnn.DRAM_MEMORY_CONFIG,
            )
        return self._rings[layer]

    def history(self, layer):
        if layer not in PAIR_LAYERS or self.max_seq_len % 512:
            raise ValueError("Expected a pair history owner with a multiple of 512 token positions")
        if layer not in self._histories:
            stride = history_stride(self.max_seq_len // 2)
            self._histories[layer] = (
                history_shard(self.mesh, self.slots, stride, KV_ROW_BYTES, ttnn.uint8),
                history_shard(self.mesh, self.slots, stride, 128, ttnn.bfloat8_b),
            )
        return self._histories[layer]
