# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""KV cache tensors (DESIGN.md "KV cache"): allocation, and host packing / unpacking for tests."""

from __future__ import annotations

import torch

from . import layout as L

_zeros = {}  # the last host tensor of zeros, one per pool size


def pack(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """k, v [blocks, 128 tokens, 128 dims] of one KV head -> [blocks, 32 tiles, 32, 32]"""
    t = lambda x: x.reshape(-1, 4, 32, 4, 32)  # noqa: E731  [block, j, token, d, dim]
    return torch.cat([t(k).permute(0, 3, 1, 2, 4).reshape(-1, 16, 32, 32), t(v).permute(0, 1, 3, 2, 4).reshape(-1, 16, 32, 32)], 1)


def unpack(b: torch.Tensor) -> tuple:
    k, v = b[:, :16].reshape(-1, 4, 4, 32, 32), b[:, 16:].reshape(-1, 4, 4, 32, 32)
    return k.permute(0, 2, 3, 1, 4).reshape(-1, 128, 128), v.permute(0, 1, 3, 2, 4).reshape(-1, 128, 128)


def allocate(mesh, blocks: int, data: torch.Tensor | None = None):
    """one layer's cache of `blocks` physical blocks (a multiple of 8). data [2 KV heads, blocks, 32, 32, 32] or None: zeros"""
    import ttnn

    assert blocks % L.BANKS == 0
    rows = blocks // L.BANKS * L.BLOCK_TILES
    if data is None:
        # Zeroed once: the decode mask multiplies exp(score) by 0, so even tokens never written must have finite scores. Keys the
        # model wrote are normalized (|score| <= 43.8), but random bits can give inf * 0
        t = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows * 32, 256]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh, L.dram_mem(rows))
        if rows not in _zeros:
            _zeros.clear()
            _zeros[rows] = ttnn.from_torch(torch.zeros(1, 1, rows * 32, 256), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
                                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(_zeros[rows], t)
        return t
    x = data.reshape(L.KV_HEADS, blocks // L.BANKS, L.BANKS, L.BLOCK_TILES, 32, 32).permute(0, 1, 3, 4, 2, 5)
    x = x.reshape(L.KV_HEADS, 1, rows * 32, 256).repeat_interleave(L.CHIPS // L.KV_HEADS, 0)
    return ttnn.from_torch(x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=L.dram_mem(rows),
                           mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip


def read(t) -> torch.Tensor:
    """[4 chips, blocks, 32, 32, 32]"""
    import ttnn

    x = torch.stack([ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)]).reshape(L.CHIPS, -1, L.BLOCK_TILES, 32, L.BANKS, 32)
    return x.permute(0, 1, 4, 2, 3, 5).reshape(L.CHIPS, -1, L.BLOCK_TILES, 32, 32)
