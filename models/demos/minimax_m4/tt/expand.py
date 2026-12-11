# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 indexer block -> token expansion on device (overheads #2 / PERF_GAPS P4).

The bring-up path (chunked._expand_chunk) reads the top-k block ids to host every layer, expands them with torch
(x16 + offset, causal clamp, sort of the [rows, 2048] token list) and uploads the token ids again: ~40 ms per layer per
2048-token chunk on a Galaxy host, about 70 % of the chunk wall (logs/prof/wall_C2048_*). This module does the same
on device with stock ttnn ops, so the chunk has no host round trip left in the indexer:

  1. sort the K block ids of each row ascending (fp32 values: block ids < 2^24 are exact; the 0xFFFFFFFF sentinel
     becomes ~4.29e9, still the largest, so sentinels go to the tail);
  2. tok = repeat_interleave(ids, 16) * 16 + (j % 16): with the ids ascending and distinct, the expanded list is
     ascending too, block by block;
  3. causal: tok > row position -> sentinel. Only the row's own (current) block has such tokens, and it is the
     largest valid id, so its masked tail lands right before the sentinel blocks: the sentinels stay a contiguous
     tail (what sparse_sdpa requires) and the result equals the host path's full sort bit for bit;
  4. sentinel = -1.0 -> int32 -1 -> uint32 0xFFFFFFFF.

`row_positions` (the per-chip row positions, fp32 [1,1,cl,1]) depends only on the chunk, so the runtime builds it
once per chunk and every layer reuses it. No program depends on the chunk start (it only changes tensor values).
"""

from __future__ import annotations

import torch

import ttnn


def row_positions(mesh, pos: torch.Tensor, sp_axis: int = 0):
    """[sp, cl] absolute row positions -> fp32 TILE [1,1,cl,1] per chip (SP-sharded)."""
    sp, cl = pos.shape
    dims = (0, None) if sp_axis == 0 else (None, 0)
    return ttnn.from_torch(
        pos.reshape(sp, 1, cl, 1).to(torch.float32),
        device=mesh,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh.shape, dims=dims),
    )


def token_offsets(mesh, k: int, block: int):
    """Replicated fp32 [1,1,1,k*block]: j % block (the offset of each expanded token inside its block)."""
    offs = (torch.arange(k * block) % block).to(torch.float32).reshape(1, 1, 1, -1)
    return ttnn.from_torch(
        offs,
        device=mesh,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def expand_blocks(block_ids, row_pos, offsets, block: int):
    """block_ids uint32 ROW_MAJOR [1,1,cl,K] (natural ids, 0xFFFFFFFF sentinels, distinct per row) -> uint32
    ROW_MAJOR [1,1,cl,K*block] token ids, ascending, causal (tok <= row position), sentinels a contiguous tail."""
    ids = ttnn.typecast(ttnn.to_layout(block_ids, ttnn.TILE_LAYOUT), ttnn.float32)
    ids, _ = ttnn.sort(ids, dim=-1, descending=False)
    tok = ttnn.add(ttnn.multiply(ttnn.repeat_interleave(ids, block, dim=3), float(block)), offsets)
    tok = ttnn.where(ttnn.le(tok, row_pos), tok, -1.0)
    tok = ttnn.typecast(ttnn.typecast(tok, ttnn.int32), ttnn.uint32)
    return ttnn.to_layout(tok, ttnn.ROW_MAJOR_LAYOUT)


# ----------------------------------------------------------------------------------------------- causal block mask
# Overheads #3: the bring-up path builds a [C, nb] additive mask on host for every layer of every chunk (chunk_mask:
# 354 ms per chunk at 128K / C5120) and uploads it. On device it is a compare of each row's own block `cur` against a
# block arange: blocks past cur -> -inf, block cur and block 0 -> +FORCED, the rest unchanged (= score + 0). The fp32
# difference d = b - cur is exact (ids < 2^24). The bucket's arange is a per-nb constant; `cur` is per chunk.

FORCED = 1.0e30


def block_row_consts(mesh, nb: int):
    """Replicated fp32 [1,1,1,nb] (b) and [1,1,1,nb] (FORCED at b = 0, else 0) for a bucket of nb blocks."""
    rep = ttnn.ReplicateTensorToMesh(mesh)
    b = torch.arange(nb, dtype=torch.float32).reshape(1, 1, 1, nb)
    z = torch.zeros(1, 1, 1, nb, dtype=torch.float32)
    z[..., 0] = FORCED
    up = lambda t: ttnn.from_torch(
        t,
        device=mesh,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,  # noqa: E731
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=rep,
    )
    return up(b), up(z)


def row_blocks(mesh, pos: torch.Tensor, block: int, sp_axis: int = 0):
    """[sp, cl] row positions -> fp32 TILE [1,1,cl,1] per chip: each row's own block (pos // block)."""
    return row_positions(mesh, torch.div(pos, block, rounding_mode="floor"), sp_axis)


def apply_block_mask(blocks, cur, barange, forced0):
    """blocks bf16 TILE [1,1,cl,nb] (natural order scores) -> masked scores, as blocks + chunk_mask(pos, nb)."""
    d = ttnn.subtract(barange, cur)  # [1,1,cl,nb] = b - cur (row A x column B broadcast)
    sel = ttnn.add(ttnn.multiply(ttnn.eqz(d), FORCED), forced0)
    x = ttnn.add(blocks, sel, dtype=ttnn.bfloat16)
    future = ttnn.typecast(ttnn.gtz(d), ttnn.bfloat16)  # 0/1 (where needs the condition in the operand dtype)
    return ttnn.where(future, float("-inf"), x)
