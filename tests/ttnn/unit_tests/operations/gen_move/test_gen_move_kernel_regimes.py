# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Verifier-added kernel test for gen_move: the memmove kernel at pinned (src, dst).

The top-down best-fit allocator never produces d < 0, so the golden suite and the
acceptance test only ever exercise the descending (d > 0) branch. This test drives the
op's own cached program directly inside one scratch BLOCK_SHARDED tensor Y (16 tiles per
core) with src / dst chosen by hand, covering:
  - overlap from below (d < 0, ascending branch), several |d|
  - overlap from above with many chunks (|d| = one tile -> 8 serialized chunks)
  - disjoint both ways
  - the INFLIGHT_DEPTH hazard-chain knob m in {1, 2, 4} (trid-pipelined sub-chunks, Refinement 1)
  - the NUM_MOVERS knob in {1, 2} (NCRISC/NoC0 + BRISC/NoC1, residue-mod-|d| split, Refinement 1)
  - the MAX_CHUNK_BYTES block knob below |d| (multi-chunk disjoint, no inter-chunk barrier;
    sub-tile chunks), which Phase 0 never turns.

The move covers S = 8 tiles (8704 B, the production shard) inside each core's 17408-B
shard of Y; offsets are whole tiles so decoded bfloat8_b values compare bit-exactly per tile.
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_move.gen_move_program_descriptor import build_program_for

TILE_BYTES = 1088  # bfloat8_b
S_TILES = 8  # production shard: 8 tiles
Y_TILES = 16  # scratch shard: 16 tiles (512 x 32)
GRID = (8, 8)
Y_SHAPE = (1, 1, GRID[1] * Y_TILES * 32, GRID[0] * 32)


def _grid():
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GRID[0] - 1, GRID[1] - 1))})


def _shard_tiles(t):
    """(1,1,H,W) torch -> [gy][gx] list of (Y_TILES, 32, 32) per-core tile stacks."""
    t2 = t.reshape(Y_SHAPE[2], Y_SHAPE[3])
    out = []
    for gy in range(GRID[1]):
        row = []
        for gx in range(GRID[0]):
            blk = t2[gy * Y_TILES * 32 : (gy + 1) * Y_TILES * 32, gx * 32 : (gx + 1) * 32]
            row.append(blk.reshape(Y_TILES, 32, 32))
        out.append(row)
    return out


def _bits(t):
    return t.to(torch.float32).contiguous().view(torch.int32)


@pytest.mark.parametrize(
    "src_tile,dst_tile,max_chunk",
    [
        (4, 0, None),  # d = -4352: overlap from below (the mirror of the production case)
        (1, 0, None),  # d = -1088: overlap from below, 8 chunks, 8 barriers
        (7, 0, None),  # d = -7616: overlap from below, chunk = |d|, 2 chunks (remainder chunk)
        (0, 1, None),  # d = +1088: overlap from above, 8 chunks
        (0, 3, None),  # d = +3264: overlap from above, remainder chunk first in descending order
        (8, 0, None),  # d = -8704: disjoint below
        (0, 8, None),  # d = +8704: disjoint above
        (8, 0, TILE_BYTES),  # disjoint, knob = 1 tile: 8 chunks in flight, no inter-chunk barrier
        (0, 4, TILE_BYTES // 2),  # overlap above, knob (544 B) < |d|: sub-tile chunks
        (4, 0, 2 * TILE_BYTES),  # overlap below, knob (2176 B) < |d| (4352 B)
    ],
)
@pytest.mark.parametrize("depth", [1, 2, 4])
@pytest.mark.parametrize("movers", [1, 2])
def test_gen_move_kernel_pinned_addresses(device, src_tile, dst_tile, max_chunk, depth, movers):
    torch.manual_seed(1000 + 17 * src_tile + dst_tile)
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_grid(), [Y_TILES * 32, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    y = ttnn.from_torch(
        torch.randn(Y_SHAPE).to(torch.bfloat16),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mc,
    )
    try:
        assert y.buffer_page_size() == TILE_BYTES
        before = _shard_tiles(ttnn.to_torch(y))
        base = y.buffer_address()
        program = build_program_for(S_TILES * TILE_BYTES, _grid(), max_chunk, depth, movers)
        ttnn.generic_op([y], program.descriptor(base + src_tile * TILE_BYTES, base + dst_tile * TILE_BYTES))
        after = _shard_tiles(ttnn.to_torch(y))
        for gy in range(GRID[1]):
            for gx in range(GRID[0]):
                exp = before[gy][gx].clone()
                exp[dst_tile : dst_tile + S_TILES] = before[gy][gx][src_tile : src_tile + S_TILES]
                bad = _bits(after[gy][gx]) != _bits(exp)
                assert not bool(bad.any()), (
                    f"core ({gx},{gy}): {int(bad.sum())} elements differ; bad tiles "
                    f"{sorted(set(int(i) for i in bad.nonzero()[:, 0]))} "
                    f"(src tile {src_tile}, dst tile {dst_tile}, max_chunk {max_chunk}, depth {depth}, movers {movers})"
                )
    finally:
        ttnn.deallocate(y)
