# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host contract for chunks that start on any multiple of 128 (not just 5120).

The block-cyclic SP layout is unchanged: chip c owns global cl-token blocks c, c+sp, ... A chunk at a 128-aligned start
is rotated over those blocks. Three things must agree, and this test pins them to each other on CPU:
  * the positions the model uses for RoPE / masks (M4ChunkedAttention.chunk_positions -> rotated_chunk_positions),
  * where update_padded_kv_cache writes each chip's input row (local_cache_offset, ported from
    ttnn/.../update_padded_kv_cache/device/kernels/dataflow/cache_dataflow_helpers.hpp),
  * where the KV chunk table says a position lives (chip (p // cl) % sp, local row (p // (sp*cl)) * cl + p % cl).
Plus: pooled-key groups (4 rows) and pooled tile rows (32) never straddle the boundary chip's block jump, and the
prefix slab bucket covers the whole rotated chunk.
"""

from __future__ import annotations

import pytest

from models.demos.common.prefill.chunk_layout import rotated_chunk_positions
from models.demos.minimax_m4.tt import long_context as lc

SP, C = 8, 5120
CL = C // SP


def local_cache_offset(prefix: int, coordinate: int, factor: int, chunk: int) -> int:
    """Port of the kernel helper (cache_dataflow_helpers.hpp:21-26)."""
    slab = prefix // (factor * chunk)
    boundary = (prefix // chunk) % factor
    offset = prefix % chunk
    return slab * chunk + (chunk if coordinate < boundary else (offset if coordinate == boundary else 0))


def table_location(p: int) -> tuple[int, int]:
    return (p // CL) % SP, (p // (SP * CL)) * CL + p % CL


STARTS = [0, 128, 256, 640, 5120 - 128, 5120, 5952 - 64, 5120 + 128 * 7, 5120 * 3 + 128 * 39, 1_048_576 - 128]


@pytest.mark.parametrize("start", [s for s in STARTS if s % 128 == 0])
def test_positions_match_kernel_writes_and_table(start):
    pos = rotated_chunk_positions(start, SP, CL)
    assert sorted(p for row in pos for p in row) == list(range(start, start + C))  # a permutation of the chunk
    for c, row in enumerate(pos):
        base = local_cache_offset(start, c, SP, CL)
        for r, p in enumerate(row):
            assert table_location(p) == (c, base + r), (start, c, r, p)


@pytest.mark.parametrize("start", [s for s in STARTS if s % 128 == 0])
def test_pool_groups_and_tiles_stay_contiguous(start):
    for row in rotated_chunk_positions(start, SP, CL):
        for g in range(0, CL, 4):  # one pooled index key = 4 consecutive positions with anchor % 4 == 0
            assert row[g + 3] - row[g] == 3 and row[g] % 4 == 0
        for t in range(0, CL, 128):  # one pooled tile row (32 keys) = 128 consecutive positions
            assert row[t + 127] - row[t] == 127
    assert (start // 4) % 32 == 0  # the pooled-key write offset is tile-aligned


@pytest.mark.parametrize("start", [s for s in STARTS if s % 128 == 0])
def test_slabs_cover_the_rotated_chunk(start):
    n = lc.populated_slabs(start, C)
    assert n * C >= start + C > (n - 1) * C
    if start % C == 0:
        assert n == start // C + 1  # unchanged for aligned starts


def test_check_start(expect_error):
    for s in (0, 128, 5888, 5120):
        lc.check_start(s)
    for s in (64, 5952, -128):
        with expect_error(ValueError, "not a multiple of 128"):
            lc.check_start(s)


def test_chunk_positions_method_uses_rotation():
    """M4ChunkedAttention.chunk_positions without a device: bind the method to a stub with .sp."""
    from models.demos.minimax_m4.tt.chunked import M4ChunkedAttention

    stub = type("S", (), {"sp": SP})()
    for start in (0, 5120 + 128 * 7):
        got = M4ChunkedAttention.chunk_positions(stub, start, C)
        assert got.tolist() == rotated_chunk_positions(start, SP, CL)
    assert M4ChunkedAttention.chunk_positions(stub, 0, C)[1, 0].item() == CL  # aligned: start + c*cl + r
