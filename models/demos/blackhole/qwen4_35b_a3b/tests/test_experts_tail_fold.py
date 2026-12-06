# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-MOE b-fold, CPU only: the byte arithmetic of ``xt_reader.cpp``'s fold (live rows read as 32 B face rows, everything else zeroed in <= 512 B
chunks) partitions a 2048 B tile exactly, and the tile it builds equals the tilized live rows with zeros elsewhere."""

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_tail as et


@pytest.mark.parametrize("live", range(1, et.FOLD_MAX_LIVE + 1))
def test_regions_partition_the_tile(live):
    reads, zeros = et.fold_regions(live)
    cover = torch.zeros(et.TILE_BYTES, dtype=torch.int32)
    for a, b in reads + zeros:
        assert 0 <= a < b <= et.TILE_BYTES and (b - a) <= max(32, et.ZERO_PAGE_BYTES)
        cover[a:b] += 1
    assert bool((cover == 1).all()), "every byte of the tile is written exactly once"
    assert all(a % 16 == 0 and b % 16 == 0 for a, b in reads + zeros), "NoC L1 alignment"


@pytest.mark.parametrize("live", [1, 4, 8])
@pytest.mark.parametrize("c", [0, 7, 63])
def test_built_tile_is_the_tilized_live_rows(live, c):
    torch.manual_seed(live * 100 + c)
    rows = torch.randn(32, 2048).bfloat16()
    want = torch.zeros(32, 32, dtype=torch.bfloat16)
    want[:live] = rows[:live, c * 32 : c * 32 + 32]
    got = et.emulate_fold_tile(rows, live, c)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
