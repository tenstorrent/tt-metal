# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SYNC (CONTRACT.md §OP-SYNC): the implicit math -> pack (RAW) and pack -> math (WAR) hand-offs every op emits,
and complete<Thread::Math>(packed). LLK 1.0 usage reproduced: tile_regs_acquire/commit/wait/release around copy_tile
+ pack_tile, over many blocks so both Dest sections are reused many times (a missing wait shows up as a stale or
torn block). Hybrid is not applicable: the hand-off is between LLK2 math and LLK2 pack (an LLK1 neighbour brings its
own semaphores), so the variants are LLK1 and LLK2 only.
"""

from __future__ import annotations

import pytest
from helpers.llk_params import DestAccumulation
from llk2_common import (
    Impl,
    assert_matches,
    assert_negative_control,
    equivalence,
    impl_params,
)
from llk2_infra_common import CHAIN, F, copy_golden, reorder_tiles, run_infra

OP = "OP-SYNC"
HEADERS = (
    "compute_api/sync.h",
    "compute_api/copy.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
)
IMPLS = impl_params("sync", *HEADERS, impls=(Impl.LLK1, Impl.LLK2))
# (in, out, dest_acc, tiles, blocks): small blocks, many hand-offs; full sections; 32-bit Dest.
CASES = [
    (F.Float16_b, F.Float16_b, DestAccumulation.No, 1, 16),
    (F.Float16_b, F.Float16_b, DestAccumulation.No, 8, 4),
    (F.Float32, F.Float32, DestAccumulation.Yes, 4, 6),
    (F.Bfp8_b, F.Float16_b, DestAccumulation.No, 2, 9),
]
IDS = [
    f"{i.name}_to_{o.name}-dest32_{d.name}-tiles{t}xblocks{b}"
    for i, o, d, t, b in CASES
]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_llk2_sync_handoffs(impl, case):
    in_fmt, out_fmt, dest_acc, tiles, blocks = case
    src, res = run_infra(impl, CHAIN, in_fmt, out_fmt, dest_acc, tiles, blocks)
    assert_matches(copy_golden(src, out_fmt), res, out_fmt, exact=True)
    equivalence(
        f"{OP}-{in_fmt.name}-{out_fmt.name}-{dest_acc.name}-{tiles}x{blocks}",
        impl,
        res,
        out_fmt,
        bitwise_expected=True,
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sync_negctl_stale_block(impl):
    """A golden where block k holds block k-2's data (what a missing math -> pack wait on a reused section packs)
    must fail."""
    src, res = run_infra(
        impl, CHAIN, F.Float16_b, F.Float16_b, DestAccumulation.No, 1, 6
    )
    golden = copy_golden(src, F.Float16_b)
    assert_matches(golden, res, F.Float16_b, exact=True)
    stale = reorder_tiles(golden, [0, 1, 0, 1, 2, 3])
    assert_negative_control(stale, res, F.Float16_b, exact=True)
