# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-DEST-RING (CONTRACT.md §OP-DEST-RING): llk::DestRing<S>, reserve_back<Ring>(), release(t). The n-th reserve
takes section n mod LLK2_DEST_SECTIONS; blocks > sections; both Dest modes; 1 and 2 sections; the largest block per
call (8 / 4 tiles with 2 sections, 16 / 8 with 1). Dest-zero-at-reserve: an all-zero input block after non-zero
blocks must pack zeros. LLK 1.0 usage reproduced: tile_regs_acquire / tile_regs_release (half sync; LLK1 has no
1-section variant here, so the 1-section cases run LLK2 only). No hybrid: the ring IS the Dest protocol.
"""

from __future__ import annotations

import pytest
import torch
from helpers.llk_params import DestAccumulation
from llk2_common import (
    TILE_DATUMS,
    TILE_DIM,
    Impl,
    Operand,
    assert_matches,
    assert_negative_control,
    equivalence,
    impl_params,
    tilize,
)
from llk2_infra_common import CHAIN, F, copy_golden, run_infra

OP = "OP-DEST-RING"
HEADERS = ("compute_api/dest.h", "compute_api/copy.h", "compute_api/pack.h")
IMPLS = impl_params("sync", *HEADERS, impls=(Impl.LLK1, Impl.LLK2))
# (in, out, dest_acc, sections, tiles, blocks)
CASES = [
    (F.Float16_b, F.Float16_b, DestAccumulation.No, 2, 8, 5),
    (F.Float16_b, F.Float16_b, DestAccumulation.No, 2, 3, 7),
    (F.Float32, F.Float32, DestAccumulation.Yes, 2, 4, 5),
    (F.Float16_b, F.Float16_b, DestAccumulation.No, 1, 16, 3),
    (F.Float16_b, F.Float16_b, DestAccumulation.No, 1, 2, 4),
    (F.Float32, F.Float32, DestAccumulation.Yes, 1, 8, 3),
]
IDS = [
    f"{i.name}_to_{o.name}-dest32_{d.name}-sections{s}-tiles{t}xblocks{b}"
    for i, o, d, s, t, b in CASES
]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_llk2_dest_ring(impl, case):
    in_fmt, out_fmt, dest_acc, sections, tiles, blocks = case
    if impl is Impl.LLK1 and (
        sections == 1 or tiles > (4 if dest_acc == DestAccumulation.Yes else 8)
    ):
        pytest.skip("LLK1 reference runs half sync (2 sections) only")
    src, res = run_infra(
        impl, CHAIN, in_fmt, out_fmt, dest_acc, tiles, blocks, sections=sections
    )
    assert_matches(copy_golden(src, out_fmt), res, out_fmt, exact=True)
    if sections == 2:
        equivalence(
            f"{OP}-{in_fmt.name}-{dest_acc.name}-{tiles}x{blocks}",
            impl,
            res,
            out_fmt,
            bitwise_expected=True,
        )


def _zero_block_input(tiles, blocks, zero_block):
    """Random blocks with block zero_block all zeros."""
    gen = torch.Generator().manual_seed(7)
    rm = (
        (
            torch.rand(
                TILE_DIM * blocks, tiles * TILE_DIM, generator=gen, dtype=torch.float64
            )
            + 0.5
        )
        .to(torch.bfloat16)
        .double()
    )
    rm[zero_block * TILE_DIM : (zero_block + 1) * TILE_DIM, :] = 0.0
    return rm


@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_dest_zero_block(impl):
    """A zero block after two non-zero blocks (same section reused) packs zeros, not the previous contents."""
    tiles, blocks = 2, 4
    rm = _zero_block_input(tiles, blocks, zero_block=2)
    src_override = Operand(
        rm=rm,
        tiled=tilize(rm, TILE_DIM * blocks, tiles * TILE_DIM),
        fmt=F.Float16_b,
        rows=TILE_DIM * blocks,
        cols=tiles * TILE_DIM,
    )
    src, res = _run_with_src(impl, src_override, tiles, blocks)
    golden = copy_golden(src, F.Float16_b)
    assert (
        torch.count_nonzero(golden[2 * tiles * TILE_DATUMS : 3 * tiles * TILE_DATUMS])
        == 0
    )
    assert_matches(golden, res, F.Float16_b, exact=True)


def _run_with_src(impl, src, tiles, blocks):
    return run_infra(
        impl,
        CHAIN,
        F.Float16_b,
        F.Float16_b,
        DestAccumulation.No,
        tiles,
        blocks,
        src=src,
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_dest_negctl_section_leak(impl):
    """A golden where the zero block holds the block two before it (a section not cleared / not rewritten) must
    fail."""
    tiles, blocks = 2, 4
    rm = _zero_block_input(tiles, blocks, zero_block=2)
    src = Operand(
        rm=rm,
        tiled=tilize(rm, TILE_DIM * blocks, tiles * TILE_DIM),
        fmt=F.Float16_b,
        rows=TILE_DIM * blocks,
        cols=tiles * TILE_DIM,
    )
    src, res = _run_with_src(impl, src, tiles, blocks)
    golden = copy_golden(src, F.Float16_b)
    wrong = golden.clone()
    n = tiles * TILE_DATUMS
    wrong[2 * n : 3 * n] = golden[0:n]
    assert_negative_control(wrong, res, F.Float16_b, exact=True)
