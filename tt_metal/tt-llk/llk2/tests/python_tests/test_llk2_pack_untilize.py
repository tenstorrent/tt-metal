# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-PACK-UNTILIZE (CONTRACT.md §OP-PACK-UNTILIZE, D-02): llk::pack<pack_modifiers{.untilize = true}>(src, row-major dst).

LLK 1.0 usage reproduced: pack_untilize_init<block_ct_dim, full_ct_dim> (+ Blackhole Dest remap on math),
pack_untilize_block of block_ct_dim tiles per Dest section into a row of full_ct_dim tiles, pack_untilize_uninit.
Golden: the input row-major ([32 R, 32 FULL] rows, untilize(golden tiles)) in the output format; bitwise exact for
lossless pairs (the contract: "Result bitwise equal to LLK1 ... and to untilize(golden tiles)").
"""

from __future__ import annotations

import pytest
from llk2_common import (
    TILE_DIM,
    assert_matches,
    assert_negative_control,
    equivalence,
    golden_out,
    impl_params,
    lossless,
    make_operand,
)
from llk2_fpu_common import D, F, fmt_id, run_source, unpacks_to_dest

OP = "OP-PACK-UNTILIZE"
HEADERS = ("compute_api/pack.h", "compute_api/copy.h", "compute_api/dest.h")
IMPLS = impl_params("pack", *HEADERS)

# Dest Float16_b -> Float16_b; Float32 -> Float32 / Float16_b; Int32 -> Int32; UInt16 -> UInt16 (block floats only in).
FORMATS = [
    (F.Float16_b, F.Float16_b, D.No),
    (F.Float16_b, F.Float16_b, D.Yes),
    (F.Bfp8_b, F.Float16_b, D.No),
    (F.Float32, F.Float32, D.Yes),
    (F.Float32, F.Float16_b, D.Yes),
    (F.Int32, F.Int32, D.Yes),
    (F.UInt16, F.UInt16, D.No),
]
# (tile rows R, row width FULL tiles, BLOCK tiles per pack call)
SHAPES = [(1, 1, 1), (2, 4, 4), (2, 4, 2), (1, 8, 8), (2, 6, 3)]
SHAPE_IDS = [f"r{r}_full{f}_block{b}" for r, f, b in SHAPES]


def run_untilize(impl, in_fmt, out_fmt, dest_acc, r, full, block, edges=True):
    x = make_operand(r * TILE_DIM, full * TILE_DIM, in_fmt, edges=edges)
    res = run_source(
        "llk2_pack_untilize_test.cpp",
        impl,
        in_fmt,
        out_fmt,
        dest_acc,
        {"R": r, "FULL": full, "BLOCK": block},
        x.device(),
        x.device(),
        x.tiles,
        x.tiles,
        x.tiles,
        unpack_to_dest=unpacks_to_dest(in_fmt, dest_acc),
    )
    return x, res


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", FORMATS, ids=[fmt_id(*f) for f in FORMATS])
@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_llk2_pack_untilize(impl, fmt, shape):
    in_fmt, out_fmt, dest_acc = fmt
    r, full, block = shape
    if block > (4 if dest_acc == D.Yes else 8):
        pytest.skip("block larger than one Dest section in this Dest mode")
    x, res = run_untilize(impl, in_fmt, out_fmt, dest_acc, r, full, block)
    golden = golden_out(x.rm, out_fmt, row_major_out=True)
    exact = lossless(in_fmt, out_fmt)
    assert_matches(golden, res, out_fmt, exact=exact, max_ulp=None if exact else 1)
    equivalence(
        f"{OP}-{in_fmt.name}-{out_fmt.name}-{dest_acc.name}-{r}x{full}x{block}",
        impl,
        res,
        out_fmt,
        bitwise_expected=True,
    )


# ---- negative controls ----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_pack_untilize_negctl_tiled_golden(impl):
    """The untilized result compared against the tiled (not untilized) golden must fail."""
    x, res = run_untilize(impl, F.Float16_b, F.Float16_b, D.No, 1, 2, 2, edges=False)
    assert_matches(
        golden_out(x.rm, F.Float16_b, row_major_out=True), res, F.Float16_b, exact=True
    )
    assert_negative_control(golden_out(x.rm, F.Float16_b), res, F.Float16_b, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_pack_untilize_negctl_block_swap(impl):
    """Two column blocks of a row swapped (wrong block_ct offset into the full row) must fail."""
    x, res = run_untilize(impl, F.Float16_b, F.Float16_b, D.No, 1, 4, 2, edges=False)
    swapped = x.rm.clone()
    swapped[:, : 2 * TILE_DIM], swapped[:, 2 * TILE_DIM :] = (
        x.rm[:, 2 * TILE_DIM :],
        x.rm[:, : 2 * TILE_DIM],
    )
    assert_negative_control(
        golden_out(swapped, F.Float16_b, row_major_out=True),
        res,
        F.Float16_b,
        exact=True,
    )
