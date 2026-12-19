# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-UNPACK-TILIZE (CONTRACT.md §OP-UNPACK-TILIZE, D-01): llk::copy from an l1_row_major_spec src (tilize), pack.

LLK 1.0 usage reproduced: tilize_init(icb, full_ct) + tilize_block of BLOCK tiles of a row FULL tiles wide (row
stride = the full width), unpack-to-Dest for 32-bit data in a 32-bit Dest, tilize_uninit. Golden: tilize(input) in
the output format; bitwise exact for lossless pairs (the contract: "Result bitwise equal to LLK1 ... and to
tilize(golden)").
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
from llk2_fpu_common import D, F, fmt_id, run_source, transpose_tiles, unpacks_to_dest

OP = "OP-UNPACK-TILIZE"
HEADERS = ("compute_api/copy.h", "compute_api/dest.h", "compute_api/pack.h")
IMPLS = impl_params("fpu", *HEADERS)

# Row-major formats: Float16_b, Float32 (32-bit Dest: unpack to Dest), Int32 (32-bit Dest), UInt16; block floats
# only as output.
FORMATS = [
    (F.Float16_b, F.Float16_b, D.No),
    (F.Float16_b, F.Float16_b, D.Yes),
    (F.Float16_b, F.Bfp8_b, D.No),
    (F.Float32, F.Float32, D.Yes),
    (F.Float32, F.Float16_b, D.Yes),
    (F.Int32, F.Int32, D.Yes),
    (F.UInt16, F.UInt16, D.No),
]
# (tile rows R, row width FULL tiles, BLOCK tiles per Dest section)
SHAPES = [(1, 1, 1), (2, 4, 4), (2, 4, 2), (1, 8, 8), (2, 6, 3)]
SHAPE_IDS = [f"r{r}_full{f}_block{b}" for r, f, b in SHAPES]


def run_tilize(impl, in_fmt, out_fmt, dest_acc, r, full, block, edges=True):
    x = make_operand(r * TILE_DIM, full * TILE_DIM, in_fmt, edges=edges)
    res = run_source(
        "llk2_unpack_tilize_test.cpp",
        impl,
        in_fmt,
        out_fmt,
        dest_acc,
        {"R": r, "FULL": full, "BLOCK": block},
        x.device(row_major=True),
        x.device(row_major=True),
        x.tiles,
        x.tiles,
        x.tiles,
        unpack_to_dest=unpacks_to_dest(in_fmt, dest_acc),
    )
    return x, res


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", FORMATS, ids=[fmt_id(*f) for f in FORMATS])
@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_llk2_unpack_tilize(impl, fmt, shape):
    in_fmt, out_fmt, dest_acc = fmt
    r, full, block = shape
    if block > (4 if dest_acc == D.Yes else 8):
        pytest.skip("block larger than one Dest section in this Dest mode")
    x, res = run_tilize(impl, in_fmt, out_fmt, dest_acc, r, full, block)
    golden = golden_out(x.rm, out_fmt)
    exact = lossless(in_fmt, out_fmt)
    assert_matches(golden, res, out_fmt, exact=exact, max_ulp=None if exact else 2)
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
def test_llk2_unpack_tilize_negctl_row_major_golden(impl):
    """The tilized result compared against the row-major (not tilized) input must fail."""
    x, res = run_tilize(impl, F.Float16_b, F.Float16_b, D.No, 1, 2, 2, edges=False)
    assert_matches(golden_out(x.rm, F.Float16_b), res, F.Float16_b, exact=True)
    assert_negative_control(
        golden_out(x.rm, F.Float16_b, row_major_out=True), res, F.Float16_b, exact=True
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_unpack_tilize_negctl_transposed_tiles(impl):
    """Each tile transposed (rows read as columns) must fail."""
    x, res = run_tilize(impl, F.Float16_b, F.Float16_b, D.No, 1, 2, 2, edges=False)
    assert_negative_control(
        golden_out(transpose_tiles(x.rm), F.Float16_b), res, F.Float16_b, exact=True
    )
