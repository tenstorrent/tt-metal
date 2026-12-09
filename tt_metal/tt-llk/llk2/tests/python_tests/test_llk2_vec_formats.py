# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-VEC-FORMATS (CONTRACT.md §OP-VEC-FORMATS) through vec_add on integer Dest tensors: Int32 / UInt32 in a 32-bit
Dest, UInt16 in a 16-bit Dest. llk::vec_add(acc, other) in place, between LLK1 copies and pack.

LLK 1.0 usage reproduced: copy_tile x 2, add_int_tile_init() + add_int_tile<fmt>(idst0, idst1, odst = idst0)
(SFPLOAD/SFPSTORE INT32 for Int32/UInt32, UINT16 for UInt16; SIGN_MAGNITUDE_FORMAT = false, i.e. two's complement as
tt-metal tensors hold Int32). Golden: a + b modulo 2^width (two's complement wrap for Int32), exact.
"""

from __future__ import annotations

import pytest
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation
from llk2_common import (
    TILE_DIM,
    assert_matches,
    assert_negative_control,
    equivalence,
    golden_out,
    impl_params,
    make_operand,
)
from llk2_vec_common import DEST_TILES, run_vec_kernel, wrap_int

OP = "OP-VEC-FORMATS"
HEADERS = (
    "compute_api/copy.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
    "compute_api/vec.h",
)
IMPLS = impl_params("vec", *HEADERS)

F = DataFormat
D = DestAccumulation
FORMATS = [(F.Int32, D.Yes), (F.UInt32, D.Yes), (F.UInt16, D.No)]
FORMAT_IDS = [f"{f.name}-dest32_{d.name}" for f, d in FORMATS]


def run_add(impl, fmt, dest_acc, tiles, blocks, edges=True):
    a = make_operand(TILE_DIM * blocks, tiles * TILE_DIM, fmt, seed=0, edges=edges)
    b = make_operand(TILE_DIM * blocks, tiles * TILE_DIM, fmt, seed=1, edges=edges)
    res = run_vec_kernel(
        "llk2_vec_formats_test.cpp",
        impl,
        [a, b],
        fmt,
        dest_acc,
        {"TILES": tiles, "BLOCKS": blocks},
    )
    return a, b, res


def golden_add(a, b, fmt):
    return golden_out(wrap_int(a.rm + b.rm, fmt), fmt)


# (tiles per block, blocks): acc and other take 2*TILES Dest tiles of a section (4 in a 32-bit Dest, 8 in a 16-bit).
SHAPES = [(1, 1), (2, 3), (4, 2)]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
@pytest.mark.parametrize(
    "shape", SHAPES, ids=[f"tiles{t}xblocks{b}" for t, b in SHAPES]
)
def test_llk2_vec_formats_add(impl, fmt, shape):
    in_fmt, dest_acc = fmt
    tiles, blocks = shape
    if 2 * tiles > DEST_TILES[dest_acc]:
        pytest.skip("acc + other larger than one Dest section in this Dest mode")
    a, b, res = run_add(impl, in_fmt, dest_acc, tiles, blocks)
    assert_matches(golden_add(a, b, in_fmt), res, in_fmt, exact=True)
    equivalence(
        f"{OP}-add-{in_fmt.name}-{dest_acc.name}-{tiles}x{blocks}",
        impl,
        res,
        in_fmt,
        bitwise_expected=True,
    )


# ---- negative controls -----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_vec_formats_negctl_off_by_one(impl):
    """One datum off by one must fail the exact rule."""
    a, b, res = run_add(impl, F.Int32, D.Yes, 1, 1, edges=False)
    wrong = golden_add(a, b, F.Int32).clone()
    wrong[37] += 1
    assert_negative_control(wrong, res, F.Int32, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_vec_formats_negctl_no_wrap(impl):
    """UInt16 sums compared without the 2^16 wrap must fail (detects a missing / wrong-width store)."""
    a, b, res = run_add(impl, F.UInt16, D.No, 1, 1, edges=True)
    no_wrap = golden_out(a.rm + b.rm, F.UInt16)
    assert bool((a.rm + b.rm >= 2**16).any())
    assert_negative_control(no_wrap, res, F.UInt16, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_vec_formats_negctl_operand_only(impl):
    """acc alone (the add not applied) as the golden must fail."""
    a, _, res = run_add(impl, F.UInt32, D.Yes, 1, 1, edges=False)
    assert_negative_control(golden_out(a.rm, F.UInt32), res, F.UInt32, exact=True)
