# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-COPY-DEST-TRANSPOSE (CONTRACT.md §OP-COPY-DEST-TRANSPOSE): llk::copy<copy_modifiers{.transpose = true}>(acc,
acc), every 32x32 tile of a Dest tensor transposed in place, after an LLK1 copy and before pack.

LLK 1.0 usage reproduced: copy_tile, transpose_dest_init<is_32bit>() + transpose_dest<is_32bit,
transpose_of_faces = true>(idst) (unpack: llk_unpack_set_srcb_dummy_valid per tile), is_32bit = 32-bit Dest.
Golden: each tile of the input transposed, exact (bitwise) for every format, 32-bit data included.
"""

from __future__ import annotations

import pytest
import torch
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
from llk2_vec_common import DEST_TILES, replace_nan, run_vec_kernel

OP = "OP-COPY-DEST-TRANSPOSE"
HEADERS = ("compute_api/copy.h", "compute_api/dest.h", "compute_api/pack.h")
IMPLS = impl_params("dest_op", *HEADERS)

F = DataFormat
D = DestAccumulation
FORMATS = [
    (F.Float16_b, D.No),
    (F.UInt16, D.No),
    (F.Float32, D.Yes),
    (F.Int32, D.Yes),
    (F.UInt32, D.Yes),
]
FORMAT_IDS = [f"{f.name}-dest32_{d.name}" for f, d in FORMATS]
SHAPES = [(1, 1), (4, 3), (8, 2)]


def transpose_tiles(rm: torch.Tensor) -> torch.Tensor:
    rows, cols = rm.shape
    g = rm.reshape(rows // TILE_DIM, TILE_DIM, cols // TILE_DIM, TILE_DIM)
    return g.permute(0, 3, 2, 1).reshape(rows, cols)


def run_transpose(impl, fmt, dest_acc, tiles, blocks, edges=True, nan=False):
    """edges: edge samples plus +-inf; nan: also NaN (its own case, test_llk2_copy_dest_transpose_nan)."""
    src = make_operand(
        TILE_DIM * blocks, tiles * TILE_DIM, fmt, edges=edges, nonfinite=edges
    )
    if not nan:
        src = replace_nan(src, 3.0)
    res = run_vec_kernel(
        "llk2_copy_dest_transpose_test.cpp",
        impl,
        [src],
        fmt,
        dest_acc,
        {"TILES": tiles, "BLOCKS": blocks},
    )
    return src, res


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
@pytest.mark.parametrize(
    "shape", SHAPES, ids=[f"tiles{t}xblocks{b}" for t, b in SHAPES]
)
def test_llk2_copy_dest_transpose(impl, fmt, shape, request):
    in_fmt, dest_acc = fmt
    if in_fmt == F.UInt16 and request.config.getoption("--run-simulator"):
        pytest.skip(
            "ttsim: MOVD2B with a UInt16 source is UnsupportedFunctionality (simulator aborts); silicon only"
        )
    tiles, blocks = shape
    if tiles > DEST_TILES[dest_acc]:
        pytest.skip("block larger than one Dest section in this Dest mode")
    src, res = run_transpose(impl, in_fmt, dest_acc, tiles, blocks)
    assert_matches(golden_out(transpose_tiles(src.rm), in_fmt), res, in_fmt, exact=True)
    equivalence(
        f"{OP}-{in_fmt.name}-{dest_acc.name}-{tiles}x{blocks}",
        impl,
        res,
        in_fmt,
        bitwise_expected=True,
    )


# NaN: LLK1 on ttsim, Float16_b in a 16-bit Dest: the NaN does not come back as NaN (bf16 NaN not preserved
# through the 16-bit Dest copy path; the same datum fails test_llk2_vec_ternary_core_where_nan). Recorded as an
# LLK1-vs-golden finding (xfail strict). Float32 in a 32-bit Dest (unpack to Dest, 32-bit transpose) passes.
NAN_CASES = [
    pytest.param(
        FORMATS[0],
        id=FORMAT_IDS[0],
        marks=pytest.mark.xfail(
            strict=True,
            reason="LLK1 finding: bf16 NaN through copy_tile + transpose_dest in a 16-bit Dest is not NaN",
        ),
    ),
    pytest.param(FORMATS[2], id=FORMAT_IDS[2]),
]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", NAN_CASES)
def test_llk2_copy_dest_transpose_nan(impl, fmt):
    in_fmt, dest_acc = fmt
    src, res = run_transpose(impl, in_fmt, dest_acc, 1, 1, nan=True)
    assert_matches(golden_out(transpose_tiles(src.rm), in_fmt), res, in_fmt, exact=True)


# ---- negative controls -----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_copy_dest_transpose_negctl_not_transposed(impl):
    """The untransposed input as the golden must fail."""
    src, res = run_transpose(impl, F.Float32, D.Yes, 1, 1)
    assert_negative_control(golden_out(src.rm, F.Float32), res, F.Float32, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_copy_dest_transpose_negctl_faces_only(impl):
    """Faces swapped but not transposed within (transpose_of_faces without the 16x16 transpose) must fail."""
    src, res = run_transpose(impl, F.Float16_b, D.No, 1, 1)
    rm = src.rm.clone()
    rm[:16, 16:], rm[16:, :16] = src.rm[16:, :16].clone(), src.rm[:16, 16:].clone()
    assert_negative_control(golden_out(rm, F.Float16_b), res, F.Float16_b, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_copy_dest_transpose_negctl_low_bits(impl):
    """One Int32 datum with its low 16 bits changed must fail (detects a 32-bit transpose that loses a half)."""
    src, res = run_transpose(impl, F.Int32, D.Yes, 1, 1, edges=False)
    wrong = golden_out(transpose_tiles(src.rm), F.Int32).clone()
    wrong[50] = float(int(wrong[50]) ^ 0x1)
    assert_negative_control(wrong, res, F.Int32, exact=True)
