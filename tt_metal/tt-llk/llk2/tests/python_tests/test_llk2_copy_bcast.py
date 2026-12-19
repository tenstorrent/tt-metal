# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-COPY-BCAST (CONTRACT.md §OP-COPY-BCAST, D-07): llk::copy<copy_modifiers{.bcast}>(src, acc).

LLK 1.0 usage reproduced: unary_bcast_init / unary_bcast / unary_bcast_uninit (bcast.h): 32-bit data
(Float32/Int32) is unpacked to Dest with the broadcast and A2D-copied; other formats go through SrcB with a B2D
broadcast datacopy. Golden: Row = datum row 0 of each src tile down every row, Col = datum column 0 across every
column, Scalar = datum (0, 0) everywhere, as the output format holds it. A broadcast copy moves data without
arithmetic, so the positive rule is exact for every lossless in->out pair.
"""

from __future__ import annotations

import pytest
import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from llk2_common import (
    CPP_CONSTS,
    LLK2_TEST_IMPL,
    TILE_DIM,
    assert_matches,
    assert_negative_control,
    equivalence,
    golden_out,
    impl_params,
    lossless,
    make_operand,
    result_tensor,
)
from llk2_eltwise_common import BCAST, in1_shape, spread
from llk2_paths import cpp_source, include_dirs

OP = "OP-COPY-BCAST"
HEADERS = ("compute_api/copy.h", "compute_api/dest.h", "compute_api/pack.h")
IMPLS = impl_params("fpu", *HEADERS)

F = DataFormat
# (in, out, dest_acc): the contract's formats for this op; 32-bit data only with a 32-bit Dest (unpack to Dest).
FORMATS = [
    (F.Float16_b, F.Float16_b, DestAccumulation.No),
    (F.Float16_b, F.Float16_b, DestAccumulation.Yes),
    (F.Bfp8_b, F.Float16_b, DestAccumulation.No),
    (F.Float32, F.Float32, DestAccumulation.Yes),
    (F.Int32, F.Int32, DestAccumulation.Yes),
]
FORMAT_IDS = [f"{i.name}_to_{o.name}-dest32_{d.name}" for i, o, d in FORMATS]
BCASTS = ["row", "col", "scalar"]


def _unpack_to_dest(fmt: DataFormat, dest_acc: DestAccumulation) -> bool:
    return fmt in (F.Float32, F.Int32, F.UInt32) and dest_acc == DestAccumulation.Yes


def run_copy_bcast(impl, bcast, in_fmt, out_fmt, dest_acc, tiles, blocks, edges=True):
    rows, cols = TILE_DIM * blocks, tiles * TILE_DIM
    s_rows, s_cols = in1_shape(bcast, rows, cols)
    src = make_operand(s_rows, s_cols, in_fmt, edges=edges)
    golden_rm = spread(src.rm, bcast, rows, cols)
    golden = golden_out(golden_rm, out_fmt)

    cfg = TestConfig(
        cpp_source("llk2_copy_bcast_test.cpp"),
        InputOutputFormat(in_fmt, out_fmt),
        templates=[
            LLK2_TEST_IMPL(impl),
            CPP_CONSTS({"TILES": tiles, "BLOCKS": blocks, "BCAST": BCAST[bcast]}),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            src.device(),
            in_fmt,
            src.device(),
            in_fmt,
            out_fmt,
            tile_count_A=src.tiles,
            tile_count_B=src.tiles,
            tile_count_res=tiles * blocks,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=_unpack_to_dest(in_fmt, dest_acc),
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    res = result_tensor(cfg.run().result, out_fmt)
    return golden, res, src


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("bcast", BCASTS)
@pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
def test_llk2_copy_bcast(impl, bcast, fmt):
    in_fmt, out_fmt, dest_acc = fmt
    golden, res, _ = run_copy_bcast(impl, bcast, in_fmt, out_fmt, dest_acc, 2, 2)
    assert_matches(golden, res, out_fmt, exact=lossless(in_fmt, out_fmt))
    equivalence(
        f"{OP}-{bcast}-{in_fmt.name}-{out_fmt.name}-{dest_acc.name}-2x2",
        impl,
        res,
        out_fmt,
        bitwise_expected=True,
    )


# (tiles per block, blocks, dest_acc): a full 16-bit section over both sections; a full 32-bit section, 3 blocks.
SHAPES = [(8, 2, DestAccumulation.No), (4, 3, DestAccumulation.Yes)]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("bcast", BCASTS)
@pytest.mark.parametrize(
    "shape", SHAPES, ids=[f"tiles{t}xblocks{b}-dest32_{d.name}" for t, b, d in SHAPES]
)
def test_llk2_copy_bcast_shapes(impl, bcast, shape):
    tiles, blocks, dest_acc = shape
    golden, res, _ = run_copy_bcast(
        impl, bcast, F.Float16_b, F.Float16_b, dest_acc, tiles, blocks
    )
    assert_matches(golden, res, F.Float16_b, exact=True)


# ---- negative controls ----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_copy_bcast_negctl_row_as_col(impl):
    """A Row broadcast compared against the Col golden of the same src must fail (detects the wrong direction)."""
    golden, res, src = run_copy_bcast(
        impl, "row", F.Float16_b, F.Float16_b, DestAccumulation.No, 2, 2, edges=False
    )
    assert_matches(golden, res, F.Float16_b, exact=True)
    rows, cols = TILE_DIM * 2, 2 * TILE_DIM
    wrong = golden_out(
        src.rm[:, 0:1].expand(TILE_DIM, cols).repeat(rows // TILE_DIM, 1), F.Float16_b
    )
    assert_negative_control(wrong, res, F.Float16_b, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_copy_bcast_negctl_no_broadcast(impl):
    """A Col broadcast compared against the un-broadcast src (a plain copy) must fail."""
    golden, res, src = run_copy_bcast(
        impl, "col", F.Float16_b, F.Float16_b, DestAccumulation.No, 1, 2, edges=False
    )
    assert_matches(golden, res, F.Float16_b, exact=True)
    assert_negative_control(
        golden_out(src.rm, F.Float16_b), res, F.Float16_b, exact=True
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_copy_bcast_negctl_wrong_row_index(impl):
    """A Row broadcast of datum row 1 instead of row 0 must fail (detects an off-by-one broadcast row)."""
    golden, res, src = run_copy_bcast(
        impl, "row", F.Float16_b, F.Float16_b, DestAccumulation.No, 1, 1, edges=False
    )
    wrong = golden_out(src.rm[1:2, :].expand(TILE_DIM, TILE_DIM).clone(), F.Float16_b)
    assert torch.any(wrong != golden)
    assert_negative_control(wrong, res, F.Float16_b, exact=True)
