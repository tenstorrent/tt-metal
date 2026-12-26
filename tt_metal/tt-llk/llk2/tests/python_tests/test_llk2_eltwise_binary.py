# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-MATH-ELTWISE-BINARY (CONTRACT.md §OP-MATH-ELTWISE-BINARY): llk::add/sub/mul<{.bcast}>(in0, in1, acc).

LLK 1.0 usage reproduced: add/sub/mul_tiles (unpack_AB + eltwise_binary, LoFi for add/sub, kernel fidelity for mul,
clear_fp32_dst_acc) and add/sub/mul_tiles_bcast_{rows,cols,scalar} inside tile_regs_acquire..commit, pack_tile.
Golden: in0 op spread(in1) in float64 from the operands as the Src registers hold them (Float32 -> TF32), rounded
to the Dest format, then to the output format. FPU arithmetic is not bitwise-specified, so the positive rule is the
run.yaml PCC per output format (plus a bf16-ULP bound where the output is 16-bit float).
"""

from __future__ import annotations

import pytest
import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation, MathFidelity
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import MATH_FIDELITY
from llk2_common import (
    CPP_CONSTS,
    LLK2_TEST_IMPL,
    TILE_DIM,
    assert_matches,
    assert_negative_control,
    equivalence,
    golden_out,
    impl_params,
    make_operand,
    quantize,
    result_tensor,
)
from llk2_eltwise_common import (
    BCAST,
    OPS,
    apply_op,
    dest_format,
    flush_subnormals,
    in1_shape,
    spread,
    to_src,
)
from llk2_paths import cpp_source, include_dirs

OP = "OP-MATH-ELTWISE-BINARY"
HEADERS = ("compute_api/eltwise_binary.h", "compute_api/dest.h", "compute_api/pack.h")
IMPLS = impl_params("fpu", *HEADERS)

F = DataFormat
# (in, out, dest_acc): the contract's boundary formats (integer FPU eltwise is not ported).
FORMATS = [
    (F.Float16_b, F.Float16_b, DestAccumulation.No),
    (F.Float16_b, F.Float16_b, DestAccumulation.Yes),
    (F.Float32, F.Float32, DestAccumulation.Yes),
    (F.Bfp8_b, F.Float16_b, DestAccumulation.No),
    (F.Float16_b, F.Bfp8_b, DestAccumulation.No),
]
FORMAT_IDS = [f"{i.name}_to_{o.name}-dest32_{d.name}" for i, o, d in FORMATS]
BCAST_FORMATS = [FORMATS[0], FORMATS[2], FORMATS[3]]
BCAST_FORMAT_IDS = [
    f"{i.name}_to_{o.name}-dest32_{d.name}" for i, o, d in BCAST_FORMATS
]
MUL_FIDELITY = MathFidelity.HiFi4

# Bound on the result's distance from the golden in units of a 16-bit output's last place: the FPU rounds a tie
# away from zero where the golden rounds to even (1 step, add/sub/mul of Float16_b); mul of Bfp8_b operands lands up
# to 2 steps off (measured on ttsim, LLK1). A Bfp8_b output has no per-datum ULP (shared exponent): PCC only.
ULP_16 = 2


def run_eltwise(
    impl, op, bcast, in_fmt, out_fmt, dest_acc, tiles, blocks, edges=False, seed=0
):
    rows, cols = TILE_DIM * blocks, tiles * TILE_DIM
    a = make_operand(rows, cols, in_fmt, edges=edges, seed=seed)
    b_rows, b_cols = in1_shape(bcast, rows, cols)
    b = make_operand(
        b_rows,
        b_cols,
        in_fmt,
        seed=seed + 1,
        dist=(0.25, 1.0) if op == "mul" else (-1.0, 1.0),
    )
    golden_rm = golden_rm_for(op, bcast, a, b, in_fmt, dest_acc, rows, cols)
    golden = golden_out(golden_rm, out_fmt)

    cfg = TestConfig(
        cpp_source("llk2_eltwise_binary_test.cpp"),
        InputOutputFormat(in_fmt, out_fmt),
        templates=[
            LLK2_TEST_IMPL(impl),
            MATH_FIDELITY(MUL_FIDELITY),
            CPP_CONSTS(
                {"TILES": tiles, "BLOCKS": blocks, "OP": OPS[op], "BCAST": BCAST[bcast]}
            ),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            a.device(),
            in_fmt,
            b.device(),
            in_fmt,
            out_fmt,
            tile_count_A=a.tiles,
            tile_count_B=b.tiles,
            tile_count_res=a.tiles,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=False,
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    res = result_tensor(cfg.run().result, out_fmt)
    return golden, res, (a, b)


def golden_rm_for(op, bcast, a, b, in_fmt, dest_acc, rows, cols):
    x = to_src(a.rm, in_fmt)
    y = to_src(spread(b.rm, bcast, rows, cols), in_fmt)
    return flush_subnormals(
        quantize(apply_op(op, x, y), dest_format(in_fmt, dest_acc), tiled=False)
    )


def check(golden, res, in_fmt, out_fmt):
    ulp = ULP_16 if out_fmt == F.Float16_b else None
    return assert_matches(golden, res, out_fmt, exact=False, max_ulp=ulp)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("op", list(OPS))
@pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
def test_llk2_eltwise_binary(impl, op, fmt):
    in_fmt, out_fmt, dest_acc = fmt
    golden, res, _ = run_eltwise(impl, op, "none", in_fmt, out_fmt, dest_acc, 2, 2)
    check(golden, res, in_fmt, out_fmt)
    equivalence(
        f"{OP}-{op}-none-{in_fmt.name}-{out_fmt.name}-{dest_acc.name}-2x2",
        impl,
        res,
        out_fmt,
        bitwise_expected=True,
    )


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("op", list(OPS))
@pytest.mark.parametrize("bcast", ["row", "col", "scalar"])
@pytest.mark.parametrize("fmt", BCAST_FORMATS, ids=BCAST_FORMAT_IDS)
def test_llk2_eltwise_binary_bcast(impl, op, bcast, fmt):
    in_fmt, out_fmt, dest_acc = fmt
    golden, res, _ = run_eltwise(impl, op, bcast, in_fmt, out_fmt, dest_acc, 2, 2)
    check(golden, res, in_fmt, out_fmt)
    equivalence(
        f"{OP}-{op}-{bcast}-{in_fmt.name}-{out_fmt.name}-{dest_acc.name}-2x2",
        impl,
        res,
        out_fmt,
        bitwise_expected=True,
    )


# (tiles per block, blocks, dest_acc): one tile; a full 16-bit section over both sections; a full 32-bit section.
SHAPES = [
    (1, 1, DestAccumulation.No),
    (8, 2, DestAccumulation.No),
    (4, 3, DestAccumulation.Yes),
]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize(
    "shape", SHAPES, ids=[f"tiles{t}xblocks{b}-dest32_{d.name}" for t, b, d in SHAPES]
)
def test_llk2_eltwise_binary_shapes(impl, shape):
    tiles, blocks, dest_acc = shape
    golden, res, _ = run_eltwise(
        impl, "add", "none", F.Float16_b, F.Float16_b, dest_acc, tiles, blocks
    )
    check(golden, res, F.Float16_b, F.Float16_b)
    equivalence(
        f"{OP}-add-shape-{tiles}x{blocks}-{dest_acc.name}",
        impl,
        res,
        F.Float16_b,
        bitwise_expected=True,
    )


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("op", ["add", "mul"])
def test_llk2_eltwise_binary_edges(impl, op):
    """in0 carries the bf16 edge samples (zeros of both signs, +-max, min normal, 2^100, ...); in1 is ordinary."""
    golden, res, _ = run_eltwise(
        impl,
        op,
        "none",
        F.Float16_b,
        F.Float16_b,
        DestAccumulation.No,
        1,
        1,
        edges=True,
    )
    check(golden, res, F.Float16_b, F.Float16_b)


# ---- negative controls ----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_eltwise_binary_negctl_swapped_operands(impl):
    """sub compared against in1 - in0 must fail (detects swapped SrcA/SrcB routing)."""
    golden, res, (a, b) = run_eltwise(
        impl, "sub", "none", F.Float16_b, F.Float16_b, DestAccumulation.No, 1, 1
    )
    check(golden, res, F.Float16_b, F.Float16_b)
    wrong = golden_out(quantize(b.rm - a.rm, F.Float16_b, tiled=False), F.Float16_b)
    assert_negative_control(wrong, res, F.Float16_b, exact=False, max_ulp=ULP_16)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_eltwise_binary_negctl_wrong_bcast(impl):
    """A Row broadcast compared against the Col-broadcast golden must fail (detects a wrong broadcast stride)."""
    golden, res, (a, b) = run_eltwise(
        impl, "add", "row", F.Float16_b, F.Float16_b, DestAccumulation.No, 2, 2
    )
    check(golden, res, F.Float16_b, F.Float16_b)
    rows, cols = a.rm.shape
    # The row in1 read as if Col: its datum column 0 across every column, repeated over the tile rows.
    wrong_b = b.rm[:, 0:1].expand(TILE_DIM, cols).repeat(rows // TILE_DIM, 1)
    wrong = golden_out(quantize(a.rm + wrong_b, F.Float16_b, tiled=False), F.Float16_b)
    assert_negative_control(wrong, res, F.Float16_b, exact=False, max_ulp=ULP_16)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_eltwise_binary_negctl_one_ulp(impl):
    """One datum 2 bf16 ULP off must fail the ULP bound (detects a single wrong datum under the PCC rule)."""
    golden, res, _ = run_eltwise(
        impl, "add", "none", F.Float16_b, F.Float16_b, DestAccumulation.No, 1, 1
    )
    wrong = golden.clone()
    bits = torch.tensor([float(wrong[37])], dtype=torch.bfloat16).view(torch.int16) + (
        ULP_16 + 1
    )
    wrong[37] = float(bits.view(torch.bfloat16)[0])
    assert_negative_control(wrong, res, F.Float16_b, exact=False, max_ulp=ULP_16)
