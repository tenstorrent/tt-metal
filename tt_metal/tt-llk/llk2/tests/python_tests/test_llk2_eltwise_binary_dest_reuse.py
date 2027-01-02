# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-MATH-ELTWISE-BINARY-DEST-REUSE (CONTRACT.md, D-11): add/sub/mul(dest_t, l1_t, dest_t) / (l1_t, dest_t, dest_t).

LLK 1.0 usage reproduced: copy_tile seeds Dest with in0, then {add,sub,mul}_reuse_dest_init<reuse> +
binary_dest_reuse_tiles<op, reuse>(in1) (llk_unpack_A<NONE, acc_to_dest=true, reuse> + llk_math_eltwise_binary<...,
reuse>, clear_fp32_dst_acc), pack_tile. Slot order keeps meaning: DEST_TO_SRCA = dest op l1, DEST_TO_SRCB =
l1 op dest. Golden: the Dest operand as copy left it (Float32 through SrcA: TF32), op'd with in1 as Src holds it,
rounded to the Dest format (subnormals flushed), then to the output format. PCC + 16-bit ULP bound as eltwise.
"""

from __future__ import annotations

import pytest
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
from llk2_eltwise_common import OPS, apply_op, dest_format, flush_subnormals, to_src
from llk2_paths import cpp_source, include_dirs

OP = "OP-MATH-ELTWISE-BINARY-DEST-REUSE"
HEADERS = (
    "compute_api/eltwise_binary.h",
    "compute_api/copy.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
)
IMPLS = impl_params("fpu", *HEADERS)

F = DataFormat
# (in, out, dest_acc): L1 operand Float16_b / Bfp8_b / Float32; Dest operand in the kernel's Dest format.
FORMATS = [
    (F.Float16_b, F.Float16_b, DestAccumulation.No),
    (F.Float16_b, F.Float16_b, DestAccumulation.Yes),
    (F.Bfp8_b, F.Float16_b, DestAccumulation.No),
    (F.Float32, F.Float32, DestAccumulation.Yes),
]
FORMAT_IDS = [f"{i.name}_to_{o.name}-dest32_{d.name}" for i, o, d in FORMATS]
REUSE = {"dest_to_srca": 1, "dest_to_srcb": 2}
ULP_16 = 2  # as test_llk2_eltwise_binary.py


def golden_rm_for(op, reuse, a, b, in_fmt, dest_acc):
    d_fmt = dest_format(in_fmt, dest_acc)
    dest = quantize(
        to_src(a.rm, in_fmt), d_fmt, tiled=False
    )  # copy_tile through SrcA (TF32 for Float32)
    d, l1 = to_src(dest, in_fmt if in_fmt == F.Float32 else d_fmt), to_src(b.rm, in_fmt)
    r = apply_op(op, d, l1) if reuse == "dest_to_srca" else apply_op(op, l1, d)
    return flush_subnormals(quantize(r, d_fmt, tiled=False))


def run_reuse(impl, op, reuse, in_fmt, out_fmt, dest_acc, tiles, blocks):
    rows, cols = TILE_DIM * blocks, tiles * TILE_DIM
    a = make_operand(rows, cols, in_fmt, seed=0)
    b = make_operand(
        rows, cols, in_fmt, seed=1, dist=(0.25, 1.0) if op == "mul" else (-1.0, 1.0)
    )
    golden = golden_out(golden_rm_for(op, reuse, a, b, in_fmt, dest_acc), out_fmt)

    cfg = TestConfig(
        cpp_source("llk2_eltwise_binary_dest_reuse_test.cpp"),
        InputOutputFormat(in_fmt, out_fmt),
        templates=[
            LLK2_TEST_IMPL(impl),
            MATH_FIDELITY(MathFidelity.HiFi4),
            CPP_CONSTS(
                {"TILES": tiles, "BLOCKS": blocks, "OP": OPS[op], "REUSE": REUSE[reuse]}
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


def check(golden, res, out_fmt):
    return assert_matches(
        golden,
        res,
        out_fmt,
        exact=False,
        max_ulp=ULP_16 if out_fmt == F.Float16_b else None,
    )


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("op", list(OPS))
@pytest.mark.parametrize("reuse", list(REUSE))
@pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
def test_llk2_eltwise_binary_dest_reuse(impl, op, reuse, fmt):
    in_fmt, out_fmt, dest_acc = fmt
    golden, res, _ = run_reuse(impl, op, reuse, in_fmt, out_fmt, dest_acc, 2, 2)
    check(golden, res, out_fmt)
    equivalence(
        f"{OP}-{op}-{reuse}-{in_fmt.name}-{out_fmt.name}-{dest_acc.name}-2x2",
        impl,
        res,
        out_fmt,
        bitwise_expected=True,
    )


SHAPES = [(8, 2, DestAccumulation.No), (4, 3, DestAccumulation.Yes)]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize(
    "shape", SHAPES, ids=[f"tiles{t}xblocks{b}-dest32_{d.name}" for t, b, d in SHAPES]
)
def test_llk2_eltwise_binary_dest_reuse_shapes(impl, shape):
    tiles, blocks, dest_acc = shape
    golden, res, _ = run_reuse(
        impl, "sub", "dest_to_srcb", F.Float16_b, F.Float16_b, dest_acc, tiles, blocks
    )
    check(golden, res, F.Float16_b)


# ---- negative controls ----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_eltwise_binary_dest_reuse_negctl_slot_order(impl):
    """DEST_TO_SRCA sub (dest - l1) compared against the DEST_TO_SRCB golden (l1 - dest) must fail."""
    golden, res, (a, b) = run_reuse(
        impl, "sub", "dest_to_srca", F.Float16_b, F.Float16_b, DestAccumulation.No, 1, 1
    )
    check(golden, res, F.Float16_b)
    wrong = golden_out(
        golden_rm_for("sub", "dest_to_srcb", a, b, F.Float16_b, DestAccumulation.No),
        F.Float16_b,
    )
    assert_negative_control(wrong, res, F.Float16_b, exact=False, max_ulp=ULP_16)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_eltwise_binary_dest_reuse_negctl_dest_ignored(impl):
    """add with the Dest operand taken as zero (l1 alone) must fail (detects a reuse that never reads Dest)."""
    golden, res, (a, b) = run_reuse(
        impl, "add", "dest_to_srca", F.Float16_b, F.Float16_b, DestAccumulation.No, 1, 2
    )
    check(golden, res, F.Float16_b)
    assert_negative_control(
        golden_out(b.rm, F.Float16_b), res, F.Float16_b, exact=False, max_ulp=ULP_16
    )
