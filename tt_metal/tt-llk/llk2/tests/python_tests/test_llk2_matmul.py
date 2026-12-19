# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-MATH-MATMUL (CONTRACT.md §OP-MATH-MATMUL): llk::matmul<matmul_modifiers{.transpose_in1}>(in0, in1, acc), pack.

LLK 1.0 usage reproduced: mm_block_init + matmul_block over KT (rt x ct x kt = tensor shapes; mm_init's transpose
-> .transpose_in1) inside tile_regs_acquire..commit, pack_tile. Golden: the harness's MatmulGolden (models the
kernel's math fidelity: per-pass mantissa masks of SrcA/SrcB), fed the operands as the input format holds them.
"""

from __future__ import annotations

import pytest
import torch
from helpers.golden_generators import MatmulGolden, get_golden_generator
from helpers.llk_params import MathFidelity
from helpers.test_variant_parameters import MATH_FIDELITY
from llk2_common import (
    TILE_DIM,
    assert_matches,
    assert_negative_control,
    equivalence,
    golden_out,
    impl_params,
    make_operand,
)
from llk2_fpu_common import D, F, fmt_id, run_source, transpose_tiles

OP = "OP-MATH-MATMUL"
HEADERS = ("compute_api/matmul.h", "compute_api/dest.h", "compute_api/pack.h")
IMPLS = impl_params("fpu", *HEADERS)

# (in, out, dest_acc): boundary formats; Float32 only with a 32-bit Dest.
FORMATS = [
    (F.Float16_b, F.Float16_b, D.No),
    (F.Float16_b, F.Float32, D.Yes),
    (F.Float32, F.Float32, D.Yes),
    (F.Bfp8_b, F.Float16_b, D.No),
    (F.Bfp8_b, F.Bfp8_b, D.No),
]
# (rt, ct, kt): one tile; square 2x2 with K=2; a wide row with K=3; a full 16-bit Dest section.
SHAPES = [(1, 1, 1), (2, 2, 2), (1, 4, 3), (2, 4, 1)]
SHAPE_IDS = [f"rt{r}_ct{c}_kt{k}" for r, c, k in SHAPES]


def golden_matmul(a, b, out_fmt, fidelity, transpose_in1):
    """[M, N] golden (row-major, float64) of a.rm @ b.rm (each in1 tile transposed for .transpose_in1)."""
    b_rm = transpose_tiles(b.rm) if transpose_in1 else b.rm
    # The operands already hold exactly what the input format holds (Bfp8_b quantized); hand them to the golden as
    # Float32 values (lossless for every input here) so it does not re-quantize them.
    res = get_golden_generator(MatmulGolden)(
        a.rm.flatten().to(torch.float32),
        b_rm.flatten().to(torch.float32),
        out_fmt,
        fidelity,
        input_A_dimensions=[a.rows, a.cols],
        input_B_dimensions=[b.rows, b.cols],
        tilize=False,
        input_A_format=F.Float32,
        input_B_format=F.Float32,
    )
    return res.double().reshape(a.rows, b.cols)


def run_matmul(
    impl, in_fmt, out_fmt, dest_acc, rt, ct, kt, fidelity, transpose_in1=False
):
    a = make_operand(rt * TILE_DIM, kt * TILE_DIM, in_fmt, seed=1)
    b = make_operand(kt * TILE_DIM, ct * TILE_DIM, in_fmt, seed=2)
    res = run_source(
        "llk2_matmul_test.cpp",
        impl,
        in_fmt,
        out_fmt,
        dest_acc,
        {"RT": rt, "CT": ct, "KT": kt, "TRANSPOSE": transpose_in1},
        a.device(),
        b.device(),
        a.tiles,
        b.tiles,
        rt * ct,
        extra_templates=[MATH_FIDELITY(fidelity)],
    )
    return a, b, res


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", FORMATS, ids=[fmt_id(*f) for f in FORMATS])
@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_llk2_matmul(impl, fmt, shape):
    in_fmt, out_fmt, dest_acc = fmt
    rt, ct, kt = shape
    if rt * ct > (4 if dest_acc == D.Yes else 8):
        pytest.skip("output block larger than one Dest section in this Dest mode")
    fid = MathFidelity.HiFi4
    a, b, res = run_matmul(impl, in_fmt, out_fmt, dest_acc, rt, ct, kt, fid)
    golden = golden_out(golden_matmul(a, b, out_fmt, fid, False), out_fmt)
    assert_matches(golden, res, out_fmt)
    equivalence(
        f"{OP}-{in_fmt.name}-{out_fmt.name}-{dest_acc.name}-{rt}x{ct}x{kt}",
        impl,
        res,
        out_fmt,
        bitwise_expected=True,
    )


FIDELITIES = [MathFidelity.LoFi, MathFidelity.HiFi2, MathFidelity.HiFi3]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fidelity", FIDELITIES, ids=[f.name for f in FIDELITIES])
def test_llk2_matmul_fidelity(impl, fidelity):
    """The kernel fidelity (LLK2_MATH_FIDELITY) reaches the FPU: the golden models each fidelity's passes."""
    a, b, res = run_matmul(impl, F.Float16_b, F.Float16_b, D.No, 2, 2, 2, fidelity)
    golden = golden_out(golden_matmul(a, b, F.Float16_b, fidelity, False), F.Float16_b)
    assert_matches(golden, res, F.Float16_b)
    equivalence(
        f"{OP}-fidelity-{fidelity.name}", impl, res, F.Float16_b, bitwise_expected=True
    )


TRANSPOSE_FORMATS = [FORMATS[0], FORMATS[2]]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize(
    "fmt", TRANSPOSE_FORMATS, ids=[fmt_id(*f) for f in TRANSPOSE_FORMATS]
)
def test_llk2_matmul_transpose_in1(impl, fmt):
    in_fmt, out_fmt, dest_acc = fmt
    fid = MathFidelity.HiFi4
    a, b, res = run_matmul(
        impl, in_fmt, out_fmt, dest_acc, 2, 2, 2, fid, transpose_in1=True
    )
    golden = golden_out(golden_matmul(a, b, out_fmt, fid, True), out_fmt)
    assert_matches(golden, res, out_fmt)
    equivalence(
        f"{OP}-transpose-{in_fmt.name}", impl, res, out_fmt, bitwise_expected=True
    )


# ---- negative controls ----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_matmul_negctl_missing_k_step(impl):
    """A golden that drops the last K step (no accumulation over K) must fail."""
    fid = MathFidelity.HiFi4
    a, b, res = run_matmul(impl, F.Float16_b, F.Float16_b, D.No, 2, 2, 2, fid)
    assert_matches(
        golden_out(golden_matmul(a, b, F.Float16_b, fid, False), F.Float16_b),
        res,
        F.Float16_b,
    )
    a1 = type(a)(
        rm=a.rm[:, :TILE_DIM].contiguous(),
        tiled=a.tiled,
        fmt=a.fmt,
        rows=a.rows,
        cols=TILE_DIM,
    )
    b1 = type(b)(
        rm=b.rm[:TILE_DIM, :].contiguous(),
        tiled=b.tiled,
        fmt=b.fmt,
        rows=TILE_DIM,
        cols=b.cols,
    )
    wrong = golden_out(golden_matmul(a1, b1, F.Float16_b, fid, False), F.Float16_b)
    assert_negative_control(wrong, res, F.Float16_b)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_matmul_negctl_transposed_in1(impl):
    """A plain matmul compared against the .transpose_in1 golden must fail (detects a stray in1 transpose)."""
    fid = MathFidelity.HiFi4
    a, b, res = run_matmul(impl, F.Float16_b, F.Float16_b, D.No, 1, 1, 1, fid)
    wrong = golden_out(golden_matmul(a, b, F.Float16_b, fid, True), F.Float16_b)
    assert_negative_control(wrong, res, F.Float16_b)
