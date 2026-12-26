# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-VEC-BINARY-CORE (CONTRACT.md §OP-VEC-BINARY-CORE, deviation D-09) through vec_add / vec_mul on float Dest
tensors: llk::vec_<op>(acc, other) in place, both operands in Dest, between LLK1 copies and pack.

LLK 1.0 usage reproduced: copy_tile x 2, add_binary_tile_init() + add_binary_tile(idst0, idst1, odst = idst0) and
mul_binary_tile_init() + mul_binary_tile(...), VectorMode::RC, APPROX = false, default DstRoundingMode.
Golden: the fp32 sum / product (torch float32, subnormals flushed) of the inputs as the input format holds them,
narrowed as LLK1 stores it: in a 16-bit Dest add truncates to bf16 (SFPSTORE default) and mul rounds to nearest even
(mul_binary_tile's software RNE); in a 32-bit Dest the fp32 result is packed to the output format.
"""

from __future__ import annotations

import enum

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
    tilize,
)
from llk2_vec_common import DEST_TILES, bf16_rne, bf16_truncate, ftz32, run_vec_kernel

OP = "OP-VEC-BINARY-CORE"
HEADERS = (
    "compute_api/copy.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
    "compute_api/vec.h",
)
IMPLS = impl_params("vec", *HEADERS)

F = DataFormat
D = DestAccumulation


class BinOp(enum.Enum):
    add = 0
    mul = 1


FORMATS = [(F.Float16_b, D.No), (F.Float16_b, D.Yes), (F.Float32, D.Yes)]
FORMAT_IDS = [f"{f.name}-dest32_{d.name}" for f, d in FORMATS]
# Max ULP vs the golden (output format ULPs); 0 = exact. Float16_b in a 32-bit Dest: the packer's fp32 -> bf16
# narrowing is neither RNE nor truncation on every datum (LLK1 on ttsim: up to 1 bf16 ULP vs RNE on ~11% of add and
# ~0.5% of mul results; vs truncation ~35-50%), so that case is PCC + 1 ULP.
MAX_ULP = {(F.Float16_b, D.No): 0, (F.Float16_b, D.Yes): 1, (F.Float32, D.Yes): 0}


def run_binop(impl, op, fmt, dest_acc, tiles, blocks, edges=True):
    a = make_operand(
        TILE_DIM * blocks, tiles * TILE_DIM, fmt, dist=(-4.0, 4.0), seed=0, edges=edges
    )
    b = make_operand(
        TILE_DIM * blocks, tiles * TILE_DIM, fmt, dist=(-4.0, 4.0), seed=1, edges=edges
    )
    res = run_vec_kernel(
        "llk2_vec_binary_core_test.cpp",
        impl,
        [a, b],
        fmt,
        dest_acc,
        {"TILES": tiles, "BLOCKS": blocks, "BINOP": op.value},
    )
    return a, b, res


def golden_binop(a, b, op, fmt, dest_acc):
    x, y = ftz32(a.rm.to(torch.float32)), ftz32(b.rm.to(torch.float32))
    r = ftz32(x + y if op is BinOp.add else x * y)
    if dest_acc == D.No:  # 16-bit Dest: the SFPU store narrows to bf16
        g = bf16_truncate(r) if op is BinOp.add else bf16_rne(r)
        return tilize(g, a.rows, a.cols)
    return golden_out(r.double(), fmt)


def check(impl, op, a, b, res, fmt, dest_acc, key):
    golden = golden_binop(a, b, op, fmt, dest_acc)
    bound = MAX_ULP[(fmt, dest_acc)]
    assert_matches(golden, res, fmt, exact=bound == 0, max_ulp=bound or None)
    equivalence(key, impl, res, fmt, bitwise_expected=False)
    return golden


SHAPES = [(1, 1), (2, 3), (4, 2)]  # acc + other take 2*TILES Dest tiles of a section


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("op", list(BinOp), ids=[f"vec_{o.name}" for o in BinOp])
@pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
@pytest.mark.parametrize(
    "shape", SHAPES, ids=[f"tiles{t}xblocks{b}" for t, b in SHAPES]
)
def test_llk2_vec_binary_core(impl, op, fmt, shape):
    in_fmt, dest_acc = fmt
    tiles, blocks = shape
    if 2 * tiles > DEST_TILES[dest_acc]:
        pytest.skip("acc + other larger than one Dest section in this Dest mode")
    a, b, res = run_binop(impl, op, in_fmt, dest_acc, tiles, blocks)
    check(
        impl,
        op,
        a,
        b,
        res,
        in_fmt,
        dest_acc,
        f"{OP}-{op.name}-{in_fmt.name}-{dest_acc.name}-{tiles}x{blocks}",
    )


# ---- negative controls -----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_vec_binary_core_negctl_wrong_op(impl):
    """An add result compared against the mul golden must fail."""
    a, b, res = run_binop(impl, BinOp.add, F.Float16_b, D.No, 1, 1, edges=False)
    check(impl, BinOp.add, a, b, res, F.Float16_b, D.No, f"{OP}-negctl-op")
    assert_negative_control(
        golden_binop(a, b, BinOp.mul, F.Float16_b, D.No), res, F.Float16_b, exact=True
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_vec_binary_core_negctl_rounding(impl):
    """A 16-bit-Dest add compared against the RNE-narrowed sum (instead of LLK1's truncation) must fail: the exact
    rule sees the one-ULP narrowing difference."""
    a, b, res = run_binop(impl, BinOp.add, F.Float16_b, D.No, 1, 1, edges=False)
    r = ftz32(a.rm.to(torch.float32) + b.rm.to(torch.float32))
    wrong = tilize(bf16_rne(r), a.rows, a.cols)
    assert_negative_control(wrong, res, F.Float16_b, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_vec_binary_core_negctl_swapped_tiles(impl):
    """Blocks out of order must fail (detects other read from the wrong Dest tile)."""
    a, b, res = run_binop(impl, BinOp.mul, F.Float32, D.Yes, 1, 2, edges=False)
    golden = golden_binop(a, b, BinOp.mul, F.Float32, D.Yes)
    assert_negative_control(
        torch.cat([golden[1024:], golden[:1024]]), res, F.Float32, exact=True
    )
