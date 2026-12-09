# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-VEC-TERNARY-CORE (CONTRACT.md §OP-VEC-TERNARY-CORE, deviation D-10) through vec_where: llk::vec_where(acc =
condition, on_true, on_false) in place, three Dest operands, between LLK1 copies and pack.

LLK 1.0 usage reproduced: copy_tile x 3, where_tile_init() + where_tile<fmt>(idst0, idst1, idst2, odst = idst0)
(Blackhole: one 32-row call, VectorMode::None). Golden: torch.where(cond != 0, on_true, on_false) on the inputs as
the format holds them; a pure selection, so exact, with non-finite values in all three operands (NaN in the condition
selects on_true, -0.0 selects on_false).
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
from llk2_vec_common import DEST_TILES, replace_nan, run_vec_kernel, with_zeros

OP = "OP-VEC-TERNARY-CORE"
HEADERS = (
    "compute_api/copy.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
    "compute_api/vec.h",
)
IMPLS = impl_params("vec", *HEADERS)

F = DataFormat
D = DestAccumulation
FORMATS = [(F.Float16_b, D.No), (F.Float32, D.Yes), (F.Int32, D.Yes)]
FORMAT_IDS = [f"{f.name}-dest32_{d.name}" for f, d in FORMATS]


def run_where(impl, fmt, dest_acc, tiles, blocks, edges=True, nan=False):
    """edges: edge samples plus +-inf; nan: also NaN (its own case, test_llk2_vec_ternary_core_where_nan)."""
    shape = (TILE_DIM * blocks, tiles * TILE_DIM)

    def operand(seed, **kw):
        op = make_operand(*shape, fmt, seed=seed, edges=edges, nonfinite=edges, **kw)
        return op if nan else replace_nan(op, 5.0)

    cond = with_zeros(operand(0))
    on_true = operand(1, dist=(-100.0, 100.0))
    on_false = operand(2, dist=(-100.0, 100.0))
    res = run_vec_kernel(
        "llk2_vec_ternary_core_test.cpp",
        impl,
        [cond, on_true, on_false],
        fmt,
        dest_acc,
        {"TILES": tiles, "BLOCKS": blocks},
    )
    return cond, on_true, on_false, res


def golden_where(cond, on_true, on_false, fmt):
    return golden_out(torch.where(cond.rm != 0, on_true.rm, on_false.rm), fmt)


SHAPES = [
    (1, 1),
    (1, 3),
    (2, 2),
]  # cond + on_true + on_false take 3*TILES Dest tiles of a section


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
@pytest.mark.parametrize(
    "shape", SHAPES, ids=[f"tiles{t}xblocks{b}" for t, b in SHAPES]
)
def test_llk2_vec_ternary_core_where(impl, fmt, shape):
    in_fmt, dest_acc = fmt
    tiles, blocks = shape
    if 3 * tiles > DEST_TILES[dest_acc]:
        pytest.skip(
            "cond + on_true + on_false larger than one Dest section in this Dest mode"
        )
    c, t, f, res = run_where(impl, in_fmt, dest_acc, tiles, blocks)
    assert_matches(golden_where(c, t, f, in_fmt), res, in_fmt, exact=True)
    equivalence(
        f"{OP}-where-{in_fmt.name}-{dest_acc.name}-{tiles}x{blocks}",
        impl,
        res,
        in_fmt,
        bitwise_expected=True,
    )


# NaN in all three operands (cond NaN selects on_true; both branches NaN there). LLK1 on ttsim, Float16_b in a
# 16-bit Dest: the NaN comes out as -inf (copy_tile + where_tile; bf16 NaN not preserved through the 16-bit Dest
# path). Recorded as an LLK1-vs-golden finding (xfail strict). Float32 / Int32 in a 32-bit Dest pass.
NAN_CASES = [
    pytest.param(
        FORMATS[0],
        id=FORMAT_IDS[0],
        marks=pytest.mark.xfail(
            strict=True,
            reason="LLK1 finding: bf16 NaN through copy_tile + where_tile in a 16-bit Dest comes out -inf",
        ),
    ),
    pytest.param(FORMATS[1], id=FORMAT_IDS[1]),
]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", NAN_CASES)
def test_llk2_vec_ternary_core_where_nan(impl, fmt):
    in_fmt, dest_acc = fmt
    c, t, f, res = run_where(impl, in_fmt, dest_acc, 1, 1, nan=True)
    assert_matches(golden_where(c, t, f, in_fmt), res, in_fmt, exact=True)


# ---- negative controls -----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_vec_ternary_core_negctl_swapped_branches(impl):
    """on_true / on_false swapped in the golden must fail."""
    c, t, f, res = run_where(impl, F.Float16_b, D.No, 1, 1)
    assert_negative_control(
        golden_where(c, f, t, F.Float16_b), res, F.Float16_b, exact=True
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_vec_ternary_core_negctl_always_true(impl):
    """Ignoring the condition (on_true everywhere) must fail."""
    _, t, _, res = run_where(impl, F.Int32, D.Yes, 1, 1, edges=False)
    assert_negative_control(golden_out(t.rm, F.Int32), res, F.Int32, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_vec_ternary_core_negctl_nan_branch(impl):
    """A NaN selected by the golden where the result has a finite value must fail (non-finite handling is checked)."""
    c, t, f, res = run_where(impl, F.Float32, D.Yes, 1, 1, nan=True)
    wrong = golden_where(c, t, f, F.Float32).clone()
    i = int(torch.isfinite(wrong).nonzero()[0])
    wrong[i] = float("nan")
    assert_negative_control(wrong, res, F.Float32, exact=True)
