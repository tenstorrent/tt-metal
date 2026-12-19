# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-REDUCE (CONTRACT.md §OP-SFPU-REDUCE): llk::vec_reduce<vec_modifiers{.reduce_kind, .reduce_dim}>(acc)
reduces every 32x32 tile of a Dest tensor in place on the SFPU: Col -> each column's result in datum row 0, Row ->
each row's result in datum column 0; the other datums are unspecified (not compared).

LLK 1.0 usage reproduced: Qwen's reduction/generic reduce.cpp through compute_kernel_lib::reduce: for Int32 / UInt32
MAX, MIN, SUM, Float16_b MIN and accurate Float32 the intra-tile finalize is sfpu_reduce_init<pool, fmt>() +
sfpu_reduce<pool, fmt, dim>(idst, /*ct_dim=*/1, /*rt_dim=*/1) after a copy_tile (the cross-tile fold is
binary_max/min/add: OP-SFPU-MAX / MIN / ADD).

Golden: torch max / min / sum over the 32 datums of each tile column (Col) or row (Row) of the input as the format
holds it; Int32 sum wraps modulo 2**32 (two's complement, as tt-metal holds Int32). Integer results and float max /
min are exact; float sum is compared with the order-free fp32 summation bound below (the SFPU adds in its own order).
"""

from __future__ import annotations

import enum

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation
from llk2_common import (
    TILE_DIM,
    Operand,
    assert_matches,
    assert_negative_control,
    equivalence,
    impl_params,
    make_operand,
    quantize,
    tilize,
    untilize,
)
from llk2_vec_common import run_vec_kernel, wrap_int

OP = "OP-SFPU-REDUCE"
HEADERS = (
    "compute_api/copy.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
    "compute_api/vec.h",
)
IMPLS = impl_params("vec", *HEADERS)

F = DataFormat
D = DestAccumulation


class Kind(enum.Enum):
    Sum = 0
    Max = 1
    Min = 2


class Dim(enum.Enum):
    Row = 0
    Col = 1


# (format, Dest mode, kinds): Qwen's SFPU reduce paths (is_sfpu_reduce_path): Int32 / UInt32 all kinds, Float16_b
# MIN, accurate Float32 all kinds.
FORMATS = [
    (F.Int32, D.Yes, [Kind.Sum, Kind.Max, Kind.Min]),
    (F.Float16_b, D.No, [Kind.Min]),
    (F.Float32, D.Yes, [Kind.Sum, Kind.Max, Kind.Min]),
    (F.UInt32, D.Yes, [Kind.Max, Kind.Min]),
]
CASES = [(f, d, k, dim) for f, d, ks in FORMATS for k in ks for dim in Dim]
CASE_IDS = [f"{f.name}-dest32_{d.name}-{k.name}-{dim.name}" for f, d, k, dim in CASES]
# Float sum: SFPU add order is unspecified, so the bound is the order-free fp32 summation bound
# |err| <= (n-1) * 2^-24 * sum|x| with n = 32, taken over the worst reduced line (2^-19 >= 31 * 2^-24).
SUM_ABS_FACTOR = {F.Float32: 2.0**-19}
DIST = {
    F.Int32: (-(2**31) + 1, 2**31 - 1),
    F.Float16_b: (-100.0, 100.0),
    F.Float32: (-100.0, 100.0),
}


def make_input(fmt, kind, tiles, blocks, seed=0) -> Operand:
    op = make_operand(
        TILE_DIM * blocks,
        tiles * TILE_DIM,
        fmt,
        dist=DIST.get(fmt, (-1.0, 1.0)),
        seed=seed,
    )
    rm = op.rm.clone()
    if fmt == F.Int32:
        if kind is Kind.Sum:
            rm = (
                torch.remainder(rm, 2.0**27) - 2.0**26
            )  # mostly in range; edges below force a wrap
        rm[0, :4] = torch.tensor(
            [2**31 - 1, 2**31 - 1, -(2**31), -1], dtype=torch.float64
        )  # extremes, wrap
        rm[5, 3] = -(2**31)  # INT32_MIN inside a column (issue #49803 path)
        rm[7, 0:2] = torch.tensor([2**31 - 1, -(2**31)], dtype=torch.float64)
    elif fmt == F.UInt32:
        rm[0, :3] = torch.tensor([2**32 - 2, 2**31, 2**31 - 1], dtype=torch.float64)
    else:
        # A sum line holding +-3e38 cancels catastrophically under any fp32 order; sums use +-1e3 instead so the
        # order-free bound (taken over the worst line) stays tight for every other line.
        big = 1.0e3 if kind is Kind.Sum else 3.0e38
        e = torch.tensor(
            [0.0, -0.0, 1e-30, -1e-30, big, -big, 1.0, -1.0], dtype=torch.float64
        )
        rm[3, : len(e)] = e
        rm[: len(e), 9] = e  # one column and one row with the extremes
    tiled = quantize(tilize(rm, op.rows, op.cols), fmt)
    return Operand(
        rm=untilize(tiled, op.rows, op.cols),
        tiled=tiled,
        fmt=fmt,
        rows=op.rows,
        cols=op.cols,
    )


def golden_and_mask(src: Operand, kind: Kind, dim: Dim):
    """Row-major golden of the full tensor (zeros where unspecified) and the mask of the compared datums."""
    rows, cols = src.rows, src.cols
    x = src.rm.reshape(
        rows // TILE_DIM, TILE_DIM, cols // TILE_DIM, TILE_DIM
    )  # TY, r, TX, c
    axis = 1 if dim is Dim.Col else 3
    if src.fmt not in (F.Int32, F.UInt32, F.UInt16):
        x = x.to(torch.float32).double()
    if kind is Kind.Sum:
        r = x.sum(dim=axis, keepdim=True)
        if src.fmt in (F.Int32, F.UInt32):
            r = wrap_int(r, src.fmt)
    elif kind is Kind.Max:
        r = x.amax(dim=axis, keepdim=True)
    else:
        r = x.amin(dim=axis, keepdim=True)
    g = torch.zeros_like(x)
    m = torch.zeros_like(x, dtype=torch.bool)
    if dim is Dim.Col:
        g[:, 0:1, :, :] = r
        m[:, 0:1, :, :] = True
    else:
        g[:, :, :, 0:1] = r
        m[:, :, :, 0:1] = True
    g = g.reshape(rows, cols)
    m = m.reshape(rows, cols)
    gq = (
        quantize(tilize(g, rows, cols), src.fmt)
        if src.fmt not in (F.Int32, F.UInt32)
        else tilize(g, rows, cols)
    )
    return gq, tilize(m.double(), rows, cols).bool()


def run_reduce(impl, case, tiles=2, blocks=1, seed=0):
    fmt, dest_acc, kind, dim = case
    src = make_input(fmt, kind, tiles, blocks, seed=seed)
    res = run_vec_kernel(
        "llk2_sfpu_reduce_test.cpp",
        impl,
        [src],
        fmt,
        dest_acc,
        {"TILES": tiles, "BLOCKS": blocks, "KIND": kind.value, "DIM": dim.value},
    )
    return src, res


def check(impl, case, src, res, key):
    fmt, _, kind, dim = case
    golden, mask = golden_and_mask(src, kind, dim)
    factor = SUM_ABS_FACTOR.get(fmt) if kind is Kind.Sum else None
    if factor is None:
        m = assert_matches(golden[mask], res[mask], fmt, exact=True)
    else:
        absx = src.rm.abs().reshape(
            src.rows // TILE_DIM, TILE_DIM, src.cols // TILE_DIM, TILE_DIM
        )
        worst = float(absx.sum(dim=1 if dim is Dim.Col else 3).max())
        m = assert_matches(
            golden[mask], res[mask], fmt, exact=False, atol=factor * worst
        )
    equivalence(key, impl, res[mask], fmt, bitwise_expected=False)
    return golden, mask, m


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_llk2_sfpu_reduce(impl, case):
    fmt, dest_acc, _, _ = case
    src, res = run_reduce(impl, case, tiles=2, blocks=2)
    check(impl, case, src, res, f"{OP}-{CASE_IDS[CASES.index(case)]}")


# ---- negative controls -----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_reduce_negctl_wrong_dim(impl):
    """A Col reduce compared against the Row golden (on the Col mask) must fail."""
    case = (F.Int32, D.Yes, Kind.Min, Dim.Col)
    src, res = run_reduce(impl, case)
    _, mask, _ = check(impl, case, src, res, f"{OP}-negctl-dim")
    wrong, _ = golden_and_mask(src, Kind.Min, Dim.Row)
    rows_golden = wrong.clone()
    # Row golden placed where the Col results are compared (datum (0, c) <- min of row c of the tile)
    assert_negative_control(rows_golden[mask], res[mask], F.Int32, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_reduce_negctl_wrong_kind(impl):
    """A Max reduce compared against the Min golden must fail."""
    case = (F.Float32, D.Yes, Kind.Max, Dim.Row)
    src, res = run_reduce(impl, case)
    golden, mask = golden_and_mask(src, Kind.Min, Dim.Row)
    assert_negative_control(golden[mask], res[mask], F.Float32, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_reduce_negctl_no_wrap(impl):
    """An Int32 sum compared against the unwrapped (int64) sum must fail on the overflowing column."""
    case = (F.Int32, D.Yes, Kind.Sum, Dim.Col)
    src, res = run_reduce(impl, case)
    x = src.rm.reshape(1, TILE_DIM, -1, TILE_DIM)
    r = x.sum(dim=1, keepdim=True)
    g = torch.zeros_like(x)
    g[:, 0:1] = r
    golden = tilize(g.reshape(src.rows, src.cols), src.rows, src.cols)
    _, mask = golden_and_mask(src, Kind.Sum, Dim.Col)
    assert_negative_control(golden[mask], res[mask], F.Int32, exact=True)
