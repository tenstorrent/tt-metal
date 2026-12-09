# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-MATH-REDUCE (CONTRACT.md §OP-MATH-REDUCE): llk::reduce<reduce_modifiers{.kind, .dim = Row}>(in, scaler, acc).

LLK 1.0 usage reproduced: reduce_init<PoolType, REDUCE_ROW> + reduce_tile over the tiles of a tile row into one Dest
tile + pack_tile (pack reduce mask) + reduce_uninit; AVG = SUM with a 1/N scaler (tt-metal's reduce scaler).
Golden (LLK1 semantics, the harness's ReduceGolden layout): output tile column 0 = max_c(in[r, c] * s) (Max) or
s * sum_c in[r, c] (Sum); columns 1..31 zero.
"""

from __future__ import annotations

import os

import pytest
import torch
from helpers.llk_params import MathFidelity
from helpers.test_variant_parameters import MATH_FIDELITY
from llk2_common import (
    TILE_DIM,
    Operand,
    assert_matches,
    assert_negative_control,
    equivalence,
    golden_out,
    impl_params,
    make_operand,
    quantize,
    tilize,
)
from llk2_fpu_common import D, F, fmt_id, run_source

OP = "OP-MATH-REDUCE"
HEADERS = ("compute_api/reduce.h", "compute_api/dest.h", "compute_api/pack.h")
IMPLS = impl_params("fpu", *HEADERS)

FORMATS = [
    (F.Float16_b, F.Float16_b, D.No),
    (F.Float16_b, F.Float32, D.Yes),
    (F.Float32, F.Float32, D.Yes),
    (F.Bfp8_b, F.Float16_b, D.No),
    (F.Bfp8_b, F.Bfp8_b, D.No),
]
# (tile rows per block, row length in tiles, blocks)
SHAPES = [(1, 1, 1), (1, 4, 2), (2, 3, 2), (4, 2, 1)]
SHAPE_IDS = [f"br{r}_c{c}_blocks{b}" for r, c, b in SHAPES]
# (name, POOL, scaler as a function of the row length in datums)
KINDS = [
    ("max", 0, lambda n: 1.0),
    ("sum", 1, lambda n: 1.0),
    ("avg", 1, lambda n: 1.0 / n),
]


def scaler_operand(value, fmt) -> Operand:
    rm = (
        quantize(
            torch.full((TILE_DIM, TILE_DIM), value, dtype=torch.float64),
            fmt,
            tiled=False,
        )
        if fmt != F.Bfp8_b
        else torch.full((TILE_DIM, TILE_DIM), value, dtype=torch.float64)
    )
    return Operand(
        rm=rm,
        tiled=tilize(rm, TILE_DIM, TILE_DIM),
        fmt=fmt,
        rows=TILE_DIM,
        cols=TILE_DIM,
    )


def golden_reduce(x_rm, pool, scaler, col=0):
    rows = x_rm.shape[0]
    out = torch.zeros(rows, TILE_DIM, dtype=torch.float64)
    out[:, col] = (x_rm * scaler).amax(dim=1) if pool == 0 else x_rm.sum(dim=1) * scaler
    return out


def run_reduce(impl, in_fmt, out_fmt, dest_acc, br, c, blocks, pool, scaler, seed=0):
    x = make_operand(br * blocks * TILE_DIM, c * TILE_DIM, in_fmt, seed=seed)
    s = scaler_operand(scaler, in_fmt)
    res = run_source(
        "llk2_reduce_test.cpp",
        impl,
        in_fmt,
        out_fmt,
        dest_acc,
        {"BR": br, "C": c, "BLOCKS": blocks, "POOL": pool},
        x.device(),
        s.device(),
        x.tiles,
        1,
        br * blocks,
        extra_templates=[MATH_FIDELITY(MathFidelity.HiFi4)],
    )
    return x, res


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("kind", KINDS, ids=[k[0] for k in KINDS])
@pytest.mark.parametrize("fmt", FORMATS, ids=[fmt_id(*f) for f in FORMATS])
@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_llk2_reduce_row(impl, kind, fmt, shape):
    name, pool, scaler_of = kind
    in_fmt, out_fmt, dest_acc = fmt
    br, c, blocks = shape
    scaler = scaler_of(c * TILE_DIM)
    x, res = run_reduce(impl, in_fmt, out_fmt, dest_acc, br, c, blocks, pool, scaler)
    golden = golden_out(golden_reduce(x.rm, pool, scaler), out_fmt)
    assert_matches(
        golden,
        res,
        out_fmt,
        exact=(pool == 0 and in_fmt != F.Float32 and out_fmt != F.Bfp8_b),
    )
    equivalence(
        f"{OP}-{name}-{in_fmt.name}-{out_fmt.name}-{dest_acc.name}-{br}x{c}x{blocks}",
        impl,
        res,
        out_fmt,
        bitwise_expected=True,
    )


@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_reduce_max_scaled(impl):
    """Max with a scaler other than 1: CONTRACT.md says the scaler multiplies (LLK1 GMPOOL through SrcB)."""
    if os.environ.get("TT_METAL_SIMULATOR"):
        pytest.skip(
            "ttsim: tensix_gmpool supports only a 1.0 scaler (UnsupportedFunctionality); silicon only"
        )
    x, res = run_reduce(impl, F.Float16_b, F.Float16_b, D.No, 2, 2, 1, 0, 0.5)
    golden = golden_out(golden_reduce(x.rm, 0, 0.5), F.Float16_b)
    assert_matches(golden, res, F.Float16_b, exact=True)


# ---- negative controls ----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_reduce_negctl_wrong_kind(impl):
    """A max reduce compared against the sum golden must fail."""
    x, res = run_reduce(impl, F.Float16_b, F.Float16_b, D.No, 1, 2, 1, 0, 1.0)
    assert_matches(
        golden_out(golden_reduce(x.rm, 0, 1.0), F.Float16_b),
        res,
        F.Float16_b,
        exact=True,
    )
    assert_negative_control(
        golden_out(golden_reduce(x.rm, 1, 1.0), F.Float16_b), res, F.Float16_b
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_reduce_negctl_wrong_column(impl):
    """The row sums in column 1 instead of column 0 must fail (detects a misplaced / column reduce result)."""
    x, res = run_reduce(impl, F.Float16_b, F.Float16_b, D.No, 1, 2, 1, 1, 1.0)
    assert_negative_control(
        golden_out(golden_reduce(x.rm, 1, 1.0, col=1), F.Float16_b), res, F.Float16_b
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_reduce_negctl_missing_tile(impl):
    """A sum golden that forgets the last tile of each row (no accumulation across a row's tiles) must fail."""
    x, res = run_reduce(impl, F.Float16_b, F.Float16_b, D.No, 1, 3, 1, 1, 1.0)
    assert_negative_control(
        golden_out(golden_reduce(x.rm[:, : 2 * TILE_DIM], 1, 1.0), F.Float16_b),
        res,
        F.Float16_b,
    )
