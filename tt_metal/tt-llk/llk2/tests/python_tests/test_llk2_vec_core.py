# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-VEC-CORE (CONTRACT.md §OP-VEC-CORE) through vec_exp, Exact form: llk::vec_exp<vec_modifiers{.region,
.thread}>(acc) in place on a Dest tensor, between an LLK1 copy and pack.

LLK 1.0 usage reproduced: exp_tile_init<false>() + exp_tile<false>(idst, VectorMode::{RC,R,C}) on the math thread
inside tile_regs_acquire..commit, or exp_packthread_tile_init<false>() + exp_packthread_tile<false>(idst, mode) on
the pack thread after tile_regs_wait (then STALLWAIT pack on SFPU), as sdpa does. Region = VectorMode (All = RC,
TopFaces = R: faces 0/1, LeftFaces = C: faces 0/2); outside the region the datums keep their input value.

Golden: torch exp in fp32 of the input as the input format holds it, rounded to the output format; the datums
outside the region are the input. Thresholds: ULP vs that golden (sfpu_mapping.json declares no bound for exp, so
the bound is the one below, recorded in results_vec_group.json) plus the format's PCC; non-finite handling must
match (exp(+inf) = +inf, exp(-inf) = 0, NaN stays NaN; overflow to +inf).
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
from llk2_vec_common import (
    DEST_TILES,
    Region,
    Thread,
    region_mask,
    replace_nan,
    run_vec_kernel,
)

OP = "OP-VEC-CORE"
HEADERS = (
    "compute_api/copy.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
    "compute_api/vec.h",
)
IMPLS = impl_params("vec", *HEADERS)

F = DataFormat
D = DestAccumulation
# (in = out, dest_acc): Float16_b in a 16-bit and a 32-bit Dest, Float32 in a 32-bit Dest.
FORMATS = [(F.Float16_b, D.No), (F.Float16_b, D.Yes), (F.Float32, D.Yes)]
FORMAT_IDS = [f"{f.name}-dest32_{d.name}" for f, d in FORMATS]
# Max ULP of the result vs the fp32-exp golden rounded to the output format (in the output format's ULPs).
EXP_MAX_ULP = {F.Float16_b: 1, F.Float32: 2}  # LLK1 on ttsim: max 1 for both
DIST = (-8.0, 8.0)


def run_exp(
    impl,
    fmt,
    dest_acc,
    tiles,
    blocks,
    region=Region.All,
    thread=Thread.Math,
    edges=True,
    nan=False,
):
    """edges: the format's edge samples plus +-inf; nan: also NaN (kept out of the positive tests, see
    test_llk2_vec_core_exp_nan)."""
    src = make_operand(
        TILE_DIM * blocks,
        tiles * TILE_DIM,
        fmt,
        dist=DIST,
        edges=edges,
        nonfinite=edges,
    )
    if not nan:
        src = replace_nan(src, 7.0)
    res = run_vec_kernel(
        "llk2_vec_core_test.cpp",
        impl,
        [src],
        fmt,
        dest_acc,
        {
            "TILES": tiles,
            "BLOCKS": blocks,
            "REGION": region.value,
            "THREAD": thread.value,
        },
    )
    return src, res


def golden_exp(src, fmt, region):
    e = torch.exp(src.rm.to(torch.float32)).double()
    g = torch.where(region_mask(src.rows, src.cols, region), e, src.rm)
    return golden_out(g, fmt)


def check(impl, src, res, fmt, region, key):
    golden = golden_exp(src, fmt, region)
    m = assert_matches(golden, res, fmt, max_ulp=EXP_MAX_ULP[fmt])
    equivalence(key, impl, res, fmt, bitwise_expected=False)
    return golden, m


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
@pytest.mark.parametrize(
    "region", list(Region), ids=[f"region_{r.name}" for r in Region]
)
@pytest.mark.parametrize(
    "thread", list(Thread), ids=[f"thread_{t.name}" for t in Thread]
)
def test_llk2_vec_core_exp(impl, fmt, region, thread):
    in_fmt, dest_acc = fmt
    src, res = run_exp(impl, in_fmt, dest_acc, 2, 2, region, thread)
    check(
        impl,
        src,
        res,
        in_fmt,
        region,
        f"{OP}-exp-{in_fmt.name}-{dest_acc.name}-{region.name}-{thread.name}",
    )


SHAPES = [
    (1, 1),
    (4, 3),
    (8, 2),
]  # (tiles per block, blocks): one tile; a 32-bit Dest section; a 16-bit one


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
@pytest.mark.parametrize(
    "shape", SHAPES, ids=[f"tiles{t}xblocks{b}" for t, b in SHAPES]
)
def test_llk2_vec_core_exp_blocks(impl, fmt, shape):
    in_fmt, dest_acc = fmt
    tiles, blocks = shape
    if tiles > DEST_TILES[dest_acc]:
        pytest.skip("block larger than one Dest section in this Dest mode")
    src, res = run_exp(impl, in_fmt, dest_acc, tiles, blocks)
    check(
        impl,
        src,
        res,
        in_fmt,
        Region.All,
        f"{OP}-exp-{in_fmt.name}-{dest_acc.name}-{tiles}x{blocks}",
    )


# NaN in: torch (and IEEE) exp(NaN) = NaN. LLK1 exp_tile (Exact, ClampToNegative) does not propagate NaN on
# ttsim: 16-bit Dest -> +inf, Float16_b in a 32-bit Dest -> 0. Recorded as an LLK1-vs-golden finding (xfail, strict:
# an XPASS means LLK1 changed). Float32 in a 32-bit Dest propagates NaN and is a plain positive test.
NAN_XFAIL = pytest.mark.xfail(
    strict=True,
    reason="LLK1 finding: exp_tile(NaN) is +inf (16-bit Dest) / 0 (Float16_b in a 32-bit Dest), not NaN",
)
NAN_CASES = [
    pytest.param(FORMATS[0], marks=NAN_XFAIL, id=FORMAT_IDS[0]),
    pytest.param(FORMATS[1], marks=NAN_XFAIL, id=FORMAT_IDS[1]),
    pytest.param(FORMATS[2], id=FORMAT_IDS[2]),
]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", NAN_CASES)
def test_llk2_vec_core_exp_nan(impl, fmt):
    in_fmt, dest_acc = fmt
    src, res = run_exp(impl, in_fmt, dest_acc, 1, 1, nan=True)
    check(
        impl,
        src,
        res,
        in_fmt,
        Region.All,
        f"{OP}-exp-nan-{in_fmt.name}-{dest_acc.name}",
    )


# ---- negative controls -----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_vec_core_negctl_wrong_region(impl):
    """A TopFaces result compared against the LeftFaces golden must fail (detects a wrong VectorMode)."""
    src, res = run_exp(impl, F.Float16_b, D.No, 1, 1, Region.TopFaces, edges=False)
    check(impl, src, res, F.Float16_b, Region.TopFaces, f"{OP}-negctl-region")
    assert_negative_control(
        golden_exp(src, F.Float16_b, Region.LeftFaces),
        res,
        F.Float16_b,
        max_ulp=EXP_MAX_ULP[F.Float16_b],
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_vec_core_negctl_ulp_bound(impl):
    """One datum moved one ULP past the bound must fail the ULP rule (the bound is enforced, not just PCC)."""
    src, res = run_exp(impl, F.Float32, D.Yes, 1, 1, edges=False)
    golden, _ = check(impl, src, res, F.Float32, Region.All, f"{OP}-negctl-ulp")
    wrong = golden.clone()
    i = 100
    bits = (
        torch.tensor([float(res[i])], dtype=torch.float32).view(torch.int32)
        + EXP_MAX_ULP[F.Float32]
        + 1
    )
    wrong[i] = float(bits.view(torch.float32)[0])
    assert_negative_control(wrong, res, F.Float32, max_ulp=EXP_MAX_ULP[F.Float32])


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_vec_core_negctl_not_applied(impl):
    """The input itself (exp not applied) as the golden must fail."""
    src, res = run_exp(impl, F.Float16_b, D.No, 1, 1, edges=False)
    assert_negative_control(
        golden_out(src.rm, F.Float16_b),
        res,
        F.Float16_b,
        max_ulp=EXP_MAX_ULP[F.Float16_b],
    )
