# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-TRIANGLE-SOLVE (CONTRACT.md §OP-SFPU-TRIANGLE-SOLVE): llk::vec_triangle_solve<vec_modifiers{.l_negated}>(
l, rhs, x) solves L X = RHS for one 32x32 tile by forward substitution on the SFPU. L is unit lower-triangular and is
read in place from L1 (a tile at a buffer front); only its strict lower part is read (unit diagonal implicit). With
.l_negated the tile holds -L below the diagonal. RHS is a Dest tile, X a different Dest tile. 32-bit Dest only.

LLK 1.0 usage reproduced: Qwen's chunked delta-rule kernels, triangle_solve_tile_init() +
triangle_solve_tile<DataFormat::Float32, /*L_NEGATED=*/true>(cb_l, 0, idst_in, idst_out) with fp32_dest_acc_en.

Golden: X = solve_triangular(L, RHS) in float64, L = I + strict_lower(T) (or I - strict_lower(T) when negated), T
the L1 tile as the format holds it. The diagonal and upper part of T hold NaN (Float32) or 3.0 so any read of them
shows. Bound: the componentwise forward-error bound of substitution, |X^ - X| <= g_32 |L^-1| |L| |X| with
g_32 = 32 u / (1 - 32 u), u = 2^-24, plus half an output ULP (pack rounding).
"""

from __future__ import annotations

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
    quantize,
    tilize,
    untilize,
)
from llk2_vec_common import run_vec_kernel

OP = "OP-SFPU-TRIANGLE-SOLVE"
HEADERS = (
    "compute_api/copy.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
    "compute_api/vec.h",
)
IMPLS = impl_params("vec", *HEADERS)

F = DataFormat
D = DestAccumulation
U = 2.0**-24
GAMMA = 32 * U / (1 - 32 * U)

# (id, format, l_negated, rhs kind, L scale, garbage on/above the diagonal, blocks)
CASES = [
    ("qwen_fp32_neg_identity", F.Float32, True, "identity", 0.25, "nan", 1),
    ("fp32_neg_random", F.Float32, True, "random", 0.25, "nan", 2),
    ("fp32_pos_random", F.Float32, False, "random", 0.25, "nan", 1),
    ("bf16_neg_random", F.Float16_b, True, "random", 0.25, "three", 1),
    # growth: all strict-lower entries 1 with negation -> L = I - lower(1), X = L^-1 has entries 2^(r-c-1): exact
    ("fp32_growth_exact", F.Float32, True, "identity", "ones", "nan", 1),
    # ill-conditioned: entries near +-1 make |L^-1| large; the componentwise bound still holds
    ("fp32_ill_conditioned", F.Float32, False, "random", 0.95, "three", 1),
]
CASE_IDS = [c[0] for c in CASES]


def _tile(fmt, rhs_kind, scale, garbage, blocks, seed):
    g = torch.Generator().manual_seed(seed)
    ts, rs = [], []
    for _ in range(blocks):
        if scale == "ones":
            t = torch.ones(TILE_DIM, TILE_DIM, dtype=torch.float64)
        else:
            t = (
                torch.rand(TILE_DIM, TILE_DIM, generator=g, dtype=torch.float64) * 2 - 1
            ) * scale
        upper = ~torch.ones(TILE_DIM, TILE_DIM, dtype=torch.bool).tril(-1)
        t[upper] = float("nan") if garbage == "nan" else 3.0
        ts.append(t)
        if rhs_kind == "identity":
            rs.append(torch.eye(TILE_DIM, dtype=torch.float64))
        else:
            rs.append(
                torch.rand(TILE_DIM, TILE_DIM, generator=g, dtype=torch.float64) * 8 - 4
            )
    return ts, rs


def _operand(tiles, fmt) -> Operand:
    """Blocks stacked by rows: [32 * blocks, 32], so tile b is the b-th tile in L1."""
    rows, cols = TILE_DIM * len(tiles), TILE_DIM
    tiled = quantize(tilize(torch.cat(tiles, dim=0), rows, cols), fmt)
    return Operand(
        rm=untilize(tiled, rows, cols), tiled=tiled, fmt=fmt, rows=rows, cols=cols
    )


def l_matrix(
    t: torch.Tensor, negated: bool, use_diag: bool = False, upper: bool = False
) -> torch.Tensor:
    s = torch.nan_to_num(t, nan=0.0)
    part = s.triu(1) if upper else s.tril(-1)
    m = -part if negated else part
    if use_diag:
        return m + torch.diag(torch.diagonal(s))
    return m + torch.eye(TILE_DIM, dtype=torch.float64)


def solve(t, rhs, negated, **kw) -> torch.Tensor:
    lm = l_matrix(t, negated, **kw)
    if kw.get("upper"):
        return torch.linalg.solve_triangular(lm, rhs, upper=True)
    return torch.linalg.solve_triangular(
        lm, rhs, upper=False, unitriangular=not kw.get("use_diag", False)
    )


def bound(t, negated, x) -> torch.Tensor:
    lm = l_matrix(t, negated)
    linv = torch.linalg.solve_triangular(
        lm, torch.eye(TILE_DIM, dtype=torch.float64), upper=False, unitriangular=True
    )
    return GAMMA * (linv.abs() @ (lm.abs() @ x.abs()))


def run_case(impl, case, seed=0):
    _, fmt, neg, rhs_kind, scale, garbage, blocks = case
    ts, rs = _tile(fmt, rhs_kind, scale, garbage, blocks, seed)
    lop, rop = _operand(ts, fmt), _operand(rs, fmt)
    res = run_vec_kernel(
        "llk2_sfpu_triangle_solve_test.cpp",
        impl,
        [rop, lop],
        fmt,
        D.Yes,
        {"BLOCKS": blocks, "L_NEG": int(neg)},
    )
    tq = [lop.rm[i * TILE_DIM : (i + 1) * TILE_DIM] for i in range(blocks)]
    rq = [rop.rm[i * TILE_DIM : (i + 1) * TILE_DIM] for i in range(blocks)]
    return tq, rq, res


def golden_tiled(tq, rq, neg, fmt, **kw):
    xs = [solve(t, r, neg, **kw) for t, r in zip(tq, rq)]
    return torch.cat([quantize(tilize(x, TILE_DIM, TILE_DIM), fmt) for x in xs]), xs


def check(impl, case, tq, rq, res, key):
    _, fmt, neg, *_ = case
    golden, xs = golden_tiled(tq, rq, neg, fmt)
    half_ulp = 2.0**-24 if fmt == F.Float32 else 2.0**-8
    tol = torch.cat(
        [
            tilize(bound(t, neg, x) + half_ulp * x.abs(), TILE_DIM, TILE_DIM)
            for t, x in zip(tq, xs)
        ]
    )
    err = (res - golden).abs()
    assert torch.isfinite(
        res
    ).all(), "non-finite X: the solve read the NaN diagonal / upper part"
    worst = float((err - tol).max())
    assert (
        worst <= 0.0
    ), f"componentwise bound exceeded by {worst} (max err {float(err.max())})"
    m = assert_matches(golden, res, fmt, exact=False, atol=float(tol.max()))
    equivalence(key, impl, res, fmt, bitwise_expected=False)
    return golden, m


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_llk2_sfpu_triangle_solve(impl, case):
    tq, rq, res = run_case(impl, case)
    golden, m = check(impl, case, tq, rq, res, f"{OP}-{case[0]}")
    if case[0] == "fp32_growth_exact":
        assert torch.equal(golden, res), "power-of-two inverse must be exact"


# ---- negative controls -----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_triangle_solve_negctl_sign(impl):
    """A negated-L solve compared against the golden that ignores the negation must fail."""
    case = CASES[1]
    tq, rq, res = run_case(impl, case)
    wrong, _ = golden_tiled(tq, rq, not case[2], case[1])
    assert_negative_control(wrong, res, case[1], exact=False, atol=1e-3)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_triangle_solve_negctl_diag(impl):
    """The golden that divides by the tile's diagonal (3.0 garbage) instead of the implicit unit must fail."""
    case = CASES[3]
    tq, rq, res = run_case(impl, case)
    wrong, _ = golden_tiled(tq, rq, case[2], case[1], use_diag=True)
    assert_negative_control(wrong, res, case[1], exact=False, atol=1e-2)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_triangle_solve_negctl_transposed(impl):
    """The golden that solves with the transposed (upper) part of a tile whose upper part is real data must fail."""
    case = ("fp32_pos_random_full", F.Float32, False, "random", 0.25, "three", 1)
    tq, rq, res = run_case(impl, case)
    tfull = [t.clone() for t in tq]
    for t in tfull:
        t.copy_(
            t.tril(-1) + t.tril(-1).T + torch.eye(TILE_DIM, dtype=torch.float64) * 3.0
        )
    wrong, _ = golden_tiled(tfull, rq, case[2], case[1], upper=True)
    assert_negative_control(wrong, res, case[1], exact=False, atol=1e-3)
