# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Blackhole edge-stimuli checks for the SFPU erfinv kernel, against torch.erfinv in float64.

Float32 (32-bit Dest) is checked on special values, signed zeros, subnormal inputs, small |x|, the
mid range, the tail 1 - k * 2^-24 and tile-boundary placement. Float16_b (16-bit Dest) is checked on
the same classes with bf16-sized tolerances.
"""

import pytest
import torch
from conftest import skip_for_quasar, skip_for_wormhole
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import (
    ApproximationMode,
    DestAccumulation,
    FastMode,
    MathOperation,
)
from test_eltwise_unary_sfpu import eltwise_unary_sfpu

pytestmark = [skip_for_quasar, skip_for_wormhole]

TILE = 1024
FP32_TOL = 3e-4  # mid range and tile constants, float32
BF16_TOL = 1.2e-2  # gross-error guard, ~3x the bf16 rounding floor
SMALL_X_TOL = 1e-4  # float32, 1e-20 <= |x| <= 1e-2
INF = float("inf")
NAN = float("nan")


def _run(
    values: torch.Tensor, fmt: DataFormat, dest_acc: DestAccumulation
) -> torch.Tensor:
    """Runs erfinv over `values` (padded with 0 to whole 4-tile chunks) and returns float32 results."""
    chunk = 4 * TILE
    dtype = torch.float32 if fmt == DataFormat.Float32 else torch.bfloat16
    padded = torch.cat(
        [values.to(dtype), torch.zeros((-len(values)) % chunk, dtype=dtype)]
    )
    out = []
    for i in range(0, len(padded), chunk):
        src = padded[i : i + chunk]
        res = eltwise_unary_sfpu(
            formats=InputOutputFormat(fmt, fmt),
            dest_acc=dest_acc,
            approx_mode=ApproximationMode.No,
            mathop=MathOperation.Erfinv,
            fast_mode=FastMode.No,
            input_dimensions=[64, 64],
            src_A=src,
            src_B=torch.zeros_like(src),
            unpack_to_dest=(dest_acc == DestAccumulation.Yes),
            check_golden=False,
        )
        out.append(torch.tensor(res, dtype=torch.float32))
    return torch.cat(out)[: len(values)]


def _rel_err(got: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    want = torch.erfinv(x.double())
    return ((got.double() - want).abs() / want.abs()).float()


FP32 = (DataFormat.Float32, DestAccumulation.Yes)
BF16 = (DataFormat.Float16_b, DestAccumulation.No)
CELLS = [FP32, BF16]
CELL_IDS = ["Float32-acc_Yes", "Float16_b-acc_No"]


def _quantize(x: torch.Tensor, fmt: DataFormat) -> torch.Tensor:
    return x.to(torch.float32 if fmt == DataFormat.Float32 else torch.bfloat16).float()


@pytest.mark.parametrize("cell", CELLS, ids=CELL_IDS)
def test_erfinv_signed_zeros(cell):
    """erfinv(+-0) = +-0. 32-bit Dest keeps the sign; the 16-bit Dest path returns +0 for -0 (the
    bf16 unpack flushes the sign), so only the value is checked there."""
    fmt, acc = cell
    got = _run(torch.tensor([0.0, -0.0] * 8), fmt, acc)
    assert (got == 0).all(), got
    if fmt == DataFormat.Float32:
        assert torch.equal(
            torch.signbit(got), torch.tensor([False, True] * 8)
        ), "sign of zero not preserved"


@pytest.mark.parametrize("cell", CELLS, ids=CELL_IDS)
def test_erfinv_unit_boundary(cell):
    """erfinv(+-1) = +-inf."""
    fmt, acc = cell
    got = _run(torch.tensor([1.0, -1.0] * 8), fmt, acc)
    assert torch.equal(got, torch.tensor([INF, -INF] * 8)), got


def test_erfinv_out_of_domain_fp32():
    """|x| > 1, +-inf and NaN give NaN in 32-bit Dest."""
    got = _run(
        torch.tensor([1.5, -1.5, 2.0, -2.0, 1.0000001, -1.0000001, INF, -INF, NAN] * 2),
        *FP32,
    )
    assert torch.isnan(got).all(), got


def test_erfinv_out_of_domain_bf16():
    """16-bit Dest: |x| > 1, +-inf and NaN come back non-finite (inf or NaN)."""
    got = _run(torch.tensor([1.5, -1.5, 2.0, -2.0, INF, -INF, NAN] * 2), *BF16)
    assert (~torch.isfinite(got)).all(), got


def test_erfinv_subnormal_inputs_fp32():
    """Subnormal and near-underflow inputs: result is a tiny value or zero, never garbage."""
    x = torch.tensor(
        [1e-38, -1e-38, 6e-39, -6e-39, 1e-40, -1e-40, 1.17549435e-38, -1.17549435e-38]
    )
    got = _run(x, *FP32)
    assert torch.isfinite(got).all(), got
    assert (got.abs() <= 1e-37).all(), got
    nonzero = (
        got != 0
    )  # an all-zero output is accepted, so the sign check can be vacuous
    assert (torch.sign(got[nonzero]) == torch.sign(x[nonzero])).all(), "sign flipped"


@pytest.mark.parametrize("cell", CELLS, ids=CELL_IDS)
def test_erfinv_small_magnitude(cell):
    """1e-20 <= |x| <= 1e-2: relative error stays small."""
    fmt, acc = cell
    small = torch.logspace(-20, -2, 600)
    x = _quantize(torch.cat([small, -small]), fmt)
    got = _run(x, fmt, acc)
    err = _rel_err(got, x)
    bound = SMALL_X_TOL if fmt == DataFormat.Float32 else 1.2e-2
    assert (
        err.max() <= bound
    ), f"max rel err {float(err.max()):.3g} (> {bound}) at x={float(x[err.argmax()])!r}, got {float(got[err.argmax()])!r}"


@pytest.mark.parametrize("cell", CELLS, ids=CELL_IDS)
def test_erfinv_mid_range(cell):
    """1e-3 < |x| <= 0.99: relative error vs torch.erfinv."""
    fmt, acc = cell
    mid = torch.linspace(-0.999, 0.999, 3000)
    x = _quantize(
        mid[(mid.abs() > 1e-3) & (mid.abs() <= 0.99)], fmt
    )  # bf16 has no tail test: 0.999 rounds to 1.0
    got = _run(x, fmt, acc)
    err = _rel_err(got, x)
    bound = FP32_TOL if fmt == DataFormat.Float32 else BF16_TOL
    assert (
        err.max() <= bound
    ), f"max rel err {float(err.max()):.3g} (> {bound}) at x={float(x[err.argmax()])!r}"


def test_erfinv_tail_fp32():
    """Tail 1 - k * 2^-24, k >= 32: rel err <= 5e-4. k < 32 is only bounded at 6e-3 (a guard: fp32
    cancellation in 1 - x * x dominates there)."""
    k = torch.arange(1, 8192, 8, dtype=torch.float64)
    x = torch.cat([1.0 - k * 2.0**-24, -(1.0 - k * 2.0**-24)]).float()
    kk = torch.cat([k, k])
    got = _run(x, *FP32)
    err = _rel_err(got, x)
    far = kk >= 32
    assert (
        err[far].max() <= 5e-4
    ), f"k>=32 max rel err {float(err[far].max()):.3g} at x={float(x[far][err[far].argmax()])!r}"
    assert err[~far].max() <= 6e-3, f"k<32 max rel err {float(err[~far].max()):.3g}"


def test_erfinv_odd_symmetry_fp32():
    """erfinv(-x) == -erfinv(x) bit for bit, over mid, small and tail values."""
    k = torch.arange(1, 4096, 8, dtype=torch.float64)
    pos = torch.cat(
        [
            torch.linspace(1e-3, 0.999, 2000),
            torch.logspace(-20, -2, 200),
            (1.0 - k * 2.0**-24).float(),
        ]
    ).float()
    got = _run(torch.cat([pos, -pos]), *FP32)
    n = len(pos)
    assert torch.equal(got[n:], -got[:n]), "erfinv not odd"


@pytest.mark.parametrize("cell", CELLS, ids=CELL_IDS)
def test_erfinv_tile_boundaries(cell):
    """One constant per tile fills all 1024 words of each of 4 tiles; every face and row must see the same
    result, so a wrong Dest advance between rows, faces or tiles shows up."""
    fmt, acc = cell
    consts = _quantize(torch.tensor([0.3, -0.7, 0.98, 1e-10]), fmt)
    x = consts.repeat_interleave(TILE)
    got = _run(x, fmt, acc).view(4, TILE)
    want = torch.erfinv(consts.double())
    bound = FP32_TOL if fmt == DataFormat.Float32 else BF16_TOL
    for t in range(4):
        row_err = (got[t].double() - want[t]).abs() / want[t].abs()
        assert (
            row_err.max() <= bound
        ), f"tile {t} (x={float(consts[t])!r}): max rel err {float(row_err.max()):.3g}, first bad word {int(row_err.argmax())}"
        assert (
            got[t] == got[t][0]
        ).all(), f"tile {t}: words differ within a tile of a constant input"


@pytest.mark.parametrize("cell", CELLS, ids=CELL_IDS)
def test_erfinv_special_values_at_tile_edges(cell):
    """Specials at the first/last word of each face and tile keep their value."""
    fmt, acc = cell
    x = torch.full((4 * TILE,), 0.5)
    sentinels = {
        0: 0.0,
        255: -0.0,
        256: 1.0,
        511: -1.0,
        512: 0.25,
        767: -0.25,
        768: 0.75,
        1023: -0.75,
        1024: 0.0,
        2047: -1.0,
        3072: 1.0,
        4095: -0.0,
    }
    for i, v in sentinels.items():
        x[i] = v
    x = _quantize(x, fmt)
    got = _run(x, fmt, acc)
    want = torch.erfinv(x.double()).float()
    for i in sentinels:
        if torch.isinf(want[i]) or want[i] == 0:
            assert (
                got[i] == want[i]
            ), f"word {i}: x={float(x[i])!r} got {float(got[i])!r} want {float(want[i])!r}"
        else:
            tol = FP32_TOL if fmt == DataFormat.Float32 else BF16_TOL
            assert abs(float(got[i]) - float(want[i])) <= tol * abs(
                float(want[i])
            ), f"word {i}: x={float(x[i])!r} got {float(got[i])!r} want {float(want[i])!r}"
