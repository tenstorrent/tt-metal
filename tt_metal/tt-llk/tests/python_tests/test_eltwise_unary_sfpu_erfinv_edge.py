# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Blackhole edge-stimuli checks for the SFPU erfinv kernel, against torch.erfinv in float64.

Float32 (32-bit Dest) is checked on special values, signed zeros, subnormal inputs, small |x|, the
mid range, the gap below the tail, the tail 1 - k * 2^-24 and tile-boundary placement. Float16_b
(16-bit Dest) is checked on the same classes with bf16-sized tolerances.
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
INF = float("inf")
NAN = float("nan")

# Relative-error bounds against torch.erfinv, each with the measured worst case of the kernel.
FP32_REL_TOL = 3e-4  # |x| <= 0.99 (measured 2.2e-4)
FP32_GAP_REL_TOL = 2.5e-4  # 0.99 < |x| < 0.9995 (measured 1.1e-4)
FP32_TAIL_REL_TOL = 5e-4  # 1 - |x| >= 32 * 2^-24 (measured 1.5e-4)
# 1 - |x| < 32 * 2^-24: the fp32 error of 1 - x * x dominates (measured 4.4e-3). A gross-breakage guard.
FP32_NEAR_ONE_REL_TOL = 6e-3
BF16_REL_TOL = 8e-3  # one bf16 ulp (2^-7); measured 7.5e-3

FP32 = (DataFormat.Float32, DestAccumulation.Yes)
BF16 = (DataFormat.Float16_b, DestAccumulation.No)
CELLS = {"Float32-acc_Yes": FP32, "Float16_b-acc_No": BF16}


def _dtype(fmt: DataFormat) -> torch.dtype:
    assert fmt in (
        DataFormat.Float32,
        DataFormat.Float16_b,
    ), f"unsupported format {fmt}"
    return torch.float32 if fmt == DataFormat.Float32 else torch.bfloat16


def _tol(fmt: DataFormat) -> float:
    return FP32_REL_TOL if fmt == DataFormat.Float32 else BF16_REL_TOL


def _quantize(x: torch.Tensor, fmt: DataFormat) -> torch.Tensor:
    return x.to(_dtype(fmt)).float()


def _run(
    values: torch.Tensor, fmt: DataFormat, dest_acc: DestAccumulation
) -> torch.Tensor:
    """Runs erfinv over `values` (padded with 0 to whole 4-tile chunks) and returns float32 results."""
    chunk = 4 * TILE
    dtype = _dtype(fmt)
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


def _assert_max_err(
    err: torch.Tensor, x: torch.Tensor, got: torch.Tensor, bound: float, what: str
) -> None:
    worst = int(err.argmax())
    assert (
        err.max() <= bound
    ), f"{what}: max rel err {float(err.max()):.3g} (> {bound}) at x={float(x[worst])!r}, got {float(got[worst])!r}"


@pytest.mark.parametrize("cell", CELLS.values(), ids=CELLS.keys())
def test_erfinv_signed_zeros(cell):
    """erfinv(+-0) = +-0. 32-bit Dest keeps the sign of zero; the 16-bit Dest path returns +0 for -0
    (the bf16 unpack drops the sign), so only the value is checked there."""
    fmt, acc = cell
    got = _run(torch.tensor([0.0, -0.0] * 8), fmt, acc)
    assert (got == 0).all(), got
    if fmt == DataFormat.Float32:
        assert torch.equal(
            torch.signbit(got), torch.tensor([False, True] * 8)
        ), "sign of zero not preserved"


@pytest.mark.parametrize("cell", CELLS.values(), ids=CELLS.keys())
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
    """16-bit Dest: |x| > 1, +-inf and NaN come back non-finite (inf or NaN depending on the input)."""
    got = _run(torch.tensor([1.5, -1.5, 2.0, -2.0, INF, -INF, NAN] * 2), *BF16)
    assert (~torch.isfinite(got)).all(), got


def test_erfinv_subnormal_inputs_fp32():
    """Subnormal and near-underflow inputs give a finite result of tiny magnitude, with the input's sign when
    the result is nonzero (erfinv(x) ~ 0.886 * x, which is itself subnormal or zero here).
    """
    x = torch.tensor(
        [1e-38, -1e-38, 6e-39, -6e-39, 1e-40, -1e-40, 1.17549435e-38, -1.17549435e-38]
    )
    got = _run(x, *FP32)
    assert torch.isfinite(got).all(), got
    assert (got.abs() <= 1e-37).all(), got
    nonzero = (
        got != 0
    )  # may be empty if every result flushes to zero, in which case the sign check is vacuous
    assert (torch.sign(got[nonzero]) == torch.sign(x[nonzero])).all(), "sign flipped"


@pytest.mark.parametrize("cell", CELLS.values(), ids=CELLS.keys())
def test_erfinv_small_magnitude(cell):
    """1e-20 <= |x| <= 1e-2: the result is not flushed to zero and stays within the relative bound."""
    fmt, acc = cell
    small = torch.logspace(-20, -2, 600)
    x = _quantize(torch.cat([small, -small]), fmt)
    got = _run(x, fmt, acc)
    _assert_max_err(
        _rel_err(got, x),
        x,
        got,
        1e-4 if fmt == DataFormat.Float32 else BF16_REL_TOL,
        "small |x|",
    )


@pytest.mark.parametrize("cell", CELLS.values(), ids=CELLS.keys())
def test_erfinv_mid_range(cell):
    """1e-3 < |x| <= 0.99 within the relative bound."""
    fmt, acc = cell
    mid = torch.linspace(-0.99, 0.99, 4000)
    x = _quantize(mid[mid.abs() > 1e-3], fmt)
    got = _run(x, fmt, acc)
    _assert_max_err(_rel_err(got, x), x, got, _tol(fmt), "mid range")


def test_erfinv_gap_below_tail_fp32():
    """0.99 < |x| < 0.9995, between the mid range and the tail, where one polynomial hands over to the next."""
    g = torch.linspace(0.99, 0.9995, 2000)[1:-1]
    x = torch.cat([g, -g])
    got = _run(x, *FP32)
    _assert_max_err(_rel_err(got, x), x, got, FP32_GAP_REL_TOL, "gap 0.99..0.9995")


def test_erfinv_tail_fp32():
    """Tail 1 - k * 2^-24. For k >= 32 the relative error stays within FP32_TAIL_REL_TOL. For k < 32
    (1 - x * x loses precision in fp32) it is only held to FP32_NEAR_ONE_REL_TOL."""
    k_far = torch.arange(32, 8192, 8, dtype=torch.float64)
    k_near = torch.arange(1, 32, dtype=torch.float64)
    for k, bound, what in (
        (k_far, FP32_TAIL_REL_TOL, "tail k>=32"),
        (k_near, FP32_NEAR_ONE_REL_TOL, "tail k<32"),
    ):
        pos = (1.0 - k * 2.0**-24).float()
        x = torch.cat([pos, -pos])
        got = _run(x, *FP32)
        _assert_max_err(_rel_err(got, x), x, got, bound, what)


def test_erfinv_odd_symmetry_fp32():
    """erfinv(-x) == -erfinv(x) bit for bit, over mid, small and tail values."""
    k = torch.arange(1, 4096, 8, dtype=torch.float64)
    pos = torch.cat(
        [
            torch.linspace(1e-3, 0.99, 2000),
            torch.logspace(-20, -2, 200),
            (1.0 - k * 2.0**-24).float(),
        ]
    ).float()
    got = _run(torch.cat([pos, -pos]), *FP32)
    n = len(pos)
    assert torch.equal(got[n:], -got[:n]), "erfinv not odd"


@pytest.mark.parametrize("cell", CELLS.values(), ids=CELLS.keys())
def test_erfinv_tile_boundaries(cell):
    """One constant per tile fills all 1024 words of each of 4 tiles; every face and row must see the same
    accurate result, so a wrong Dest advance between rows, faces or tiles shows up."""
    fmt, acc = cell
    consts = _quantize(torch.tensor([0.3, -0.7, 0.98, 1e-10]), fmt)
    got = _run(consts.repeat_interleave(TILE), fmt, acc).view(4, TILE)
    want = torch.erfinv(consts.double())
    for t in range(4):
        row_err = (got[t].double() - want[t]).abs() / want[t].abs()
        assert row_err.max() <= _tol(
            fmt
        ), f"tile {t} (x={float(consts[t])!r}): max rel err {float(row_err.max()):.3g}, first bad word {int(row_err.argmax())}"
        assert (
            got[t] == got[t][0]
        ).all(), f"tile {t}: words differ within a tile of a constant input"


@pytest.mark.parametrize("cell", CELLS.values(), ids=CELLS.keys())
def test_erfinv_special_values_at_tile_edges(cell):
    """Specials at the first/last word of each face and tile keep their value; in 32-bit Dest the sign of
    zero is checked too (the 16-bit path does not preserve it, see test_erfinv_signed_zeros).
    """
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
        where = (
            f"word {i}: x={float(x[i])!r} got {float(got[i])!r} want {float(want[i])!r}"
        )
        if torch.isinf(want[i]) or want[i] == 0:
            assert got[i] == want[i], where
            if want[i] == 0 and fmt == DataFormat.Float32:
                assert torch.signbit(got[i]) == torch.signbit(want[i]), (
                    "sign of zero: " + where
                )
        else:
            assert abs(float(got[i]) - float(want[i])) <= _tol(fmt) * abs(
                float(want[i])
            ), where
