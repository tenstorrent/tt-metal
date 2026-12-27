# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import math
import pytest
import ttnn
from tests.ttnn.utils_for_testing import assert_allclose, assert_equal, assert_with_ulp
from tests.ttnn.unit_tests.operations.eltwise.eltwise_test_utils import (
    binary_grid_values,
    pairwise_from_values,
    run_binary,
    to_tt_tensor,
    MAX_BF16,
    SMALLEST_NORMAL_BF16,
)

pytestmark = pytest.mark.use_module_device

"""
Category 4: composite binary math

 1. ttnn.ldexp / ldexp_                        - a * 2**b
 2. ttnn.logaddexp / logaddexp_                - log(exp(a) + exp(b))
 3. ttnn.logaddexp2 / logaddexp2_              - log2(2**a + 2**b)
 4. ttnn.squared_difference / squared_difference_ - (a - b)**2
 5. ttnn.xlogy                                 - a * log(b)
 6. ttnn.hypot                                 - sqrt(a**2 + b**2)
 7. ttnn.bias_gelu / bias_gelu_                - gelu(a + b)
 8. ttnn.prelu                                 - a if a >= 0 else a * w

Working range of the accuracy sweep. "Full grid" is the stratified bfloat16
grid: finite values and +0, no -0, inf, or NaN. In-place ops share the range.

  op                    a                              b or weight
  ────────────────────  ─────────────────────────────  ──────────────────────────
  ldexp                 full grid                      [-126, 127], then the rest
  logaddexp             [-80, 80]                      [-80, 80]
  logaddexp2            [-120, 120]                    [-120, 120]
  squared_difference    [-1e19, 1e19]                  [-1e19, 1e19]
  xlogy                 [-1e30, 1e30]                  positive normals, (0, max]
  hypot                 full grid                      full grid
  bias_gelu             [-100, 100]                    [-100, 100]
  prelu                 full grid                      full grid, one per channel

  Outside that range the chain has already flushed or overflowed, and a
  separate test pins it: xlogy for b <= 0. ldexp is checked for b < -126 and
  b > 127 against the same exact product. The others stop at the bound.

Most of these are lowered to a pre-op / binary / post-op chain rather than a
single SFPU instruction (see OpConfig::OpConfig in binary_ng_utils.cpp), so
they inherit the domain of their pre-op. logaddexp cannot see a sum its EXP pre-op
overflowed. The sweeps below are therefore restricted to the domain where the chain is defined,
and each op's boundary behavior is pinned by its own test instead of being
folded into the accuracy threshold. The exceptions are xlogy, which is one
SFPU instruction, prelu, which is a where() over a multiply, and hypot, a fused
SFPU kernel that scales both operands by a power of two before squaring them.

Accuracy criteria
─────────────────
  ldexp              : ULP <= 1 against the exact product; see test_ldexp
  logaddexp          : ULP <= 1 for |golden| >= 1, else abs err <= 2^-6
  logaddexp2         : ULP <= 2 for |golden| >= 1, else abs err <= 2^-5
  squared_difference : ULP <= 3; see test_squared_difference
  xlogy              : ULP <= 2 outside log's zero crossing, see test_xlogy
  hypot              : ULP <= 1 against torch.hypot, over the full grid
  bias_gelu          : bitwise accurate gelu(add(a, b)); allclose(rtol=.05, atol=.05)
  prelu              : exact, outside the product's underflow band

The grids carry +0 but no -0/inf/NaN: these chains do not propagate non-finite
values the way torch does. Pinning that down is a separate contract from measuring accuracy. Ops are swept
together with their in-place spelling, which shares the kernel and must
therefore share the thresholds. Tensor-scalar overloads — every op here
except hypot — are covered by test_tensor_scalar at those same thresholds.
"""

# Below this magnitude a bfloat16 result has passed through the dest's LoFi
# rounding and subnormal flush, which costs far more than the ULP thresholds
# above; category 1 uses the same fence for multiply and divide. These
# elements are checked with an absolute tolerance instead. bf16 in / bf16 out
# leaves fp32 dest accumulation off, so the intermediate is rounded to
# bfloat16 in dest rather than kept in fp32.
UNDERFLOW_BAND = 2.0**-120

# The exponents for which 2**b alone is a normal bfloat16 value. test_ldexp
# sweeps them; the exponent underflow and overflow tests cover the rest.
LDEXP_MIN_EXPONENT = -126.0
LDEXP_MAX_EXPONENT = 127.0

# ldexp rounds 2**(b/2) once in fp32, uses it twice, then rounds to bfloat16.
LDEXP_ULP = 1

# squared_difference rounds an intermediate to bfloat16 in dest before the
# next op (fp32 dest accumulation is off for bf16). The golden rounds that
# same intermediate, a - b, to bfloat16 on its side. The third ULP is those
# two roundings, not an fp32 value the golden lacks. Against an fp32 golden it
# holds at 2.
COMPOSITE_INTERMEDIATE_ULP = 3

# SFPU log's error is absolute, not relative, near its zero crossing: it
# returns 4.4e-4 for log(1) and is off by up to 7.4e-3 across [0.25, 4]. xlogy
# scales that straight into the product, so the band is bounded by |a| * this
# instead of by ULP. The bound is that 7.4e-3 plus the two bfloat16 roundings
# the comparison adds — the device's output and the golden's, each up to
# 1.386/256 of |a| in this band. Measured worst case is 0.0147.
XLOGY_LOG_ATOL = 0.02
XLOGY_NEAR_ONE_LOW = 0.25
XLOGY_NEAR_ONE_HIGH = 4.0


def _assert_nonfinite_match(golden, result, desc):
    """Non-finite results must match the golden, including the sign of inf.

    A finiteness-only check would let -inf regress to +inf and still pass the
    finite-only accuracy checks that follow. Matching NaNs compare equal.
    """
    golden_finite = torch.isfinite(golden)
    result_finite = torch.isfinite(result)
    position_mismatch = golden_finite != result_finite
    assert not position_mismatch.any(), (
        f"{desc}: {int(position_mismatch.sum())} elements disagree on finiteness "
        "outside the documented saturation cases"
    )

    nonfinite = ~golden_finite
    if not nonfinite.any():
        return
    golden_nf, result_nf = golden[nonfinite], result[nonfinite]
    value_mismatch = (torch.isnan(golden_nf) != torch.isnan(result_nf)) | (
        torch.isinf(golden_nf) & (torch.signbit(golden_nf) != torch.signbit(result_nf))
    )
    assert (
        not value_mismatch.any()
    ), f"{desc}: {int(value_mismatch.sum())} non-finite elements differ from the golden, including the sign of inf"


# ─────────────────────────────────────────────────────────────────────────────
# ldexp — a * 2**b, a fused SFPU kernel: (a * 2**(b/2)) * 2**(b/2)
# ─────────────────────────────────────────────────────────────────────────────


def _ldexp_exact(input_a, input_b):
    """The float64 product a * 2**b rounded once to bfloat16. 2**b alone overflows float64 from b = 1024, where
    0 * 2**b is still 0."""
    product = input_a.double() * torch.exp2(input_b.double())
    return torch.where(input_a == 0, input_a.double(), product).to(torch.bfloat16)


def _check_ldexp(golden, result, desc):
    """ULP <= 1 against the exactly rounded product, and the absolute tolerance below UNDERFLOW_BAND, where the
    device flushes subnormals."""
    _assert_nonfinite_match(golden, result, desc)
    finite = torch.isfinite(golden)
    underflow = finite & (golden.abs() < UNDERFLOW_BAND)
    kept = finite & ~underflow
    assert kept.any(), f"{desc}: expected some results outside the underflow band"
    assert_with_ulp(expected_result=golden[kept], actual_result=result[kept], ulp_threshold=LDEXP_ULP)
    if underflow.any():
        assert_allclose(
            expected_result=golden[underflow], actual_result=result[underflow], rtol=0, atol=4 * SMALLEST_NORMAL_BF16
        )


@pytest.mark.parametrize("ttnn_op", [ttnn.ldexp, ttnn.ldexp_])
def test_ldexp(device, ttnn_op):
    """a over the full grid, b in [-126, 127]; test_ldexp_exponent_underflow and _overflow cover the rest.

    2**(b/2) rounds once in fp32 and counts twice, then the product rounds once to bfloat16, so a result lands within
    one ULP of the exactly rounded product. Overflow gives ±inf where the product does, rather than the +0 the
    EXP2-and-FPU-multiply lowering gave for an exponent past ~145 (1716 pairs here).
    """
    input_a, input_b = pairwise_from_values(
        binary_grid_values(), binary_grid_values(LDEXP_MIN_EXPONENT, LDEXP_MAX_EXPONENT)
    )
    _, result = run_binary(device, ttnn_op, input_a, input_b)
    golden = _ldexp_exact(input_a, input_b)
    assert torch.isinf(golden).any(), "expected overflowing products in this sweep"
    _check_ldexp(golden, result, ttnn_op.__name__)


def test_ldexp_exponent_underflow(device):
    """b < -126, where 2**b alone is 0 in bfloat16 although a * 2**b may not be: the 3251 pairs whose result is a
    normal value, as large as 1.4 (a = ±max bf16 with b = -127.5), come back as that value."""
    input_a, input_b = pairwise_from_values(
        binary_grid_values(), binary_grid_values(high=LDEXP_MIN_EXPONENT - 0.5, include_zero=False)
    )
    result = ttnn.to_torch(ttnn.ldexp(to_tt_tensor(input_a, device), to_tt_tensor(input_b, device)))
    golden = _ldexp_exact(input_a, input_b)
    assert (golden.abs() >= UNDERFLOW_BAND).any(), "expected normal results below b = -126"
    _check_ldexp(golden, result, "ldexp exponent underflow")


def test_ldexp_exponent_overflow(device):
    """b > 127, where 2**b alone is past the bfloat16 range although a * 2**b may not be: 2^-126 * 2^128 is 4."""
    input_a, input_b = pairwise_from_values(
        binary_grid_values(), binary_grid_values(low=LDEXP_MAX_EXPONENT + 0.5, include_zero=False)
    )
    result = ttnn.to_torch(ttnn.ldexp(to_tt_tensor(input_a, device), to_tt_tensor(input_b, device)))
    golden = _ldexp_exact(input_a, input_b)
    assert torch.isfinite(golden[input_b >= 128]).any(), "expected finite results above b = 127"
    _check_ldexp(golden, result, "ldexp exponent overflow")


def test_ldexp_exponent_below_minus_252(device):
    """b in [-254, -252] and below, where 2**(b/2) alone is subnormal: ldexp(2^127, -253) is the normal 2^-126,
    not 0, and ldexp(±inf, b) stays ±inf."""
    a_vals = torch.tensor(
        [2.0**127, -(2.0**127), 3.0e38, -3.0e38, 2.0**126, 1.0, 0.0, float("inf"), -float("inf")]
    )
    b_vals = torch.tensor([-252.0, -253.0, -254.0, -1000.0])
    input_a, input_b = pairwise_from_values(a_vals.to(torch.bfloat16), b_vals.to(torch.bfloat16))
    result = ttnn.to_torch(ttnn.ldexp(to_tt_tensor(input_a, device), to_tt_tensor(input_b, device)))
    golden = _ldexp_exact(input_a, input_b)
    _assert_nonfinite_match(golden, result, "ldexp b <= -252")
    normal = torch.isfinite(golden) & (golden.abs() >= SMALLEST_NORMAL_BF16)
    assert normal[input_b == -253].any(), "expected normal results at b = -253"
    assert torch.equal(result[normal], golden[normal]), "ldexp b <= -252: normal results"
    assert (result[torch.isfinite(golden) & ~normal] == 0).all(), "ldexp b <= -252: subnormal results flush to 0"


def test_ldexp_nonfinite_exponent(device):
    """A non-finite b gives the limit of a * 2**b over finite b: b = +inf scales a nonzero a to ±inf and keeps a
    zero, b = -inf flushes a finite a to a zero and keeps ±inf. A bfloat16 DST holds no NaN, so 0 * 2**inf and
    inf * 2**-inf are not NaN as in the float32 test."""
    inf = float("inf")
    a_vals = torch.tensor([0.0, -0.0, 1.0, -3.0, 2.0**-126, 3.0e38, inf, -inf])
    b_vals = torch.tensor([inf, -inf, 0.0, -1000.0, 1000.0])
    input_a, input_b = pairwise_from_values(a_vals.to(torch.bfloat16), b_vals.to(torch.bfloat16))
    result = ttnn.to_torch(ttnn.ldexp(to_tt_tensor(input_a, device), to_tt_tensor(input_b, device)))
    golden = torch.where(
        torch.isinf(input_b) & ((input_a == 0) | torch.isinf(input_a)),
        input_a,
        _ldexp_exact(input_a, torch.nan_to_num(input_b, posinf=1000.0, neginf=-1000.0)),
    )
    _assert_nonfinite_match(golden, result, "ldexp non-finite b")
    assert torch.equal(result[torch.isfinite(golden)], golden[torch.isfinite(golden)]), "ldexp non-finite b"


@pytest.mark.parametrize("ttnn_op", [ttnn.ldexp, ttnn.ldexp_])
@pytest.mark.parametrize("scalar", [float("inf"), -float("inf"), 300.0, -300.0, 253.999, 0.00390625])
def test_ldexp_scalar_kernel_fallback(device, ttnn_op, scalar):
    """A scalar outside [-126, 127], or one whose 2**scalar rounds to 1 in bfloat16, runs the fused kernel, rounding
    once. ±inf and 253.999, which bfloat16 cannot hold, take its float32 body; 300, -300 and 1/256 its bfloat16 body:
    ldexp(±0, 253.999) stays 0 and ldexp(max bfloat16, 1/256) rounds to inf. The bfloat16 output holds no NaN and no
    -0: 0 * 2**inf and inf * 2**-inf (NaN in float32) come back as inf, and a zero as +0."""
    inf = float("inf")
    bf16_max = torch.finfo(torch.bfloat16).max
    specials = torch.tensor([0.0, -0.0, inf, -inf, bf16_max, -bf16_max], dtype=torch.bfloat16)
    input_a = torch.cat([_ldexp_kernel_grid(), specials]).reshape(1, -1)
    tt_a = to_tt_tensor(input_a, device)
    if ttnn_op.__name__.endswith("_"):
        ttnn_op(tt_a, scalar)
        result = ttnn.to_torch(tt_a)
    else:
        result = ttnn.to_torch(ttnn_op(tt_a, scalar))
    a = input_a.double()
    golden = a * torch.tensor(scalar).double().exp2()
    golden = torch.where(a == 0, a * (0.0 if scalar == -inf else 1.0), golden)
    if scalar == inf:
        golden = torch.where(a == 0, torch.full_like(a, inf), golden)
    golden = golden.to(torch.bfloat16)
    nan_golden = torch.isnan(golden)
    assert torch.isinf(result[nan_golden]).all(), f"ldexp(tensor, {scalar}): a NaN product comes back as inf"
    kept = ~nan_golden
    if (torch.isfinite(golden[kept]) & (golden[kept].abs() >= UNDERFLOW_BAND)).any():
        _check_ldexp(golden[kept], result[kept], f"{ttnn_op.__name__}(tensor, {scalar})")
    else:
        assert torch.equal(result[kept], golden[kept]), f"ldexp(tensor, {scalar}): every result flushes or is inf"


@pytest.mark.parametrize("ttnn_op", [ttnn.ldexp, ttnn.ldexp_])
@pytest.mark.parametrize("scalar", [0.3, 1.00390625, 0.0028228759765625, 0.2158203125])
def test_ldexp_scalar_fraction_overflow_boundary(device, ttnn_op, scalar):
    """A non-integer scale above 0 near the overflow boundary rounds as the exact product: a multiply by
    bfloat16(2**scalar) would give inf for (207/128) * 2**127 * 2**0.3 and the largest bfloat16 for max / 2 * 2**1.0039.
    max * 2**0.0028228759765625 and (55/32) * 2**127 * 2**0.2158203125, which lie 2**-18.8 below and 2**-21.3 above
    the overflow midpoint, run the bfloat16 body.
    """
    bf16_max = torch.finfo(torch.bfloat16).max
    near_top = 55 / 32 * 2.0**127
    input_a = torch.tensor(
        [
            [207 / 128 * 2.0**127, bf16_max / 2, -(207 / 128) * 2.0**127, -bf16_max / 2]
            + [bf16_max, -bf16_max, near_top, -near_top]
        ]
    ).bfloat16()
    golden = _ldexp_exact(input_a, torch.full(input_a.shape, scalar))
    tt_a = ttnn.from_torch(input_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    if ttnn_op.__name__.endswith("_"):
        ttnn_op(tt_a, scalar)
        result = ttnn.to_torch(tt_a)
    else:
        result = ttnn.to_torch(ttnn_op(tt_a, scalar))
    assert torch.equal(result, golden), f"{ttnn_op.__name__}(a, {scalar}): {result} vs {golden}"


def _ldexp_overflow_midpoint_pairs():
    """Every pair of positive bfloat16 operands whose exact product lies within 2**-12 of the overflow midpoint
    2**128 * (1 - 2**-9), the one past which a product rounds to inf."""
    values = (torch.arange(0x0080, 0x7F80, dtype=torch.int32) << 16).view(torch.float32).double()
    midpoint = 2.0**128 * (1 - 2.0**-9)
    exponents = torch.cat([torch.zeros(1, dtype=torch.float64), values])
    target = torch.log2(midpoint / values)
    lo = torch.searchsorted(exponents, target + math.log2(1 - 2.0**-12))
    hi = torch.searchsorted(exponents, target + math.log2(1 + 2.0**-12))
    a = torch.cat([values[i].repeat(int(hi[i] - lo[i])) for i in range(len(values))])
    b = torch.cat([exponents[lo[i] : hi[i]] for i in range(len(values))])
    return a, b


@pytest.mark.parametrize("ttnn_op", [ttnn.ldexp, ttnn.ldexp_])
def test_ldexp_overflow_midpoint_pairs(device, ttnn_op):
    """The bfloat16 body rounds 2**(b/2) twice; each of the 426 pairs within 2**-12 of the overflow midpoint (the
    closest 2**-21.3 from it) still lands on the same side as the exact product, for both signs of a."""
    a, b = _ldexp_overflow_midpoint_pairs()
    assert a.numel() == 213
    input_a = torch.cat([a, -a]).bfloat16().reshape(1, -1)
    input_b = torch.cat([b, b]).bfloat16().reshape(1, -1)
    golden = _ldexp_exact(input_a, input_b)
    tt_a = to_tt_tensor(input_a, device)
    tt_b = to_tt_tensor(input_b, device)
    if ttnn_op.__name__.endswith("_"):
        ttnn_op(tt_a, tt_b)
        result = ttnn.to_torch(tt_a)
    else:
        result = ttnn.to_torch(ttnn_op(tt_a, tt_b))
    wrong = torch.isinf(result) != torch.isinf(golden)
    assert (
        not wrong.any()
    ), f"{ttnn_op.__name__}: {int(wrong.sum())} pairs, e.g. a={input_a[wrong][:3]} b={input_b[wrong][:3]}"


@pytest.mark.parametrize("ttnn_op", [ttnn.ldexp, ttnn.ldexp_])
def test_ldexp_scalar_block_float_overflows_to_inf(device, ttnn_op):
    """A block-float input takes the fused kernel: a host multiply would run on the FPU, which gives 0 for an overflowing
    product."""
    input_a = torch.full((32, 32), 2.0**18)
    tt_a = ttnn.from_torch(input_a, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    if ttnn_op.__name__.endswith("_"):
        ttnn_op(tt_a, 127.0)
        result = ttnn.to_torch(tt_a)
    else:
        result = ttnn.to_torch(ttnn_op(tt_a, 127.0, dtype=ttnn.bfloat16))
    assert torch.isinf(result).all() and (result > 0).all(), f"{ttnn_op.__name__}: {result.flatten()[:4]}"


def test_ldexp_scalar_exponent_format_keys_program_cache(device):
    """An exponent bfloat16 holds runs the bfloat16 body and one it cannot hold runs the float32 body, so the two
    compile different programs for the same input."""
    tt_a = to_tt_tensor(torch.ones(1, 32), device)
    device.clear_program_cache()
    ttnn.ldexp(tt_a, -300.0)
    ttnn.ldexp(tt_a, -200.0)
    assert device.num_program_cache_entries() == 1
    result = ttnn.to_torch(ttnn.ldexp(tt_a, 0.3))
    assert device.num_program_cache_entries() == 2
    assert torch.equal(result, torch.full((1, 32), 2.0**0.3).bfloat16())


def test_ldexp_mixed_dtype_rejected(device, expect_error):
    """LDEXP takes same-dtype pairs only, so every accepted pair reaches the fused kernel rather than EXP2 and a
    multiply."""
    tt_a = to_tt_tensor(torch.ones((32, 32), dtype=torch.bfloat16), device)
    tt_b = to_tt_tensor(torch.ones((32, 32)), device, dtype=ttnn.float32)
    with expect_error(RuntimeError, "Mixed dtype is not supported"):
        ttnn.ldexp(tt_a, tt_b)


@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b], ids=["bfloat8_b", "bfloat4_b"])
def test_ldexp_block_float(device, dtype):
    """Block-float operands, unpacked to bfloat16 for the same kernel: within one ULP of the exact product of the
    values the operands hold, written as bfloat16."""
    generator = torch.Generator().manual_seed(0)
    input_a = (torch.rand((64, 64), generator=generator) * 200 - 100).to(torch.bfloat16)
    input_b = torch.randint(-140, 140, (64, 64), generator=generator).to(torch.bfloat16)
    tt_a = ttnn.from_torch(input_a, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    tt_b = ttnn.from_torch(input_b, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    result = ttnn.to_torch(ttnn.ldexp(tt_a, tt_b, dtype=ttnn.bfloat16))
    golden = _ldexp_exact(ttnn.to_torch(tt_a), ttnn.to_torch(tt_b))
    _check_ldexp(golden, result, f"ldexp {dtype}")


# ─────────────────────────────────────────────────────────────────────────────
# logaddexp / logaddexp2 — EXP/EXP2 on both operands, add, then LOG/LOG2
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "ttnn_op, low, high, ulp_threshold, small_atol",
    [
        (ttnn.logaddexp, -80.0, 80.0, 1, 2.0**-6),
        (ttnn.logaddexp_, -80.0, 80.0, 1, 2.0**-6),
        (ttnn.logaddexp2, -120.0, 120.0, 2, 2.0**-5),
        (ttnn.logaddexp2_, -120.0, 120.0, 2, 2.0**-5),
    ],
    ids=["logaddexp", "logaddexp_", "logaddexp2", "logaddexp2_"],
)
def test_logaddexp_ops(device, ttnn_op, low, high, ulp_threshold, small_atol):
    """Sweeps stop short of the exponential's overflow (exp at ~88.7, exp2 at
    128) so that the sum the LOG post-op receives is a real number.

    The error is absolute rather than relative, which is why the contract has
    two bands. The post-op's input carries the relative error of a bfloat16
    add (~2^-8), and d(log s) = ds/s turns that into a fixed ~2^-8 of absolute
    error in the output no matter how large the output is. For |golden| >= 1
    that is under 1 ULP; for |golden| < 1 it is the whole answer, and the two
    operands cancel outright in the worst cases — logaddexp(-2.125, -0.133) is
    -4.9e-3 and the device returns 0. Measured worst absolute error is
    8.79e-3 for logaddexp and 1.31e-2 for logaddexp2.
    """
    values = binary_grid_values(low, high)
    input_a, input_b = pairwise_from_values(values)
    golden, result = run_binary(device, ttnn_op, input_a, input_b)

    _assert_nonfinite_match(golden, result, ttnn_op.__name__)
    large = golden.abs() >= 1.0
    assert large.any() and (~large).any(), "expected both the ULP and the cancellation band to be non-empty"

    assert_with_ulp(expected_result=golden[large], actual_result=result[large], ulp_threshold=ulp_threshold)
    assert_allclose(expected_result=golden[~large], actual_result=result[~large], rtol=0, atol=small_atol)


# ─────────────────────────────────────────────────────────────────────────────
# squared_difference — subtract, then a SQUARE post-op
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("ttnn_op", [ttnn.squared_difference, ttnn.squared_difference_])
def test_squared_difference(device, ttnn_op):
    """Operands are capped at 1e19, which keeps (a - b)**2 inside bfloat16 for
    all but the couple of dozen widest-spread pairs; those saturate to +inf on
    both sides and drop out with the finite mask.

    The third ULP is the bfloat16 rounding of a - b. Dest accumulation is off,
    so the subtract rounds to bfloat16 before the square, and the golden rounds
    a - b to bfloat16 on its side. a = 3.375e-21, b = -9.216e-19 is the
    clearest case — the exact square is 8.555e-37, the device's 8.640e-37 is
    the square of a - b rounded up one bfloat16 step, and the golden's
    twice-rounded 8.464e-37 sits on the other side. Against an fp32 golden
    the whole sweep is within 2 ULP.
    """
    values = binary_grid_values(-1e19, 1e19)
    input_a, input_b = pairwise_from_values(values)
    golden, result = run_binary(device, ttnn_op, input_a, input_b)

    _assert_nonfinite_match(golden, result, ttnn_op.__name__)
    finite = torch.isfinite(golden)
    underflow = finite & (golden.abs() < UNDERFLOW_BAND)
    assert underflow.any(), "expected the underflow band to be non-empty for this sweep"

    assert_with_ulp(
        expected_result=golden[finite & ~underflow],
        actual_result=result[finite & ~underflow],
        ulp_threshold=COMPOSITE_INTERMEDIATE_ULP,
    )
    assert_allclose(
        expected_result=golden[underflow], actual_result=result[underflow], rtol=0, atol=2 * SMALLEST_NORMAL_BF16
    )


# ─────────────────────────────────────────────────────────────────────────────
# xlogy — a * log(b), a single SFPU instruction but with log's error profile
# ─────────────────────────────────────────────────────────────────────────────


def test_xlogy(device):
    """b over the positive normals, a capped at 1e30 so a * log(b) (|log b| <=
    87.3) stays inside bfloat16. b <= 0 is test_xlogy_nonpositive.

    Away from b = 1 the sweep is within 2 ULP. Around it, log's error stops
    being relative: the kernel returns 4.4e-4 for log(1) and is off by up to
    7.4e-3 across [0.25, 4], so xlogy(6.73e29, 1.0) is 2.96e26 where the true
    answer is 0. That error enters the product scaled by |a| and nothing else,
    which is what the band's bound measures. The band is wider than log's
    actual trouble spot (|log b| < 1, i.e. b in [1/e, e]) so that it does not
    sit right at the edge of the region it describes.

    The SMALLEST_NORMAL_BF16 term covers the other end of the same band, where
    the product itself underflows: a = 1.18e-38 with b = 0.375 has a true
    result of 1.16e-38 and the device packs 0.
    """
    input_a, input_b = pairwise_from_values(
        binary_grid_values(-1e30, 1e30), binary_grid_values(SMALLEST_NORMAL_BF16, MAX_BF16)
    )
    golden, result = run_binary(device, ttnn.xlogy, input_a, input_b)

    _assert_nonfinite_match(golden, result, "xlogy")
    near_one = (input_b >= XLOGY_NEAR_ONE_LOW) & (input_b <= XLOGY_NEAR_ONE_HIGH)
    assert near_one.any(), "expected log's zero crossing to be covered by this sweep"

    assert_with_ulp(expected_result=golden[~near_one], actual_result=result[~near_one], ulp_threshold=2)

    error = (golden[near_one].float() - result[near_one].float()).abs()
    tolerance = XLOGY_LOG_ATOL * input_a[near_one].abs().float() + SMALLEST_NORMAL_BF16
    failed = error > tolerance
    if failed.any():
        worst = int(torch.argmax(error - tolerance))
        raise AssertionError(
            f"xlogy: {int(failed.sum())} elements near log's zero crossing exceed "
            f"|a| * {XLOGY_LOG_ATOL}; worst is a={input_a[near_one][worst]}, b={input_b[near_one][worst]}, "
            f"golden={golden[near_one][worst]}, actual={result[near_one][worst]}"
        )


def _assert_xlogy_class(result, mask, *, allow_nan, allow_pos_inf, allow_neg_inf, desc):
    """Fail with a class count. assert_equal reports Max ATOL nan for any inf, because inf - inf is nan."""
    values = result[mask]
    ok = torch.zeros(values.shape, dtype=torch.bool)
    if allow_nan:
        ok |= torch.isnan(values)
    if allow_pos_inf:
        ok |= torch.isinf(values) & ~torch.signbit(values)
    if allow_neg_inf:
        ok |= torch.isinf(values) & torch.signbit(values)
    if bool(ok.all()):
        return
    bad = ~ok
    sample = values[bad].reshape(-1)[0]
    raise AssertionError(
        f"{desc}: {int(bad.sum())} of {values.numel()} elements are outside "
        f"nan={allow_nan}, +inf={allow_pos_inf}, -inf={allow_neg_inf}; "
        f"sample={sample.item()!r} "
        f"(nan={int(torch.isnan(values).sum())}, "
        f"+inf={int((torch.isinf(values) & ~torch.signbit(values)).sum())}, "
        f"-inf={int((torch.isinf(values) & torch.signbit(values)).sum())}, "
        f"finite={int(torch.isfinite(values).sum())})"
    )


def test_xlogy_nonpositive(device):
    """b <= 0, which the accuracy sweep drops.

    b < 0 takes the kernel's NaN path. Torch returns NaN (and 0 when a == 0).
    A bfloat16 destination reads that NaN back as +inf on Wormhole and as NaN
    on Blackhole, so both are accepted and a finite value or a -inf is not.

    b == 0 matches torch's signed inf: +a gives -inf and -a gives +inf, because
    log(0) is -inf. a == 0 is the exception. Torch returns 0, and 0 * log(0)
    is the same NaN. Wormhole reads it back as -inf and Blackhole as +inf, so
    any non-finite value is accepted and a finite one is not.
    """
    input_a, input_b = pairwise_from_values(binary_grid_values(), binary_grid_values(high=0.0))
    result = ttnn.to_torch(ttnn.xlogy(to_tt_tensor(input_a, device), to_tt_tensor(input_b, device)))

    negative_b = input_b < 0
    zero_b = input_b == 0
    assert negative_b.any() and zero_b.any(), "expected both negative b and zero"
    assert (zero_b & (input_a == 0)).any() and (zero_b & (input_a > 0)).any() and (zero_b & (input_a < 0)).any()

    _assert_xlogy_class(result, negative_b, allow_nan=True, allow_pos_inf=True, allow_neg_inf=False, desc="xlogy b < 0")
    _assert_xlogy_class(
        result,
        zero_b & (input_a > 0),
        allow_nan=False,
        allow_pos_inf=False,
        allow_neg_inf=True,
        desc="xlogy b == 0, a > 0",
    )
    _assert_xlogy_class(
        result,
        zero_b & (input_a < 0),
        allow_nan=False,
        allow_pos_inf=True,
        allow_neg_inf=False,
        desc="xlogy b == 0, a < 0",
    )
    _assert_xlogy_class(
        result,
        zero_b & (input_a == 0),
        allow_nan=True,
        allow_pos_inf=True,
        allow_neg_inf=True,
        desc="xlogy b == 0, a == 0",
    )


def test_xlogy_y_equals_one_is_zero(device):
    """log(1) must be exactly 0, so xlogy(x, 1) must be exactly 0 for every x.

    Spanning the exponents covers the full range of x, where a log offset would
    scale with |x| and show up as a fixed error ratio.

    | x                                 | y | expected         |
    |-----------------------------------|---|------------------|
    | +-2^e, e in -30, -10, ..., 10, 30 | 1 | +-0 (sign of x)  |
    """
    exponents = [-30, -10, -1, 0, 1, 10, 30]
    values_x = torch.tensor(
        [2.0**e if i % 2 == 0 else -(2.0**e) for i, e in enumerate(exponents)], dtype=torch.float32
    )
    values_y = torch.ones_like(values_x)

    result = ttnn.to_torch(ttnn.xlogy(to_tt_tensor(values_x, device), to_tt_tensor(values_y, device)))

    assert_equal(torch.zeros_like(result), result)


def test_xlogy_matches_log(device):
    """xlogy(x, y) must track x * log(y), not only at y = 1.

    The kernel evaluates log(y) with the same bfloat16 polynomial ttnn.log uses. y spans [0.05, 8] plus the
    bfloat16 neighbours of 1, so a regression in the polynomial away from y = 1 fails here even though
    XLOGY_LOG_ATOL is wide enough elsewhere.

    | y                   | expected                               |
    |---------------------|----------------------------------------|
    | [0.05, 8]           | within 3 ULP of x * log(y)             |
    | bfloat16 around 1   | within 3 ULP; log(1) is exactly 0      |
    """
    values_y = torch.cat(
        [
            torch.logspace(torch.log10(torch.tensor(0.05)), torch.log10(torch.tensor(8.0)), 48),
            torch.tensor([0.9921875, 0.99609375, 1.0, 1.0078125, 1.015625, 1.0625], dtype=torch.float32),
        ]
    ).to(torch.bfloat16)
    values_x = torch.full_like(values_y, 3.7)

    result = ttnn.to_torch(ttnn.xlogy(to_tt_tensor(values_x, device), to_tt_tensor(values_y, device)))

    # Reference is x * log(y) computed in float32 by torch from the bfloat16 inputs, then rounded to bfloat16.
    reference = (values_x.float() * torch.log(values_y.float())).to(torch.bfloat16)
    assert_with_ulp(expected_result=reference, actual_result=result, ulp_threshold=3)


# ─────────────────────────────────────────────────────────────────────────────
# hypot — a fused SFPU kernel: both operands scaled by a power of two, then squared
# ─────────────────────────────────────────────────────────────────────────────


def _hypot_exact(input_a, input_b):
    """float64 hypot rounded once to bfloat16."""
    return torch.hypot(input_a.double(), input_b.double()).to(torch.bfloat16)


def test_hypot(device):
    """The full grid against torch.hypot, within 1 ULP. The squares are taken after scaling both operands by the
    larger one's power of two, so an operand below 2^-63 or from 2^63 up, whose square alone flushes or overflows,
    still counts: hypot(2^-126, 2^-126) is 1.66e-38, and the result overflows only where hypot itself does."""
    input_a, input_b = pairwise_from_values(binary_grid_values())
    result = ttnn.to_torch(ttnn.hypot(to_tt_tensor(input_a, device), to_tt_tensor(input_b, device)))
    golden = _hypot_exact(input_a, input_b)

    tiny = input_a.abs() < 2.0**-63
    huge = input_a.abs() >= 2.0**63
    assert tiny.any() and huge.any(), "expected operands whose square alone flushes or overflows"
    assert torch.isinf(golden).any(), "expected overflowing results in this sweep"
    _assert_nonfinite_match(golden, result, "hypot")
    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=1, allow_nonfinite=True)


def test_hypot_nonfinite(device):
    """hypot(±inf, x) is +inf for any x, and hypot(0, 0) is 0."""
    inf = float("inf")
    values = torch.tensor([0.0, -0.0, 1.0, -3.0, 2.0**-126, 3.0e38, inf, -inf], dtype=torch.bfloat16)
    input_a, input_b = pairwise_from_values(values)
    result = ttnn.to_torch(ttnn.hypot(to_tt_tensor(input_a, device), to_tt_tensor(input_b, device)))
    golden = _hypot_exact(input_a, input_b)
    _assert_nonfinite_match(golden, result, "hypot non-finite")
    assert torch.equal(result, golden), "hypot non-finite"


def test_hypot_negative_nan(device):
    """A -NaN (0xFFC0) is not finite whichever operand it is: its sign must not sort it below a zero."""
    negative_nan = torch.tensor([0xFFC0 - 2**16], dtype=torch.int16).view(torch.bfloat16)
    values = torch.cat([torch.tensor([0.0, -0.0, 1.0], dtype=torch.bfloat16), negative_nan])
    input_a, input_b = pairwise_from_values(values)
    result = ttnn.to_torch(ttnn.hypot(to_tt_tensor(input_a, device), to_tt_tensor(input_b, device)))
    has_nan = torch.isnan(input_a) | torch.isnan(input_b)
    assert not torch.isfinite(result[has_nan]).any(), "hypot with a -NaN operand"


@pytest.mark.parametrize(
    "dtype, rtol", [(ttnn.bfloat8_b, 2.0**-5), (ttnn.bfloat4_b, 2.0**-1)], ids=["bfloat8_b", "bfloat4_b"]
)
def test_hypot_block_float(device, dtype, rtol):
    """Block-float operands take the same kernel through a bfloat16 unpack. Each row shares one scale, from 2^-120 to
    2^120, so squares alone would flush or overflow. The output is the same block float, so the bound is one output
    mantissa step at the smallest value a block can hold here, half its largest: 2^-5 relative for bfloat8_b, which
    tells hypot from max(|a|, |b|) (at least 10% lower for these operands), and 2^-1 for bfloat4_b, which only checks
    the scaling."""
    generator = torch.Generator().manual_seed(0)
    scale = torch.exp2(torch.randint(-120, 120, (64, 1), generator=generator).double())
    input_a = ((torch.rand((64, 64), generator=generator).double() * 0.5 + 0.5) * scale).to(torch.bfloat16)
    input_b = ((torch.rand((64, 64), generator=generator).double() * 0.5 + 0.5) * scale).to(torch.bfloat16)
    tt_a = ttnn.from_torch(input_a, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    tt_b = ttnn.from_torch(input_b, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    result = ttnn.to_torch(ttnn.hypot(tt_a, tt_b)).double()
    golden = torch.hypot(ttnn.to_torch(tt_a).double(), ttnn.to_torch(tt_b).double())
    assert (
        (golden < 2.0**-63) | (golden >= 2.0**63)
    ).any(), "expected operands whose squares alone flush or overflow"
    assert torch.isfinite(result).all(), "hypot block float: non-finite result"
    assert ((result - golden).abs() <= rtol * golden).all(), "hypot block float: beyond one mantissa step"


def test_hypot_mixed_dtype_rejected(device, expect_error):
    """HYPOT takes same-dtype pairs only, so every accepted pair reaches the fused kernel."""
    tt_a = to_tt_tensor(torch.ones((32, 32), dtype=torch.bfloat16), device)
    tt_b = to_tt_tensor(torch.ones((32, 32)), device, dtype=ttnn.float32)
    with expect_error(RuntimeError, "Mixed dtype is not supported"):
        ttnn.hypot(tt_a, tt_b)


# ─────────────────────────────────────────────────────────────────────────────
# bias_gelu — add, then a GELU post-op
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("ttnn_op", [ttnn.bias_gelu, ttnn.bias_gelu_])
def test_bias_gelu(device, ttnn_op):
    """a, b over [-100, 100]. fast_and_approximate_mode defaults to False, so
    the post-op is the accurate gelu, the same default as ttnn.gelu. The
    comparison is torch.nn.functional.gelu of the sum at rtol = atol = 0.05.
    """
    values = binary_grid_values(-100.0, 100.0)
    input_a, input_b = pairwise_from_values(values)
    golden, result = run_binary(device, ttnn_op, input_a, input_b)

    _assert_nonfinite_match(golden, result, ttnn_op.__name__)
    assert_allclose(expected_result=golden, actual_result=result, rtol=0.05, atol=0.05)


def test_bias_gelu_matches_gelu_of_sum(device):
    """bias_gelu must be bitwise identical to accurate gelu over an FPU add,
    the chain its default compiles to. fast_and_approximate_mode defaults to
    False, matching ttnn.gelu. For bfloat16 the add stays on the FPU either way, so ttnn.add's
    own default is the matching sum, so bias_gelu is the same as gelu(add(a, b)).
    """
    values = binary_grid_values(-100.0, 100.0)
    input_a, input_b = pairwise_from_values(values)

    tt_a, tt_b = to_tt_tensor(input_a, device), to_tt_tensor(input_b, device)
    result = ttnn.to_torch(ttnn.bias_gelu(tt_a, tt_b))
    expected = ttnn.to_torch(ttnn.gelu(ttnn.add(tt_a, tt_b), fast_and_approximate_mode=False))

    assert_equal(expected, result)


# ─────────────────────────────────────────────────────────────────────────────
# prelu — where(a < 0, a * w, a), with one weight per channel
# ─────────────────────────────────────────────────────────────────────────────


def test_prelu(device):
    """prelu takes one weight per channel rather than a second full tensor, so
    the pairing is built into the shape: a is the grid's outer product and the
    weight is one grid value per channel, which makes column j of the result
    prelu(grid[i], grid[j]) and still covers every (value, weight) pair.

    prelu selects between a and a * w. Positive a, including the small ones,
    takes the identity and is exact. The absolute tolerance is only the
    negative branch, whose product underflows (a = -1.175e-38 with w = 0.996
    gives 0 instead of -1.175e-38). Products that overflow bfloat16 come back
    as signed inf, matching the golden, so they stay in the non-finite check
    rather than an overflow-to-zero mask.
    """
    weight = binary_grid_values()
    input_a, _ = pairwise_from_values(weight)

    golden = ttnn.get_golden_function(ttnn.prelu)(input_a, weight)
    result = ttnn.to_torch(ttnn.prelu(to_tt_tensor(input_a, device), to_tt_tensor(weight, device)))

    _assert_nonfinite_match(golden, result, "prelu")
    underflow = (input_a < 0) & (golden.abs() < UNDERFLOW_BAND)
    assert underflow.any(), "expected the product's underflow band to be non-empty for this sweep"
    assert (
        (input_a > 0) & (golden.abs() < UNDERFLOW_BAND)
    ).any(), "expected small positive inputs, which take the identity branch"

    assert_with_ulp(
        expected_result=golden[~underflow], actual_result=result[~underflow], ulp_threshold=0, allow_nonfinite=True
    )
    assert_allclose(
        expected_result=golden[underflow], actual_result=result[underflow], rtol=0, atol=SMALLEST_NORMAL_BF16
    )


# ─────────────────────────────────────────────────────────────────────────────
# tensor-scalar — the other overload of the same kernels
# ─────────────────────────────────────────────────────────────────────────────


def _square_inputs(values):
    """Repeat the value set across rows and columns so the scalar path crosses tiles.

    A 1-D tensor in tile layout sits in a single tile band. Category 3's
    scalar test uses the same expansion.
    """
    return values.unsqueeze(1).expand(values.numel(), values.numel()).contiguous()


def _run_scalar(device, ttnn_op, values, scalar):
    input_a = _square_inputs(values)
    tt_a = to_tt_tensor(input_a, device)
    scalar_tensor = torch.tensor(scalar, dtype=input_a.dtype)
    golden = ttnn.get_golden_function(ttnn_op)(input_a, scalar_tensor).to(torch.bfloat16)
    if ttnn_op.__name__.endswith("_"):
        ttnn_op(tt_a, scalar)
        result = ttnn.to_torch(tt_a)
    else:
        result = ttnn.to_torch(ttnn_op(tt_a, scalar))
    return input_a, golden, result


def _ldexp_scalar_on_host(scalar):
    """A scalar exponent in [-126, 127] is a multiply by 2**scalar on the host, unless 2**scalar rounds to 1 in
    bfloat16 for a nonzero scalar or the scalar is a non-integer above 0; any other runs the fused kernel, which reads
    the exponent as float32 and so computes in float32."""
    return (
        -126 <= scalar <= 127
        and not (scalar > 0 and scalar != int(scalar))
        and (scalar == 0 or torch.tensor(2.0**scalar).to(torch.bfloat16).item() != 1.0)
    )


def _ldexp_kernel_grid():
    """The grid for a scalar on the fused kernel. A bfloat16 value below about 2^-115 does not reach its float32 DEST
    as itself (#68872), so those inputs are left out, as in the float32-output tests."""
    values = binary_grid_values()
    return values[(values == 0) | (values.abs() >= 2.0**-112)]


def _check_ldexp_scalar(input_a, result, desc, scalar):
    # The host multiply and the fused kernel are both checked against the exactly rounded product.
    _check_ldexp(_ldexp_exact(input_a, torch.tensor(scalar)), result, desc)


def _check_logaddexp_scalar(golden, result, desc, ulp_threshold, small_atol):
    _assert_nonfinite_match(golden, result, desc)
    large = golden.abs() >= 1.0
    if large.any():
        assert_with_ulp(expected_result=golden[large], actual_result=result[large], ulp_threshold=ulp_threshold)
    if (~large).any():
        assert_allclose(expected_result=golden[~large], actual_result=result[~large], rtol=0, atol=small_atol)


def _check_squared_difference_scalar(golden, result, desc):
    _assert_nonfinite_match(golden, result, desc)
    finite = torch.isfinite(golden)
    underflow = finite & (golden.abs() < UNDERFLOW_BAND)
    kept = finite & ~underflow
    assert kept.any(), f"{desc}: expected some results outside the underflow band"
    assert_with_ulp(expected_result=golden[kept], actual_result=result[kept], ulp_threshold=COMPOSITE_INTERMEDIATE_ULP)
    if underflow.any():
        assert_allclose(
            expected_result=golden[underflow], actual_result=result[underflow], rtol=0, atol=2 * SMALLEST_NORMAL_BF16
        )


def _check_xlogy_scalar(input_a, golden, result, scalar):
    _assert_nonfinite_match(golden, result, "xlogy")
    near_one = XLOGY_NEAR_ONE_LOW <= scalar <= XLOGY_NEAR_ONE_HIGH
    if near_one:
        error = (golden.float() - result.float()).abs()
        tolerance = XLOGY_LOG_ATOL * input_a.abs().float() + SMALLEST_NORMAL_BF16
        assert not (error > tolerance).any(), "xlogy scalar near log's zero crossing"
    else:
        assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=2)


def _check_prelu_scalar(input_a, golden, result):
    _assert_nonfinite_match(golden, result, "prelu")
    underflow = (input_a < 0) & (golden.abs() < UNDERFLOW_BAND)
    assert_with_ulp(
        expected_result=golden[~underflow], actual_result=result[~underflow], ulp_threshold=0, allow_nonfinite=True
    )
    if underflow.any():
        assert_allclose(
            expected_result=golden[underflow], actual_result=result[underflow], rtol=0, atol=SMALLEST_NORMAL_BF16
        )


@pytest.mark.parametrize(
    "ttnn_op, kind, scalar",
    [
        (ttnn.ldexp, "ldexp", -126.0),
        (ttnn.ldexp, "ldexp", 127.0),
        (ttnn.ldexp_, "ldexp", 1.0),
        (ttnn.ldexp, "ldexp", 0.3),
        (ttnn.ldexp, "ldexp", -0.3),
        (ttnn.ldexp, "ldexp", -127.5),
        (ttnn.ldexp, "ldexp", 200.25),
        (ttnn.ldexp_, "ldexp", -200.0),
        (ttnn.ldexp, "ldexp", 230.5),
        (ttnn.ldexp_, "ldexp", -245.5),
        (ttnn.ldexp, "ldexp", 238.0),
        (ttnn.logaddexp, "logaddexp", -80.0),
        (ttnn.logaddexp, "logaddexp", 0.0),
        (ttnn.logaddexp_, "logaddexp", 80.0),
        (ttnn.logaddexp2, "logaddexp2", -120.0),
        (ttnn.logaddexp2, "logaddexp2", 0.0),
        (ttnn.logaddexp2_, "logaddexp2", 120.0),
        (ttnn.squared_difference, "squared_difference", -1.0e19),
        (ttnn.squared_difference, "squared_difference", 1.0),
        (ttnn.squared_difference_, "squared_difference", 0.0),
        (ttnn.bias_gelu, "bias_gelu", -100.0),
        (ttnn.bias_gelu, "bias_gelu", 0.0),
        (ttnn.bias_gelu_, "bias_gelu", 100.0),
        (ttnn.xlogy, "xlogy", 1.0),
        (ttnn.xlogy, "xlogy", 16.0),
        (ttnn.prelu, "prelu", 0.5),
        (ttnn.prelu, "prelu", -1.0),
        (ttnn.prelu, "prelu", 2.0),
    ],
)
def test_tensor_scalar(device, ttnn_op, kind, scalar):
    """Tensor-scalar coverage of the category-4 overloads.

    The value set is the same domain as the tensor-tensor sweep, expanded to a
    square so the broadcast crosses tiles. Thresholds match that sweep. hypot
    has no scalar overload.
    """
    domains = {
        "ldexp": binary_grid_values() if kind != "ldexp" or _ldexp_scalar_on_host(scalar) else _ldexp_kernel_grid(),
        "logaddexp": binary_grid_values(-80.0, 80.0),
        "logaddexp2": binary_grid_values(-120.0, 120.0),
        "squared_difference": binary_grid_values(-1.0e19, 1.0e19),
        "bias_gelu": binary_grid_values(-100.0, 100.0),
        "xlogy": binary_grid_values(-1.0e30, 1.0e30),
        "prelu": binary_grid_values(),
    }
    input_a, golden, result = _run_scalar(device, ttnn_op, domains[kind], scalar)
    desc = f"{ttnn_op.__name__}(tensor, {scalar})"
    if kind == "ldexp":
        _check_ldexp_scalar(input_a, result, desc, scalar)
    elif kind == "logaddexp":
        _check_logaddexp_scalar(golden, result, desc, ulp_threshold=1, small_atol=2.0**-6)
    elif kind == "logaddexp2":
        _check_logaddexp_scalar(golden, result, desc, ulp_threshold=2, small_atol=2.0**-5)
    elif kind == "squared_difference":
        _check_squared_difference_scalar(golden, result, desc)
    elif kind == "bias_gelu":
        _assert_nonfinite_match(golden, result, desc)
        assert_allclose(expected_result=golden, actual_result=result, rtol=0.05, atol=0.05)
    elif kind == "xlogy":
        _check_xlogy_scalar(input_a, golden, result, scalar)
    else:
        _check_prelu_scalar(input_a, golden, result)
