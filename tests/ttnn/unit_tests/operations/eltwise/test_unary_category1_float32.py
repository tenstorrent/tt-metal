# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole
from tests.ttnn.utils_for_testing import (
    assert_equal,
    assert_with_ulp,
    assert_allclose,
    flush_subnormal_values_to_zero,
)
from tests.ttnn.unit_tests.operations.eltwise.eltwise_test_utils import (
    bf16_binade_samples,
    generate_float32_bits,
    generate_bfloat16_bits_in_range,
    generate_float32_bits_in_range,
    flush_to_zero,
    to_float32_tt_tensor,
    MAX_BF16,
    SMALLEST_NORMAL_BF16,
)

pytestmark = pytest.mark.use_module_device


"""
Float32 accuracy sweep of the same ops and input ranges as
test_unary_category1_bfloat16.py.

Inputs are the bfloat16 lattice stored as float32
(generate_float32_bits / generate_float32_bits_in_range): all 65,536
bfloat16 encodings, promoted without rounding. The op runs at ttnn.float32
and ULP thresholds below are float32 ULPs.


Category 1: basic_unary_math (no extra parameters)
Trigonometric, hyperbolic, comparison, rounding, special math, logical, and utility ops

 1. ttnn.abs              - Absolute value
 2. ttnn.acos             - Arc cosine
 3. ttnn.asin             - Arc sine
 4. ttnn.atan             - Arc tangent
 5. ttnn.atanh            - Inverse hyperbolic tangent
 6. ttnn.cos              - Cosine
 7. ttnn.acosh            - Inverse hyperbolic cosine
 8. ttnn.asinh            - Inverse hyperbolic sine
 9. ttnn.sin              - Sine
10. ttnn.sinh             - Hyperbolic sine
11. ttnn.cosh             - Hyperbolic cosine
12. ttnn.tan              - Tangent
13. ttnn.erfinv           - Inverse error function
14. ttnn.erfc             - Complementary error function
15. ttnn.exp              - Exponential
16. ttnn.exp2             - Base-2 exponential
17. ttnn.expm1            - exp(x) - 1
18. ttnn.floor            - Floor
19. ttnn.ceil             - Ceiling
20. ttnn.trunc            - Truncate
21. ttnn.frac             - Fractional part
22. ttnn.neg              - Negate
23. ttnn.reciprocal       - 1/x
24. ttnn.square           - Square
25. ttnn.cbrt             - Cube root
26. ttnn.sign             - Sign function
27. ttnn.signbit          - Sign bit
28. ttnn.deg2rad          - Degrees to radians
29. ttnn.rad2deg          - Radians to degrees
30. ttnn.i0               - Modified Bessel function (order 0)
31. ttnn.i1               - Modified Bessel function (order 1)
32. ttnn.lgamma           - Log gamma
33. ttnn.digamma          - Digamma function
34. ttnn.multigammaln     - Multivariate log gamma
35. ttnn.eqz              - Equal to zero
36. ttnn.gez              - Greater than or equal to zero
37. ttnn.gtz              - Greater than zero
38. ttnn.lez              - Less than or equal to zero
39. ttnn.ltz              - Less than zero
40. ttnn.nez              - Not equal to zero
41. ttnn.isfinite         - Is finite
42. ttnn.isinf            - Is infinite
43. ttnn.isnan            - Is NaN
44. ttnn.isneginf         - Is negative infinity
45. ttnn.isposinf         - Is positive infinity
46. ttnn.logical_not      - Logical NOT
47. ttnn.identity         - Identity (copy)
"""


# ─────────────────────────────────────────────────────────────────────────────
# Comparison-to-zero ops (output is 0.0 or 1.0) - includes special value checks
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "ttnn_op",
    [
        ttnn.eqz,
        ttnn.gez,
        ttnn.gtz,
        ttnn.lez,
        ttnn.ltz,
        ttnn.nez,
    ],
)
def test_comparison_to_zero_ops(device, ttnn_op):
    input_tensor = generate_float32_bits(include_spl_values=True)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn_op)
    golden = golden_function(input_tensor, device=device)

    tt_result = ttnn_op(tt_in)
    result = ttnn.to_torch(tt_result)

    assert_equal(result, golden)


# ─────────────────────────────────────────────────────────────────────────────
# Finite/Inf/NaN check ops (output is 0.0 or 1.0)
# These ops are tested with include_spl_values=True to exercise inf/nan paths
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "ttnn_op",
    [
        ttnn.isfinite,
        ttnn.isinf,
        ttnn.isnan,
        ttnn.isneginf,
        ttnn.isposinf,
    ],
)
def test_spl_value_check_ops(device, ttnn_op):
    input_tensor = generate_float32_bits(include_spl_values=True)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn_op)
    golden = golden_function(input_tensor, device=device)

    tt_result = ttnn_op(tt_in)
    result = ttnn.to_torch(tt_result)

    assert_equal(result, golden)


# ─────────────────────────────────────────────────────────────────────────────
# Logical NOT
# ─────────────────────────────────────────────────────────────────────────────


def test_logical_not_ops(device):
    input_tensor = generate_float32_bits(include_spl_values=True)
    ttnn_op = ttnn.logical_not
    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn_op)
    golden = golden_function(input_tensor, device=device)

    tt_result = ttnn_op(tt_in)
    result = ttnn.to_torch(tt_result)

    assert_equal(result, golden)


# ─────────────────────────────────────────────────────────────────────────────
# Identity, negation, absolute value, sign ops (exact output expected)
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "ttnn_op, include_spl_values",
    [
        (ttnn.identity, False),
        (ttnn.neg, False),
        (ttnn.abs, False),
        (ttnn.sign, False),
        (ttnn.signbit, True),
    ],
)
def test_identity_neg_abs_sign_ops(device, ttnn_op, include_spl_values):
    """Float32 sweep over every bfloat16 value; every output must match torch exactly.

    | Op       | Special values | Reason                                                     |
    |----------|----------------|------------------------------------------------------------|
    | identity | excluded       | device is bit-exact on -0, ±inf and NaN, but assert_equal  |
    | neg      |                | (torch.equal) treats NaN != NaN                            |
    | abs      | excluded       | as above; also abs(-NaN) stays -NaN (torch gives +NaN):    |
    |          |                | SFPABS leaves -NaN unchanged by design (Wormhole ISA)      |
    | sign     | excluded       | sign(NaN) is ±1 (Wormhole copies the NaN's sign bit,       |
    |          |                | Blackhole gives +1); torch gives 0. Tracked in #55827      |
    | signbit  | included       | output is 0 or 1, so assert_equal works; matches torch     |
    """
    input_tensor = generate_float32_bits(include_spl_values=include_spl_values)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn_op)
    golden = golden_function(input_tensor, device=device)

    tt_result = ttnn_op(tt_in)
    result = ttnn.to_torch(tt_result)

    assert_equal(result, golden)


# ─────────────────────────────────────────────────────────────────────────────
# Rounding ops (floor, ceil, trunc, frac) - exact output expected
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "ttnn_op",
    [
        ttnn.floor,
        ttnn.ceil,
        ttnn.trunc,
        ttnn.frac,
    ],
)
def test_rounding_ops(device, ttnn_op):
    input_tensor = generate_float32_bits()

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn_op)
    golden = golden_function(input_tensor, device=device)

    tt_result = ttnn_op(tt_in)
    result = ttnn.to_torch(tt_result)

    assert_equal(result, golden)


# ─────────────────────────────────────────────────────────────────────────────
# Trigonometric and hyperbolic ops
# Each op is tested with its valid input domain using generate_float32_bits_in_range
# ─────────────────────────────────────────────────────────────────────────────


# Bounds sit just above the measured max |err| and max |err|/|device|.
# Relative error is about 1.2e-7. The 2.44e-4 absolute error of sinh and cosh
# near ±9 is one float32 ULP of that output, so rtol covers it and atol stays 0.
@pytest.mark.parametrize(
    "ttnn_op, low, high, atol, rtol",
    [
        (ttnn.acos, -1.0, 1.0, 2.4e-7, 1.2e-7),
        (ttnn.cos, -10.0, 10.0, 1.2e-7, 1.2e-7),
        (ttnn.acosh, 1.0, 100.0, 4.8e-7, 1.2e-7),
        (ttnn.asinh, -100.0, 100.0, 4.8e-7, 1.3e-7),
        (ttnn.sin, -10.0, 10.0, 6.0e-8, 1.2e-7),
        (ttnn.sinh, -9.0, 9.0, 0, 1.3e-7),
        (ttnn.cosh, -9.0, 9.0, 0, 1.2e-7),
        (ttnn.tan, -1.45, 1.45, 4.8e-7, 1.2e-7),
    ],
)
def test_trig_ops(device, ttnn_op, low, high, atol, rtol):
    input_tensor = generate_float32_bits_in_range(low, high)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn_op)
    golden = golden_function(input_tensor, device=device)

    tt_result = ttnn_op(tt_in)
    result = ttnn.to_torch(tt_result)

    assert_allclose(expected_result=golden, actual_result=result, atol=atol, rtol=rtol)


# ─────────────────────────────────────────────────────────────────────────────
# Trig ops with output FTZ handling (asin, atan, atanh)
# These ops produce near-zero outputs for small inputs where the device returns
# the smallest normal (2^-126) instead of exact zero. We zero out the device
# result where golden is 0 and device produced the smallest normal.
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "ttnn_op, low, high, ulp_threshold",
    [
        (ttnn.asin, -1.0, 1.0, 1),
        # 10 values land on exactly 2 float32 ULPs. largest err is x=±0.7109375
        # (0.618028998 vs 0.618028879). Nothing is above 2.
        (ttnn.atan, -100.0, 100.0, 2),
    ],
)
def test_trig_ops_out_ftz(device, ttnn_op, low, high, ulp_threshold):
    input_tensor = generate_float32_bits_in_range(low, high)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn_op)
    golden = golden_function(input_tensor, device=device)

    tt_result = ttnn_op(tt_in)
    result = ttnn.to_torch(tt_result)

    # Device SFPU cannot produce exact zero — it returns the smallest normal instead.
    # Flush both outputs: anything at or below smallest normal becomes zero.
    result = flush_to_zero(result)
    golden = flush_to_zero(golden)

    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=ulp_threshold)


# ─────────────────────────────────────────────────────────────────────────────
# Trig ops over every bfloat16 bit pattern, including -0, ±inf and NaN
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "ttnn_op, golden_fn, ulp_threshold",
    [
        (ttnn.asin, torch.asin, 2),
        (ttnn.acos, torch.acos, 1),
        (ttnn.atan, torch.atan, 2),
        (ttnn.sinh, torch.sinh, 2),
        (ttnn.cosh, torch.cosh, 1),
        (ttnn.asinh, torch.asinh, 1),
        (ttnn.acosh, torch.acosh, 1),
        (ttnn.atanh, torch.atanh, 2),
    ],
    ids=["asin", "acos", "atan", "sinh", "cosh", "asinh", "acosh", "atanh"],
)
def test_trig_ops_all_bf16_bitpatterns(device, ttnn_op, golden_fn, ulp_threshold):
    """Float32 sweep over every bfloat16 bit pattern, special values included.

    Covers what the bounded sweeps above leave out: out-of-domain inputs, large
    |x| and ±inf/NaN inputs.

    | Op    | Finite results | Out-of-range and special inputs                     |
    |-------|----------------|-----------------------------------------------------|
    | asin  | ULP ≤ 2        | |x| > 1 → NaN                                       |
    | acos  | ULP ≤ 1        | |x| > 1 → NaN                                       |
    | atan  | ULP ≤ 2        | |x| > 100 in ULP; ±inf → ±pi/2                      |
    | sinh  | ULP ≤ 2        | overflow to ±inf near ±89; ±inf → ±inf              |
    | cosh  | ULP ≤ 1        | overflow to +inf near ±89; ±inf → +inf              |
    | asinh | ULP ≤ 1        | ±inf → ±inf                                         |
    | acosh | ULP ≤ 1        | x < 1 → NaN; +inf → +inf                            |
    | atanh | ULP ≤ 2        | ±1 → ±inf; |x| > 1 → NaN                            |
    | all   |                | NaN → NaN; NaN and signed inf positions match torch |

    ULP bounds are the measured maxima. sin, cos and tan are not here: past
    |x| ~ 1e4 their range reduction loses accuracy (and returns inf for some
    large inputs), so they stay in test_trig_ops.

    The golden is float64 rounded to float32: float32 torch.sinh/cosh overflow
    at ±89 even where the rounded result is finite.
    """
    input_tensor = generate_float32_bits(include_spl_values=True)

    tt_in = ttnn.from_torch(
        input_tensor,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        preserve_nan_values=True,
    )

    golden = flush_subnormal_values_to_zero(golden_fn(input_tensor.double()).to(torch.float32))
    result = ttnn.to_torch(ttnn_op(tt_in))

    # allow_nonfinite requires NaN and signed inf at the same positions as the golden.
    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=ulp_threshold, allow_nonfinite=True)


# ─────────────────────────────────────────────────────────────────────────────
# atanh is finite only on (-1, 1). The largest bfloat16 strictly inside that
# interval is 1 - 2^-7. On that interval, 50 values are exactly 2 float32 ULPs
# (two adjacent floats) and none are worse. |x| = 1 is signed inf, |x| > 1 is NaN.
# ─────────────────────────────────────────────────────────────────────────────

ATANH_INTERIOR = 1.0 - 2.0**-7


def test_atanh(device):
    input_tensor = generate_float32_bits_in_range(-ATANH_INTERIOR, ATANH_INTERIOR)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn.atanh)
    golden = golden_function(input_tensor, device=device)

    tt_result = ttnn.atanh(tt_in)
    result = ttnn.to_torch(tt_result)

    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=2)


def test_atanh_outside_domain(device):
    negative = generate_float32_bits_in_range(-100.0, -1.0)
    positive = generate_float32_bits_in_range(1.0, 100.0)
    input_tensor = torch.cat((negative, positive), dim=0)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    tt_result = ttnn.atanh(tt_in)
    result = ttnn.to_torch(tt_result)

    # x = ±1 is signed inf. |x| > 1 is NaN. Both match torch.
    assert torch.equal(torch.isposinf(result), input_tensor == 1)
    assert torch.equal(torch.isneginf(result), input_tensor == -1)
    assert torch.equal(torch.isnan(result), input_tensor.abs() > 1)


# ─────────────────────────────────────────────────────────────────────────────
# deg2rad: multiply by pi/180 (safe for full range but FTZ near zero)
# rad2deg: multiply by 180/pi (large inputs overflow, limit range)
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "ttnn_op, low, high",
    [
        (ttnn.deg2rad, -1e6, 1e6),
        (ttnn.rad2deg, -5e36, 5e36),
    ],
)
def test_angle_conversion_ops(device, ttnn_op, low, high):
    input_tensor = generate_float32_bits_in_range(low, high)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn_op)
    golden = golden_function(input_tensor, device=device)

    tt_result = ttnn_op(tt_in)
    result = ttnn.to_torch(tt_result)

    result = flush_to_zero(result)
    golden = flush_to_zero(golden)

    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=0)


# ─────────────────────────────────────────────────────────────────────────────
# erfinv: domain [-1, 1]. ±1 are signed inf; allclose accepts matching signs.
# ─────────────────────────────────────────────────────────────────────────────


def test_erfinv(device):
    # Includes ±1 (signed inf).
    # Blackhole: max |err|=3.37e-3 at x=±0.99609375 (2.037 vs 2.040), max |err|/|device|=1.65e-3.
    # Wormhole: max |err|=1.02e-5, max relative err 5.7e-6, max |err| 4.5e-9 for |x| < 1e-3.
    input_tensor = generate_float32_bits_in_range(-1.0, 1.0)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn.erfinv)
    golden = golden_function(input_tensor, device=device)

    result = ttnn.to_torch(ttnn.erfinv(tt_in))
    if is_blackhole():
        assert_allclose(expected_result=golden, actual_result=result, atol=3.4e-3, rtol=1.7e-3)
    else:
        assert_allclose(expected_result=golden, actual_result=result, atol=1e-7, rtol=1e-5)


def test_erfinv_error_bound(device):
    # Every bf16 in [-0.95, 0.95] as float32 input against the float64 erfinv, |err| <= max(1e-3, 2e-3 * |ref|)
    # (Quasar: max |err| 6.2e-4, max relative err 4.5e-4 for |ref| > 0.05). ±1 return signed inf, NaN returns NaN.
    x = generate_bfloat16_bits_in_range(-0.95, 0.95).float()
    ref = torch.erfinv(x.double())
    result = ttnn.to_torch(ttnn.erfinv(to_float32_tt_tensor(x, device))).double()
    err = (result - ref).abs()
    assert torch.all(err <= torch.clamp(2e-3 * ref.abs(), min=1e-3)), err.max()

    edges = torch.tensor([[1.0, -1.0, float("nan"), -float("nan")] * 8], dtype=torch.float32)
    edge_result = ttnn.to_torch(ttnn.erfinv(to_float32_tt_tensor(edges, device)))
    assert torch.all(torch.isposinf(edge_result[:, 0::4])), edge_result
    assert torch.all(torch.isneginf(edge_result[:, 1::4])), edge_result
    assert torch.all(torch.isnan(edge_result[:, 2::4])), edge_result
    assert torch.all(torch.isnan(edge_result[:, 3::4])), edge_result


@pytest.mark.skipif(is_blackhole(), reason="tail accuracy measured on wormhole only")
def test_erfinv_fp32_tail(device):
    # fp32 inputs 1 - k * 2^-24 (k = 1..8192), both signs: |x| in [0.99951, 1), where no bf16 value
    # lies. Max relative err 1.47e-5 against the float64 reference.
    k = torch.arange(1, 2**13 + 1, dtype=torch.float64)
    x = (1.0 - k * 2.0**-24).to(torch.float32)
    input_tensor = torch.cat([x, -x]).reshape(-1, 32)

    result = ttnn.to_torch(ttnn.erfinv(to_float32_tt_tensor(input_tensor, device)))
    golden = torch.erfinv(input_tensor.to(torch.float64)).to(torch.float32)
    assert_allclose(expected_result=golden, actual_result=result, atol=0, rtol=2e-5)


# ─────────────────────────────────────────────────────────────────────────────
# erfc: x >= 5 is clamped (#51137), so the body test covers x < 5 and x >= 5 is
#       checked against torch.erfc in test_erfc_tail, which is xfailed until the clamp is removed.
#       Blackhole is held to 4 float32 ULP; Wormhole keeps its allclose bands.
# ─────────────────────────────────────────────────────────────────────────────

# erfc(2) ≈ 4.68e-3. Wormhole's body atol (1e-4) sits well under that, so a zero result fails there;
# on Blackhole the ULP check catches it directly.
ERFC_BODY_END = 2.0
ERFC_CLAMP = 5.0
ERFC_ULP_THRESHOLD = 4


def _erfc_golden(x, device):
    """Blackhole: float64 erfc rounded once to float32. Wormhole: the ttnn golden function."""
    if is_blackhole():
        return torch.erfc(x.to(torch.float64)).to(torch.float32)
    return ttnn.get_golden_function(ttnn.erfc)(x, device=device)


def _assert_erfc(x, golden, result):
    if is_blackhole():
        assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=ERFC_ULP_THRESHOLD)
        return

    body = x <= ERFC_BODY_END
    mid = (x > ERFC_BODY_END) & (x < ERFC_CLAMP)
    assert body.any() and mid.any()

    assert_allclose(expected_result=golden[body], actual_result=result[body], atol=1e-4, rtol=1e-4)
    assert_allclose(expected_result=golden[mid], actual_result=result[mid], atol=0, rtol=3.2e-1)


def test_erfc(device):
    """Float32 sweep on [-10, 10], for x < 5; the tail is test_erfc_tail.

    Blackhole: <= 4 float32 ULP over the whole range (the kernel measures 4 over all 2^32 inputs below 5).
    Wormhole:  atol=1e-4, rtol=1e-4 for x <= 2 (max abs 9.70e-5 at x=-2.5);
               atol=0, rtol=0.32 for 2 < x < 5 (max rel 0.311).
    """
    input_tensor = generate_float32_bits_in_range(-10.0, 10.0)
    input_tensor = input_tensor[input_tensor < ERFC_CLAMP]

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden = _erfc_golden(input_tensor, device)

    result = ttnn.to_torch(ttnn.erfc(tt_in))
    _assert_erfc(input_tensor, golden, result)


@pytest.mark.skipif(not is_blackhole(), reason="4 ULP erfc is a Blackhole kernel property")
def test_erfc_full_mantissa(device):
    """Float32 inputs with nonzero low mantissa bits, within 4 ULP of float64 erfc rounded once to float32."""
    magnitudes = torch.arange(0, 0x41200000, 4099, dtype=torch.int32).view(torch.float32)  # [0, 10)
    positive = magnitudes[magnitudes < ERFC_CLAMP]
    input_tensor = torch.cat([positive, -magnitudes])
    padding = (-input_tensor.numel()) % 1024
    input_tensor = torch.cat([input_tensor, input_tensor[:padding]]).reshape(-1, 32)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden = _erfc_golden(input_tensor, device)
    result = ttnn.to_torch(ttnn.erfc(tt_in))
    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=ERFC_ULP_THRESHOLD)


@pytest.mark.xfail(
    reason="#51137: |x| >= 5 is clamped instead of decaying.",
)
def test_erfc_tail(device):
    """x >= 5 against torch.erfc: 4 ULP on Blackhole, rtol=0.32 on Wormhole. Expected to fail while the input is clamped at 5."""
    input_tensor = generate_float32_bits_in_range(ERFC_CLAMP, 10.0)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden = _erfc_golden(input_tensor, device)

    result = ttnn.to_torch(ttnn.erfc(tt_in))
    if is_blackhole():
        assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=ERFC_ULP_THRESHOLD)
    else:
        assert_allclose(expected_result=golden, actual_result=result, atol=0, rtol=3.2e-1)


# ─────────────────────────────────────────────────────────────────────────────
# reciprocal: 1/x, swept over the bfloat16 lattice stored as float32
#
# Float32 on wormhole keeps 1/2^126, the smallest normal. Blackhole flushes
# that boundary to signed zero, same as every larger magnitude. Below 2^126,
# wormhole is within 1 ULP. Blackhole (#55797) is 1 ULP for |x| < 2^112 and
# bounded at rtol=5.7e-3 above that (test_reciprocal_blackhole_tail).
#   wormhole  |x| = 2^126   exact signed smallest normal
#   blackhole |x| = 2^126   signed zero (+0 for +2^126, -0 for -2^126)
#   both      |x| > 2^126   signed zero (subnormal reciprocal flushed)
# ─────────────────────────────────────────────────────────────────────────────

RECIPROCAL_FTZ_INPUT = 2.0**126
RECIPROCAL_MAX_INPUT = RECIPROCAL_FTZ_INPUT * (1 - 2.0**-8)  # largest bfloat16 below it

# Largest bfloat16 strictly below 2^112. Blackhole is 1 ULP on this side (#55797).
RECIPROCAL_BH_MAX_INPUT = 2.0**112 * (1 - 2.0**-8)


@pytest.mark.parametrize(
    "low, high",
    [
        (SMALLEST_NORMAL_BF16, RECIPROCAL_MAX_INPUT),
        (-RECIPROCAL_MAX_INPUT, -SMALLEST_NORMAL_BF16),
    ],
    ids=["positive", "negative"],
)
def test_reciprocal(device, low, high):
    """Float32 reciprocal. Wormhole sweeps |x| < 2^126 and stays within 1 ULP.

    Blackhole (#55797) is 1 ULP only for |x| < 2^112, so the sweep stops there.
    [2^112, 2^126) is covered by test_reciprocal_blackhole_tail.
    """
    if is_blackhole():
        if low >= 0:
            high = RECIPROCAL_BH_MAX_INPUT
        else:
            low = -RECIPROCAL_BH_MAX_INPUT

    input_tensor = generate_float32_bits_in_range(low, high)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn.reciprocal)
    golden = golden_function(input_tensor, device=device)

    tt_result = ttnn.reciprocal(tt_in)
    result = ttnn.to_torch(tt_result)

    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=1)


@pytest.mark.skipif(not is_blackhole(), reason="wormhole is 1 ULP up to 2^126, covered by test_reciprocal")
@pytest.mark.parametrize(
    "low, high",
    [
        (2.0**112, RECIPROCAL_MAX_INPUT),
        (-RECIPROCAL_MAX_INPUT, -(2.0**112)),
    ],
    ids=["positive", "negative"],
)
def test_reciprocal_blackhole_tail(device, low, high):
    """Blackhole reciprocal on 2^112 <= |x| < 2^126, where it is not 1 ULP (#55797).

    The Newton step flushes, and the error grows with |x|. Measured |err|/|golden|:

    | |x|            | measured |
    |----------------|----------|
    | [2^112, 2^114) | 6.10e-5  |
    | [2^114, 2^115) | 2.44e-4  |
    | [2^115, 2^116) | 4.27e-4  |
    | [2^116, 2^117) | 7.93e-4  |
    | [2^117, 2^118) | 1.92e-3  |
    | [2^118, 2^119) | 3.66e-3  |
    | [2^119, 2^126) | 5.58e-3  |

    Measured against the device output, max |err|/|device| = 5.62e-3. rtol=5.7e-3 is an upper bound,
    so a fix for #55797 still passes.
    """
    input_tensor = generate_float32_bits_in_range(low, high)

    golden = ttnn.get_golden_function(ttnn.reciprocal)(input_tensor, device=device)
    result = ttnn.to_torch(ttnn.reciprocal(to_float32_tt_tensor(input_tensor, device)))

    assert_allclose(expected_result=golden, actual_result=result, atol=0, rtol=5.7e-3)


@pytest.mark.parametrize(
    "low, high",
    [
        (RECIPROCAL_FTZ_INPUT, MAX_BF16),
        (-MAX_BF16, -RECIPROCAL_FTZ_INPUT),
    ],
    ids=["positive", "negative"],
)
def test_reciprocal_flushes_to_zero(device, low, high):
    """|x| >= 2^126. One input per sign is the boundary; the rest flush.

    1/2^126 is the smallest normal, and float32 returns it with the input's
    sign. Every larger magnitude on this lattice has a subnormal reciprocal,
    which the device flushes to zero while keeping the sign, so the negative
    half is -0.
    """
    input_tensor = generate_float32_bits_in_range(low, high)
    golden = ttnn.get_golden_function(ttnn.reciprocal)(input_tensor, device=device)
    result = ttnn.to_torch(ttnn.reciprocal(to_float32_tt_tensor(input_tensor, device)))

    assert (golden != 0).all(), "expected every reciprocal in this range to be nonzero in torch"

    at_boundary = input_tensor.abs() == RECIPROCAL_FTZ_INPUT
    flushed = input_tensor.abs() > RECIPROCAL_FTZ_INPUT
    assert at_boundary.any() and flushed.any()

    if is_blackhole():
        # 1/2^126 is flushed too. Wormhole returns the signed smallest normal.
        flushed = at_boundary | flushed
    else:
        assert_equal(golden[at_boundary], result[at_boundary])

    flushed_result = result[flushed]
    assert (flushed_result == 0).all(), "subnormal reciprocals must flush to zero"
    assert torch.equal(
        torch.signbit(flushed_result), torch.signbit(input_tensor[flushed])
    ), "flushed reciprocal keeps the input sign, including -0"


def test_reciprocal_zero_and_nonfinite(device):
    """Zeros and infinities match torch, including the sign of 1/-inf.

    NaN still becomes +0. That is the device's current behavior, not an
    endorsement of it. The bfloat16 sweep also lost the sign of 1/-inf; float32
    keeps -0.

        input    | torch (IEEE 754) | device
        ---------+------------------+----------------
        +0       | +inf             | +inf
        -0       | -inf             | -inf
        +inf     | +0               | +0
        -inf     | -0               | -0
        NaN      | NaN              | +0
    """
    special = [0.0, -0.0, float("inf"), float("-inf"), float("nan")]
    input_tensor = torch.ones(32, 32, dtype=torch.float32)
    input_tensor.view(-1)[: len(special)] = torch.tensor(special, dtype=torch.float32)

    result = ttnn.to_torch(ttnn.reciprocal(to_float32_tt_tensor(input_tensor, device))).view(-1)
    pos_zero, neg_zero, pos_inf, neg_inf, nan = (result[i] for i in range(len(special)))

    assert pos_zero == float("inf") and not torch.signbit(pos_zero), "1/+0 must be +inf"
    assert neg_zero == float("-inf") and torch.signbit(neg_zero), "1/-0 must be -inf"

    assert pos_inf == 0.0 and not torch.signbit(pos_inf), "1/+inf is +0"
    assert neg_inf == 0.0 and torch.signbit(neg_inf), "1/-inf is -0"
    assert nan == 0.0 and not torch.signbit(nan), "the device returns +0 for NaN"


# ─────────────────────────────────────────────────────────────────────────────
# square: x^2, overflow when |x| > ~1.84e19; use (-1e19, 1e19)
# ─────────────────────────────────────────────────────────────────────────────


def test_square(device):
    input_tensor = generate_float32_bits_in_range(-1e19, 1e19)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn.square)
    golden = golden_function(input_tensor, device=device)

    tt_result = ttnn.square(tt_in)
    result = ttnn.to_torch(tt_result)

    # Subnormal products flush to zero.
    flushed = torch.abs(golden) < SMALLEST_NORMAL_BF16
    assert flushed.any()
    assert torch.all(result[flushed] == 0), "subnormal squares flush to zero"

    normal = ~flushed
    assert_with_ulp(expected_result=golden[normal], actual_result=result[normal], ulp_threshold=0)


# ─────────────────────────────────────────────────────────────────────────────
# cbrt: cube root, valid for all finite inputs.
# Golden is evaluated in float64 and cast back to float32.
# ─────────────────────────────────────────────────────────────────────────────


def test_cbrt(device):
    input_tensor = generate_float32_bits_in_range(-1e38, 1e38)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn.cbrt)
    golden = golden_function(input_tensor.to(torch.float64)).to(torch.float32)

    tt_result = ttnn.cbrt(tt_in)
    result = ttnn.to_torch(tt_result)

    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=2)


# ─────────────────────────────────────────────────────────────────────────────
# Exponential functions (exp, exp2, expm1)
# exp:   overflow at ~88.5 (-> inf), underflow at ~-87 (-> 0)
# exp2:  overflow at 128 (-> inf), underflow at -126 (-> 0)
# expm1: same overflow as exp; underflow produces -1 for large negative inputs
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "ttnn_op, low, high",
    [
        (ttnn.exp, -87.0, 88.5),
        (ttnn.exp2, -126.0, 127.0),
        (ttnn.expm1, -87.0, 88.5),
    ],
)
def test_exp_ops(device, ttnn_op, low, high):
    input_tensor = generate_float32_bits_in_range(low, high)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn_op)
    golden = golden_function(input_tensor, device=device)

    tt_result = ttnn_op(tt_in)
    result = ttnn.to_torch(tt_result)

    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=1)


def test_exp_allclose(device):
    """exp underflow region (-89, -87) allclose check.

    The ULP sweep in test_exp_ops covers (-87.0, 88.5); this extends into the
    underflow tail where exp(x) approaches the smallest normals. 1020 of 1024
    values are bit-exact. The other 4 (x = -87.5, -88, -88.5, -89) are flushed
    to zero. Largest |err| is 9.98e-39 at x=-87.5, so atol sits just above that
    and rtol stays 0.
    """
    input_tensor = generate_float32_bits_in_range(-89, -87)

    golden_function = ttnn.get_golden_function(ttnn.exp)
    golden = golden_function(input_tensor, device=device)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    tt_result = ttnn.exp(tt_in)
    result = ttnn.to_torch(tt_result)

    assert_allclose(expected_result=golden, actual_result=result, atol=1.0e-38, rtol=0)


def test_exp_full_mantissa(device):
    """exp tested for float32 inputs off the bfloat16 lattice, up to the overflow edge.

    | Inputs                                     | Check   |
    |--------------------------------------------|---------|
    | 4096 evenly spaced values in [-87.3, 88.7] | ULP ≤ 1 |
    | edge points up to the last finite input    | ULP ≤ 1 |
    | (log(FLT_MAX) ≈ 88.7228)                   |         |

    """
    low, high = -87.3, 88.7
    last_finite = torch.nextafter(torch.log(torch.tensor(torch.finfo(torch.float32).max)), torch.tensor(0.0)).item()
    edge_points = torch.tensor(
        [torch.nextafter(torch.tensor(high), torch.tensor(low)).item(), 88.72, last_finite],
        dtype=torch.float32,
    )
    input_tensor = torch.cat([torch.linspace(low, high, 4096, dtype=torch.float32), edge_points]).unique()

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn.exp)
    golden = golden_function(input_tensor, device=device)

    result = ttnn.to_torch(ttnn.exp(tt_in))

    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=1)


def test_exp_special_values(device):
    """exp tested for float32 special value inputs.

    | Input                                  | Expected            |
    |----------------------------------------|---------------------|
    | -inf, -120, -104                       | 0                   |
    | ±0 and bfloat16 subnormals             | 1                   |
    | 89, 100, +inf                          | +inf                |
    | NaN, negative NaN                      | NaN                 |
    """
    negative_nan = torch.tensor([-0x400000], dtype=torch.int32).view(torch.float32)
    subnormals = torch.tensor([1e-40, -1e-40, 1.1e-38, -1.1e-38], dtype=torch.float32)
    input_tensor = torch.cat(
        [
            torch.tensor(
                [
                    -float("inf"),
                    -120.0,
                    -104.0,
                    -0.0,
                    0.0,
                    89.0,
                    100.0,
                    float("inf"),
                    float("nan"),
                ],
                dtype=torch.float32,
            ),
            negative_nan,
            subnormals,
        ]
    )

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn.exp)
    golden = golden_function(input_tensor, device=device)

    result = ttnn.to_torch(ttnn.exp(tt_in))

    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=1, allow_nonfinite=True)


def test_exp2_allclose(device):
    """exp2 underflow region (-127, -126) allclose check.

    The 2 values in the underflow tail (x = -126.5, -127) are flushed to zero.
    Largest |err| is 8.31e-39 at x=-126.5, so atol sits just above that and
    rtol stays 0.
    """
    input_tensor = generate_float32_bits_in_range(-127, -126)

    golden_function = ttnn.get_golden_function(ttnn.exp2)
    golden = golden_function(input_tensor, device=device)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    tt_result = ttnn.exp2(tt_in)
    result = ttnn.to_torch(tt_result)

    assert_allclose(actual_result=result, expected_result=golden, atol=8.4e-39, rtol=0)


def test_exp2_full_mantissa(device):
    """exp2 on float32 inputs off the bfloat16 lattice, up to the overflow edge.

    | Inputs                                       | Check   |
    |----------------------------------------------|---------|
    | 4096 evenly spaced values in each of         | ULP ≤ 1 |
    | [-126, 127], [-5, 5] and [-0.5, 0.5]         |         |
    | edge points up to the last finite input      | ULP ≤ 1 |
    | (largest float32 below 128)                  |         |

    """
    low, high = -126.0, 127.0
    last_finite = torch.nextafter(torch.tensor(128.0), torch.tensor(0.0)).item()
    edge_points = torch.tensor([127.5, last_finite], dtype=torch.float32)
    input_tensor = torch.cat(
        [
            torch.linspace(low, high, 4096, dtype=torch.float32),
            torch.linspace(-5.0, 5.0, 4096, dtype=torch.float32),
            torch.linspace(-0.5, 0.5, 4096, dtype=torch.float32),
            edge_points,
        ]
    ).unique()

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn.exp2)
    golden = golden_function(input_tensor, device=device)

    result = ttnn.to_torch(ttnn.exp2(tt_in))

    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=1)


def test_exp2_special_values(device):
    """exp2 on the inputs the bfloat16 sweeps replace with 0, plus both saturation ends.

    | Input                         | Expected                                  |
    |-------------------------------|-------------------------------------------|
    | -inf                          | 0                                         |
    | -149                          | 0 (golden 2^-149 is subnormal; device FTZ)|
    | ±0 and bfloat16 subnormals    | 1                                         |
    | 128, +inf                     | +inf                                      |
    | NaN, negative NaN             | NaN                                       |
    """
    positive_nan = torch.tensor([float("nan")], dtype=torch.float32)
    subnormals = torch.tensor([1e-40, -1e-40, 1.1e-38, -1.1e-38], dtype=torch.float32)
    input_tensor = torch.cat(
        [
            torch.tensor([-float("inf"), -149.0, -0.0, 0.0, 128.0, float("inf")], dtype=torch.float32),
            positive_nan,
            -positive_nan,
            subnormals,
        ]
    )

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn.exp2)
    golden = flush_subnormal_values_to_zero(golden_function(input_tensor, device=device))

    result = ttnn.to_torch(ttnn.exp2(tt_in))

    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=1, allow_nonfinite=True)


def test_expm1_saturation(device):
    """expm1 outside the test_exp_ops sweep, sampled per binade.

    | Inputs                                         | Expected | Check   |
    |------------------------------------------------|----------|---------|
    | [-MAX_BF16, -87]: first, middle and last       | -1       | ULP ≤ 1 |
    | bfloat16 mantissa of every binade, plus -87    |          |         |
    | [89, MAX_BF16]: same sampling, plus 89 (the    | +inf     | exact   |
    | first bfloat16 above log(FLT_MAX))             |          |         |

    Every input here saturates, so a few values per binade (power-of-two
    interval) are enough to catch a magnitude where range reduction breaks.
    """
    input_tensor = torch.cat([-bf16_binade_samples(87.0), bf16_binade_samples(89.0)])

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn.expm1)
    golden = golden_function(input_tensor, device=device)

    result = ttnn.to_torch(ttnn.expm1(tt_in))

    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=1, allow_nonfinite=True)


def test_expm1_full_mantissa(device):
    """expm1 on float32 inputs off the bfloat16 lattice, up to the overflow edge.

    | Inputs                                       | Check   |
    |----------------------------------------------|---------|
    | 4096 evenly spaced values in each of         | ULP ≤ 1 |
    | [-87.3, 88.7], [-1, 1] and [-1e-3, 1e-3]     |         |
    | edge points up to the last finite input      | ULP ≤ 1 |
    | (log(FLT_MAX) ≈ 88.7228)                     |         |

    test_exp_ops only sees bfloat16 values (lower 16 mantissa bits zero), so it
    never checks full-mantissa rounding, the cancellation-prone region near 0,
    or (88.5, 88.7228].
    """
    low, high = -87.3, 88.7
    last_finite = torch.nextafter(torch.log(torch.tensor(torch.finfo(torch.float32).max)), torch.tensor(0.0)).item()
    edge_points = torch.tensor([-1e-6, 1e-6, 88.72, last_finite], dtype=torch.float32)
    input_tensor = torch.cat(
        [
            torch.linspace(low, high, 4096, dtype=torch.float32),
            torch.linspace(-1.0, 1.0, 4096, dtype=torch.float32),
            torch.linspace(-1e-3, 1e-3, 4096, dtype=torch.float32),
            edge_points,
        ]
    ).unique()

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn.expm1)
    golden = golden_function(input_tensor, device=device)

    result = ttnn.to_torch(ttnn.expm1(tt_in))

    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=1)


def test_expm1_special_values(device):
    """expm1 on the inputs the bfloat16 sweeps replace with 0, plus both saturation ends.

    | Input                      | Expected                              |
    |----------------------------|---------------------------------------|
    | -inf                       | -1                                    |
    | +0                         | +0                                    |
    | -0                         | +0 (torch gives -0; sign not checked) |
    | subnormals                 | 0 (input and golden flushed)          |
    | ±1e-30                     | ±1e-30 (expm1(x) ≈ x for tiny x)      |
    | +inf                       | +inf                                  |
    | NaN, negative NaN          | NaN                                   |

    The ULP check treats -0 and +0 as equal, so the device's +0 for
    expm1(-0) passes.
    """
    positive_nan = torch.tensor([float("nan")], dtype=torch.float32)
    subnormals = torch.tensor([1e-40, -1e-40, 1.1e-38, -1.1e-38], dtype=torch.float32)
    input_tensor = torch.cat(
        [
            torch.tensor([-float("inf"), -0.0, 0.0, -1e-30, 1e-30, float("inf")], dtype=torch.float32),
            positive_nan,
            -positive_nan,
            subnormals,
        ]
    )

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn.expm1)
    golden = flush_subnormal_values_to_zero(golden_function(input_tensor, device=device))

    result = ttnn.to_torch(ttnn.expm1(tt_in))

    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=1, allow_nonfinite=True)


# ─────────────────────────────────────────────────────────────────────────────
# digamma and multigammaln
# digamma: defined for x > 0, LUT kernel fitted on [0.01, 102], asymptotic for x > 102
# multigammaln: requires x > 1.5 (uses lgamma(x) and lgamma(x-0.5))
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "ttnn_op, low, high, atol, rtol",
    [
        # ULP is unstable where digamma crosses zero (x ≈ 1.461). Measured on the
        # bfloat16 lattice in float32: max |err| = 1.43e-6, max |err|/|device| = 1.48e-4.
        (ttnn.digamma, 1.0, 102.0, 1.5e-6, 1.5e-4),
        # largest err point is x = 2.015625 (3.854 vs 3.807): max |err| = 4.76e-2,
        # max |err|/|device| = 1.25e-2.
        (ttnn.multigammaln, 1.6, 100.0, 5e-2, 1.3e-2),
    ],
)
def test_digamma_multigammaln(device, ttnn_op, low, high, atol, rtol):
    input_tensor = generate_float32_bits_in_range(low, high)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn_op)
    golden = golden_function(input_tensor, device=device)

    tt_result = ttnn_op(tt_in)
    result = ttnn.to_torch(tt_result)

    assert_allclose(expected_result=golden, actual_result=result, atol=atol, rtol=rtol)


def test_digamma_large_x(device):
    """Regression guard for digamma at large x (issue #45520: "behaves bad for x>1000").

    The LUT kernel is fit on [0.01, 102]; beyond it a Bernoulli asymptotic branch
    (ln(x) - 1/2x - 1/12x^2 + ...) restores the (1, inf) support the pre-LUT composite
    op had. ``test_digamma_multigammaln`` sweeps [1, 102], so this covers the LUT-to-asymptotic
    crossover at 102 and several decades past x=1000.
    """
    xs = torch.tensor(
        [[101.0, 102.0, 103.0, 150.0, 500.0, 1000.0, 5000.0, 1e4, 5e4, 1e5, 5e5, 1e6, 1e7, float("inf")]],
        dtype=torch.float32,
    )
    golden = torch.digamma(xs.to(torch.float64)).to(torch.float32)
    input_tensor = ttnn.from_torch(xs, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.to_torch(ttnn.digamma(input_tensor))
    # Asymptotic branch from x=103: max |err| = 5.88e-3 at x=1e7, max |err|/|device| = 5.56e-4 at x=103.
    assert_allclose(expected_result=golden, actual_result=output_tensor, atol=6e-3, rtol=6e-4)


def test_digamma_small_x(device):
    """Guard the steep near-pole region below 1. psi has a pole at 0 (psi(x) ~ -1/x)."""
    xs = torch.tensor(
        [[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.75, 1.9, 1.99]],
        dtype=torch.float32,
    )
    golden = torch.digamma(xs.to(torch.float64)).to(torch.float32)
    input_tensor = ttnn.from_torch(xs, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.to_torch(ttnn.digamma(input_tensor))
    # largest err point is x=0.01: max |err| = 6.03e-4, max |err|/|device| = 6.0e-6.
    assert_allclose(expected_result=golden, actual_result=output_tensor, atol=6.1e-4, rtol=6.1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# lgamma: defined for all reals except poles at 0, -1, -2, ...
# ─────────────────────────────────────────────────────────────────────────────


def test_lgamma(device):
    """lgamma on [-1000, 1000]. Poles are checked in test_lgamma_poles and left out of these slices.

    The 11% error is only 0.4 < x < 0.7 (x=0.51171875, 0.499 vs 0.550). atol=0 on every slice.

    | x                | rtol   | measured |err|/|device| |
    |------------------|--------|-------------------------|
    | 0.4 < x < 0.7    | 1.1e-1 | 1.01e-1                 |
    | rest of (0, 1)   | 1.9e-2 | 1.85e-2                 |
    | outside (0, 1)   | 5.1e-4 | 4.98e-4                 |
    """
    input_tensor = generate_float32_bits_in_range(-1000, 1000).flatten()
    # masking poles at 0, -1, -2, ...
    is_non_positive_int = (input_tensor <= 0) & (input_tensor == torch.floor(input_tensor))
    input_tensor = input_tensor[~is_non_positive_int]

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn.lgamma)
    golden = golden_function(input_tensor, device=device)

    tt_result = ttnn.lgamma(tt_in)
    result = ttnn.to_torch(tt_result)

    pocket = (input_tensor > 0.4) & (input_tensor < 0.7)
    unit_interval = (input_tensor > 0) & (input_tensor < 1) & ~pocket
    outside = ~((input_tensor > 0) & (input_tensor < 1))
    assert pocket.any() and unit_interval.any() and outside.any()

    assert_allclose(expected_result=golden[pocket], actual_result=result[pocket], atol=0, rtol=1.1e-1)
    assert_allclose(expected_result=golden[unit_interval], actual_result=result[unit_interval], atol=0, rtol=1.9e-2)
    assert_allclose(expected_result=golden[outside], actual_result=result[outside], atol=0, rtol=5.1e-4)


def test_lgamma_poles(device):
    """0, -0, and the negative integers in [-1000, 1000] return +inf, matching torch."""
    values = generate_float32_bits_in_range(-1000, 1000).flatten()
    poles = values[(values <= 0) & (values == torch.floor(values))]
    if not torch.any(torch.signbit(poles) & (poles == 0)):
        poles = torch.cat((poles, torch.tensor([-0.0], dtype=torch.float32)))
    assert torch.any(poles == 0) and torch.any(poles == -1)

    golden = ttnn.get_golden_function(ttnn.lgamma)(poles, device=device)
    result = ttnn.to_torch(ttnn.lgamma(to_float32_tt_tensor(poles, device)))

    assert torch.all(torch.isposinf(golden))
    assert torch.all(torch.isposinf(result))


def test_lgamma_large_negative(device):
    """Negative inputs of magnitude >= ~4e36 return +inf, matching torch.

    Every float of that magnitude is an integer, so these are poles. Above ~4e36 the
    reflection's Stirling term (z - 0.5) * log(z) also overflows to +inf, and the
    kernel must let the pole win instead of producing inf - inf.
    """
    # -1e30 is a finite-Stirling control: (z - 0.5) * log(z) = 6.9e31 stays finite, so the
    # old kernel already returned inf - finite = +inf there. The Stirling term overflows from
    # about 4.04e36 onwards; -5e36 (4.2e38) and beyond are the lanes that need the pole override.
    xs = torch.tensor([[-1e30, -5e36, -1e37, -3e38, -3.4e38]], dtype=torch.float32)
    golden = ttnn.get_golden_function(ttnn.lgamma)(xs, device=device)
    result = ttnn.to_torch(ttnn.lgamma(to_float32_tt_tensor(xs, device)))

    assert torch.all(torch.isposinf(golden))
    assert torch.all(torch.isposinf(result)), result


# ─────────────────────────────────────────────────────────────────────────────
# Modified Bessel functions (i0, i1)
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "ttnn_op, low, high, atol, rtol",
    [
        # i0 >= 1, so atol is unnecessary. max |err|/|device| = 2.24e-4 at x=10.
        (ttnn.i0, -10.0, 10.0, 0, 2.3e-4),
        # After the flush below, largest err abs is x=9.9375 (4.88e-4) and largest err rel
        # is x=8 (1.07e-6). Unflushed, x≈2.3e-38 returns 0 against golden ≈1.17e-38.
        (ttnn.i1, -10.0, 10.0, 4.9e-4, 1.1e-6),
    ],
)
def test_bessel_ops(device, ttnn_op, low, high, atol, rtol):
    """i0 is at least 1 on [-10, 10], so atol=0 and rtol=2.3e-4. Same on wormhole and blackhole.

    | |x| range | max abs err | max rel err      |
    |-----------|-------------|------------------|
    | [0, 1)    | 2.98e-7     | 2.98e-7          |
    | [1, 2)    | 4.77e-7     | 2.18e-7          |
    | [2, 4)    | 1.72e-5     | 1.58e-6          |
    | [4, 8)    | 2.55e-2     | 6.14e-5          |
    | [8, 10]   | 0.630       | 2.24e-4 at x=10  |

    i1 on [-10, 10], rtol=1.1e-6.

    | |x| range   | max abs err | max rel err    |
    |-------------|-------------|----------------|
    | [0, 1e-6)   | 1.14e-13    | 3.18e-7        |
    | [1e-6, 0.1) | 7.45e-9     | 4.30e-7        |
    | [0.1, 1)    | 1.19e-7     | 4.10e-7        |
    | [1, 2)      | 2.38e-7     | 2.63e-7        |
    | [2, 4)      | 1.91e-6     | 3.10e-7        |
    | [4, 8)      | 2.75e-4     | 8.70e-7        |
    | [8, 10]     | 4.88e-4     | 1.07e-6 at x=8 |
    """
    input_tensor = generate_float32_bits_in_range(low, high)

    tt_in = to_float32_tt_tensor(input_tensor, device)

    golden_function = ttnn.get_golden_function(ttnn_op)
    golden = golden_function(input_tensor)

    tt_result = ttnn_op(tt_in)
    result = ttnn.to_torch(tt_result)

    # device returns the smallest normal (2^-126) instead of exact zero.
    result = flush_to_zero(result)
    golden = flush_to_zero(golden)

    assert_allclose(expected_result=golden, actual_result=result, atol=atol, rtol=rtol)
