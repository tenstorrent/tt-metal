# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Per-element ULP tests for the GELU SFPU variants with BF16 and FP32 inputs.

For each ttnn.GeluVariant the test runs the kernel on a representative input
set (BF16: exhaustive over every finite 16-bit pattern; FP32: sample-based
over [-10, 10] plus targeted edge cases) and compares per-element to the
matching torch.nn.functional.gelu reference with a ULP-based assertion.
"""

import math

import pytest
import torch
import ttnn
from loguru import logger

from tests.ttnn.utils_for_testing import ulp_distance
from tt_py_test_utils_common.utility_functions import is_blackhole, is_wormhole_b0

pytestmark = pytest.mark.use_module_device


_VARIANTS = {
    "accurate": (ttnn.GeluVariant.Accurate, "none"),
    "fast_lut": (ttnn.GeluVariant.FastLut, "none"),
    "tanh": (ttnn.GeluVariant.Tanh, "tanh"),
}

# Per-(variant, dtype) ULP bound + tolerated-inputs list.
#   tolerated_inputs = specific input values where +1 ULP above the bound is allowed.
#
# Tanh FP32 (400):
#   The kernel uses `0.5 * x * (1 + tanh(scaled))`, which is torch's
#   CPU FP32 implementation. The `(1 + tanh)` step is a `1 - tiny` cancellation
#   that loses ~9-10 bits of FP32 precision: the result inherits the absolute
#   precision of tanh at magnitude 1.0 (~1 FP32 ULP = 6e-8) regardless of how
#   small `(1 + tanh)` actually is. For inputs like x = -3.117 the
#   `(1 + tanh) ~ 1.6e-3`, where the ULP is 1.9e-10, so 6e-8 absolute = ~300
#   FP32 ULPs. Computing via the sigmoid identity `x * sigmoid(2*scaled)`
#   avoids cancellation but diverges from torch by a similar magnitude.
#
# Tanh negative tail:
#   Held to the same ULP bound as every other input. Below x = -10.06 the exact
#   result is subnormal, which the device flushes, so it must be zero there.
#   Architectures taking the original bfloat16 path use an absolute-error bound.
_THRESHOLDS = {
    ("accurate", "bf16"): (128, []),
    ("accurate", "fp32"): (1_000_000_000, []),
    ("fast_lut", "bf16"): (30_000, []),
    ("fast_lut", "fp32"): (2_000_000_000, []),
    ("tanh", "bf16"): (0, [-4.625, -4.8125]),
    ("tanh", "fp32"): (400, []),
}

_TANH_TAIL_OUTPUT_THRESHOLD = 5.0e-3
_TANH_TAIL_ABS_TOLERANCE = 5.0e-7

# Tile-aligned input grid size. 256x256 = 65536 elements, 8x8 tiles.
_GRID = (256, 256)


def _all_inputs(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate test inputs for the given dtype.

    BF16: exhaustively enumerate every finite 16-bit pattern.
    FP32: sample-based — uniform [-10, 10] padded with targeted edge cases.

    Returns (input_tensor, finite_mask). The finite_mask flags NaN/Inf slots.
    """
    if dtype == torch.bfloat16:
        bits = torch.arange(0, 65536, dtype=torch.int32)
        # NaN/Inf: exponent (bits[14:7]) == 0xFF, i.e. bits & 0x7F80 == 0x7F80.
        finite = (bits & 0x7F80) != 0x7F80
        bits_safe = torch.where(finite, bits, torch.zeros_like(bits))
        x = bits_safe.to(torch.int16).contiguous().view(torch.bfloat16).reshape(_GRID)
        return x, finite.reshape(_GRID)

    # FP32: Front-load edge cases (saturation boundary, polynomial-threshold transition, BF16
    # 1-ULP offenders, denormal boundary, ±0, ±1) so they're always covered.
    torch.manual_seed(0)
    edges = torch.tensor(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.6,
            -0.6,  # tanh-internal polynomial-vs-sigmoid threshold
            0.75,
            -0.75,
            4.625,
            -4.625,  # BF16 1-ULP offenders
            4.8125,
            -4.8125,
            5.0625,
            -5.0625,  # negative-saturation boundary
            5.15625,
            -5.15625,
            8.66,
            -8.66,  # TANH_SAT_THRESHOLD (in terms of `scaled`)
            10.0,
            -10.0,  # well past saturation
            1e-10,
            -1e-10,  # tiny normal
            1e-30,
            -1e-30,  # very tiny normal
        ],
        dtype=torch.float32,
    )
    n_total = _GRID[0] * _GRID[1]
    bulk = torch.empty(n_total - edges.numel(), dtype=torch.float32).uniform_(-10.0, 10.0)
    x = torch.cat([edges, bulk]).reshape(_GRID)
    return x, torch.ones(_GRID, dtype=torch.bool)


@pytest.mark.parametrize("variant_name", list(_VARIANTS.keys()))
@pytest.mark.parametrize(
    "dtype_name,torch_dtype,tt_dtype",
    [
        ("bf16", torch.bfloat16, ttnn.bfloat16),
        ("fp32", torch.float32, ttnn.float32),
    ],
)
def test_gelu_variant_accuracy(device, variant_name, dtype_name, torch_dtype, tt_dtype):
    """Per-element ULP comparison vs PyTorch CPU reference, BF16 or FP32 inputs."""
    variant_enum, torch_approximate = _VARIANTS[variant_name]
    ulp_threshold, tolerated_inputs = _THRESHOLDS[(variant_name, dtype_name)]
    if (variant_name, dtype_name) == ("tanh", "fp32") and (is_wormhole_b0() or is_blackhole()):
        ulp_threshold = 161

    input_tensor, finite_mask = _all_inputs(torch_dtype)

    # Reference: compute in FP32 from the dtype-quantised input, then round to the
    # input dtype. For both BF16 and FP32 we use torch's FP32 path as the reference.
    expected = torch.nn.functional.gelu(input_tensor.float(), approximate=torch_approximate).to(torch_dtype)
    new_bf16_tail = (variant_name, dtype_name) == ("tanh", "bf16") and is_wormhole_b0()
    if new_bf16_tail:
        ulp_threshold, tolerated_inputs = 1, []
    short_tanh_tail = variant_name == "tanh" and dtype_name == "bf16" and not (is_blackhole() or new_bf16_tail)
    if variant_name == "tanh" and not short_tanh_tail:
        # torch's float32 0.5 * x * (1 + tanh(u)) cancels for x < -3, so use the cancellation-free
        # x / (1 + exp(-2u)) in float64 as the reference.
        x64 = input_tensor.double()
        u = math.sqrt(2.0 / math.pi) * (x64 + 0.044715 * x64**3)
        expected = (x64 / (1.0 + torch.exp(-2.0 * u))).to(torch_dtype)

    tt_input = ttnn.from_torch(input_tensor, dtype=tt_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    tt_output = ttnn.gelu(tt_input, variant=variant_enum)
    actual = ttnn.to_torch(tt_output)

    # Drop NaN/Inf slots (tested separately), but first make sure finite
    # reference outputs did not become non-finite on device.
    finite_reference = finite_mask & ~expected.isnan() & ~expected.isinf()
    bad_actual_nonfinite = finite_reference & (actual.isnan() | actual.isinf())
    assert not bad_actual_nonfinite.any(), (
        f"{variant_name} [{dtype_name}]: device produced NaN/Inf for "
        f"{int(bad_actual_nonfinite.sum().item())} finite reference outputs"
    )
    if is_blackhole() and (variant_name, dtype_name) == ("tanh", "bf16"):
        # Blackhole runs the generated kernel here, held below 1 ULP of the exact result instead.
        _generated_gelu_tanh_assert(input_tensor.flatten(), actual.flatten())
        return
    valid = finite_reference & ~actual.isnan() & ~actual.isinf()
    ulps = ulp_distance(expected, actual)

    # Inputs where |x| < 2^-125 cause the kernel's `0.5 * x` intermediate to
    # land below FP32's smallest normal (2^-126), where Tenstorrent's SFPU
    # FTZs the result to 0. Torch's FP32 path retains the denormal and rounds
    # it back up on the final cast. Excluded from the assertion.
    FTZ_INPUT_THRESHOLD = 2.0**-125  # ~2.35e-38
    ftz_safe = input_tensor.abs() >= FTZ_INPUT_THRESHOLD
    assertable = valid & ftz_safe
    if variant_name == "tanh" and not short_tanh_tail:
        subnormal_output = assertable & (expected.abs().float() < 2.0**-126)
        assert (actual.float()[subnormal_output].abs() <= 2.0**-126).all()
        assertable = assertable & ~subnormal_output
    if short_tanh_tail:
        tail = assertable & (input_tensor < 0) & (expected.abs().float() < _TANH_TAIL_OUTPUT_THRESHOLD)
        assert (actual.float() - expected.float()).abs()[tail].max() <= _TANH_TAIL_ABS_TOLERANCE
        assertable = assertable & ~tail

    # Log max/mean ULP and the single worst offender for the assertable set.
    assertable_ulps = ulps[assertable]
    max_ulp = int(assertable_ulps.max().item()) if assertable.any() else 0
    mean_ulp = float(assertable_ulps.float().mean().item()) if assertable.any() else 0.0
    logger.info(
        f"gelu variant={variant_name} dtype={dtype_name} approximate={torch_approximate!r}: "
        f"inputs={int(assertable.sum().item())}  max ULP={max_ulp}  mean ULP={mean_ulp:.4f}"
    )
    if max_ulp > 0:
        flat_assertable = assertable.flatten()
        flat_ulps = ulps.flatten()
        worst_i = int((flat_ulps * flat_assertable).argmax().item())
        logger.info(
            f"  worst offender: input={input_tensor.flatten()[worst_i].item():.6g}  "
            f"expected={expected.flatten()[worst_i].item():.6g}  "
            f"actual={actual.flatten()[worst_i].item():.6g}  ulp={int(flat_ulps[worst_i].item())}"
        )

    excluded_count = int((valid & ~ftz_safe).sum().item())
    if excluded_count > 0:
        excluded_max = int(ulps[valid & ~ftz_safe].max().item())
        logger.info(
            f"  [note] {excluded_count} inputs with |x| < 2^-125 excluded from the strict ULP "
            f"assertion (SFPU FTZ on the 0.5*x intermediate). Their max ULP was {excluded_max}."
        )
    if ulp_threshold is not None:
        # Tolerated inputs get +1 ULP grace.
        is_tolerated = torch.zeros_like(input_tensor, dtype=torch.bool)
        for v in tolerated_inputs:
            is_tolerated = is_tolerated | (input_tensor == torch.tensor(v, dtype=torch_dtype))

        strict_mask = assertable & ~is_tolerated
        max_strict_ulp = int(ulps[strict_mask].max().item()) if strict_mask.any() else 0
        assert max_strict_ulp <= ulp_threshold, (
            f"{variant_name} [{dtype_name}]: max ULP {max_strict_ulp} > {ulp_threshold} on "
            f"strict-assertable inputs (excluding FTZ band and {len(tolerated_inputs)} tolerated)."
        )

        if is_tolerated.any():
            loose_mask = assertable & is_tolerated
            max_loose_ulp = int(ulps[loose_mask].max().item()) if loose_mask.any() else 0
            assert max_loose_ulp <= ulp_threshold + 1, (
                f"{variant_name} [{dtype_name}]: max ULP {max_loose_ulp} > {ulp_threshold + 1} "
                f"on tolerated inputs ({tolerated_inputs}). Residue grew beyond the documented 1 ULP."
            )


def _accurate_fp32_inputs() -> torch.Tensor:
    torch.manual_seed(1)
    n = _GRID[0] * _GRID[1]
    edges = torch.tensor([14.14, 14.15, 14.16, -14.14, -14.15, -14.16, 1e3, 3e38, -5.54, -5.5426], dtype=torch.float32)
    k = (n - edges.numel()) // 4
    parts = [
        torch.linspace(0.0, 14.15, k),
        torch.linspace(-3.0, 0.0, k),
        torch.empty(k).uniform_(-5.5426, -3.0),
        torch.empty(n - edges.numel() - 3 * k).uniform_(14.16, 30.0),
    ]
    return torch.cat([edges, *parts]).reshape(_GRID)


# Blackhole's fp32 gelu differs from Wormhole's in sfpu_reciprocal and has not been run against these bounds,
# which were measured on Quasar and Wormhole.
_SKIP_BLACKHOLE_FP32_GELU = pytest.mark.skipif(is_blackhole(), reason="fp32 gelu bounds not measured on Blackhole")


@_SKIP_BLACKHOLE_FP32_GELU
def test_gelu_accurate_fp32_bounds(device):
    """Accurate FP32 GELU vs an FP64 reference: <= 4 ULP on [0, 14.15], <= 1024 ULP on [-3, 0) (cancellation),
    abs error <= 2e-6 on [-5.5426, -3), and exactly x above 10*sqrt(2), where only min(phi, 1) bounds
    the CDF."""
    x = _accurate_fp32_inputs()
    tt_input = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    actual = ttnn.to_torch(ttnn.gelu(tt_input, variant=ttnn.GeluVariant.Accurate)).float()
    expected = torch.nn.functional.gelu(x.double()).float()
    ulps = ulp_distance(expected, actual)

    pos = (x >= 0) & (x <= 14.15)
    neg = (x >= -3.0) & (x < 0)
    tail = (x >= -5.5426) & (x < -3.0)
    big = x > 14.15
    assert int(ulps[pos].max()) <= 4, f"max ULP {int(ulps[pos].max())} on [0, 14.15]"
    assert int(ulps[neg].max()) <= 1024, f"max ULP {int(ulps[neg].max())} on [-3, 0)"
    abs_err = float((actual[tail].double() - expected[tail].double()).abs().max())
    assert abs_err <= 2e-6, f"max abs error {abs_err} on [-5.5426, -3)"
    assert torch.equal(actual[big], x[big]), "gelu(x) != x above 10*sqrt(2)"
    assert torch.all(actual[x < -5.5426] == 0), "gelu(x) != 0 below -5.5426"


@_SKIP_BLACKHOLE_FP32_GELU
def test_gelu_accurate_fp32_then_reciprocal(device):
    """gelu then reciprocal in one kernel: a sanity check of the chain. recip's own init programs every vConstFloatPrgm
    it reads, so this does not catch an op that reads what gelu_init left in vConstFloatPrgm1..3."""
    x = torch.linspace(0.5, 14.0, _GRID[0] * _GRID[1]).reshape(_GRID)
    tt_input = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    chain = [ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 0.0), ttnn.UnaryWithParam(ttnn.UnaryOpType.RECIP)]
    actual = ttnn.to_torch(ttnn.unary_chain(tt_input, chain)).double()
    expected = 1.0 / torch.nn.functional.gelu(x.double())
    rel = float(((actual - expected) / expected).abs().max())
    assert rel <= 1e-5, f"max relative error {rel}"


def test_gelu_legacy_bool_matches_fast_lut(device):
    """fast_and_approximate_mode=True must be bitwise-identical to variant=FastLut
    across the full BF16 input space."""
    input_bf16, _ = _all_inputs(torch.bfloat16)
    tt_input = ttnn.from_torch(input_bf16, layout=ttnn.TILE_LAYOUT, device=device)

    out_variant = ttnn.to_torch(ttnn.gelu(tt_input, variant=ttnn.GeluVariant.FastLut))
    out_legacy = ttnn.to_torch(ttnn.gelu(tt_input, fast_and_approximate_mode=True))
    assert torch.equal(out_variant, out_legacy), "Legacy bool path diverged from variant=FastLut"


def test_gelu_default_matches_accurate(device):
    """ttnn.gelu(x) with no kwargs must resolve to variant=Accurate (nanobind
    overload-resolution sanity check)."""
    input_bf16, _ = _all_inputs(torch.bfloat16)
    tt_input = ttnn.from_torch(input_bf16, layout=ttnn.TILE_LAYOUT, device=device)

    out_default = ttnn.to_torch(ttnn.gelu(tt_input))
    out_accurate = ttnn.to_torch(ttnn.gelu(tt_input, variant=ttnn.GeluVariant.Accurate))
    assert torch.equal(out_default, out_accurate), (
        "ttnn.gelu(x) did not resolve to variant=Accurate — overload resolution may "
        "have picked the legacy bool overload."
    )


def test_tanh_differs_from_accurate(device):
    """variant=Tanh must produce different output from variant=Accurate; if they
    were bitwise-equal, GELU_TANH would be silently dispatching to exact GELU."""
    input_bf16, _ = _all_inputs(torch.bfloat16)
    tt_input = ttnn.from_torch(input_bf16, layout=ttnn.TILE_LAYOUT, device=device)

    out_accurate = ttnn.to_torch(ttnn.gelu(tt_input, variant=ttnn.GeluVariant.Accurate))
    out_tanh = ttnn.to_torch(ttnn.gelu(tt_input, variant=ttnn.GeluVariant.Tanh))
    assert not torch.equal(out_accurate, out_tanh), (
        "variant=Tanh produced the same bits as variant=Accurate — GELU_TANH likely "
        "dispatched to the exact-GELU kernel."
    )


@pytest.mark.parametrize("variant_name", list(_VARIANTS.keys()))
@pytest.mark.parametrize(
    "torch_dtype,tt_dtype",
    [(torch.bfloat16, ttnn.bfloat16), (torch.float32, ttnn.float32)],
    ids=["bf16", "fp32"],
)
def test_gelu_inf_nan_handling(device, variant_name, torch_dtype, tt_dtype):
    """Sanity-check the kernel doesn't silently produce a finite value for +inf,
    -inf, or NaN inputs. Exact non-finite output varies by variant/dtype: BF16
    NaN encoding may get canonicalised to +inf through SFPU pack/convert, and
    fast_lut returns -inf or NaN for -inf (the LUT doesn't apply saturation)."""
    variant_enum, _ = _VARIANTS[variant_name]
    inputs = torch.zeros((32, 32), dtype=torch_dtype)
    inputs[0, 0] = float("inf")
    inputs[0, 1] = float("-inf")
    inputs[0, 2] = float("nan")
    tt_input = ttnn.from_torch(inputs, dtype=tt_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.to_torch(ttnn.gelu(tt_input, variant=variant_enum))

    pos_inf, neg_inf, nan_out = out[0, 0].item(), out[0, 1].item(), out[0, 2].item()
    logger.info(f"{variant_name}/{torch_dtype}: gelu(+inf)={pos_inf} gelu(-inf)={neg_inf} gelu(NaN)={nan_out}")

    # gelu(+inf) -> +inf: consistent saturation = identity across all variants/dtypes.
    assert pos_inf == float("inf"), f"{variant_name}: gelu(+inf) -> {pos_inf!r}, expected +inf"
    # gelu(-inf) and gelu(NaN): accept 0 (saturation) or any non-finite output. We just
    # want to flag if the kernel silently produced a usable finite-nonzero value.
    for name, val in [("gelu(-inf)", neg_inf), ("gelu(NaN)", nan_out)]:
        assert val == 0.0 or not math.isfinite(val), f"{variant_name}: {name} -> {val!r}, expected 0 or any non-finite"


# NaN payloads of both signs. A negative NaN used to fall below the accurate
# kernel's saturation threshold and come back as 0 (#59247).
_NAN_BITS = {
    "fp32": [0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF800001, 0x7FFFFFFF, 0xFFFFFFFF],
    "bf16": [0x7FC0, 0xFFC0, 0x7F81, 0xFF81, 0x7FFF, 0xFFFF],
}


@pytest.mark.parametrize("variant_name", list(_VARIANTS.keys()))
@pytest.mark.parametrize("dtype_name", ["bf16", "fp32"])
def test_gelu_nan_payloads_propagate(device, request, variant_name, dtype_name):
    """gelu(NaN) must never be finite, whatever the NaN's sign or payload.
    FP32 must return NaN. BF16 has no NaN on the SFPU convert/pack path, so a
    non-finite (+-inf) output is accepted there."""
    if variant_name == "accurate" and dtype_name == "bf16":
        # The BF16 piecewise branch still saturates a negative NaN to 0; a guard there
        # costs ~7% on this hot path, so it is tracked separately in #60224.
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason="accurate BF16 gelu maps negative NaN to 0, "
                "see https://github.com/tenstorrent/tt-metal/issues/60224",
            )
        )
    variant_enum, _ = _VARIANTS[variant_name]
    bits = _NAN_BITS[dtype_name]
    if dtype_name == "fp32":
        int_dtype, float_dtype, tt_dtype = torch.int32, torch.float32, ttnn.float32
        signed = [b - (1 << 32) if b >= 1 << 31 else b for b in bits]
    else:
        int_dtype, float_dtype, tt_dtype = torch.int16, torch.bfloat16, ttnn.bfloat16
        signed = [b - (1 << 16) if b >= 1 << 15 else b for b in bits]
    input_bits = torch.tensor(signed, dtype=int_dtype).repeat(32 * 32 // len(bits) + 1)[: 32 * 32]
    inputs = input_bits.view(float_dtype).reshape(32, 32)
    assert torch.isnan(inputs).all()

    tt_input = ttnn.from_torch(inputs, dtype=tt_dtype, layout=ttnn.TILE_LAYOUT, device=device, preserve_nan_values=True)
    out = ttnn.to_torch(ttnn.gelu(tt_input, variant=variant_enum)).float()

    if dtype_name == "fp32":
        bad = ~torch.isnan(out)
    else:
        bad = torch.isfinite(out)
    if bad.any():
        first = bad.view(-1).nonzero()[0].item()
        pytest.fail(
            f"{variant_name}/{dtype_name}: gelu(NaN) produced {bad.sum().item()} unexpected values, "
            f"e.g. input bits {hex(bits[first % len(bits)])} -> {out.view(-1)[first].item()!r}"
        )


def test_gelu_tanh_fast_param_matches_tanh(device):
    """GELU_TANH with param 1 (x / (1 + exp(-2u))) through the generic unary path, over every finite BF16 input,
    against variant=Tanh: <= 1 BF16 ULP where |GELU| >= 1e-3. In the negative tail the accurate path cancels
    (1 + tanh(u) with tanh(u) ~ -1) and the fast one does not, so require only a small absolute difference there."""
    input_bf16, finite = _all_inputs(torch.bfloat16)
    tt_input = ttnn.from_torch(input_bf16, layout=ttnn.TILE_LAYOUT, device=device)

    tanh = ttnn.to_torch(ttnn.gelu(tt_input, variant=ttnn.GeluVariant.Tanh))
    fast = ttnn.to_torch(ttnn.unary_chain(tt_input, [ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU_TANH, 1.0)]))
    assert not torch.equal(tanh, fast), "param 1 produced the accurate kernel's bits: the param was not forwarded"

    core = finite & (tanh.float().abs() >= 1e-3)
    max_ulp = ulp_distance(fast[core], tanh[core]).max().item()
    assert max_ulp <= 1, f"fast GELU_TANH is {max_ulp} BF16 ULP from variant=Tanh where |GELU| >= 1e-3"
    tail = finite & ~core
    tail_err = (fast[tail].float() - tanh[tail].float()).abs().max().item()
    assert tail_err <= 1e-5, f"fast GELU_TANH differs from variant=Tanh by {tail_err} where |GELU| < 1e-3"


def test_gelu_tanh_fast_param_inf_nan_and_saturation(device):
    """GELU_TANH param 1 at the non-finite inputs and the saturation ends: +inf and large positive x pass through
    (exp(-2u) clamps to ~0), large negative x saturates to 0 (exp(-2u) clamps to 2^127 and its reciprocal flushes),
    and -inf / NaN must not come out finite-nonzero (same contract as test_gelu_inf_nan_handling)."""
    inputs = torch.zeros((32, 32), dtype=torch.bfloat16)
    values = [float("inf"), float("-inf"), float("nan"), 1e30, -1e30, 3.0e38, -3.0e38]
    for i, v in enumerate(values):
        inputs[0, i] = v
    tt_input = ttnn.from_torch(inputs, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.to_torch(ttnn.unary_chain(tt_input, [ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU_TANH, 1.0)]))
    pos_inf, neg_inf, nan_out, big, neg_big, huge, neg_huge = (out[0, i].item() for i in range(len(values)))

    assert pos_inf == float("inf"), f"gelu(+inf) -> {pos_inf!r}, expected +inf"
    for name, val in [("gelu(-inf)", neg_inf), ("gelu(NaN)", nan_out)]:
        assert val == 0.0 or not math.isfinite(val), f"{name} -> {val!r}, expected 0 or any non-finite"
    for x, val in [(inputs[0, 3].item(), big), (inputs[0, 5].item(), huge)]:
        assert val == x, f"gelu({x!r}) -> {val!r}, expected identity"
    for x, val in [(-1e30, neg_big), (-3.0e38, neg_huge)]:
        assert val == 0.0, f"gelu({x!r}) -> {val!r}, expected 0"


@pytest.mark.parametrize(
    "torch_dtype,tt_dtype",
    [(torch.float32, ttnn.float32), (torch.bfloat16, ttnn.bfloat16)],
    ids=["fp32", "bf16"],
)
def test_gelu_tanh_negative_tail(device, torch_dtype, tt_dtype):
    """GELU tanh on x in [-9.5, -1], where 0.5 * x * (1 + tanh(u)) cancels as tanh(u) rounds to -1.

    The kernel used to return exactly 0 below x = -6 and up to 200% off in [-6, -4]. The reference is the
    cancellation-free x / (1 + exp(-2u)) in float64 (a float64 1 + tanh(u) cancels too below x = -6.5).
    The float32 bound is the rounding of u, which the exponent amplifies by 2 * |u| (up to ~76 here).
    Below x = -10.06 the exact result is subnormal, so there is nothing left to compare.

    bfloat16 uses the generated kernel on Blackhole and the scaled sigmoid on Wormhole.

    | dtype | check                                    |
    |-------|------------------------------------------|
    | fp32  | relative error <= 2e-5                   |
    | bf16  | <= 1 ULP from the correctly rounded value |
    """
    if torch_dtype == torch.bfloat16 and not (is_blackhole() or is_wormhole_b0()):
        pytest.skip("This architecture uses the original bfloat16 GELU tanh")
    x = torch.linspace(-9.5, -1.0, 1024, dtype=torch_dtype)
    if torch_dtype == torch.float32 or is_wormhole_b0():
        # The exponential is subnormal here but its product with x is still normal.
        x[:3] = torch.tensor([-10.0625, -10.03125, -10.0])
    x = x.reshape(1, 1, 32, 32)
    x64 = x.double()
    u = math.sqrt(2.0 / math.pi) * (x64 + 0.044715 * x64**3)
    expected = (x64 / (1.0 + torch.exp(-2.0 * u))).to(torch_dtype)

    tt_input = ttnn.from_torch(x, dtype=tt_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    actual = ttnn.to_torch(ttnn.gelu(tt_input, variant=ttnn.GeluVariant.Tanh))

    if torch_dtype == torch.float32:
        relative_error = (actual.double() - expected.double()).abs() / expected.double().abs()
        assert relative_error.max() <= 2e-5, f"max relative error {relative_error.max()}"
        if is_wormhole_b0() or is_blackhole():
            assert int(ulp_distance(expected, actual).max()) <= 161
    else:
        assert int(ulp_distance(expected, actual).max()) <= 1


# Generated by tt-polynomial-fitter for gelu_tanh; do not edit below this line.
# Certified within 0.511 ULP of the exact result over every finite BF16 input.

_GENERATED_GELU_TANH_TINY = torch.finfo(torch.float32).tiny  # 2^-126, the smallest normal
_GENERATED_GELU_TANH_BF16_MAX = torch.finfo(torch.bfloat16).max
# Results the kernel may store as 0: within this relative distance above the smallest normal, and at every input at or
# below the next, where the exp leaf's e^-|z| is 0.
_GENERATED_GELU_TANH_BOUNDARY_BAND = 2.0**-12
_GENERATED_GELU_TANH_LOGISTIC_FLUSH_INPUT = -10.0625


def _generated_gelu_tanh_assert(inputs, actual):
    """The generated kernel's BF16 outputs ``actual`` for BF16 ``inputs``: below 1 pure ULP of the exact result of the
    input as the SFPU reads it (a subnormal as 0, as stock does). The exact result is the formula in float64, which
    has no cancellation here. A lane the kernel stores as 0 where the logistic factor underflows, or whose exact
    result lies in the band just above the smallest normal, is not scored; a result below the smallest normal is
    0 or the smallest normal it rounds to."""
    tiny = _GENERATED_GELU_TANH_TINY
    x = inputs.to(torch.float64)
    actual = actual.to(torch.float64)
    x = torch.where(x.abs() < tiny, torch.zeros_like(x), x)
    exact = x / (1 + torch.exp(-(1.5957691216057308 * x + 0.07135481627260025 * x**3)))
    normal = (exact.abs() >= tiny) & (exact.abs() <= _GENERATED_GELU_TANH_BF16_MAX)
    ulp = torch.exp2(torch.floor(torch.log2(exact.abs().clamp(min=tiny))) - 7)  # a BF16 step: 7 stored mantissa bits
    edge = exact.abs() < tiny * (1 + _GENERATED_GELU_TANH_BOUNDARY_BAND)
    flushed = normal & (actual == 0) & ((x <= _GENERATED_GELU_TANH_LOGISTIC_FLUSH_INPUT) | edge)
    scored = ((actual - exact).abs() / ulp)[normal & ~flushed]
    worst, over = scored.max().item(), int((scored >= 1.0).sum())
    assert worst < 1.0, f"max {worst:.4f} pure ULP; {over} of {scored.numel()} scored lanes at or above 1"
    below = ~normal & (exact.abs() < tiny)
    raised = int((actual[below].abs() > tiny).sum())
    assert raised == 0, f"{raised} of {int(below.sum())} results below the smallest normal are stored above it"
