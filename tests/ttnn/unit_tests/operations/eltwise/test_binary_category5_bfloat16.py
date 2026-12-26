# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os

import torch
import pytest
import ttnn
from tests.ttnn.utils_for_testing import (
    assert_equal,
    assert_with_ulp,
    assert_div_by_zero_outputs,
    flush_subnormal_values_to_zero,
    ulp_distance,
)
from tests.ttnn.unit_tests.operations.eltwise.eltwise_test_utils import (
    generate_bfloat16_binary_grid,
    pairwise_inputs,
    to_tt_tensor,
)

pytestmark = pytest.mark.use_module_device

"""
Category 5: division family + power

 1. ttnn.div         - Division, with rounding_mode None / "trunc" / "floor"
 2. ttnn.remainder   - Floating-point remainder (sign follows the divisor)
 3. ttnn.fmod        - Floating-point remainder (sign follows the dividend)
 4. ttnn.div_no_nan  - Division that returns 0 (instead of NaN/inf) when the divisor is 0
 5. ttnn.floor_div   - floor(a / b)
 6. ttnn.pow         - tensor ** exponent (int / float / tensor)

div/div_no_nan are checked exact against the device's own bfloat16 quotient
(see _bf16_quotient). div's trunc/floor modes and floor_div keep the quotient
in float32 until it is rounded, so they're checked exact against torch's
rounded float32 quotient instead (see _rounded_quotient), apart from operands
below 2**-104 (see _tiny_operand). divide's rounding_mode=None also covers
fast_and_approximate_mode=True (the FPU path), which is genuinely distinct
from the accurate/SFPU path the trunc/floor branches force. remainder/fmod
use a magnitude-matched grid since a - b * trunc(a / b) loses precision once
|a / b| is large. pow uses a few ULP of slack and a positive-only base for
non-integer exponents (bfloat16 packs NaN as +inf -- see test_binary_pow in
test_pow.py).

Each op also gets a tensor-scalar variant, checked looser (ULP or atol)
since the scalar overloads don't take the same binary_ng path.
"""


def _bf16_quotient(tt_a, tt_b, input_a, input_b):
    """The bfloat16 quotient ttnn.divide itself computes before rounding_mode
    is applied: subnormal results flush to zero, and |b| >= 2**126 underflows
    the reciprocal to zero too (detected from the device's own plain divide,
    since the cutoff isn't a clean power of two).
    """
    raw_quotient = flush_subnormal_values_to_zero((input_a.float() / input_b.float()).clone())
    bf16_quotient = raw_quotient.to(torch.bfloat16).float()

    plain = ttnn.to_torch(ttnn.divide(tt_a, tt_b, fast_and_approximate_mode=False)).float()
    recip_underflow = (
        (plain == 0) & (bf16_quotient != 0) & (input_b.abs() >= 2.0**126) & torch.isfinite(bf16_quotient)
    )
    # Sanity check on the correction itself, not just the final result: if the
    # device ever stopped underflowing here (or started underflowing
    # elsewhere), this golden would silently follow it and the test would
    # keep passing. Measured ~14,340 lanes on the full pairwise_inputs grid
    # when this was written; a bound this loose only catches the path going
    # fully cold, but that's still strictly better than no check at all.
    assert recip_underflow.sum() > 0, "expected at least one |b| >= 2**126 reciprocal-underflow lane in this grid"
    return torch.where(recip_underflow, torch.zeros_like(bf16_quotient), bf16_quotient)


def _rounded_quotient(input_a, input_b, rounding_mode):
    """trunc/floor of the float32 quotient, narrowed to bfloat16 only after
    rounding -- what div's rounding modes compute. Rounding the bfloat16
    quotient instead is wrong whenever it rounds up onto an integer, e.g.
    floor(386 / 3) would be 129 (#65791).
    """
    quotient = flush_subnormal_values_to_zero(input_a.float() / input_b.float())
    rounded = torch.trunc(quotient) if rounding_mode == "trunc" else torch.floor(quotient)
    return rounded.to(torch.bfloat16).float()


def _tiny_operand(*inputs):
    """Lanes where any nonzero operand is below 2**-104: widening those to
    float32 on device adds ~2**-127 (https://github.com/tenstorrent/tt-metal/issues/66568),
    which the float32 quotient of div's rounding modes inherits.
    """
    mask = torch.zeros_like(inputs[0], dtype=torch.bool)
    for values in inputs:
        values = values.float()
        mask |= (values != 0) & (values.abs() < 2.0**-104)
    return mask


@pytest.mark.parametrize(
    "rounding_mode, fast_and_approximate_mode",
    [(None, True), (None, False), ("trunc", False), ("floor", False)],
)
def test_divide_round_modes(device, rounding_mode, fast_and_approximate_mode):
    """ttnn.divide's rounding_mode over the stratified grid.

    fast_and_approximate_mode only has an effect when rounding_mode is None:
    ExecuteDiv's trunc/floor branch suppresses it on bfloat16 (workaround for
    #43209) after computing the quotient, but forwards it unmodified when
    rounding_mode is None, so that combination genuinely takes the FPU path
    and needs its own tolerance and corrections below. fast_and_approximate_mode
    isn't parametrized for trunc/floor since it's suppressed to an identical
    result either way (see test_divide_trunc_floor_ignore_fast_mode).
    """
    input_a, input_b = pairwise_inputs(include_zero=False)
    tt_a = to_tt_tensor(input_a, device)
    tt_b = to_tt_tensor(input_b, device)
    result = ttnn.to_torch(
        ttnn.divide(tt_a, tt_b, rounding_mode=rounding_mode, fast_and_approximate_mode=fast_and_approximate_mode)
    ).float()

    if fast_and_approximate_mode and rounding_mode is None:
        # FPU-specific: reciprocal underflow at |b| >= 2**126 has to be
        # detected from this test's own (fast) result rather than reused from
        # _bf16_quotient's accurate-mode baseline -- the FPU and SFPU
        # reciprocals don't underflow at exactly the same boundary (see
        # a=127.5, b=2**126 exactly: accurate mode keeps it, fast doesn't).
        raw_quotient = flush_subnormal_values_to_zero((input_a.float() / input_b.float()).clone())
        bf16_quotient = raw_quotient.to(torch.bfloat16).float()
        recip_underflow = (result == 0) & (bf16_quotient != 0) & (input_b.abs() >= 2.0**126)
        assert recip_underflow.sum() > 0, "expected at least one |b| >= 2**126 reciprocal-underflow lane in this grid"
        golden = torch.where(recip_underflow, torch.zeros_like(bf16_quotient), bf16_quotient)

        golden_bf16 = golden.to(torch.bfloat16)
        result_bf16 = result.to(torch.bfloat16)
        both_finite = torch.isfinite(golden_bf16) & torch.isfinite(result_bf16)
        # FPU underflow band: LoFi dest rounding can exceed 2 ULP near the
        # smallest normals (matches category1's test_divide FPU exception).
        above_2_ulp = both_finite & (golden_bf16.abs() < (2.0**-120)) & (ulp_distance(golden_bf16, result_bf16) > 2)
        result = torch.where(above_2_ulp, golden, result)
        # FPU overflow-to-zero and saturate-instead-of-overflow, same as category1.
        overflow_to_zero = torch.isinf(golden) & (result == 0)
        result = torch.where(overflow_to_zero, golden, result)
        bf16_max = torch.finfo(torch.bfloat16).max
        allowed_sat = (
            torch.isinf(golden) & (result.abs() == bf16_max) & (torch.signbit(golden) == torch.signbit(result))
        )
        result = torch.where(allowed_sat, golden, result)

        assert_with_ulp(
            expected_result=golden.to(torch.bfloat16),
            actual_result=result.to(torch.bfloat16),
            ulp_threshold=2,
            allow_nonfinite=True,
        )
        return

    if rounding_mode is None:
        assert_equal(_bf16_quotient(tt_a, tt_b, input_a, input_b), result)
        return

    golden = _rounded_quotient(input_a, input_b, rounding_mode)
    tiny = _tiny_operand(input_a, input_b)
    assert_equal(golden[~tiny], result[~tiny])


@pytest.mark.parametrize("rounding_mode", ["trunc", "floor"])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_divide_round_modes_near_integer(device, rounding_mode, layout):
    """Quotients just short of an integer, where the bfloat16 quotient rounds
    up onto it, e.g. 386 / 3 = 128.67 -> 129 (#65791).
    """
    input_a = torch.tensor([[15.6875, 386.0, 4.9375, 7296.0]], dtype=torch.bfloat16)
    input_b = torch.tensor([[3.140625, 3.0, -0.129882812, -260.0]], dtype=torch.bfloat16)
    tt_a = ttnn.from_torch(input_a, layout=layout, device=device)
    tt_b = ttnn.from_torch(input_b, layout=layout, device=device)

    golden = torch.div(input_a.float(), input_b.float(), rounding_mode=rounding_mode)
    result = ttnn.to_torch(ttnn.divide(tt_a, tt_b, rounding_mode=rounding_mode)).float()
    assert_equal(golden, result)
    result = ttnn.to_torch(ttnn.divide(tt_a, 3.0, rounding_mode=rounding_mode)).float()
    assert_equal(torch.div(input_a.float(), 3.0, rounding_mode=rounding_mode), result)
    # floor_div's inf passthrough goes through ttnn.where, which only takes TILE inputs.
    if rounding_mode == "floor" and layout == ttnn.TILE_LAYOUT:
        assert_equal(golden, ttnn.to_torch(ttnn.floor_div(tt_a, tt_b)).float())


@pytest.mark.parametrize("rounding_mode", ["trunc", "floor"])
def test_divide_round_modes_float32_to_bfloat16(device, rounding_mode):
    """float32 inputs with dtype=bfloat16: the float32 quotient is rounded before it is narrowed, so 386 / 3
    floors to 128, not to the 129 a bfloat16 quotient rounds up to (#65791).
    """
    input_a = torch.tensor([[15.6875, 386.0, 4.9375, 7296.0]], dtype=torch.float32)
    input_b = torch.tensor([[3.140625, 3.0, -0.129882812, -260.0]], dtype=torch.float32)
    tt_a = ttnn.from_torch(input_a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    tt_b = ttnn.from_torch(input_b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    for rhs, torch_rhs in [(tt_b, input_b), (3.0, 3.0)]:
        result = ttnn.divide(tt_a, rhs, rounding_mode=rounding_mode, dtype=ttnn.bfloat16)
        assert result.dtype == ttnn.bfloat16
        golden = torch.div(input_a, torch_rhs, rounding_mode=rounding_mode).bfloat16().float()
        assert_equal(golden, ttnn.to_torch(result).float())


@pytest.mark.parametrize("rounding_mode", ["trunc", "floor"])
@pytest.mark.parametrize("placement", ["row_major_sub_core_grids", "sharded_output_tensor"])
def test_divide_round_modes_narrowing_placement(device, rounding_mode, placement):
    """The float32 quotient is narrowed to bfloat16 after rounding; that step
    has to accept a row-major tensor on a restricted grid and a sharded
    preallocated output without an explicit memory_config.
    """
    torch.manual_seed(0)
    input_a = (torch.randn(1, 1, 64, 64) * 100).bfloat16()
    input_b = (torch.rand(1, 1, 64, 64) * 9 + 1).bfloat16()
    layout = ttnn.ROW_MAJOR_LAYOUT if placement == "row_major_sub_core_grids" else ttnn.TILE_LAYOUT
    tt_a = ttnn.from_torch(input_a, layout=layout, device=device)
    tt_b = ttnn.from_torch(input_b, layout=layout, device=device)

    for rhs, torch_rhs in [(tt_b, input_b.float()), (3.0, 3.0)]:
        if placement == "row_major_sub_core_grids":
            grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
            result = ttnn.divide(tt_a, rhs, rounding_mode=rounding_mode, sub_core_grids=grid)
        else:
            sharded = ttnn.create_sharded_memory_config(
                (64, 64), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=False
            )
            result = ttnn.from_torch(
                torch.zeros(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=sharded
            )
            ttnn.divide(tt_a, rhs, rounding_mode=rounding_mode, output_tensor=result)
            assert result.memory_config() == sharded
        golden = torch.div(input_a.float(), torch_rhs, rounding_mode=rounding_mode).bfloat16()
        assert_equal(golden.float(), ttnn.to_torch(result).float())


@pytest.mark.parametrize("fast_and_approximate_mode", [False, True])
@pytest.mark.parametrize("rounding_mode", ["trunc", "floor"])
def test_divide_round_modes_bfloat8_b(device, rounding_mode, fast_and_approximate_mode):
    """bfloat8_b inputs and output: the float32 quotient is rounded, then narrowed to bfloat8_b. The quotients stay
    below 128 in magnitude, where bfloat8_b's step is at most 1, so every rounded quotient is exact in it. Fast mode
    does not apply to a quotient that is rounded and then narrowed, so it gives the same result.
    """
    torch.manual_seed(0)
    input_a = torch.randint(-120, 121, (1, 1, 64, 64)).float() + torch.rand(1, 1, 64, 64).round(decimals=1)
    input_b = (torch.rand(1, 1, 64, 64) * 7 + 1).round(decimals=1) * torch.where(torch.rand(1, 1, 64, 64) < 0.5, -1, 1)
    tt_a = ttnn.from_torch(input_a, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    tt_b = ttnn.from_torch(input_b, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    # What the device holds: the inputs quantized to bfloat8_b.
    a, b = ttnn.to_torch(tt_a).float(), ttnn.to_torch(tt_b).float()

    result = ttnn.divide(tt_a, tt_b, rounding_mode=rounding_mode, fast_and_approximate_mode=fast_and_approximate_mode)
    assert result.dtype == ttnn.bfloat8_b
    assert_equal(torch.div(a, b, rounding_mode=rounding_mode), ttnn.to_torch(result).float())

    result = ttnn.divide(tt_a, 3.0, rounding_mode=rounding_mode, fast_and_approximate_mode=fast_and_approximate_mode)
    assert result.dtype == ttnn.bfloat8_b
    assert_equal(torch.div(a, 3.0, rounding_mode=rounding_mode), ttnn.to_torch(result).float())


# tt-sim widens bfloat16 to float32 exactly, so it does not reproduce #66568 and both cases pass there (#68530).
# Expect the failure on hardware only.
@pytest.mark.xfail(
    condition=not os.environ.get("TT_METAL_SIMULATOR"),
    strict=True,
    reason="#66568: widening an operand below 2**-104 to float32 on device adds ~2**-127",
)
@pytest.mark.parametrize("rounding_mode", ["trunc", "floor"])
def test_divide_round_modes_near_minimum_normal_operands(device, rounding_mode):
    """The lanes _tiny_operand masks elsewhere: with near-minimum-normal bfloat16 operands the float32 quotient picks
    up the widening error, so for example floor(2**-126 / -2**-126) is not -1."""
    input_a = torch.tensor([[2.0**-126, 2.0**-126, 3 * 2.0**-127, 2.0**-110]], dtype=torch.bfloat16)
    input_b = torch.tensor([[-(2.0**-126), 2.0**-126, -(2.0**-126), 2.0**-120]], dtype=torch.bfloat16)
    tt_a = ttnn.from_torch(input_a, layout=ttnn.TILE_LAYOUT, device=device)
    tt_b = ttnn.from_torch(input_b, layout=ttnn.TILE_LAYOUT, device=device)
    result = ttnn.to_torch(ttnn.divide(tt_a, tt_b, rounding_mode=rounding_mode)).float()
    assert_equal(torch.div(input_a.float(), input_b.float(), rounding_mode=rounding_mode), result)


@pytest.mark.parametrize("rounding_mode", ["trunc", "floor"])
def test_divide_trunc_floor_ignore_fast_mode(device, rounding_mode):
    """fast_and_approximate_mode is suppressed on bfloat16 for rounding_mode
    in {trunc, floor} (workaround for #43209): fast_and_approximate_mode=True
    must produce the exact same result as False. A small tensor is enough to
    guard that suppression contract; test_divide_round_modes above already
    covers trunc/floor's actual accuracy over the full stratified grid.
    """
    input_a, input_b = pairwise_inputs(include_zero=False)
    input_a, input_b = input_a[:32, :32], input_b[:32, :32]
    tt_a = to_tt_tensor(input_a, device)
    tt_b = to_tt_tensor(input_b, device)

    accurate = ttnn.to_torch(ttnn.divide(tt_a, tt_b, rounding_mode=rounding_mode, fast_and_approximate_mode=False))
    fast = ttnn.to_torch(ttnn.divide(tt_a, tt_b, rounding_mode=rounding_mode, fast_and_approximate_mode=True))
    assert_equal(accurate.float(), fast.float())


def test_divide_output_tensor(device):
    """ttnn.divide with a preallocated output_tensor= writes the same result
    as the plain call (moved from test_binary_composite.py's
    test_binary_div_ttnn_opt, which used PCC over random data instead).
    """
    input_a, input_b = pairwise_inputs(include_zero=False)
    tt_a = to_tt_tensor(input_a, device)
    tt_b = to_tt_tensor(input_b, device)
    output_tensor = to_tt_tensor(torch.zeros_like(input_a), device)

    ttnn.divide(tt_a, tt_b, output_tensor=output_tensor)
    result = ttnn.to_torch(output_tensor).float()

    golden = _bf16_quotient(tt_a, tt_b, input_a, input_b)
    assert_equal(golden, result)


_DIV_SCALAR_VALUES = [-5.1, 0.0, 10.9]


@pytest.mark.parametrize("scalar", _DIV_SCALAR_VALUES)
@pytest.mark.parametrize("rounding_mode", [None, "trunc", "floor"])
@pytest.mark.parametrize("fast_and_approximate_mode", [True, False])
def test_divide_scalar(device, fast_and_approximate_mode, rounding_mode, scalar):
    """Tensor-scalar ttnn.divide over the stratified grid. This overload
    multiplies by a host-computed reciprocal instead of dividing directly, so
    with rounding_mode=None it's only a few ULP accurate, not bit-exact. The
    trunc/floor modes divide in float32 and are checked exact.

    fast_and_approximate_mode only has an effect when rounding_mode is None:
    the trunc/floor branch suppresses it on bfloat16 (workaround for #43209),
    forwarding it unmodified otherwise.
    """
    if scalar == 0.0:
        # #43209 is closed as a permanent hardware limitation, not a fix pending:
        # a single FPU instruction has no path to emit NaN or a signed zero, so
        # fast bfloat16 divide-by-zero with rounding_mode=None returns 0 instead.
        if rounding_mode is None and fast_and_approximate_mode:
            pytest.skip(
                "bfloat16 fast_and_approximate divide-by-zero is a hardware limitation "
                "(https://github.com/tenstorrent/tt-metal/issues/43209)"
            )
        input_a = generate_bfloat16_binary_grid(include_spl_values=True).reshape(64, 32)
        tt_a = to_tt_tensor(input_a, device)
        result = ttnn.to_torch(
            ttnn.divide(tt_a, scalar, rounding_mode=rounding_mode, fast_and_approximate_mode=fast_and_approximate_mode)
        ).float()
        golden = torch.sign(input_a.float()) * float("inf")
        if rounding_mode is not None:
            tiny = _tiny_operand(input_a)
            golden, result = golden[~tiny], result[~tiny]
        assert_div_by_zero_outputs(golden, result)
        return

    input_a = generate_bfloat16_binary_grid(include_spl_values=False).reshape(64, 32)
    tt_a = to_tt_tensor(input_a, device)
    result = ttnn.to_torch(
        ttnn.divide(tt_a, scalar, rounding_mode=rounding_mode, fast_and_approximate_mode=fast_and_approximate_mode)
    ).float()

    if rounding_mode is not None:
        # The scalar is packed in the input's dtype, so the device divides by bfloat16(scalar).
        bf16_scalar = torch.full_like(input_a, scalar)
        golden = _rounded_quotient(input_a, bf16_scalar, rounding_mode)
        tiny = _tiny_operand(input_a)
        assert_equal(golden[~tiny], result[~tiny])
        return

    raw_quotient = flush_subnormal_values_to_zero((input_a.float() / scalar).clone())
    golden = raw_quotient.to(torch.bfloat16).float()

    # FPU fast mode (rounding_mode=None only) can flush a tiny-but-nonzero
    # quotient to 0 near underflow, similar in spirit to the SFPU subnormal
    # flush but at a coarser boundary.
    if rounding_mode is None and fast_and_approximate_mode:
        fpu_underflow = (result == 0) & (golden != 0) & (golden.abs() < 2.0**-120)
        assert fpu_underflow.sum() > 0, "expected at least one FPU underflow lane in this scalar sweep"
        golden = torch.where(fpu_underflow, torch.zeros_like(golden), golden)

    ulp_threshold = 6 if (rounding_mode is None and fast_and_approximate_mode) else 5
    assert_with_ulp(
        expected_result=golden.to(torch.bfloat16),
        actual_result=result.to(torch.bfloat16),
        ulp_threshold=ulp_threshold,
        allow_nonfinite=True,
    )


def _bf16_ulp(value):
    """Absolute size of one bfloat16 ULP at ``value``, as a python float."""
    bf16_value = torch.tensor(value, dtype=torch.bfloat16)
    next_up = torch.nextafter(bf16_value, torch.tensor(float("inf"), dtype=torch.bfloat16))
    return (next_up - bf16_value).float().abs().item()


def _bf16_ulp_tensor(values):
    """Elementwise bfloat16 ULP size at each value in ``values``."""
    bf16_values = values.to(torch.bfloat16)
    next_up = torch.nextafter(bf16_values, torch.full_like(bf16_values, float("inf")))
    return (next_up.float() - bf16_values.float()).abs()


def _bfloat16_grid_in_band(min_abs, max_abs):
    """Stratified bfloat16 grid restricted to [min_abs, max_abs] in magnitude,
    cyclically tiled to a tile-friendly (64, 32) shape. A narrow band can
    leave far fewer than 2048 values in range (e.g. [2**-8, 2**7] has only
    138): tiling the whole in-band set repeatedly, instead of padding with
    copies of a single value, means every lane still exercises a real value
    from the band rather than 2048 minus the band size worth of padding.
    """
    values = generate_bfloat16_binary_grid(include_spl_values=False)
    in_band = values[(values.float().abs() >= min_abs) & (values.float().abs() <= max_abs)]
    tiled = in_band.repeat(-(-2048 // in_band.numel()))[:2048]
    return tiled.reshape(64, 32)


def _moderate_magnitude_grid():
    """Keeps a / b inside the exact-integer range remainder/fmod need (see
    module docstring).
    """
    return _bfloat16_grid_in_band(2.0**-115, 2.0**115)


_MODULO_SHIFTS = [0.3, 0.7, 1.3, 2.7, 4.5, -0.5, -1.5, -3.25]


@pytest.mark.parametrize("ttnn_op", [ttnn.remainder, ttnn.fmod])
@pytest.mark.parametrize("shift", _MODULO_SHIFTS)
def test_modulo_ops(device, ttnn_op, shift):
    """ttnn.remainder / ttnn.fmod, paired against itself scaled by ``shift``
    so a / b stays close to 1 / shift regardless of a's own magnitude.
    """
    input_a = _moderate_magnitude_grid()
    input_b = (input_a.float() * shift).to(torch.bfloat16)
    tt_a = to_tt_tensor(input_a, device)
    tt_b = to_tt_tensor(input_b, device)

    golden_function = ttnn.get_golden_function(ttnn_op)
    golden = golden_function(input_a, input_b).float()
    result = ttnn.to_torch(ttnn_op(tt_a, tt_b)).float()
    assert_equal(golden, result)


def _wide_ratio_grid():
    """Stratified bfloat16 grid restricted to a textbook-magnitude band
    ([2**-4, 2**8], unlike _moderate_magnitude_grid's full dynamic range),
    tiled to 128 values. Pairing this with itself below gives a/b a genuine
    spread (~1e-4 .. ~1e4) without drifting into subnormal-adjacent b values
    the way scaling the full-range grid by an extreme shift does.
    """
    values = generate_bfloat16_binary_grid(include_spl_values=False)
    in_band = values[(values.float().abs() >= 2.0**-4) & (values.float().abs() <= 2.0**8)]
    return in_band.repeat(-(-128 // in_band.numel()))[:128]


@pytest.mark.parametrize("ttnn_op", [ttnn.remainder, ttnn.fmod])
def test_modulo_ops_wide_ratio(device, ttnn_op):
    """Full pairwise sweep of ttnn.remainder / ttnn.fmod over a moderate-
    magnitude band, so a/b spans several orders of magnitude instead of
    test_modulo_ops's pinned ~1/shift ratio -- the large-quotient regime the
    deleted test_binary_fmod_bf16 covered (independent uniform a, b). fmod is
    bit-exact here; remainder needs a couple ULP(b) of slack (measured max: 1
    ULP), since trunc(a / b) * b cancels down at the low end of that spread.
    """
    values = _wide_ratio_grid()
    input_a, input_b = torch.meshgrid(values, values, indexing="ij")
    input_a, input_b = input_a.contiguous(), input_b.contiguous()
    tt_a = to_tt_tensor(input_a, device)
    tt_b = to_tt_tensor(input_b, device)

    golden_function = ttnn.get_golden_function(ttnn_op)
    golden = golden_function(input_a, input_b).float()
    result = ttnn.to_torch(ttnn_op(tt_a, tt_b)).float()

    tolerance = 8 * _bf16_ulp_tensor(input_b)
    mismatch = (result - golden).abs() > tolerance
    assert not mismatch.any(), (
        f"{int(mismatch.sum())} of {mismatch.numel()} mismatched: max abs diff="
        f"{(result[mismatch] - golden[mismatch]).abs().max().item()}, "
        f"first golden={golden[mismatch].flatten()[0].item()} result={result[mismatch].flatten()[0].item()}"
    )


def _small_magnitude_grid():
    """Roughly [0.004, 128] -- the regime the scalar divisors below actually
    probe (see test_modulo_ops_scalar). Only 138 of the 2048-value grid fall
    in this band; _bfloat16_grid_in_band tiles them to fill the (64, 32)
    shape rather than padding with 1910 copies of one value.
    """
    return _bfloat16_grid_in_band(2.0**-8, 2.0**7)


_MODULO_SCALAR_VALUES = [-0.002, -0.001, 0.0, 0.001, 0.002]


@pytest.mark.parametrize("ttnn_op", [ttnn.remainder, ttnn.fmod])
@pytest.mark.parametrize("scalar", _MODULO_SCALAR_VALUES)
def test_modulo_ops_scalar(device, ttnn_op, scalar):
    """Tensor-scalar ttnn.remainder / ttnn.fmod against a tiny divisor.
    trunc(a / scalar) * scalar cancels down to a value near zero, so the
    achievable precision is set by the scalar's own bf16 ULP rather than
    golden's -- hence a ULP(scalar)-scaled atol instead of exact match.
    """
    input_a = _small_magnitude_grid()
    tt_a = to_tt_tensor(input_a, device)
    golden_function = ttnn.get_golden_function(ttnn_op)
    golden = golden_function(input_a, scalar, device=device).float()
    result = ttnn.to_torch(ttnn_op(tt_a, scalar)).float()

    if scalar == 0.0:
        # The device returns -inf where torch returns NaN for a zero divisor.
        result = torch.where(torch.isinf(result), torch.full_like(result, float("nan")), result)
        mismatch = ~torch.isclose(result, golden, equal_nan=True)
    else:
        # atol must not be as wide as the [0, |scalar|) output range itself, or any constant
        # answer would pass. trunc(a/b)*b cancels down to a value near zero, so the achievable
        # precision is set by b's own bf16 ULP, not golden's -- measured mismatches are exactly
        # 1 ULP(scalar_bf16); this tolerates a handful of those, nothing wider.
        mismatch = ~torch.isclose(result, golden, atol=8 * _bf16_ulp(scalar), rtol=0)
    assert not mismatch.any(), (
        f"{int(mismatch.sum())} of {mismatch.numel()} mismatched: max abs diff="
        f"{(result[mismatch] - golden[mismatch]).abs().max().item()}, "
        f"first golden={golden[mismatch].flatten()[0].item()} result={result[mismatch].flatten()[0].item()}"
    )


@pytest.mark.parametrize("ttnn_op", [ttnn.remainder, ttnn.fmod])
@pytest.mark.parametrize("input_shape", [(1024,), (69, 178), (3, 123, 115), (6, 5, 320, 320)])
@pytest.mark.parametrize("scalar", [-0.002, 0.001])
def test_modulo_ops_scalar_shapes(device, ttnn_op, input_shape, scalar):
    """1D/3D/4D and non-tile-aligned shapes for the scalar remainder/fmod
    overload (moved from test_div_ops.py's test_remainder_scalar /
    test_fmod_scalar), covering the padding path the stratified-grid
    (64, 32) shape above doesn't exercise. Bit-pattern exhaustiveness is
    test_modulo_ops_scalar's job; this only checks shape/rank handling.
    """
    torch.manual_seed(0)
    input_a = torch.empty(input_shape, dtype=torch.bfloat16).uniform_(-100, 100)
    tt_a = ttnn.from_torch(input_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    golden_function = ttnn.get_golden_function(ttnn_op)
    golden = golden_function(input_a, scalar, device=device).float()
    result = ttnn.to_torch(ttnn_op(tt_a, scalar)).float()
    # See test_modulo_ops_scalar: bound by the divisor's own bf16 ULP, not a fixed atol that
    # would span the whole [0, |scalar|) output range.
    mismatch = ~torch.isclose(result, golden, atol=8 * _bf16_ulp(scalar), rtol=0)
    assert not mismatch.any(), f"{int(mismatch.sum())} of {mismatch.numel()} mismatched for shape {input_shape}"


def test_div_no_nan(device):
    """Dividend grid includes 0 and divisor grid includes 0, +-inf and NaN,
    so 0 / 0 is exercised too -- the golden maps every zero-divisor case
    (including 0 / 0) to 0, matching the whole point of this op.
    """
    values_a = generate_bfloat16_binary_grid(include_zero=True)
    values_b = generate_bfloat16_binary_grid(include_spl_values=True)
    input_a, input_b = torch.meshgrid(values_a, values_b, indexing="ij")
    input_a, input_b = input_a.contiguous(), input_b.contiguous()
    tt_a = to_tt_tensor(input_a, device)
    tt_b = to_tt_tensor(input_b, device)

    bf16_quotient = _bf16_quotient(tt_a, tt_b, input_a, input_b)
    # A NaN divisor is also treated as unsafe, returning 0.
    nan_divisor = torch.isnan(input_b) & torch.isfinite(input_a)
    bf16_quotient = torch.where(nan_divisor, torch.zeros_like(bf16_quotient), bf16_quotient)
    golden = torch.where(input_b.float() == 0, torch.zeros_like(bf16_quotient), bf16_quotient)

    result = ttnn.to_torch(ttnn.div_no_nan(tt_a, tt_b)).float()
    assert_equal(golden, result)


@pytest.mark.parametrize("scalar", _DIV_SCALAR_VALUES)
def test_div_no_nan_scalar(device, scalar):
    """Tensor-scalar ttnn.div_no_nan. Like ttnn.divide's scalar overload,
    this multiplies by a host-computed reciprocal for nonzero divisors, so
    it's only a few ULP accurate there; a zero divisor is always exact 0.
    """
    if scalar == 0.0:
        input_a = generate_bfloat16_binary_grid(include_spl_values=True).reshape(64, 32)
        tt_a = to_tt_tensor(input_a, device)
        result = ttnn.to_torch(ttnn.div_no_nan(tt_a, scalar)).float()
        assert_equal(torch.zeros_like(result), result)
        return

    input_a = generate_bfloat16_binary_grid(include_spl_values=False).reshape(64, 32)
    tt_a = to_tt_tensor(input_a, device)
    result = ttnn.to_torch(ttnn.div_no_nan(tt_a, scalar)).float()
    golden = flush_subnormal_values_to_zero((input_a.float() / scalar).clone()).to(torch.bfloat16)
    assert_with_ulp(expected_result=golden, actual_result=result.to(torch.bfloat16), ulp_threshold=5)


def test_floor_div(device):
    """Dividend grid has no special values (0 / 0's floor is undefined
    either way); divisor grid includes 0, +-inf and NaN.
    """
    values_a = generate_bfloat16_binary_grid()
    values_b = generate_bfloat16_binary_grid(include_spl_values=True)
    input_a, input_b = torch.meshgrid(values_a, values_b, indexing="ij")
    input_a, input_b = input_a.contiguous(), input_b.contiguous()
    tt_a = to_tt_tensor(input_a, device)
    tt_b = to_tt_tensor(input_b, device)

    golden = _rounded_quotient(input_a, input_b, "floor")
    # Same NaN-divisor quirk as div_no_nan above.
    nan_divisor = torch.isnan(input_b) & torch.isfinite(input_a)
    golden = torch.where(nan_divisor, torch.zeros_like(golden), golden)

    result = ttnn.to_torch(ttnn.floor_div(tt_a, tt_b)).float()
    tiny = _tiny_operand(input_a, input_b)
    assert_equal(golden[~tiny], result[~tiny])


@pytest.mark.parametrize("scalar", _DIV_SCALAR_VALUES)
def test_floor_div_scalar(device, scalar):
    """Tensor-scalar ttnn.floor_div. Like the tensor form, it floors the
    float32 quotient, so it's checked exact.
    """
    include_spl_values = scalar == 0.0
    input_a = generate_bfloat16_binary_grid(include_spl_values=include_spl_values).reshape(64, 32)
    tt_a = to_tt_tensor(input_a, device)
    result = ttnn.to_torch(ttnn.floor_div(tt_a, scalar)).float()

    if scalar == 0.0:
        a = input_a.float()
        # 0 and NaN inputs hit the "packs NaN as +inf" quirk, not the exact NaN.
        golden = torch.where((a == 0) | torch.isnan(a), torch.full_like(a, float("inf")), torch.sign(a) * float("inf"))

        nan_mismatch = torch.isnan(golden) != torch.isnan(result)
        assert not nan_mismatch.any(), (
            f"{int(nan_mismatch.sum())} NaN-position mismatches; "
            f"a={a[nan_mismatch].flatten()[0].item()} golden={golden[nan_mismatch].flatten()[0].item()} "
            f"result={result[nan_mismatch].flatten()[0].item()}"
        )
        inf_mismatch = torch.isinf(golden) != torch.isinf(result)
        assert not inf_mismatch.any(), (
            f"{int(inf_mismatch.sum())} inf-position mismatches; "
            f"a={a[inf_mismatch].flatten()[0].item()} golden={golden[inf_mismatch].flatten()[0].item()} "
            f"result={result[inf_mismatch].flatten()[0].item()}"
        )
        both_inf = torch.isinf(golden) & torch.isinf(result)
        sign_mismatch = torch.sign(golden[both_inf]) != torch.sign(result[both_inf])
        assert not sign_mismatch.any(), (
            f"{int(sign_mismatch.sum())} inf-sign mismatches; "
            f"golden={golden[both_inf][sign_mismatch].flatten()[0].item()} "
            f"result={result[both_inf][sign_mismatch].flatten()[0].item()}"
        )
        return

    # The scalar is packed in the input's dtype, so the device divides by bfloat16(scalar).
    golden = _rounded_quotient(input_a, torch.full_like(input_a, scalar), "floor")
    tiny = _tiny_operand(input_a)
    assert_equal(golden[~tiny], result[~tiny])


def test_floor_div_scalar_floors_float32_quotient(device):
    """floor_div(a, s) floors a / s, not a * (1 / s): a bfloat16 product rounds
    386 / 3 up to 129, and float32 1 / 41 rounds down, so 41 * (1 / 41) < 1.
    """
    input_a = torch.tensor([[386.0, 7.0, 14.0, 21.0]], dtype=torch.bfloat16)
    tt_a = ttnn.from_torch(input_a, layout=ttnn.TILE_LAYOUT, device=device)
    assert ttnn.to_torch(ttnn.floor_div(tt_a, 3.0)).float()[0, :1].tolist() == [128.0]
    assert ttnn.to_torch(ttnn.floor_div(tt_a, 7.0)).float()[0, 1:].tolist() == [1.0, 2.0, 3.0]

    input_f32 = torch.tensor([[41.0, 82.0, 164.0]], dtype=torch.float32)
    tt_f32 = ttnn.from_torch(input_f32, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    assert ttnn.to_torch(ttnn.floor_div(tt_f32, 41.0))[0].tolist() == [1.0, 2.0, 4.0]


_POW_INT_EXPONENTS = [-3, -2, -1, 0, 1, 2, 3]
_POW_FLOAT_EXPONENTS = [-1.5, -0.5, 0.5, 1.5, 2.5]


@pytest.mark.parametrize("exponent", _POW_INT_EXPONENTS)
def test_pow_int_exponent(device, exponent):
    """tensor ** int (both signs of base are well-defined here)."""
    input_a = generate_bfloat16_binary_grid(include_spl_values=False).reshape(64, 32)
    tt_a = to_tt_tensor(input_a, device)

    golden_function = ttnn.get_golden_function(ttnn.pow)
    # Only the golden is flushed: it models what the hardware does to its own
    # subnormal results, but flushing the device result too would mask a real
    # divergence (e.g. device returns a subnormal where golden is exact 0).
    golden = flush_subnormal_values_to_zero(golden_function(input_a, exponent).float().clone()).to(torch.bfloat16)
    result = ttnn.to_torch(ttnn.pow(tt_a, exponent)).float().to(torch.bfloat16)
    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=4, allow_nonfinite=True)


def _positive_grid():
    values = generate_bfloat16_binary_grid(include_spl_values=False)
    return values[values > 0].reshape(32, 32)


@pytest.mark.parametrize("exponent", _POW_FLOAT_EXPONENTS)
def test_pow_float_exponent(device, exponent):
    """tensor ** float; positive base only (see module docstring)."""
    input_a = _positive_grid()
    tt_a = to_tt_tensor(input_a, device)

    golden_function = ttnn.get_golden_function(ttnn.pow)
    golden = flush_subnormal_values_to_zero(golden_function(input_a, exponent).float().clone()).to(torch.bfloat16)
    result = ttnn.to_torch(ttnn.pow(tt_a, exponent)).float().to(torch.bfloat16)
    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=2, allow_nonfinite=True)


def test_pow_tensor_exponent(device):
    """tensor ** tensor, exponent cycling through the int/float lists above."""
    input_a = _positive_grid()
    tt_a = to_tt_tensor(input_a, device)

    exponent_values = torch.tensor(_POW_INT_EXPONENTS + _POW_FLOAT_EXPONENTS, dtype=torch.bfloat16)
    reps = input_a.numel() // exponent_values.numel() + 1
    exponents = exponent_values.repeat(reps)[: input_a.numel()].reshape(input_a.shape)
    tt_exponents = to_tt_tensor(exponents, device)

    golden_function = ttnn.get_golden_function(ttnn.pow)
    golden = flush_subnormal_values_to_zero(golden_function(input_a, exponents).float().clone()).to(torch.bfloat16)
    result = ttnn.to_torch(ttnn.pow(tt_a, tt_exponents)).float().to(torch.bfloat16)
    assert_with_ulp(expected_result=golden, actual_result=result, ulp_threshold=2, allow_nonfinite=True)
