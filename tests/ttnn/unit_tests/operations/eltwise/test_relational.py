# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

import torch

import ttnn

from tests.ttnn.utils_for_testing import assert_equal

pytestmark = pytest.mark.use_module_device


@pytest.mark.parametrize("h", [500])
@pytest.mark.parametrize("w", [512])
def test_expand_and_broadcast(device, h, w):
    torch_a = torch.rand((1, h, w), dtype=torch.bfloat16)
    torch_b = torch.rand((h, w), dtype=torch.bfloat16)
    golden_function = ttnn.get_golden_function(ttnn.lt)
    torch_output = golden_function(torch_a, torch_b)

    a = ttnn.from_torch(torch_a, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch_b, layout=ttnn.TILE_LAYOUT, device=device)
    tt_output = ttnn.lt(a, b)
    tt_output = ttnn.to_torch(tt_output)

    assert_equal(torch_output.float(), tt_output.float())


@pytest.mark.parametrize("h", [500])
@pytest.mark.parametrize("w", [512])
def test_expand_and_broadcast_reversed(device, h, w):
    torch_input_tensor_a = torch.rand((1, h, w), dtype=torch.bfloat16)
    torch_input_tensor_b = torch.rand((h, w), dtype=torch.bfloat16)
    golden_function = ttnn.get_golden_function(ttnn.lt)
    torch_output = golden_function(torch_input_tensor_b, torch_input_tensor_a)

    input_tensor_a = ttnn.from_torch(torch_input_tensor_a, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_input_tensor_b, layout=ttnn.TILE_LAYOUT, device=device)
    output = ttnn.lt(input_tensor_b, input_tensor_a)
    output = ttnn.to_torch(output)

    assert_equal(torch_output.float(), output.float())


@pytest.mark.parametrize(
    "rtol, atol",
    [(1e-05, 1e-08), (0.01, 5), (0.05, 10), (1e-04, 0)],
)
@pytest.mark.parametrize(
    "input_shapes",
    [
        torch.Size([1, 1, 32, 32]),
        torch.Size([1, 1, 320, 384]),
        torch.Size([1, 1, 768, 456]),
    ],
)
def test_isclose_int32(device, input_shapes, rtol, atol):
    torch.manual_seed(0)

    x_torch = torch.randint(-2_000_000, 2_000_000, input_shapes, dtype=torch.int32)
    delta = torch.randint(-200, 200, input_shapes, dtype=torch.int32)
    y_torch = x_torch + delta

    z_torch = torch.isclose(x_torch.float(), y_torch.float(), rtol=rtol, atol=atol)

    x_tt = ttnn.from_torch(x_torch, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    y_tt = ttnn.from_torch(y_torch, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    z_tt = ttnn.isclose(x_tt, y_tt, rtol=rtol, atol=atol)
    tt_out = ttnn.to_torch(z_tt)

    assert torch.equal(z_torch, tt_out.bool())


@pytest.mark.parametrize(
    "rtol, atol",
    [(1e-05, 1e-08), (1e-04, 0), (1e-3, 1e-6), (1e-1, 5e-1)],
)
@pytest.mark.parametrize(
    "input_shapes",
    [
        torch.Size([1, 1, 32, 32]),
        torch.Size([1, 1, 320, 384]),
        torch.Size([1, 1, 768, 456]),
    ],
)
@pytest.mark.parametrize(
    "a_dtype, b_dtype",
    [
        (ttnn.int32, ttnn.bfloat16),
        (ttnn.bfloat16, ttnn.int32),
    ],
)
def test_isclose_int32_mixed_dtype(device, input_shapes, rtol, atol, a_dtype, b_dtype):
    """Mixed-dtype coverage: verifies that every (int32 / bfloat16) pairing
    that flows through invoke_binary_ng_isclose produces results matching a
    float-based torch.isclose reference. Pairs containing INT32 exercise the
    INT32->FLOAT32 pre-promotion path; pure-float pairs verify the no-promotion
    fast path."""
    torch.manual_seed(0)

    ttnn_to_torch_dtype = {
        ttnn.int32: torch.int32,
        ttnn.bfloat16: torch.bfloat16,
    }

    x_int = torch.randint(-1000, 1000, input_shapes, dtype=torch.int32)
    delta = torch.randint(-3, 3, input_shapes, dtype=torch.int32)
    y_int = x_int + delta

    a_torch = x_int.to(ttnn_to_torch_dtype[a_dtype])
    b_torch = y_int.to(ttnn_to_torch_dtype[b_dtype])

    z_torch = torch.isclose(a_torch.float(), b_torch.float(), rtol=rtol, atol=atol)

    a_tt = ttnn.from_torch(a_torch, dtype=a_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    b_tt = ttnn.from_torch(b_torch, dtype=b_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    z_tt = ttnn.isclose(a_tt, b_tt, rtol=rtol, atol=atol)
    tt_out = ttnn.to_torch(z_tt)

    assert torch.equal(z_torch, tt_out.bool())


# The isclose kernel classifies a lane as Inf/NaN by comparing the operand's abs
# *bit pattern* against 0x7F800000. Reading that constant as a float value instead
# yields the finite 2139095040.0, so coverage must include both Inf signs, NaN, and
# finite magnitudes that bracket 2139095040.0 from both sides.
_INF_BIT_PATTERN_AS_FLOAT = 2139095040.0  # float(0x7F800000)

_ISCLOSE_SPECIAL_VALUES = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    float("inf"),
    float("-inf"),
    float("nan"),
    float("-nan"),  # sign-bit-set NaN survives in float32; bfloat16 canonicalizes it
    2.0e9,  # below _INF_BIT_PATTERN_AS_FLOAT
    _INF_BIT_PATTERN_AS_FLOAT,
    3.0e9,  # above it
    -3.0e9,
    1.0e10,
    torch.finfo(torch.float32).max,
]


def _isclose_value_matrix(values, dtype):
    """Every ordered pair of `values`, packed into a single (1, 1, 32, 32) tile pair."""
    pairs = [(x, y) for x in values for y in values]
    slots = 32 * 32
    assert len(pairs) <= slots, f"{len(pairs)} pairs exceeds one {slots}-element tile"
    pad = slots - len(pairs)
    a = torch.tensor([p[0] for p in pairs] + [0.0] * pad, dtype=dtype).reshape(1, 1, 32, 32)
    b = torch.tensor([p[1] for p in pairs] + [0.0] * pad, dtype=dtype).reshape(1, 1, 32, 32)
    return a, b


def _assert_isclose_matches_torch(device, a, b, ttnn_dtype, rtol, atol, equal_nan=False):
    """Run ttnn.isclose and diff against torch.isclose on the same (post-rounding) values."""
    expected = torch.isclose(a.float(), b.float(), rtol=rtol, atol=atol, equal_nan=equal_nan)

    a_tt = ttnn.from_torch(a, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    b_tt = ttnn.from_torch(b, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    actual = ttnn.to_torch(ttnn.isclose(a_tt, b_tt, rtol=rtol, atol=atol, equal_nan=equal_nan)).bool()

    if not torch.equal(expected, actual):
        exp_flat, act_flat = expected.flatten(), actual.flatten()
        a_flat, b_flat = a.float().flatten(), b.float().flatten()
        wrong = (exp_flat != act_flat).nonzero().flatten().tolist()
        detail = "\n".join(
            f"  a={a_flat[i].item():<24} b={b_flat[i].item():<24} "
            f"torch={exp_flat[i].item()} ttnn={act_flat[i].item()}"
            for i in wrong[:16]
        )
        raise AssertionError(f"{len(wrong)} mismatch(es) vs torch.isclose:\n{detail}")


@pytest.mark.parametrize("equal_nan", [True, False])
@pytest.mark.parametrize("ttnn_dtype, torch_dtype", [(ttnn.float32, torch.float32), (ttnn.bfloat16, torch.bfloat16)])
def test_isclose_special_values(device, ttnn_dtype, torch_dtype, equal_nan):
    """Full cross product of signed zeros, signed Inf, NaN and large finite magnitudes.

    Covers matching Inf (isclose(inf, inf) is True) and divergent Inf (False), plus
    finite values on both sides of the +Inf bit pattern read as a float.
    """
    a, b = _isclose_value_matrix(_ISCLOSE_SPECIAL_VALUES, torch_dtype)
    _assert_isclose_matches_torch(device, a, b, ttnn_dtype, rtol=1e-5, atol=1e-8, equal_nan=equal_nan)


@pytest.mark.parametrize("ttnn_dtype, torch_dtype", [(ttnn.float32, torch.float32), (ttnn.bfloat16, torch.bfloat16)])
def test_isclose_matching_infinities(device, ttnn_dtype, torch_dtype):
    """isclose(+inf, +inf) and isclose(-inf, -inf) are True; mismatched signs are False."""
    inf = float("inf")
    a = torch.tensor([[[[inf, -inf, inf, -inf]]]], dtype=torch_dtype)
    b = torch.tensor([[[[inf, -inf, -inf, inf]]]], dtype=torch_dtype)
    _assert_isclose_matches_torch(device, a, b, ttnn_dtype, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize(
    "magnitude",
    [
        2.0e9,
        _INF_BIT_PATTERN_AS_FLOAT,
        3.0e9,
        1.0e10,
        1.0e20,
        torch.finfo(torch.float32).max,
    ],
)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_isclose_large_finite_magnitudes(device, magnitude, sign):
    """Equal finite values stay close no matter how large the magnitude.

    Regression for treating the +Inf bit pattern as the float 2139095040.0, which
    misclassified every finite operand above that value as a special lane.
    """
    x = torch.full((1, 1, 32, 32), sign * magnitude, dtype=torch.float32)
    _assert_isclose_matches_torch(device, x, x.clone(), ttnn.float32, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("equal_nan", [True, False])
def test_isclose_negative_nan(device, equal_nan):
    """Sign-bit-set NaN must classify as NaN.

    SFPABS in float mode deliberately leaves -NaN as -NaN instead of clearing the
    sign bit (see the SFPABS functional model in tt-isa-documentation), so the
    kernel cannot derive the abs bit pattern from sfpi::abs() -- it has to mask.
    Built from raw bits because bfloat16 canonicalizes -NaN to +NaN.
    """
    neg_nan = torch.tensor([-4194304], dtype=torch.int32).view(torch.float32)  # 0xFFC00000
    pos_nan = torch.tensor([0x7FC00000], dtype=torch.int64).to(torch.int32).view(torch.float32)
    assert neg_nan.view(torch.int32).item() & 0xFFFFFFFF == 0xFFC00000, "expected sign-bit-set NaN"

    lhs = torch.tensor([neg_nan, neg_nan, neg_nan, pos_nan], dtype=torch.float32).reshape(1, 1, 1, 4)
    rhs = torch.tensor([neg_nan, pos_nan, 1.0, pos_nan], dtype=torch.float32).reshape(1, 1, 1, 4)
    _assert_isclose_matches_torch(device, lhs, rhs, ttnn.float32, rtol=1e-5, atol=1e-8, equal_nan=equal_nan)


def test_isclose_inf_bit_pattern_boundary(device):
    """Bit-exact ulp sweep of isclose(x, x) across float(0x7F800000).

    The three values are consecutive float32s straddling the constant, so a float
    magnitude compare against it changes answer mid-sweep while a bit compare
    does not.
    """
    boundary = _INF_BIT_PATTERN_AS_FLOAT
    ulp = 128.0  # spacing of float32 in [2^30, 2^31)
    values = [boundary - ulp, boundary, boundary + ulp]

    a = torch.tensor(values, dtype=torch.float32).repeat(32 * 32 // len(values) + 1)[: 32 * 32]
    a = a.reshape(1, 1, 32, 32)
    _assert_isclose_matches_torch(device, a, a.clone(), ttnn.float32, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 1, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "range1, range2",
    [
        ((-5, 5), (-10, 10)),
        ((-100, 100), (-150, 150)),
        ((0, 1), (1, 2)),
        ((-1, 1), (-1, 1)),
    ],
)
@pytest.mark.parametrize(
    "ttnn_function",
    [
        ttnn.eq,
        ttnn.ne,
        ttnn.lt,
        ttnn.le,
        ttnn.gt,
        ttnn.ge,
    ],
)
def test_binary_relational_ttnn(input_shapes, ttnn_function, range1, range2, device):
    torch.manual_seed(0)
    low1, high1 = range1
    low2, high2 = range2
    in_data1 = torch.randint(low1, high1, input_shapes, dtype=torch.int32)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    in_data2 = torch.randint(low2, high2, input_shapes, dtype=torch.int32)
    input_tensor2 = ttnn.from_torch(in_data2, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn_function(input_tensor1, input_tensor2)
    golden_function = ttnn.get_golden_function(ttnn_function)
    golden_tensor = golden_function(in_data1, in_data2)
    output_tensor = ttnn.to_torch(output_tensor)

    assert torch.equal(golden_tensor, output_tensor)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([64, 64])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "ttnn_function",
    [
        ttnn.eq,
        ttnn.ne,
        ttnn.lt,
        ttnn.le,
        ttnn.gt,
        ttnn.ge,
    ],
)
def test_binary_relational_edge_case_ttnn(input_shapes, ttnn_function, device):
    torch.manual_seed(213919)

    # Generate a uniform range of values across the valid int32 range
    num_elements = torch.prod(torch.tensor(input_shapes)).item()
    uniform_values1 = torch.linspace(-2147483647, 2147483647, num_elements, dtype=torch.int32)
    uniform_values2 = torch.linspace(-2147483610, 2147483610, num_elements, dtype=torch.int32)

    corner_cases = torch.tensor([0, 1, -1, 2147483647, -2147483647], dtype=torch.int32)
    in_data1 = torch.cat([uniform_values1, corner_cases])
    in_data2 = torch.cat([uniform_values2, corner_cases])

    in_data1 = in_data1[-num_elements:].reshape(input_shapes)
    in_data2 = in_data2[-num_elements:].reshape(input_shapes)

    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor2 = ttnn.from_torch(in_data2, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn_function(input_tensor1, input_tensor2)
    golden_function = ttnn.get_golden_function(ttnn_function)
    golden_tensor = golden_function(in_data1, in_data2)

    output_tensor = ttnn.to_torch(output_tensor)

    assert torch.equal(golden_tensor, output_tensor)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 1, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "ttnn_function",
    [
        ttnn.eq,
        ttnn.ne,
        ttnn.lt,
        ttnn.le,
        ttnn.gt,
        ttnn.ge,
    ],
)
@pytest.mark.parametrize("scalar", [-2, -1, 0, 1, 2])
def test_binary_relational_scalar_ttnn(device, input_shapes, scalar, ttnn_function):
    torch.manual_seed(0)
    in_data = torch.randint(-100, 100, input_shapes, dtype=torch.int32)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn_function(input_tensor, scalar)
    output_tensor = ttnn.to_torch(output_tensor)
    golden_function = ttnn.get_golden_function(ttnn_function)
    golden_tensor = golden_function(in_data, scalar)

    assert torch.equal(golden_tensor, output_tensor)


# +NaN, -NaN (two payloads each), +-inf, 0, +-1 and 2 as bfloat16 bits.
BF16_NAN_COMPARE_BITS = [0x7FC0, 0x7FFF, 0xFFC0, 0xFFFF, 0x7F80, 0xFF80, 0x0000, 0x3F80, 0xBF80, 0x4000]


@pytest.mark.parametrize("ttnn_function", [ttnn.eq, ttnn.ne, ttnn.lt, ttnn.le, ttnn.gt, ttnn.ge])
@pytest.mark.parametrize("out_dtype", [ttnn.float32, ttnn.int32, ttnn.uint32])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_binary_relational_bf16_nan_with_dtype(device, ttnn_function, out_dtype, layout):
    # Every pair of the values above: a varies along rows, b along columns.
    vals = torch.tensor(BF16_NAN_COMPARE_BITS, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    idx = torch.arange(32) % len(vals)
    torch_a = vals[idx].reshape(32, 1).expand(32, 32).contiguous()
    torch_b = vals[idx].reshape(1, 32).expand(32, 32).contiguous()

    a = ttnn.from_torch(torch_a, layout=layout, device=device)
    b = ttnn.from_torch(torch_b, layout=layout, device=device)
    output = ttnn.to_torch(ttnn_function(a, b, dtype=out_dtype))

    golden_function = ttnn.get_golden_function(ttnn_function)
    expected = golden_function(torch_a.float(), torch_b.float())
    wrong = (output.double() != expected.double()).sum().item()
    assert wrong == 0, f"{wrong} of 1024 wrong"


@pytest.mark.parametrize("ttnn_function", [ttnn.eq, ttnn.ne, ttnn.lt, ttnn.le, ttnn.gt, ttnn.ge])
@pytest.mark.parametrize("out_dtype", [ttnn.float32, ttnn.int32, ttnn.uint32])
@pytest.mark.parametrize("scalar", [0.0, 2.0, float("inf"), float("-inf"), float("nan")])
def test_binary_relational_bf16_nan_scalar_with_dtype(device, ttnn_function, out_dtype, scalar):
    vals = torch.tensor(BF16_NAN_COMPARE_BITS, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    torch_a = vals[torch.arange(1024) % len(vals)].reshape(32, 32)

    a = ttnn.from_torch(torch_a, layout=ttnn.TILE_LAYOUT, device=device)
    output = ttnn.to_torch(ttnn_function(a, scalar, dtype=out_dtype))

    golden_function = ttnn.get_golden_function(ttnn_function)
    expected = golden_function(torch_a.float(), scalar)
    wrong = (output.double() != expected.double()).sum().item()
    assert wrong == 0, f"{wrong} of 1024 wrong"


# A preallocated 32-bit output takes the same compare-at-bfloat16 path.
@pytest.mark.parametrize("ttnn_function", [ttnn.eq, ttnn.ne, ttnn.lt, ttnn.le, ttnn.gt, ttnn.ge])
@pytest.mark.parametrize("out_dtype", [ttnn.float32, ttnn.int32, ttnn.uint32])
@pytest.mark.parametrize("scalar_rhs", [False, True], ids=["tensor", "scalar"])
def test_binary_relational_bf16_nan_preallocated_output(device, ttnn_function, out_dtype, scalar_rhs):
    vals = torch.tensor(BF16_NAN_COMPARE_BITS, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    idx = torch.arange(32) % len(vals)
    torch_a = vals[idx].reshape(32, 1).expand(32, 32).contiguous()
    torch_b = 0.0 if scalar_rhs else vals[idx].reshape(1, 32).expand(32, 32).contiguous()

    a = ttnn.from_torch(torch_a, layout=ttnn.TILE_LAYOUT, device=device)
    b = torch_b if scalar_rhs else ttnn.from_torch(torch_b, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.from_torch(torch.full((32, 32), 5), dtype=out_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_function(a, b, output_tensor=out)
    output = ttnn.to_torch(out)

    golden_function = ttnn.get_golden_function(ttnn_function)
    expected = golden_function(torch_a.float(), torch_b if scalar_rhs else torch_b.float())
    wrong = (output.double() != expected.double()).sum().item()
    assert wrong == 0, f"{wrong} of 1024 wrong"


# The compare-then-cast path also runs for sharded outputs and explicit sub_core_grids.
@pytest.mark.parametrize("ttnn_function", [ttnn.eq, ttnn.ne, ttnn.lt, ttnn.le, ttnn.gt, ttnn.ge])
@pytest.mark.parametrize("out_dtype", [ttnn.float32, ttnn.int32])
@pytest.mark.parametrize("route", ["height_sharded", "sub_core_grids"])
def test_binary_relational_bf16_nan_with_dtype_routes(device, ttnn_function, out_dtype, route):
    vals = torch.tensor(BF16_NAN_COMPARE_BITS, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    torch_a = vals[torch.arange(256 * 32) % len(vals)].reshape(1, 1, 256, 32)
    torch_b = vals[(torch.arange(256 * 32) // 7) % len(vals)].reshape(1, 1, 256, 32)

    a = ttnn.from_torch(torch_a, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch_b, layout=ttnn.TILE_LAYOUT, device=device)
    if route == "height_sharded":
        output = ttnn_function(a, b, dtype=out_dtype, memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG)
    else:
        grids = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
        output = ttnn_function(a, b, dtype=out_dtype, sub_core_grids=grids)

    golden_function = ttnn.get_golden_function(ttnn_function)
    expected = golden_function(torch_a.float(), torch_b.float())
    wrong = (ttnn.to_torch(output).double() != expected.double()).sum().item()
    assert wrong == 0, f"{wrong} of {expected.numel()} wrong"
