# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
import random
import ttnn
from tests.ttnn.nightly.unit_tests.operations.eltwise.backward.utility_funcs import (
    data_gen_with_range,
    data_gen_with_range_int,
    compare_pcc,
)
from tests.ttnn.utils_for_testing import (
    assert_with_pcc,
    assert_with_ulp,
    assert_equal,
)
from tt_py_test_utils_common.utility_functions import is_blackhole, is_slow_dispatch


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 1, 320, 384])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
def test_binary_nextafter_ttnn(input_shapes, device):
    in_data1, input_tensor1 = data_gen_with_range(input_shapes, -100, 100, device)
    in_data2, input_tensor2 = data_gen_with_range(input_shapes, -150, 150, device)

    output_tensor = ttnn.nextafter(input_tensor1, input_tensor2)
    golden_function = ttnn.get_golden_function(ttnn.nextafter)
    golden_tensor = golden_function(in_data1, in_data2)

    comp_pass = compare_pcc([output_tensor], [golden_tensor])
    assert comp_pass


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 1, 320, 384])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
def test_binary_atan2_ttnn(input_shapes, device):
    in_data1, input_tensor1 = data_gen_with_range(input_shapes, -100, 100, device)
    in_data2, input_tensor2 = data_gen_with_range(input_shapes, -150, 150, device)

    output_tensor = ttnn.atan2(input_tensor1, input_tensor2)
    golden_function = ttnn.get_golden_function(ttnn.atan2)
    golden_tensor = golden_function(in_data1, in_data2)

    comp_pass = compare_pcc([output_tensor], [golden_tensor])
    assert comp_pass


@pytest.mark.parametrize(
    "ttnn_dtype, torch_dtype, ulp_threshold",
    ((ttnn.float32, torch.float32, 4), (ttnn.bfloat16, torch.bfloat16, 3)),
    ids=["float32", "bfloat16"],
)
@pytest.mark.parametrize("exponent", [0, 125, 126, 127])
def test_binary_atan2_large_magnitude(ttnn_dtype, torch_dtype, ulp_threshold, exponent, device):
    torch.manual_seed(0)
    shape = (1, 1, 64, 64)
    larger = (1 + 0.99 * torch.rand(shape)) * 2.0**exponent
    smaller = larger * (2 * torch.rand(shape) - 1)
    larger = larger * torch.where(torch.rand(shape) < 0.5, -1.0, 1.0)
    swap = torch.rand(shape) < 0.5
    torch_input_y = torch.where(swap, smaller, larger).to(torch_dtype)
    torch_input_x = torch.where(swap, larger, smaller).to(torch_dtype)

    golden_function = ttnn.get_golden_function(ttnn.atan2)
    golden_tensor = golden_function(torch_input_y, torch_input_x)

    tt_input_y = ttnn.from_torch(torch_input_y, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    tt_input_x = ttnn.from_torch(torch_input_x, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.to_torch(ttnn.atan2(tt_input_y, tt_input_x))

    assert_with_ulp(expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=ulp_threshold)


@pytest.mark.parametrize(
    "input_shapes",
    ((torch.Size([1, 1, 32, 32])),),
)
def test_binary_atan2_special_values(input_shapes, device):
    """Regression test: atan2(±inf, ±0) must return ±π/2 per IEEE 754.

    The kernel's both-zero rescue checked `min == 0`, which also fired when
    only |x| was zero and |y| was infinite, overwriting the correct π/2
    result with 0 (or π when x was -0).
    """
    y_vals = [float("inf"), float("-inf"), 1.0, -1.0, 0.0, float("inf"), float("-inf"), 2.5]
    x_vals = [0.0, 0.0, float("inf"), float("-inf"), -0.0, 2.5, -2.5, -0.0]

    torch_input_y = torch.tensor([y_vals] * 32, dtype=torch.float32)
    torch_input_x = torch.tensor([x_vals] * 32, dtype=torch.float32)

    golden_function = ttnn.get_golden_function(ttnn.atan2)
    golden_tensor = golden_function(torch_input_y, torch_input_x)

    tt_input_y = ttnn.from_torch(torch_input_y, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    tt_input_x = ttnn.from_torch(torch_input_x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.atan2(tt_input_y, tt_input_x)
    output_tensor = ttnn.to_torch(output_tensor)

    torch.testing.assert_close(output_tensor, golden_tensor)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 1, 320, 384])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize("coeffs", [[0.0], [-5.0, 2.0], [-3.0, 0.0, 10.0], [-100.0, -25.0, 0.0, 15.0, 100.0]])
def test_binary_polyval_ttnn(input_shapes, coeffs, device):
    in_data1, input_tensor1 = data_gen_with_range(input_shapes, -100, 100, device)

    output_tensor = ttnn.polyval(input_tensor1, coeffs)
    golden_function = ttnn.get_golden_function(ttnn.polyval)
    golden_tensor = golden_function(in_data1, coeffs)

    comp_pass = compare_pcc([output_tensor], [golden_tensor])
    assert comp_pass


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 2, 32, 64, 64])),
        (torch.Size([1, 3, 7, 29, 127])),
        (torch.Size([1, 3, 2, 32])),
        (torch.Size([1, 6, 49, 97])),
        (torch.Size([1, 7, 320])),
        (torch.Size([1, 49, 321])),
    ),
)
def test_binary_prelu_ttnn(input_shapes, device):
    in_data1 = torch.rand(input_shapes, dtype=torch.bfloat16) * 200 - 100
    channels = input_shapes[1]
    in_data2 = torch.rand((channels,), dtype=torch.bfloat16) * 200 - 100

    input_tensor1 = ttnn.from_torch(in_data1, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor2 = ttnn.from_torch(in_data2, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.prelu(input_tensor1, input_tensor2)
    output_tensor = ttnn.to_torch(output_tensor)
    golden_function = ttnn.get_golden_function(ttnn.prelu)
    golden_tensor = golden_function(in_data1, in_data2)

    assert_with_pcc(golden_tensor, output_tensor, 0.999)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 3, 7, 29, 127])),
        (torch.Size([1, 6, 49, 97])),
        (torch.Size([1, 7, 320])),
        (torch.Size([1, 49, 321])),
    ),
)
@pytest.mark.parametrize(
    "scalar",
    (-2.7, -0.25, 0.45, 6.4),
)
def test_binary_prelu_scalar_ttnn(input_shapes, scalar, device):
    in_data1 = torch.rand(input_shapes, dtype=torch.bfloat16) * 200 - 100
    input_tensor1 = ttnn.from_torch(in_data1, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.prelu(input_tensor1, scalar)
    output_tensor = ttnn.to_torch(output_tensor)
    golden_function = ttnn.get_golden_function(ttnn.prelu)
    golden_tensor = golden_function(in_data1, scalar)

    assert_with_pcc(golden_tensor, output_tensor, 0.999)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 3, 7, 29, 127])),
        (torch.Size([1, 6, 49, 97])),
        (torch.Size([1, 7, 320])),
        (torch.Size([1, 49, 321])),
    ),
)
@pytest.mark.parametrize(
    "weight",
    [
        [-0.25],
        [-2.7],
        [0.45],
        [6.4],
        [2],
        [-1],
    ],
)
def test_binary_prelu_1D_weight(input_shapes, weight, device):
    in_data1 = torch.rand(input_shapes, dtype=torch.bfloat16) * 200 - 100
    input_tensor1 = ttnn.from_torch(in_data1, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.prelu(input_tensor1, weight)
    output_tensor = ttnn.to_torch(output_tensor)
    golden_function = ttnn.get_golden_function(ttnn.prelu)
    golden_tensor = golden_function(in_data1, weight)

    assert_with_pcc(golden_tensor, output_tensor, 0.999)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([64, 64])),
        (torch.Size([1, 1, 320, 384])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
def test_binary_left_shift(input_shapes, device):
    torch.manual_seed(213919)
    in_data1 = torch.randint(-1000, 1000, input_shapes, dtype=torch.int32)
    in_data2 = torch.randint(-20, 50, input_shapes, dtype=torch.int32)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor2 = ttnn.from_torch(in_data2, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.bitwise_left_shift(input_tensor1, input_tensor2)
    golden_function = ttnn.get_golden_function(ttnn.bitwise_left_shift)
    golden_tensor = golden_function(in_data1, in_data2)
    output_tensor = ttnn.to_torch(output_tensor)

    # The documented shift range is [0, 31]; counts outside it are not part of the contract, so only in-range lanes are compared.
    in_range = (in_data2 >= 0) & (in_data2 <= 31)
    assert torch.equal(golden_tensor[in_range], output_tensor[in_range])


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([64, 64])),
        (torch.Size([1, 1, 320, 384])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
def test_binary_right_shift(input_shapes, device):
    torch.manual_seed(213919)
    in_data1 = torch.randint(-1000, 1000, input_shapes, dtype=torch.int32)
    in_data2 = torch.randint(0, 31, input_shapes, dtype=torch.int32)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor2 = ttnn.from_torch(in_data2, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.bitwise_right_shift(input_tensor1, input_tensor2)
    golden_function = ttnn.get_golden_function(ttnn.bitwise_right_shift)
    golden_tensor = golden_function(in_data1, in_data2)
    output_tensor = ttnn.to_torch(output_tensor)

    assert torch.equal(golden_tensor, output_tensor)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([64, 64])),
        (torch.Size([1, 1, 320, 384])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
def test_unary_left_shift(input_shapes, device):
    for scalar in [random.randint(0, 31) for _ in range(5)]:
        torch.manual_seed(213919)
        in_data1 = torch.randint(-1000, 1000, input_shapes, dtype=torch.int32)
        input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

        output_tensor = ttnn.bitwise_left_shift(input_tensor1, scalar)
        golden_function = ttnn.get_golden_function(ttnn.bitwise_left_shift)
        golden_tensor = golden_function(in_data1, scalar)
        output_tensor = ttnn.to_torch(output_tensor)

        assert torch.equal(golden_tensor, output_tensor), f"Failed for scalar={scalar}"


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([64, 64])),
        (torch.Size([1, 1, 320, 384])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
def test_unary_right_shift(input_shapes, device):
    for scalar in [random.randint(0, 31) for _ in range(5)]:
        torch.manual_seed(213919)
        in_data1 = torch.randint(-1000, 1000, input_shapes, dtype=torch.int32)
        input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

        output_tensor = ttnn.bitwise_right_shift(input_tensor1, scalar)
        golden_function = ttnn.get_golden_function(ttnn.bitwise_right_shift)
        golden_tensor = golden_function(in_data1, scalar)
        output_tensor = ttnn.to_torch(output_tensor)

        assert torch.equal(golden_tensor, output_tensor), f"Failed for scalar={scalar}"


# Kimi K3 betas: 4 for the gate half, 25 for the up half. These are the betas the fused SFPU kernel
# (situ_glu_tile) compiles in, so they take the native single-op path.
SITU_GLU_BETA1 = 4.0
SITU_GLU_BETA2 = 25.0
# Any other betas fall back to the composed softcap/sigmoid/multiply chain.
SITU_GLU_FALLBACK_BETA1 = 2.0
SITU_GLU_FALLBACK_BETA2 = 10.0

# The bf16 arm is gated in ULP: measured worst case 1.42 for the fused kernel, which never rounds an
# intermediate, and 3.0 for the composite's three rounded steps. bfp8_b shares one exponent per
# 16-element block, which costs hundreds of bf16 ULP on small elements regardless of op accuracy, so
# that arm is gated by PCC. The composite has no fp32 arm: softcap rejects fp32.
SITU_GLU_NATIVE_ULP = 3
SITU_GLU_ULP = 6
SITU_GLU_BF16_PCC = 0.999
SITU_GLU_BFP8_PCC = 0.99
SITU_GLU_FP32_PCC = 0.9999

SITU_GLU_CASES = [
    (torch.Size([1, 1, 512, 3072]), ttnn.bfloat16),  # K3 routed-expert width
    (torch.Size([1, 1, 512, 6144]), ttnn.bfloat8_b),  # K3 shared-expert width
    (torch.Size([1, 1, 256, 1024]), ttnn.float32),  # fp32 DEST body of the kernel
]


def _situ_glu_device_ops(fn):
    """Runs fn under graph capture and returns the names of the device operations it launched."""
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        out = fn()
    finally:
        graph = ttnn.graph.end_graph_capture()
    names = [
        node["params"]["name"]
        for node in graph
        if node.get("node_type") == "function_start"
        and node.get("params", {}).get("name", "").endswith("DeviceOperation")
    ]
    return out, names


def _check_situ_glu(golden, tt_res, ttnn_dtype, beta1, beta2, ulp=SITU_GLU_ULP):
    # Both halves are bounded: |situ_a| <= beta1, |up_half| <= beta2.
    is_bfp8 = ttnn_dtype == ttnn.bfloat8_b
    bound = beta1 * beta2 * (1.0 + (5e-2 if is_bfp8 else 2**-8))
    max_abs = tt_res.to(torch.float32).abs().max().item()
    assert max_abs <= bound, f"situ_glu overshoot: max |out| {max_abs:.4f} > bound {bound:.4f}"

    if is_bfp8:
        assert_with_pcc(golden, tt_res, pcc=SITU_GLU_BFP8_PCC)
    elif ttnn_dtype == ttnn.float32:
        assert_with_pcc(golden, tt_res, pcc=SITU_GLU_FP32_PCC)
    else:
        assert_with_ulp(expected_result=golden, actual_result=tt_res, ulp_threshold=ulp)
        assert_with_pcc(golden, tt_res, pcc=SITU_GLU_BF16_PCC)


@pytest.mark.skipif(not is_blackhole(), reason="situ_glu builds on softcap, which is Blackhole only")
@pytest.mark.parametrize("input_shape, ttnn_dtype", SITU_GLU_CASES, ids=["hidden_le_3072", "hidden_gt_3072", "fp32"])
def test_situ_glu(input_shape, ttnn_dtype, device):
    torch.manual_seed(0)
    # Span the saturating and near-linear regions of both halves.
    gate = torch.empty(input_shape, dtype=torch.bfloat16).uniform_(-30.0, 30.0)
    up = torch.empty(input_shape, dtype=torch.bfloat16).uniform_(-30.0, 30.0)

    gate_tt = ttnn.from_torch(gate, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    up_tt = ttnn.from_torch(up, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    # The gate and up halves differ in beta and in their sigmoid factor, so a swapped operand order
    # inside the kernel fails the numerics below rather than passing on symmetric inputs.
    out, ops = _situ_glu_device_ops(lambda: ttnn.situ_glu(gate_tt, up_tt, SITU_GLU_BETA1, SITU_GLU_BETA2))
    assert ops == ["BinaryNgDeviceOperation"], f"Kimi betas should launch one fused op, got {ops}"
    assert out.dtype == ttnn_dtype
    assert out.memory_config().buffer_type == gate_tt.memory_config().buffer_type
    tt_res = ttnn.to_torch(out)
    golden = ttnn.get_golden_function(ttnn.situ_glu)(gate, up, beta1=SITU_GLU_BETA1, beta2=SITU_GLU_BETA2)
    _check_situ_glu(golden, tt_res, ttnn_dtype, SITU_GLU_BETA1, SITU_GLU_BETA2, ulp=SITU_GLU_NATIVE_ULP)


@pytest.mark.skipif(not is_blackhole(), reason="situ_glu builds on softcap, which is Blackhole only")
@pytest.mark.parametrize(
    "gate_layout, up_layout",
    [
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT),
        (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT),
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.ROW_MAJOR_LAYOUT),
    ],
    ids=["rm_gate", "rm_up", "rm_both"],
)
def test_situ_glu_layouts(device, gate_layout, up_layout):
    torch.manual_seed(0)
    # The native op goes through the binary ops' shared entry point, which tilizes a mixed pair. Handed
    # to the device op directly, a row-major operand next to a tiled one was read as if it were tiled.
    shape = torch.Size([1, 1, 64, 96])
    gate = torch.empty(shape, dtype=torch.bfloat16).uniform_(-30.0, 30.0)
    up = torch.empty(shape, dtype=torch.bfloat16).uniform_(-30.0, 30.0)
    gate_tt = ttnn.from_torch(gate, dtype=ttnn.bfloat16, layout=gate_layout, device=device)
    up_tt = ttnn.from_torch(up, dtype=ttnn.bfloat16, layout=up_layout, device=device)

    out = ttnn.situ_glu(gate_tt, up_tt, SITU_GLU_BETA1, SITU_GLU_BETA2)
    tt_res = ttnn.to_torch(out)
    golden = ttnn.get_golden_function(ttnn.situ_glu)(gate, up, beta1=SITU_GLU_BETA1, beta2=SITU_GLU_BETA2)
    _check_situ_glu(golden, tt_res, ttnn.bfloat16, SITU_GLU_BETA1, SITU_GLU_BETA2, ulp=SITU_GLU_NATIVE_ULP)


@pytest.mark.skipif(not is_blackhole(), reason="situ_glu builds on softcap, which is Blackhole only")
@pytest.mark.parametrize("input_shape, ttnn_dtype", SITU_GLU_CASES[:2], ids=["hidden_le_3072", "hidden_gt_3072"])
def test_situ_glu_fallback_betas(input_shape, ttnn_dtype, device):
    torch.manual_seed(0)
    # The fused kernel compiles Kimi's betas in; any other betas must keep the composite and its
    # numerics rather than silently computing with the wrong betas.
    gate = torch.empty(input_shape, dtype=torch.bfloat16).uniform_(-30.0, 30.0)
    up = torch.empty(input_shape, dtype=torch.bfloat16).uniform_(-30.0, 30.0)
    gate_tt = ttnn.from_torch(gate, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    up_tt = ttnn.from_torch(up, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    out, ops = _situ_glu_device_ops(
        lambda: ttnn.situ_glu(gate_tt, up_tt, SITU_GLU_FALLBACK_BETA1, SITU_GLU_FALLBACK_BETA2)
    )
    assert len(ops) > 1, f"non-Kimi betas should take the composite, got {ops}"
    # Output placement follows the input, not the possibly-L1 intermediates.
    assert out.memory_config().buffer_type == gate_tt.memory_config().buffer_type
    tt_res = ttnn.to_torch(out)
    golden = ttnn.get_golden_function(ttnn.situ_glu)(
        gate, up, beta1=SITU_GLU_FALLBACK_BETA1, beta2=SITU_GLU_FALLBACK_BETA2
    )
    _check_situ_glu(golden, tt_res, ttnn_dtype, SITU_GLU_FALLBACK_BETA1, SITU_GLU_FALLBACK_BETA2)


@pytest.mark.skipif(not is_blackhole(), reason="situ_glu builds on softcap, which is Blackhole only")
def test_situ_glu_l1_intermediates_fall_back(device):
    # 8192 tokens at the routed-expert width is ~48 MB per intermediate and three are live at the
    # peak, which does not fit L1. Forcing the L1 branch on hidden alone made this a hard
    # allocator failure instead of a DRAM fallback.
    shape = ttnn.Shape([1, 1, 8192, 3072])
    gate = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    up = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # Only the composite (non-Kimi betas) has intermediates to place.
    out = ttnn.situ_glu(gate, up, SITU_GLU_FALLBACK_BETA1, SITU_GLU_FALLBACK_BETA2)

    assert out.memory_config().buffer_type == gate.memory_config().buffer_type
    gate.deallocate()
    up.deallocate()
    out.deallocate()


@pytest.mark.skipif(not is_blackhole(), reason="situ_glu builds on softcap, which is Blackhole only")
@pytest.mark.parametrize(
    "sub_core_grid",
    [
        ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))]),
        ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 4)),
                ttnn.CoreRange(ttnn.CoreCoord(3, 2), ttnn.CoreCoord(4, 3)),
            ]
        ),
    ],
    ids=["contiguous", "disjoint"],
)
@pytest.mark.parametrize(
    "beta1, beta2",
    [(SITU_GLU_BETA1, SITU_GLU_BETA2), (SITU_GLU_FALLBACK_BETA1, SITU_GLU_FALLBACK_BETA2)],
    ids=["native", "composite"],
)
def test_situ_glu_sub_core_grids(device, sub_core_grid, beta1, beta2):
    torch.manual_seed(0)
    # A width under the 3072 L1 cutoff, so on the composite this also pins the core restriction's
    # other effect: it holds the intermediates in the output's memory space instead of taking
    # interleaved L1 on every core, the restricted-away ones included.
    shape = torch.Size([1, 1, 512, 3072])
    gate = torch.empty(shape, dtype=torch.bfloat16).uniform_(-30.0, 30.0)
    up = torch.empty(shape, dtype=torch.bfloat16).uniform_(-30.0, 30.0)

    gate_tt = ttnn.from_torch(gate, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    up_tt = ttnn.from_torch(up, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    out = ttnn.situ_glu(gate_tt, up_tt, beta1, beta2, sub_core_grids=sub_core_grid)

    assert out.memory_config().buffer_type == gate_tt.memory_config().buffer_type
    tt_res = ttnn.to_torch(out)
    golden = ttnn.get_golden_function(ttnn.situ_glu)(gate, up, beta1=beta1, beta2=beta2)
    assert_with_ulp(expected_result=golden, actual_result=tt_res, ulp_threshold=SITU_GLU_ULP)
    assert_with_pcc(golden, tt_res, pcc=SITU_GLU_BF16_PCC)


@pytest.mark.skipif(not is_blackhole(), reason="situ_glu builds on softcap, which is Blackhole only")
@pytest.mark.parametrize(
    "gate_layout, up_layout",
    [(ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT), (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT)],
    ids=["rm_gate", "rm_up"],
)
def test_situ_glu_sub_core_grids_layout_conversion(device, gate_layout, up_layout):
    torch.manual_seed(0)
    # A mixed pair is tilized before the op runs. That conversion is a program of its own and must
    # stay on the restricted cores too: the shared binary entry point tilizes on the full grid, which
    # would land on the cores a concurrent op owns.
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))])
    shape = torch.Size([1, 1, 64, 96])
    gate = torch.empty(shape, dtype=torch.bfloat16).uniform_(-30.0, 30.0)
    up = torch.empty(shape, dtype=torch.bfloat16).uniform_(-30.0, 30.0)
    gate_tt = ttnn.from_torch(gate, dtype=ttnn.bfloat16, layout=gate_layout, device=device)
    up_tt = ttnn.from_torch(up, dtype=ttnn.bfloat16, layout=up_layout, device=device)

    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        out = ttnn.situ_glu(gate_tt, up_tt, SITU_GLU_BETA1, SITU_GLU_BETA2, sub_core_grids=cores)
    finally:
        graph = ttnn.graph.end_graph_capture()
    # TilizeParams ends in its optional sub_core_grids, which serializes as std::nullopt when the
    # conversion was left on the full grid.
    tilize_params = [
        node["arguments"][0]
        for node in graph
        if node.get("node_type") == "function_start" and node.get("params", {}).get("name") == "TilizeDeviceOperation"
    ]
    assert len(tilize_params) == 1, f"expected one tilize of the row-major operand, got {len(tilize_params)}"
    assert tilize_params[0].endswith("<CoreRangeSet>)"), f"tilize ran unrestricted: {tilize_params[0]}"

    tt_res = ttnn.to_torch(out)
    golden = ttnn.get_golden_function(ttnn.situ_glu)(gate, up, beta1=SITU_GLU_BETA1, beta2=SITU_GLU_BETA2)
    _check_situ_glu(golden, tt_res, ttnn.bfloat16, SITU_GLU_BETA1, SITU_GLU_BETA2, ulp=SITU_GLU_NATIVE_ULP)


@pytest.mark.skipif(not is_blackhole(), reason="situ_glu builds on softcap, which is Blackhole only")
def test_situ_glu_sub_core_grids_conflict(device, expect_error):
    shape = torch.Size([1, 1, 32, 32])
    gate = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # The composed unaries take only sub_core_grids, so situ_glu resolves sub_device_id into it and
    # cannot honour both.
    with expect_error(RuntimeError, "Cannot specify both sub_core_grids and sub_device_id"):
        ttnn.situ_glu(
            gate,
            gate,
            SITU_GLU_BETA1,
            SITU_GLU_BETA2,
            sub_core_grids=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))]),
            sub_device_id=ttnn.SubDeviceId(0),
        )


@pytest.mark.skipif(not is_blackhole(), reason="situ_glu builds on softcap, which is Blackhole only")
@pytest.mark.parametrize("via", ["memory_config", "input_placement"])
def test_situ_glu_sub_core_grids_rejects_interleaved_l1(device, expect_error, via):
    shape = torch.Size([1, 1, 32, 32])
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))])

    # An interleaved-L1 buffer takes L1 on every worker core, including the ones a core restriction
    # exists to stay off. It reaches the output placement two ways -- asked for, or inherited from an
    # interleaved-L1 input when memory_config is omitted -- so both have to be rejected.
    l1 = ttnn.L1_MEMORY_CONFIG
    gate = ttnn.zeros(
        shape,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=l1 if via == "input_placement" else ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "core restriction cannot be combined with an interleaved-L1 output"):
        ttnn.situ_glu(
            gate,
            gate,
            SITU_GLU_BETA1,
            SITU_GLU_BETA2,
            memory_config=l1 if via == "memory_config" else None,
            sub_core_grids=cores,
        )


@pytest.mark.skipif(not is_blackhole(), reason="situ_glu builds on softcap, which is Blackhole only")
@pytest.mark.skipif(is_slow_dispatch(), reason="sub-device managers are unsupported with slow dispatch")
def test_situ_glu_requires_cores_when_sub_devices_loaded(device, expect_error):
    shape = torch.Size([1, 1, 32, 32])
    grid = device.compute_with_storage_grid_size()
    first = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, 0))})
    rest = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    manager = device.create_sub_device_manager([ttnn.SubDevice([first]), ttnn.SubDevice([rest])], 0)
    device.load_sub_device_manager(manager)
    try:
        gate = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        # Unrestricted, the composed ops would take sub-device 0 -- the first strip -- instead of the
        # full grid, with no error to show it. Make the caller name the cores once the grid is split.
        with expect_error(RuntimeError, "sub-devices are loaded"):
            ttnn.situ_glu(gate, gate, SITU_GLU_BETA1, SITU_GLU_BETA2)
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)


@pytest.mark.skipif(not is_blackhole(), reason="situ_glu builds on softcap, which is Blackhole only")
def test_situ_glu_zero_beta_guard(device, expect_error):
    shape = torch.Size([1, 1, 32, 32])
    gate = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )

    # Both betas are inverted before reaching the SFPU, so neither may be zero.
    for beta1, beta2 in [(0.0, SITU_GLU_BETA2), (SITU_GLU_BETA1, 0.0)]:
        with expect_error(RuntimeError, "beta1 and beta2 must be non-zero"):
            ttnn.situ_glu(gate, gate, beta1, beta2)


@pytest.mark.parametrize("output_dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("input_dtype", [ttnn.bfloat16, ttnn.float32])
def test_min_max_output_dtype(device, input_dtype, output_dtype):
    torch_a = torch.tensor([[2.0, -3.0, 5.0, 0.5]])
    torch_b = torch.tensor([[3.0, 1.0, -2.0, 4.0]])
    a = ttnn.from_torch(torch_a, dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch_b, dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    # Both ops select one of their operands, so retyping the output cannot perturb the value.
    for output, torch_golden in [
        (ttnn.maximum(a, b, dtype=output_dtype), torch.maximum(torch_a, torch_b)),
        (ttnn.maximum(a, 1.0, dtype=output_dtype), torch.clamp(torch_a, min=1.0)),
        (ttnn.minimum(a, b, dtype=output_dtype), torch.minimum(torch_a, torch_b)),
        (ttnn.minimum(a, 1.0, dtype=output_dtype), torch.clamp(torch_a, max=1.0)),
    ]:
        assert output.dtype == output_dtype
        assert_with_ulp(expected_result=torch_golden, actual_result=output, ulp_threshold=0)


@pytest.mark.parametrize("output_dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("input_dtype", [ttnn.bfloat16, ttnn.float32])
def test_pow_output_dtype(device, input_dtype, output_dtype):
    torch_base = torch.tensor([[2.0, 3.0, 2.0, 4.0]])
    torch_exponent = torch.tensor([[2.0, 2.0, 3.0, 0.5]])
    base = ttnn.from_torch(torch_base, dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    exponent = ttnn.from_torch(torch_exponent, dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    tensor_tensor = ttnn.pow(base, exponent, dtype=output_dtype)
    assert tensor_tensor.dtype == output_dtype
    assert_with_ulp(expected_result=torch.pow(torch_base, torch_exponent), actual_result=tensor_tensor, ulp_threshold=1)

    # A scalar base reaches the same dispatch through a full_like, so it must carry the dtype too.
    scalar_base = ttnn.pow(2.0, exponent, dtype=output_dtype)
    assert scalar_base.dtype == output_dtype
    assert_with_ulp(
        expected_result=torch.pow(torch.tensor(2.0), torch_exponent), actual_result=scalar_base, ulp_threshold=1
    )


@pytest.mark.parametrize("output_dtype", [ttnn.uint32, ttnn.float32, ttnn.int32])
def test_gcd_lcm_output_dtype(device, output_dtype):
    torch_a = torch.tensor([[12, -18, 7, 100]], dtype=torch.int32)
    torch_b = torch.tensor([[18, 24, 3, 75]], dtype=torch.int32)
    a = ttnn.from_torch(torch_a, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch_b, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    for output, torch_golden in [
        (ttnn.gcd(a, b, dtype=output_dtype), torch.gcd(torch_a, torch_b)),
        (ttnn.lcm(a, b, dtype=output_dtype), torch.lcm(torch_a, torch_b)),
    ]:
        assert output.dtype == output_dtype
        assert torch.equal(ttnn.to_torch(output).float(), torch_golden.float())


@pytest.mark.parametrize("output_dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("input_dtype", [ttnn.bfloat16, ttnn.float32])
def test_bias_gelu_output_dtype(device, input_dtype, output_dtype):
    # bias_gelu fuses its gelu as a binary_ng post-activation, which is a coarser approximation than
    # standalone ttnn.gelu, so torch is not a usable reference for the value. What the op owes the
    # caller is that the dtype is honoured and that both overloads answer identically -- the
    # tensor-tensor one used to honour it while the tensor-scalar one dropped it.
    #
    # The sums below are deliberately not representable in bfloat16, so converting them either side
    # of the gelu rather than at the end shows up here. A bias of 0.5 is exact in every dtype, so
    # both overloads genuinely see the same operand.
    torch_a = torch.tensor([[0.1, 1.37, -0.73, 2.61]])
    a = ttnn.from_torch(torch_a, dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    bias = ttnn.from_torch(torch.full_like(torch_a, 0.5), dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    from_tensor = ttnn.bias_gelu(a, bias, dtype=output_dtype)
    from_scalar = ttnn.bias_gelu(a, 0.5, dtype=output_dtype)

    assert from_tensor.dtype == output_dtype
    assert from_scalar.dtype == output_dtype
    assert_with_ulp(expected_result=ttnn.to_torch(from_tensor).float(), actual_result=from_scalar, ulp_threshold=0)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_bias_gelu_output_dtype_noop_for_input_dtype(device, dtype):
    # Asking for the dtype the op would have produced anyway must not change a single bit.
    torch_a = torch.tensor([[0.1, 1.37, -0.73, 2.61]])
    a = ttnn.from_torch(torch_a, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    bias = ttnn.from_torch(torch.full_like(torch_a, 0.5), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    for default, requested in [
        (ttnn.bias_gelu(a, bias), ttnn.bias_gelu(a, bias, dtype=dtype)),
        (ttnn.bias_gelu(a, 0.5), ttnn.bias_gelu(a, 0.5, dtype=dtype)),
    ]:
        assert requested.dtype == dtype
        assert_with_ulp(expected_result=ttnn.to_torch(default).float(), actual_result=requested, ulp_threshold=0)


@pytest.mark.parametrize("op", ["maximum", "minimum", "bias_gelu"])
def test_scalar_output_dtype_conflicting_with_output_tensor(device, op, expect_error):
    # These three take a composed path rather than binary_ng, so the "dtypes should match" guard
    # binary_ng applies to the tensor overloads has to be enforced by them directly.
    torch_a = torch.tensor([[2.0, -3.0, 5.0, 0.5]], dtype=torch.bfloat16)
    a = ttnn.from_torch(torch_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    preallocated = ttnn.from_torch(
        torch.zeros_like(torch_a, dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
    )

    with expect_error(RuntimeError, "dtypes should match"):
        getattr(ttnn, op)(a, 1.0, dtype=ttnn.bfloat16, output_tensor=preallocated)


def test_binary_composite_output_dtype_defaults_to_input(device):
    # Requesting nothing must keep the pre-existing dtype, including on the unary fast path that
    # minimum/maximum with a scalar still take.
    torch_a = torch.tensor([[2.0, -3.0, 5.0, 0.5]], dtype=torch.bfloat16)
    torch_b = torch.tensor([[3.0, 1.0, -2.0, 4.0]], dtype=torch.bfloat16)
    torch_int_a = torch.tensor([[12, -18, 7, 100]], dtype=torch.int32)
    torch_int_b = torch.tensor([[18, 24, 3, 75]], dtype=torch.int32)
    a = ttnn.from_torch(torch_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch_b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    int_a = ttnn.from_torch(torch_int_a, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    int_b = ttnn.from_torch(torch_int_b, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    assert ttnn.maximum(a, b).dtype == ttnn.bfloat16
    assert ttnn.maximum(a, 1.0).dtype == ttnn.bfloat16
    assert ttnn.minimum(a, b).dtype == ttnn.bfloat16
    assert ttnn.minimum(a, 1.0).dtype == ttnn.bfloat16
    assert ttnn.pow(a, b).dtype == ttnn.bfloat16
    assert ttnn.bias_gelu(a, b).dtype == ttnn.bfloat16
    assert ttnn.bias_gelu(a, 1.0).dtype == ttnn.bfloat16
    assert ttnn.gcd(int_a, int_b).dtype == ttnn.int32
    assert ttnn.lcm(int_a, int_b).dtype == ttnn.int32


# DeepSeek-V4's swiglu_limit.
CLAMPED_SILU_GLU_LIMIT = 10.0

# bfp8_b quantizes the inputs before the op runs and shares one exponent per 16-element block,
# which costs hundreds of bf16 ULP regardless of op accuracy, so that arm is gated by PCC only.
CLAMPED_SILU_GLU_ULP = 4
CLAMPED_SILU_GLU_BF16_PCC = 0.9999
CLAMPED_SILU_GLU_BFP8_PCC = 0.999


def _clamped_silu_glu_inputs(shape):
    # Spans well past both clamps on either side.
    torch.manual_seed(0)
    span = 3 * CLAMPED_SILU_GLU_LIMIT
    return (
        torch.empty(shape, dtype=torch.bfloat16).uniform_(-span, span),
        torch.empty(shape, dtype=torch.bfloat16).uniform_(-span, span),
    )


def _assert_clamped_silu_glu_values(gate, up, out, ttnn_dtype):
    golden = ttnn.get_golden_function(ttnn.clamped_silu_glu)(gate, up, limit=CLAMPED_SILU_GLU_LIMIT)
    tt_res = ttnn.to_torch(out)

    is_bfp8 = ttnn_dtype == ttnn.bfloat8_b
    # silu(min(gate, lim)) <= lim and |clamp(up)| <= lim, so the product is bounded by lim^2.
    bound = CLAMPED_SILU_GLU_LIMIT**2 * (1.0 + (5e-2 if is_bfp8 else 2**-8))
    max_abs = tt_res.to(torch.float32).abs().max().item()
    assert max_abs <= bound, f"clamped_silu_glu overshoot: max |out| {max_abs:.4f} > bound {bound:.4f}"

    if is_bfp8:
        assert_with_pcc(golden, tt_res, pcc=CLAMPED_SILU_GLU_BFP8_PCC)
    else:
        assert_with_ulp(expected_result=golden, actual_result=tt_res, ulp_threshold=CLAMPED_SILU_GLU_ULP)
        assert_with_pcc(golden, tt_res, pcc=CLAMPED_SILU_GLU_BF16_PCC)


@pytest.mark.parametrize("ttnn_dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16", "bfp8_b"])
def test_clamped_silu_glu(ttnn_dtype, device):
    shape = torch.Size([1, 1, 512, 3072])
    gate, up = _clamped_silu_glu_inputs(shape)

    gate_tt = ttnn.from_torch(gate, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    up_tt = ttnn.from_torch(up, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    out = ttnn.clamped_silu_glu(gate_tt, up_tt, CLAMPED_SILU_GLU_LIMIT)

    assert out.memory_config().buffer_type == gate_tt.memory_config().buffer_type
    _assert_clamped_silu_glu_values(gate, up, out, ttnn_dtype)


@pytest.mark.parametrize(
    "sub_core_grid",
    [
        ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))]),
        ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 4)),
                ttnn.CoreRange(ttnn.CoreCoord(3, 2), ttnn.CoreCoord(4, 3)),
            ]
        ),
    ],
    ids=["contiguous", "disjoint"],
)
def test_clamped_silu_glu_sub_core_grids(device, sub_core_grid):
    shape = torch.Size([1, 1, 512, 3072])
    gate, up = _clamped_silu_glu_inputs(shape)

    gate_tt = ttnn.from_torch(gate, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    up_tt = ttnn.from_torch(up, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    out = ttnn.clamped_silu_glu(gate_tt, up_tt, CLAMPED_SILU_GLU_LIMIT, sub_core_grids=sub_core_grid)

    assert out.memory_config().buffer_type == gate_tt.memory_config().buffer_type
    _assert_clamped_silu_glu_values(gate, up, out, ttnn.bfloat16)


def test_clamped_silu_glu_sub_core_grids_allow_interleaved_l1(device):
    # No intermediates, so the only interleaved-L1 buffer is the one the caller asked for. situ_glu
    # rejects the same combination because it would place its own intermediates there too, unasked.
    shape = torch.Size([1, 1, 32, 3072])
    gate, up = _clamped_silu_glu_inputs(shape)

    gate_tt = ttnn.from_torch(gate, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    up_tt = ttnn.from_torch(up, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    out = ttnn.clamped_silu_glu(
        gate_tt,
        up_tt,
        CLAMPED_SILU_GLU_LIMIT,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        sub_core_grids=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))]),
    )

    assert out.memory_config().buffer_type == ttnn.BufferType.L1
    _assert_clamped_silu_glu_values(gate, up, out, ttnn.bfloat16)


def test_clamped_silu_glu_sub_core_grids_conflict(device, expect_error):
    shape = torch.Size([1, 1, 32, 32])
    gate = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # sub_device_id is resolved into a core set, so the two cannot both be honoured.
    with expect_error(RuntimeError, "Cannot specify both sub_core_grids and sub_device_id"):
        ttnn.clamped_silu_glu(
            gate,
            gate,
            CLAMPED_SILU_GLU_LIMIT,
            sub_core_grids=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))]),
            sub_device_id=ttnn.SubDeviceId(0),
        )


@pytest.mark.skipif(is_slow_dispatch(), reason="sub-device managers are unsupported with slow dispatch")
def test_clamped_silu_glu_requires_cores_when_sub_devices_loaded(device, expect_error):
    shape = torch.Size([1, 1, 32, 32])
    grid = device.compute_with_storage_grid_size()
    first = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, 0))})
    rest = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    manager = device.create_sub_device_manager([ttnn.SubDevice([first]), ttnn.SubDevice([rest])], 0)
    device.load_sub_device_manager(manager)
    try:
        gate = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        # Unrestricted, multiply would take sub-device 0 rather than the full grid, with no error
        # to show it.
        with expect_error(RuntimeError, "sub-devices are loaded"):
            ttnn.clamped_silu_glu(gate, gate, CLAMPED_SILU_GLU_LIMIT)
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)


@pytest.mark.parametrize("limit", [0.0, -CLAMPED_SILU_GLU_LIMIT], ids=["zero", "negative"])
def test_clamped_silu_glu_limit_guard(device, expect_error, limit):
    shape = torch.Size([1, 1, 32, 32])
    gate = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # At limit <= 0 the gate half is the constant silu(limit).
    with expect_error(RuntimeError, "limit must be positive"):
        ttnn.clamped_silu_glu(gate, gate, limit)


@pytest.mark.parametrize("input_shapes", ((torch.Size([1, 1, 64, 64])),))
@pytest.mark.parametrize("weight", [0.25, [0.25]], ids=["scalar", "array_of_one"])
@pytest.mark.parametrize(
    "request_tag",
    ("DRAM", "sharded", None),
    ids=["explicit_DRAM", "explicit_sharded", "unset_follows_input"],
)
def test_prelu_scalar_honours_memory_config(input_shapes, device, weight, request_tag):
    """Both scalar prelu overloads place the result where the caller asks.

    An explicit `memory_config` controls the returned tensor's placement; an unset one
    follows the input. The input is interleaved in L1 and every request differs from it,
    so a config that is accepted but never applied is distinguishable from one that is
    honoured; with matching configs the requested and inherited values coincide and the
    assertion holds either way. The sharded request moves more than the buffer type — it
    carries a shard spec the interleaved input cannot supply. The unset case pins the
    default, which is a separate path and can regress on its own (#55359).

    Placement is the only thing this op's config controls, so each explicit request is
    also checked to be bit-identical to the same call with no config.

    See #56835.
    """
    _, input_tensor = data_gen_with_range(input_shapes, -100, 100, device, True)
    input_tensor = ttnn.to_memory_config(input_tensor, ttnn.L1_MEMORY_CONFIG)

    if request_tag == "DRAM":
        requested_memcfg = ttnn.DRAM_MEMORY_CONFIG
    elif request_tag == "sharded":
        requested_memcfg = ttnn.create_sharded_memory_config(
            input_shapes,
            core_grid=ttnn.CoreGrid(y=1, x=2),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
        )
    else:
        requested_memcfg = None

    expected_memcfg = ttnn.L1_MEMORY_CONFIG if requested_memcfg is None else requested_memcfg

    output = (
        ttnn.prelu(input_tensor, weight)
        if requested_memcfg is None
        else ttnn.prelu(input_tensor, weight, memory_config=requested_memcfg)
    )

    assert (
        output.memory_config() == expected_memcfg
    ), f"weight {weight}, requested {request_tag}: expected {expected_memcfg} but landed in {output.memory_config()}"

    if requested_memcfg is not None:
        assert_equal(ttnn.to_torch(output), ttnn.to_torch(ttnn.prelu(input_tensor, weight)))


# The post activation is NEG: it does not commute with the op (-max(a, c) != max(-a, c)), so a post activation applied
# in the lhs slot fails the torch check for every op, not only bias_gelu.
_SCALAR_FOR_OP = {"maximum": -0.25, "minimum": 0.25, "bias_gelu": 0.25}


def _scalar_op_reference(op, torch_a, scalar, activation_kind):
    """Torch reference: the lhs SQUARE runs before the op, the post NEG after it."""
    a = torch_a.float()
    if activation_kind == "lhs":
        a = a**2
    if op == "maximum":
        result = torch.maximum(a, torch.tensor(scalar))
    elif op == "minimum":
        result = torch.minimum(a, torch.tensor(scalar))
    else:
        result = torch.nn.functional.gelu(a + scalar)
    return -result if activation_kind == "post" else result


def _scalar_activation_kwargs(activation_kind):
    if activation_kind == "post":
        return {"activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.NEG)]}
    return {"input_tensor_a_activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE)]}


@pytest.mark.parametrize("op", ["maximum", "minimum", "bias_gelu"])
@pytest.mark.parametrize("activation_kind", ["post", "lhs"])
@pytest.mark.parametrize("shape,dtype", [((1, 1, 32, 64), torch.bfloat16), ((1, 1, 33, 45), torch.float32)])
def test_binary_composite_scalar_applies_activations(op, activation_kind, shape, dtype, device):
    torch.manual_seed(0)
    scalar = _SCALAR_FOR_OP[op]
    torch_a = torch.randn(shape, dtype=dtype)
    a = ttnn.from_torch(torch_a, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.full_like(torch_a, scalar), layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_op = getattr(ttnn, op)
    kwargs = _scalar_activation_kwargs(activation_kind)

    actual = ttnn.to_torch(ttnn_op(a, scalar, **kwargs)).float()

    # Against torch, so a wrong activation order cannot pass by matching the tensor-tensor overload.
    assert_with_pcc(_scalar_op_reference(op, torch_a, scalar, activation_kind), actual, 0.999)
    # The tensor-tensor overload applies the activations too; the scalar overload must give the same result.
    expected = ttnn.to_torch(ttnn_op(a, b, **kwargs)).float()
    assert torch.allclose(actual, expected, rtol=1e-2, atol=1e-2), (actual - expected).abs().max()


@pytest.mark.parametrize("op", ["maximum", "minimum", "bias_gelu"])
@pytest.mark.parametrize("variant", ["output_tensor", "dtype_float32"])
def test_binary_composite_scalar_post_activation_with_output(op, variant, device):
    torch.manual_seed(0)
    scalar = _SCALAR_FOR_OP[op]
    torch_a = torch.randn(1, 1, 32, 64, dtype=torch.bfloat16)
    a = ttnn.from_torch(torch_a, layout=ttnn.TILE_LAYOUT, device=device)
    kwargs = _scalar_activation_kwargs("post")
    if variant == "output_tensor":
        kwargs["output_tensor"] = ttnn.from_torch(torch.zeros_like(torch_a), layout=ttnn.TILE_LAYOUT, device=device)
    else:
        kwargs["dtype"] = ttnn.float32

    result = getattr(ttnn, op)(a, scalar, **kwargs)

    if variant == "output_tensor":
        # The caller's tensor holds the activated result, not the value before the activation.
        actual = ttnn.to_torch(kwargs["output_tensor"]).float()
    else:
        assert result.dtype == ttnn.float32
        actual = ttnn.to_torch(result).float()
    assert_with_pcc(_scalar_op_reference(op, torch_a, scalar, "post"), actual, 0.999)


@pytest.mark.parametrize("op", ["maximum", "minimum", "bias_gelu"])
def test_binary_composite_scalar_rejects_rhs_activations(op, device, expect_error):
    a = ttnn.from_torch(torch.randn(1, 1, 32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "input_tensor_b_activations are not supported"):
        getattr(ttnn, op)(a, 0.5, input_tensor_b_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)])


@pytest.mark.parametrize("op", ["maximum", "minimum", "bias_gelu"])
@pytest.mark.parametrize("variant", ["dtype", "output_tensor"])
@pytest.mark.parametrize("input_dtype", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32])
def test_binary_composite_scalar_activation_keeps_float32_precision(op, variant, input_dtype, device):
    torch.manual_seed(0)
    scalar = 0.1
    shape = (1, 1, 33, 45)
    a = ttnn.from_torch(torch.randn(shape), dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    kwargs = {"activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE)]}
    output_tensor = ttnn.from_torch(torch.zeros(shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    if variant == "dtype":
        kwargs["dtype"] = ttnn.float32
    else:
        kwargs["output_tensor"] = output_tensor

    result = getattr(ttnn, op)(a, scalar, **kwargs)
    actual = ttnn.to_torch(result if variant == "dtype" else output_tensor).double()

    a64 = ttnn.to_torch(a).double()
    if op == "maximum":
        inner = torch.clamp(a64, min=scalar)
    elif op == "minimum":
        inner = torch.clamp(a64, max=scalar)
    else:
        inner = torch.nn.functional.gelu(a64 + scalar)
    expected = inner**2
    assert torch.allclose(actual, expected, rtol=2e-4, atol=1e-6), (actual - expected).abs().max()
