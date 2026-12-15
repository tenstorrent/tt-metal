# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole, run_for_wormhole_b0_or_blackhole
from tests.ttnn.utils_for_testing import assert_numeric_metrics, merge_gate_subset

pytestmark = pytest.mark.use_module_device


@dataclass
class AllCloseThresholds:
    rtol: float
    atol: float


# Poison value to ensure Welford's algorithm ignores padded elements (#31982)
PAD_VALUE = -42


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("legacy_reduction", [False, True])
@pytest.mark.parametrize("use_welford", [False, True])
@pytest.mark.parametrize("legacy_rsqrt", [False, True])
def test_layer_norm_deprecated_legacy_rsqrt(sharded, legacy_reduction, use_welford, legacy_rsqrt):
    config_type = ttnn.LayerNormDefaultProgramConfig
    kwargs = {"legacy_reduction": legacy_reduction, "use_welford": use_welford}
    if sharded:
        config_type = ttnn.LayerNormShardedMultiCoreProgramConfig
        kwargs.update(
            compute_with_storage_grid_size=ttnn.CoreCoord(1, 1),
            subblock_w=1,
            block_h=1,
            block_w=1,
            inplace=False,
        )
    expected = config_type(**kwargs)
    config = config_type(**kwargs, legacy_rsqrt=legacy_rsqrt)
    assert config.legacy_rsqrt is False
    assert config.legacy_reduction is legacy_reduction
    assert config.use_welford is use_welford
    assert repr(config) == repr(expected)
    config.legacy_rsqrt = True
    assert config.legacy_rsqrt is False
    assert repr(config) == repr(expected)
    config.legacy_rsqrt = False
    assert repr(config) == repr(expected)
    assert "deprecated" in config_type.__init__.__doc__.lower()


def assert_output_accuracy(torch_output, ttnn_output, use_welford=False):
    """Layer_norm output accuracy check with dtype-/path-conditional bounds.

    The bf16 path and the legacy (non-Welford) fp32 path keep the wider tolerance
    calibrated for bf16's 7-bit mantissa quantization.

    The fp32 + Welford path tightens to bounds derived from a per-output-element
    error model. With unpack_to_dest_mode=UnpackToDestFp32 applied to the Welford
    input CB and to the mean/M2 spill CBs, the dominant per-element error budget is:
    - mean/var estimate accuracy: O(ε_tf32) relative (no per-block compounding)
    - per-op SrcA/SrcB Tf32 truncation in the post-Welford eltwise (sub, rsqrt,
      mul, mul gamma, add bias): each contributes ε_tf32 * |operand|

    For inputs U[0,1) (mean(x) ≈ 1, var(x) ≈ 1/6, |normalized| ≤ 2.45,
    |y| ≤ 3.5), the per-element absolute error sums to ~1e-2 worst case. Typical
    error from random-sign cancellation is ~5e-3, giving relative Frobenius
    ≈ typical_err / typical_|y| ≈ 5e-3 / 1.5 ≈ 3e-3. PCC tracks 1 - O((ε/std)²)
    which is well below 1e-5 of mismatch -- pcc_threshold of 0.99999 leaves ample
    margin.

    Bounds below carry ~1.5x safety margin over the analytical worst case.
    """
    dtype = ttnn_output.dtype
    if dtype == torch.float32 and use_welford:
        rtol = 5e-3
        atol = 1.5e-2
        pcc_threshold = 0.99999
        frobenius_threshold = 5e-3
    elif dtype == torch.bfloat16:
        rtol = 1e-2
        atol = 5e-2
        pcc_threshold = 0.9999
        frobenius_threshold = 0.015
    else:
        rtol = 1e-2
        atol = 5e-2
        pcc_threshold = 0.9999
        frobenius_threshold = 0.0105
    assert_numeric_metrics(
        torch_output,
        ttnn_output,
        rtol=rtol,
        atol=atol,
        pcc_threshold=pcc_threshold,
        frobenius_threshold=frobenius_threshold,
        check_frobenius=True,
        check_pcc=True,
    )


def create_recip_tensor(device, w, use_welford):
    """Helper to create reciprocal tensor for non-sharded welford tests."""
    if not use_welford:
        return None
    grid = device.compute_with_storage_grid_size()
    core_range_set = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    return ttnn.create_layer_norm_reciprocals(device, core_range_set, w)


@run_for_wormhole_b0_or_blackhole()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("provide_reciprocal", [False, True])
def test_layer_norm_compact_optional_reciprocal_tensor(device, dtype, provide_reciprocal):
    torch.manual_seed(17)
    h, w = 32, 64
    torch_input = torch.randn((h, w), dtype=dtype)
    input_tensor = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    output = ttnn.layer_norm(
        input_tensor,
        program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True),
        compute_kernel_config=config,
        recip_tensor=create_recip_tensor(device, w, provide_reciprocal),
    )
    reference = torch.nn.functional.layer_norm(torch_input.to(torch.float64), [w])
    assert_output_accuracy(reference, ttnn.to_torch(output), use_welford=True)


@run_for_wormhole_b0_or_blackhole()
def test_layer_norm_streaming_welford_requires_reciprocal_tensor(device, expect_error):
    torch.manual_seed(17)
    h, w = 32, 64
    input_tensor = ttnn.from_torch(torch.randn((h, w), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, device=device)
    weight = ttnn.from_torch(torch.randn((w,), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, device=device)
    bias = ttnn.from_torch(torch.randn((w,), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, device=device)
    # FP32 residual with tiled affine parameters selects the large kernel,
    # irrespective of whether the small row would otherwise fit in L1.
    config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )

    with expect_error(RuntimeError, "Reciprocal tensor not provided for Welford layernorm"):
        ttnn.layer_norm(
            input_tensor,
            residual_input_tensor=input_tensor,
            weight=weight,
            bias=bias,
            program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True),
            compute_kernel_config=config,
        )


# fp32 Welford trips the unp_A_dst_format LLK assert on Wormhole, which hangs the device under
# TT_METAL_LLK_ASSERTS=1, so those cases stay out of the merge gate. Re-gate once #60764 is fixed.
@pytest.mark.parametrize(
    *merge_gate_subset(
        {
            "dtype": [torch.bfloat16, torch.float32],
            "use_welford": [True, False],
            "w": [24, 64],
            "h": [32, 42],
        },
        keep=lambda dtype, use_welford, **_: not (dtype == torch.float32 and use_welford),
    )
)
def test_layer_norm(device, h, w, use_welford, dtype):
    torch.manual_seed(0)

    torch_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_output_tensor = torch.nn.functional.layer_norm(torch_input_tensor, normalized_shape=[w])

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, PAD_VALUE)
    program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=use_welford)
    recip_tensor = create_recip_tensor(device, w, use_welford)
    output_tensor = ttnn.layer_norm(input_tensor, program_config=program_config, recip_tensor=recip_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_output_accuracy(torch_output_tensor, output_tensor, use_welford=use_welford)


@pytest.mark.parametrize("w", [20, 24, 33, 40, 46, 70, 100])
@pytest.mark.parametrize("pad_value", [float("inf"), float("-inf"), float("nan")], ids=["inf", "neg_inf", "nan"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_layer_norm_welford_nonfinite_tile_padding(device, w, pad_value, dtype):
    # Tile padding can hold inf or NaN, e.g. after ttnn.log of zero padding. Welford must still ignore it.
    torch.manual_seed(0)

    torch_input_tensor = torch.rand((64, w), dtype=dtype)
    torch_output_tensor = torch.nn.functional.layer_norm(torch_input_tensor, normalized_shape=[w])

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, pad_value)
    program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=True)
    recip_tensor = create_recip_tensor(device, w, True)
    output_tensor = ttnn.layer_norm(input_tensor, program_config=program_config, recip_tensor=recip_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_output_accuracy(torch_output_tensor, output_tensor, use_welford=True)


@pytest.mark.parametrize("w", [20, 24])
def test_layer_norm_welford_fp32_single_tile_after_nan_op(device, w):
    # With one tile per row no input lands in the mean's DEST tile, so it must not keep what an earlier op left there.
    torch.manual_seed(0)

    torch_input_tensor = torch.rand((2, 1, 64, w), dtype=torch.float32)
    torch_output_tensor = torch.nn.functional.layer_norm(torch_input_tensor, normalized_shape=[w])

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    nan_tensor = ttnn.from_torch(
        torch.full((2048, 1024), float("nan")), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
    )
    ttnn.deallocate(ttnn.add(nan_tensor, nan_tensor))
    ttnn.deallocate(ttnn.exp(nan_tensor))
    program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=True)
    output_tensor = ttnn.layer_norm(input_tensor, program_config=program_config)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_output_accuracy(torch_output_tensor, output_tensor, use_welford=True)


@pytest.mark.parametrize("tile_shape", [(16, 32), (32, 16)])
def test_layer_norm_welford_off_default_tile(device, tile_shape, expect_error):
    """LayerNorm rejects tile shapes unsupported by its CB and LLK layout."""
    torch.manual_seed(23)
    rows, width = 32, 64
    torch_input = torch.randn((rows, width), dtype=torch.bfloat16)

    input_tensor = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile(tile_shape),
        device=device,
    )
    with expect_error(RuntimeError, "LayerNorm TILE input requires tile shape 32x32"):
        ttnn.layer_norm(
            input_tensor,
            program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True),
            recip_tensor=create_recip_tensor(device, width, use_welford=True),
        )


def test_layer_norm_welford_rejects_row_major_input(device, expect_error):
    """Reject unsupported input layout before the SFPU kernel can wait on an unproduced tile CB."""
    width = 32
    input_tensor = ttnn.from_torch(
        torch.randn((32, width), dtype=torch.float32),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )

    with expect_error(RuntimeError, "use_welford=True requires TILE input"):
        ttnn.layer_norm(
            input_tensor,
            program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True),
            recip_tensor=create_recip_tensor(device, width, use_welford=True),
        )


def test_layer_norm_rejects_mismatched_residual_tile(device, expect_error):
    rows, width = 32, 64
    torch_input = torch.randn((rows, width), dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(
        torch_input,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile((32, 32)),
        device=device,
    )
    residual_tensor = ttnn.from_torch(
        torch_input,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile((16, 32)),
        device=device,
    )

    with expect_error(RuntimeError, "Input and residual tile shapes must match"):
        ttnn.layer_norm(
            input_tensor,
            residual_input_tensor=residual_tensor,
            program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True),
            recip_tensor=create_recip_tensor(device, width, use_welford=True),
        )


@pytest.mark.parametrize("parameter_name", ["weight", "bias"])
@pytest.mark.parametrize("tile_shape", [(16, 32), (32, 16)])
def test_layer_norm_rejects_mismatched_parameter_tile(device, parameter_name, tile_shape, expect_error):
    rows, width = 32, 64
    input_tensor = ttnn.from_torch(
        torch.randn((rows, width), dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile((32, 32)),
        device=device,
    )
    parameter = ttnn.from_torch(
        torch.randn((width,), dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile(tile_shape),
        device=device,
    )

    validator_name = "gamma" if parameter_name == "weight" else "beta"
    with expect_error(RuntimeError, f"Input and {validator_name} tile shapes must match"):
        ttnn.layer_norm(
            input_tensor,
            **{parameter_name: parameter},
            program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True),
            recip_tensor=create_recip_tensor(device, width, use_welford=True),
        )


@pytest.mark.merge_gate
@pytest.mark.parametrize("h", [32, 42])
@pytest.mark.parametrize("w", [24, 64])
@pytest.mark.parametrize("use_welford", [True, False])
def test_layer_norm_with_weight_and_bias(device, h, w, use_welford):
    torch.manual_seed(0)
    dtype = torch.bfloat16
    torch_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_weight = torch.rand((w,), dtype=dtype)
    torch_bias = torch.rand((w,), dtype=dtype)

    torch_output_tensor = torch.nn.functional.layer_norm(
        torch_input_tensor, normalized_shape=[w], weight=torch_weight, bias=torch_bias
    )

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, PAD_VALUE)
    weight = ttnn.from_torch(torch_weight, layout=ttnn.TILE_LAYOUT, device=device)
    bias = ttnn.from_torch(torch_bias, layout=ttnn.TILE_LAYOUT, device=device)

    program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=use_welford)
    recip_tensor = create_recip_tensor(device, w, use_welford)
    output_tensor = ttnn.layer_norm(
        input_tensor, weight=weight, bias=bias, program_config=program_config, recip_tensor=recip_tensor
    )
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_output_accuracy(torch_output_tensor, output_tensor, use_welford=use_welford)


@pytest.mark.parametrize("h", [32])
@pytest.mark.parametrize("w", [32])
@pytest.mark.parametrize("use_welford", [True, False])
def test_layer_norm_with_weight_and_bias_row_major(device, h, w, use_welford):
    torch.manual_seed(0)
    dtype = torch.bfloat16

    torch_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_weight = torch.rand((w,), dtype=dtype)
    torch_bias = torch.rand((w,), dtype=dtype)

    torch_output_tensor = torch.nn.functional.layer_norm(
        torch_input_tensor, normalized_shape=[w], weight=torch_weight, bias=torch_bias
    )

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    weight = ttnn.from_torch(torch_weight, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    bias = ttnn.from_torch(torch_bias, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=use_welford)
    recip_tensor = create_recip_tensor(device, w, use_welford)
    output_tensor = ttnn.layer_norm(
        input_tensor, weight=weight, bias=bias, program_config=program_config, recip_tensor=recip_tensor
    )
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_output_accuracy(torch_output_tensor, output_tensor, use_welford=use_welford)


@pytest.mark.parametrize("h", [24, 32, 2048])
@pytest.mark.parametrize("w", [42, 64, 127, 487, 519, 4096])
@pytest.mark.parametrize("use_welford", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_layer_norm_with_weight_bias_and_residual_input(device, h, w, use_welford, dtype):
    torch.manual_seed(0)

    torch_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_residual_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_weight = torch.rand((w,), dtype=dtype)
    torch_bias = torch.rand((w,), dtype=dtype)
    torch_output_tensor = torch.nn.functional.layer_norm(
        torch_input_tensor + torch_residual_input_tensor, normalized_shape=[w], weight=torch_weight, bias=torch_bias
    )

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, PAD_VALUE)
    residual_input_tensor = ttnn.from_torch(torch_residual_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    residual_input_tensor = ttnn.fill_implicit_tile_padding(residual_input_tensor, PAD_VALUE)
    weight = ttnn.from_torch(torch_weight, layout=ttnn.TILE_LAYOUT, device=device)
    bias = ttnn.from_torch(torch_bias, layout=ttnn.TILE_LAYOUT, device=device)

    program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=use_welford)
    recip_tensor = create_recip_tensor(device, w, use_welford)
    output_tensor = ttnn.layer_norm(
        input_tensor,
        residual_input_tensor=residual_input_tensor,
        weight=weight,
        bias=bias,
        program_config=program_config,
        recip_tensor=recip_tensor,
    )
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_output_accuracy(torch_output_tensor, output_tensor, use_welford=use_welford)


@pytest.mark.parametrize("h", [2, 42])
@pytest.mark.parametrize("w", [24, 512])
def test_layer_norm_with_tile_layout(device, h, w):
    torch.manual_seed(0)
    dtype = torch.bfloat16

    torch_input_tensor = torch.rand((1, h, w), dtype=dtype)
    torch_weight = torch.ones(w, dtype=dtype)
    torch_bias = torch.zeros(w, dtype=dtype)
    torch_output_tensor = torch.nn.functional.layer_norm(
        torch_input_tensor,
        (w,),
        torch_weight,
        torch_bias,
    )

    input_tensor = ttnn.from_torch(torch_input_tensor)
    input_tensor = ttnn.to_layout(input_tensor, ttnn.TILE_LAYOUT)
    input_tensor = ttnn.to_device(input_tensor, device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, PAD_VALUE)

    weight = ttnn.from_torch(torch_weight)
    weight = ttnn.to_layout(weight, ttnn.TILE_LAYOUT)
    weight = ttnn.to_device(weight, device)

    bias = ttnn.from_torch(torch_bias)
    bias = ttnn.to_layout(bias, ttnn.TILE_LAYOUT)
    bias = ttnn.to_device(bias, device)

    output_tensor = ttnn.layer_norm(
        input_tensor,
        weight=weight,
        bias=bias,
    )

    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    # test_layer_norm_with_tile_layout exercises the default (non-Welford) bf16 path.
    assert_output_accuracy(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("h", [24, 1024, 2080])
@pytest.mark.parametrize("w", [42, 3200, 4128])
@pytest.mark.parametrize("use_welford", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_large_layer_norm(device, h, w, use_welford, dtype):
    torch.manual_seed(15)

    torch_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_output_tensor = torch.nn.functional.layer_norm(torch_input_tensor, normalized_shape=[w])

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, PAD_VALUE)
    program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=use_welford)
    recip_tensor = create_recip_tensor(device, w, use_welford)
    output_tensor = ttnn.layer_norm(input_tensor, program_config=program_config, recip_tensor=recip_tensor)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_output_accuracy(torch_output_tensor, output_tensor, use_welford=use_welford)


@pytest.mark.parametrize("h", [24, 2048])
@pytest.mark.parametrize("w", [42, 4096])
@pytest.mark.parametrize("use_welford", [True, False])
def test_large_layer_norm_with_weight_and_bias(device, h, w, use_welford):
    torch.manual_seed(0)
    dtype = torch.bfloat16

    torch_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_weight = torch.rand((w,), dtype=dtype)
    torch_bias = torch.rand((w,), dtype=dtype)

    torch_output_tensor = torch.nn.functional.layer_norm(
        torch_input_tensor, normalized_shape=[w], weight=torch_weight, bias=torch_bias
    )

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, PAD_VALUE)
    weight = ttnn.from_torch(torch_weight, layout=ttnn.TILE_LAYOUT, device=device)
    bias = ttnn.from_torch(torch_bias, layout=ttnn.TILE_LAYOUT, device=device)

    program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=use_welford)
    recip_tensor = create_recip_tensor(device, w, use_welford)
    output_tensor = ttnn.layer_norm(
        input_tensor, weight=weight, bias=bias, program_config=program_config, recip_tensor=recip_tensor
    )
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_output_accuracy(torch_output_tensor, output_tensor, use_welford=use_welford)


@pytest.mark.parametrize("h", [24, 2048])
@pytest.mark.parametrize("w", [42, 4096])
@pytest.mark.parametrize("use_welford", [True, False])
def test_large_layer_norm_with_weight(device, h, w, use_welford):
    torch.manual_seed(0)
    dtype = torch.bfloat16

    torch_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_weight = torch.rand((w,), dtype=dtype)

    torch_output_tensor = torch.nn.functional.layer_norm(torch_input_tensor, normalized_shape=[w], weight=torch_weight)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, PAD_VALUE)
    weight = ttnn.from_torch(torch_weight, layout=ttnn.TILE_LAYOUT, device=device)

    program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=use_welford)
    recip_tensor = create_recip_tensor(device, w, use_welford)
    output_tensor = ttnn.layer_norm(
        input_tensor, weight=weight, program_config=program_config, recip_tensor=recip_tensor
    )
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_output_accuracy(torch_output_tensor, output_tensor, use_welford=use_welford)


@pytest.mark.parametrize("h", [24, 2048])
@pytest.mark.parametrize("w", [42, 4096])
@pytest.mark.parametrize("use_welford", [True, False])
def test_large_layer_norm_with_bias(device, h, w, use_welford):
    torch.manual_seed(0)
    dtype = torch.bfloat16

    torch_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_bias = torch.rand((w,), dtype=dtype)

    torch_output_tensor = torch.nn.functional.layer_norm(torch_input_tensor, normalized_shape=[w], bias=torch_bias)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, PAD_VALUE)
    bias = ttnn.from_torch(torch_bias, layout=ttnn.TILE_LAYOUT, device=device)

    program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=use_welford)
    recip_tensor = create_recip_tensor(device, w, use_welford)
    output_tensor = ttnn.layer_norm(input_tensor, bias=bias, program_config=program_config, recip_tensor=recip_tensor)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_output_accuracy(torch_output_tensor, output_tensor, use_welford=use_welford)


# Rows too wide for L1 with gamma and beta select the large-tensor kernel, which streams each row in blocks and
# switches the packer between several output buffers. Issue #62517: on Quasar this hung with fp32_dest_acc_en.
# The row width alone selects the kernel; #62517 reproduced on a single tile row. Sanity runs h=32, the
# original h=4096 runs nightly (#62486).
LARGE_LAYER_NORM_WIDE_ROWS_HEIGHTS = [32, 4096]
LARGE_LAYER_NORM_WIDE_ROWS_SANITY_HEIGHTS = [32]


@pytest.mark.parametrize("h", LARGE_LAYER_NORM_WIDE_ROWS_SANITY_HEIGHTS)
@pytest.mark.parametrize("w", [8192, 16384])
def test_large_layer_norm_wide_rows_with_weight_and_bias(device, h, w):
    torch.manual_seed(0)
    dtype = torch.bfloat16

    torch_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_weight = torch.rand((w,), dtype=dtype)
    torch_bias = torch.rand((w,), dtype=dtype)

    torch_output_tensor = torch.nn.functional.layer_norm(
        torch_input_tensor, normalized_shape=[w], weight=torch_weight, bias=torch_bias
    )

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    weight = ttnn.from_torch(torch_weight, layout=ttnn.TILE_LAYOUT, device=device)
    bias = ttnn.from_torch(torch_bias, layout=ttnn.TILE_LAYOUT, device=device)

    program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=False)
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    output_tensor = ttnn.layer_norm(
        input_tensor,
        weight=weight,
        bias=bias,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
    )
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    # Packing into the wrong buffer left the output all zeros.
    assert torch.isfinite(output_tensor).all()
    assert output_tensor.count_nonzero() > 0

    assert_output_accuracy(torch_output_tensor, output_tensor)


# Rows too wide for L1 select the large-tensor kernel; fp32 without a residual builds it with WELFORD_FP32_ALIAS.
# That kernel takes TILE gamma/beta only.
@pytest.mark.parametrize(
    "dtype, w, has_affine, atol, frobenius_threshold, pcc_threshold",
    [
        (torch.float32, 32768, False, 0.02, 0.02, 0.999),
        (torch.float32, 32768, True, 0.02, 0.02, 0.999),
        (torch.bfloat16, 8192, True, 0.3, 0.12, 0.995),
    ],
    ids=["fp32", "fp32_affine", "bf16_affine"],
)
def test_large_layer_norm_welford_wide_rows(device, dtype, w, has_affine, atol, frobenius_threshold, pcc_threshold):
    torch.manual_seed(0)
    h = 32
    torch_input_tensor = (torch.rand((h, w)) + 100).to(dtype)
    torch_weight = torch.rand((w,), dtype=dtype) if has_affine else None
    torch_bias = torch.rand((w,), dtype=dtype) if has_affine else None
    torch_output_tensor = torch.nn.functional.layer_norm(
        torch_input_tensor.double(),
        normalized_shape=[w],
        weight=torch_weight.double() if has_affine else None,
        bias=torch_bias.double() if has_affine else None,
    )

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    weight = ttnn.from_torch(torch_weight, layout=ttnn.TILE_LAYOUT, device=device) if has_affine else None
    bias = ttnn.from_torch(torch_bias, layout=ttnn.TILE_LAYOUT, device=device) if has_affine else None
    output_tensor = ttnn.layer_norm(
        input_tensor,
        weight=weight,
        bias=bias,
        program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True),
        recip_tensor=create_recip_tensor(device, w, use_welford=True),
    )
    output_tensor = ttnn.to_torch(output_tensor)

    assert torch.isfinite(output_tensor).all()
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        rtol=0,
        atol=atol,
        frobenius_threshold=frobenius_threshold,
        pcc_threshold=pcc_threshold,
    )


@pytest.mark.parametrize("h, w", [(24, 42), (2048, 2048)])
@pytest.mark.parametrize("legacy_reduction", [True, False])
def test_large_layer_norm_with_legacy_reduction(device, h, w, legacy_reduction):
    torch.manual_seed(0)
    dtype = torch.bfloat16

    torch_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_bias = torch.rand((w,), dtype=dtype)

    torch_output_tensor = torch.nn.functional.layer_norm(torch_input_tensor, normalized_shape=[w], bias=torch_bias)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, PAD_VALUE)
    bias = ttnn.from_torch(torch_bias, layout=ttnn.TILE_LAYOUT, device=device)

    program_config = ttnn.LayerNormDefaultProgramConfig(legacy_reduction=legacy_reduction, use_welford=False)
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    output_tensor = ttnn.layer_norm(
        input_tensor, bias=bias, compute_kernel_config=compute_kernel_config, program_config=program_config
    )
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    # Non-fp32 accumulation is inaccurate
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.999,
        rtol=0.2,
        atol=0.2,
        frobenius_threshold=0.15,
    )


@pytest.mark.parametrize(
    "h, w",
    [
        (32, 2592),
        (32, 3232),
        (1024, 2880),
        # Unaligned shapes to test padding (Issue #31982)
        (19, 2865),
        (19, 4083),
        (1001, 2865),
        (1001, 4083),
    ],
)
@pytest.mark.parametrize("use_welford", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_large_layer_norm_with_weight_bias_and_residual_input(device, h, w, use_welford, dtype):
    torch.manual_seed(3333)

    torch_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_residual_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_weight = torch.rand((w,), dtype=dtype)
    torch_bias = torch.rand((w,), dtype=dtype)
    torch_output_tensor = torch.nn.functional.layer_norm(
        torch_input_tensor + torch_residual_input_tensor, normalized_shape=[w], weight=torch_weight, bias=torch_bias
    )

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, PAD_VALUE)
    residual_input_tensor = ttnn.from_torch(torch_residual_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    residual_input_tensor = ttnn.fill_implicit_tile_padding(residual_input_tensor, PAD_VALUE)
    weight = ttnn.from_torch(torch_weight, layout=ttnn.TILE_LAYOUT, device=device)
    bias = ttnn.from_torch(torch_bias, layout=ttnn.TILE_LAYOUT, device=device)

    program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=use_welford)
    recip_tensor = create_recip_tensor(device, w, use_welford)
    output_tensor = ttnn.layer_norm(
        input_tensor,
        residual_input_tensor=residual_input_tensor,
        weight=weight,
        bias=bias,
        program_config=program_config,
        recip_tensor=recip_tensor,
    )
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_output_accuracy(torch_output_tensor, output_tensor, use_welford=use_welford)


@pytest.mark.parametrize("use_welford", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_l1_interleaved(device, use_welford, dtype):
    torch.manual_seed(0)

    h, w = 32, 64
    torch_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_output_tensor = torch.nn.functional.layer_norm(torch_input_tensor, normalized_shape=[w])

    # Create L1 interleaved memory config
    l1_interleaved_mem_config = ttnn.MemoryConfig(
        memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED,
        buffer_type=ttnn.BufferType.L1,
    )

    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device, memory_config=l1_interleaved_mem_config
    )
    program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=use_welford)
    recip_tensor = create_recip_tensor(device, w, use_welford)
    output_tensor = ttnn.layer_norm(input_tensor, program_config=program_config, recip_tensor=recip_tensor)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_output_accuracy(torch_output_tensor, output_tensor, use_welford=use_welford)


@run_for_blackhole("Blackhole selects the tile backend for parameter-free BFP8 LayerNorm")
def test_layer_norm_tile_backend_does_not_require_reciprocal(device):
    torch.manual_seed(20260824)
    torch_input = torch.rand((32, 4096), dtype=torch.float32)
    reference = torch.nn.functional.layer_norm(torch_input, normalized_shape=[4096])
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.layer_norm(
        input_tensor,
        program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True),
    )

    assert_output_accuracy(reference, ttnn.to_torch(output))


@run_for_wormhole_b0_or_blackhole()
def test_layer_norm_bfp8_residual_affine_two_pass(device):
    torch.manual_seed(20260824)
    shape = (128, 2880)
    torch_input = torch.rand(shape, dtype=torch.float32)
    torch_residual = torch.rand(shape, dtype=torch.float32)
    torch_weight = torch.rand((shape[-1],), dtype=torch.float32)
    torch_bias = torch.rand((shape[-1],), dtype=torch.float32)
    reference = torch.nn.functional.layer_norm(
        torch_input + torch_residual,
        normalized_shape=[shape[-1]],
        weight=torch_weight,
        bias=torch_bias,
    )

    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    residual_tensor = ttnn.from_torch(torch_residual, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    weight = ttnn.from_torch(torch_weight, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    bias = ttnn.from_torch(torch_bias, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    reciprocal = create_recip_tensor(device, shape[-1], use_welford=True)

    output = ttnn.layer_norm(
        input_tensor,
        residual_input_tensor=residual_tensor,
        weight=weight,
        bias=bias,
        program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True),
        recip_tensor=reciprocal,
    )

    assert_numeric_metrics(
        reference,
        ttnn.to_torch(output),
        pcc_threshold=0.9999,
        rtol=0.01,
        atol=0.07,
        frobenius_threshold=0.015,
    )


@pytest.mark.parametrize("dim_a", [24, 2048, 3072, 4096])
@pytest.mark.parametrize("dim_b", [32, 2048, 3072, 4096])
@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat16])
def test_layer_norm_across_dtypes(*, device: ttnn.Device, dim_a: int, dim_b: int, dtype: ttnn.DataType) -> None:
    torch.manual_seed(0)

    epsilon = 1e-5
    input_shape = [1, 1, dim_a, dim_b]

    torch_input = torch.randn(input_shape)
    torch_output = torch.nn.functional.layer_norm(torch_input, (input_shape[-1],), eps=epsilon)

    tt_input = ttnn.from_torch(torch_input, device=device, layout=ttnn.TILE_LAYOUT, dtype=dtype)
    tt_input = ttnn.fill_implicit_tile_padding(tt_input, PAD_VALUE)
    tt_output = ttnn.layer_norm(tt_input, epsilon=epsilon)

    tt_output_torch = ttnn.to_torch(tt_output)

    if dtype == ttnn.bfloat16:
        assert_output_accuracy(torch_output, tt_output_torch)
    elif dtype == ttnn.bfloat8_b:
        assert_numeric_metrics(
            torch_output,
            tt_output_torch,
            pcc_threshold=0.9999,
            rtol=0.01,
            atol=0.07,
            frobenius_threshold=0.015,
        )


@pytest.mark.parametrize("h", [32, 2999, 32 * 64 + 18])
@pytest.mark.parametrize("w", [31, 487, 3821])
@pytest.mark.parametrize("use_welford", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_layer_norm_with_padding(device, h, w, use_welford, dtype):
    """
    Test layer norm on a tensor that is padded with zeros
    in the width dimension.
    Compare against analytic layer norm calculation: (x - mean) / sqrt(var + eps)
    """

    torch.manual_seed(191919)

    # Fill a random number of columns with ones
    non_zero_columns = torch.randint(1, w + 1, (1,)).item()
    torch_input_tensor = torch.zeros((h, w), dtype=dtype)
    torch_input_tensor[:, :non_zero_columns] = torch.ones((h, non_zero_columns), dtype=dtype)

    # Convert to TTNN tensor
    tt_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        layout=ttnn.Layout.TILE,
        device=device,
    )
    tt_input_tensor = ttnn.fill_implicit_tile_padding(tt_input_tensor, PAD_VALUE)

    # Run layer norm
    program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=use_welford)
    recip_tensor = create_recip_tensor(device, w, use_welford)
    output_ttnn = ttnn.layer_norm(
        tt_input_tensor,
        program_config=program_config,
        recip_tensor=recip_tensor,
    )
    output_ttnn = ttnn.to_torch(output_ttnn)

    # Compute golden layer normoutput
    golden = ttnn.get_golden_function(ttnn.layer_norm)
    golden_output = golden(torch_input_tensor, weight=None, bias=None, eps=1e-5)

    assert_output_accuracy(golden_output, output_ttnn)


def test_layer_norm_welford_large_path_partial_last_tile(device):
    """A full-sized final tile block can still have a partial logical population."""
    h, w = 32, 487
    torch_input = torch.zeros((h, w), dtype=torch.float32)
    torch_input[:, :439] = 1.0
    torch_residual = torch.zeros_like(torch_input)

    input_tensor = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, PAD_VALUE)
    residual_tensor = ttnn.from_torch(torch_residual, layout=ttnn.TILE_LAYOUT, device=device)
    residual_tensor = ttnn.fill_implicit_tile_padding(residual_tensor, PAD_VALUE)

    output = ttnn.layer_norm(
        input_tensor,
        residual_input_tensor=residual_tensor,
        program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True),
        recip_tensor=create_recip_tensor(device, w, use_welford=True),
    )
    reference = torch.nn.functional.layer_norm(torch_input + torch_residual, normalized_shape=[w])

    assert_output_accuracy(reference, ttnn.to_torch(output), use_welford=True)


def test_layer_norm_inputs_requires_input_tensor(expect_error):
    """``LayerNormInputs()`` without an input tensor must raise."""

    with expect_error(TypeError, "."):
        ttnn.LayerNormInputs()


@pytest.mark.parametrize("h", [32])
@pytest.mark.parametrize("w", [42, 127, 519])
@pytest.mark.parametrize("op_name", ["layer_norm", "rms_norm"])
def test_norm_row_major_weight_partial_tile_padding(device, h, w, op_name):
    """Row-major weight/bias with a TILE input whose logical W is not tile-aligned must
    not let implicit-padding values pollute per-row mean/variance.

    The interleaved row-major-gamma reader generates only a single full-tile reduce
    scaler. The reduce LLK then sums across all 32 columns of the last tile, including
    the implicit padded region past the logical width. If those padded bytes are
    non-zero, sum(x) and sum(x^2) absorb them and the resulting normalization is wrong.
    A correct kernel must either zero the input padding before the reduce or generate
    a masked partial-last-tile scaler so the padded columns contribute zero.

    Welford is excluded from this case: layer_norm-Welford handles the partial last
    tile via last_tile_rows in the compute kernel, and rms_norm forbids Welford.
    """
    torch.manual_seed(0)
    dtype = torch.bfloat16
    tile_w = 32
    padded_w = (w + tile_w - 1) // tile_w * tile_w
    wt = padded_w // tile_w

    torch_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_weight = torch.rand((w,), dtype=dtype)
    torch_bias = torch.rand((w,), dtype=dtype)

    # Row-major weight/bias must have padded last dim == tile_width and physical volume
    # == padded_W. Pad the logical W values with zeros and reshape to (Wt, 32) so the
    # Wt-element tile pages match the padded input width.
    weight_rm = torch.cat([torch_weight, torch.zeros(padded_w - w, dtype=dtype)]).reshape(wt, tile_w)
    bias_rm = torch.cat([torch_bias, torch.zeros(padded_w - w, dtype=dtype)]).reshape(wt, tile_w)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, PAD_VALUE)
    weight = ttnn.from_torch(weight_rm, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    bias = ttnn.from_torch(bias_rm, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=False)

    if op_name == "layer_norm":
        torch_output_tensor = torch.nn.functional.layer_norm(
            torch_input_tensor, normalized_shape=[w], weight=torch_weight, bias=torch_bias
        )
        output_tensor = ttnn.layer_norm(input_tensor, weight=weight, bias=bias, program_config=program_config)
    else:
        x = torch_input_tensor.float()
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-12)
        torch_output_tensor = (x * rms * torch_weight.float() + torch_bias.float()).to(dtype)
        output_tensor = ttnn.rms_norm(input_tensor, weight=weight, bias=bias, program_config=program_config)

    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_output_accuracy(torch_output_tensor, output_tensor)


# ROW_MAJOR input wider than the L1-fit threshold (bf16 W >= 2592, fp32 W >= 1952) takes the large-tensor path,
# whose compute kernel tilizes the input itself. Pass 0 used to wait on the tilized buffer directly and hung the
# device (#58696). With a residual (which layer_norm requires in TILE layout), the input and residual blocks must
# also be read interleaved.
@pytest.mark.parametrize("h, w", [(32, 2592), (64, 4096)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_residual", [False, True], ids=["no_residual", "residual"])
def test_large_layer_norm_row_major_input(device, h, w, dtype, with_residual):
    torch.manual_seed(0)
    torch_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_residual = torch.rand((h, w), dtype=dtype) if with_residual else None
    reference_input = torch_input_tensor + torch_residual if with_residual else torch_input_tensor
    torch_output_tensor = torch.nn.functional.layer_norm(reference_input, normalized_shape=[w])

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    residual_input_tensor = (
        ttnn.from_torch(torch_residual, layout=ttnn.TILE_LAYOUT, device=device) if with_residual else None
    )
    output_tensor = ttnn.layer_norm(input_tensor, residual_input_tensor=residual_input_tensor)
    output_tensor = ttnn.to_torch(ttnn.from_device(output_tensor))

    assert_output_accuracy(torch_output_tensor, output_tensor)


# The large-tensor reader reads gamma/beta as tiles: ROW_MAJOR input works with TILE gamma/beta, and ROW_MAJOR
# gamma/beta are rejected on this path instead of being misread.
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_large_layer_norm_row_major_input_affine(device, dtype, expect_error):
    h, w = 64, 4096
    torch.manual_seed(0)
    torch_input_tensor = torch.rand((h, w), dtype=dtype)
    torch_weight = torch.rand((w,), dtype=dtype)
    torch_bias = torch.rand((w,), dtype=dtype)
    torch_output_tensor = torch.nn.functional.layer_norm(
        torch_input_tensor, normalized_shape=[w], weight=torch_weight, bias=torch_bias
    )
    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    weight = ttnn.from_torch(torch_weight.reshape(1, w), layout=ttnn.TILE_LAYOUT, device=device)
    bias = ttnn.from_torch(torch_bias.reshape(1, w), layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.to_torch(ttnn.from_device(ttnn.layer_norm(input_tensor, weight=weight, bias=bias)))
    assert_output_accuracy(torch_output_tensor, output_tensor)

    weight_rm = ttnn.from_torch(torch_weight.reshape(w // 32, 32), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    bias_rm = ttnn.from_torch(torch_bias.reshape(w // 32, 32), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "does not support row-major gamma/beta"):
        ttnn.layer_norm(input_tensor, weight=weight_rm, bias=bias_rm)


@run_for_wormhole_b0_or_blackhole()
@pytest.mark.parametrize(
    "input_dtype, output_dtype",
    [
        (torch.bfloat16, ttnn.bfloat8_b),
        (torch.bfloat16, ttnn.float32),
        (torch.float32, ttnn.bfloat16),
    ],
)
@pytest.mark.parametrize("use_welford", [True, False])
@pytest.mark.parametrize("fp32_dest_acc_en", [True, False])
def test_layer_norm_output_dtype(device, input_dtype, output_dtype, use_welford, fp32_dest_acc_en):
    """dtype sets the output data type on the interleaved path."""
    torch.manual_seed(0)
    h, w, eps = 640, 128, 1e-5
    torch_input = torch.rand((1, 1, h, w), dtype=input_dtype)
    torch_weight = torch.rand((w,), dtype=torch.bfloat16)
    torch_bias = torch.rand((w,), dtype=torch.bfloat16)
    torch_output = torch.nn.functional.layer_norm(
        torch_input.float(), normalized_shape=[w], weight=torch_weight.float(), bias=torch_bias.float(), eps=eps
    )

    input_tensor = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    weight = ttnn.from_torch(torch_weight, layout=ttnn.TILE_LAYOUT, device=device)
    bias = ttnn.from_torch(torch_bias, layout=ttnn.TILE_LAYOUT, device=device)
    output = ttnn.layer_norm(
        input_tensor,
        epsilon=eps,
        weight=weight,
        bias=bias,
        program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=use_welford),
        compute_kernel_config=ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32_dest_acc_en
        ),
        recip_tensor=create_recip_tensor(device, w, use_welford),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        dtype=output_dtype,
    )
    assert output.dtype == output_dtype
    atol = 0.1 if output_dtype == ttnn.bfloat8_b else 0.05
    assert_numeric_metrics(
        torch_output, ttnn.to_torch(output).float(), rtol=0.0, atol=atol, pcc_threshold=0.999, check_frobenius=False
    )


def test_layer_norm_output_dtype_rejects_row_major(device, expect_error):
    input_tensor = ttnn.from_torch(
        torch.rand((32, 64), dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "needs a TILE input"):
        ttnn.layer_norm(input_tensor, dtype=ttnn.float32)


def test_layer_norm_output_dtype_rejects_integer(device, expect_error):
    input_tensor = ttnn.from_torch(torch.rand((32, 64), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "Output dtype must be FLOAT32, BFLOAT16, BFLOAT8_B or an MX format"):
        ttnn.layer_norm(input_tensor, dtype=ttnn.uint32)


@run_for_wormhole_b0_or_blackhole()
@pytest.mark.parametrize(
    "shape, has_weight, has_bias, has_residual, offset",
    [
        ((1, 1, 64, 17), False, False, False, 0.0),
        ((1, 1, 64, 32), False, False, False, 0.0),
        ((1, 1, 128, 256), False, False, False, 1.5),
        ((1, 1, 128, 256), True, True, False, 1.5),
        ((1, 1, 128, 256), True, False, False, 0.0),
        ((1, 1, 128, 256), False, True, False, 0.0),
        ((1, 1, 128, 288), True, False, True, 1.5),
        ((1, 1, 128, 288), False, True, True, 1.5),
        ((1, 1, 128, 256), True, True, True, 50.0),
        ((1, 1, 64, 512), False, False, False, 100.0),
        ((1, 1, 64, 4096), False, False, False, 1.5),
        ((1, 1, 64, 4096), True, True, False, 1.5),
        ((1, 1, 64, 4096), True, True, True, 1.5),
        # Large DRAM shapes (compact + large-tensor paths)
        ((1, 1, 8192, 256), True, True, False, 1.5),
        ((1, 1, 256, 4096), True, True, True, 1.5),
    ],
)
def test_layer_norm_welford_true_fp32_accuracy(device, shape, has_weight, has_bias, has_residual, offset):
    """Interleaved FP32 Welford layernorm maintains full IEEE-754 FP32 accuracy (no TF32 truncation)."""
    torch.manual_seed(0)
    width = shape[-1]
    eps = 1e-5
    torch_input = torch.randn(shape, dtype=torch.float32) * 3.0 + offset
    ref_input = torch_input.double()

    torch_residual = None
    tt_residual = None
    if has_residual:
        torch_residual = torch.randn(shape, dtype=torch.float32) * 0.5
        ref_input = ref_input + torch_residual.double()
        tt_residual = ttnn.from_torch(torch_residual, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    ref_weight = None
    tt_weight = None
    if has_weight:
        torch_weight = torch.randn((width,), dtype=torch.float32) * 0.5 + 1.0
        ref_weight = torch_weight.double()
        tt_weight = ttnn.from_torch(torch_weight, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    ref_bias = None
    tt_bias = None
    if has_bias:
        torch_bias = torch.randn((width,), dtype=torch.float32) * 0.5
        ref_bias = torch_bias.double()
        tt_bias = ttnn.from_torch(torch_bias, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    expected = torch.nn.functional.layer_norm(
        ref_input,
        normalized_shape=[width],
        weight=ref_weight,
        bias=ref_bias,
        eps=eps,
    ).float()

    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    output = ttnn.layer_norm(
        tt_input,
        epsilon=eps,
        weight=tt_weight,
        bias=tt_bias,
        residual_input_tensor=tt_residual,
        program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True),
        compute_kernel_config=compute_kernel_config,
        recip_tensor=create_recip_tensor(device, width, True),
    )
    actual = ttnn.to_torch(output).float()
    rel_l2 = (torch.linalg.norm((actual - expected).double()) / torch.linalg.norm(expected.double())).item()
    max_abs = (actual - expected).abs().max().item()
    assert rel_l2 < 2e-6, f"shape={shape} offset={offset}: rel_l2={rel_l2:.3e} >= 2e-6 (max_abs={max_abs:.3e})"
    assert max_abs < 2e-5, f"shape={shape} offset={offset}: max_abs={max_abs:.3e} >= 2e-5 (rel_l2={rel_l2:.3e})"


@run_for_wormhole_b0_or_blackhole()
@pytest.mark.parametrize("shape", [(1, 1, 128, 256), (1, 1, 64, 8192)])
@pytest.mark.parametrize(
    "weight_dtype, bias_dtype",
    [
        (ttnn.float32, ttnn.bfloat16),
        (ttnn.bfloat16, ttnn.float32),
        (ttnn.bfloat16, ttnn.bfloat16),
        (ttnn.bfloat16, None),
        (None, ttnn.bfloat16),
    ],
)
def test_layer_norm_welford_true_fp32_mixed_affine_dtypes(device, shape, weight_dtype, bias_dtype):
    """FP32 input/output with BF16 gamma and/or beta takes the FPU affine fallback composed with pre-broadcast -mean."""
    torch.manual_seed(0)
    width = shape[-1]
    eps = 1e-5
    torch_input = torch.randn(shape, dtype=torch.float32) * 3.0 + 1.5
    ref_input = torch_input.double()

    ref_weight = None
    tt_weight = None
    if weight_dtype is not None:
        torch_weight = torch.randn((width,), dtype=torch.float32) * 0.5 + 1.0
        if weight_dtype == ttnn.bfloat16:
            torch_weight = torch_weight.to(torch.bfloat16)
        ref_weight = torch_weight.double()
        tt_weight = ttnn.from_torch(torch_weight, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    ref_bias = None
    tt_bias = None
    if bias_dtype is not None:
        torch_bias = torch.randn((width,), dtype=torch.float32) * 0.5
        if bias_dtype == ttnn.bfloat16:
            torch_bias = torch_bias.to(torch.bfloat16)
        ref_bias = torch_bias.double()
        tt_bias = ttnn.from_torch(torch_bias, dtype=bias_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    expected = torch.nn.functional.layer_norm(
        ref_input,
        normalized_shape=[width],
        weight=ref_weight,
        bias=ref_bias,
        eps=eps,
    ).float()

    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    output = ttnn.layer_norm(
        tt_input,
        epsilon=eps,
        weight=tt_weight,
        bias=tt_bias,
        program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True),
        compute_kernel_config=compute_kernel_config,
        recip_tensor=create_recip_tensor(device, width, True),
    )
    actual = ttnn.to_torch(output).float()
    assert torch.isfinite(actual).all(), f"shape={shape} ({weight_dtype}, {bias_dtype}): non-finite output"
    rel_l2 = (torch.linalg.norm((actual - expected).double()) / torch.linalg.norm(expected.double())).item()
    max_abs = (actual - expected).abs().max().item()
    # FPU affine fallback unpacks normalized FP32 values via SrcA (TF32/BF16 precision); verify clean composition with -mean in dfb_ex.
    assert rel_l2 < 3e-3, f"shape={shape} ({weight_dtype}, {bias_dtype}): rel_l2={rel_l2:.3e} >= 3e-3"
    assert max_abs < 3e-2, f"shape={shape} ({weight_dtype}, {bias_dtype}): max_abs={max_abs:.3e} >= 3e-2"


@run_for_wormhole_b0_or_blackhole()
def test_layer_norm_welford_true_fp32_program_cache_repeat(device):
    """Verify repeated calls hit the program cache on the large FP32 Welford path."""
    shape = (1, 1, 8192, 256)
    width = shape[-1]
    eps = 1e-5
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    recip_tensor = create_recip_tensor(device, width, True)

    cache_entries_after_first = None
    for seed in (10, 20):
        torch.manual_seed(seed)
        torch_input = torch.randn(shape, dtype=torch.float32) * 3.0 + 1.5
        torch_weight = torch.randn((width,), dtype=torch.float32) * 0.5 + 1.0
        torch_bias = torch.randn((width,), dtype=torch.float32) * 0.5
        expected = torch.nn.functional.layer_norm(
            torch_input.double(),
            normalized_shape=[width],
            weight=torch_weight.double(),
            bias=torch_bias.double(),
            eps=eps,
        ).float()

        tt_input = ttnn.from_torch(torch_input, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        tt_weight = ttnn.from_torch(torch_weight, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        tt_bias = ttnn.from_torch(torch_bias, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        output = ttnn.layer_norm(
            tt_input,
            epsilon=eps,
            weight=tt_weight,
            bias=tt_bias,
            program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True),
            compute_kernel_config=compute_kernel_config,
            recip_tensor=recip_tensor,
        )
        if cache_entries_after_first is None:
            cache_entries_after_first = device.num_program_cache_entries()
        else:
            assert device.num_program_cache_entries() == cache_entries_after_first
        actual = ttnn.to_torch(output).float()
        rel_l2 = (torch.linalg.norm((actual - expected).double()) / torch.linalg.norm(expected.double())).item()
        max_abs = (actual - expected).abs().max().item()
        assert rel_l2 < 2e-6, f"seed={seed}: rel_l2={rel_l2:.3e} >= 2e-6 (max_abs={max_abs:.3e})"
        assert max_abs < 2e-5, f"seed={seed}: max_abs={max_abs:.3e} >= 2e-5 (rel_l2={rel_l2:.3e})"
