# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

import ttnn
from models.common.utility_functions import skip_with_llk_assert
from models.perf.device_perf_utils import run_device_perf_detailed

MARGIN = 0.015
USE_PERF_TEST_MODE = True


@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
def test_dram_group_norm_two_pass_vae(device):
    from models.demos.stable_diffusion_xl_base.tests.sdxl_group_norm import run_sdxl_vae_dram_group_norm

    run_sdxl_vae_dram_group_norm(device, (1, 256, 256, 256), perf_test_mode=USE_PERF_TEST_MODE)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
def test_block_sharded_group_norm_sdxl(device):
    from models.demos.stable_diffusion_xl_base.tests.sdxl_group_norm import run_sdxl_base_group_norm

    run_sdxl_base_group_norm(device, (1, 1920, 32, 32), use_welford=False, perf_test_mode=USE_PERF_TEST_MODE)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 47000}], indirect=True)
def test_block_sharded_group_norm_negative_mask_sdxl(device):
    from models.demos.stable_diffusion_xl_base.tests.sdxl_group_norm import run_sdxl_base_group_norm_negative_mask

    run_sdxl_base_group_norm_negative_mask(device, (1, 640, 128, 128), perf_test_mode=USE_PERF_TEST_MODE)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
def test_ff_matmul_with_gelu_sdxl(device):
    from models.demos.stable_diffusion_xl_base.tests.sdxl_matmul import run_sdxl_matmul

    run_sdxl_matmul(
        device,
        core_grid=ttnn.CoreGrid(y=8, x=5),
        M=1024,
        K=1280,
        N=5120,
        in0_block_w=4,
        out_subblock_h=1,
        out_subblock_w=8,
        per_core_M=4,
        per_core_N=32,
        has_gelu=True,
        perf_test_mode=USE_PERF_TEST_MODE,
    )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 2 * 16384}], indirect=True)
def test_conv2d_block_sharded_sdxl(device):
    from models.demos.stable_diffusion_xl_base.tests.sdxl_conv2d import run_sdxl_conv2d

    run_sdxl_conv2d(
        device,
        torch_tensor_map={},
        batch=1,
        input_channels=2560,
        output_channels=1280,
        input_height=32,
        input_width=32,
        weights_dtype=ttnn.bfloat8_b,
        output_dtype=ttnn.bfloat16,
        groups=1,
        kernel=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        dilation=(1, 1),
        shard_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        act_block_h_override=64,
        act_block_w_div=1,
        deallocate_activation=True,
        math_fidelity=ttnn.MathFidelity.HiFi2,
        fp32_accum=False,
        packer_l1_acc=True,
        act_db=True,
        w_db=True,
        perf_test_mode=USE_PERF_TEST_MODE,
    )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 27 * 1024}], indirect=True)
def test_conv2d_auto_sliced_vae(device):
    from models.demos.stable_diffusion_xl_base.tests.sdxl_conv2d import run_sdxl_conv2d_vae

    run_sdxl_conv2d_vae(
        device,
        torch_tensor_map={},
        batch=1,
        input_channels=512,
        output_channels=512,
        input_height=256,
        input_width=256,
        weights_dtype=ttnn.bfloat8_b,
        output_dtype=ttnn.bfloat16,
        groups=1,
        kernel=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        dilation=(1, 1),
        shard_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        deallocate_activation=False,
        slice_type=ttnn.Conv2dDRAMSliceWidth,
        num_slices=2,
        act_block_h_override=256,
        throttle=0,
        auto_slice=True,
        perf_test_mode=USE_PERF_TEST_MODE,
    )


@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@pytest.mark.models_device_performance_bare_metal
def test_dram_group_norm_vae_two_pass_performance():
    # Create a command that runs the specific test
    command = f'pytest "models/demos/stable_diffusion_xl_base/tests/test_sdxl_op_unit_test_perf.py::test_dram_group_norm_two_pass_vae" -v'
    subdir = f"dram_group_norm_vae_two_pass_perf"
    cols = ["DEVICE KERNEL"]
    # TODO(group_norm generated op): set to the generated op's device-operation name and re-baseline
    # expected_duration_ns below (current values were measured on the deleted native group_norm).
    op_name = "GroupNormDeviceOperation"

    # Run the performance test and get detailed results
    results = run_device_perf_detailed(
        command=command,
        subdir=subdir,
        cols=cols,
        op_name=op_name,
    )

    # Extract the device kernel duration result
    device_kernel_duration = results["DEVICE KERNEL"]["AVG"]

    expected_duration_ns = 1236000  # Wormhole two-pass VAE: ~1.236 ms, confirmed locally and in CI.

    # Log the performance result
    print(
        f"DRAM GroupNorm VAE two-pass Device Kernel Duration: {device_kernel_duration:.2f} ns (expected: {expected_duration_ns} ns)"
    )

    # Performance validation with 1.5% margin
    lower_bound = expected_duration_ns * (1 - MARGIN)
    upper_bound = expected_duration_ns * (1 + MARGIN)

    # Performance validation - assert if outside expected range
    assert (
        lower_bound <= device_kernel_duration <= upper_bound
    ), f"Performance outside expected range. Got {device_kernel_duration:.2f} ns, expected {expected_duration_ns} ± {MARGIN * 100}% ({lower_bound:.2f}-{upper_bound:.2f} ns)"


@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@pytest.mark.models_device_performance_bare_metal
def test_block_sharded_group_norm_sdxl_performance():
    # Create a command that runs the specific test
    command = f'pytest "models/demos/stable_diffusion_xl_base/tests/test_sdxl_op_unit_test_perf.py::test_block_sharded_group_norm_sdxl" -v'
    subdir = f"block_sharded_group_norm_sdxl_perf"
    cols = ["DEVICE KERNEL"]
    # TODO(group_norm generated op): set to the generated op's device-operation name and re-baseline
    # expected_duration_ns below (current values were measured on the deleted native group_norm).
    op_name = "GroupNormDeviceOperation"

    # Run the performance test and get detailed results
    results = run_device_perf_detailed(
        command=command,
        subdir=subdir,
        cols=cols,
        op_name=op_name,
    )

    # Extract the device kernel duration result
    device_kernel_duration = results["DEVICE KERNEL"]["AVG"]

    # #55698 (2026-09-25) migrated the GroupNorm kernels to eltwise_chain and set 68875 from its own measurement;
    # #56292, three hours later, removed the legacy rsqrt from the sharded kernel (modern routine, fewer SFPU
    # instructions per pass). Thirteen single-kernel readings since then span 67332-68004 ns, mean 67712.
    # #57652 added a write barrier before each VALID multicast (8 per op): five N150 readings 69887-70075 ns, mean 69986.
    expected_duration_ns = 70000

    # Log the performance result
    print(
        f"Block Sharded GroupNorm SDXL Device Kernel Duration: {device_kernel_duration:.2f} ns (expected: {expected_duration_ns} ns)"
    )

    # Performance validation with 1.5% margin
    lower_bound = expected_duration_ns * (1 - MARGIN)
    upper_bound = expected_duration_ns * (1 + MARGIN)

    # Performance validation - assert if outside expected range
    assert (
        lower_bound <= device_kernel_duration <= upper_bound
    ), f"Performance outside expected range. Got {device_kernel_duration:.2f} ns, expected {expected_duration_ns} ± {MARGIN * 100}% ({lower_bound:.2f}-{upper_bound:.2f} ns)"


@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@pytest.mark.models_device_performance_bare_metal
def test_block_sharded_group_norm_negative_mask_sdxl_performance():
    # Create a command that runs the specific test
    command = f'pytest "models/demos/stable_diffusion_xl_base/tests/test_sdxl_op_unit_test_perf.py::test_block_sharded_group_norm_negative_mask_sdxl" -v'
    subdir = f"block_sharded_group_norm_negative_mask_sdxl_perf"
    cols = ["DEVICE KERNEL"]
    # TODO(group_norm generated op): set to the generated op's device-operation name and re-baseline
    # expected_duration_ns below (current values were measured on the deleted native group_norm).
    op_name = "GroupNormDeviceOperation"

    # Run the performance test and get detailed results
    results = run_device_perf_detailed(
        command=command,
        subdir=subdir,
        cols=cols,
        op_name=op_name,
    )

    # Extract the device kernel duration result
    device_kernel_duration = results["DEVICE KERNEL"]["AVG"]

    expected_duration_ns = 460175  # Measured: ~460μs for GroupNorm SDXL negative mask

    # Log the performance result
    print(
        f"Block Sharded GroupNorm Negative Mask SDXL Device Kernel Duration: {device_kernel_duration:.2f} ns (expected: {expected_duration_ns} ns)"
    )

    # Performance validation with 1.5% margin
    lower_bound = expected_duration_ns * (1 - MARGIN)
    upper_bound = expected_duration_ns * (1 + MARGIN)

    # Performance validation - assert if outside expected range
    assert (
        lower_bound <= device_kernel_duration <= upper_bound
    ), f"Performance outside expected range. Got {device_kernel_duration:.2f} ns, expected {expected_duration_ns} ± {MARGIN * 100}% ({lower_bound:.2f}-{upper_bound:.2f} ns)"


@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@pytest.mark.models_device_performance_bare_metal
def test_ff_matmul_with_gelu_sdxl_performance():
    # Create a command that runs the specific test
    command = f'pytest "models/demos/stable_diffusion_xl_base/tests/test_sdxl_op_unit_test_perf.py::test_ff_matmul_with_gelu_sdxl" -v'
    subdir = f"ff_matmul_with_gelu_sdxl_perf"
    cols = ["DEVICE KERNEL"]
    op_name = "MatmulDeviceOperation"

    # Run the performance test and get detailed results
    results = run_device_perf_detailed(
        command=command,
        subdir=subdir,
        cols=cols,
        op_name=op_name,
    )

    # Extract the device kernel duration result
    device_kernel_duration = results["DEVICE KERNEL"]["AVG"]

    expected_duration_ns = 235541  # Measured: ~235.5μs for FF Matmul SDXL with GELU

    # Log the performance result
    print(
        f"FF Matmul SDXL (with GELU) Device Kernel Duration: {device_kernel_duration:.2f} ns (expected: {expected_duration_ns} ns)"
    )

    # Performance validation with 1.5% margin
    lower_bound = expected_duration_ns * (1 - MARGIN)
    upper_bound = expected_duration_ns * (1 + MARGIN)

    # Performance validation - assert if outside expected range
    assert (
        lower_bound <= device_kernel_duration <= upper_bound
    ), f"Performance outside expected range. Got {device_kernel_duration:.2f} ns, expected {expected_duration_ns} ± {MARGIN * 100}% ({lower_bound:.2f}-{upper_bound:.2f} ns)"


@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@pytest.mark.models_device_performance_bare_metal
def test_conv2d_block_sharded_sdxl_performance():
    # Create a command that runs the specific test
    command = f'pytest "models/demos/stable_diffusion_xl_base/tests/test_sdxl_op_unit_test_perf.py::test_conv2d_block_sharded_sdxl" -v'
    subdir = f"conv2d_block_sharded_sdxl_perf"
    cols = ["DEVICE KERNEL"]
    op_name = "Conv2dDeviceOperation"

    # Run the performance test and get detailed results
    results = run_device_perf_detailed(
        command=command,
        subdir=subdir,
        cols=cols,
        op_name=op_name,
    )

    # Extract the device kernel duration result
    device_kernel_duration = results["DEVICE KERNEL"]["AVG"]

    expected_duration_ns = 994294  # Measured: ~0.9943ms for Conv2D SDXL block sharded

    # Log the performance result
    print(
        f"Conv2D Block Sharded SDXL Device Kernel Duration: {device_kernel_duration:.2f} ns (expected: {expected_duration_ns} ns)"
    )

    # Performance validation with 1.5% margin
    lower_bound = expected_duration_ns * (1 - MARGIN)
    upper_bound = expected_duration_ns * (1 + MARGIN)

    # Performance validation - assert if outside expected range
    assert (
        lower_bound <= device_kernel_duration <= upper_bound
    ), f"Performance outside expected range. Got {device_kernel_duration:.2f} ns, expected {expected_duration_ns} ± {MARGIN * 100}% ({lower_bound:.2f}-{upper_bound:.2f} ns)"


@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@pytest.mark.models_device_performance_bare_metal
def test_conv2d_auto_sliced_vae_performance():
    # Create a command that runs the specific test
    command = f'pytest "models/demos/stable_diffusion_xl_base/tests/test_sdxl_op_unit_test_perf.py::test_conv2d_auto_sliced_vae" -v'
    subdir = f"conv2d_auto_sliced_vae_perf"
    cols = ["DEVICE KERNEL"]
    op_name = "Conv2dDeviceOperation"

    # Run the performance test and get detailed results
    results = run_device_perf_detailed(
        command=command,
        subdir=subdir,
        cols=cols,
        op_name=op_name,
    )

    # Extract the device kernel duration result
    device_kernel_duration = results["DEVICE KERNEL"]["AVG"]

    expected_duration_ns = 3135000  # Measured: ~3.135ms on main (avg of 3 runs)

    # Log the performance result
    print(
        f"Conv2D Auto Sliced VAE Device Kernel Duration: {device_kernel_duration:.2f} ns (expected: {expected_duration_ns} ns)"
    )

    # Performance validation with 1.5% margin
    lower_bound = expected_duration_ns * (1 - MARGIN)
    upper_bound = expected_duration_ns * (1 + MARGIN)

    # Performance validation - assert if outside expected range
    assert (
        lower_bound <= device_kernel_duration <= upper_bound
    ), f"Performance outside expected range. Got {device_kernel_duration:.2f} ns, expected {expected_duration_ns} ± {MARGIN * 100}% ({lower_bound:.2f}-{upper_bound:.2f} ns)"
