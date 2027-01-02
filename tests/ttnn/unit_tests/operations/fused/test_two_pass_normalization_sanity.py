# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Representative normalisation regressions; exhaustive matrices run in nightly/fused."""

import pytest
import ttnn

from tt_py_test_utils_common.utility_functions import run_for_wormhole_b0_or_blackhole
from tests.ttnn.nightly.unit_tests.operations.fused import (
    test_group_norm as nightly_group_norm,
    test_two_pass_group_norm as group_norm,
    test_two_pass_group_norm_dram as group_norm_dram,
    test_two_pass_layer_norm as layer_norm,
    test_two_pass_layer_norm_sharded as sharded_layer_norm,
)
from tests.ttnn.nightly.unit_tests.operations.fused.test_two_pass_layer_norm import enabled_program_cache
from tests.ttnn.unit_tests.operations.fused import test_group_norm_DRAM as group_norm_dram_unit


@pytest.fixture(autouse=True)
def native_group_norm(monkeypatch):
    """Runs ttnn.group_norm on the native op these tests cover; the new op is the default."""
    import warnings

    monkeypatch.setenv("TTNN_GROUP_NORM_IMPL", "native")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"ttnn\.(create_group_norm_input_negative_mask|dram_group_norm_params_from_torch|get_group_norm_cores_across_channel) is deprecated",
            category=FutureWarning,
        )
        yield


# fp32 Welford layer_norm trips the unp_A_dst_format LLK assert and hangs the device under
# TT_METAL_LLK_ASSERTS=1. These wrappers stay out of merge gate until #60764.


# Restore @pytest.mark.merge_gate once #60764 is fixed (fp32 Welford hang under TT_METAL_LLK_ASSERTS=1).
def test_two_pass_layer_norm_unrepresentative_anchor(device):
    layer_norm.test_layer_norm_welford_unrepresentative_anchor(device, 128, 0)


@pytest.mark.merge_gate
@pytest.mark.parametrize("has_residual", [False, True])
def test_two_pass_layer_norm_bf16_large_offset(device, has_residual):
    layer_norm.test_layer_norm_welford_large_offset(device, 256, has_residual)


# 16384 wide without a residual: the large-tensor Welford kernel.
def test_two_pass_layer_norm_bf16_large_tensor_offset(device):
    layer_norm.test_layer_norm_welford_large_offset(device, 16384, False)


# Restore @pytest.mark.merge_gate once #60764 is fixed (fp32 Welford hang under TT_METAL_LLK_ASSERTS=1).
@pytest.mark.parametrize("has_residual", [False, True])
def test_two_pass_layer_norm_fp32_finalizer(device, has_residual):
    layer_norm.test_layer_norm_welford_fp32_finalizer_large_offset(
        device, 32, 2880 if has_residual else 64, has_residual, has_residual, has_residual
    )


# Restore @pytest.mark.merge_gate once #60764 is fixed (fp32 Welford hang under TT_METAL_LLK_ASSERTS=1).
def test_two_pass_layer_norm_row_major_affine_repeated_rows(device):
    layer_norm.test_layer_norm_fp32_residual_with_row_major_affine(device, True, True, True)


# Restore @pytest.mark.merge_gate once #60764 is fixed (fp32 Welford hang under TT_METAL_LLK_ASSERTS=1).
@run_for_wormhole_b0_or_blackhole()
def test_two_pass_layer_norm_nonfinite_anchor(device, enabled_program_cache):
    layer_norm.test_layer_norm_fp32_residual_nonfinite_anchor_is_row_local(
        device, enabled_program_cache, 128, float("inf")
    )


# Restore @pytest.mark.merge_gate once #60764 is fixed (fp32 Welford hang under TT_METAL_LLK_ASSERTS=1).
def test_two_pass_layer_norm_bfp8_tile_stride(device):
    layer_norm.test_layer_norm_bfp8_compensated_subtraction_tile_stride(
        device, (1, 1, 37, 288), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT
    )


# Restore @pytest.mark.merge_gate once #60764 is fixed (fp32 Welford hang under TT_METAL_LLK_ASSERTS=1).
@pytest.mark.parametrize("two_stage", [False, True])
def test_two_pass_sharded_layer_norm_large_offset(device, two_stage):
    sharded_layer_norm.test_layer_norm_sharded_fp32_large_offset(device, 1_000_000.0, two_stage, True, True, True)


# Restore @pytest.mark.merge_gate once #60764 is fixed (fp32 Welford hang under TT_METAL_LLK_ASSERTS=1).
def test_two_pass_sharded_layer_norm_low_bits(device):
    sharded_layer_norm.test_layer_norm_sharded_fp32_preserves_centred_low_bits(device, 3, True)


# Restore @pytest.mark.merge_gate once #60764 is fixed (fp32 Welford hang under TT_METAL_LLK_ASSERTS=1).
@pytest.mark.parametrize("two_stage", [False, True])
def test_two_pass_sharded_layer_norm_beta_only(device, two_stage):
    sharded_layer_norm.test_sharded_norm_beta_only(device, ttnn.float32, "layer", True, True, two_stage)


@pytest.mark.merge_gate
@pytest.mark.parametrize("constant", [None, 1e38, 1e-37], ids=["offset", "overflow", "underflow"])
def test_two_pass_group_norm_fp32_large_offset(device, constant):
    group_norm.test_group_norm_sharded_fp32_large_offset(
        device, HW=256, grid_y=1, grid_x=1, num_groups=16, has_affine=True, constant=constant
    )


@pytest.mark.merge_gate
@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
@pytest.mark.parametrize(
    "dtype,layout,mask_dtype,has_weight",
    [
        (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat8_b, False),
        (ttnn.float32, ttnn.TILE_LAYOUT, ttnn.float32, True),
    ],
)
def test_two_pass_group_norm_affine_cache(device, enabled_program_cache, dtype, layout, mask_dtype, has_weight):
    group_norm.test_group_norm_sharded_optional_affine_program_cache(
        device, enabled_program_cache, 1, 128, 16, dtype, layout, mask_dtype, has_weight, True
    )


@pytest.mark.merge_gate
@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
def test_two_pass_group_norm_dram_large_offset(device):
    group_norm_dram.test_group_norm_fp32_large_offset_DRAM(
        device, N=1, C=64, HW=32, grid_y=1, grid_x=1, num_groups=2, has_affine=True, constant=None
    )


@pytest.mark.merge_gate
@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
def test_two_pass_group_norm_dirty_padding(device):
    group_norm_dram.test_group_norm_non_tile_aligned_dirty_padding_grids_DRAM(device, 2, 1, 3, ttnn.TILE_LAYOUT)


# The group-norm cases above run on one core, so they never reach the Welford receiver kernels or the
# cross-core statistics combine. These multi-core cases do.
@pytest.mark.merge_gate
def test_two_pass_group_norm_sharded_multicore_fp32_offset(device):
    nightly_group_norm.test_group_norm_sharded_two_pass_fp32_row_major_matches_tile(
        device, 100.0, 1, 1280, 16, 16, 32, 4, 8
    )


@pytest.mark.merge_gate
def test_two_pass_group_norm_dram_multicore_fp32(device):
    group_norm_dram_unit.test_group_norm_interleaved_all_config(
        device, 1, 128, 1, 512, 32, 2, 4, 4, ttnn.float32, ttnn.bfloat16, "two_pass"
    )


@pytest.mark.merge_gate
@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
def test_two_pass_group_norm_dram_multicore_streaming(device):
    group_norm_dram_unit.test_group_norm_DRAM(device, 1, 1152, 128, 128, 32, 2, 8, 4, "two_pass")


@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
@pytest.mark.parametrize("constant", [None, 1e38], ids=["offset", "overflow"])
def test_two_pass_group_norm_dram_multicore_large_offset(device, constant):
    # 8x8 with N=2: each batch spans 4 core rows, so the receivers run.
    group_norm_dram.test_group_norm_fp32_large_offset_DRAM(
        device, N=2, C=256, HW=1024, grid_y=8, grid_x=8, num_groups=32, has_affine=False, constant=constant
    )


@pytest.mark.parametrize("constant", [None, 1e38], ids=["offset", "overflow"])
def test_two_pass_group_norm_sharded_multicore_large_offset(device, constant):
    # 1x8 height-sharded: H*W is split across 8 cores, so the receivers run.
    group_norm.test_group_norm_sharded_fp32_large_offset(
        device, HW=1024, grid_y=1, grid_x=8, num_groups=16, has_affine=False, constant=constant
    )
