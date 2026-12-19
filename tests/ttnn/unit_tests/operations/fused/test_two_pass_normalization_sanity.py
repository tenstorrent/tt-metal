# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Representative normalisation regressions; exhaustive matrices run in nightly/fused."""

import pytest
import ttnn

from tt_py_test_utils_common.utility_functions import run_for_wormhole_b0_or_blackhole
from tests.ttnn.nightly.unit_tests.operations.fused import (
    test_two_pass_layer_norm as layer_norm,
    test_two_pass_layer_norm_sharded as sharded_layer_norm,
)
from tests.ttnn.nightly.unit_tests.operations.fused.test_two_pass_layer_norm import enabled_program_cache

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
