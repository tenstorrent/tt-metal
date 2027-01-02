# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from loguru import logger

import ttnn

from tests.ttnn.utils_for_testing import assert_numeric_metrics
from tt_py_test_utils_common.utility_functions import run_for_blackhole
from tests.ttnn.unit_tests.operations.fused.group_norm_test_utils import gn_mask_dtype, skip_if_grid_too_small

import tests.ttnn.unit_tests.operations.fused.test_group_norm as base
from tests.ttnn.nightly.unit_tests.operations.fused.utility_functions import ttnn_group_norm, ttnn_group_norm_in_place


@pytest.mark.parametrize("specify_grid", [True, False])
def test_group_norm_large_ex_external_cb(device, specify_grid):
    torch.manual_seed(0)
    shape = (1, 1, 1280 * 720, 256)  # [N, 1, H*W, C]
    num_groups = 32
    eps = 1e-5

    input_tensor = torch.randn(shape, dtype=torch.bfloat16)
    weight = torch.randn((shape[-1],), dtype=torch.bfloat16)
    bias = torch.randn((shape[-1],), dtype=torch.bfloat16)
    c = shape[-1]
    weight_4d = weight.reshape(1, 1, c // 32, 32)
    bias_4d = bias.reshape(1, 1, c // 32, 32)

    # GroupNorm golden: convert [N,1,H*W,C] -> [N,C,1,H*W], apply GN, convert back.
    input_tensor_nchw = input_tensor.permute(0, 3, 1, 2).float()
    golden = torch.nn.functional.group_norm(
        input_tensor_nchw, num_groups=num_groups, weight=weight.float(), bias=bias.float(), eps=eps
    ).permute(0, 2, 3, 1)

    input_tensor_tt = ttnn.from_torch(input_tensor, device=device, layout=ttnn.TILE_LAYOUT)
    w_tt = ttnn.from_torch(weight_4d, device=device, layout=ttnn.ROW_MAJOR_LAYOUT)
    b_tt = ttnn.from_torch(bias_4d, device=device, layout=ttnn.ROW_MAJOR_LAYOUT)

    grid_size = None
    if specify_grid:
        sharded_mem_config, grid_size = ttnn.determine_expected_group_norm_sharded_config_and_grid_size(
            device=device,
            num_channels=c,
            num_groups=num_groups,
            input_nhw=1280 * 720,
            is_height_sharded=False,
            is_row_major=False,
        )

    output_tensor_tt = ttnn_group_norm(
        input_tensor_tt,
        num_groups=num_groups,
        epsilon=eps,
        weight=w_tt,
        bias=b_tt,
        core_grid=grid_size,
        inplace=False,
        num_out_blocks=-1 if specify_grid else None,
    )
    output_tensor = ttnn.to_torch(output_tensor_tt)
    assert_numeric_metrics(
        golden,
        output_tensor,
        pcc_threshold=0.999,
        rtol=10.519,
        atol=0.322,
        frobenius_threshold=0.043,
    )


@pytest.mark.parametrize("specify_grid", [True, False])
def test_group_norm_sharded_ex_external_cb_gap(device, specify_grid):
    """Sharded analog of test_group_norm_large_ex_external_cb.

    Stresses cb_ex_external gap-byte zeroing on the sharded reader path
    (reader_mcast_sender_unary_sharded_gn_v2.cpp). cb_ex_external is sized as
    a single tile, into which each per-core slot writes only datum_size_bytes
    at a 16-byte pitch; the rest of the tile is read by the downstream
    reduce_tile sum and must be zero.

    Both gap-byte regions structurally exist in the reserved tile; this
    shape exercises both:
      (A) Intra-slot gap: bfloat16 input (datum_size_bytes == 2 < 16) means
          each per-slot remote-core read writes only 2 bytes into its
          16-byte slot, leaving 14 bytes per remote-core slot
          (slots 1..num_mcast_cores-1) not covered by the per-slot writes.
          Slot 0 is the local core's slot and is fully covered by the
          full-tile SELF read described below, so it does not contribute
          an intra-slot gap.
      (B) Trailing tile gap: with num_mcast_cores == grid.y == 4 the
          per-core slots occupy 4 * 16 == 64 bytes of the 2048-byte tile
          (bf16 single-tile size, which is what cb_ex_external currently
          uses because the host op hard-codes program_config.im_data_format
          to BFLOAT16 in groupnorm.cpp). The remaining 1984 bytes are also
          not covered by the per-slot writes. If im_data_format ever
          changes (e.g. to a wider intermediate dtype), single_tile_size
          and therefore the trailing-gap byte count change with it, so
          the specific 64-of-2048 numbers here are tied to today's
          hard-coded bf16 intermediate format. The test also forces
          use_welford=False because welford skips cb_ex_external entirely
          (see the matching guard in groupnorm_mcast_program_factory.cpp)
          and would not exercise this gap at all.

    The sharded reader currently relies on the documented packer-zeroing
    contract of `reduce<…, REDUCE_SCALAR>` (see reduce.h's reduce_init doc)
    to keep those gap bytes zero. The self read from cb_ex_partial is a
    full single_tile_size_bytes copy that uses cb_ex_partial's
    packer-zeroed non-result datums as a free zero-init for cb_ex_external.
    Each group runs two cb_ex_external aggregation passes, one for the
    partial mean (E[x]) and one for the partial variance, and this shape
    has multiple groups per core, so the producer cycles through the
    cb_ex_external SRAM region many times. Any breakage of that zeroing
    (e.g. switching the cb_ex_partial producer to a non-REDUCE_SCALAR pack
    without updating the reader) would corrupt the per-group mean/var
    reduction enough to fail the tight numeric tolerances below.
    """
    torch.manual_seed(0)

    grid_size = ttnn.CoreGrid(y=4, x=8)

    N, C, H, W, num_groups = 1, 1280, 16, 16, 32
    eps = 1e-5

    torch_input_tensor = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16)
    torch_bias = torch.rand((C,), dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.group_norm(
        torch_input_tensor, num_groups, weight=torch_weight, bias=torch_bias, eps=eps
    )
    torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)

    input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)
    input_tensor = ttnn.from_torch(
        input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    input_mask_tensor = ttnn.create_group_norm_input_mask(C, num_groups, grid_size.y, gn_mask_dtype())
    input_mask_tensor = ttnn.to_device(input_mask_tensor, device)

    gamma = ttnn.create_group_norm_weight_bias_rm(torch_weight, C, grid_size.y)
    beta = ttnn.create_group_norm_weight_bias_rm(torch_bias, C, grid_size.y)

    gamma_t = ttnn.from_torch(
        gamma,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    beta_t = ttnn.from_torch(
        beta,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # Block-shard input across grid: COL_MAJOR orientation puts cores in the
    # same column on the same channel slice, so the partial-sum reduction
    # (cb_ex_partial -> cb_ex_external) mcasts across grid_y == 4 cores.
    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_shape = N * H * W // grid_size.x, C // grid_size.y
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.COL_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    input_tensor = ttnn.to_memory_config(input_tensor, sharded_mem_config)

    # group_norm defaults to inplace=True here, which mutates the input; use the in-place
    # determinism wrapper so the two runs each get a fresh clone of the input.
    output_tensor = ttnn_group_norm_in_place(
        input_tensor,
        num_groups=num_groups,
        epsilon=eps,
        input_mask=input_mask_tensor,
        weight=gamma_t,
        bias=beta_t,
        memory_config=sharded_mem_config,
        core_grid=grid_size if specify_grid else None,
        use_welford=False,  # exercise the v2 reader (which has the cb_ex_external slot pattern); welford uses a different reader.
    )

    output_tensor = ttnn.to_memory_config(output_tensor, ttnn.L1_MEMORY_CONFIG)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.9999,
        rtol=0.04,
        atol=0.04,
        frobenius_threshold=0.01,
    )


# ---------------------------------------------------------------------------
# Nightly wrappers: run each unit-test shape with specify_grid=False so the
# auto-grid path is exercised without bloating the regular CI pipeline.
# All parametrize data is sourced from base.<CONST> / base.<func>() so
# nightly stays in sync when unit-test parameters change.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("N, C, H, W, num_groups", base.HEIGHT_SHARDED_SHAPES)
@pytest.mark.parametrize("use_welford", base.statistics_backend_values, ids=base.statistics_backend_ids)
@pytest.mark.parametrize("specify_grid", [False])
def test_group_norm_with_height_sharded(device, N, C, H, W, num_groups, use_welford, specify_grid):
    base.test_group_norm_with_height_sharded(device, N, C, H, W, num_groups, use_welford, specify_grid)


@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", base.BLOCK_SHARDED_V2_8X4_SHAPES)
@pytest.mark.parametrize("use_welford", base.statistics_backend_values, ids=base.statistics_backend_ids)
@pytest.mark.parametrize("specify_grid", [False])
def test_group_norm_with_block_sharded_v2_8x4_grid(device, N, C, H, W, num_groups, use_welford, specify_grid):
    base.test_group_norm_with_block_sharded_v2_8x4_grid(device, N, C, H, W, num_groups, use_welford, specify_grid)


@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", base.BLOCK_SHARDED_V2_8X8_SHAPES)
@pytest.mark.parametrize("use_welford", base.statistics_backend_values, ids=base.statistics_backend_ids)
@pytest.mark.parametrize("specify_grid", [False])
def test_group_norm_with_block_sharded_v2_8x8_grid(device, N, C, H, W, num_groups, use_welford, specify_grid):
    base.test_group_norm_with_block_sharded_v2_8x8_grid(device, N, C, H, W, num_groups, use_welford, specify_grid)


@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", base.BLOCK_SHARDED_V2_8X8_TILE_LAYOUT_SHAPES)
@pytest.mark.parametrize("use_welford", base.statistics_backend_values, ids=base.statistics_backend_ids)
@pytest.mark.parametrize("specify_grid", [False])
def test_group_norm_with_block_sharded_v2_8x8_grid_tile_layout(
    device, N, C, H, W, num_groups, use_welford, specify_grid
):
    base.test_group_norm_with_block_sharded_v2_8x8_grid_tile_layout(
        device, N, C, H, W, num_groups, use_welford, specify_grid
    )


@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("input_shape", base.generate_sdxl_test_inputs())
@pytest.mark.parametrize("use_welford", base.statistics_backend_values, ids=base.statistics_backend_ids)
@pytest.mark.parametrize("specify_grid", [False])
# Paramemeters need to stay consistent with usage in
# models/demos/stable_diffusion_xl_base/tests/test_sdxl_op_unit_test_perf.py::test_block_sharded_group_norm_sdxl_performance
def test_sdxl_base_group_norm(device, input_shape, use_welford, specify_grid):
    base.test_sdxl_base_group_norm(device, input_shape, use_welford, specify_grid)


@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("input_shape", base.generate_sdxl_test_inputs())
@pytest.mark.parametrize("use_welford", base.statistics_backend_values, ids=base.statistics_backend_ids)
@pytest.mark.parametrize("specify_grid", [False])
# Oppositive of previous test in terms of inplace, for full coverage purposes.
def test_sdxl_group_norm_reverse_inplace(device, input_shape, use_welford, specify_grid):
    base.test_sdxl_group_norm_reverse_inplace(device, input_shape, use_welford, specify_grid)


@pytest.mark.parametrize("input_shape", base.SDXL_BASE_GROUP_NORM_BH_SHAPES)
@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("specify_grid", [False])
@run_for_blackhole("blackhole specific tests")
def test_sdxl_base_group_norm_bh(device, input_shape, specify_grid):
    base.test_sdxl_base_group_norm_bh(device, input_shape, specify_grid)


@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE_SDXL_BG_N_MASK, indirect=True)
@pytest.mark.parametrize("input_shape", base.generate_sdxl_test_inputs_neg_mask())
@pytest.mark.parametrize("specify_grid", [False])
def test_sdxl_base_group_norm_negative_mask(device, input_shape, specify_grid):
    base.test_sdxl_base_group_norm_negative_mask(device, input_shape, specify_grid)


@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", base.COMPUTE_CONFIG_SHAPES)
@pytest.mark.parametrize("specify_grid", [False])
def test_group_norm_compute_config(device, N, C, H, W, num_groups, specify_grid):
    base.test_group_norm_compute_config(device, N, C, H, W, num_groups, specify_grid)


@pytest.mark.parametrize("N, C, H, W, num_groups, shard, eps, use_negative_mask", base.GROUP_NORM_OFT_PARAMS)
@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("specify_grid", [False])
@run_for_blackhole("blackhole specific tests")
def test_group_norm_oft(device, N, C, H, W, num_groups, shard, eps, use_negative_mask, specify_grid):
    base.test_group_norm_oft(device, N, C, H, W, num_groups, shard, eps, use_negative_mask, specify_grid)


@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", base.NO_INPUT_MASK_SHAPES)
@pytest.mark.parametrize("specify_grid", [False])
@pytest.mark.parametrize("use_welford", base.statistics_backend_values, ids=base.statistics_backend_ids)
def test_group_norm_no_input_mask(device, N, C, H, W, num_groups, use_welford, specify_grid):
    base.test_group_norm_no_input_mask(device, N, C, H, W, num_groups, use_welford, specify_grid)


_BLOCK_SHARDED_V2_8X8_NIGHTLY_ONLY = [
    s for s in base.BLOCK_SHARDED_V2_8X8_SHAPES if s not in base.BLOCK_SHARDED_V2_8X8_SANITY_SHAPES
]
_SDXL_NIGHTLY_ONLY = [s for s in base.generate_sdxl_test_inputs() if s not in base.SDXL_SANITY_INPUTS]
_SDXL_BH_NIGHTLY_ONLY = [
    s for s in base.SDXL_BASE_GROUP_NORM_BH_SHAPES if s not in base.SDXL_BASE_GROUP_NORM_BH_SANITY_SHAPES
]
_SDXL_NEG_MASK_NIGHTLY_ONLY = [
    s for s in base.generate_sdxl_test_inputs_neg_mask() if s not in base.SDXL_NEG_MASK_SANITY_INPUTS
]
_NO_INPUT_MASK_NIGHTLY_ONLY = [s for s in base.NO_INPUT_MASK_SHAPES if s not in base.NO_INPUT_MASK_SANITY_SHAPES]


@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", _BLOCK_SHARDED_V2_8X8_NIGHTLY_ONLY)
@pytest.mark.parametrize("use_welford", base.statistics_backend_values, ids=base.statistics_backend_ids)
@pytest.mark.parametrize("specify_grid", [True])
def test_group_norm_with_block_sharded_v2_8x8_grid_specified(device, N, C, H, W, num_groups, use_welford, specify_grid):
    base.test_group_norm_with_block_sharded_v2_8x8_grid(device, N, C, H, W, num_groups, use_welford, specify_grid)


@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("input_shape", _SDXL_NIGHTLY_ONLY)
@pytest.mark.parametrize("use_welford", base.statistics_backend_values, ids=base.statistics_backend_ids)
@pytest.mark.parametrize("specify_grid", [True])
def test_sdxl_base_group_norm_specified(device, input_shape, use_welford, specify_grid):
    base.test_sdxl_base_group_norm(device, input_shape, use_welford, specify_grid)


@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("input_shape", _SDXL_NIGHTLY_ONLY)
@pytest.mark.parametrize("use_welford", base.statistics_backend_values, ids=base.statistics_backend_ids)
@pytest.mark.parametrize("specify_grid", [True])
def test_sdxl_group_norm_reverse_inplace_specified(device, input_shape, use_welford, specify_grid):
    base.test_sdxl_group_norm_reverse_inplace(device, input_shape, use_welford, specify_grid)


@pytest.mark.parametrize("input_shape", _SDXL_BH_NIGHTLY_ONLY)
@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("specify_grid", [True])
@run_for_blackhole("blackhole specific tests")
def test_sdxl_base_group_norm_bh_specified(device, input_shape, specify_grid):
    base.test_sdxl_base_group_norm_bh(device, input_shape, specify_grid)


@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE_SDXL_BG_N_MASK, indirect=True)
@pytest.mark.parametrize("input_shape", _SDXL_NEG_MASK_NIGHTLY_ONLY)
@pytest.mark.parametrize("specify_grid", [True])
def test_sdxl_base_group_norm_negative_mask_specified(device, input_shape, specify_grid):
    base.test_sdxl_base_group_norm_negative_mask(device, input_shape, specify_grid)


@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", _NO_INPUT_MASK_NIGHTLY_ONLY)
@pytest.mark.parametrize("specify_grid", [True])
@pytest.mark.parametrize("use_welford", base.statistics_backend_values, ids=base.statistics_backend_ids)
def test_group_norm_no_input_mask_specified(device, N, C, H, W, num_groups, use_welford, specify_grid):
    base.test_group_norm_no_input_mask(device, N, C, H, W, num_groups, use_welford, specify_grid)


_GN_SHARDED_CASES_NIGHTLY_ONLY = [c for c in base.GN_SHARDED_CASES if c not in base.GN_SHARDED_SANITY_CASES]
_TILE_ALIGNED_GROUPS_PADDING_VALUES_NIGHTLY_ONLY = [
    v for v in base.TILE_ALIGNED_GROUPS_PADDING_VALUES if v not in base.TILE_ALIGNED_GROUPS_SANITY_PADDING_VALUES
]
_BF16_NEGATIVE_MASK_NIGHTLY_ONLY = [
    s for s in base.BF16_NEGATIVE_MASK_SHAPES if s not in base.BF16_NEGATIVE_MASK_SANITY_SHAPES
]


@pytest.mark.parametrize(
    "use_welford, layout, in_dtype, gb_dtype, N, C, H, W, num_groups, grid_y, grid_x",
    [(*config, *shape) for shape, config in _GN_SHARDED_CASES_NIGHTLY_ONLY],
    ids=[base._gn_sharded_case_id(shape, config) for shape, config in _GN_SHARDED_CASES_NIGHTLY_ONLY],
)
def test_group_norm_sharded_all_config(
    device, use_welford, layout, in_dtype, gb_dtype, N, C, H, W, num_groups, grid_y, grid_x
):
    base.test_group_norm_sharded_all_config(
        device, use_welford, layout, in_dtype, gb_dtype, N, C, H, W, num_groups, grid_y, grid_x
    )


@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("padding_value", _TILE_ALIGNED_GROUPS_PADDING_VALUES_NIGHTLY_ONLY)
@pytest.mark.parametrize("grid_x", [1, 2, 4])
@pytest.mark.parametrize("C, G, whole_tile_groups", base.TILE_ALIGNED_GROUP_CASES, ids=base.TILE_ALIGNED_GROUP_IDS)
@pytest.mark.parametrize("mask_mode", ["doubled", "single_set", "synthesized"])
def test_group_norm_sharded_dirty_padding_tile_aligned_groups(
    device, grid_x, C, G, whole_tile_groups, padding_value, mask_mode
):
    base.test_group_norm_sharded_dirty_padding_tile_aligned_groups(
        device, grid_x, C, G, whole_tile_groups, padding_value, mask_mode
    )


@pytest.mark.parametrize("device_params", base.DEVICE_PARAMS_L1_SMALL_SIZE_SDXL_BG_N_MASK, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", _BF16_NEGATIVE_MASK_NIGHTLY_ONLY)
def test_group_norm_bf16_negative_mask(device, N, C, H, W, num_groups):
    base.test_group_norm_bf16_negative_mask(device, N, C, H, W, num_groups)


@pytest.mark.parametrize("N, C, H, W, num_groups", base.DRAM_GRID_SIZE_SHAPES)
@pytest.mark.parametrize("specify_grid", [False])
def test_group_norm_dram_grid_size(device, N, C, H, W, num_groups, specify_grid):
    base.test_group_norm_dram_grid_size(device, N, C, H, W, num_groups, specify_grid)


@pytest.mark.parametrize("N, C, H, W, num_groups", base.OPTIONAL_WEIGHT_BIAS_SHAPES)
@pytest.mark.parametrize("use_welford", base.statistics_backend_values, ids=base.statistics_backend_ids)
@pytest.mark.parametrize(
    "has_weight, has_bias", base.OPTIONAL_WEIGHT_BIAS_AFFINE_PARAMS, ids=base.OPTIONAL_WEIGHT_BIAS_AFFINE_IDS
)
@pytest.mark.parametrize("specify_grid", [False])
def test_group_norm_optional_weight_bias(
    device, N, C, H, W, num_groups, use_welford, has_weight, has_bias, specify_grid
):
    base.test_group_norm_optional_weight_bias(
        device, N, C, H, W, num_groups, use_welford, has_weight, has_bias, specify_grid
    )


@pytest.mark.parametrize("N, C, H, W, num_groups, grid_y, grid_x", base.GN_SHARDED_SHAPES)
@pytest.mark.parametrize("offset", [0.0, 100.0], ids=["offset_0", "offset_100"])
def test_group_norm_sharded_two_pass_fp32_row_major_matches_tile(
    device, offset, N, C, H, W, num_groups, grid_y, grid_x
):
    torch.manual_seed(0)
    x = torch.rand((N, C, H, W), dtype=torch.float32) + offset
    w = torch.rand((C,), dtype=torch.float32)
    b = torch.rand((C,), dtype=torch.float32)
    ref = torch.nn.functional.group_norm(x.double(), num_groups, weight=w.double(), bias=b.double())
    ref = ref.permute(0, 2, 3, 1).reshape(N, 1, W * H, C)

    ck = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    grid = ttnn.CoreGrid(y=grid_y, x=grid_x)
    skip_if_grid_too_small(device, grid)
    mask = ttnn.to_device(ttnn.create_group_norm_input_mask(C, num_groups, grid.y, gn_mask_dtype()), device)
    gamma = ttnn.create_group_norm_weight_bias_rm(w, C, grid.y)
    beta = ttnn.create_group_norm_weight_bias_rm(b, C, grid.y)
    gt = ttnn.from_torch(
        gamma, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    bt = ttnn.from_torch(
        beta, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    shard_spec = ttnn.ShardSpec(shard_grid, (N * H * W // grid.x, C // grid.y), ttnn.ShardOrientation.COL_MAJOR)
    tensor_memory_layout = (
        ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED if grid.y == 1 else ttnn.types.TensorMemoryLayout.BLOCK_SHARDED
    )
    mem = ttnn.MemoryConfig(tensor_memory_layout, ttnn.types.BufferType.L1, shard_spec)

    def run(layout):
        xt = ttnn.from_torch(
            x.permute(0, 2, 3, 1).reshape(N, 1, W * H, C),
            dtype=ttnn.float32,
            layout=layout,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        xt = ttnn.to_memory_config(xt, mem)
        out = ttnn.group_norm(
            xt,
            num_groups=num_groups,
            input_mask=mask,
            weight=gt,
            bias=bt,
            memory_config=mem,
            core_grid=grid,
            dtype=ttnn.float32,
            compute_kernel_config=ck,
            use_welford=True,
            output_layout=ttnn.TILE_LAYOUT,
            inplace=False,
        )
        return ttnn.to_torch(ttnn.from_device(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG))).double()

    out_rm = run(ttnn.ROW_MAJOR_LAYOUT).reshape(ref.shape)
    out_tile = run(ttnn.TILE_LAYOUT).reshape(ref.shape)

    scale = ref.pow(2).mean().sqrt()
    err_rm = ((out_rm - ref).pow(2).mean().sqrt() / scale).item()
    err_tile = ((out_tile - ref).pow(2).mean().sqrt() / scale).item()
    logger.debug(f"relative RMS error: ROW_MAJOR input {err_rm:.3e}, TILE input {err_tile:.3e}")
    assert err_tile < 5e-3
    assert err_rm < 2 * err_tile + 1e-4, f"ROW_MAJOR input error {err_rm:.3e} vs TILE input {err_tile:.3e}"


# (N, C, H*W, num_groups, shard). Two cores side by side, so these run on the smallest Quasar grid too.
# "height": H*W split across the two cores. "block": channels split across x (ROW_MAJOR orientation),
# so the two cores exchange statistics for the same rows.
WELFORD_TWO_CORE_CASES = [
    # 24 channels per group: groups cross tile boundaries.
    pytest.param(1, 96, 256, 4, "height", id="height-C96-G4"),
    # One batch per core.
    pytest.param(2, 64, 64, 8, "height", id="height-N2-C64-G8"),
    # 48 channels per group, 96 channels per core: groups cross tile boundaries within each core.
    pytest.param(1, 192, 64, 4, "block", id="block-C192-G4"),
    pytest.param(2, 128, 64, 8, "block", id="block-N2-C128-G8"),
]


@pytest.mark.parametrize("N, C, HW, num_groups, shard", WELFORD_TWO_CORE_CASES)
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["row_major", "tile"])
# bf16_fp32_dest is the use_welford default, and the only bf16 case that runs the SFPU local statistics combine.
@pytest.mark.parametrize(
    "in_dtype, fp32_dest_acc_en",
    [(ttnn.bfloat16, False), (ttnn.bfloat16, True), (ttnn.float32, True)],
    ids=["bf16", "bf16_fp32_dest", "fp32"],
)
def test_group_norm_welford_two_core(device, N, C, HW, num_groups, shard, layout, in_dtype, fp32_dest_acc_en):
    grid = ttnn.CoreGrid(y=1, x=2)
    skip_if_grid_too_small(device, grid)
    torch.manual_seed(0)
    # A per-channel offset gives each group its own mean, so statistics mixed up between groups show.
    x = torch.randn(N, C, 1, HW) * 3 + torch.arange(C).float().view(1, C, 1, 1) * 0.1
    w = torch.rand(C) + 0.5
    b = torch.rand(C) - 0.5
    torch_dtype = torch.float32 if in_dtype == ttnn.float32 else torch.bfloat16
    x = x.to(torch_dtype).float()
    ref = torch.nn.functional.group_norm(x, num_groups, weight=w, bias=b).permute(0, 2, 3, 1).reshape(N, 1, HW, C)

    channel_cores = 2 if shard == "block" else 1
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    if shard == "block":
        shard_spec = ttnn.ShardSpec(shard_grid, (N * HW, C // 2), ttnn.ShardOrientation.ROW_MAJOR)
        mem_layout = ttnn.TensorMemoryLayout.BLOCK_SHARDED
    else:
        shard_spec = ttnn.ShardSpec(shard_grid, (N * HW // 2, C), ttnn.ShardOrientation.ROW_MAJOR)
        mem_layout = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    mem = ttnn.MemoryConfig(mem_layout, ttnn.BufferType.L1, shard_spec)

    xt = ttnn.from_torch(
        x.permute(0, 2, 3, 1).reshape(N, 1, HW, C), dtype=in_dtype, layout=layout, device=device, memory_config=mem
    )
    mask = ttnn.to_device(ttnn.create_group_norm_input_mask(C, num_groups, channel_cores, gn_mask_dtype()), device)
    gt = ttnn.from_torch(
        ttnn.create_group_norm_weight_bias_rm(w, C, channel_cores),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    bt = ttnn.from_torch(
        ttnn.create_group_norm_weight_bias_rm(b, C, channel_cores),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    ck = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_dest_acc_en,
        packer_l1_acc=False,
    )
    out = ttnn.group_norm(
        xt,
        num_groups=num_groups,
        input_mask=mask,
        weight=gt,
        bias=bt,
        memory_config=mem,
        core_grid=grid,
        compute_kernel_config=ck,
        use_welford=True,
        output_layout=layout,
        inplace=(layout == ttnn.ROW_MAJOR_LAYOUT),  # in-place needs sharded ROW_MAJOR
    )
    out = ttnn.to_torch(ttnn.from_device(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG))).float()
    out = out.reshape(ref.shape)

    # PCC ignores a constant scale or offset, so atol also bounds the absolute error. Each bound sits ~1.4x
    # above the worst value seen on WH and Quasar across these cases.
    if in_dtype == ttnn.float32:
        atol, frobenius_threshold = 0.035, 0.003
    elif fp32_dest_acc_en:
        atol, frobenius_threshold = 0.09, 0.015
    else:
        atol, frobenius_threshold = 0.18, 0.03
    assert_numeric_metrics(
        ref, out, pcc_threshold=0.9995, rtol=0.05, atol=atol, frobenius_threshold=frobenius_threshold
    )
