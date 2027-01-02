# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0


import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole
from tests.ttnn.utils_for_testing import assert_numeric_metrics

# Hardcoded grid from PREFETCHER_NOC1_OUTPUT_GRID adjusted to work on smaller grids like on an x2
GRID = [
    (1, 3),
    (2, 3),
    (1, 0),
    (2, 0),
    (1, 4),
    (2, 4),
    (1, 5),
    (2, 5),
    (5, 0),
    (6, 0),
    (5, 3),
    (6, 3),
    (5, 1),
    (6, 1),
    (5, 7),
    (6, 7),
    (5, 6),
    (6, 6),
    (5, 2),
    (6, 2),
    (5, 4),
    (6, 4),
    (5, 5),
    (6, 5),
]


def run_matmul_1d_dram_sharded(device, in1_dtype, per_core_N, num_iters=1, grid=GRID):
    """
    Minimal matmul 1D test with all configs hardcoded from debugger output.
    """
    N = len(grid) * per_core_N * 32
    # Core range set for in0 and output
    core_range_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in grid])

    # in0 sharded in L1: shape={32, 64}
    in0_sharded_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_range_set, [32, 64], ttnn.ShardOrientation.ROW_MAJOR),
    )

    # in1 sharded in DRAM: grid={(x=0,y=0)-(x=11,y=0)}, shape={1280, N / 12}
    in1_shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 0))})
    in1_sharded_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(in1_shard_grid, [1280, N // 12], ttnn.ShardOrientation.ROW_MAJOR),
    )

    # Output sharded in L1 (same grid as in0)
    output_sharded_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_range_set, [32, per_core_N * 32], ttnn.ShardOrientation.ROW_MAJOR),
    )

    # Program config for ring matmul
    program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(6, 4),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=per_core_N if per_core_N <= 5 else 4,
        per_core_M=1,
        per_core_N=per_core_N,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=False,
        gather_in0=True,
        hop_cores=ttnn.CoreRangeSet([]),
        untilize_out=False,
    )

    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=True,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
        dst_full_sync_en=True,
    )

    # Create test data
    torch.manual_seed(0)
    in0_original = torch.randn([1, 1, 32, 1280], dtype=torch.bfloat16)
    in1_original = torch.randn([1, 1, 1280, N], dtype=torch.bfloat16)

    # Multiple iterations to test with program cache
    for _ in range(3):
        in0 = in0_original[0, 0].unsqueeze(0).unsqueeze(0)
        in1 = in1_original[0, 0].unsqueeze(0).unsqueeze(0)

        # --- Ring matmul ---
        in0_t = ttnn.from_torch(
            in0,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=in0_sharded_mem_config,
        )
        in1_t = ttnn.from_torch(
            in1,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            dtype=in1_dtype,
            memory_config=in1_sharded_mem_config,
        )

        for _ in range(num_iters):
            ring_output_t = ttnn.matmul(
                in0_t,
                in1_t,
                program_config=program_config,
                memory_config=output_sharded_mem_config,
                compute_kernel_config=compute_kernel_config,
                dtype=ttnn.bfloat16,
            )
        ring_out = ttnn.to_torch(ring_output_t)

        # --- Create input for plain matmul (like test_matmul.py). ---
        # --- Only creating input is needed to trigger failure. ---
        in0_plain = ttnn.from_torch(
            in0,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        in1_plain = ttnn.from_torch(
            in1,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat8_b,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # --- Torch reference ---
        torch_out = in0 @ in1.to(torch.bfloat16)

        # --- Numeric comparisons ---
        assert_numeric_metrics(
            torch_out,
            ring_out,
            atol=0.1868 * 1280,
            rtol=2.125 * 1280,
            frobenius_threshold=0.02,
            pcc_threshold=0.999,
        )


@pytest.mark.skipif(is_blackhole(), reason="Test suite for WH only")
@pytest.mark.parametrize(
    "device_params",
    [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL}],
    indirect=True,
)
# per_core_N=8 in bfloat16 is a 16 KiB in1 block row: two full 8 KiB pages and no partial one
@pytest.mark.parametrize("in1_dtype, per_core_N", [(ttnn.bfloat8_b, 5), (ttnn.bfloat16, 8)])
def test_multi_core_matmul_1d_wh_minimal(device, in1_dtype, per_core_N, function_level_defaults):
    run_matmul_1d_dram_sharded(device, in1_dtype, per_core_N)


@pytest.mark.skipif(is_blackhole(), reason="Test suite for WH only")
@pytest.mark.parametrize(
    "device_params",
    [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL}],
    indirect=True,
)
def test_multi_core_matmul_1d_wh_bank_overload_rejected(device, function_level_defaults):
    # Four cores in row 3 of the first column all read DRAM bank 0, which serves two
    grid = [core for core in GRID if core[1] != 7] + [(0, 3), (3, 3)]
    with pytest.raises(RuntimeError, match="reads DRAM bank 0 at offset"):
        run_matmul_1d_dram_sharded(device, ttnn.bfloat8_b, 5, grid=grid)


@pytest.mark.skipif(is_blackhole(), reason="Test suite for WH only")
@pytest.mark.parametrize(
    "device_params",
    [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL}],
    indirect=True,
)
def test_multi_core_matmul_1d_wh_bank_offset_clash_rejected(device, function_level_defaults):
    # (0, 3) and (2, 3) both have even x, so both read DRAM bank 0 at offset 1
    grid = [(0, 3) if core == (1, 3) else core for core in GRID]
    with pytest.raises(RuntimeError, match="reads DRAM bank 0 at offset 1"):
        run_matmul_1d_dram_sharded(device, ttnn.bfloat8_b, 5, grid=grid)
