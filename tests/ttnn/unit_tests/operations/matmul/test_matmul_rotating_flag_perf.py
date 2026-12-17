# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Rotating Flag in0 multicast matmul timing fixtures; profile with scripts/run_safe_pytest.sh --profile.

Each case repeats the selected configuration of an existing correctness test WARMUP + INVOCATIONS times
and checks the last output with that test's numerical check:
- test_sharded_matmul_2d (nightly test_matmul2.py): in0 block-sharded, 8x5 grid, BF16, in0_block_w=1.
- test_matmul_2d_multiple_output_blocks_per_core (test_matmul.py): b=1, in0 sharded, out interleaved, no bias.
"""

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.matmul.test_matmul import find_max_subblock
from tests.ttnn.utils_for_testing import assert_numeric_metrics

WARMUP = 2
INVOCATIONS = 20


@pytest.mark.parametrize("out_sharded", [True, False], ids=["out_sharded", "out_unsharded"])
@pytest.mark.parametrize("K", [256, 512])
def test_sharded_matmul_2d_perf(device, out_sharded, K):
    M, N, grid_size = 1600, 1024, (8, 5)
    grid = device.compute_with_storage_grid_size()
    if grid_size[0] > grid.x or grid_size[1] > grid.y:
        pytest.skip(f"Need {grid_size} grid")
    torch.manual_seed(0)
    in0 = torch.randn([1, 1, M, K]).bfloat16().float()
    in1 = torch.randn([1, 1, K, N]).bfloat16().float()
    bias = torch.randn([1, 1, 1, N]).bfloat16().float()
    interleaved = ttnn.MemoryConfig(memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type=ttnn.BufferType.L1)
    sharded = ttnn.MemoryConfig(memory_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED, buffer_type=ttnn.BufferType.L1)
    in0_t = ttnn.from_torch(in0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=interleaved)
    in0_t = ttnn.interleaved_to_sharded(
        in0_t,
        grid_size,
        [M // grid_size[1], K // grid_size[0]],
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    in1_t = ttnn.from_torch(in1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=interleaved)
    bias_t = ttnn.from_torch(
        bias, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=interleaved
    )
    program_config = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=grid_size,
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=4,
        per_core_M=10,
        per_core_N=4,
        transpose_mcast=False,
        fused_activation=None,
    )
    for _ in range(WARMUP + INVOCATIONS):
        output_t = ttnn.linear(
            in0_t,
            in1_t,
            bias=bias_t,
            program_config=program_config,
            memory_config=sharded if out_sharded else interleaved,
            dtype=ttnn.bfloat16,
        )
    if out_sharded:
        output_t = ttnn.sharded_to_interleaved(output_t, interleaved)
    tt_out = ttnn.to_torch(output_t)
    assert_numeric_metrics(in0 @ in1 + bias, tt_out, check_allclose=False, check_frobenius=False, check_ulp=False)


@pytest.mark.parametrize("transpose_mcast", [True, False])
@pytest.mark.parametrize("num_out_block_h,num_out_block_w", [(1, 1), (1, 2), (2, 1), (2, 2)])
def test_matmul_2d_multiple_output_blocks_per_core_perf(device, transpose_mcast, num_out_block_h, num_out_block_w):
    m, k, n = 512, 512, 1024
    grid = device.compute_with_storage_grid_size()
    if grid.x < 8 or grid.y < 8:
        pytest.skip("device does not have 8x8 grid")
    grid_size = (8, 8)
    if transpose_mcast:
        in0_block_w, per_core_M, per_core_N = k // grid_size[1] // 32, m // grid_size[0] // 32, n // grid_size[1] // 32
    else:
        in0_block_w, per_core_M, per_core_N = k // grid_size[0] // 32, m // grid_size[1] // 32, n // grid_size[0] // 32
    out_block_h, out_block_w = per_core_M // num_out_block_h, per_core_N // num_out_block_w
    out_subblock_h, out_subblock_w, _ = find_max_subblock(out_block_h, out_block_w)
    torch.manual_seed(0)
    in0 = torch.randn([1, 1, m, k]).bfloat16()
    in1 = torch.randn([1, 1, k, n]).bfloat16()
    in0_memory_config = ttnn.create_sharded_memory_config(
        (1, 1, m, k),
        core_grid=ttnn.CoreGrid(y=grid_size[1], x=grid_size[0]),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.COL_MAJOR if transpose_mcast else ttnn.ShardOrientation.ROW_MAJOR,
    )
    in0_t = ttnn.from_torch(
        in0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in0_memory_config
    )
    in1_t = ttnn.from_torch(
        in1, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    program_config = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=grid_size,
        in0_block_w=in0_block_w,
        out_subblock_h=out_subblock_h,
        out_subblock_w=out_subblock_w,
        out_block_h=out_block_h,
        out_block_w=out_block_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        transpose_mcast=transpose_mcast,
        fused_activation=None,
        fuse_batch=True,
    )
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=True,
        fp32_dest_acc_en=False,
        packer_l1_acc=True,
    )
    for _ in range(WARMUP + INVOCATIONS):
        output_t = ttnn.matmul(
            in0_t,
            in1_t,
            program_config=program_config,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            compute_kernel_config=compute_kernel_config,
        )
    assert_numeric_metrics(
        in0 @ in1,
        ttnn.to_torch(output_t),
        atol=0.006 * k,
        rtol=6.782 * k,
        frobenius_threshold=0.001 * k,
        pcc_threshold=0.999,
        check_ulp=False,
    )
