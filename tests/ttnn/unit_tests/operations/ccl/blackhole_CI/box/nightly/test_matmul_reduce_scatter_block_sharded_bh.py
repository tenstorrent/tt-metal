# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""matmul_reduce_scatter_async with a block-sharded in0 on a 4 chip Blackhole box.

Each call passes new tensors, so the calls after the first are program-cache hits that must re-point the
sharded in0 buffer.
"""
import pytest
import torch

import ttnn
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_pcc

TILE = 32
NUM_CALLS = 2


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("transpose_mcast", [False, True], ids=["row_mcast", "transposed_mcast"])
def test_matmul_reduce_scatter_block_sharded_in0(mesh_device, transpose_mcast):
    torch.manual_seed(0)
    nd = mesh_device.get_num_devices()
    # A rectangular grid: with transpose_mcast, M runs along x and in0's K shards along y.
    grid_x, grid_y = 8, 4
    M, K_local, N = (256 if transpose_mcast else 128), 256, 512
    K = K_local * nd
    m_cores, n_cores = (grid_x, grid_y) if transpose_mcast else (grid_y, grid_x)
    per_core_M = M // TILE // m_cores
    per_core_N = N // TILE // n_cores
    in0_block_w = K_local // TILE // n_cores

    grid_size = mesh_device.compute_with_storage_grid_size()
    sem_crs = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1))}
    )
    in0_mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))}),
            [per_core_M * TILE, in0_block_w * TILE],
            ttnn.ShardOrientation.COL_MAJOR if transpose_mcast else ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )

    def to_device(t, mapper, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(
            t,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=memory_config,
            mesh_mapper=mapper,
        )

    replicate = ttnn.ReplicateTensorToMesh(mesh_device)
    calls = []
    for _ in range(NUM_CALLS):
        x = torch.randn(1, 1, M, K).bfloat16()
        w = torch.randn(1, 1, K, N).bfloat16()
        calls.append(
            {
                "x": to_device(x, ttnn.ShardTensorToMesh(mesh_device, dim=3), in0_mem),
                "w": to_device(w, ttnn.ShardTensorToMesh(mesh_device, dim=2)),
                "interm": to_device(torch.zeros(1, 1, M, N), replicate),
                "out_buf": to_device(torch.zeros(1, 1, M, N // nd), replicate),
                "rs_sems": [ttnn.create_global_semaphore(mesh_device, sem_crs, 0) for _ in range(3)],
                "barrier_sem": ttnn.create_global_semaphore(mesh_device, sem_crs, 0),
                "ref": x.float() @ w.float(),
            }
        )

    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(grid_x, grid_y),
        in0_block_w=in0_block_w,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        transpose_mcast=transpose_mcast,
        fused_activation=None,
        fuse_batch=True,
    )
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )

    outputs = []
    for call in calls:
        mm, rs = ttnn.experimental.matmul_reduce_scatter_async(
            call["x"],
            call["w"],
            persistent_intermediate_buffer=call["interm"],
            persistent_output_buffer=call["out_buf"],
            dim=3,
            multi_device_global_semaphore=call["rs_sems"],
            reduce_scatter_core_grid_offset=(0, grid_y),
            barrier_semaphore=call["barrier_sem"],
            num_links=1,
            memory_config_rs=ttnn.DRAM_MEMORY_CONFIG,
            topology=ttnn.Topology.Ring,
            subdevice_id=None,
            memory_config_mm=ttnn.DRAM_MEMORY_CONFIG,
            program_config=pc,
            compute_kernel_config=ckc,
        )
        ttnn.synchronize_device(mesh_device)
        outputs.append((mm, rs))

    for i, (call, (mm, rs)) in enumerate(zip(calls, outputs)):
        what = f"call {i} (cache {'miss' if i == 0 else 'hit'})"
        # Each chip's matmul output is its partial sum over its K shard; the partials add up to ref.
        partials = ttnn.to_torch(mm, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=3)).float()
        passed, pcc = comp_pcc(call["ref"], sum(torch.chunk(partials, nd, dim=3)), 0.999)
        assert passed, f"{what}, matmul output: {pcc}"
        out = ttnn.to_torch(rs, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=3)).float()
        passed, pcc = comp_pcc(call["ref"], out, 0.999)
        assert passed, f"{what}, reduce-scatter output: {pcc}"
