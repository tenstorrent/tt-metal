# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""all_gather_matmul_async gathering into a block-sharded in0 for the 2D program config on a 4 chip Blackhole box.

Each device's slice lands in one column of in0 shards. Each call passes new tensors, so the calls after the first
are program-cache hits that must re-point the sharded in0 buffer.
"""
import pytest
import torch

import ttnn
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_pcc

TILE = 32
NUM_CALLS = 2


def _block_sharded(shape_hw, grid_x, grid_y):
    return ttnn.create_sharded_memory_config(
        shape=shape_hw,
        core_grid=ttnn.CoreGrid(y=grid_y, x=grid_x),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _program_config(grid_x, grid_y, M, K, N, in0_block_w):
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(grid_x, grid_y),
        in0_block_w=in0_block_w,
        out_subblock_h=1,
        out_subblock_w=N // TILE // grid_x,
        per_core_M=M // TILE // grid_y,
        per_core_N=N // TILE // grid_x,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=True,
    )


def _sem_cores(mesh_device):
    grid_size = mesh_device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1))})


def _to_device(mesh_device, t, mapper, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        t,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=memory_config,
        mesh_mapper=mapper,
    )


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("use_persistent_buffer", [False, True], ids=["no_persistent", "persistent"])
def test_all_gather_matmul_block_sharded_in0(mesh_device, use_persistent_buffer):
    torch.manual_seed(0)
    nd = mesh_device.get_num_devices()
    grid_x, grid_y = nd, 4
    # Two K blocks per shard and two tile rows per shard, so the reader extracts sub-blocks from its shard.
    M, K_local, N = 256, 256, 512
    K = K_local * nd
    in0_block_w = K_local // TILE // 2

    sem_crs = _sem_cores(mesh_device)
    ag_mem = _block_sharded((M // grid_y, K_local), grid_x, grid_y)
    replicate = ttnn.ReplicateTensorToMesh(mesh_device)
    calls = []
    for _ in range(NUM_CALLS):
        x = torch.randn(1, 1, M, K).bfloat16()
        w = torch.randn(1, 1, K, N).bfloat16()
        calls.append(
            {
                "x_torch": x,
                "x": _to_device(mesh_device, x, ttnn.ShardTensorToMesh(mesh_device, dim=3)),
                "w": _to_device(mesh_device, w, replicate),
                "ag_buf": _to_device(mesh_device, torch.zeros(1, 1, M, K), replicate, ag_mem)
                if use_persistent_buffer
                else None,
                "ag_sems": [ttnn.create_global_semaphore(mesh_device, sem_crs, 0) for _ in range(2)],
                "barrier_sem": ttnn.create_global_semaphore(mesh_device, sem_crs, 0),
                "ref": x.float() @ w.float(),
            }
        )

    pc = _program_config(grid_x, grid_y, M, K, N, in0_block_w)
    ckc = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True
    )

    outputs = []
    for call in calls:
        ag, mm = ttnn.experimental.all_gather_matmul_async(
            call["x"],
            call["w"],
            persistent_output_buffer=call["ag_buf"],
            dim=3,
            multi_device_global_semaphore=call["ag_sems"],
            all_gather_core_grid_offset=(0, grid_y),
            barrier_semaphore=call["barrier_sem"],
            num_links=1,
            memory_config_ag=ag_mem,
            topology=ttnn.Topology.Ring,
            subdevice_id=None,
            memory_config_mm=ttnn.DRAM_MEMORY_CONFIG,
            program_config=pc,
            compute_kernel_config=ckc,
        )
        ttnn.synchronize_device(mesh_device)
        outputs.append((ag, mm))

    for i, (call, (ag, mm)) in enumerate(zip(calls, outputs)):
        what = f"call {i} (cache {'miss' if i == 0 else 'hit'})"
        assert ag.memory_config().memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED
        for d, (ag_d, mm_d) in enumerate(zip(ttnn.get_device_tensors(ag), ttnn.get_device_tensors(mm))):
            passed, pcc = comp_pcc(call["x_torch"], ttnn.to_torch(ag_d), 1.0)
            assert passed, f"{what}, device {d}, all-gather output: {pcc}"
            passed, pcc = comp_pcc(call["ref"], ttnn.to_torch(mm_d).float(), 0.999)
            assert passed, f"{what}, device {d}, matmul output: {pcc}"


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
def test_all_gather_matmul_block_sharded_in0_shards_must_match_devices(mesh_device, expect_error):
    nd = mesh_device.get_num_devices()
    grid_x, grid_y = nd // 2, 2
    M, K_local, N = 64, 128, 256
    K = K_local * nd

    sem_crs = _sem_cores(mesh_device)
    x = _to_device(mesh_device, torch.randn(1, 1, M, K), ttnn.ShardTensorToMesh(mesh_device, dim=3))
    w = _to_device(mesh_device, torch.randn(1, 1, K, N), ttnn.ReplicateTensorToMesh(mesh_device))
    with expect_error(RuntimeError, "requires one shard per device along the gathered dim"):
        ttnn.experimental.all_gather_matmul_async(
            x,
            w,
            persistent_output_buffer=None,
            dim=3,
            multi_device_global_semaphore=[ttnn.create_global_semaphore(mesh_device, sem_crs, 0) for _ in range(2)],
            all_gather_core_grid_offset=(0, grid_y),
            num_links=1,
            memory_config_ag=_block_sharded((M // grid_y, K // grid_x), grid_x, grid_y),
            topology=ttnn.Topology.Ring,
            subdevice_id=None,
            memory_config_mm=ttnn.DRAM_MEMORY_CONFIG,
            program_config=_program_config(grid_x, grid_y, M, K, N, K // TILE // grid_x),
        )
