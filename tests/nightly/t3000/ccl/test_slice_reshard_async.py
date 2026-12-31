# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
import math
import os
from loguru import logger
import ttnn
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_equal, comp_pcc
from models.common.utility_functions import skip_for_blackhole, skip_for_wormhole_b0

from ttnn import ShardTensorToMesh, ConcatMeshToTensor


def run_slice_reshard_impl(
    mesh_device,
    num_devices,
    input_shape,
    dim,
    output_offset,
    output_shape,
    num_links,
    input_dtype,
    layout,
    mem_config_input,
    mem_config_output,
    enable_trace,
    slice_reshard_topology,
    num_iters,
    check_program_cache=False,
    expected_output_mem_config=None,
):
    torch.manual_seed(0)

    ##### Slice Reshard setup #####
    compute_grid_size = mesh_device.compute_with_storage_grid_size()
    ccl_sub_device_crs = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(compute_grid_size.x - 1, compute_grid_size.y - 1))}
    )
    worker_sub_device = ttnn.SubDevice(
        [
            ccl_sub_device_crs,
        ]
    )
    worker_sub_device_id = ttnn.SubDeviceId(0)
    sub_device_stall_group = [worker_sub_device_id]

    sub_device_manager = mesh_device.create_sub_device_manager([worker_sub_device], 0)
    mesh_device.load_sub_device_manager(sub_device_manager)
    mesh_device.set_sub_device_stall_group(sub_device_stall_group)

    # create global semaphore handles
    ccl_semaphore_handles = [ttnn.create_global_semaphore(mesh_device, ccl_sub_device_crs, 0) for _ in range(num_iters)]

    barrier_semaphore_handles = [
        ttnn.create_global_semaphore(mesh_device, ccl_sub_device_crs, 0) for _ in range(num_iters)
    ]

    ##### Slice Reshard input setup #####
    logger.info(f"Slice reshard input shape: {input_shape}")
    logger.info(f"Slice reshard dim: {dim}")

    input_tensor_mesh_list = []
    sr_output_tensor_goldens_list = []

    for i in range(num_iters):
        input_tensor = torch.rand(input_shape).bfloat16()
        input_tensor_sliced = input_tensor[output_offset : min(output_offset + output_shape, input_shape[dim]), :, :, :]
        pad_offset = input_tensor.ndim - 1 - dim
        pad_list = [0] * (pad_offset * 2)
        pad_list.extend([0, max(output_offset + output_shape - input_shape[dim], 0)])
        padding = tuple(pad_list)
        input_tensor_sliced = torch.nn.functional.pad(input_tensor_sliced, padding)
        sr_output_tensor_goldens_list.append(input_tensor_sliced)

        input_tensor_mesh = ttnn.from_torch(
            input_tensor,
            device=mesh_device,
            layout=layout,
            dtype=input_dtype,
            memory_config=mem_config_input,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=dim),
        )

        input_tensor_mesh_list.append(input_tensor_mesh)

    ##### Perform the TT ops #####
    tt_slice_reshard_out_tensor_list = []

    def run_op(i):
        tt_slice_reshard_out_tensor = ttnn.experimental.slice_reshard_async(
            input_tensor_mesh_list[i],
            dim=dim,
            output_dim_shape=output_shape,
            output_dim_offset=output_offset,
            cluster_axis=1,
            final_semaphore=ccl_semaphore_handles[i],
            barrier_semaphore=barrier_semaphore_handles[i],
            num_links=num_links,
            memory_config=mem_config_output,
            topology=slice_reshard_topology,
        )

        return tt_slice_reshard_out_tensor

    if enable_trace:
        # Compile the op
        tt_slice_reshard_out_tensor = run_op(0)
        ttnn.synchronize_device(mesh_device, sub_device_ids=sub_device_stall_group)
        logger.info(f"Done compiling Op")

        # Capture the trace
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        tt_slice_reshard_out_tensor = run_op(0)
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        ttnn.synchronize_device(mesh_device, sub_device_ids=sub_device_stall_group)
        logger.info(f"Done capturing trace")

        # Execute trace
        for i in range(num_iters):
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device, sub_device_ids=sub_device_stall_group)
            tt_slice_reshard_out_tensor_list.append(tt_slice_reshard_out_tensor)
        logger.info(f"Done executing trace")
    else:
        for i in range(num_iters):
            tt_slice_reshard_out_tensor = run_op(i)
            tt_slice_reshard_out_tensor_list.append(tt_slice_reshard_out_tensor)

            logger.info(f"Waiting for op")
            ttnn.synchronize_device(mesh_device, sub_device_ids=sub_device_stall_group)
            logger.info(f"Done op")

            # Every iteration uses its own (still alive) input tensor with different data and its own
            # final/barrier semaphores, so iterations after the first are cache hits that must patch
            # the input/output addresses and re-apply both semaphore addresses.
            if check_program_cache:
                if i == 0:
                    cache_entries_after_first = mesh_device.num_program_cache_entries()
                else:
                    assert (
                        mesh_device.num_program_cache_entries() == cache_entries_after_first
                    ), f"iteration {i} added a program cache entry: {mesh_device.num_program_cache_entries()} != {cache_entries_after_first}"

            logger.info(f"Done iteration {i}")

    for i in range(num_iters):
        tt_sr_out_tensor = tt_slice_reshard_out_tensor_list[i]
        torch_sr_out_tensor = sr_output_tensor_goldens_list[i if not enable_trace else 0]

        if expected_output_mem_config is not None:
            assert (
                tt_sr_out_tensor.memory_config() == expected_output_mem_config
            ), f"output mem_config {tt_sr_out_tensor.memory_config()} != requested {expected_output_mem_config}"

        tt_sr_out = ttnn.from_device(tt_sr_out_tensor)
        tt_sr_out = ttnn.to_torch(tt_sr_out, mesh_composer=ConcatMeshToTensor(mesh_device, dim=dim))
        eq, output = comp_pcc(tt_sr_out, torch_sr_out_tensor, 1)
        logger.info(f"{output}, iteration {i}")
        assert eq, f"{i} FAILED np: {output}"

    mesh_device.reset_sub_device_stall_group()
    mesh_device.clear_loaded_sub_device_manager()


@skip_for_blackhole("Requires wormhole_b0 to run")
@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
@pytest.mark.parametrize("num_links", [1], ids=["1link"])
@pytest.mark.parametrize(
    "num_devices, input_shape, dim, layout, input_dtype, output_offset, output_shape, enable_trace, num_iters",
    [
        (8, [96, 120, 212, 512], 0, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, 0, 88, False, 1),  # (1,8), check
        (8, [96, 120, 212, 512], 0, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, 2, 88, True, 10),  # (1,8), perf
        (4, [84, 120, 106, 512], 0, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, 2, 84, False, 1),  # (1,4), check
    ],
    ids=[
        "8mochi_vae_1_offset0-check",
        "8mochi_vae_1_offset2-perf",
        "4mochi_vae_1_offset2-check",
    ],
)
@pytest.mark.parametrize(
    "mem_config_input, mem_config_output",
    [
        (
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
        )
    ],
)
@pytest.mark.parametrize(
    "device_params, slice_reshard_topology",
    [
        ({"fabric_config": ttnn.FabricConfig.FABRIC_1D, "trace_region_size": 90112}, ttnn.Topology.Linear),
    ],
    indirect=["device_params"],
    ids=["fabric_linear"],
)
def test_slice_reshard_async(
    mesh_device,
    num_links,
    num_devices,
    input_shape,
    dim,
    layout,
    input_dtype,
    output_offset,
    output_shape,
    enable_trace,
    num_iters,
    mem_config_input,
    mem_config_output,
    slice_reshard_topology,
):
    submesh_device = mesh_device.create_submesh(ttnn.MeshShape([1, num_devices]))

    run_slice_reshard_impl(
        submesh_device,
        num_devices=num_devices,
        input_shape=input_shape,
        dim=dim,
        output_offset=output_offset,
        output_shape=output_shape,
        num_links=num_links,
        input_dtype=input_dtype,
        layout=layout,
        mem_config_input=mem_config_input,
        mem_config_output=mem_config_output,
        enable_trace=enable_trace,
        slice_reshard_topology=slice_reshard_topology,
        num_iters=num_iters,
    )


@skip_for_blackhole("Requires wormhole_b0 to run")
@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
@pytest.mark.parametrize("num_links", [1], ids=["1link"])
@pytest.mark.parametrize(
    "num_devices, input_shape, dim, layout, input_dtype, output_offset, output_shape",
    [
        (8, [96, 120, 212, 512], 0, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, 0, 88),
        (4, [84, 120, 106, 512], 0, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, 2, 84),
    ],
    ids=[
        "8mochi_vae_1_offset0",
        "4mochi_vae_1_offset2",
    ],
)
@pytest.mark.parametrize(
    "mem_config_input, mem_config_output",
    [
        (
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
        )
    ],
)
@pytest.mark.parametrize(
    "device_params, slice_reshard_topology",
    [
        ({"fabric_config": ttnn.FabricConfig.FABRIC_1D}, ttnn.Topology.Linear),
    ],
    indirect=["device_params"],
    ids=["fabric_linear"],
)
def test_slice_reshard_async_program_cache(
    mesh_device,
    num_links,
    num_devices,
    input_shape,
    dim,
    layout,
    input_dtype,
    output_offset,
    output_shape,
    mem_config_input,
    mem_config_output,
    slice_reshard_topology,
):
    submesh_device = mesh_device.create_submesh(ttnn.MeshShape([1, num_devices]))

    # All iterations run inside one run_slice_reshard_impl call: loading a sub-device manager clears the
    # program cache, so the cache-entry check must stay within a single manager lifetime.
    run_slice_reshard_impl(
        submesh_device,
        num_devices=num_devices,
        input_shape=input_shape,
        dim=dim,
        output_offset=output_offset,
        output_shape=output_shape,
        num_links=num_links,
        input_dtype=input_dtype,
        layout=layout,
        mem_config_input=mem_config_input,
        mem_config_output=mem_config_output,
        enable_trace=False,
        slice_reshard_topology=slice_reshard_topology,
        num_iters=3,
        check_program_cache=True,
    )


def _l1_shard(layout, grid_end, shard_shape):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid_end))})
    return ttnn.MemoryConfig(
        layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )


def _l1_nd_shard(shard_shape, grid_end):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid_end))})
    spec = ttnn.NdShardSpec(
        ttnn.Shape(shard_shape), grid, ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D
    )
    return ttnn.MemoryConfig(ttnn.BufferType.L1, spec)


# Per device output is [3, 1, 32, 64] = 96 row-major rows of 64; width/block/ND shards page per shard, height does not.
@skip_for_blackhole("Requires wormhole_b0 to run")
@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
@pytest.mark.parametrize("num_links", [1], ids=["1link"])
@pytest.mark.parametrize(
    "mem_config_output",
    [
        _l1_shard(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (1, 0), [96, 32]),
        _l1_shard(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (1, 1), [48, 32]),
        _l1_shard(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (1, 0), [48, 64]),
        _l1_nd_shard([3, 1, 16, 32], (1, 0)),
    ],
    ids=["width_sharded", "block_sharded", "height_sharded", "nd_sharded"],
)
@pytest.mark.parametrize(
    "device_params, slice_reshard_topology",
    [({"fabric_config": ttnn.FabricConfig.FABRIC_1D}, ttnn.Topology.Linear)],
    indirect=["device_params"],
    ids=["fabric_linear"],
)
def test_slice_reshard_async_sharded_output(mesh_device, num_links, mem_config_output, slice_reshard_topology):
    num_devices = 4
    submesh_device = mesh_device.create_submesh(ttnn.MeshShape([1, num_devices]))
    run_slice_reshard_impl(
        submesh_device,
        num_devices=num_devices,
        input_shape=[16, 1, 32, 64],
        dim=0,
        output_offset=1,
        output_shape=12,
        num_links=num_links,
        input_dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mem_config_input=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
        mem_config_output=mem_config_output,
        enable_trace=False,
        slice_reshard_topology=slice_reshard_topology,
        num_iters=3,
        check_program_cache=True,
        expected_output_mem_config=mem_config_output,
    )
