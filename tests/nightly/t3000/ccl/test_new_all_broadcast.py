# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
from loguru import logger
import ttnn
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_equal, comp_pcc
from tests.tests_common.cache_entries_counter import CacheEntriesCounter


def run_with_trace(
    mesh_device,
    all_broadcast_topology,
    input_tensor_mesh,
    num_links,
    output_mem_config,
    num_iter=20,
    cluster_axis=None,
    subdevice_id=None,
):
    # Compile Run
    logger.info("Compiling model")
    tt_out_tensor = ttnn.all_broadcast(
        input_tensor_mesh,
        num_links=num_links,
        cluster_axis=cluster_axis,
        memory_config=output_mem_config,
        topology=all_broadcast_topology,
        subdevice_id=subdevice_id,
    )
    ttnn.synchronize_device(mesh_device)

    # Capture trace
    logger.info("Capturing trace")
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    for i in range(num_iter):
        tt_out_tensor = ttnn.all_broadcast(
            input_tensor_mesh,
            num_links=num_links,
            cluster_axis=cluster_axis,
            memory_config=output_mem_config,
            topology=all_broadcast_topology,
            subdevice_id=subdevice_id,
        )
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    ttnn.synchronize_device(mesh_device)

    # Run the op
    logger.info("Starting Trace perf test...")
    ttnn.execute_trace(mesh_device, trace_id, blocking=False)
    ttnn.release_trace(mesh_device, trace_id)
    ttnn.synchronize_device(mesh_device)

    return tt_out_tensor


def run_all_broadcast_impl(
    mesh_device,
    num_devices,
    output_shape,
    num_links,
    input_dtype,
    layout,
    function_level_defaults,
    all_broadcast_topology,
    num_iters=1,
    trace_mode=False,
    rand_tensor=True,
    mem_config=None,
    output_mem_config=None,
    input_shard_shape=None,
    input_shard_grid=None,
    output_shard_shape=None,
    output_shard_grid=None,
    tensor_mem_layout=None,
    cluster_axis=None,
    mesh_mapper_config=None,
    use_l1_small_for_semaphores=False,
):
    use_sub_devices = False
    if mesh_mapper_config is None:
        mesh_mapper_config = ttnn.MeshMapperConfig(
            [ttnn.PlacementReplicate(), ttnn.PlacementShard(-1)], ttnn.MeshShape(1, num_devices)
        )
    if num_iters < 1:
        pytest.fail("num_iters must be >= 1")

    mesh_device.cache_entries_counter = CacheEntriesCounter(mesh_device)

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
    if use_sub_devices:
        sub_device_manager = mesh_device.create_sub_device_manager([worker_sub_device], 0)
        mesh_device.load_sub_device_manager(sub_device_manager)
    mesh_device.set_sub_device_stall_group(sub_device_stall_group)

    logger.info(f"Output shape: {output_shape}")
    logger.info(f"input_shard_shape: {input_shard_shape}")
    logger.info(f"input_shard_grid: {input_shard_grid}")

    ### For sharded all broadcast only
    if bool(input_shard_shape) != bool(input_shard_grid) and bool(tensor_mem_layout) != bool(input_shard_grid):
        pytest.fail(
            "Both input_shard_shape, shard_grid, and tensor_mem_layout must be provided together or all must be None"
        )
    if input_shard_shape and input_shard_grid:
        input_shard_spec = ttnn.ShardSpec(
            input_shard_grid,
            input_shard_shape,
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        input_mem_config = ttnn.MemoryConfig(
            tensor_mem_layout, buffer_type=ttnn.BufferType.L1, shard_spec=input_shard_spec
        )
        if output_shard_shape is None:
            assert (
                output_shard_grid is None
            ), "output_shard_grid must not be provided if output_shard_shape is not provided"
            output_shard_shape = input_shard_shape
            output_shard_spec = ttnn.ShardSpec(
                input_shard_grid,
                output_shard_shape,
                ttnn.ShardOrientation.ROW_MAJOR,
            )
            output_mem_config = ttnn.MemoryConfig(
                tensor_mem_layout, buffer_type=ttnn.BufferType.L1, shard_spec=output_shard_spec
            )
        else:
            assert output_shard_grid is not None, "output_shard_grid must be provided if output_shard_shape is provided"
            output_shard_spec = ttnn.ShardSpec(
                output_shard_grid,
                output_shard_shape,
                ttnn.ShardOrientation.ROW_MAJOR,
            )
            output_mem_config = ttnn.MemoryConfig(
                tensor_mem_layout, buffer_type=ttnn.BufferType.L1, shard_spec=output_shard_spec
            )
    else:
        assert mem_config is not None
        input_mem_config = mem_config
        if output_mem_config is None:
            output_mem_config = input_mem_config
    ###

    input_tensor_mesh_list = []
    output_tensor_goldens_list = []

    for i in range(num_iters):
        output_tensors = []
        for k in range(num_devices):
            if input_dtype in (ttnn.uint32, ttnn.int32):
                # Integer rows are checked exactly; keep values below 2**31 so they survive the int32 round trip.
                output_tensor = torch.randint(0, 2**31 - 1, output_shape, dtype=torch.int32)
            elif rand_tensor:
                output_tensor = torch.rand(output_shape).bfloat16()
            else:
                output_tensor = torch.zeros(output_shape)
                row_id = 1
                # Fix indices for tensors with ranks 2 or 3
                for w in range(output_shape[0]):
                    for z in range(output_shape[1]):
                        for y in range(0, output_shape[2], 32):
                            for x in range(0, output_shape[3], 32):
                                output_tensor[w, z, y, :] = row_id
                                row_id += 1
            output_tensors.append(output_tensor)

        output_tensor_goldens_list.append(output_tensors)
        temp_output_tensor = torch.cat(output_tensors, -1)

        input_tensor_mesh = ttnn.from_torch(
            temp_output_tensor,
            device=mesh_device,
            layout=layout,
            dtype=input_dtype,
            memory_config=input_mem_config,
            mesh_mapper=ttnn.create_mesh_mapper(
                mesh_device,
                mesh_mapper_config,
            ),
        )

        input_tensor_mesh_list.append(input_tensor_mesh)

    tt_out_tensor_list = []
    with mesh_device.cache_entries_counter.measure():
        if trace_mode:
            tt_out_tensor = run_with_trace(
                mesh_device,
                all_broadcast_topology,
                input_tensor_mesh_list[0],
                num_links,
                output_mem_config,
                cluster_axis=cluster_axis,
                num_iter=num_iters,
                subdevice_id=worker_sub_device_id,
            )
            tt_out_tensor_list.append(tt_out_tensor)
        else:
            for i in range(num_iters):
                tt_out_tensors = ttnn.all_broadcast(
                    input_tensor_mesh_list[i],
                    num_links=num_links,
                    memory_config=output_mem_config,
                    cluster_axis=cluster_axis,
                    topology=all_broadcast_topology,
                    subdevice_id=worker_sub_device_id,
                    use_l1_small_for_semaphores=use_l1_small_for_semaphores,
                )
                tt_out_tensor_list.append(tt_out_tensors)

            logger.info(f"Waiting for op")
            ttnn.synchronize_device(mesh_device, sub_device_ids=sub_device_stall_group)
            logger.info(f"Done op")

    passed = True
    for tensor_index in range(len(tt_out_tensor_list)):
        tt_out_tensors = tt_out_tensor_list[tensor_index]
        output_tensors = output_tensor_goldens_list[tensor_index]
        for k in range(num_devices):
            output_tensor = output_tensors[k]
            for i, t in enumerate(ttnn.get_device_tensors(tt_out_tensors[k])):
                tt_output_tensor = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=-1))
                logger.info(f"Checking for device {t.device().id()}")
                if input_dtype in (ttnn.bfloat16, ttnn.uint32, ttnn.int32):
                    eq, output = comp_equal(tt_output_tensor, output_tensor)
                else:
                    eq, output = comp_pcc(tt_output_tensor, output_tensor)
                if not eq:
                    logger.error(f"output mismatch for tensor {i}")
                    passed = False
                    assert eq, f"{i} FAILED: {output}"
    # Every iteration uses a different input and output buffer, so one entry means that
    # calls 2..num_iters hit the cache and still produced the right outputs (checked above).
    assert (
        mesh_device.cache_entries_counter.total == 1
    ), f"Expected 1 program cache entry over {num_iters} iterations, got {mesh_device.cache_entries_counter.total}"
    if use_l1_small_for_semaphores:
        l1_small_buffers = [
            buf for buf in ttnn._ttnn.reports.get_buffers(mesh_device) if buf.buffer_type == ttnn.BufferType.L1_SMALL
        ]
        assert l1_small_buffers, "use_l1_small_for_semaphores=True but no L1_SMALL buffer is allocated"
    mesh_device.reset_sub_device_stall_group()
    if use_sub_devices:
        mesh_device.clear_loaded_sub_device_manager()
    if not passed:
        assert eq, f"{i} FAILED: {output}"


# Enumerate the post-commit cases explicitly
# Testing diverse combinations of layout, dtype, and memory config to maintain coverage while reducing test time.
# Not all permutations are tested; only representative cases are chosen to balance coverage and runtime.
@pytest.mark.parametrize(
    "num_devices, num_links, output_shape, layout, input_dtype, mem_config",
    [
        (2, 1, [2, 30], ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM)),
        (2, 1, [3, 121, 2042], ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1)),
        (4, 1, [1, 1, 32, 1024], ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM)),
        (4, 1, [2, 64, 512], ttnn.TILE_LAYOUT, ttnn.bfloat8_b, ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1)),
        (8, 1, [256, 3328], ttnn.TILE_LAYOUT, ttnn.bfloat8_b, ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM)),
        (4, 1, [1, 69, 4000], ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1)),
        (8, 1, [10, 8320], ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM)),
        (
            2,
            1,
            [11, 10, 32784],
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.bfloat16,
            ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1),
        ),
        (
            4,
            1,
            [1, 2, 16300],
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.bfloat16,
            ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM),
        ),
        (4, 1, [2, 2, 2, 16, 16], ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1)),
        (
            4,
            1,
            [1, 16, 1, 16, 512],
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.bfloat16,
            ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1),
        ),
        # Non-bf16 row-major row longer than the fabric max payload (5120 B > 4352 B): the row is split
        # across packets, and each packet must still leave room for its header in the router slot.
        (
            8,
            1,
            [1, 1, 1, 1280],
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.uint32,
            ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM),
        ),
    ],
)
@pytest.mark.parametrize("num_iters", [3])
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
def test_all_broadcast(
    mesh_device,
    # pcie_mesh_device,
    num_devices,
    num_links,
    output_shape,
    layout,
    input_dtype,
    mem_config,
    num_iters,
    function_level_defaults,
):
    run_all_broadcast_impl(
        mesh_device,
        num_devices,
        output_shape,
        num_links,
        input_dtype,
        layout,
        function_level_defaults,
        all_broadcast_topology=ttnn.Topology.Linear,
        num_iters=num_iters,
        rand_tensor=True,
        mem_config=mem_config,
    )


@pytest.mark.parametrize(
    "num_devices, num_links, output_shape, layout, input_dtype",
    [
        (8, 1, [1, 1, 32, 1024], ttnn.TILE_LAYOUT, ttnn.bfloat16),
        (8, 1, [10, 8320], ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16),
    ],
)
@pytest.mark.parametrize("num_iters", [3])
@pytest.mark.parametrize(
    "device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "l1_small_size": 512}], indirect=True
)
@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
def test_all_broadcast_l1_small_semaphores(
    mesh_device,
    num_devices,
    num_links,
    output_shape,
    layout,
    input_dtype,
    num_iters,
    function_level_defaults,
):
    run_all_broadcast_impl(
        mesh_device,
        num_devices,
        output_shape,
        num_links,
        input_dtype,
        layout,
        function_level_defaults,
        all_broadcast_topology=ttnn.Topology.Linear,
        num_iters=num_iters,
        rand_tensor=True,
        mem_config=ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM),
        use_l1_small_for_semaphores=True,
    )


# Enumerate the post-commit cases explicitly
@pytest.mark.parametrize(
    "num_devices, num_links, output_shape, layout, input_dtype",
    [
        (4, 1, [256, 3328], ttnn.TILE_LAYOUT, ttnn.bfloat8_b),
        (2, 1, [1, 69, 4000], ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16),
    ],
)
@pytest.mark.parametrize(
    "mem_config",
    [
        ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1),
    ],
)
@pytest.mark.parametrize("num_iters", [3])
@pytest.mark.parametrize(
    "device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "trace_region_size": 10000}], indirect=True
)
@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
def test_all_broadcast_trace(
    mesh_device,
    # pcie_mesh_device,
    num_devices,
    output_shape,
    num_links,
    input_dtype,
    layout,
    mem_config,
    num_iters,
    function_level_defaults,
):
    if layout == ttnn.ROW_MAJOR_LAYOUT and input_dtype == ttnn.bfloat8_b:
        pytest.skip("bfloat8_b not supported for row-major")

    run_all_broadcast_impl(
        mesh_device,
        num_devices,
        output_shape,
        num_links,
        input_dtype,
        layout,
        function_level_defaults,
        all_broadcast_topology=ttnn.Topology.Linear,
        num_iters=num_iters,
        rand_tensor=True,
        mem_config=mem_config,
        trace_mode=True,
    )


@pytest.mark.parametrize(
    "num_devices, output_shape, input_shard_shape, input_shard_grid, output_shard_shape, output_shard_grid, tensor_mem_layout",
    [
        (
            4,
            [2, 32, 256],
            (64, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
            None,
            None,
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ),
        (
            4,
            [192, 64],
            (32, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 1))}),
            None,
            None,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ),
        (
            2,
            [2, 3, 64, 1024],
            (384, 128),
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(4, 0)),
                    ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 1)),
                }
            ),
            None,
            None,
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ),
        (
            8,
            [768, 32],
            (32, 32),
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(4, 3)),
                    ttnn.CoreRange(ttnn.CoreCoord(5, 1), ttnn.CoreCoord(6, 2)),
                }
            ),
            None,
            None,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ),
        (
            4,
            [2, 4, 32, 256],
            (64, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
            None,
            None,
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ),
        (
            4,
            [1, 1, 32, 32768],
            (32, 1024),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 7))}),
            None,
            None,
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ),
    ],
)
@pytest.mark.parametrize("num_links", [1])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize(
    "input_dtype",
    [
        ttnn.bfloat16,
        ttnn.bfloat8_b,
    ],
)
@pytest.mark.parametrize("num_iters", [1])
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
def test_all_broadcast_sharded(
    mesh_device,
    num_devices,
    output_shape,
    num_links,
    input_dtype,
    layout,
    num_iters,
    function_level_defaults,
    input_shard_shape,
    input_shard_grid,
    output_shard_shape,
    output_shard_grid,
    tensor_mem_layout,
):
    if layout == ttnn.ROW_MAJOR_LAYOUT and input_dtype == ttnn.bfloat8_b:
        pytest.skip("bfloat8_b not supported for row-major")

    run_all_broadcast_impl(
        mesh_device,
        num_devices,
        output_shape,
        num_links,
        input_dtype,
        layout,
        function_level_defaults,
        all_broadcast_topology=ttnn.Topology.Linear,
        num_iters=num_iters,
        rand_tensor=True,
        input_shard_shape=input_shard_shape,
        input_shard_grid=input_shard_grid,
        output_shard_shape=output_shard_shape,
        output_shard_grid=output_shard_grid,
        tensor_mem_layout=tensor_mem_layout,
    )


@pytest.mark.parametrize(
    "num_devices, output_shape, input_shard_shape, input_shard_grid, output_shard_shape, output_shard_grid, tensor_mem_layout",
    [
        (
            4,
            [2, 4, 32, 256],
            (64, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
            None,
            None,
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ),
    ],
)
@pytest.mark.parametrize("num_links", [1])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize(
    "input_dtype",
    [
        ttnn.bfloat16,
        ttnn.bfloat8_b,
    ],
)
@pytest.mark.parametrize("num_iters", [1])
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
def test_all_broadcast_sharded_2x4(
    mesh_device,
    num_devices,
    output_shape,
    num_links,
    input_dtype,
    layout,
    num_iters,
    function_level_defaults,
    input_shard_shape,
    input_shard_grid,
    output_shard_shape,
    output_shard_grid,
    tensor_mem_layout,
):
    if layout == ttnn.ROW_MAJOR_LAYOUT and input_dtype == ttnn.bfloat8_b:
        pytest.skip("bfloat8_b not supported for row-major")

    submesh_device = mesh_device.create_submesh(ttnn.MeshShape((1, num_devices)))
    run_all_broadcast_impl(
        submesh_device,
        num_devices,
        output_shape,
        num_links,
        input_dtype,
        layout,
        function_level_defaults,
        all_broadcast_topology=ttnn.Topology.Linear,
        num_iters=num_iters,
        rand_tensor=True,
        input_shard_shape=input_shard_shape,
        input_shard_grid=input_shard_grid,
        output_shard_shape=output_shard_shape,
        output_shard_grid=output_shard_grid,
        tensor_mem_layout=tensor_mem_layout,
    )


@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}, {"fabric_config": ttnn.FabricConfig.FABRIC_2D}],
    indirect=True,
    ids=["fabric_linear", "fabric_2d"],
)
@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize(
    "input_shape",
    [
        [1, 1, 1, 32],
    ],
)
def test_all_broadcast_2x4_non_flat_mesh(mesh_device, input_shape):
    torch.manual_seed(2005)
    devices = mesh_device.get_num_devices()
    logger.info(f"devices: {devices}")
    torch_inputs_per_device = [torch.rand(input_shape, dtype=torch.bfloat16) for i in range(devices)]

    torch_input = torch.cat(torch_inputs_per_device, dim=-1)

    tt_input = ttnn.from_torch(
        torch_input,
        device=mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1),
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=-1),
    )  # [2, 2, 32, 32] per device after sharding
    tt_output = ttnn.all_broadcast(tt_input)

    for i, torch_reference in enumerate(torch_inputs_per_device):
        tt_torch_output = ttnn.to_torch(tt_output[i], mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
        # split the tensor across dim = 0
        tt_torch_output_slices = torch.chunk(tt_torch_output, devices, dim=0)
        for tt_torch_output_slice in tt_torch_output_slices:
            eq, output = comp_equal(tt_torch_output_slice, torch_reference)
            assert eq, f"Tensor{i} FAILED: {output}"


@pytest.mark.parametrize(
    "device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True, ids=["fabric_linear"]
)
@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
@pytest.mark.parametrize(
    "mem_config, output_mem_config",
    [
        (ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1), ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM)),
        (ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM), ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1)),
    ],
    ids=["l1_to_dram", "dram_to_l1"],
)
def test_all_broadcast_output_mem_config(mesh_device, function_level_defaults, mem_config, output_mem_config):
    run_all_broadcast_impl(
        mesh_device,
        num_devices=8,
        output_shape=[1, 1, 32, 32],
        num_links=1,
        input_dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        function_level_defaults=function_level_defaults,
        all_broadcast_topology=ttnn.Topology.Linear,
        mem_config=mem_config,
        output_mem_config=output_mem_config,
    )


# The writer addresses the output with the input's page size and, for row-major width/block-sharded tensors, the
# input's pages per row. all_broadcast rejects an output memory config whose pages would differ.
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "per_device_shape, mem_config, output_mem_config, error",
    [
        (
            [1, 1, 32, 64],
            ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(
                    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
                    (32, 32),
                    ttnn.ShardOrientation.ROW_MAJOR,
                ),
            ),
            ttnn.L1_MEMORY_CONFIG,
            "width- or block-sharded",
        ),
        # 48-byte rows: aligned to the DRAM alignment in DRAM, but not in L1.
        ([1, 1, 32, 24], ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, "aligned page size"),
    ],
    ids=["width_sharded_to_interleaved", "dram_to_l1_48B_rows"],
)
def test_all_broadcast_rejects_mismatched_output_pages(
    mesh_device, expect_error, per_device_shape, mem_config, output_mem_config, error
):
    num_devices = 4
    input_tensor = ttnn.from_torch(
        torch.rand(per_device_shape[:-1] + [per_device_shape[-1] * num_devices]).bfloat16(),
        device=mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=mem_config,
        mesh_mapper=ttnn.create_mesh_mapper(
            mesh_device,
            ttnn.MeshMapperConfig([ttnn.PlacementReplicate(), ttnn.PlacementShard(-1)], ttnn.MeshShape(1, num_devices)),
        ),
    )
    with expect_error(RuntimeError, error):
        ttnn.all_broadcast(input_tensor, num_links=1, memory_config=output_mem_config, topology=ttnn.Topology.Linear)


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize(
    "cluster_axis, num_links, width", [(1, 1, 512), (0, 2, 480)], ids=["axis1_1link", "axis0_2links_odd_pages"]
)
@pytest.mark.parametrize("runtime_rows", [True, False], ids=["runtime_rows", "per_row_count"])
def test_all_broadcast_tile_rows_one_program(mesh_device, cluster_axis, num_links, width, runtime_rows):
    """With runtime_rows, a tiled interleaved all_broadcast reads its row count
    at run time, so one program serves every row count, whole tiles or not, as
    the composite all-gather uses it when asked. With two links (on axis 0,
    whose chips two links join) an odd page count splits unevenly between them
    on a hit. Without it, each row count compiles its own program."""
    torch.manual_seed(0)
    ring_size = mesh_device.shape[cluster_axis]
    dims = (2, None) if cluster_axis == 0 else (None, 2)
    first = True
    for rows in [592, 37, 2048, 600, 1000]:
        chunks = [torch.randn(1, 1, rows, width).bfloat16() for _ in range(ring_size)]
        x = ttnn.from_torch(
            torch.cat(chunks, dim=2),
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
        )
        before = mesh_device.num_program_cache_entries()
        outs = ttnn.all_broadcast(
            x,
            cluster_axis=cluster_axis,
            num_links=num_links,
            topology=ttnn.Topology.Linear,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            runtime_rows=runtime_rows,
        )
        ttnn.synchronize_device(mesh_device)
        added = mesh_device.num_program_cache_entries() - before
        assert len(outs) == ring_size
        for k, out in enumerate(outs):
            for t in ttnn.get_device_tensors(out):
                assert torch.equal(ttnn.to_torch(t), chunks[k]), f"rows {rows}, source {k}"
        expected = 1 if first or not runtime_rows else 0
        assert added == expected, f"rows {rows}: all_broadcast added {added} programs"
        first = False


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
def test_all_broadcast_tile_rows_sharded_output(mesh_device):
    """A sharded output's accessor takes its shapes at compile time, so an
    interleaved input with a sharded output keeps a program per row count, also
    with runtime_rows. The output memory config is the same at both row counts,
    so only the guard keeps the rows in the key."""
    torch.manual_seed(0)
    cluster_axis, ring_size = 1, mesh_device.shape[1]
    output_mem_config = ttnn.create_sharded_memory_config(
        [32, 512],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )
    for rows in [32, 64]:
        chunks = [torch.randn(1, 1, rows, 512).bfloat16() for _ in range(ring_size)]
        x = ttnn.from_torch(
            torch.cat(chunks, dim=2),
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(None, 2)),
        )
        before = mesh_device.num_program_cache_entries()
        outs = ttnn.all_broadcast(
            x,
            cluster_axis=cluster_axis,
            topology=ttnn.Topology.Linear,
            memory_config=output_mem_config,
            runtime_rows=True,
        )
        added = mesh_device.num_program_cache_entries() - before
        assert added == 1, f"rows {rows}: all_broadcast added {added} programs"
        for k, out in enumerate(outs):
            for t in ttnn.get_device_tensors(out):
                assert torch.equal(ttnn.to_torch(t), chunks[k]), f"rows {rows}, source {k}"
