# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
import math
from loguru import logger
import ttnn
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_equal, comp_pcc

from ttnn import ShardTensor2dMesh, ConcatMesh2dToTensor


def pad_chunks_along_dim(chunks, dim, padding_left, padding_right, padding_mode="zeros"):
    """
    Pad each chunk with neighbor data along *dim*.  At boundaries, use zeros
    or replicate the edge value depending on *padding_mode*.

    Returns a list of padded chunks (same length as *chunks*).
    """
    n = len(chunks)
    padded = []
    for i in range(n):
        chunk = chunks[i]
        # Left padding
        left_parts = []
        for p in range(padding_left):
            if i == 0:
                if padding_mode == "zeros":
                    left_parts.append(torch.zeros_like(torch.narrow(chunk, dim, 0, 1)))
                else:
                    left_parts.append(torch.narrow(chunk, dim, 0, 1))
            else:
                left_parts.append(torch.narrow(chunks[i - 1], dim, chunks[i - 1].shape[dim] - padding_left + p, 1))
        # Right padding
        right_parts = []
        for p in range(padding_right):
            if i == n - 1:
                if padding_mode == "zeros":
                    right_parts.append(torch.zeros_like(torch.narrow(chunk, dim, 0, 1)))
                else:
                    right_parts.append(torch.narrow(chunk, dim, chunk.shape[dim] - 1, 1))
            else:
                right_parts.append(torch.narrow(chunks[i + 1], dim, p, 1))
        padded.append(torch.cat(left_parts + [chunk] + right_parts, dim=dim))
    return padded


# ---------------------------------------------------------------------------
# 1D neighbor pad
# ---------------------------------------------------------------------------


def run_neighbor_pad_1d_impl(
    mesh_device,
    input_shape,
    halo_shard_dim,
    other_shard_dim,
    padding_left,
    padding_right,
    padding_mode,
    cluster_axis,
    num_links,
    input_dtype,
    layout,
    mem_config_input,
    mem_config_output,
    enable_trace,
    neighbor_pad_topology,
    num_iters,
    use_persistent_output_buffer=False,
    expected_output_mem_config=None,
):
    torch.manual_seed(0)

    ##### All gather setup #####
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
    neighbor_semaphore_handles = [
        ttnn.create_global_semaphore(mesh_device, ccl_sub_device_crs, 0) for _ in range(num_iters)
    ]
    barrier_semaphore_handles = [
        ttnn.create_global_semaphore(mesh_device, ccl_sub_device_crs, 0) for _ in range(num_iters)
    ]

    ##### Neighbor pad input setup #####
    logger.info(f"Neighbor pad input shape: {input_shape}")
    logger.info(f"Neighbor pad dim: {halo_shard_dim}")

    input_tensor_mesh_list = []
    np_output_tensor_goldens_list = []

    # Make sure input shape is padded
    input_shape[halo_shard_dim] = (
        math.ceil(input_shape[halo_shard_dim] / mesh_device.shape[cluster_axis]) * mesh_device.shape[cluster_axis]
    )
    input_shape[other_shard_dim] = (
        math.ceil(input_shape[other_shard_dim] / mesh_device.shape[1 - cluster_axis])
        * mesh_device.shape[1 - cluster_axis]
    )

    # Create persistent output buffer if requested
    persistent_output_buffer = None
    if use_persistent_output_buffer:
        num_chunks = mesh_device.shape[cluster_axis]
        output_shape = list(input_shape)
        output_shape[halo_shard_dim] += num_chunks * (padding_left + padding_right)
        dims = [None, None]
        dims[cluster_axis] = halo_shard_dim
        dims[1 - cluster_axis] = other_shard_dim
        persistent_output_buffer = ttnn.from_torch(
            torch.zeros(output_shape).bfloat16(),
            device=mesh_device,
            layout=layout,
            dtype=input_dtype,
            memory_config=mem_config_output,
            mesh_mapper=ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
        )

    for i in range(num_iters):
        input_tensor = torch.rand(input_shape).bfloat16()
        num_chunks = mesh_device.shape[cluster_axis]
        chunks = list(torch.chunk(input_tensor, num_chunks, halo_shard_dim))
        padded = pad_chunks_along_dim(chunks, halo_shard_dim, padding_left, padding_right, padding_mode)
        np_output_tensor_goldens_list.append(torch.cat(padded, dim=halo_shard_dim))

        dims = [None, None]
        dims[cluster_axis] = halo_shard_dim
        dims[1 - cluster_axis] = other_shard_dim
        input_tensor_mesh = ttnn.from_torch(
            input_tensor,
            device=mesh_device,
            layout=layout,
            dtype=input_dtype,
            memory_config=mem_config_input,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
        )

        input_tensor_mesh_list.append(input_tensor_mesh)

    ##### Perform the TT ops #####

    def run_op(i):
        return ttnn.experimental.neighbor_pad_async(
            input_tensor_mesh_list[i],
            [halo_shard_dim],
            [padding_left],
            [padding_right],
            padding_mode,
            [cluster_axis],
            [neighbor_semaphore_handles[i]],
            [barrier_semaphore_handles[i]],
            num_links=[num_links],
            memory_config=mem_config_output,
            topology=neighbor_pad_topology,
            persistent_output_buffer=persistent_output_buffer,
        )

    def verify(tt_out_tensor, golden_idx):
        if expected_output_mem_config is not None:
            assert (
                tt_out_tensor.memory_config() == expected_output_mem_config
            ), f"output mem_config {tt_out_tensor.memory_config()} != requested {expected_output_mem_config}"
            if use_persistent_output_buffer:
                assert (
                    tt_out_tensor.buffer_address() == persistent_output_buffer.buffer_address()
                ), "persistent_output_buffer was not the tensor written"
        tt_np_out = ttnn.from_device(tt_out_tensor)
        dims[cluster_axis] = halo_shard_dim
        dims[1 - cluster_axis] = other_shard_dim
        tt_np_out = ttnn.to_torch(
            tt_np_out,
            mesh_composer=ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
        )
        eq, output = comp_pcc(tt_np_out, np_output_tensor_goldens_list[golden_idx], 1)
        logger.info(f"{output}, iteration {golden_idx}")
        assert eq, f"{golden_idx} FAILED np: {output}"

    if enable_trace:
        # Compile the op
        tt_neighbor_pad_out_tensor = run_op(0)
        ttnn.synchronize_device(mesh_device, sub_device_ids=sub_device_stall_group)
        logger.info(f"Done compiling Op")

        # Capture the trace
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        tt_neighbor_pad_out_tensor = run_op(0)
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        ttnn.synchronize_device(mesh_device, sub_device_ids=sub_device_stall_group)
        logger.info(f"Done capturing trace")

        # Execute trace
        for i in range(num_iters):
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device, sub_device_ids=sub_device_stall_group)
            verify(tt_neighbor_pad_out_tensor, 0)
        logger.info(f"Done executing trace")
    else:
        for i in range(num_iters):
            tt_neighbor_pad_out_tensor = run_op(i)
            ttnn.synchronize_device(mesh_device, sub_device_ids=sub_device_stall_group)
            verify(tt_neighbor_pad_out_tensor, i)
            logger.info(f"Done iteration {i}")

    mesh_device.reset_sub_device_stall_group()
    mesh_device.clear_loaded_sub_device_manager()


# ---------------------------------------------------------------------------
# 2D neighbor pad
# ---------------------------------------------------------------------------


def compute_2d_pad_golden(input_tensor, mesh_shape, h_dim, w_dim, h_axis, w_axis, pH, pW, padding_mode="zeros"):
    """
    Compute per-device golden output for 2D neighbor pad.
    Pads h_dim along h_axis, then w_dim along w_axis.
    Returns dict mapping (mesh_row, mesh_col) -> expected per-device tensor.
    """
    h_factor = mesh_shape[h_axis]
    w_factor = mesh_shape[w_axis]

    # Step 1: Chunk along H, pad H boundaries
    h_chunks = list(torch.chunk(input_tensor, h_factor, dim=h_dim))
    h_padded = pad_chunks_along_dim(h_chunks, h_dim, pH, pH, padding_mode)

    # Step 2: For each H chunk, chunk along W and pad W boundaries
    goldens = {}
    for h_idx in range(h_factor):
        w_chunks = list(torch.chunk(h_padded[h_idx], w_factor, dim=w_dim))
        w_padded = pad_chunks_along_dim(w_chunks, w_dim, pW, pW, padding_mode)
        for w_idx in range(w_factor):
            key = (h_idx, w_idx) if h_axis == 0 else (w_idx, h_idx)
            goldens[key] = w_padded[w_idx]

    return goldens


def run_neighbor_pad_2d_impl(
    mesh_device,
    input_shape,
    h_dim,
    w_dim,
    h_axis,
    w_axis,
    pH,
    pW,
    padding_mode,
    num_links,
    input_dtype,
    topology,
    use_persistent_output_buffer=False,
):
    """Run fused 2D neighbor pad and compare per-device against golden."""
    mesh_shape = tuple(mesh_device.shape)
    h_factor = mesh_shape[h_axis]
    w_factor = mesh_shape[w_axis]

    assert input_shape[h_dim] % h_factor == 0, f"H dim {input_shape[h_dim]} not divisible by {h_factor}"
    assert input_shape[w_dim] % w_factor == 0, f"W dim {input_shape[w_dim]} not divisible by {w_factor}"

    torch.manual_seed(42)
    input_tensor = torch.rand(input_shape).bfloat16()
    goldens = compute_2d_pad_golden(input_tensor, mesh_shape, h_dim, w_dim, h_axis, w_axis, pH, pW, padding_mode)

    # Sub-device setup
    compute_grid_size = mesh_device.compute_with_storage_grid_size()
    ccl_sub_device_crs = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(compute_grid_size.x - 1, compute_grid_size.y - 1))}
    )
    worker_sub_device = ttnn.SubDevice([ccl_sub_device_crs])
    worker_sub_device_id = ttnn.SubDeviceId(0)
    sub_device_stall_group = [worker_sub_device_id]
    sub_device_manager = mesh_device.create_sub_device_manager([worker_sub_device], 0)
    mesh_device.load_sub_device_manager(sub_device_manager)
    mesh_device.set_sub_device_stall_group(sub_device_stall_group)

    # Semaphores
    h_neighbor_sem = ttnn.create_global_semaphore(mesh_device, ccl_sub_device_crs, 0)
    w_neighbor_sem = ttnn.create_global_semaphore(mesh_device, ccl_sub_device_crs, 0)
    barrier_sem = ttnn.create_global_semaphore(mesh_device, ccl_sub_device_crs, 0)

    # Shard input to mesh
    dims = [None, None]
    dims[h_axis] = h_dim
    dims[w_axis] = w_dim
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)

    # Create persistent output buffer if requested
    persistent_output_buffer = None
    if use_persistent_output_buffer:
        output_shape = list(input_shape)
        output_shape[h_dim] += h_factor * (pH + pH)
        output_shape[w_dim] += w_factor * (pW + pW)
        persistent_output_buffer = ttnn.from_torch(
            torch.zeros(output_shape).bfloat16(),
            device=mesh_device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=input_dtype,
            memory_config=mem_config,
            mesh_mapper=ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=dims),
        )

    input_tensor_mesh = ttnn.from_torch(
        input_tensor,
        device=mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=input_dtype,
        memory_config=mem_config,
        mesh_mapper=ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=dims),
    )

    # Run fused 2D neighbor pad
    output_tensor = ttnn.experimental.neighbor_pad_async(
        input_tensor_mesh,
        [h_dim, w_dim],
        [pH, pW],
        [pH, pW],
        padding_mode,
        [h_axis, w_axis],
        [h_neighbor_sem, w_neighbor_sem],
        [barrier_sem],
        num_links=[num_links, num_links],
        memory_config=mem_config,
        topology=topology,
        persistent_output_buffer=persistent_output_buffer,
    )
    ttnn.synchronize_device(mesh_device, sub_device_ids=sub_device_stall_group)

    # Compare per-device
    output_host = ttnn.from_device(output_tensor)
    device_tensors = ttnn.get_device_tensors(output_host)

    for row in range(mesh_shape[0]):
        for col in range(mesh_shape[1]):
            device_idx = row * mesh_shape[1] + col
            dev_tensor = ttnn.to_torch(device_tensors[device_idx])
            golden = goldens[(row, col)]

            assert (
                dev_tensor.shape == golden.shape
            ), f"Device ({row},{col}): shape mismatch: got {dev_tensor.shape}, expected {golden.shape}"
            eq, output = comp_equal(dev_tensor, golden)
            assert eq, f"Device ({row},{col}): {output}"

    mesh_device.reset_sub_device_stall_group()
    mesh_device.clear_loaded_sub_device_manager()


# ---------------------------------------------------------------------------
# 1D tests
# ---------------------------------------------------------------------------


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize("num_links", [1], ids=["1link"])
@pytest.mark.parametrize(
    "input_shape, halo_shard_dim, other_shard_dim, layout, input_dtype, padding_left, padding_right, padding_mode, cluster_axis, enable_trace, num_iters, use_persistent_output_buffer",
    [
        ([28, 60, 106, 768], 0, 2, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, 2, 0, "replicate", 1, True, 10, False),  # perf
        (
            [82, 120, 212, 512],
            0,
            2,
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.bfloat16,
            2,
            0,
            "replicate",
            1,
            False,
            1,
            False,
        ),  # check
        ([28, 60, 106, 768], 2, 0, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, 2, 2, "replicate", 1, True, 10, False),  # perf
        ([28, 60, 106, 768], 2, 0, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, 2, 2, "zeros", 1, False, 1, False),  # check
        ([8, 12, 16, 32], 2, 0, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, 1, 1, "zeros", 1, False, 2, True),  # persistent
    ],
    ids=[
        "mochi_vae_1-perf",
        "mochi_vae_2-check",
        "replicate_width_dim-perf",
        "zeros_width_dim-check",
        "persistent_buffer",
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
    "device_params, neighbor_pad_topology",
    [
        ({"fabric_config": ttnn.FabricConfig.FABRIC_1D, "trace_region_size": 90112}, ttnn.Topology.Linear),
    ],
    indirect=["device_params"],
    ids=["fabric_linear"],
)
def test_neighbor_pad_async_1d(
    mesh_device,
    input_shape,
    halo_shard_dim,
    other_shard_dim,
    padding_left,
    padding_right,
    padding_mode,
    cluster_axis,
    num_links,
    input_dtype,
    layout,
    mem_config_input,
    mem_config_output,
    enable_trace,
    neighbor_pad_topology,
    num_iters,
    use_persistent_output_buffer,
):
    run_neighbor_pad_1d_impl(
        mesh_device,
        input_shape=input_shape,
        halo_shard_dim=halo_shard_dim,
        other_shard_dim=other_shard_dim,
        padding_left=padding_left,
        padding_right=padding_right,
        padding_mode=padding_mode,
        cluster_axis=cluster_axis,
        num_links=num_links,
        input_dtype=input_dtype,
        layout=layout,
        mem_config_input=mem_config_input,
        mem_config_output=mem_config_output,
        enable_trace=enable_trace,
        neighbor_pad_topology=neighbor_pad_topology,
        num_iters=num_iters,
        use_persistent_output_buffer=use_persistent_output_buffer,
    )


# ---------------------------------------------------------------------------
# 2D tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_device", [(2, 4)], ids=["2x4"], indirect=True)
@pytest.mark.parametrize(
    "input_shape, h_dim, w_dim, h_axis, w_axis, pH, pW, use_persistent_output_buffer",
    [
        # 5D: [B, T, H, W, C] — H along axis 0, W along axis 1
        ([1, 2, 8, 16, 32], 2, 3, 0, 1, 1, 1, False),
        ([1, 3, 10, 16, 32], 2, 3, 0, 1, 1, 1, False),
        # VAE conv_0 shape (full H=90, W=160)
        ([1, 3, 90, 160, 32], 2, 3, 0, 1, 1, 1, False),
        # Flipped axes: H along axis 1, W along axis 0
        ([1, 2, 16, 8, 32], 2, 3, 1, 0, 1, 1, False),
        # 4D tensor [B, H, W, C]
        ([2, 8, 16, 32], 1, 2, 0, 1, 1, 1, False),
        # Larger channel dim
        ([1, 2, 10, 16, 384], 2, 3, 0, 1, 1, 1, False),
        # Padding > 1
        ([1, 2, 8, 16, 32], 2, 3, 0, 1, 2, 2, False),
        # Persistent output buffer
        ([1, 2, 8, 16, 32], 2, 3, 0, 1, 1, 1, True),
    ],
    ids=[
        "small_5d_h0w1",
        "medium_5d_h0w1",
        "vae_conv0_h0w1",
        "small_5d_h1w0",
        "small_4d_h0w1",
        "medium_5d_largeC",
        "small_5d_pad2",
        "small_5d_persistent",
    ],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}],
    indirect=True,
)
def test_neighbor_pad_async_2d(
    mesh_device,
    input_shape,
    h_dim,
    w_dim,
    h_axis,
    w_axis,
    pH,
    pW,
    use_persistent_output_buffer,
    device_params,
):
    run_neighbor_pad_2d_impl(
        mesh_device,
        input_shape=list(input_shape),
        h_dim=h_dim,
        w_dim=w_dim,
        h_axis=h_axis,
        w_axis=w_axis,
        pH=pH,
        pW=pW,
        padding_mode="zeros",
        num_links=1,
        input_dtype=ttnn.bfloat16,
        topology=ttnn.Topology.Linear,
        use_persistent_output_buffer=use_persistent_output_buffer,
    )


# ---------------------------------------------------------------------------
# 1D sharded-output regression
# ---------------------------------------------------------------------------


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


# Per device output is [4, 12, 6, 32] = 288 row-major rows of 32; width/block/ND shards page per shard, height does not.
@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize("num_links", [1], ids=["1link"])
@pytest.mark.parametrize(
    "mem_config_output, use_persistent_output_buffer",
    [
        (_l1_shard(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (1, 0), [288, 16]), False),
        (_l1_shard(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (1, 1), [144, 16]), False),
        (_l1_shard(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (1, 0), [144, 32]), False),
        (_l1_nd_shard([4, 12, 3, 16], (1, 0)), False),
        (_l1_shard(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (1, 0), [288, 16]), True),
    ],
    ids=["width_sharded", "block_sharded", "height_sharded", "nd_sharded", "width_sharded_persistent"],
)
@pytest.mark.parametrize(
    "device_params, neighbor_pad_topology",
    [({"fabric_config": ttnn.FabricConfig.FABRIC_1D}, ttnn.Topology.Linear)],
    indirect=["device_params"],
    ids=["fabric_linear"],
)
def test_neighbor_pad_async_1d_sharded_output(
    mesh_device, num_links, mem_config_output, use_persistent_output_buffer, neighbor_pad_topology
):
    run_neighbor_pad_1d_impl(
        mesh_device,
        input_shape=[8, 12, 16, 32],
        halo_shard_dim=2,
        other_shard_dim=0,
        padding_left=1,
        padding_right=1,
        padding_mode="zeros",
        cluster_axis=1,
        num_links=num_links,
        input_dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mem_config_input=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
        mem_config_output=mem_config_output,
        enable_trace=False,
        neighbor_pad_topology=neighbor_pad_topology,
        num_iters=3,
        use_persistent_output_buffer=use_persistent_output_buffer,
        expected_output_mem_config=mem_config_output,
    )


# Narrow row (8 bf16 = 16 B) with a DRAM input: the writer pages at the DRAM-aligned 32 B stride, so the interleaved
# staging buffer must use the input buffer type or an L1 (16 B) buffer overruns. Per device output [4, 12, 6, 8].
@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize("num_links", [1], ids=["1link"])
@pytest.mark.parametrize(
    "mem_config_output",
    [_l1_shard(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (1, 0), [288, 4])],
    ids=["width_sharded"],
)
@pytest.mark.parametrize(
    "device_params, neighbor_pad_topology",
    [({"fabric_config": ttnn.FabricConfig.FABRIC_1D}, ttnn.Topology.Linear)],
    indirect=["device_params"],
    ids=["fabric_linear"],
)
def test_neighbor_pad_async_1d_narrow_row_sharded_output(
    mesh_device, num_links, mem_config_output, neighbor_pad_topology
):
    run_neighbor_pad_1d_impl(
        mesh_device,
        input_shape=[8, 12, 16, 8],
        halo_shard_dim=2,
        other_shard_dim=0,
        padding_left=1,
        padding_right=1,
        padding_mode="zeros",
        cluster_axis=1,
        num_links=num_links,
        input_dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mem_config_input=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
        mem_config_output=mem_config_output,
        enable_trace=False,
        neighbor_pad_topology=neighbor_pad_topology,
        num_iters=1,
        use_persistent_output_buffer=False,
        expected_output_mem_config=mem_config_output,
    )
